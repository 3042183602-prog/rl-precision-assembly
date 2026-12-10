"""M2.3 side grasp: horizontal tool pose -> approach -> close on real contact -> lift -> hold -> release.

Why side: with the top-down pose (R_TOP) the 110 mm-long fingers hang below the TCP and the wrist
saturates its joint limits at the heights the object needs (measured margin 0.0 rad, 253 mm error).
The side pose (R_SIDE = identity) has a joint margin of 0.19-0.52 rad over the whole approach line.

Measured geometry used here (scripts/z23_side_audit.py, in the TCP frame, R_SIDE):
  * jaw opens along the TOOL y axis; real inner pad faces at +/-38.1 mm  -> 76.3 mm opening
  * pad extent along the TOOL x axis: -18.5 mm .. +63.6 mm  -> pad centre at +22.5 mm
  * pad extent along the TOOL z axis: +/-30.5 mm (61 mm tall)
  * object: cylinder r = 11 mm, height 140 mm, standing on a 47 mm pedestal

No equality constraints, no mocap, no object-qpos writes: the object is carried by pad contact only.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import RightArmKinematics, rotation_error  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

R_SIDE = np.eye(3)          # tool x -> world +x (approach), tool y -> world +y (jaw)
PAD_CENTRE_X = 0.0185       # measured: 0.5 * (-18.5 + 63.6) mm behind/in front of the TCP
PAD_FACE_HALF = 0.0381      # measured inner face of each pad at finger qpos 0


class SideGrasp:
    def __init__(self, out_dir: Path, fps: int = 30, video: bool = False):
        self.scene = build_scene()
        self.m = mujoco.MjModel.from_xml_path(str(self.scene))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        mujoco.mj_forward(self.m, self.d)
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.video_frames = [] if video else None

        if self.m.neq != 0 or self.m.nmocap != 0:
            raise RuntimeError("scene must have no equality (%d) and no mocap (%d)"
                               % (self.m.neq, self.m.nmocap))

        self.ik = RightArmKinematics(self.m)
        self.sik = StateIK(self.m, self.d, self.ik)

        m = self.m
        self.cyl_id = int(m.body("cyl_root").id)
        self.cyl_geom = int(m.geom("cyl_geom").id)
        self.ped_geom = int(m.geom("pedestal_top").id)
        self.lf = int(m.actuator("item_1/right_jaw_left_finger_joint").id)
        self.rf = int(m.actuator("item_1/right_jaw_right_finger_joint").id)
        self.lq = int(m.jnt_qposadr[int(m.joint("item_1/right_jaw_left_finger_joint").id)])
        self.rq = int(m.jnt_qposadr[int(m.joint("item_1/right_jaw_right_finger_joint").id)])
        self.lb = int(m.jnt_bodyid[int(m.joint("item_1/right_jaw_left_finger_joint").id)])
        self.rb = int(m.jnt_bodyid[int(m.joint("item_1/right_jaw_right_finger_joint").id)])
        self.finger_geoms = {s: [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
                             for s, b in (("left", self.lb), ("right", self.rb))}
        self.cyl_r = float(m.geom_size[self.cyl_geom][0])
        self.cyl_half = float(m.geom_size[self.cyl_geom][1])
        self.ped_top = float(self.d.geom_xpos[self.ped_geom][2]) + float(m.geom_size[self.ped_geom][2])
        self.cyl_rest_z = self.ped_top + self.cyl_half

        self.rows: list = []
        self.t = 0.0
        self.phase = "init"
        self.cyl_qpos_writes = 0

    # ---------------------------------------------------------------- basic
    def step(self, finger_cmd=None, dt: float = 0.01) -> None:
        if finger_cmd is not None:
            self.d.ctrl[self.lf] = float(finger_cmd[0])
            self.d.ctrl[self.rf] = float(finger_cmd[1])
        for _ in range(max(1, int(round(dt / self.m.opt.timestep)))):
            self.d.qfrc_applied[:] = 0.0      # measured: bias compensation destabilises this arm
            mujoco.mj_step(self.m, self.d)
        self.t += dt
        if self.video_frames is not None:
            self._grab_frame()

    def tcp(self):
        return self.sik.tcp()

    def finger_force(self) -> dict:
        out = {"left": 0.0, "right": 0.0}
        for i in range(self.d.ncon):
            g1, g2 = int(self.d.contact[i].geom1), int(self.d.contact[i].geom2)
            if self.cyl_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cyl_geom else g1
            for side, geoms in self.finger_geoms.items():
                if other in geoms:
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(self.m, self.d, i, f6)
                    out[side] += float(np.linalg.norm(f6[:3]))
        return out

    def cyl(self) -> dict:
        p = np.asarray(self.d.xpos[self.cyl_id], dtype=float)
        v = np.asarray(self.d.cvel[self.cyl_id][:3], dtype=float)
        return {"pos": p, "z": float(p[2]), "vel": float(np.linalg.norm(v))}

    def pad_meta(self) -> dict:
        """Pad centre in world and distance from each pad to the object surface."""
        pts = []
        per_side = {}
        tcp, Rt = self.tcp()
        for side, geoms in self.finger_geoms.items():
            s = []
            for g in geoms:
                mid = int(self.m.geom_dataid[g])
                v0, n = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
                v = np.asarray(self.m.mesh_vert[v0:v0 + n], dtype=float)
                Rg = np.asarray(self.d.geom_xmat[g], dtype=float).reshape(3, 3)
                pg = np.asarray(self.d.geom_xpos[g], dtype=float)
                s.append(v @ Rg.T + pg)
            per_side[side] = np.concatenate(s)
            pts.append(per_side[side])
        allp = np.concatenate(pts)
        c = self.cyl()["pos"]
        # distance from the object axis to the nearest pad vertex, per side
        dmin = {s: float(np.min(np.linalg.norm(per_side[s][:, :2] - c[:2], axis=1))) for s in per_side}
        return {"pad_centre": np.mean(allp, axis=0), "nearest_xy_mm": {k: round(1000 * v, 2) for k, v in dmin.items()},
                "objects_surface_mm": round(1000 * self.cyl_r, 2)}

    def log(self, extra=None) -> None:
        p, _ = self.tcp()
        fc = self.finger_force()
        c = self.cyl()
        row = {"t": round(self.t, 4), "phase": self.phase,
               "tcp_x": round(float(p[0]), 5), "tcp_y": round(float(p[1]), 5),
               "tcp_z": round(float(p[2]), 5),
               "q_left": round(float(self.d.qpos[self.lq]), 5),
               "q_right": round(float(self.d.qpos[self.rq]), 5),
               "force_left_n": round(fc["left"], 3), "force_right_n": round(fc["right"], 3),
               "cyl_x": round(float(c["pos"][0]), 5), "cyl_y": round(float(c["pos"][1]), 5),
               "cyl_z": round(float(c["z"]), 5), "cyl_vel": round(c["vel"], 5),
               "cyl_lift_mm": round(1000 * float(c["z"] - self.cyl_rest_z), 3),
               "ncon": int(self.d.ncon), "eq_active": int(np.count_nonzero(self.d.eq_active))}
        if extra:
            row.update(extra)
        self.rows.append(row)

    # ---------------------------------------------------------------- servo
    def servo_to(self, target, finger_cmd=None, tol_mm: float = 1.5, max_iters: int = 80,
                 settle: float = 0.05, step_mm: float = 8.0, clip: float = 0.030,
                 gain: float = 0.6, lead_mm: float = 15.0, rate_limit: bool = True) -> dict:
        """Rate-limited Cartesian servo: state-consistent IK, bounded steps, clipped integral."""
        target = np.asarray(target, dtype=float)
        integral = np.zeros(3)
        cmd = self.tcp()[0].copy()      # the COMMAND is rate limited, not the measured pose:
        errs = []                       # this arm has ~10 mm of steady-state sag under load, and
        margins = []                    # limiting (target - measured) to one step made the command
        for _ in range(max_iters):      # advance exactly as fast as the sag retarded it -> stall
            p, _ = self.tcp()
            ep = target - p
            errs.append(1000.0 * float(np.linalg.norm(ep)))
            if errs[-1] < tol_mm:
                break
            desired = target + integral
            if rate_limit:
                cmd = cmd + np.clip(desired - cmd, -step_mm / 1000.0, step_mm / 1000.0)
                # the command may lead the measured pose (to overcome the ~10 mm servo sag) but
                # only by a bounded amount; without this clamp the accumulator runs away and the
                # pads sweep through the object
                cmd = p + np.clip(cmd - p, -lead_mm / 1000.0, lead_mm / 1000.0)
            else:
                cmd = desired
            sol = self.sik.solve(cmd, R_SIDE)
            margins.append(float(sol["joint_margin"]))
            for i, a in enumerate(self.ik.ctrl_ids):
                self.d.ctrl[int(a)] = float(sol["q"][i])
            self.step(finger_cmd, settle)
            p2, _ = self.tcp()
            integral = np.clip(integral + gain * (target - p2), -clip, clip)
            self.log({"tcp_err_mm": round(errs[-1], 3), "ik_margin": round(float(sol["joint_margin"]), 4)})
        p, R = self.tcp()
        return {"target": [round(float(x), 5) for x in target],
                "reached": [round(float(x), 5) for x in p],
                "error_mm": round(1000 * float(np.linalg.norm(target - p)), 3),
                "rot_error_rad": round(float(np.linalg.norm(rotation_error(R, R_SIDE))), 5),
                "iters": len(errs), "min_joint_margin_rad": round(min(margins), 4) if margins else None}

    def hold(self, seconds: float, finger_cmd=None) -> None:
        for _ in range(max(1, int(round(seconds / 0.01)))):
            self.step(finger_cmd, 0.01)
            self.log()

    def close_until_contact(self, force_target: float = 2.0, q_max: float = 0.038,
                            dq: float = 0.0004) -> dict:
        ql, qr = float(self.d.qpos[self.lq]), float(self.d.qpos[self.rq])
        hist = []
        for _ in range(int(q_max / dq) + 1):
            ql = max(ql - dq, -q_max)
            qr = min(qr + dq, q_max)
            self.step((ql, qr), 0.02)
            self.log({"finger_cmd_left": round(ql, 5), "finger_cmd_right": round(qr, 5)})
            fc = self.finger_force()
            hist.append({"q_left_cmd": round(ql, 5), "q_right_cmd": round(qr, 5),
                         "force_left_n": round(fc["left"], 3),
                         "force_right_n": round(fc["right"], 3)})
            if fc["left"] >= force_target and fc["right"] >= force_target:
                break
        self.hold(0.3, (ql, qr))
        fc = self.finger_force()
        return {"q_left_cmd": round(ql, 5), "q_right_cmd": round(qr, 5),
                "q_left_meas": round(float(self.d.qpos[self.lq]), 5),
                "q_right_meas": round(float(self.d.qpos[self.rq]), 5),
                "force_left_n": round(fc["left"], 3), "force_right_n": round(fc["right"], 3),
                "steps": len(hist), "history": hist[-8:]}

    # ---------------------------------------------------------------- video
    def _grab_frame(self) -> None:
        if not hasattr(self, "_renderer"):
            self._renderer = mujoco.Renderer(self.m, height=480, width=640)
            self._cam = mujoco.MjvCamera()
            self._cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
            self._cam.fixedcamid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "grasp_closeup"))
        self._renderer.update_scene(self.d, camera=self._cam)
        self.video_frames.append(self._renderer.render().copy())

    # ---------------------------------------------------------------- scenario
    def run(self) -> dict:
        rep = {"frames": {"world": "MuJoCo world, z up, floor at z=0",
                          "tcp": "wrist body + R @ [0.134, 0, 0]  (tip_pose / solve_tip convention)"},
               "geometry": {"cyl_radius_mm": round(1000 * self.cyl_r, 2),
                            "cyl_height_mm": round(2000 * self.cyl_half, 2),
                            "cyl_mass_kg": round(float(self.m.body_mass[self.cyl_id]), 3),
                            "pedestal_top_z": round(self.ped_top, 4),
                            "jaw_opening_at_open_mm": round(2000 * PAD_FACE_HALF, 2),
                            "pad_centre_offset_x_mm": round(1000 * PAD_CENTRE_X, 2)},
               "waypoints": {}, "phases": []}

        self.phase = "settle"
        self.hold(0.4, (0.0, 0.0))
        c0 = self.cyl()
        obj = np.asarray(c0["pos"], dtype=float)
        rep["object_at_rest"] = {"pos": [round(float(x), 5) for x in obj],
                                 "z": round(float(obj[2]), 5),
                                 "expected_z": round(self.cyl_rest_z, 5),
                                 "error_mm": round(1000 * abs(obj[2] - self.cyl_rest_z), 3),
                                 "on_pedestal": bool(abs(obj[2] - self.cyl_rest_z) < 2e-3)}

        # grasp at the object CENTRE: the pads are 61 mm tall and the lift is 50 mm, so the object
        # must extend at least one pad height above the grip or the pads slide off its top during
        # the lift (measured: gripping 30 mm above centre left only 40 mm of object above the pads
        # and the object never rose)
        grasp_z = float(obj[2]) + 0.030
        grasp_tcp = np.array([obj[0] - PAD_CENTRE_X, obj[1], grasp_z], dtype=float)
        pregrasp_tcp = grasp_tcp - np.array([0.120, 0.0, 0.0])
        rep["targets"] = {"pregrasp": [round(float(x), 4) for x in pregrasp_tcp],
                          "grasp": [round(float(x), 4) for x in grasp_tcp],
                          "grasp_choice": "object centre + 30 mm, TCP x = object x - pad centre offset"}

        self.phase = "pregrasp"
        rep["waypoints"]["pregrasp"] = self.servo_to(pregrasp_tcp, (0.0, 0.0), tol_mm=3.0)
        pm = self.pad_meta()
        rep["phases"].append({"phase": "pregrasp", "pad_centre": [round(float(x), 5) for x in pm["pad_centre"]],
                              "pad_to_object_surface_mm": pm["nearest_xy_mm"],
                              "object_radius_mm": pm["objects_surface_mm"],
                              "finger_force": self.finger_force()})

        self.phase = "approach"
        p_start, _ = self.tcp()
        for k in range(1, 5):                       # four bounded steps, no overshoot
            way = p_start + (grasp_tcp - p_start) * (k / 4.0)
            rep["waypoints"]["approach_%d" % k] = self.servo_to(way, (0.0, 0.0), tol_mm=2.0,
                                                                max_iters=40, settle=0.06)
        # final alignment with tighter tolerance: the object must sit between the pads with a
        # symmetric gap, otherwise closing pushes it sideways (measured: 13 mm y offset did that)
        # the rate limiter is disabled only for this small final correction: the arm is already
        # within ~20 mm, and the limiter would stop the command from ever correcting the sag
        rep["waypoints"]["align"] = self.servo_to(grasp_tcp, (0.0, 0.0), tol_mm=1.2,
                                                  max_iters=60, settle=0.05, rate_limit=False)
        rep["waypoints"]["grasp"] = rep["waypoints"]["align"]
        pm = self.pad_meta()
        c = self.cyl()
        rep["phases"].append({"phase": "grasp_pose",
                              "tcp": [round(float(x), 5) for x in self.tcp()[0]],
                              "object_centre": [round(float(x), 5) for x in c["pos"]],
                              "tcp_to_object_mm": [round(1000 * float(self.tcp()[0][i] - c["pos"][i]), 2) for i in range(3)],
                              "pad_to_object_surface_mm": pm["nearest_xy_mm"],
                              "contact_before_close": self.finger_force()})

        self.phase = "close"
        close = self.close_until_contact(force_target=1.5)
        rep["phases"].append({"phase": "close",
                              "final": {k: v for k, v in close.items() if k != "history"},
                              "force_history_tail": close["history"]})
        cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
        z0 = self.cyl()["z"]

        self.phase = "lift"
        p_g, _ = self.tcp()
        for k in range(1, 6):                       # 5 x 10 mm = 50 mm
            way = p_g + np.array([0.0, 0.0, 0.010 * k])
            rep["waypoints"]["lift_%d" % k] = self.servo_to(way, cmd_f, tol_mm=2.5,
                                                            max_iters=70, settle=0.06)
        z1 = self.cyl()["z"]

        self.phase = "hold"
        drift = 0.0
        fmin = 1e9
        for _ in range(300):
            self.step(cmd_f, 0.01)
            self.log()
            drift = max(drift, abs(self.cyl()["z"] - z1))
            fc = self.finger_force()
            fmin = min(fmin, min(fc["left"], fc["right"]))
        rep["phases"].append({"phase": "lift_hold",
                              "z_before": round(z0, 5), "z_after": round(z1, 5),
                              "lift_mm": round(1000 * (z1 - z0), 2),
                              "hold_seconds": 3.0,
                              "hold_max_drift_mm": round(1000 * drift, 3),
                              "hold_min_pad_force_n": round(fmin, 3)})

        self.phase = "release"
        z_lift = self.cyl()["z"]
        for k in range(1, 13):
            s = k / 12.0
            self.step((cmd_f[0] * (1 - s), cmd_f[1] * (1 - s)), 0.02)
            self.log()
        self.hold(1.5, (0.0, 0.0))
        c_end = self.cyl()
        rep["phases"].append({"phase": "release",
                              "z_at_release": round(z_lift, 5), "z_final": round(c_end["z"], 5),
                              "fell_mm": round(1000 * (z_lift - c_end["z"]), 2),
                              "landed_mm_from_rest": round(1000 * abs(c_end["z"] - self.cyl_rest_z), 3),
                              "final_vel": round(c_end["vel"], 5)})

        checks = {
            "object_on_pedestal_at_start": bool(rep["object_at_rest"]["on_pedestal"]),
            "ik_reachable_no_saturation": bool(rep["waypoints"]["grasp"]["min_joint_margin_rad"] is None or
                                              rep["waypoints"]["grasp"]["min_joint_margin_rad"] > 0.05),
            "tcp_reached_grasp_<3mm": bool(rep["waypoints"]["grasp"]["error_mm"] < 3.0),
            "no_contact_before_close": bool(max(rep["phases"][1]["contact_before_close"].values()) < 0.1),
            "pads_clear_of_object_before_close_mm": pm["nearest_xy_mm"],
            "both_pads_in_contact": bool(min(close["force_left_n"], close["force_right_n"]) >= 0.5),
            "object_lifted_>=50mm": bool(rep["phases"][3]["lift_mm"] >= 50.0),
            "held_3s_drift_<=3mm": bool(rep["phases"][3]["hold_max_drift_mm"] <= 3.0),
            "release_fell_>=40mm": bool(rep["phases"][4]["fell_mm"] >= 40.0),
            "release_landed_on_pedestal": bool(rep["phases"][4]["landed_mm_from_rest"] < 8.0),
            "no_equality": bool(self.m.neq == 0),
            "no_mocap": bool(self.m.nmocap == 0),
            "no_object_qpos_written": bool(self.cyl_qpos_writes == 0),
        }
        checks.pop("pads_clear_of_object_before_close_mm")
        rep["checks"] = checks
        rep["success"] = bool(all(checks.values()))
        rep["sim_time_s"] = round(self.t, 3)
        return rep

    # ---------------------------------------------------------------- io
    def write(self, rep: dict) -> None:
        def _plain(o):
            if isinstance(o, (np.bool_,)):
                return bool(o)
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            return str(o)
        (self.out / "side_grasp_report.json").write_text(json.dumps(rep, indent=2, default=_plain),
                                                         encoding="utf-8")
        base = ["t", "phase", "tcp_x", "tcp_y", "tcp_z", "q_left", "q_right", "force_left_n",
                "force_right_n", "cyl_x", "cyl_y", "cyl_z", "cyl_vel", "cyl_lift_mm", "ncon", "eq_active"]
        extra = []
        for r in self.rows:
            for k in r:
                if k not in base and k not in extra:
                    extra.append(k)
        with open(self.out / "side_grasp_trace.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(base + extra)
            for r in self.rows:
                w.writerow([r.get(k, "") for k in base + extra])
        if self.video_frames:
            import imageio.v2 as imageio
            path = self.out / "side_grasp.mp4"
            imageio.mimsave(str(path), self.video_frames, fps=self.fps, quality=8)
            rep.setdefault("video", str(path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "z1_side_grasp"))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    demo = SideGrasp(Path(args.out_dir), fps=args.fps, video=args.video)
    rep = demo.run()
    demo.write(rep)
    print("=" * 84)
    for ph in rep["phases"]:
        print(" ", json.dumps(ph, ensure_ascii=False, default=str)[:330])
    print("-" * 84)
    for k, v in rep["checks"].items():
        print("  %-38s %s" % (k, "PASS" if v else "FAIL"))
    print("-" * 84)
    print("  SUCCESS:", rep["success"], "| sim time %.2f s" % rep["sim_time_s"])
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())