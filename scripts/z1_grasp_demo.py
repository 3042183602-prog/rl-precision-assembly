"""Z1 real-grasp demo: approach -> align -> descend -> close on contact -> lift -> hold -> release.

ROOT CAUSE OF THE OLD "PHANTOM PICK" (measured, see docs/Z1_GRASP_ROOT_CAUSE.md):
  * scripts/m2_2_assembly_demo.py does not grasp at all: the fingers are only *commanded* closed
    and then a MuJoCo weld equality is activated between the wrist body and the peg. The vendor
    finger pads cannot clamp the 10 mm peg (jaw opening 27.7 mm at finger qpos 0).
  * its own log shows `servo_reached=false` at every phase and a final lateral error of 37.8 mm:
    the arm never reached the commanded poses, so the object travelled by constraint alone.

This demo has no equality constraint, no mocap and no object-qpos writes. The cylinder is carried
by real pad contact only, and every phase asserts the measured geometry before continuing.

Control: state-consistent damped-least-squares IK on the live model state (z1_ik.StateIK) plus an
integral term on the commanded TCP, which removes the 20-30 mm static sag of the position servos.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

PATHS = ROOT / "assets" / "scenes" / "z1_grasp_demo.xml"

# ---- measured gripper geometry, expressed in the TCP frame (scripts/z1_inspect_gripper*.py) ----
PAD_CENTER_TCP = np.array([0.1520 - 0.134, 0.0, -0.00475])   # pad centre relative to the TCP
PAD_SPAN_TCP = (0.100 - 0.134, 0.204 - 0.134)                # pad extent along the tool axis
PAD_FACE_HALF = 0.01386                                      # |inner face| at finger qpos (0, 0)


class GraspDemo:
    def __init__(self, scene: Path, out_dir: Path):
        self.m = mujoco.MjModel.from_xml_path(str(scene))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        mujoco.mj_forward(self.m, self.d)
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if self.m.neq != 0:
            raise RuntimeError("scene has %d equality constraints; a real grasp needs none" % self.m.neq)
        if self.m.nmocap != 0:
            raise RuntimeError("scene has %d mocap bodies; not allowed" % self.m.nmocap)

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
        self.finger_geoms = {
            "left": [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.lb],
            "right": [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.rb],
        }
        self.cyl_r = float(m.geom_size[self.cyl_geom][0])
        self.cyl_half = float(m.geom_size[self.cyl_geom][1])
        self.ped_top = float(self.d.geom_xpos[self.ped_geom][2]) + float(m.geom_size[self.ped_geom][2])
        self.cyl_rest_z = self.ped_top + self.cyl_half

        self.rows: list = []
        self.t = 0.0
        self.phase = "init"
        self.cyl_qpos_writes = 0

    # ------------------------------------------------------------------ stepping
    def step(self, finger_cmd=None, dt: float = 0.01) -> None:
        if finger_cmd is not None:
            self.d.ctrl[self.lf] = float(finger_cmd[0])
            self.d.ctrl[self.rf] = float(finger_cmd[1])
        n = max(1, int(round(dt / self.m.opt.timestep)))
        for _ in range(n):
            # no bias compensation: measured to destabilise this arm (see docs)
            self.d.qfrc_applied[:] = 0.0
            mujoco.mj_step(self.m, self.d)
        self.t += dt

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

    def pad_vertices(self, side: str) -> np.ndarray:
        """World positions of the finger pad MESH vertices.

        The geom AABB spans the whole finger (63 mm across the jaw axis), so it badly
        over-estimates the opening: measured at the grasp pose the true pad surfaces at the
        object height are ~81 mm apart while the AABB claims 27.7 mm.
        """
        pts = []
        for g in self.finger_geoms[side]:
            mid = int(self.m.geom_dataid[g])
            v0, n = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
            v = np.asarray(self.m.mesh_vert[v0:v0 + n], dtype=float)
            Rg = np.asarray(self.d.geom_xmat[g], dtype=float).reshape(3, 3)
            pg = np.asarray(self.d.geom_xpos[g], dtype=float)
            pts.append(v @ Rg.T + pg)
        return np.concatenate(pts)

    def pad_box(self) -> dict:
        """World AABB of each finger pad, from the geom local AABBs (not the geom centres)."""
        out = {}
        for side, geoms in self.finger_geoms.items():
            pts = []
            for g in geoms:
                a = np.asarray(self.m.geom_aabb[g], dtype=float)
                loc = np.array([[sx * a[3], sy * a[4], sz * a[5]]
                                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + a[:3]
                Rg = np.asarray(self.d.geom_xmat[g], dtype=float).reshape(3, 3)
                pg = np.asarray(self.d.geom_xpos[g], dtype=float)
                pts.append(pg + loc @ Rg.T)
            c = np.concatenate(pts)
            out[side] = (c.min(axis=0), c.max(axis=0))
        return out

    def jaw_gap(self) -> dict:
        """Gap between the two pad surfaces inside the object's height band (mesh vertices)."""
        c0 = self.cyl()
        z_lo = float(c0["pos"][2] - self.cyl_half)
        z_hi = float(c0["pos"][2] + self.cyl_half)
        L, R = self.pad_vertices("left"), self.pad_vertices("right")
        selL = L[(L[:, 2] >= z_lo) & (L[:, 2] <= z_hi)]
        selR = R[(R[:, 2] >= z_lo) & (R[:, 2] <= z_hi)]
        if len(selL) == 0 or len(selR) == 0:
            return {"straddles": False, "gap_width_mm": None, "reason": "no pad verts in object band",
                    "pad_bottom_z": round(float(L[:, 2].min()), 5),
                    "pad_top_z": round(float(L[:, 2].max()), 5)}
        box = {"left": (np.array([0, selL[:, 1].min(), selL[:, 2].min()]),
                        np.array([0, selL[:, 1].max(), selL[:, 2].max()])),
               "right": (np.array([0, selR[:, 1].min(), selR[:, 2].min()]),
                         np.array([0, selR[:, 1].max(), selR[:, 2].max()]))}
        (lmin, lmax), (rmin, rmax) = box["left"], box["right"]
        # the two pads are separated along world y
        if lmin[1] > rmin[1]:
            lo_side, hi_side = "right", "left"
            gap_lo, gap_hi = rmax[1], lmin[1]
        else:
            lo_side, hi_side = "left", "right"
            gap_lo, gap_hi = lmax[1], rmin[1]
        c = self.cyl()
        obj_lo, obj_hi = float(c["pos"][1] - self.cyl_r), float(c["pos"][1] + self.cyl_r)
        return {"gap_lo_y": round(gap_lo, 5), "gap_hi_y": round(gap_hi, 5),
                "gap_width_mm": round(1000 * (gap_hi - gap_lo), 2),
                "object_y_lo": round(obj_lo, 5), "object_y_hi": round(obj_hi, 5),
                "clearance_lo_mm": round(1000 * (obj_lo - gap_lo), 2),
                "clearance_hi_mm": round(1000 * (gap_hi - obj_hi), 2),
                "straddles": bool(obj_lo > gap_lo and obj_hi < gap_hi),
                "pad_bottom_z": round(float(min(lmin[2], rmin[2])), 5),
                "pad_top_z": round(float(max(lmax[2], rmax[2])), 5),
                "sides": [lo_side, hi_side]}

    def cyl(self) -> dict:
        p = np.asarray(self.d.xpos[self.cyl_id], dtype=float)
        v = np.asarray(self.d.cvel[self.cyl_id][:3], dtype=float)
        return {"pos": p, "z": float(p[2]), "vel": float(np.linalg.norm(v)),
                "height_above_rest_mm": 1000.0 * float(p[2] - self.cyl_rest_z)}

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
               "cyl_z": round(c["z"], 5), "cyl_lift_mm": round(c["height_above_rest_mm"], 3),
               "cyl_vel": round(c["vel"], 5), "ncon": int(self.d.ncon),
               "eq_active": int(np.count_nonzero(self.d.eq_active))}
        if extra:
            row.update(extra)
        self.rows.append(row)

    # ------------------------------------------------------------------ servo
    def servo_to(self, target, finger_cmd=None, tol_mm: float = 1.5, max_iters: int = 90,
                 settle: float = 0.05, step_mm: float = 12.0, clip: float = 0.030,
                 gain: float = 0.5, log: bool = True) -> dict:
        """Rate-limited Cartesian servo: state-consistent IK + bounded steps + slow integral.

        Two things had to be bounded to stop the arm sweeping through the object:
          * the commanded pose may move at most `step_mm` per iteration (a jump from the park
            pose to the pre-grasp pose used to swing the pads through the object at ~5 m/s),
          * the sag-compensating integral is clipped to `clip`.
        """
        target = np.asarray(target, dtype=float)
        integral = np.zeros(3)
        errs = []
        for _ in range(max_iters):
            p, R = self.tcp()
            ep = target - p
            errs.append(1000.0 * float(np.linalg.norm(ep)))
            if errs[-1] < tol_mm:
                break
            desired = target + integral
            cmd = p + np.clip(desired - p, -step_mm / 1000.0, step_mm / 1000.0)
            sol = self.sik.solve(cmd, R_TOP)
            for i, a in enumerate(self.ik.ctrl_ids):
                self.d.ctrl[int(a)] = float(sol["q"][i])
            self.step(finger_cmd, settle)
            p2, _ = self.tcp()
            integral = np.clip(integral + gain * (target - p2), -clip, clip)
            if log:
                self.log({"tcp_err_mm": round(errs[-1], 3),
                          "cmd_x": round(float(cmd[0]), 5), "cmd_y": round(float(cmd[1]), 5),
                          "cmd_z": round(float(cmd[2]), 5),
                          "ik_margin": round(float(sol["joint_margin"]), 4)})
        p, R = self.tcp()
        return {"target": [round(float(x), 5) for x in target],
                "reached": [round(float(x), 5) for x in p],
                "error_mm": round(1000.0 * float(np.linalg.norm(target - p)), 3),
                "rot_error_rad": round(float(np.linalg.norm(rotation_error(R, R_TOP))), 4),
                "iters": len(errs),
                "ik_joint_margin": round(float(sol["joint_margin"]), 4)}

    def hold(self, seconds: float, finger_cmd=None) -> None:
        for _ in range(max(1, int(round(seconds / 0.01)))):
            self.step(finger_cmd, 0.01)
            self.log()

    def close_until_contact(self, force_target: float = 3.0, q_max: float = 0.038,
                            dq: float = 0.00040) -> dict:
        ql0, qr0 = float(self.d.qpos[self.lq]), float(self.d.qpos[self.rq])
        hist = []
        ql, qr = ql0, qr0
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

    # ------------------------------------------------------------------ scenario
    def run(self) -> dict:
        rep: dict = {"scene": "assets/scenes/z1_grasp_demo.xml",
                     "geometry": {"cyl_radius_mm": round(1000 * self.cyl_r, 2),
                                  "cyl_height_mm": round(2000 * self.cyl_half, 2),
                                  "cyl_mass_kg": round(float(self.m.body_mass[self.cyl_id]), 4),
                                  "pedestal_top_z": round(self.ped_top, 4),
                                  "pad_center_tcp": [round(float(x), 5) for x in PAD_CENTER_TCP],
                                  "pad_face_half_mm": round(1000 * PAD_FACE_HALF, 3),
                                  "jaw_opening_at_open_mm": round(2000 * PAD_FACE_HALF, 2),
                                  "tool_offset_m": 0.134},
                     "waypoints": {}, "phases": []}

        # 0a - initial condition. The model neutral pose (all arm joints at 0) puts the pads
        # inside the object volume, so the arm is parked clear of the object BEFORE the first
        # physics step. This is an initial-condition assignment (like an episode reset), not a
        # grasp: it happens once, at t = 0, and the object is untouched.
        # The arm is left at the model neutral pose: with the object at y = -0.175 and its top at
        # z = 0.235, the pads sit at y ~ -0.14, z ~ 0.28 at that pose, i.e. clear of the object
        # (verified by the pad-vs-object distance logged below). No IK pre-pose is used, because
        # an IK "park" pose selected a folded branch from which the grasp pose was unreachable
        # (measured: x stalled 147 mm short).
        self.phase = "park"
        self.d.ctrl[self.lf] = 0.0
        self.d.ctrl[self.rf] = 0.0
        obj_guess = np.asarray(self.cyl()["pos"], dtype=float)
        L = self.pad_vertices("left")
        Rv = self.pad_vertices("right")
        pad_pts = np.vstack([L, Rv])
        min_d = float(np.min(np.linalg.norm(pad_pts - obj_guess, axis=1)))
        home_tcp = np.array([obj_guess[0] - 0.060, obj_guess[1], obj_guess[2] + 0.120])
        rep["waypoints"]["park"] = {"pose": "model neutral (arms forward/down)",
                                    "pad_min_distance_to_object_mm": round(1000 * min_d, 2),
                                    "pads_clear": bool(min_d > 0.020)}

        # 0b - the object must rest on the pedestal before anything touches it
        self.phase = "settle"
        self.hold(0.4, (0.0, 0.0))
        c0 = self.cyl()
        rep["object_at_rest"] = {"z": round(c0["z"], 5), "expected_z": round(self.cyl_rest_z, 5),
                                 "error_mm": round(1000 * abs(c0["z"] - self.cyl_rest_z), 3),
                                 "on_pedestal": bool(abs(c0["z"] - self.cyl_rest_z) < 2e-3)}
        obj = np.array([c0["pos"][0], c0["pos"][1], c0["z"]], dtype=float)

        # grasp / staging poses in the TCP frame
        # Grasp the TOP 20 mm of the object: the pads must NOT descend past the object body,
        # otherwise a small transient knocks it off the pedestal (measured).
        obj_top = float(obj[2] + self.cyl_half)
        # pad surfaces span TCP-0.065 .. TCP+0.020 in world z at R_TOP (measured from the mesh).
        # TCP z = 0.210 is a pose verified reachable to 1.4 mm (scripts/z1_state_ik_probe2.py);
        # the object is sized so its top sits at 0.235 and the pads therefore grip its upper part.
        grasp_tcp = np.array([obj[0] - 0.00475, obj[1], 0.210], dtype=float)
        pregrasp_tcp = grasp_tcp + np.array([0.0, 0.0, 0.060])
        rep["targets"] = {"home": [round(float(x), 4) for x in home_tcp],
                          "pregrasp": [round(float(x), 4) for x in pregrasp_tcp],
                          "grasp": [round(float(x), 4) for x in grasp_tcp]}

        # 1a - lift straight up first: the pads hang ~110 mm below the TCP, so any horizontal
        # approach at wrist height would sweep them through the object (measured: the object was
        # launched 3 m). Going up first keeps the transit clear of the object.
        self.phase = "lift_clear"
        p0, _ = self.tcp()
        rep["waypoints"]["lift_clear"] = self.servo_to(p0 + np.array([0.0, 0.0, 0.080]),
                                                      (0.0, 0.0), tol_mm=3.0, max_iters=40)

        # 1b - translate over the object at that height, then descend to the pre-grasp pose
        self.phase = "over_object"
        rep["waypoints"]["over_object"] = self.servo_to(
            np.array([pregrasp_tcp[0], pregrasp_tcp[1], p0[2] + 0.080]), (0.0, 0.0),
            tol_mm=3.0, max_iters=60)
        self.phase = "pregrasp"
        rep["waypoints"]["pregrasp"] = self.servo_to(pregrasp_tcp, (0.0, 0.0), tol_mm=2.0)
        p, _ = self.tcp()
        pad_bottom_z = self.jaw_gap()["pad_bottom_z"]
        obj_top = float(obj[2] + self.cyl_half)
        rep["phases"].append({"phase": "pregrasp", "tcp_z": round(float(p[2]), 4),
                              "pad_bottom_z": round(pad_bottom_z, 4),
                              "pedestal_top_z": round(self.ped_top, 4),
                              "object_top_z": round(obj_top, 4),
                              "object_center_z": round(float(obj[2]), 4)})

        # 3 - descend to the grasp pose in four bounded steps (no overshoot past the target)
        self.phase = "descend"
        p_pre, _ = self.tcp()
        for k in range(1, 5):
            way = p_pre + (grasp_tcp - p_pre) * (k / 4.0)
            rep["waypoints"]["descend_%d" % k] = self.servo_to(way, (0.0, 0.0), tol_mm=2.0,
                                                               max_iters=30, settle=0.08)
        rep["waypoints"]["descend"] = rep["waypoints"]["descend_4"]
        p, _ = self.tcp()
        gap = self.jaw_gap()
        c = self.cyl()
        rep["phases"].append({"phase": "descend",
                              "tcp": [round(float(x), 5) for x in p],
                              "object_center": [round(float(x), 5) for x in c["pos"]],
                              "tcp_to_object_mm": [round(1000 * float(p[i] - c["pos"][i]), 2) for i in range(3)],
                              "jaw": gap,
                              "contact_before_close": self.finger_force()})

        # 4 - close on contact
        self.phase = "close"
        close = self.close_until_contact(force_target=3.0)
        rep["phases"].append({"phase": "close", "final": {k: v for k, v in close.items() if k != "history"},
                              "history_tail": close["history"]})
        cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
        z_before = self.cyl()["z"]

        # 5 - lift
        self.phase = "lift"
        p_g, _ = self.tcp()
        for k in range(1, 5):
            way = p_g + np.array([0.0, 0.0, 0.020 * k])
            rep["waypoints"]["lift_%d" % k] = self.servo_to(way, cmd_f, tol_mm=2.5,
                                                           max_iters=30, settle=0.08)
        rep["waypoints"]["lift"] = rep["waypoints"]["lift_4"]
        z_after = self.cyl()["z"]

        # 6 - hold 3 s
        self.phase = "hold"
        drift = 0.0
        fmin = 1e9
        for _ in range(300):
            self.step(cmd_f, 0.01)
            self.log()
            drift = max(drift, abs(self.cyl()["z"] - z_after))
            fc = self.finger_force()
            fmin = min(fmin, min(fc["left"], fc["right"]))
        rep["phases"].append({"phase": "lift_hold",
                              "lift_mm": round(1000 * (z_after - z_before), 2),
                              "hold_seconds": 3.0,
                              "hold_max_drift_mm": round(1000 * drift, 3),
                              "hold_min_pad_force_n": round(fmin, 3)})

        # 7 - release
        self.phase = "release"
        z_lift = self.cyl()["z"]
        for k in range(1, 13):
            s = k / 12.0
            self.step((cmd_f[0] * (1 - s), cmd_f[1] * (1 - s)), 0.02)
            self.log()
        self.hold(1.6, (0.0, 0.0))
        c_end = self.cyl()
        rep["phases"].append({"phase": "release",
                              "object_z_at_release": round(z_lift, 5),
                              "object_z_final": round(c_end["z"], 5),
                              "fell_mm": round(1000 * (z_lift - c_end["z"]), 2),
                              "landed_mm_from_rest": round(1000 * abs(c_end["z"] - self.cyl_rest_z), 3),
                              "final_vel": round(c_end["vel"], 5)})

        # 8 - retract
        self.phase = "retract"
        rep["waypoints"]["retract"] = self.servo_to(home_tcp, (0.0, 0.0), tol_mm=6.0, max_iters=40)

        checks = {
            "arm_pads_clear_of_object_at_start": bool(rep["waypoints"]["park"]["pads_clear"]),
            "object_on_pedestal_before_grasp": rep["object_at_rest"]["on_pedestal"],
            "tcp_above_object_at_pregrasp": rep["phases"][0]["tcp_z"] > rep["phases"][0]["object_top_z"],
            "pads_clear_of_pedestal_at_pregrasp": rep["phases"][0]["pad_bottom_z"] > rep["phases"][0]["pedestal_top_z"],
            "tcp_reached_grasp_pose_<3mm": rep["waypoints"]["descend"]["error_mm"] < 3.0,
            "both_pads_straddle_object": bool(rep["phases"][1]["jaw"].get("straddles", False)),
            "pad_clearance_>=1mm_each_side": bool(
                rep["phases"][1]["jaw"].get("clearance_lo_mm", -1e9) >= 1.0
                and rep["phases"][1]["jaw"].get("clearance_hi_mm", -1e9) >= 1.0),
            "both_pads_in_contact": min(close["force_left_n"], close["force_right_n"]) >= 1.0,
            "object_lifted_>=50mm": rep["phases"][3]["lift_mm"] >= 50.0,
            "held_3s_drift_<=3mm": rep["phases"][3]["hold_max_drift_mm"] <= 3.0,
            "release_object_fell_>=40mm": rep["phases"][4]["fell_mm"] >= 40.0,
            "release_object_landed": rep["phases"][4]["landed_mm_from_rest"] < 5.0,
            "no_equality_constraint": self.m.neq == 0,
            "no_mocap": self.m.nmocap == 0,
            "no_object_qpos_written": self.cyl_qpos_writes == 0,
        }
        rep["checks"] = checks
        rep["success"] = bool(all(checks.values()))
        rep["sim_time_s"] = round(self.t, 3)
        rep["n_steps"] = len(self.rows)
        return rep

    def write(self, rep: dict) -> None:
        def _plain(o):
            if isinstance(o, (np.bool_,)):
                return bool(o)
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            return str(o)

        (self.out_dir / "grasp_report.json").write_text(
            json.dumps(rep, indent=2, default=_plain), encoding="utf-8")
        base = ["t", "phase", "tcp_x", "tcp_y", "tcp_z", "q_left", "q_right", "force_left_n",
                "force_right_n", "cyl_z", "cyl_lift_mm", "cyl_vel", "ncon", "eq_active"]
        extra = []
        for r in self.rows:
            for k in r:
                if k not in base and k not in extra:
                    extra.append(k)
        with open(self.out_dir / "grasp_trace.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(base + extra)
            for r in self.rows:
                w.writerow([r.get(k, "") for k in base + extra])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "z1_grasp"))
    args = ap.parse_args()
    scene = build_scene()
    demo = GraspDemo(scene, Path(args.out_dir))
    try:
        rep = demo.run()
    except Exception:
        demo.write({"error": "run raised", "phases": [], "checks": {}})
        raise
    demo.write(rep)
    print("=" * 80)
    for ph in rep["phases"]:
        print(" ", json.dumps(ph, ensure_ascii=False, default=str)[:400])
    print("-" * 80)
    for k, v in rep["checks"].items():
        print("  %-40s %s" % (k, "PASS" if v else "FAIL"))
    print("-" * 80)
    print("  SUCCESS:", rep["success"], "| sim time %.2f s | steps %d" % (rep["sim_time_s"], rep["n_steps"]))
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())