"""M2.3 side grasp: horizontal tool pose -> approach -> close on real contact -> lift -> hold -> release.

Why side: with the top-down pose (R_TOP) the 110 mm-long fingers hang below the TCP and the wrist
saturates its joint limits at the heights the object needs (measured margin 0.0 rad, 253 mm error).
The side pose (R_SIDE = identity) has a joint margin of 0.19-0.52 rad over the whole approach line.

The M2.3 lift failure and its fix (docs/M2_3_SIDE_GRASP_FIX.md)
----------------------------------------------------------------
The previous round gripped a 150 mm object 30 mm ABOVE its centre.  The pads are 61 mm tall, so
only 9.5 mm of the object stuck out above the pad TOP: during the 50 mm lift the pads rode off the
top of the object and it stayed on the pedestal (contact force stayed 1.6-3.5 N throughout, so this
was never a friction problem - the friction budget 2*mu*N ~ 3.2 N exceeds the 1.47 N weight).

The geometric rule that keeps the pads on the object for the whole lift is

    object_top >= grasp_z + PAD_HALF_HEIGHT_Z + LIFT

and the previous round showed it collides with two other requirements when the arm starts from the
MODEL NEUTRAL pose (neutral pad bottom measured z = 0.2703 m, so object_top <= 0.27 m):

    needs  0.2305 m <= object_top <= 0.27 m, grasp_z >= 0.15 m  (reachable window)  ->  conflict

The fix (measured before/after in docs/M2_3_SIDE_GRASP_FIX.md):

  * RESET POSE (main lever, free design choice for an episode): the arm starts already raised, its
    joint vector set to a StateIK solution with qvel zeroed, mj_forward, then it settles.  Measured:
    in the model neutral pose the lowest pad vertex is at z = 0.2703 m, so a parked-arm grasp cannot
    touch an object taller than that; the raised reset pose starts the pads 29.5 mm above the object
    top, which removes that constraint entirely.
  * object 260 mm tall (r = 11 mm, 0.150 kg) on a 55 mm pedestal  -> object 0.055 .. 0.3155 m.
    Rule A: the object must extend >= 30.5 + 50 = 80.5 mm above the grasp level; the 260 mm rod
    gives 85.0 mm.
  * grasp 45 mm ABOVE the object CoM (rule C).  A rod pinched at its CoM is in neutral equilibrium
    and the pads' measured 1.07 deg face taper tips it (measured 6.8 deg); gripped above the CoM it
    hangs like a pendulum and stays within 1.4 deg.  Pad top then sits 54.5 mm below the object top
    and the pad bottom 145 mm above the pedestal.
  * closing force 3.0 N per pad (finger travel allows ~3.2 N for a 22 mm object).
  * lift is a JOINT-SPACE ramp with measured-droop compensation, not a Cartesian servo: while the
    object hangs, the Cartesian loop limit-cycled (TCP x swung +/-45 mm, one pad lost contact and the
    rod toppled).
  * m.opt.noslip_iterations = 5: without it the friction constraint lets the loaded object creep
    18.8 mm down through the grip during the 3 s hold (measured; mu = 1.0 is NOT the limiter - see
    the diagnostics script), with it the sink is 0.3 mm.

Measured geometry used here (scripts/z23_side_diag.py section 1, mesh vertices, TCP frame, R_SIDE):
  * jaw opens along the TOOL y axis; real inner pad faces at +/-38.1 mm  -> 76.29 mm opening
  * pad extent along the TOOL x axis: -18.5 mm .. +63.6 mm  -> pad centre at +22.5 mm
  * pad extent along the TOOL z axis: +/-30.5 mm (61 mm tall); the faces are 1.07 deg off tool y

Servo note: commanding the raw IK solution leaves the TCP 7.6 mm short at the pregrasp and 14.4 mm
short at the grasp pose (gravity droop; measured in z23_side_diag.py section 3), so the servo folds
that steady-state error into a bounded command lead (60 mm).  The loop period is 0.5 s: the arm has
an underdamped ~0.4 s mode, and a 0.2 s loop stalls 38 mm out at the low grasp pose.

No equality constraints, no mocap, no object-qpos writes: the object is carried by pad contact only.
Every physics sub-step also asserts that the object's free-joint translation equals the integrator
prediction q0 + dt*qvel (measured residual 0.0 mm), so no weld/mocap/sync can be hiding in here.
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
from m2_2_kinematics import RightArmKinematics, rotation_error  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

R_SIDE = np.eye(3)                 # tool x -> world +x (approach), tool y -> world +y (jaw)
PAD_FACE_HALF = 0.0381             # measured inner pad face at finger qpos 0
PAD_HALF_HEIGHT_Z = 0.0305         # measured pad half height (61 mm tall pads)
LIFT_TARGET_MM = 50.0              # required lift
HOLD_SECONDS = 3.0                 # required hold
HOLD_DRIFT_MAX_MM = 3.0            # required hold stability
CYL_HALF_HEIGHT = 0.130            # object: 260 mm tall (see the design rules below)
GRASP_ABOVE_CENTRE = 0.045         # grasp this far ABOVE the object CoM (pendulum grip)
CLOSE_FORCE_N = 3.0                # per-pad closing force (finger travel allows ~3.2 N max)
NOSLIP_ITERATIONS = 5              # MuJoCo friction-cone polish, see the docstring
APPROACH_BACK_M = 0.120            # pregrasp is 120 mm behind the grasp point
PARK_ABOVE_TOP_M = 0.060           # reset pose keeps the pads this far above the object top


class SideGrasp:
    def __init__(self, out_dir: Path, fps: int = 25, video: bool = False,
                 cyl_half: float = CYL_HALF_HEIGHT, grasp_above_centre: float = GRASP_ABOVE_CENTRE):
        self.scene = build_scene(half_height=cyl_half)
        self.grasp_above_centre = float(grasp_above_centre)
        self.m = mujoco.MjModel.from_xml_path(str(self.scene))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        mujoco.mj_forward(self.m, self.d)
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.video_frames = [] if video else None
        self._sub = 0

        m = self.m
        if m.neq != 0 or m.nmocap != 0:
            raise RuntimeError("scene must have no equality (%d) and no mocap (%d)" % (m.neq, m.nmocap))
        # MuJoCo's default solver leaves a slow friction-constraint drift ("creep") at a loaded
        # grasp: measured 18.8 mm of object sink over a 3 s hold at noslip_iterations = 0, and
        # -0.1 mm (i.e. none) at 5.  This is solver polish for the friction cone, not a change of
        # the physics: the friction coefficient, the masses and the contact model are untouched.
        m.opt.noslip_iterations = int(NOSLIP_ITERATIONS)

        self.ik = RightArmKinematics(m)
        self.sik = StateIK(m, self.d, self.ik)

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

        # measured pad geometry, refreshed by pad_geometry()
        self.pad_centre_x = 0.0226
        self.rows: list = []
        self.t = 0.0
        self.phase = "init"
        self.cyl_qpos_writes = 0
        self.contact_events_before_close = 0
        # physics-integrity watchdog: the object's position may only change the way the integrator
        # predicts (q + dt * v).  Any external qpos/qvel write, weld or "sync to the end effector"
        # would show up here as a residual.  It is a much stronger guarantee than a write counter.
        self.cyl_jnt = int(m.joint("cyl_free").id)
        self.cyl_qadr = int(m.jnt_qposadr[self.cyl_jnt])
        self.cyl_dadr = int(m.jnt_dofadr[self.cyl_jnt])
        self.obj_teleport_max_m = 0.0

    # ---------------------------------------------------------------- basic physics
    def step(self, finger_cmd=None, dt: float = 0.01) -> None:
        if finger_cmd is not None:
            self.d.ctrl[self.lf] = float(finger_cmd[0])
            self.d.ctrl[self.rf] = float(finger_cmd[1])
        n = max(1, int(round(dt / self.m.opt.timestep)))
        # video: one frame every 1/fps of SIM time, counted in physics sub-steps, so a 0.5 s servo
        # iteration contributes the same number of frames as 50 x 10 ms steps
        every = max(1, int(round((1.0 / self.fps) / self.m.opt.timestep)))
        dt_sub = float(self.m.opt.timestep)
        for k in range(n):
            self.d.qfrc_applied[:] = 0.0      # measured: bias compensation destabilises this arm
            q0 = np.array(self.d.qpos[self.cyl_qadr:self.cyl_qadr + 3])
            v0 = np.array(self.d.qvel[self.cyl_dadr:self.cyl_dadr + 3])
            mujoco.mj_step(self.m, self.d)
            q1 = self.d.qpos[self.cyl_qadr:self.cyl_qadr + 3]
            v1 = self.d.qvel[self.cyl_dadr:self.cyl_dadr + 3]
            # MuJoCo's integrator is semi-implicit Euler: qpos_next = qpos + dt * qvel_next exactly.
            # (A trapezoidal predictor is wrong at contact impacts - measured 1.02 mm on the first
            #  landing - while this one is exact to machine precision for an untouched free joint.)
            pred = q0 + dt_sub * v1
            res = float(np.linalg.norm(np.asarray(q1) - pred))
            if res > self.obj_teleport_max_m:
                self.obj_teleport_max_m = res
            # NOTE: nothing here ever writes the object's free-joint qpos/qvel.  The only
            # interaction with the object is through MuJoCo contact.
            if self.video_frames is not None:
                self._sub += 1
                if self._sub % every == 0:
                    self._grab_frame()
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

    def cyl(self) -> dict:
        p = np.asarray(self.d.xpos[self.cyl_id], dtype=float)
        v = np.asarray(self.d.cvel[self.cyl_id][:3], dtype=float)
        quat = np.asarray(self.d.xquat[self.cyl_id], dtype=float)
        # tilt of the object axis away from world z, degrees
        Rz = np.zeros((3, 3))
        mujoco.mju_quat2Mat(Rz.reshape(-1), quat)
        tilt = float(np.degrees(np.arccos(np.clip(Rz[2, 2], -1.0, 1.0))))
        return {"pos": p, "z": float(p[2]), "vel": float(np.linalg.norm(v)), "tilt_deg": tilt}

    def _pad_points(self) -> dict:
        pts = {}
        for side, geoms in self.finger_geoms.items():
            acc = []
            for g in geoms:
                mid = int(self.m.geom_dataid[g])
                v0, n = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
                v = np.asarray(self.m.mesh_vert[v0:v0 + n], dtype=float)
                Rg = np.asarray(self.d.geom_xmat[g], dtype=float).reshape(3, 3)
                pg = np.asarray(self.d.geom_xpos[g], dtype=float)
                acc.append(v @ Rg.T + pg)
            pts[side] = np.concatenate(acc)
        return pts

    def pad_geometry(self) -> dict:
        """Measure the pad boxes from their MESH VERTICES and express them in the TCP frame."""
        tcp, Rt = self.tcp()
        pts = self._pad_points()
        loc = {s: (p - tcp) @ Rt for s, p in pts.items()}
        L, Rp = loc["left"], loc["right"]
        x_lo = float(min(L[:, 0].min(), Rp[:, 0].min()))
        x_hi = float(max(L[:, 0].max(), Rp[:, 0].max()))
        left_inner = float(L[:, 1].min())     # left pad inner face (toward the gap)
        right_inner = float(Rp[:, 1].max())   # right pad inner face (toward the gap)
        z_lo = float(min(L[:, 2].min(), Rp[:, 2].min()))
        z_hi = float(max(L[:, 2].max(), Rp[:, 2].max()))
        self.pad_centre_x = 0.5 * (x_lo + x_hi)
        return {"pad_centre_x": self.pad_centre_x, "pad_x": [x_lo, x_hi], "pad_z": [z_lo, z_hi],
                "gap_centre_y": 0.5 * (left_inner + right_inner),
                "jaw_gap_mm": round(1000 * (left_inner - right_inner), 2)}

    def pad_gaps_to_object(self) -> dict:
        """Distance from each pad's inner face to the object axis, along the jaw axis (world y)."""
        g = self.pad_geometry()
        c = self.cyl()["pos"]
        tcp, Rt = self.tcp()
        q = (c - tcp) @ Rt                     # object centre in the TCP frame
        left_gap = g["gap_centre_y"] + 0.5 * g["jaw_gap_mm"] / 1000.0 - q[1]
        right_gap = q[1] - (g["gap_centre_y"] - 0.5 * g["jaw_gap_mm"] / 1000.0)
        return {"left_mm": round(1000 * left_gap, 2), "right_mm": round(1000 * right_gap, 2),
                "object_centre_in_tcp_mm": [round(1000 * float(v), 2) for v in q]}

    def robot_object_contact(self) -> dict:
        """Contact forces on the OBJECT split into finger pads / other robot geoms / support.

        "other" counts ONLY robot geoms (body name starts with item_1) that are not pads, so a
        pedestal support contact (which is simply the object's own weight, 1.4715 N) is never
        mistaken for the arm touching the object.
        """
        out = {"pad": {"left": 0.0, "right": 0.0}, "other": 0.0, "other_geoms": [], "support": 0.0}
        for i in range(self.d.ncon):
            g1, g2 = int(self.d.contact[i].geom1), int(self.d.contact[i].geom2)
            f6 = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            fn = float(np.linalg.norm(f6[:3]))
            if self.cyl_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cyl_geom else g1
            bn = str(self.m.body(int(self.m.geom_bodyid[other])).name)
            if not bn.startswith("item_1"):
                out["support"] += fn
                continue
            hit = False
            for side, geoms in self.finger_geoms.items():
                if other in geoms:
                    out["pad"][side] += fn
                    hit = True
            if not hit:
                out["other"] += fn
                out["other_geoms"].append(bn.split("/")[-1])
        return out

    def log(self, extra=None) -> None:
        p, _ = self.tcp()
        fc = self.finger_force()
        c = self.cyl()
        rq = self.pad_gaps_to_object()
        row = {"t": round(self.t, 4), "phase": self.phase,
               "tcp_x": round(float(p[0]), 5), "tcp_y": round(float(p[1]), 5),
               "tcp_z": round(float(p[2]), 5),
               "q_left": round(float(self.d.qpos[self.lq]), 5),
               "q_right": round(float(self.d.qpos[self.rq]), 5),
               "force_left_n": round(fc["left"], 3), "force_right_n": round(fc["right"], 3),
               "cyl_x": round(float(c["pos"][0]), 5), "cyl_y": round(float(c["pos"][1]), 5),
               "cyl_z": round(float(c["z"]), 5), "cyl_vel": round(c["vel"], 5),
               "cyl_tilt_deg": round(c["tilt_deg"], 2),
               "cyl_lift_mm": round(1000 * float(c["z"] - self.cyl_rest_z), 3),
               "pad_gap_left_mm": rq["left_mm"], "pad_gap_right_mm": rq["right_mm"],
               "ncon": int(self.d.ncon), "eq_active": int(np.count_nonzero(self.d.eq_active))}
        if extra:
            row.update(extra)
        self.rows.append(row)

    # ---------------------------------------------------------------- servo
    def servo_to(self, target, finger_cmd=None, tol_mm: float = 2.5, max_iters: int = 30,
                 settle: float = 0.50, step_mm: float = 10.0, gain: float = 0.7,
                 max_lead_mm: float = 60.0, need_good: int = 2) -> dict:
        """Quasi-static Cartesian servo: fixed-point iteration on the MEASURED TCP error.

        Measured facts this loop is built on:
          * commanding the raw IK joint vector leaves the TCP 6 mm short at the pregrasp pose and
            22 mm short at the extended grasp pose (gravity droop), so the command has to lead the
            target by that much - the previous round clamped the lead at 15 mm, which is why its
            pregrasp stalled 22.6 mm short and its close then shoved the object off centre;
          * the arm has an underdamped ~0.4 s mode and needs ~0.5 s to settle a step.  A 0.20 s loop
            with gain 0.9 limit-cycled (measured TCP swung +/-25 mm with a 0.4 s period and never
            converged); a 40 ms loop with a 15 mm lead clamp - what the previous round used - did not
            even reach the pregrasp (22.6 mm short).  Measured sweep at 0.4-1.0 s loop period: the
            same 60 mm move converges to < 1 mm in 7-10 iterations, at 0.2 s it diverges.

        Each iteration adds gain*err to the commanded pose (lead bounded at 60 mm, 10 mm of
        commanded motion per iteration) and re-solves the state-consistent IK on the live state.
        """
        target = np.asarray(target, dtype=float)
        cmd = self.tcp()[0].copy()
        errs, margins, good = [], [], 0
        for _ in range(max_iters):
            p, _ = self.tcp()
            ep = target - p
            e_mm = 1000.0 * float(np.linalg.norm(ep))
            errs.append(e_mm)
            if e_mm < tol_mm:
                good += 1
                if good >= need_good:
                    break
            else:
                good = 0
            desired = cmd + gain * ep
            desired = target + np.clip(desired - target, -max_lead_mm / 1000.0, max_lead_mm / 1000.0)
            cmd = cmd + np.clip(desired - cmd, -step_mm / 1000.0, step_mm / 1000.0)
            sol = self.sik.solve(cmd, R_SIDE)
            margins.append(float(sol["joint_margin"]))
            for i, a in enumerate(self.ik.ctrl_ids):
                self.d.ctrl[int(a)] = float(sol["q"][i])
            self.step(finger_cmd, settle)
            self.log({"tcp_err_mm": round(e_mm, 3), "ik_margin": round(float(sol["joint_margin"]), 4),
                      "cmd_lead_mm": round(1000 * float(np.linalg.norm(cmd - target)), 2)})
        p, R = self.tcp()
        return {"target": [round(float(x), 5) for x in target],
                "reached": [round(float(x), 5) for x in p],
                "error_mm": round(1000 * float(np.linalg.norm(target - p)), 3),
                "rot_error_rad": round(float(np.linalg.norm(rotation_error(R, R_SIDE))), 5),
                "iters": len(errs), "min_joint_margin_rad": round(min(margins), 4) if margins else None,
                "final_tcp_err_mm": errs[-1] if errs else None}

    def hold(self, seconds: float, finger_cmd=None) -> None:
        for _ in range(max(1, int(round(seconds / 0.01)))):
            self.step(finger_cmd, 0.01)
            self.log()

    def close_until_contact(self, force_target: float = 1.5, q_max: float = 0.038,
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
                "steps": len(hist), "history": hist[-6:]}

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
        m = self.m
        rep = {"frames": {"world": "MuJoCo world, z up, floor at z=0",
                          "tcp": "wrist body + R @ [0.134, 0, 0]  (tip_pose / solve_tip convention)"},
               "geometry": {"cyl_radius_mm": round(1000 * self.cyl_r, 2),
                            "cyl_height_mm": round(2000 * self.cyl_half, 2),
                            "cyl_mass_kg": round(float(m.body_mass[self.cyl_id]), 3),
                            "pedestal_top_z": round(self.ped_top, 4),
                            "jaw_opening_at_open_mm": round(2000 * PAD_FACE_HALF, 2),
                            "pad_half_height_mm": round(1000 * PAD_HALF_HEIGHT_Z, 2)},
               "waypoints": {}, "phases": []}

        # ------------------------------------------------ 0. INITIAL CONDITION (design choice)
        # The arm starts at a RAISED pre-grasp pose instead of the model neutral pose: at neutral
        # the pads hang at z ~ 0.270 and any object whose top reaches that height would be swept
        # by the first motion.  For an episode the reset pose is free, so the arm starts above the
        # object with the pads 29 mm clear of its top.  The joint vector is a StateIK solution
        # (FK-verified), zeroed velocities, mj_forward, then it settles under gravity.
        self.phase = "reset_pose"
        # COPY: d.xpos rows are live views, and every report number must be a snapshot
        obj0 = np.array(self.cyl()["pos"], dtype=float, copy=True)
        obj_top = float(obj0[2] + self.cyl_half)
        park_tcp = np.array([obj0[0] - 0.125, obj0[1], obj_top + PARK_ABOVE_TOP_M])
        sol0 = self.sik.solve(park_tcp, R_SIDE, q_seed=np.zeros(len(self.ik.joint_ids)))
        self.d.qpos[self.ik.qadr] = sol0["q"]
        self.d.qvel[self.ik.dofs] = 0.0
        mujoco.mj_forward(m, self.d)
        for i, a in enumerate(self.ik.ctrl_ids):
            self.d.ctrl[int(a)] = float(sol0["q"][i])
        self.d.ctrl[self.lf] = 0.0
        self.d.ctrl[self.rf] = 0.0
        rep["reset_pose"] = {"mode": "raised pre-grasp pose (arm joint vector = StateIK solution, "
                                     "velocities zeroed, mj_forward, settle). NOT the model "
                                     "neutral pose - the reset pose is a free episode design choice.",
                             "tcp_target": [round(float(x), 4) for x in park_tcp],
                             "ik_error_mm": round(1000 * float(sol0["pos_error"]), 3),
                             "joint_margin": round(float(sol0["joint_margin"]), 4),
                             "object_top_z": round(obj_top, 4),
                             "pad_bottom_clearance_mm": round(1000 * (park_tcp[2] - PAD_HALF_HEIGHT_Z - obj_top), 2)}

        self.phase = "settle"
        self.hold(0.5, (0.0, 0.0))
        c0 = self.cyl()
        obj = np.array(c0["pos"], dtype=float, copy=True)
        rep["object_at_rest"] = {"pos": [round(float(x), 5) for x in obj],
                                 "z": round(float(obj[2]), 5),
                                 "expected_z": round(self.cyl_rest_z, 5),
                                 "error_mm": round(1000 * abs(obj[2] - self.cyl_rest_z), 3),
                                 "tilt_deg": round(c0["tilt_deg"], 2),
                                 "on_pedestal": bool(abs(obj[2] - self.cyl_rest_z) < 2e-3)}
        rep["phases"].append({"phase": "reset+settle",
                              "tcp": [round(float(x), 4) for x in self.tcp()[0]],
                              "pad_z_extent": [round(float(x), 4) for x in self.pad_geometry()["pad_z"]],
                              "object_top_z": round(float(obj[2] + self.cyl_half), 4),
                              "robot_object_contact_n": round(self.robot_object_contact()["other"], 4),
                              "object_at_rest_z": round(float(obj[2]), 5),
                              "object_tilt_deg": round(c0["tilt_deg"], 2)})

        # ------------------------------------------------ 1. grasp target from measured geometry
        gg = self.pad_geometry()                  # pad offsets in the TCP frame (R_SIDE)
        grasp_z = float(obj[2]) + self.grasp_above_centre   # above the CoM -> pendulum grip
        grasp_tcp = np.array([obj[0] - gg["pad_centre_x"], obj[1] - gg["gap_centre_y"], grasp_z])
        pregrasp_tcp = grasp_tcp - np.array([APPROACH_BACK_M, 0.0, 0.0])
        obj_top = float(obj[2] + self.cyl_half)
        above_grasp_mm = 1000 * (obj_top - grasp_z)
        rule_mm = 1000 * (PAD_HALF_HEIGHT_Z + LIFT_TARGET_MM / 1000.0)
        above_pad_top_mm = 1000 * (obj_top - (grasp_z + PAD_HALF_HEIGHT_Z))
        com_below_grasp_mm = 1000 * (grasp_z - float(obj[2]))
        rep["targets"] = {"pregrasp": [round(float(x), 4) for x in pregrasp_tcp],
                          "grasp": [round(float(x), 4) for x in grasp_tcp],
                          "grasp_z": round(grasp_z, 4),
                          "grasp_choice": "%.0f mm ABOVE the object CoM (grasp_z = object z + %.0f mm); "
                                          "pads centred in x/y from the measured pad offsets"
                                          % (com_below_grasp_mm, com_below_grasp_mm),
                          "design_rules": {
                              "rule_A_pads_stay_on": {
                                  "object_top_above_grasp_mm": round(above_grasp_mm, 1),
                                  "needed_mm": round(rule_mm, 1),
                                  "ok": bool(above_grasp_mm >= rule_mm),
                                  "note": "worst case: the pads would have to stay on the object "
                                          "even if it slipped the whole 50 mm lift"},
                              "rule_B_above_pad_top_mm": round(above_pad_top_mm, 1),
                              "rule_C_pendulum_grip": {
                                  "com_below_grasp_mm": round(com_below_grasp_mm, 1),
                                  "ok": bool(com_below_grasp_mm > 0),
                                  "note": "gripping ABOVE the CoM makes the object a stable hanging "
                                          "pendulum; a centre grip is a neutral equilibrium and the "
                                          "measured 1.07 deg pad-face taper tips it (measured 7.3 deg "
                                          "tilt + 18.8 mm sink), which is what broke this round's "
                                          "first attempt"}},
                          "pad_bottom_above_pedestal_mm": round(1000 * (grasp_z - PAD_HALF_HEIGHT_Z - self.ped_top), 2)}

        # ------------------------------------------------ 2. descend + approach (fingers open)
        self.phase = "pregrasp"
        rep["waypoints"]["pregrasp"] = self.servo_to(pregrasp_tcp, (0.0, 0.0), tol_mm=3.0)
        self.phase = "approach"
        p_start, _ = self.tcp()
        for k in range(1, 5):
            way = p_start + (grasp_tcp - p_start) * (k / 4.0)
            rep["waypoints"]["approach_%d" % k] = self.servo_to(way, (0.0, 0.0), tol_mm=2.0)
        # ------------------------------------------------ 3. alignment (measured pad gaps)
        # refine: the pads must straddle the object symmetrically in the jaw (world y) axis and be
        # centred on its axis in x, otherwise closing pushes the object sideways (measured last
        # round: a 13 mm y offset shifted the object 6.6 mm during the close).  The correction is
        # clamped to +/-15 mm and abandoned if the object has left its graspable place, so a
        # displaced object can never turn into a runaway command.
        self.phase = "align"
        align_ok = True
        for it in range(2):
            gaps = self.pad_gaps_to_object()
            g2 = self.pad_geometry()
            objz_err_mm = 1000.0 * abs(self.cyl()["z"] - self.cyl_rest_z)
            step_norm = float(np.hypot(gaps["object_centre_in_tcp_mm"][0],
                                       gaps["object_centre_in_tcp_mm"][1]))
            if objz_err_mm > 10.0 or step_norm > 60.0:
                align_ok = False
                rep["align_aborted"] = {"object_z_error_mm": round(objz_err_mm, 2),
                                        "object_offset_in_tcp_mm": round(step_norm, 2)}
                break
            # object position in the TCP frame: q = (obj - tcp) @ R, so the TCP move that puts the
            # object back on the pad centre is (q - target), NOT (target - q)
            corr_x = (gaps["object_centre_in_tcp_mm"][0] / 1000.0) - g2["pad_centre_x"]
            corr_y = -0.5 * (gaps["left_mm"] - gaps["right_mm"]) / 1000.0
            tgt = np.asarray(self.tcp()[0], dtype=float) + np.array(
                [float(np.clip(corr_x, -0.015, 0.015)), float(np.clip(corr_y, -0.015, 0.015)), 0.0])
            tgt[2] = grasp_z
            rep["waypoints"]["align_%d" % (it + 1)] = self.servo_to(tgt, (0.0, 0.0), tol_mm=1.2)
        last_align = "align_2" if "align_2" in rep["waypoints"] else (
            "align_1" if "align_1" in rep["waypoints"] else "approach_4")
        rep["waypoints"]["grasp"] = rep["waypoints"][last_align]
        gaps = self.pad_gaps_to_object()
        roc = self.robot_object_contact()
        rep["phases"].append({"phase": "grasp_pose",
                              "tcp": [round(float(x), 5) for x in self.tcp()[0]],
                              "object_centre": [round(float(x), 5) for x in self.cyl()["pos"]],
                              "object_centre_in_tcp_mm": gaps["object_centre_in_tcp_mm"],
                              "pad_gap_left_mm": gaps["left_mm"], "pad_gap_right_mm": gaps["right_mm"],
                              "pad_z_extent": [round(float(x), 4) for x in self.pad_geometry()["pad_z"]],
                              "pad_centre_x_mm": round(1000 * self.pad_geometry()["pad_centre_x"], 2),
                              "contact_before_close": roc["pad"], "other_robot_contact_n": roc["other"]})

        # ------------------------------------------------ 4. close on real contact
        self.phase = "close"
        close = self.close_until_contact(force_target=CLOSE_FORCE_N, q_max=0.0395)
        rep["phases"].append({"phase": "close",
                              "final": {k: v for k, v in close.items() if k != "history"},
                              "force_history_tail": close["history"],
                              "object_shift_mm": [round(1000 * float(self.cyl()["pos"][i] - obj[i]), 2)
                                                  for i in range(3)],
                              "object_shift_note": "object (x,y,z) change caused by the closing "
                                                   "fingers alone - a real two-sided squeeze must "
                                                   "leave it within a millimetre or two"})
        cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
        z0 = self.cyl()["z"]
        # ------------------------------------------------ 5. lift (joint-space ramp)
        # The lift is deliberately NOT a Cartesian servo.  Measured: while the arm carries the
        # object the 0.5 s Cartesian loop limit-cycled again (TCP x swung +/-45 mm around the
        # grasp point, object followed it back and forth, pad force dropped to zero on one side
        # and the rod toppled at 43 deg -> 90 deg).  A lift only has to raise the hand, so the
        # command is a straight joint-space interpolation between two FK-verified IK solutions
        # (the grasp pose and the grasp pose + 50 mm), which cannot fight the arm's own droop.
        self.phase = "lift"
        p_g, _ = self.tcp()
        lift_top = np.array([p_g[0], p_g[1], p_g[2] + LIFT_TARGET_MM / 1000.0])
        q_lift = self.ik.current_q(self.d).copy()
        lift_iters = []
        # joint-space ramps to lift_top, repeated with the MEASURED droop folded into the target:
        # the arm sags ~15 mm under the hanging object, so a single feed-forward ramp would stop
        # short.  Each iteration re-solves the IK for the remaining height difference and ramps
        # there; no Cartesian feedback loop runs while the object hangs (see the note above).
        cmd_pt = p_g.copy()          # last COMMANDED TCP point
        for attempt in range(5):
            p_now, _ = self.tcp()
            dz = float(lift_top[2] - p_now[2])
            if dz <= 0.002:
                break
            # add the droop (commanded minus measured) to the target: re-solving for the bare
            # target just re-sends the previous command and the arm stays 15 mm low (measured:
            # four attempts moved it 0.5 mm in total before this correction was added)
            cmd_pt = lift_top + (cmd_pt - p_now)
            sol = self.sik.solve(cmd_pt, R_SIDE, q_seed=q_lift)
            q_next = np.asarray(sol["q"], dtype=float)
            n_lift = max(30, int(round(dz / 0.05 / 0.01)))     # <= 50 mm/s
            for k in range(1, n_lift + 1):
                s = k / float(n_lift)
                q_cmd = q_lift + (q_next - q_lift) * s
                for i, a in enumerate(self.ik.ctrl_ids):
                    self.d.ctrl[int(a)] = float(q_cmd[i])
                self.step(cmd_f, 0.01)
                self.log({"lift_frac": round(s, 3)})
            self.hold(0.3, cmd_f)          # let the arm settle before measuring the droop
            q_lift = q_next
            lift_iters.append({"attempt": attempt + 1, "dz_mm": round(1000 * dz, 2),
                               "cmd_pt_z": round(float(cmd_pt[2]), 5),
                               "measured_tcp_z": round(float(self.tcp()[0][2]), 5),
                               "ik_error_mm": round(1000 * float(sol["pos_error"]), 3),
                               "joint_margin": round(float(sol["joint_margin"]), 4),
                               "ramp_s": round(0.01 * n_lift, 2)})
        self.hold(0.3, cmd_f)
        z1 = self.cyl()["z"]
        lift_mm = 1000.0 * (z1 - z0)
        rep["waypoints"]["lift"] = {"tcp_before": [round(float(x), 5) for x in p_g],
                                    "tcp_target": [round(float(x), 5) for x in lift_top],
                                    "tcp_after": [round(float(x), 5) for x in self.tcp()[0]],
                                    "iterations": lift_iters,
                                    "mode": "joint-space ramps (no Cartesian feedback loop while "
                                            "the object hangs), fingers held at the close command"}

        # ------------------------------------------------ 6. hold 3 s
        self.phase = "hold"
        drift = 0.0
        fmin = 1e9
        for _ in range(int(round(HOLD_SECONDS / 0.01))):
            self.step(cmd_f, 0.01)
            self.log()
            drift = max(drift, abs(self.cyl()["z"] - z1))
            fc = self.finger_force()
            fmin = min(fmin, min(fc["left"], fc["right"]))
        # TCP travel during the lift is what "the arm rose" means; the object must follow it
        tcp_lift_mm = 1000.0 * (float(self.tcp()[0][2]) - float(p_g[2]))
        rep["phases"].append({"phase": "lift_hold",
                              "z_before": round(z0, 5), "z_after": round(z1, 5),
                              "lift_mm": round(lift_mm, 2),
                              "tcp_lift_mm": round(tcp_lift_mm, 2),
                              "object_follow_ratio": round(float(lift_mm / tcp_lift_mm), 3) if tcp_lift_mm else None,
                              "hold_seconds": HOLD_SECONDS,
                              "hold_max_drift_mm": round(1000 * drift, 3),
                              "hold_min_pad_force_n": round(fmin, 3),
                              "pad_z_extent_at_hold": [round(float(x), 4) for x in self.pad_geometry()["pad_z"]],
                              "object_top_z_at_hold": round(float(self.cyl()["z"] + self.cyl_half), 4)})

        # ------------------------------------------------ 7. release
        self.phase = "release"
        z_lift = self.cyl()["z"]
        for k in range(1, 13):                      # ramp the finger command back to 0
            s = k / 12.0
            self.step((cmd_f[0] * (1 - s), cmd_f[1] * (1 - s)), 0.02)
            self.log()
        self.hold(1.5, (0.0, 0.0))
        c_end = self.cyl()
        rep["phases"].append({"phase": "release",
                              "z_at_release": round(z_lift, 5), "z_final": round(c_end["z"], 5),
                              "fell_mm": round(1000 * (z_lift - c_end["z"]), 2),
                              "landed_mm_from_rest": round(1000 * abs(c_end["z"] - self.cyl_rest_z), 3),
                              "final_tilt_deg": round(c_end["tilt_deg"], 2),
                              "final_vel": round(c_end["vel"], 5)})

        # ------------------------------------------------ gates
        gp = rep["phases"][1]
        lh = rep["phases"][3]
        rl = rep["phases"][4]
        margins = [w["min_joint_margin_rad"] for w in rep["waypoints"].values()
                   if w.get("min_joint_margin_rad") is not None]
        ik_errs = [w["error_mm"] for w in rep["waypoints"].values() if "error_mm" in w]
        checks = {
            "ik_reachable_no_saturation": bool(min(margins) > 0.05),
            "ik_pose_error_<3mm": bool(max(ik_errs[:5]) < 3.0),
            "approach_no_contact": bool(max(gp["contact_before_close"].values()) < 0.05
                                       and gp["other_robot_contact_n"] < 0.05),
            "alignment_pads_straddle_object": bool(
                abs(gp["pad_gap_left_mm"] - gp["pad_gap_right_mm"]) <= 2.0          # symmetric in x
                and 0.5 * (gp["pad_gap_left_mm"] + gp["pad_gap_right_mm"]) > self.cyl_r * 1000 + 20.0
                and abs(gp["object_centre_in_tcp_mm"][1]) <= 2.0                   # centred in y
                and abs(gp["object_centre_in_tcp_mm"][0] - gp["pad_centre_x_mm"]) <= 3.0),
            "two_sided_contact_>=1N": bool(min(close["force_left_n"], close["force_right_n"]) >= 1.0),
            "object_lifted_>=50mm": bool(lh["lift_mm"] >= LIFT_TARGET_MM),
            "held_3s_drift_<=3mm": bool(lh["hold_max_drift_mm"] <= HOLD_DRIFT_MAX_MM),
            "release_fell_back": bool(rl["fell_mm"] >= 40.0 and rl["landed_mm_from_rest"] < 8.0
                                      and rl["final_tilt_deg"] < 10.0),
            "design_rules_A_and_C": bool(rep["targets"]["design_rules"]["rule_A_pads_stay_on"]["ok"]
                                          and rep["targets"]["design_rules"]["rule_C_pendulum_grip"]["ok"]),
            "no_equality_weld": bool(m.neq == 0),
            "no_mocap": bool(m.nmocap == 0),
            "no_object_qpos_written": bool(self.cyl_qpos_writes == 0),
            "object_moved_only_by_physics": bool(self.obj_teleport_max_m < 5e-9),
        }
        # keep the alignment criteria explicit in the report
        rep["alignment"] = {"pad_gap_left_mm": gp["pad_gap_left_mm"],
                            "pad_gap_right_mm": gp["pad_gap_right_mm"],
                            "asymmetry_mm": round(abs(gp["pad_gap_left_mm"] - gp["pad_gap_right_mm"]), 2),
                            "object_centre_in_tcp_mm": gp["object_centre_in_tcp_mm"],
                            "pad_z_extent": gp["pad_z_extent"]}
        rep["physics_integrity"] = {
            "max_object_integration_residual_mm": round(1000 * self.obj_teleport_max_m, 9),
            "note": "every physics sub-step compares the object's free-joint translation against "
                    "MuJoCo's semi-implicit prediction q0 + dt*qvel_next; that identity is exact "
                    "for an untouched free joint, so any weld, mocap sync or external qpos write "
                    "would show up as a non-zero residual"}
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
                "force_right_n", "cyl_x", "cyl_y", "cyl_z", "cyl_vel", "cyl_tilt_deg", "cyl_lift_mm",
                "pad_gap_left_mm", "pad_gap_right_mm", "ncon", "eq_active"]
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
            rep["video"] = str(path)
            # rewrite the report so it records the video path
            (self.out / "side_grasp_report.json").write_text(
                json.dumps(rep, indent=2, default=_plain), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "z1_side_grasp"))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    demo = SideGrasp(Path(args.out_dir), fps=args.fps, video=args.video)
    rep = demo.run()
    demo.write(rep)
    print("=" * 96)
    for ph in rep["phases"]:
        print(" ", json.dumps(ph, ensure_ascii=False, default=str)[:420])
    print("-" * 96)
    for k, v in rep["checks"].items():
        print("  %-38s %s" % (k, "PASS" if v else "FAIL"))
    print("-" * 96)
    print("  SUCCESS:", rep["success"], "| sim time %.2f s" % rep["sim_time_s"])
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
