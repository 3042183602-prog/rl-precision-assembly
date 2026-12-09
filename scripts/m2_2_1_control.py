#!/usr/bin/env python3
"""M2.2.1 arm control layer: accurate tool-pose execution + precision metrics.

This module does NOT re-implement the M2.2 kinematics. It reuses
RightArmKinematics (numerical IK) and adds the pieces that M2.2 was missing:

1. Joint-torque feedback on top of the vendor position actuators:
   qfrc_applied = qfrc_bias + Kp (q_des - q) - Kd qdot, with the extra torque
   clamped so that the *total* joint torque never exceeds the vendor
   actuatorfrcrange / forcerange. This removes the 5-13 mm static error
   measured in M2.2 without touching the upstream model.
2. Posture hold for every non-arm actuator (the torso pitch sags 0.023 rad
   under the arm load, which the 7-DOF IK cannot see) and zero velocity for
   the wheel actuators (otherwise the mobile base drives away).
3. Measured-pose closed loop: pose error -> IK -> joint targets -> execute ->
   re-measure, with bounded steps so the IK never hops branches.
4. Honest precision metrics: IK residual, joint tracking error, tool position
   and orientation error, static error under load, actuator saturation count
   and weld relative-pose error.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from m2_2_kinematics import RightArmKinematics, rotation_error


def rotvec_to_mat(vec) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    axis = vec / angle
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


@dataclass
class PoseMetrics:
    ik_pos_error: float = float("nan")
    ik_rot_error: float = float("nan")
    ik_success: bool = False
    joint_error_max: float = float("nan")
    tool_pos_error: float = float("nan")
    tool_rot_error: float = float("nan")
    saturation_count: int = 0
    torque_limited_count: int = 0
    steps: int = 0
    trace: list = field(default_factory=list)


class ArmController:
    """Tool-pose execution for the seven right-arm position actuators."""

    LEFT_FINGER = "item_1/right_jaw_left_finger_joint"
    RIGHT_FINGER = "item_1/right_jaw_right_finger_joint"

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 kp_extra: float = 900.0, kd_extra: float = 18.0):
        self.model = model
        self.data = data
        self.ik = RightArmKinematics(model)
        self.lf = int(model.actuator(self.LEFT_FINGER).id)
        self.rf = int(model.actuator(self.RIGHT_FINGER).id)
        self.kp_extra = float(kp_extra)
        self.kd_extra = float(kd_extra)

        arm_ctrl = set(int(a) for a in self.ik.ctrl_ids)
        bias = np.asarray(model.actuator_biasprm, dtype=float)
        self.hold_ids = [a for a in range(model.nu)
                         if a not in arm_ctrl and a not in (self.lf, self.rf) and bias[a, 1] != 0.0]
        self.vel_ids = [a for a in range(model.nu)
                        if a not in arm_ctrl and a not in (self.lf, self.rf) and bias[a, 1] == 0.0]
        self.hold_qadr = np.array([int(model.jnt_qposadr[int(model.actuator_trnid[a, 0])])
                                   for a in self.hold_ids], dtype=int)
        self.hold_dofadr = np.array([int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])])
                                     for a in self.hold_ids], dtype=int)
        self.hold_q = np.asarray(data.qpos[self.hold_qadr], dtype=float).copy()

        # Gravity/bias compensation for every articulated DOF except the free
        # joints (the peg is a free body and must never be force-fed) and the
        # wheel motors (velocity controlled). Without this the torso pitch sags
        # 0.023 rad (~8 mm at the tool) and a closed-loop integrator on it
        # oscillates; with it the vendor position servos hold their targets
        # exactly, which is what makes sub-millimetre tool placement possible.
        comp = np.ones(model.nv, dtype=bool)
        for j in range(model.njnt):
            if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
                adr = int(model.jnt_dofadr[j])
                comp[adr:adr + model.jnt_dofadr[j + 1] - adr if j + 1 < model.njnt else adr + 6] = False
        for a in self.vel_ids:
            comp[int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])])] = False
        self.comp_dofs = np.flatnonzero(comp)

        fr = np.asarray(model.actuator_forcerange[list(self.ik.ctrl_ids)], dtype=float)
        self.limit_hi = np.maximum(fr[:, 0], fr[:, 1])
        self.limit_lo = np.minimum(fr[:, 0], fr[:, 1])
        self.joint_limit = self.limit_hi
        self.grip_open = np.array([0.0, 0.0])
        # Jaw command chosen so the pads straddle the 10 mm peg with a ~1.5 mm
        # gap per side: with the weld carrying the peg, any jaw/pad contact would
        # add a large spurious force to the contact observations (measured 3.5 N
        # at full closure and up to 20 N during motion from weld compliance).
        self.grip_closed = np.array([-0.020, 0.020])
        self.grip_cmd = self.grip_open.copy()
        self.q_cmd = self.ik.current_q(data).copy()

    # ---------------- state helpers ----------------
    def set_posture_reference(self) -> None:
        """Take the current non-arm joint positions as the posture to hold."""
        self.hold_q = np.asarray(self.data.qpos[self.hold_qadr], dtype=float).copy()

    def ee_pose(self):
        return self.ik.tip_pose(self.data)

    def ee_error(self, target_p, target_R):
        tip, R = self.ee_pose()
        return (float(np.linalg.norm(np.asarray(target_p) - tip)),
                float(np.linalg.norm(rotation_error(R, np.asarray(target_R)))))

    def arm_joint_error(self) -> float:
        return float(np.max(np.abs(self.ik.current_q(self.data) - self.q_cmd)))

    # ---------------- low level execution ----------------
    def _hold_step(self) -> None:
        for a in self.vel_ids:
            self.data.ctrl[a] = 0.0
        for i, a in enumerate(self.hold_ids):
            self.data.ctrl[a] = float(self.hold_q[i])
        self.data.ctrl[self.lf] = float(self.grip_cmd[0])
        self.data.ctrl[self.rf] = float(self.grip_cmd[1])

    def set_gripper(self, closed: bool) -> None:
        self.grip_cmd = self.grip_closed.copy() if closed else self.grip_open.copy()

    def physics(self, seconds: float, watchdog=None) -> bool:
        """Step the physics. watchdog(data) -> bool aborts the loop when True.

        The watchdog runs after every single MuJoCo step, so contact-force limits
        are enforced at the physics rate and not only at the control rate.
        """
        n = max(1, int(round(seconds / float(self.model.opt.timestep))))
        dofs = self.ik.dofs
        for _ in range(n):
            self._hold_step()
            for i, a in enumerate(self.ik.ctrl_ids):
                self.data.ctrl[a] = float(self.q_cmd[i])
            q = np.asarray(self.data.qpos[self.ik.qadr], dtype=float)
            qd = np.asarray(self.data.qvel[dofs], dtype=float)
            # Vendor position actuator already produced its force this step;
            # use the previous step's actuator force to respect the torque budget.
            act = np.abs(np.asarray(self.data.qfrc_actuator[dofs], dtype=float))
            budget = np.maximum(0.0, self.limit_hi - act)
            extra = self.kp_extra * (self.q_cmd - q) - self.kd_extra * qd
            extra = np.clip(extra, -budget, budget)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.comp_dofs] = self.data.qfrc_bias[self.comp_dofs]
            self.data.qfrc_applied[dofs] += extra
            mujoco.mj_step(self.model, self.data)
            if watchdog is not None and watchdog(self.data):
                return True
        return False

    def saturation(self) -> tuple[int, int]:
        dofs = self.ik.dofs
        act = np.abs(np.asarray(self.data.qfrc_actuator[dofs], dtype=float))
        sat = int(np.sum(act >= 0.995 * self.limit_hi))
        extra = np.abs(np.asarray(self.data.qfrc_applied[dofs]) - np.asarray(self.data.qfrc_bias[dofs]))
        limited = int(np.sum(extra >= 0.98 * np.maximum(1e-6, self.limit_hi - act)))
        return sat, limited

    # ---------------- IK ----------------
    def solve(self, target_p, target_R, seeds=None):
        """IK with continuity first: the current joint configuration wins when it
        is feasible, so the arm never hops to a different IK branch mid-motion."""
        target_p = np.asarray(target_p, float)
        target_R = np.asarray(target_R, float)
        primary = np.asarray(self.q_cmd if seeds is None else seeds[0], dtype=float)
        res = self.ik.solve_tip(target_p, target_R, primary, max_iter=600)
        if res.success and res.position_error < 1e-3 and res.rotation_error < 1e-2:
            return res
        cands = [self.ik.current_q(self.data)]
        if seeds:
            cands = list(seeds) + cands
        cands.append(np.zeros(len(self.ik.joint_ids)))
        best = None
        for seed in cands:
            res = self.ik.solve_tip(np.asarray(target_p, float), np.asarray(target_R, float),
                                    np.asarray(seed, float), max_iter=600)
            margin = float(np.min(np.minimum(res.q - self.ik.lo, self.ik.hi - res.q)))
            feasible = bool(res.success and res.position_error < 1e-3 and res.rotation_error < 1e-2)
            score = (1 if feasible else 0, round(margin, 4), -res.position_error, -res.rotation_error)
            if best is None or score > best[0]:
                best = (score, res)
        return best[1]

    # ---------------- pose execution ----------------
    def _jacobian(self) -> np.ndarray:
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jp, jr, int(self.ik.body_id))
        return np.vstack([jp[:, self.ik.dofs], jr[:, self.ik.dofs]])

    def task_correction(self, ep, er) -> np.ndarray:
        """Joint update for a measured tool-pose error (damped least squares)."""
        J = self._jacobian()
        e = np.concatenate([np.asarray(ep, dtype=float), np.asarray(er, dtype=float)])
        return J.T @ np.linalg.solve(J @ J.T + 0.02 ** 2 * np.eye(6), e)

    def hold_pose(self, target_p, target_R, tol_p: float = 0.0004, tol_rot: float = 0.006,
                  max_iter: int = 18, gain: float = 0.7, settle: float = 0.30) -> PoseMetrics:
        """Null the measured tool-pose error with integral action on the command.

        The vendor position servos have a static error under load (~3 mm at the
        tool even with gravity compensation), so a single IK command is not
        enough. This loop measures the real tool pose, integrates the error into
        the *commanded* pose, re-solves the IK from the current joint
        configuration and executes. It converges to the pose the real robot can
        actually hold.
        """
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        m = PoseMetrics()
        res = self.solve(target_p, target_R)
        m.ik_pos_error = float(res.position_error)
        m.ik_rot_error = float(res.rotation_error)
        m.ik_success = bool(res.success)
        self.q_cmd = np.asarray(res.q, dtype=float).copy()
        cmd_p = target_p.copy()
        cmd_R = target_R.copy()
        for it in range(max_iter):
            self.physics(settle)
            tip, R = self.ee_pose()
            ep = target_p - tip
            er = rotation_error(R, target_R)
            m.steps = it
            if float(np.linalg.norm(ep)) < tol_p and float(np.linalg.norm(er)) < tol_rot:
                break
            cmd_p = cmd_p + gain * ep
            cmd_R = rotvec_to_mat(gain * er) @ cmd_R
            res = self.ik.solve_tip(cmd_p, cmd_R, np.asarray(self.q_cmd, dtype=float), max_iter=400)
            if not res.success and res.position_error > 3e-3:
                break
            self.q_cmd = np.asarray(res.q, dtype=float).copy()
        self.physics(0.20)
        # Stage 2: tiny Jacobian-transpose correction in joint space. This is a
        # direct measured-pose correction that does not depend on the IK model
        # and removes the last few tenths of a millimetre.
        for _ in range(8):
            tip, R = self.ee_pose()
            ep = target_p - tip
            er = rotation_error(R, target_R)
            if float(np.linalg.norm(ep)) < tol_p and float(np.linalg.norm(er)) < tol_rot:
                break
            dq = self.task_correction(ep, er)
            self.q_cmd = self.q_cmd + np.clip(dq, -0.02, 0.02)
            self.physics(0.25)
        self.physics(0.15)
        tip, R = self.ee_pose()
        m.tool_pos_error = float(np.linalg.norm(target_p - tip))
        m.tool_rot_error = float(np.linalg.norm(rotation_error(R, target_R)))
        m.joint_error_max = self.arm_joint_error()
        m.saturation_count, m.torque_limited_count = self.saturation()
        m.trace.append({"pos_err": m.tool_pos_error, "rot_err": m.tool_rot_error, "iters": m.steps})
        return m

    def move_slowly(self, target_p, target_R, velocity: float = 0.010, seconds: float = 0.0,
                    tol_p: float = 0.0004, tol_rot: float = 0.008) -> PoseMetrics:
        """Move to a target with a bounded Cartesian speed (metres / second)."""
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        tip, R = self.ee_pose()
        dist = float(np.linalg.norm(target_p - tip))
        if seconds <= 0.0:
            seconds = max(0.3, dist / max(1e-3, velocity))
        n = max(2, int(round(seconds / 0.02)))
        start_p, start_R = tip.copy(), R.copy()
        for k in range(1, n + 1):
            s = k / n
            p = start_p + (target_p - start_p) * s
            Rk = rotvec_to_mat(rotation_error(start_R, target_R) * s) @ start_R
            res = self.solve(p, Rk, seeds=[self.q_cmd])
            self.q_cmd = np.asarray(res.q, dtype=float)
            self.physics(0.02)
        return self.hold_pose(target_p, target_R, tol_p=tol_p, tol_rot=tol_rot)

    # ---------------- weld diagnostics ----------------
    def weld_relpose_error(self, eq_id: int = 0) -> float:
        """Relative pose error of the peg/wrist weld (0 = exactly locked)."""
        if not bool(self.data.eq_active[eq_id]):
            return float("nan")
        wid = int(self.model.body("item_1/right_wrist_pitch_link").id)
        pid = int(self.model.body("peg_root").id)
        Rw = np.asarray(self.data.xmat[wid]).reshape(3, 3)
        pw = np.asarray(self.data.xpos[wid])
        Rp = np.asarray(self.data.xmat[pid]).reshape(3, 3)
        pp = np.asarray(self.data.xpos[pid])
        want_p = np.asarray(self.model.eq_data[eq_id, 3:6], dtype=float)
        wp, wq = self.model.eq_data[eq_id, 3:6], self.model.eq_data[eq_id, 6:10]
        cur_p = Rw.T @ (pp - pw)
        cur_R = Rw.T @ Rp
        # quaternion of eq_data is (w, x, y, z)
        from m2_2_grasp_scene import mat_to_quat
        cur_q = mat_to_quat(cur_R)
        dot = abs(float(np.dot(cur_q, np.asarray(wq, dtype=float))))
        ang = 2.0 * math.acos(min(1.0, dot))
        return float(np.linalg.norm(cur_p - want_p) + 0.05 * ang)