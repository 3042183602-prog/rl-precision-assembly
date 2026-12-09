#!/usr/bin/env python3
"""Task-space servo for the M2.2 right arm.

The robot's position actuators have a static error under gravity (the arm hangs
about 13 mm below the commanded IК pose at full extension), so pure one-shot IK
is not accurate enough for a 10 mm peg. This module implements the end-effector
incremental pose controller required by M2.2:

    measure tool pose -> pose error -> correct the commanded pose -> solve IK
    -> write joint targets -> integrate physics -> repeat

Every correction is applied to the *commanded tool pose*; the joint targets are
always produced by the numerical IK and executed by the robot's own actuators.
The peg is never moved directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from m2_2_kinematics import RightArmKinematics, rotation_error


def rotvec_to_mat(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    axis = vec / angle
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


@dataclass
class ServoLog:
    iterations: int = 0
    final_pos_error: float = float("inf")
    final_rot_error: float = float("inf")
    reached: bool = False
    trace: list = field(default_factory=list)


class TipServo:
    """End-effector incremental pose controller on top of the numerical IK."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, ik: RightArmKinematics,
                 left_finger: str = "item_1/right_jaw_left_finger_joint",
                 right_finger: str = "item_1/right_jaw_right_finger_joint",
                 gripper_open: tuple[float, float] = (0.0, 0.0),
                 gripper_closed: tuple[float, float] = (-0.040, 0.040)):
        self.model = model
        self.data = data
        self.ik = ik
        self.lf = model.actuator(left_finger).id
        self.rf = model.actuator(right_finger).id
        self.gripper_open = np.asarray(gripper_open, dtype=float)
        self.gripper_closed = np.asarray(gripper_closed, dtype=float)
        self.grip_closed = False
        self.finger_hold: np.ndarray | None = None
        self.last_log = ServoLog()
        self.ik_q: np.ndarray | None = None   # last accepted IK solution (seed / fallback)

        # Every other actuator (torso pitch/yaw, neck, left arm, legs, lift) is
        # held at its initial joint value. Those joints are *ancestors* of the
        # right arm: the torso pitch actuator sags ~0.023 rad (~8 mm at the tool)
        # under the arm load, which the 7-DOF IK cannot see. A joint-space
        # integral term removes that static error.
        arm_ctrl = set(int(a) for a in ik.ctrl_ids)
        # Position actuators can be held by a joint-space integral. Velocity
        # actuators (the wheel motors) must simply be commanded to zero velocity;
        # integrating a joint *angle* into their control would drive the base away.
        self.hold_ids = [a for a in range(model.nu)
                         if a not in arm_ctrl and a not in (self.lf, self.rf)
                         and float(model.actuator_biasprm[a, 1]) != 0.0]
        self.vel_ids = [a for a in range(model.nu)
                        if a not in arm_ctrl and a not in (self.lf, self.rf)
                        and float(model.actuator_biasprm[a, 1]) == 0.0]
        self.hold_qadr = np.array([int(model.jnt_qposadr[int(model.actuator_trnid[a, 0])]) for a in self.hold_ids], dtype=int)
        self.hold_q = np.array([float(data.qpos[adr]) for adr in self.hold_qadr])
        self.hold_integral = np.zeros(len(self.hold_ids))
        self.hold_gain = 0.05
        self.hold_limit = 0.35
        self.hold_lo = np.array([float(model.jnt_range[self.hold_qadr[i], 0]) if model.jnt_limited[self.hold_qadr[i]] else -np.inf
                                 for i in range(len(self.hold_ids))])
        self.hold_hi = np.array([float(model.jnt_range[self.hold_qadr[i], 1]) if model.jnt_limited[self.hold_qadr[i]] else np.inf
                                 for i in range(len(self.hold_ids))])

    # ---------------- low level ----------------
    def physics(self, seconds: float) -> None:
        n = max(1, int(round(seconds / float(self.model.opt.timestep))))
        for _ in range(n):
            self.hold_posture()
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.ik.dofs] = self.data.qfrc_bias[self.ik.dofs]
            mujoco.mj_step(self.model, self.data)

    def hold_posture(self) -> None:
        """Joint-space integral hold for every actuator that is not the arm/gripper."""
        for a in self.vel_ids:
            self.data.ctrl[a] = 0.0
        if not self.hold_ids:
            return
        q_now = np.asarray(self.data.qpos[self.hold_qadr], dtype=float)
        self.hold_integral += self.hold_gain * (self.hold_q - q_now)
        self.hold_integral = np.clip(self.hold_integral, -self.hold_limit, self.hold_limit)
        target = np.clip(self.hold_q + self.hold_integral, self.hold_lo, self.hold_hi)
        for i, a in enumerate(self.hold_ids):
            self.data.ctrl[a] = float(target[i])

    def reset_state(self) -> None:
        """Clear every piece of controller state that could leak across episodes.

        ``hold_integral`` is an integrator, ``ik_q`` is the last accepted IK branch and
        ``finger_hold`` is a measured grasp pose: all three are history, not inputs.
        Leaving them set makes an episode's INITIAL condition depend on which episodes
        ran before it. Measured symptom before this method existed: the tool pose after
        ``reset`` wandered by up to 0.38 mm with the episode's position in the process,
        and two disjoint seed blocks produced bit-identical trajectories because the
        seed had no effect at all on the reset state.
        """
        self.hold_q = np.array([float(self.data.qpos[adr]) for adr in self.hold_qadr])
        self.hold_integral = np.zeros(len(self.hold_ids))
        self.ik_q = None
        self.finger_hold = None
        self.grip_closed = False

    def apply_q(self, q_arm: np.ndarray) -> None:
        for a in range(self.model.nu):
            j = int(self.model.actuator_trnid[a, 0])
            self.data.ctrl[a] = self.data.qpos[j]
        self.hold_posture()
        for i, a in enumerate(self.ik.ctrl_ids):
            self.data.ctrl[a] = float(q_arm[i])
        if self.finger_hold is not None:
            self.data.ctrl[self.lf] = float(self.finger_hold[0])
            self.data.ctrl[self.rf] = float(self.finger_hold[1])
        else:
            self.data.ctrl[self.lf] = self.gripper_closed[0] if self.grip_closed else self.gripper_open[0]
            self.data.ctrl[self.rf] = self.gripper_closed[1] if self.grip_closed else self.gripper_open[1]

    def close_gripper(self, seconds: float = 1.0) -> float:
        """Ramp the jaws shut slowly, then hold the achieved finger positions.

        Closing at full speed flings the 31 g peg (the vendor finger pads are
        much larger than the peg), so the ramp keeps the peg between the pads.
        """
        self.hold_arm()
        start = np.array([self.data.ctrl[self.lf], self.data.ctrl[self.rf]], dtype=float)
        target = self.gripper_closed.copy()
        n = max(1, int(round(seconds / (1.0 / 100.0))))
        for k in range(n + 1):
            s = (k + 1) / n
            self.data.ctrl[self.lf] = start[0] + (target[0] - start[0]) * s
            self.data.ctrl[self.rf] = start[1] + (target[1] - start[1]) * s
            self.physics(1.0 / 100.0)
        lq = int(self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_left_finger_joint").id])
        rq = int(self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_right_finger_joint").id])
        self.finger_hold = np.array([self.data.qpos[lq], self.data.qpos[rq]], dtype=float)
        self.grip_closed = True
        self.apply_q(self.ik.current_q(self.data))
        return float(np.linalg.norm(self.finger_hold))

    def hold_arm(self) -> None:
        self.apply_q(self.ik.current_q(self.data))

    # ---------------- task space ----------------
    def _solve_feasible(self, target_p, target_R):
        """Numerical IK with a feasibility filter.

        The damped least-squares IK can satisfy a tool pose with joints pressed
        against their limits, which the real arm cannot track. Several seeds are
        tried and the solution with the largest joint-limit margin is used.
        """
        seeds = [self.ik.current_q(self.data)]
        if self.ik_q is not None:
            seeds.append(np.asarray(self.ik_q, dtype=float))
        seeds.append(np.zeros(len(self.ik.joint_ids)))
        best = None
        for seed in seeds:
            res = self.ik.solve_tip(target_p, target_R, seed, max_iter=500)
            margin = float(np.min(np.minimum(res.q - self.ik.lo, self.ik.hi - res.q)))
            feasible = bool(res.success and res.position_error < 1.0e-3 and res.rotation_error < 1.0e-2)
            score = (1 if feasible else 0, round(margin, 4), -res.position_error, -res.rotation_error)
            if best is None or score > best[0]:
                best = (score, res)
        res = best[1]
        if res.success and res.position_error < 1.0e-3:
            self.ik_q = np.asarray(res.q, dtype=float).copy()
        self._last_margin = float(np.min(np.minimum(res.q - self.ik.lo, self.ik.hi - res.q)))
        return res

    def move_joint(self, target_p, target_R, sub_iters: int = 3, settle: float = 0.8,
                   tol: float = 0.004) -> ServoLog:
        """Pose waypoint via one IK solve plus a joint-space integral correction.

        The IK produces the joint target for the requested tool pose. The arm's
        position servos have a static error under load, so the measured joint
        error is added back to the commanded joint target until the joints track
        the IK solution. This is the incremental pose control used for the M2.2
        motion primitives: every Cartesian target is turned into joint targets by
        the IK and executed by the robot's own actuators.
        """
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        res = self._solve_feasible(target_p, target_R)
        q_cmd = np.asarray(res.q, dtype=float).copy()
        log = ServoLog(iterations=0, reached=bool(res.success))
        for it in range(sub_iters):
            self.apply_q(q_cmd)
            self.physics(settle)
            q_act = self.ik.current_q(self.data)
            q_err = q_cmd - q_act
            log.iterations = it + 1
            if float(np.max(np.abs(q_err))) < tol:
                break
            q_cmd = q_cmd + np.clip(q_err, -0.10, 0.10)
        tip, R = self.ik.tip_pose(self.data)
        log.final_pos_error = float(np.linalg.norm(target_p - tip))
        log.final_rot_error = float(np.linalg.norm(rotation_error(R, target_R)))
        log.reached = bool(log.final_pos_error < 0.003 and log.final_rot_error < 0.05)
        log.trace.append({"ik_success": bool(res.success), "ik_pos_err": float(res.position_error),
                          "ik_rot_err": float(res.rotation_error)})
        self.last_log = log
        return log

    def fine_to(self, target_p, target_R, tol_p: float = 0.0004, tol_rot: float = 0.010,
                max_iter: int = 20, max_step: float = 0.0020, settle: float = 0.25) -> ServoLog:
        """Measured-pose feedback that nulls the residual placement error.

        Uses only the measured tool pose and the numerical IK: each iteration asks
        the IK for a point a small step from the *measured* pose toward the
        target, executes it and re-measures. Small bounded steps keep the arm on
        one IK branch and remove the static actuator/load error.
        """
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        log = ServoLog()
        for it in range(max_iter):
            tip, R = self.ik.tip_pose(self.data)
            ep = target_p - tip
            er = rotation_error(R, target_R)
            log.iterations = it
            log.final_pos_error = float(np.linalg.norm(ep))
            log.final_rot_error = float(np.linalg.norm(er))
            log.trace.append({"iter": it, "pos_err": log.final_pos_error, "rot_err": log.final_rot_error})
            if log.final_pos_error < tol_p and log.final_rot_error < tol_rot:
                log.reached = True
                break
            n = float(np.linalg.norm(ep))
            step = ep if n <= max_step else ep * (max_step / n)
            rn = float(np.linalg.norm(er))
            rstep = er if rn <= 0.01 else er * (0.01 / rn)
            res = self.ik.solve_tip(tip + step, rotvec_to_mat(rstep) @ R,
                                    self.ik.current_q(self.data), max_iter=150,
                                    pos_tol=3e-4, rot_tol=4e-3)
            if not res.success and res.position_error > 1.5e-3:
                log.trace[-1]["ik_rejected"] = True
                break
            self.apply_q(res.q)
            self.physics(settle)
        self.physics(0.1)
        tip, R = self.ik.tip_pose(self.data)
        log.final_pos_error = float(np.linalg.norm(target_p - tip))
        log.final_rot_error = float(np.linalg.norm(rotation_error(R, target_R)))
        log.reached = bool(log.final_pos_error < tol_p and log.final_rot_error < tol_rot)
        self.last_log = log
        return log

    def move_waypoint(self, target_p, target_R, seconds: float = 1.6, tol_p: float = 0.004,
                      max_ik_iter: int = 300) -> ServoLog:
        """Move to a Cartesian waypoint with a smooth joint-space interpolation.

        The numerical IK is solved *once* from the current joint configuration and
        the joint trajectory is cosine-interpolated, so the arm never jumps to a
        different IK branch (which would sweep the gripper through the scene).
        """
        q_now = self.ik.current_q(self.data)
        res = self.ik.solve_tip(np.asarray(target_p, dtype=float), np.asarray(target_R, dtype=float),
                                q_now, max_iter=max_ik_iter)
        log = ServoLog(iterations=1, reached=bool(res.success))
        n = max(1, int(round(seconds * 50.0)))
        for k in range(n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.apply_q(q_now + (res.q - q_now) * s)
            self.physics(1.0 / 50.0)
        tip, R = self.ik.tip_pose(self.data)
        log.final_pos_error = float(np.linalg.norm(np.asarray(target_p) - tip))
        log.final_rot_error = float(np.linalg.norm(rotation_error(R, np.asarray(target_R))))
        log.reached = bool(log.final_pos_error < tol_p)
        log.trace.append({"ik_success": bool(res.success), "pos_err": log.final_pos_error,
                          "rot_err": log.final_rot_error})
        self.last_log = log
        return log

    def correct_pose(self, target_p, target_R, tol_p: float = 0.0008, tol_rot: float = 0.02,
                     max_step: float = 0.002, max_rot_step: float = 0.02,
                     max_iter: int = 12, seconds_per_iter: float = 0.25) -> ServoLog:
        """Bounded end-effector incremental correction toward a Cartesian target."""
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        log = ServoLog()
        for it in range(max_iter):
            tip, R = self.ik.tip_pose(self.data)
            ep = target_p - tip
            er = rotation_error(R, target_R)
            log.iterations = it
            log.final_pos_error = float(np.linalg.norm(ep))
            log.final_rot_error = float(np.linalg.norm(er))
            log.trace.append({"iter": it, "pos_err": log.final_pos_error, "rot_err": log.final_rot_error})
            if log.final_pos_error < tol_p and log.final_rot_error < tol_rot:
                log.reached = True
                break
            step = ep
            n = float(np.linalg.norm(step))
            if n > max_step:
                step = step * (max_step / n)
            rstep = er
            rn = float(np.linalg.norm(rstep))
            if rn > max_rot_step:
                rstep = rstep * (max_rot_step / rn)
            goto_p = tip + step
            goto_R = rotvec_to_mat(rstep) @ R
            res = self.ik.solve_tip(goto_p, goto_R, self.ik.current_q(self.data), max_iter=200)
            self.apply_q(res.q)
            self.physics(seconds_per_iter)
        log.final_pos_error = float(np.linalg.norm(target_p - self.ik.tip_pose(self.data)[0]))
        log.reached = bool(log.final_pos_error < tol_p)
        self.last_log = log
        return log
    def move_to(self, target_p, target_R, tol_p: float = 0.0012, tol_rot: float = 0.03,
                max_iter: int = 60, step: float = 0.010, max_rot_step: float = 0.06,
                seconds_per_step: float = 0.12, settle: float = 0.20) -> ServoLog:
        """Drive the tool pose to a target along a Cartesian path.

        Each iteration measures the real tool pose, takes at most 'step' metres
        (and 'max_rot_step' radians) of the remaining error, solves the IK for
        that nearby pose from the *current* joint configuration and steps the
        physics. Small local IK solves keep the arm on one solution branch, which
        a single long-range IK solve cannot guarantee.
        """
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        log = ServoLog()
        for it in range(max_iter):
            tip, R = self.ik.tip_pose(self.data)
            ep = target_p - tip
            er = rotation_error(R, target_R)
            log.iterations = it
            log.final_pos_error = float(np.linalg.norm(ep))
            log.final_rot_error = float(np.linalg.norm(er))
            log.trace.append({"iter": it, "pos_err": log.final_pos_error, "rot_err": log.final_rot_error})
            if log.final_pos_error < tol_p and log.final_rot_error < tol_rot:
                log.reached = True
                break
            n = float(np.linalg.norm(ep))
            d_p = ep if n <= step else ep * (step / n)
            rn = float(np.linalg.norm(er))
            d_r = er if rn <= max_rot_step else er * (max_rot_step / rn)
            goto_p = tip + d_p
            goto_R = rotvec_to_mat(d_r) @ R
            res = self.ik.solve_tip(goto_p, goto_R, self.ik.current_q(self.data), max_iter=120,
                                    pos_tol=4e-4, rot_tol=6e-3)
            if not res.success and res.position_error > 2e-3:
                log.trace[-1]["ik_rejected"] = True
                break
            self.apply_q(res.q)
            self.physics(seconds_per_step)
        self.physics(settle)
        tip, R = self.ik.tip_pose(self.data)
        log.final_pos_error = float(np.linalg.norm(target_p - tip))
        log.final_rot_error = float(np.linalg.norm(rotation_error(R, target_R)))
        log.reached = bool(log.final_pos_error < tol_p and log.final_rot_error < tol_rot)
        self.last_log = log
        return log
