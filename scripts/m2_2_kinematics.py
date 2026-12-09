#!/usr/bin/env python3
"""Numerical IK and tool-frame helpers for the M2.2 right arm.

The IK is a damped least-squares solver over the seven right-arm DOFs. It acts
on an isolated MjData and never changes the physics state used by the caller.
No inverse-kinematics library or model modification is required.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
]
# Grasp-centre frame: wrist-pitch body origin + 0.134 m along the hand approach
# axis. The vendor finger pads span x = 0.117 .. 0.151 m in the wrist frame (jaw
# link at 0.102 m + mesh extent 0.015...0.049 m), so 0.134 m is the middle of
# the pad surface: a grasped object sits between the pads.
TOOL_OFFSET = 0.134
# Top grasp of a vertical peg: tool x points down, y is the jaw opening axis.
R_TOP = np.column_stack((
    np.array([0.0, 0.0, -1.0]),
    np.array([0.0, -1.0, 0.0]),
    np.array([-1.0, 0.0, 0.0]),
))
R_IDENTITY = np.eye(3)
# Rotation that turns the side-grasped horizontal peg (axis = local x) into
# a vertical peg: local x -> world +z, local y -> world +y, local z -> world -x.
R_VERT = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int
    position_error: float
    rotation_error: float


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                      (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                      0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                      (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def rotation_error(R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    qc = _mat_to_quat(R_current)
    qt = _mat_to_quat(R_target)
    qe = _quat_mul(qt, np.array([qc[0], -qc[1], -qc[2], -qc[3]]))
    if qe[0] < 0.0:
        qe = -qe
    v = qe[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-10:
        return np.zeros(3)
    return v / s * (2.0 * math.atan2(s, qe[0]))


class RightArmKinematics:
    def __init__(self, model, body_name: str = "item_1/right_wrist_pitch_link"):
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self.body_id = int(model.body(body_name).id)
        self.joint_ids = [int(model.joint("item_1/" + n).id) for n in RIGHT_ARM_JOINTS]
        self.qadr = np.array([int(model.jnt_qposadr[j]) for j in self.joint_ids], dtype=int)
        self.dofs = np.array([int(model.jnt_dofadr[j]) for j in self.joint_ids], dtype=int)
        self.ctrl_ids = np.array([int(model.actuator("item_1/" + n).id) for n in RIGHT_ARM_JOINTS], dtype=int)
        self.lo = np.array([float(model.jnt_range[j, 0]) for j in self.joint_ids])
        self.hi = np.array([float(model.jnt_range[j, 1]) for j in self.joint_ids])

    def current_q(self, data) -> np.ndarray:
        return np.asarray(data.qpos[self.qadr], dtype=float).copy()

    def tip_pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        # NOTE: .copy() is required. np.asarray(...) returns a VIEW into the MjData
        # buffer, so a caller that stores R and reads it after another physics step
        # silently sees the new orientation and measures a zero rotation. That exact
        # bug made the first six-axis acceptance test report 0.00 mrad on every
        # rotation axis while the arm was in fact rotating 50 mrad.
        R = np.asarray(data.xmat[self.body_id], dtype=float).reshape(3, 3).copy()
        p = np.asarray(data.xpos[self.body_id], dtype=float).copy()
        return p + R @ np.array([TOOL_OFFSET, 0.0, 0.0]), R

    def solve_tip(self, tip: np.ndarray, R_target: np.ndarray, q0: np.ndarray,
                  max_iter: int = 500, pos_tol: float = 5e-4, rot_tol: float = 5e-3) -> IKResult:
        target = np.asarray(tip, dtype=float) - np.asarray(R_target) @ np.array([TOOL_OFFSET, 0.0, 0.0])
        q = np.asarray(q0, dtype=float).copy()
        last_pos = last_rot = float("inf")
        for it in range(max_iter):
            self.ik_data.qpos[:] = self.model.qpos0
            self.ik_data.qpos[self.qadr] = q
            mujoco.mj_forward(self.model, self.ik_data)
            p = np.asarray(self.ik_data.xpos[self.body_id])
            Rc = np.asarray(self.ik_data.xmat[self.body_id]).reshape(3, 3)
            ep = target - p
            er = rotation_error(Rc, R_target)
            last_pos = float(np.linalg.norm(ep))
            last_rot = float(np.linalg.norm(er))
            if last_pos < pos_tol and last_rot < rot_tol:
                return IKResult(q.copy(), True, it, last_pos, last_rot)
            jp = np.zeros((3, self.model.nv))
            jr = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.ik_data, jp, jr, self.body_id)
            J = np.vstack([jp[:, self.dofs], jr[:, self.dofs]])
            e = np.concatenate([ep, er])
            if not (np.isfinite(J).all() and np.isfinite(e).all()):
                # Guard against a non-finite Jacobian/residual: feeding LAPACK a NaN
                # matrix is what produced the SIGSEGV this project chased for two
                # rounds (crash_repro.log: numpy/linalg pinv -> the SVD in gesdd).
                return IKResult(q.copy(), False, it, last_pos, last_rot)
            A = J @ J.T + 0.03 ** 2 * np.eye(6)
            if not np.isfinite(A).all():
                return IKResult(q.copy(), False, it, last_pos, last_rot)
            dq = J.T @ np.linalg.solve(A, e)
            # Small posture regularisation keeps the elbow/wrist away from arbitrary
            # null-space drift while preserving the pose objective.
            # NOTE: the damped pseudo-inverse is used here instead of np.linalg.pinv.
            # pinv calls LAPACK gesdd, and that call is the exact frame that segfaulted
            # (exit 139) inside env.reset during the friction-DR run. This form needs no
            # SVD, is already damped, and matches the dq line above.
            N = np.eye(7) - J.T @ np.linalg.solve(A, J)
            dq = dq + N @ ((np.asarray(q0) - q) * 0.005)
            if not np.isfinite(dq).all():
                return IKResult(q.copy(), False, it, last_pos, last_rot)
            q = np.clip(q + np.clip(dq, -0.06, 0.06), self.lo + 0.005, self.hi - 0.005)
        return IKResult(q.copy(), False, max_iter, last_pos, last_rot)
