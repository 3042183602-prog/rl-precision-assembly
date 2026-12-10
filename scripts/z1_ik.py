"""Z1 grasp demo: state-consistent IK + measured-pose servo.

Why this module exists (measured, see docs/Z1_GRASP_ROOT_CAUSE.md):
  * `RightArmKinematics.solve_tip` solves the IK with every OTHER joint fixed at `qpos0`. On the
    real robot the torso/legs sag under the arm load, so the same joint vector puts the TCP tens of
    millimetres away: the M2.2 demo logs `servo_reached=false` at every phase and ends with a 37.8 mm
    lateral error, i.e. it never reached its targets (the object moved only because of the weld).
  * the tool point is 134 mm past the wrist body, so the point Jacobian - not the body Jacobian -
    has to be used.

Here the IK is solved against the CURRENT full state of the robot and the tool point Jacobian is
taken at the TCP, so a converged solution is a pose the robot can actually realise.
"""
from __future__ import annotations

import mujoco
import numpy as np

TOOL_OFFSET = 0.134   # must match m2_2_kinematics.TOOL_OFFSET


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix (log map), world frame."""
    R = np.asarray(R, dtype=float)
    c = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        return np.zeros(3)
    return a / n * ang


def rotvec_to_mat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


class StateIK:
    """Damped-least-squares IK on the LIVE model state, verified every iteration by FK."""

    def __init__(self, model, data, ik, damping: float = 0.03, max_step: float = 0.08):
        self.m = model
        self.d = data
        self.ik = ik
        self.body_id = int(ik.body_id)
        self.qadr = np.asarray(ik.qadr, dtype=int)
        self.dofs = np.asarray(ik.dofs, dtype=int)
        self.lo = np.asarray(ik.lo, dtype=float)
        self.hi = np.asarray(ik.hi, dtype=float)
        self.damping = float(damping)
        self.max_step = float(max_step)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def tcp(self):
        R = np.asarray(self.d.xmat[self.body_id], dtype=float).reshape(3, 3)
        p = np.asarray(self.d.xpos[self.body_id], dtype=float)
        return p + R @ np.array([TOOL_OFFSET, 0.0, 0.0]), R

    def solve(self, target_p, target_R, q_seed=None, tol_p: float = 3e-4,
              tol_rot: float = 3e-3, max_iter: int = 300) -> dict:
        target_p = np.asarray(target_p, dtype=float)
        target_R = np.asarray(target_R, dtype=float)
        # NOTE: the search temporarily writes candidate joints into the live data (so the FK and
        # the Jacobian are taken in the real state). The live qpos is restored before returning -
        # leaving it modified teleports the robot and injects energy into the next integration step.
        q_backup = np.asarray(self.d.qpos[self.qadr], dtype=float).copy()
        q = np.asarray(self.ik.current_q(self.d) if q_seed is None else q_seed, dtype=float).copy()
        q = np.clip(q, self.lo, self.hi)
        best = (1e9, 1e9, q.copy())
        for _ in range(max_iter):
            # place the arm joints, keep every other joint at its MEASURED value
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            p, R = self.tcp()
            ep = target_p - p
            er = rotvec(target_R @ R.T)
            epn, ern = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if epn < best[0]:
                best = (epn, ern, q.copy())
            if epn < tol_p and ern < tol_rot:
                break
            mujoco.mj_jac(self.m, self.d, self._jacp, self._jacr, p, self.body_id)
            J = np.vstack([self._jacp[:, self.dofs], self._jacr[:, self.dofs]])
            err = np.concatenate([ep, er])
            A = J @ J.T + (self.damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(A, err)
            mx = float(np.max(np.abs(dq)))
            if mx > self.max_step:
                dq *= self.max_step / mx
            q = np.clip(q + dq, self.lo, self.hi)
        self.d.qpos[self.qadr] = best[2]
        mujoco.mj_kinematics(self.m, self.d)
        p, R = self.tcp()
        self.d.qpos[self.qadr] = q_backup
        mujoco.mj_kinematics(self.m, self.d)
        margin = float(np.min(np.minimum(best[2] - self.lo, self.hi - best[2])))
        return {"q": best[2], "pos_error": float(np.linalg.norm(target_p - p)),
                "rot_error": float(np.linalg.norm(rotvec(target_R @ R.T))),
                "joint_margin": margin}