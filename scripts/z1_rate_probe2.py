"""Z1 prototype 2: re-anchored single-step Jacobian servo (no IK, no accumulator).

Eeach control tick: measure the tool pose, ask for a SMALL Cartesian increment (velocity limited),
convert it to a joint increment with the damped pseudo-inverse of the measured Jacobian, and command
q_measured + dq. Re-anchoring on the measured pose every tick removes the accumulated-branch problem
that made solve_tip jump solutions.
"""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene


def rotvec(R):
    c = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9: return np.zeros(3)
    a = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    n = np.linalg.norm(a)
    return np.zeros(3) if n < 1e-9 else a / n * ang

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m)
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
dofs = np.asarray(ik.dofs, int); lo = np.asarray(ik.lo, float); hi = np.asarray(ik.hi, float)


def servo_to(target_p, target_R, vmax=0.05, wmax=0.4, lam=0.05, dt=0.01, max_iters=600, tol_mm=1.5):
    errs = []
    for k in range(max_iters):
        p, R = ik.tip_pose(d)
        ep = np.asarray(target_p, float) - p
        er = rotvec(np.asarray(target_R, float) @ R.T)
        errs.append(1000 * float(np.linalg.norm(ep)))
        if errs[-1] < tol_mm:
            break
        n = float(np.linalg.norm(ep))
        dp = ep * (vmax * dt / n) if n * 1.0 > vmax * dt else ep
        rn = float(np.linalg.norm(er))
        dr = er * (wmax * dt / rn) if rn > wmax * dt else er
        mujoco.mj_jacBody(m, d, jacp, jacr, int(ik.body_id))
        J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), np.concatenate([dp, dr]))
        mx = float(np.max(np.abs(dq)))
        if mx > 0.03:
            dq *= 0.03 / mx
        q_new = np.clip(np.asarray(ik.current_q(d), float) + dq, lo, hi)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(q_new[i])
        servo.physics(dt)
    return errs


for tgt in ([0.49, 0.06, 0.630], [0.49, 0.06, 0.700], [0.52, 0.06, 0.570]):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    servo.apply_q(np.asarray(ik.current_q(d), float))
    for _ in range(50): servo.physics(0.01)
    errs = servo_to(tgt, R_TOP)
    print("target=%s final=%.2f mm after %.1f s  trace=%s"
          % (np.round(tgt, 3), errs[-1], 0.01 * len(errs), [round(e, 1) for e in errs[::60]]))