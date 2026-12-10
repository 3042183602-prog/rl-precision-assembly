"""Z1 prototype 4: 20 Hz control (20 physics substeps per command), as in h1_assembly/env.py."""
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
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
dofs = np.asarray(ik.dofs, int); lo = np.asarray(ik.lo, float); hi = np.asarray(ik.hi, float)


def run(target, vmax=0.25, dt=0.05, lam=0.05, lag_rad=0.15, step_max=0.06, max_iters=200, tol_mm=1.5):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    q0 = np.asarray(ik.current_q(d), float).copy()
    servo.apply_q(q0)
    for _ in range(20): servo.physics(dt)
    q_cmd = np.asarray(ik.current_q(d), float).copy()
    errs = []
    for k in range(max_iters):
        p, R = ik.tip_pose(d)
        ep = np.asarray(target, float) - p
        er = rotvec(R_TOP @ R.T)
        errs.append(1000 * float(np.linalg.norm(ep)))
        if errs[-1] < tol_mm: break
        n = float(np.linalg.norm(ep))
        dp = ep * (min(vmax * dt, n) / max(n, 1e-9))
        rn = float(np.linalg.norm(er))
        dr = er * (min(0.5 * dt, rn) / max(rn, 1e-9))
        mujoco.mj_jacBody(m, d, jacp, jacr, int(ik.body_id))
        J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
        dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), np.concatenate([dp, dr]))
        mx = float(np.max(np.abs(dq)))
        if mx > step_max: dq *= step_max / mx
        q_act = np.asarray(ik.current_q(d), float)
        q_cmd = np.where(np.abs(q_act - q_cmd) > lag_rad, q_act, q_cmd)
        q_cmd = np.clip(q_cmd + dq, lo, hi)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(q_cmd[i])
        servo.physics(dt)
    return errs


for vmax in (0.15, 0.30, 0.60):
    errs = run([0.49, 0.06, 0.630], vmax=vmax)
    print("vmax=%.2f  final=%.2f mm  iters=%3d (%.1f s)  trace=%s"
          % (vmax, errs[-1], len(errs), 0.05 * len(errs), [round(e, 1) for e in errs[::20]]))