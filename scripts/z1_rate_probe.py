"""Z1 prototype: resolved-rate Jacobian control (the scheme validated in h1_assembly/env.py)."""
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
q_cmd = np.asarray(ik.current_q(d), float).copy()
LAM = 0.05; MAXSTEP = 0.06; LAG = 0.15


def rate_step(target_p, target_R, gain_p=8.0, gain_r=4.0):
    global q_cmd
    p, R = ik.tip_pose(d)
    ep = np.asarray(target_p, float) - p
    er = rotvec(np.asarray(target_R, float) @ R.T)
    dp = np.clip(gain_p * ep * 0.01, -0.01, 0.01)
    dr = np.clip(gain_r * er * 0.01, -0.06, 0.06)
    mujoco.mj_jacBody(m, d, jacp, jacr, int(ik.body_id))
    J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
    dq = J.T @ np.linalg.solve(J @ J.T + (LAM ** 2) * np.eye(6), np.concatenate([dp, dr]))
    n = float(np.max(np.abs(dq)))
    if n > MAXSTEP: dq *= MAXSTEP / n
    lag = np.asarray(ik.current_q(d), float) - q_cmd
    q_cmd = np.where(np.abs(lag) > LAG, np.asarray(ik.current_q(d), float), q_cmd)
    q_cmd = np.clip(q_cmd + dq, lo, hi)
    for i, a in enumerate(ik.ctrl_ids):
        d.ctrl[int(a)] = float(q_cmd[i])
    servo.physics(0.01)


for tgt in ([0.49, 0.06, 0.630], [0.49, 0.06, 0.700]):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    q_cmd = np.asarray(ik.current_q(d), float).copy()
    servo.apply_q(q_cmd)
    for _ in range(30): servo.physics(0.01)
    errs = []
    for k in range(400):
        rate_step(tgt, R_TOP)
        p, R = ik.tip_pose(d)
        errs.append(1000 * float(np.linalg.norm(np.asarray(tgt) - p)))
    print("target=%s  final=%.1f mm  min=%.1f mm  trace=%s"
          % (np.round(tgt,3), errs[-1], min(errs), [round(e,1) for e in errs[::50]]))