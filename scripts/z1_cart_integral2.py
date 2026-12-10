"""Z1 prototype 6: own stepping (no qfrc_applied) + Cartesian integral correction."""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)


def step(dt=0.01):
    n = max(1, int(round(dt / m.opt.timestep)))
    for _ in range(n):
        servo.hold_posture()
        d.qfrc_applied[:] = 0.0
        mujoco.mj_step(m, d)


def go(target, iters=60, settle=0.05, tol_mm=1.0):
    target = np.asarray(target, float)
    cmd = target.copy()
    q_seed = np.asarray(ik.current_q(d), float).copy()
    errs = []
    for k in range(iters):
        res = ik.solve_tip(cmd, R_TOP, q_seed, max_iter=300)
        servo.apply_q(res.q)
        q_seed = np.asarray(res.q, float).copy()
        step(settle)
        p, R = ik.tip_pose(d)
        ep = target - p
        errs.append(1000 * float(np.linalg.norm(ep)))
        if errs[-1] < tol_mm:
            break
        cmd = cmd + ep
    return errs, p, float(np.linalg.norm(rotation_error(R, R_TOP)))


for tgt in ([0.47, -0.175, 0.210], [0.47, -0.175, 0.260]):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    servo.apply_q(np.asarray(ik.current_q(d), float))
    for _ in range(60): step(0.01)
    errs, p, rot = go(tgt)
    print("tgt=%s final=%.2f mm  iters=%d (%.1f s) rot=%.3f realised=%s trace=%s"
          % (np.round(tgt, 3), errs[-1], len(errs), 0.05 * len(errs), rot, np.round(p, 4),
             [round(e, 1) for e in errs[:10]]))