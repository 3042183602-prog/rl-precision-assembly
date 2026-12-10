import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene
from z1_ik import StateIK

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik); sik = StateIK(m, d, ik)

def step(dt=0.01):
    for _ in range(max(1, int(round(dt / m.opt.timestep)))):
        d.qfrc_applied[:] = 0.0
        mujoco.mj_step(m, d)

def go(tgt, iters=40, tol_mm=1.0):
    target = np.asarray(tgt, float)
    errs = []
    for k in range(iters):
        r = sik.solve(target, R_TOP)
        q = np.asarray(r["q"], float)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(q[i])
        step(0.05)
        p, R = sik.tcp()
        errs.append(1000 * float(np.linalg.norm(target - p)))
        if errs[-1] < tol_mm:
            break
    p, R = sik.tcp()
    return errs, p, float(np.linalg.norm(rotation_error(R, R_TOP)))

for tgt in ([0.47, -0.175, 0.210], [0.47, -0.175, 0.260]):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    errs, p, rot = go(tgt)
    print("tgt=%s final=%.2f mm iters=%d (%.1f s) rot=%.3f realised=%s trace=%s"
          % (np.round(tgt, 3), errs[-1], len(errs), 0.05 * len(errs), rot, np.round(p, 4),
             [round(e, 1) for e in errs[:8]]))