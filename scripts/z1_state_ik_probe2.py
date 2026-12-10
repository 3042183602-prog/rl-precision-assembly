import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from z1_grasp_scene import build_scene
from z1_ik import StateIK

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); sik = StateIK(m, d, ik)

def step(dt=0.01):
    for _ in range(max(1, int(round(dt / m.opt.timestep)))):
        d.qfrc_applied[:] = 0.0
        mujoco.mj_step(m, d)

def go(tgt, iters=60, tol_mm=1.5, clip=0.05, gain=1.0, settle=0.05):
    target = np.asarray(tgt, float)
    cmd = target.copy()
    errs = []
    for k in range(iters):
        r = sik.solve(cmd, R_TOP)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(r["q"][i])
        step(settle)
        p, R = sik.tcp()
        ep = target - p
        errs.append(1000 * float(np.linalg.norm(ep)))
        if errs[-1] < tol_mm:
            break
        cmd = target + np.clip(cmd + gain * ep - target, -clip, clip)
    return errs, sik.tcp()

for gain in (0.6, 1.0):
    for tgt in ([0.47, -0.175, 0.210],):
        d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
        errs, (p, R) = go(tgt, gain=gain)
        print("gain=%.1f tgt=%s final=%.2f mm iters=%d (%.1f s) rot=%.3f realised=%s trace=%s"
              % (gain, np.round(tgt, 3), errs[-1], len(errs), 0.05 * len(errs),
                 float(np.linalg.norm(rotation_error(R, R_TOP))), np.round(p, 4),
                 [round(e, 1) for e in errs[:10]]))