"""Z1 prototype 5: Cartesian integral servo with branch-continuous IK seeding."""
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


def go(target, iters=90, settle=0.05, step_m=0.003, tol_mm=1.5):
    target = np.asarray(target, float)
    cmd = target.copy()
    q_seed = np.asarray(ik.current_q(d), float).copy()
    errs = []
    torso = int(m.joint("item_1/body_pitch_joint").id)
    tadr = int(m.jnt_qposadr[torso])
    for k in range(iters):
        res = ik.solve_tip(cmd, R_TOP, q_seed, max_iter=300)
        servo.apply_q(res.q)
        q_seed = np.asarray(res.q, float).copy()
        for _ in range(max(1, int(round(settle / 0.01)))):
            servo.physics(0.01)
        p, R = ik.tip_pose(d)
        ep = target - p
        errs.append(1000 * float(np.linalg.norm(ep)))
        if errs[-1] < tol_mm:
            break
        cmd = cmd + np.clip(ep, -step_m, step_m)
    return errs, float(d.qpos[tadr])


for tgt in ([0.495, -0.175, 0.088], [0.495, -0.175, 0.158]):
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    servo.apply_q(np.asarray(ik.current_q(d), float))
    for _ in range(50): servo.physics(0.01)
    errs, torso = go(tgt)
    print("target=%s final=%.1f mm  iters=%d (%.1f s)  torso_pitch=%.3f  trace=%s"
          % (np.round(tgt, 3), errs[-1], len(errs), 0.05 * len(errs), torso,
             [round(e, 1) for e in errs[::10]]))