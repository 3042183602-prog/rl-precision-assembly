"""Z1 diagnosis - step 6: a stable Cartesian servo (integral on the measured pose error).

The arm has a repeatable 5-30 mm static sag under load, so neither a single IK call nor a 1.5 mm
bounded fixed-point converges. This prototype integrates the measured error into the COMMANDED
tool pose and checks convergence at the two poses the demo needs.
"""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m)
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)


def cart_servo(target, iters=40, settle=0.06, tol_mm=1.0, clip_m=0.06):
    target = np.asarray(target, dtype=float)
    cmd = target.copy()
    hist = []
    for it in range(iters):
        res = ik.solve_tip(cmd, R_TOP, ik.current_q(d), max_iter=300)
        servo.apply_q(res.q)
        for _ in range(max(1, int(round(settle / 0.01)))):
            servo.physics(0.01)
        p, R = ik.tip_pose(d)
        ep = target - p
        hist.append(float(np.linalg.norm(ep)))
        if 1000.0 * hist[-1] < tol_mm:
            break
        cmd = target + np.clip(cmd + ep - target, -clip_m, clip_m)
    p, R = ik.tip_pose(d)
    return hist, p, float(np.linalg.norm(rotation_error(R, R_TOP)))


for tgt in ([0.49, 0.06, 0.630], [0.49, 0.06, 0.700], [0.52, 0.06, 0.570]):
    hist, p, rot = cart_servo(tgt)
    print("target=%s  final_err=%.1f mm  rot=%.3f  iters=%d  trace(mm)=%s"
          % (np.round(tgt, 3), 1000 * hist[-1], rot, len(hist),
             [round(1000 * h, 1) for h in hist[:8]]))