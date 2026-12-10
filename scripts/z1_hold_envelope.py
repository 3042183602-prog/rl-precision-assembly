"""Z1 diagnosis - step 5: the pose the arm can actually HOLD (static-hold envelope).

IK residual is irrelevant if the arm sags when it gets there. For every candidate wrist pose the
arm is commanded, settled for 1.5 s and then MEASURED. A pose is "holdable" when the realised
wrist is within 5 mm of the target and stays there.
"""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene

scene = build_scene()


def hold_test(target, settle=1.5):
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
    res = ik.solve_tip(np.asarray(target, float), R_TOP, np.zeros(len(ik.joint_ids)), max_iter=800)
    servo.apply_q(res.q)
    for _ in range(int(settle / 0.01)):
        servo.physics(0.01)
    p1, R1 = ik.tip_pose(d)
    for _ in range(50):
        servo.physics(0.01)
    p2, _ = ik.tip_pose(d)
    return (float(np.linalg.norm(np.asarray(target) - p1)),
            float(np.linalg.norm(p2 - p1)),
            float(np.linalg.norm(rotation_error(R1, R_TOP))), p1)


print("wrist hold test at x/y, R_TOP top-down, after 1.5 s settle")
print("%6s %6s %6s | %10s %10s" % ("x", "y", "z", "err_mm", "drift_mm"))
for y in (-0.15, -0.20):
  print("--- y = %.2f" % y)
  for x in (0.44, 0.48, 0.52, 0.56):
    for z in (0.46, 0.52, 0.56, 0.60):
        err, drift, rot, p = hold_test((x, y, z))
        flag = "HOLD" if (1000 * err < 5.0 and 1000 * drift < 3.0) else "----"
        print("%6.3f %6.3f %6.3f | %10.1f %10.1f  %s  realised=%s rot=%.2f"
              % (x, y, z, 1000 * err, 1000 * drift, flag, np.round(p, 3), rot))