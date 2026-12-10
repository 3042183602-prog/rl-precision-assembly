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

def show(tag):
    p, R = ik.tip_pose(d)
    print("  %-22s wrist=%s rot_err=%.3f" % (tag, np.round(p, 4), float(np.linalg.norm(rotation_error(R, R_TOP)))))

print("neutral pose:"); show("start")
# step 1: coarse IK + joint application, no fine loop
target = np.array([0.49, 0.06, 0.63])
res = ik.solve_tip(target, R_TOP, ik.current_q(d), max_iter=800)
print("IK claims pos_err=%.2f mm rot_err=%.4f" % (1000*res.position_error, res.rotation_error))
servo.apply_q(res.q)
for _ in range(100): servo.physics(0.01)
show("after coarse 1.0s")
for it in range(12):
    p, R = ik.tip_pose(d)
    ep = target - p
    print("   it%-2d err=%6.1f mm" % (it, 1000*np.linalg.norm(ep)))
    if np.linalg.norm(ep) < 1e-3: break
    step = ep * min(1.0, 0.0015/max(np.linalg.norm(ep),1e-9))
    rr = ik.solve_tip(p + step, R_TOP, ik.current_q(d), max_iter=200)
    servo.apply_q(rr.q)
    for _ in range(6): servo.physics(0.01)
show("after fine loop")