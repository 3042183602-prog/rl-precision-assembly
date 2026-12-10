import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene
scene = build_scene()
m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
target = np.array([0.46, 0.06, 0.700])
print("initial wrist", np.round(ik.tip_pose(d)[0], 4))
res = ik.solve_tip(target, R_TOP, np.zeros(len(ik.joint_ids)), max_iter=800)
print("home IK from zeros: success", res.success, "err_mm", round(1000*res.position_error, 3))
d.qpos[ik.qadr] = res.q; servo.apply_q(res.q)
for _ in range(80): servo.physics(0.01)
w = ik.tip_pose(d)[0]
print("after 0.8 s: wrist", np.round(w, 4), "target", target, "err_mm", round(1000*np.linalg.norm(w-target),2))
print("arm q measured", np.round(ik.current_q(d), 4))
print("arm q commanded", np.round(res.q, 4))
res2 = ik.solve_tip(target, R_TOP, ik.current_q(d), max_iter=800)
print("re-IK from measured q: success", res2.success, "err_mm", round(1000*res2.position_error,3), "q", np.round(res2.q,4))
res3 = ik.solve_tip(target, R_TOP, res.q, max_iter=800)
print("re-IK from commanded q: success", res3.success, "err_mm", round(1000*res3.position_error,3))