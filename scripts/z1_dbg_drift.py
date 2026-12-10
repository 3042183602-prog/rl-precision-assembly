import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m)
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
res = ik.solve_tip(np.array([0.49, 0.06, 0.63]), R_TOP, np.zeros(len(ik.joint_ids)), max_iter=800)
servo.apply_q(res.q)
q0 = d.qpos.copy()
for _ in range(150): servo.physics(0.01)
q1 = d.qpos.copy()
p0 = ik.tip_pose(d)[0]
for _ in range(100): servo.physics(0.01)
p1 = ik.tip_pose(d)[0]
print("wrist after 1.5s:", np.round(p0, 4), " after 2.5s:", np.round(p1, 4))
print("joint drift (qpos - qpos0) at t=1.5s, sorted by |dq|:")
dqa = q1 - q0
order = np.argsort(-np.abs(dqa))[:12]
for j in order:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) if False else None
    print("   qpos[%2d] dq=%+.4f  (adr %d)" % (j, dqa[j], j))
print("names via qposadr:")
for jj in range(m.njnt):
    adr = int(m.jnt_qposadr[jj])
    if np.abs(q1[adr] - q0[adr]) > 0.01:
        print("   %-42s dq=%+.4f  range=%s" % (m.joint(jj).name, q1[adr]-q0[adr], np.round(m.jnt_range[jj],3)))