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
names = {}
for k in range(50):
    servo.physics(0.05)
    hits = set()
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        n1 = (m.geom(g1).name or "?") + "|" + m.body(int(m.geom_bodyid[g1])).name
        n2 = (m.geom(g2).name or "?") + "|" + m.body(int(m.geom_bodyid[g2])).name
        hits.add(tuple(sorted([n1, n2])))
    for h in hits:
        names[h] = names.get(h, 0) + 1
print("contact pairs seen while commanding the grasp pose (50 x 50 ms):")
for h, c in sorted(names.items(), key=lambda kv: -kv[1])[:12]:
    print("  %3d x  %s  <->  %s" % (c, h[0], h[1]))