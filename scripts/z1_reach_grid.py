import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from z1_grasp_scene import build_scene
scene = build_scene()
m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m); d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m)
print("pos_err_mm grid over (x, z) at y=0.06, R_TOP")
zs = [0.60, 0.65, 0.70, 0.75, 0.80]
print("%6s" % "x\\z" + "".join("%9.2f" % z for z in zs))
for x in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
    row = []
    for z in zs:
        q0 = np.asarray(ik.current_q(d), dtype=float)
        res = ik.solve_tip(np.array([x, 0.06, z]), R_TOP, q0, max_iter=800)
        row.append(1000 * res.position_error)
    print("%6.2f" % x + "".join("%9.2f" % v for v in row))