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
print("%-28s %-10s %-10s %s" % ("target wrist xyz", "ik_ok", "pos_err_mm", "note"))
for x, y, z in [(0.515, 0.06, 0.627), (0.515, 0.06, 0.65), (0.515, 0.06, 0.68),
                (0.515, 0.06, 0.70), (0.515, 0.06, 0.72), (0.515, 0.06, 0.75),
                (0.515, 0.06, 0.78), (0.52, 0.06, 0.63), (0.50, 0.06, 0.66),
                (0.47, 0.06, 0.70), (0.55, 0.06, 0.70)]:
    q0 = np.asarray(ik.current_q(d), dtype=float)
    res = ik.solve_tip(np.array([x, y, z]), R_TOP, q0, max_iter=800)
    print("%-28s %-10s %-10.3f %s" % (np.round([x, y, z], 3), bool(res.success),
                                       1000 * res.position_error, ""))