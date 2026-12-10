"""Z1 diagnosis - step 7: kinematic map of reachable TCP poses (residual + joint margin)."""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from z1_grasp_scene import build_scene

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
ik = RightArmKinematics(m)
lo, hi = np.asarray(ik.lo), np.asarray(ik.hi)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def probe(tip, R):
    res = ik.solve_tip(np.asarray(tip, float), R, np.zeros(len(ik.joint_ids)), max_iter=800)
    margin = float(np.min(np.minimum(res.q - lo, hi - res.q)))
    return 1000 * float(res.position_error), margin


print("R_TOP (tool straight down): residual mm / joint margin rad")
print("%8s" % "z\\x" + "".join("%18.3f" % x for x in (0.45, 0.50, 0.55, 0.60)))
for z in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    row = []
    for x in (0.45, 0.50, 0.55, 0.60):
        e, mg = probe((x, -0.175, z), R_TOP)
        row.append("%7.2f/%7.3f" % (e, mg))
    print("%8.2f" % z + "".join("%18s" % v for v in row))
print()
print("tilted 40 deg about world y (tool leaning back), y=-0.175, x=0.50")
R40 = rot_y(np.radians(40)) @ R_TOP
for z in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
    e, mg = probe((0.50, -0.175, z), R40)
    print("   z=%.2f  residual=%7.2f mm  margin=%7.3f rad  %s" % (z, e, mg, "OK" if e < 1.0 and mg > 0.03 else ""))