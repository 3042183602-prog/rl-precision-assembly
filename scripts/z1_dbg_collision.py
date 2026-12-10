import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_scene import build_scene
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
print("compiled collision flags:")
for name in ("right_jaw_left_finger_link", "right_jaw_right_finger_link"):
    b = int(m.body("item_1/" + name).id)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == b:
            print("  %-32s geom %d contype=%d conaffinity=%d condim=%d friction=%s"
                  % (name, g, int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
                     int(m.geom_condim[g]), np.round(m.geom_friction[g][:3], 3)))
g = int(m.geom("cyl_geom").id)
print("  cyl_geom contype=%d conaffinity=%d condim=%d" % (int(m.geom_contype[g]), int(m.geom_conaffinity[g]), int(m.geom_condim[g])))
print()
print("pair rule test (contype1&conaffinity2)|(contype2&conaffinity1):")
lb = int(m.body("item_1/right_jaw_left_finger_link").id)
lg = [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == lb][0]
print("  finger-vs-cyl:", (int(m.geom_contype[lg]) & int(m.geom_conaffinity[g])) | (int(m.geom_contype[g]) & int(m.geom_conaffinity[lg])))
print("  finger-vs-pedestal:", (int(m.geom_contype[lg]) & int(m.geom_conaffinity[int(m.geom("pedestal_top").id)])) | (int(m.geom_contype[int(m.geom("pedestal_top").id)]) & int(m.geom_conaffinity[lg])))