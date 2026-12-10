import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_scene import build_scene
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
obj = np.asarray(d.xpos[int(m.body("cyl_root").id)], float)
lw = int(m.body("item_1/left_wrist_pitch_link").id)
print("object", np.round(obj, 4))
print("LEFT wrist at qpos0:", np.round(d.xpos[lw], 4))
for g in range(m.ngeom):
    if int(m.geom_bodyid[g]) == int(m.jnt_bodyid[int(m.joint("item_1/left_jaw_left_finger_joint").id)]):
        print("  left pad geom centre", np.round(d.geom_xpos[g], 4), "pos", np.round(m.geom_pos[g], 4))
names = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
         "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint"]
print()
print("left-arm tuck candidates (offset added to qpos0):")
for tag, off in (("raise", [0.9, 0, 0, 0.7, 0, 0, 0]),
                 ("raise2", [1.2, 0.3, 0, 1.0, 0, 0, 0]),
                 ("elbow", [0.4, 0, 0, 1.3, 0, 0, 0]),
                 ("back", [-0.5, 0, 0, 1.0, 0, 0, 0])):
    d.qpos[:] = m.qpos0
    for n, o in zip(names, off):
        d.qpos[int(m.jnt_qposadr[int(m.joint("item_1/" + n).id)])] += o
    mujoco.mj_forward(m, d)
    dist = float(np.linalg.norm(d.xpos[lw] - obj))
    print("  %-8s left wrist=%s  dist_to_obj=%.3f m" % (tag, np.round(d.xpos[lw], 4), dist))