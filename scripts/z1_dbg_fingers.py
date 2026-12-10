import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_scene import build_scene
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
lf = int(m.actuator("item_1/right_jaw_left_finger_joint").id)
rf = int(m.actuator("item_1/right_jaw_right_finger_joint").id)
lj = int(m.joint("item_1/right_jaw_left_finger_joint").id)
rj = int(m.joint("item_1/right_jaw_right_finger_joint").id)
lq, rq = int(m.jnt_qposadr[lj]), int(m.jnt_qposadr[rj])
gcyl = int(m.geom("cyl_geom").id)
print("finger jnt type", int(m.jnt_type[lj]), int(m.jnt_type[rj]), "(3 = slide)")
print("qpos0", m.qpos0[lq], m.qpos0[rq], "range", m.jnt_range[lj], m.jnt_range[rj])
# move the arm to the grasp-ish pose first by hand: just close the fingers at the neutral pose
for a in range(m.nu): d.ctrl[a] = float(d.qpos[int(m.actuator_trnid[a,0])])
for k in range(200):
    d.ctrl[lf] = -0.012
    d.ctrl[rf] = 0.012
    mujoco.mj_step(m, d)
print("after closing: q_left=%.4f q_right=%.4f" % (d.qpos[lq], d.qpos[rq]))
print("contacts:", d.ncon)
for i in range(d.ncon):
    g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
    f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
    print("  ", m.geom(g1).name or g1, "<->", m.geom(g2).name or g2, "dist %.5f" % float(d.contact[i].dist), "|f| %.2f" % np.linalg.norm(f6[:3]))
print("finger geom world pos:", [np.round(d.geom_xpos[g],4).tolist() for g in range(m.ngeom) if int(m.geom_bodyid[g])==int(m.jnt_bodyid[lj])])
print("cyl pos", np.round(d.xpos[int(m.body("cyl_root").id)],4))