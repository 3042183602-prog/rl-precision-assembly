import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from z1_grasp_scene import build_scene
from z1_ik import StateIK
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); sik = StateIK(m, d, ik)
cid = int(m.body("cyl_root").id)
gcyl = int(m.geom("cyl_geom").id)
obj0 = np.asarray(d.xpos[cid], float)
park = np.array([obj0[0] - 0.090, obj0[1] - 0.060, obj0[2] + 0.150])
sol = sik.solve(park, R_TOP)
print("park tcp target", np.round(park,4), "ik err %.1f mm" % (1000*sol["pos_error"]), "margin %.3f" % sol["joint_margin"])
d.qpos[ik.qadr] = sol["q"]
mujoco.mj_forward(m, d)
for i, a in enumerate(ik.ctrl_ids): d.ctrl[int(a)] = float(sol["q"][i])
d.ctrl[int(m.actuator("item_1/right_jaw_left_finger_joint").id)] = 0.0
d.ctrl[int(m.actuator("item_1/right_jaw_right_finger_joint").id)] = 0.0
print("after park: tcp", np.round(sik.tcp()[0],4), "obj", np.round(d.xpos[cid],4))
for k in range(60):
    for _ in range(5):
        d.qfrc_applied[:] = 0.0
        mujoco.mj_step(m, d)
    if k % 5 == 0:
        hits = []
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            if gcyl in (g1, g2):
                other = g2 if g1 == gcyl else g1
                hits.append((m.geom(other).name or ("g%d" % other), m.body(int(m.geom_bodyid[other])).name))
        print("t=%.2f obj=%s vel=%.3f hits=%s" % (d.time, np.round(d.xpos[cid],4), float(np.linalg.norm(d.cvel[cid][:3])), hits))