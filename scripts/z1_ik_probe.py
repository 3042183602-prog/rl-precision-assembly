"""Z1 diagnosis - step 4: FK-verified IK reachability near the grasp pose."""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from z1_grasp_scene import build_scene
from z1_ik import VerifiedIK

m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m)
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
ik = RightArmKinematics(m); vik = VerifiedIK(m, d, ik)
print("%-22s %-10s %-10s %-10s %s" % ("target wrist", "pos_err_mm", "rot_err", "iters", "q_seed"))
seeds = {"zeros": np.zeros(len(ik.joint_ids))}
for t in [(0.49, 0.06, 0.630), (0.49, 0.06, 0.660), (0.49, 0.06, 0.690),
          (0.49, 0.06, 0.720), (0.46, 0.06, 0.700), (0.52, 0.06, 0.630),
          (0.55, 0.06, 0.650), (0.58, 0.06, 0.680)]:
    tt = np.array(t, float)
    r = vik.solve(tt, R_TOP, q_seed=np.zeros(len(ik.joint_ids)))
    print("%-22s %-10.3f %-10.5f %-10d %s" % (np.round(t, 3), 1000 * r["pos_error"],
                                               r["rot_error"], r["iterations"], "zeros"))