import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics, rotation_error
from m2_2_servo import TipServo

def hold(scene, target, settle=1.5, tag=""):
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
    res = ik.solve_tip(np.asarray(target, float), R_TOP, np.zeros(len(ik.joint_ids)), max_iter=800)
    servo.apply_q(res.q)
    for _ in range(int(settle / 0.01)): servo.physics(0.01)
    p, R = ik.tip_pose(d)
    print("%-22s target=%s realised=%s err=%6.1f mm rot=%.3f  ik_claim=%.2f" % (
        tag, np.round(target,3), np.round(p,3), 1000*np.linalg.norm(np.asarray(target)-p),
        float(np.linalg.norm(rotation_error(R, R_TOP))), 1000*res.position_error))

S = ROOT / "assets/scenes"
hold(S / "m2_2_assembly.xml", [0.52, 0.06, 0.535], tag="assembly@0.535")
hold(S / "m2_2_assembly.xml", [0.52, 0.06, 0.570], tag="assembly@0.570")
hold(S / "z1_grasp_demo.xml", [0.52, 0.06, 0.535], tag="z1scene@0.535")
hold(S / "z1_grasp_demo.xml", [0.52, 0.06, 0.570], tag="z1scene@0.570")