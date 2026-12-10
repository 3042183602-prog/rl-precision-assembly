"""Z1 diagnosis - step 3: can the arm actually HOLD a wrist pose near the object?

IK residual is not the question: the position servos sag under load, so each candidate pose is
commanded with iterative correction and the ACHIEVED pose is measured.
"""
import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import R_TOP, RightArmKinematics
from m2_2_servo import TipServo
from z1_grasp_scene import build_scene

scene = build_scene()


def try_pose(target, iters=8):
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    ik = RightArmKinematics(m); servo = TipServo(m, d, ik)
    res = ik.solve_tip(target, R_TOP, np.zeros(len(ik.joint_ids)), max_iter=800)
    q_cmd = np.asarray(res.q, dtype=float)
    for _ in range(iters):
        servo.apply_q(q_cmd)
        for _ in range(40):
            servo.physics(0.01)
        q_act = np.asarray(ik.current_q(d), dtype=float)
        w = ik.tip_pose(d)[0]
        if np.linalg.norm(w - target) < 1.5e-3:
            break
        q_cmd = q_cmd + np.clip(q_cmd - q_act, -0.10, 0.10)
    w = ik.tip_pose(d)[0]
    return float(res.position_error), float(np.linalg.norm(w - target)), w


print("%-24s %-14s %-16s %s" % ("target wrist", "ik_err_mm", "achieved_err_mm", "achieved"))
for t in [(0.49, 0.06, 0.630), (0.49, 0.06, 0.660), (0.49, 0.06, 0.690),
          (0.46, 0.06, 0.630), (0.46, 0.06, 0.700), (0.52, 0.06, 0.630),
          (0.49, 0.06, 0.600), (0.49, 0.00, 0.630), (0.49, 0.06, 0.55)]:
    ikerr, aerr, w = try_pose(np.array(t, dtype=float))
    print("%-24s %-14.2f %-16.2f %s" % (np.round(t, 3), 1000 * ikerr, 1000 * aerr, np.round(w, 4)))