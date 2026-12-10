import sys
from pathlib import Path
import numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z23_side_grasp import SideGrasp
import mujoco
demo = SideGrasp(Path("/tmp/z23dbg2"))
d = demo.d; m = demo.m; ik = demo.ik
demo.hold(0.3, (0.0, 0.0))
obj = np.asarray(demo.cyl()["pos"], float)
grasp = np.array([obj[0] - 0.0185, obj[1], obj[2] + 0.030])
demo.servo_to(grasp - np.array([0.12, 0, 0]), (0.0, 0.0), tol_mm=3.0)
p0, _ = demo.tcp()
for k in range(1, 5):
    demo.servo_to(p0 + (grasp - p0) * (k / 4.0), (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.06)
close = demo.close_until_contact(force_target=2.0)
cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
p0, _ = demo.tcp()
target = p0 + np.array([0.0, 0.0, 0.050])
integral = np.zeros(3)
q_prev = None
print("%3s %8s %8s %8s %9s %9s %9s %9s" % ("it", "cmd_z", "ik_err", "margin", "tcp_z", "dq_max", "ik_err_x", "ik_err_z"))
for it in range(12):
    p, _ = demo.tcp()
    desired = target + integral
    cmd = p + np.clip(desired - p, -0.010, 0.010)
    sol = demo.sik.solve(cmd, np.eye(3))
    q = np.asarray(sol["q"], float)
    dq = 0.0 if q_prev is None else float(np.max(np.abs(q - q_prev)))
    # what does the FK say for the commanded q, with the CURRENT rest state?
    for i, a in enumerate(ik.ctrl_ids):
        d.ctrl[int(a)] = float(q[i])
    demo.step(cmd_f, 0.05)
    p2, _ = demo.tcp()
    integral = np.clip(integral + 0.5 * (target - p2), -0.025, 0.025)
    print("%3d %8.4f %8.2f %8.3f %9.4f %9.5f %9.2f %9.2f"
          % (it, cmd[2], 1000 * sol["pos_error"], sol["joint_margin"], p2[2], dq,
             1000 * (cmd[0] - p2[0]), 1000 * (cmd[2] - p2[2])))
    q_prev = q
print()
print("object z", round(demo.cyl()["z"], 5), " pad force", demo.finger_force())