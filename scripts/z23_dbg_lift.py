"""M2.3 stage 4 diagnosis: why the arm does not rise while gripping."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z23_side_grasp import SideGrasp

demo = SideGrasp(Path("/tmp/z23dbg"))
d = demo.d; m = demo.m; ik = demo.ik
rep = {}
# settle + approach + close (same as the demo)
demo.hold(0.4, (0.0, 0.0))
obj = np.asarray(demo.cyl()["pos"], float)
grasp = np.array([obj[0] - 0.0185, obj[1], obj[2] + 0.030])
demo.servo_to(grasp - np.array([0.12, 0, 0]), (0.0, 0.0), tol_mm=3.0)
p0, _ = demo.tcp()
for k in range(1, 5):
    demo.servo_to(p0 + (grasp - p0) * (k / 4.0), (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.06)
close = demo.close_until_contact(force_target=2.0)
cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
print("after close: tcp", np.round(demo.tcp()[0], 4), "pad forces", demo.finger_force())
print()
print("lift attempt: pure +z command, logging per iteration")
print("%5s %8s %8s %9s %9s %8s %8s %8s %8s" % ("it", "tcp_z", "err_mm", "qL_meas", "qR_meas", "fL", "fR", "cyl_z", "margin"))
target = demo.tcp()[0] + np.array([0.0, 0.0, 0.050])
integral = np.zeros(3)
for it in range(40):
    p, _ = demo.tcp()
    ep = target - p
    desired = target + integral
    cmd = p + np.clip(desired - p, -0.010, 0.010)
    sol = demo.sik.solve(cmd, np.eye(3))
    for i, a in enumerate(ik.ctrl_ids):
        d.ctrl[int(a)] = float(sol["q"][i])
    demo.step(cmd_f, 0.05)
    p2, _ = demo.tcp()
    integral = np.clip(integral + 0.5 * (target - p2), -0.025, 0.025)
    fc = demo.finger_force()
    if it < 6 or it % 8 == 7:
        print("%5d %8.4f %8.2f %9.5f %9.5f %8.2f %8.2f %8.4f %8.3f"
              % (it, p2[2], 1000 * np.linalg.norm(ep), d.qpos[demo.lq], d.qpos[demo.rq],
                 fc["left"], fc["right"], demo.cyl()["z"], sol["joint_margin"]))
print()
print("cmd joint targets vs measured (max |diff|):",
      round(float(np.max(np.abs(np.asarray(sol["q"]) - np.asarray(ik.current_q(d))))), 4))
# is the object pinned on the pedestal? check contacts
names = []
for i in range(d.ncon):
    g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
    names.append((m.geom(g1).name or g1, m.geom(g2).name or g2, round(float(d.contact[i].dist), 5)))
print("contacts:", names[:8])