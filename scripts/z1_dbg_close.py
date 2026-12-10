import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_demo import GraspDemo
from z1_grasp_scene import build_scene

demo = GraspDemo(build_scene(), Path("/tmp/z1dbg"))
ik = demo.ik; sik = demo.sik; d = demo.d; m = demo.m
# park
obj0 = np.asarray(demo.cyl()["pos"], float)
park = np.array([obj0[0] - 0.090, obj0[1] - 0.060, obj0[2] + 0.150])
sol = sik.solve(park, __import__("m2_2_kinematics").R_TOP)
d.qpos[ik.qadr] = sol["q"]; mujoco.mj_forward(m, d)
for i, a in enumerate(ik.ctrl_ids): d.ctrl[int(a)] = float(sol["q"][i])
d.ctrl[demo.lf] = 0.0; d.ctrl[demo.rf] = 0.0
print("object", np.round(demo.cyl()["pos"], 4))
grasp = np.array([obj0[0] - 0.00475, obj0[1], obj0[2] + demo.cyl_half - 0.020 + 0.070])
print("grasp tcp target", np.round(grasp, 4))
r = demo.servo_to(grasp, (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.08, log=False)
print("servo result", r)
print("jaw", demo.jaw_gap())
print("object", np.round(demo.cyl()["pos"], 4))
for step in range(1, 41):
    ql = -0.0002 * step
    qr = 0.0002 * step
    demo.step((ql, qr), 0.02)
    fc = demo.finger_force()
    jaws = demo.jaw_gap()
    if step % 5 == 0 or fc["left"] > 0 or fc["right"] > 0:
        print("step %2d q=%+.4f  gap=%.2f mm  fL=%.2f fR=%.2f  obj=%s  ncon=%d"
              % (step, ql, jaws["gap_width_mm"], fc["left"], fc["right"], np.round(demo.cyl()["pos"], 4), d.ncon))
    if fc["left"] > 0 or fc["right"] > 0:
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            print("     contact", m.geom(g1).name or g1, "<->", m.geom(g2).name or g2, "dist %.5f" % float(d.contact[i].dist))