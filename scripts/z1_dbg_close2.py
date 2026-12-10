import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_demo import GraspDemo
from z1_grasp_scene import build_scene
from m2_2_kinematics import R_TOP

demo = GraspDemo(build_scene(), Path("/tmp/z1dbg2"))
ik, sik, d, m = demo.ik, demo.sik, demo.d, demo.m
obj0 = np.asarray(demo.cyl()["pos"], float)
park = np.array([obj0[0] - 0.090, obj0[1] - 0.060, obj0[2] + 0.150])
sol = sik.solve(park, R_TOP)
d.qpos[ik.qadr] = sol["q"]; mujoco.mj_forward(m, d)
for i, a in enumerate(ik.ctrl_ids): d.ctrl[int(a)] = float(sol["q"][i])
d.ctrl[demo.lf] = 0.0; d.ctrl[demo.rf] = 0.0
demo.hold(0.4, (0.0, 0.0))
obj = np.asarray(demo.cyl()["pos"], float)
print("object after settle", np.round(obj, 4), "at rest:", round(float(obj[2]),4) == round(float(demo.cyl_rest_z),4))
grasp = np.array([obj[0] - 0.00475, obj[1], obj[2] + demo.cyl_half - 0.020 + 0.070])
pre = grasp + np.array([0.0, 0.0, 0.060])
print("pregrasp", demo.servo_to(pre, (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.08, log=False))
p_pre, _ = demo.tcp()
for k in range(1, 5):
    way = p_pre + (grasp - p_pre) * (k / 4.0)
    print("descend %d" % k, demo.servo_to(way, (0.0, 0.0), tol_mm=2.0, max_iters=30, settle=0.08, log=False))
print("jaw", {k: v for k, v in demo.jaw_gap().items()})
print("object", np.round(demo.cyl()["pos"], 4))
for step in range(1, 41):
    ql, qr = -0.0002 * step, 0.0002 * step
    demo.step((ql, qr), 0.02)
    fc = demo.finger_force(); j = demo.jaw_gap()
    if step % 4 == 0 or fc["left"] + fc["right"] > 0:
        print("step %2d q=%+.4f gap=%.2fmm fL=%.2f fR=%.2f obj=%s"
              % (step, ql, float(j["gap_width_mm"]), fc["left"], fc["right"], np.round(demo.cyl()["pos"], 4)))
        if fc["left"] + fc["right"] > 0:
            for i in range(d.ncon):
                g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
                if demo.cyl_geom in (g1, g2):
                    print("     contact", m.geom(g1).name or g1, "<->", m.geom(g2).name or g2, "dist %.5f" % float(d.contact[i].dist))