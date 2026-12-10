import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_demo import GraspDemo
from z1_grasp_scene import build_scene
from m2_2_kinematics import R_TOP

demo = GraspDemo(build_scene(), Path("/tmp/z1dbg3"))
ik, sik, d, m = demo.ik, demo.sik, demo.d, demo.m
obj0 = np.asarray(demo.cyl()["pos"], float)
sol = sik.solve(np.array([obj0[0] - 0.09, obj0[1] - 0.06, obj0[2] + 0.15]), R_TOP)
d.qpos[ik.qadr] = sol["q"]; mujoco.mj_forward(m, d)
for i, a in enumerate(ik.ctrl_ids): d.ctrl[int(a)] = float(sol["q"][i])
d.ctrl[demo.lf] = 0.0; d.ctrl[demo.rf] = 0.0
grasp = np.array([obj0[0] - 0.00475, obj0[1], obj0[2] + 0.05 - 0.02 + 0.07])
demo.servo_to(grasp, (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.08, log=False)


def pad_verts(side):
    body = int(m.body("item_1/right_jaw_%s_finger_link" % side).id)
    pts = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != body:
            continue
        mid = int(m.geom_dataid[g])
        v0, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        v = np.asarray(m.mesh_vert[v0:v0 + n], dtype=float)
        Rg = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
        pg = np.asarray(d.geom_xpos[g], dtype=float)
        pts.append(v @ Rg.T + pg)
    return np.concatenate(pts)

L, R = pad_verts("left"), pad_verts("right")
obj = np.asarray(d.xpos[int(m.body("cyl_root").id)], float)
print("TCP", np.round(sik.tcp()[0], 4), " object", np.round(obj, 4))
print("pad clouds L%s R%s   z-range L %.3f..%.3f  R %.3f..%.3f" % (L.shape, R.shape, L[:,2].min(), L[:,2].max(), R[:,2].min(), R[:,2].max()))
for lo, hi, tag in ((0.20, 0.24, "object top band"), (0.15, 0.24, "upper object"), (0.13, 0.24, "whole object")):
    sL = L[(L[:, 2] >= lo) & (L[:, 2] <= hi)]
    sR = R[(R[:, 2] >= lo) & (R[:, 2] <= hi)]
    if len(sL) and len(sR):
        print("  %-16s z%.2f-%.2f  L y[%.4f,%.4f] n=%d | R y[%.4f,%.4f] n=%d | gap %.1f mm"
              % (tag, lo, hi, sL[:,1].min(), sL[:,1].max(), len(sL), sR[:,1].min(), sR[:,1].max(), len(sR),
                 1000 * (sL[:,1].min() - sR[:,1].max())))
    else:
        print("  %-16s z%.2f-%.2f  no vertices (L=%d R=%d)" % (tag, lo, hi, len(sL), len(sR)))