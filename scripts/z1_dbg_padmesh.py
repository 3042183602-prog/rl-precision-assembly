import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_scene import build_scene
m = mujoco.MjModel.from_xml_path(str(build_scene())); d = mujoco.MjData(m); d.qpos[:] = m.qpos0
mujoco.mj_forward(m, d)

def pad_verts(side):
    body = int(m.body("item_1/right_jaw_%s_finger_link" % side).id)
    out = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != body:
            continue
        mid = int(m.geom_dataid[g])
        v0, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        v = np.asarray(m.mesh_vert[v0:v0 + n], dtype=float)
        Rg = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
        pg = np.asarray(d.geom_xpos[g], dtype=float)
        out.append(v @ Rg.T + pg)
    return np.concatenate(out)

L, R = pad_verts("left"), pad_verts("right")
obj = np.asarray(d.xpos[int(m.body("cyl_root").id)], float)
cy, cz, cr, ch = obj[1], obj[2], 0.011, 0.05
print("object centre", np.round(obj, 4), "span z", round(cz - ch, 3), "..", round(cz + ch, 3))
print("pad vertex clouds: L %s  R %s" % (L.shape, R.shape))
for lo, hi in ((cz - ch, cz + ch), (cz + 0.01, cz + 0.05), (cz + ch - 0.02, cz + ch)):
    selL = L[(L[:, 2] >= lo) & (L[:, 2] <= hi)]
    selR = R[(R[:, 2] >= lo) & (R[:, 2] <= hi)]
    if len(selL) == 0 or len(selR) == 0:
        print("  z %.3f..%.3f : no pad vertices in that band" % (lo, hi))
        continue
    # along the closing axis (world y): the pad nearest the object on each side
    print("  z %.3f..%.3f : L y %.4f..%.4f (n=%d)  R y %.4f..%.4f (n=%d)  -> gap %.1f mm"
          % (lo, hi, selL[:, 1].min(), selL[:, 1].max(), len(selL),
             selR[:, 1].min(), selR[:, 1].max(), len(selR),
             1000 * (selL[:, 1].min() - selR[:, 1].max())))
print()
print("pad y at the grasp band, and the object surface y: object spans y %.4f .. %.4f"
      % (cy - cr, cy + cr))