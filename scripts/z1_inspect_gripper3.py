"""Z1 grasp diagnosis - step 2: pad geometry in the wrist frame (axis identification)."""
import sys
from pathlib import Path
import mujoco
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_peg_in_hole_scene import build, resolve  # noqa

CFG = ROOT / "config" / "m2_2_assembly.yaml"
WRIST = "item_1/right_wrist_pitch_link"


def main():
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    build(CFG)
    m = mujoco.MjModel.from_xml_path(str(resolve(cfg, "scene_out")))
    d = mujoco.MjData(m); d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    wid = int(m.body(WRIST).id)
    lj = int(m.joint("item_1/right_jaw_left_finger_joint").id)
    rj = int(m.joint("item_1/right_jaw_right_finger_joint").id)
    lq, rq = int(m.jnt_qposadr[lj]), int(m.jnt_qposadr[rj])
    groups = {"L": [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == int(m.jnt_bodyid[lj])],
              "R": [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == int(m.jnt_bodyid[rj])]}

    def cloud(gids):
        pw = np.asarray(d.xpos[wid]); Rw = np.asarray(d.xmat[wid]).reshape(3, 3)
        pts = []
        for g in gids:
            a = np.asarray(m.geom_aabb[g])
            loc = np.array([[sx*a[3], sy*a[4], sz*a[5]] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]) + a[:3]
            Rg = np.asarray(d.geom_xmat[g]).reshape(3, 3); pg = np.asarray(d.geom_xpos[g])
            pts.append(pg + loc @ Rg.T)
        return (np.concatenate(pts) - pw) @ Rw

    for ql, qr, tag in ((0.0, 0.0, "neutral(0,0)"), (-0.04, 0.04, "(-0.04,+0.04)"),
                        (0.0, 0.04, "(0,+0.04)"), (-0.04, 0.0, "(-0.04,0)")):
        d.qpos[lq] = ql; d.qpos[rq] = qr; mujoco.mj_forward(m, d)
        cL, cR = cloud(groups["L"]), cloud(groups["R"])
        print("=== %s" % tag)
        for name, c in (("L", cL), ("R", cR)):
            print("   %s wrist-frame extent  x: %+.4f..%+.4f   y: %+.4f..%+.4f   z: %+.4f..%+.4f"
                  % (name, c[:,0].min(), c[:,0].max(), c[:,1].min(), c[:,1].max(), c[:,2].min(), c[:,2].max()))
        print("   gap along y = %.4f m   along z = %.4f m   (L.min - R.max)"
              % (cL[:,1].min() - cR[:,1].max(), cL[:,2].min() - cR[:,2].max()))
    d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
    pw = np.asarray(d.xpos[wid]); Rw = np.asarray(d.xmat[wid]).reshape(3,3)
    print("wrist world pos", np.round(pw,4), " wrist x-axis(world)", np.round(Rw[:,0],3))
    return 0


raise SystemExit(main())