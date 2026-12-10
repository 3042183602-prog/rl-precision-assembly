"""Z1 grasp diagnosis - step 1: measured finger-pad opening along the closing axis.

All numbers are computed from the compiled model in the WRIST body frame (the frame the
tool poses are expressed in), so they can be compared directly with the grasp targets.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_peg_in_hole_scene import build, resolve  # noqa: E402

CFG = ROOT / "config" / "m2_2_assembly.yaml"
WRIST = "item_1/right_wrist_pitch_link"
LF = "item_1/right_jaw_left_finger_link"
RF = "item_1/right_jaw_right_finger_link"


def geom_corners(m, d, g, frame_pos, frame_mat):
    aabb = np.asarray(m.geom_aabb[g], dtype=float)
    local = np.array([[sx * aabb[3], sy * aabb[4], sz * aabb[5]]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + aabb[:3]
    Rg = np.asarray(d.geom_xmat[g], dtype=float).reshape(3, 3)
    pg = np.asarray(d.geom_xpos[g], dtype=float)
    world = pg + local @ Rg.T
    return (world - frame_pos) @ frame_mat


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    build(CFG)
    m = mujoco.MjModel.from_xml_path(str(resolve(cfg, "scene_out")))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)

    wid = int(m.body(WRIST).id)
    lb = int(m.body(LF).id)
    rb = int(m.body(RF).id)
    lj = int(m.joint("item_1/right_jaw_left_finger_joint").id)
    rj = int(m.joint("item_1/right_jaw_right_finger_joint").id)
    lq, rq = int(m.jnt_qposadr[lj]), int(m.jnt_qposadr[rj])
    lrange = np.asarray(m.jnt_range[lj], dtype=float)
    rrange = np.asarray(m.jnt_range[rj], dtype=float)
    print("left joint range", lrange, " right joint range", rrange, " qpos0 =", m.qpos0[lq], m.qpos0[rq])

    lg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == lb]
    rg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == rb]

    # closing axis: measured in a separated configuration, because the model neutral pose
    # (qpos0 = 0, 0) puts both finger links at the SAME position.
    d.qpos[lq] = float(lrange[0])
    d.qpos[rq] = float(rrange[1])
    mujoco.mj_forward(m, d)
    pw = np.asarray(d.xpos[wid], dtype=float)
    Rw = np.asarray(d.xmat[wid], dtype=float).reshape(3, 3)
    axis_world = np.asarray(d.xpos[lb] - d.xpos[rb], dtype=float)
    sep = float(np.linalg.norm(axis_world))
    axis_world /= sep
    axis = Rw.T @ axis_world
    print("finger separation at q=(-0.04,+0.04): %.4f m" % sep)
    print("closing axis (wrist frame) =", np.round(axis, 4))
    print("grip centre (wrist frame)  =", np.round(Rw.T @ (0.5 * (np.asarray(d.xpos[lb]) + np.asarray(d.xpos[rb])) - pw), 4))
    d.qpos[:] = m.qpos0

    print("")
    print("%-10s %-10s %10s %10s %10s %10s %10s" % (
        "q_left", "q_right", "pad_R_max", "pad_L_min", "gap_mm", "mid[axis]", "closing_range"))
    sweeps = [(0.0, 0.0), (-0.01, 0.01), (-0.02, 0.02), (-0.03, 0.03), (-0.04, 0.04),
              (lrange[0], rrange[0]), (lrange[1], rrange[1])]
    rows = []
    for ql, qr in sweeps:
        d.qpos[lq] = float(np.clip(ql, lrange[0], lrange[1]))
        d.qpos[rq] = float(np.clip(qr, rrange[0], rrange[1]))
        mujoco.mj_forward(m, d)
        pw = np.asarray(d.xpos[wid], dtype=float)
        Rw = np.asarray(d.xmat[wid], dtype=float).reshape(3, 3)
        cL = np.concatenate([geom_corners(m, d, g, pw, Rw) for g in lg])
        cR = np.concatenate([geom_corners(m, d, g, pw, Rw) for g in rg])
        pL = cL @ axis
        pR = cR @ axis
        # R finger sits on the negative side of the axis, L on the positive side
        pad_R_max = float(pR.max())
        pad_L_min = float(pL.min())
        gap = (pad_L_min - pad_R_max) * 1000.0
        mid = 0.5 * (pad_L_min + pad_R_max)
        rows.append((float(d.qpos[lq]), float(d.qpos[rq]), pad_R_max, pad_L_min, gap, mid))
        print("%-10.4f %-10.4f %10.4f %10.4f %10.2f %10.4f %10s"
              % (d.qpos[lq], d.qpos[rq], pad_R_max, pad_L_min, gap, mid,
                 "%.1f..%.1f" % ((pR.min() - pR.max()) * 1000, (pL.min() - pL.max()) * 1000)))

    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    print("")
    print("INTERPRETATION")
    gaps = [r[4] for r in rows]
    print("  measurable pad gap range: %.2f mm .. %.2f mm" % (min(gaps), max(gaps)))
    print("  grip centre offset along closing axis (wrist frame): %.4f m" % rows[-1][5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())