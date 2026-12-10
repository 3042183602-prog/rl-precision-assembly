"""M2.3 stage 1 - side-grasp feasibility audit, with an explicit frame convention.

FRAMES (this is the audit the previous round owed you):
  world      : MuJoCo world, z up, floor at z = 0
  base       : body `item_1`, fixed to the world at z = base_lift (0.024 m); NO free joint
  wrist      : body `item_1/right_wrist_pitch_link`  (raw data.xpos / data.xmat)
  TCP        : wrist + R @ [0.134, 0, 0]  - the 0.134 m tool offset along the TOOL x axis
               `RightArmKinematics.tip_pose()` and `solve_tip()` both work in the TCP frame

So "TCP z" and "wrist z" differ by 134 mm along the tool axis. Every number below states its frame.
"""
from __future__ import annotations
import sys
from pathlib import Path
import mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import TOOL_OFFSET, RightArmKinematics  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

R_SIDE = np.eye(3)


def pad_verts(m, d, side):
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


def main():
    scene = build_scene()
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    ik = RightArmKinematics(m)
    sik = StateIK(m, d, ik)
    wid = int(m.body("item_1/right_wrist_pitch_link").id)
    cyl = int(m.body("cyl_root").id)

    print("=" * 84)
    print("1. FRAME CONVENTION")
    print("=" * 84)
    w, _ = ik.tip_pose(d)
    body = np.asarray(d.xpos[wid], dtype=float)
    print("  TOOL_OFFSET                 = %.4f m" % TOOL_OFFSET)
    print("  wrist body (world)          = %s" % np.round(body, 4))
    print("  TCP = wrist + R@[off,0,0]   = %s" % np.round(w, 4))
    print("  |TCP - wrist|               = %.4f m  (must equal TOOL_OFFSET)" % np.linalg.norm(w - body))
    print("  => every tip_pose/solve_tip number in this project is a TCP number;")
    print("     a wrist height is 134 mm below the TCP along the tool axis.")

    print()
    print("=" * 84)
    print("2. OBJECT (measured)")
    print("=" * 84)
    o = np.asarray(d.xpos[cyl], dtype=float)
    g = int(m.geom("cyl_geom").id)
    print("  centre (world)  = %s" % np.round(o, 4))
    print("  radius / half-h = %.4f / %.4f m  (dia %.1f mm, height %.1f mm)"
          % (float(m.geom_size[g][0]), float(m.geom_size[g][1]),
             2000 * float(m.geom_size[g][0]), 2000 * float(m.geom_size[g][1])))
    print("  axis = world z (cylinder geom, identity quat);  mass = %.3f kg" % float(m.body_mass[cyl]))

    print()
    print("=" * 84)
    print("3. PAD GEOMETRY IN THE TCP FRAME for the side-grasp orientation R_SIDE = I")
    print("=" * 84)
    probe_tcp = np.array([0.42, -0.175, 0.30])
    sol = sik.solve(probe_tcp, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
    d.qpos[ik.qadr] = sol["q"]
    mujoco.mj_forward(m, d)
    tcp, Rt = sik.tcp()
    print("  probe TCP = %s (target %s) err %.2f mm margin %.3f rad"
          % (np.round(tcp, 4), np.round(probe_tcp, 4), 1000 * sol["pos_error"], sol["joint_margin"]))
    Lp = pad_verts(m, d, "left")
    Rp = pad_verts(m, d, "right")
    for name, pts in (("left", Lp), ("right", Rp)):
        loc = (pts - tcp) @ Rt
        print("  %-5s pad x %+.4f..%+.4f  y %+.4f..%+.4f  z %+.4f..%+.4f (n=%d)"
              % (name, loc[:, 0].min(), loc[:, 0].max(), loc[:, 1].min(), loc[:, 1].max(),
                 loc[:, 2].min(), loc[:, 2].max(), len(loc)))
    L = (Lp - tcp) @ Rt
    Rq = (Rp - tcp) @ Rt
    pad_centre_x = 0.5 * (min(L[:, 0].min(), Rq[:, 0].min()) + max(L[:, 0].max(), Rq[:, 0].max()))
    print("  jaw opening (tool y): L inner %+.4f, R inner %+.4f -> gap %.1f mm"
          % (L[:, 1].min(), Rq[:, 1].max(), 1000 * (L[:, 1].min() - Rq[:, 1].max())))
    print("  pad extent (tool x): %+.4f .. %+.4f  -> pad centre %+.4f"
          % (L[:, 0].min(), L[:, 0].max(), pad_centre_x))
    print("  pad z extent (tool z): %+.4f .. %+.4f" % (L[:, 2].min(), L[:, 2].max()))
    print()
    print("  => side grasp: TCP x = object x - %.4f (pads centred on the object axis)" % pad_centre_x)
    print("     TCP y = object y (the jaw straddles the object left/right),")
    print("     TCP z = object z (grasp at mid height).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())