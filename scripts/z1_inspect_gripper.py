"""Z1 grasp diagnosis - step 0: measured geometry of the gripper, the object and the TCP.

Prints, from the compiled MuJoCo model (not from the render):
  * every geom of the two finger links (type, size, pos, contype/conaffinity, mesh, AABB)
  * the finger joint axes/limits and the achievable pad opening
  * the TCP (wrist body), the pad inner faces and the object, all in world coordinates
  * a collision-capability table for the whole robot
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


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    info = build(CFG)
    scene = resolve(cfg, "scene_out")
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)

    print("=" * 78)
    print("MODEL  ngeom=%d nbody=%d njnt=%d neq=%d nu=%d  timestep=%.4f  gravity=%s"
          % (m.ngeom, m.nbody, m.njnt, m.neq, m.nu, m.opt.timestep, np.round(m.opt.gravity, 3)))
    print("scene:", scene)

    # ---------------- robot collision capability ----------------
    robot_geoms, colliding = [], 0
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        name = m.body(b).name
        if not name.startswith("item_1/"):
            continue
        robot_geoms.append(g)
        if int(m.geom_contype[g]) or int(m.geom_conaffinity[g]):
            colliding += 1
    print("robot geoms: %d, of which with contype|conaffinity != 0: %d" % (len(robot_geoms), colliding))

    # ---------------- finger geoms ----------------
    for side in ("left", "right"):
        jname = "item_1/right_jaw_%s_finger_joint" % side
        jid = int(m.joint(jname).id)
        bid = int(m.jnt_bodyid[jid])
        qadr = int(m.jnt_qposadr[jid])
        print("-" * 78)
        print("FINGER %-5s joint=%s body=%s qpos_adr=%d axis=%s range=%s"
              % (side, jname, m.body(bid).name, qadr, np.round(m.jnt_axis[jid], 3),
                 np.round(m.jnt_range[jid], 4)))
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != bid:
                continue
            mid = int(m.geom_dataid[g])
            mname = m.mesh(mid).name if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and mid >= 0 else "-"
            aabb = np.round(m.geom_aabb[g], 4)
            print("   geom %2d %-28s type=%-2d size=%s pos=%s contype=%d conaffinity=%d mesh=%s"
                  % (g, m.geom(g).name or "<unnamed>", int(m.geom_type[g]),
                     np.round(m.geom_size[g][:3], 4), np.round(m.geom_pos[g], 4),
                     int(m.geom_contype[g]), int(m.geom_conaffinity[g]), mname))
            print("        local AABB (center=%s half=%s)  => local face extent along y: %.4f .. %.4f"
                  % (np.round(aabb[:3], 4), np.round(aabb[3:], 4), aabb[1] - aabb[4], aabb[1] + aabb[4]))

    # ---------------- object ----------------
    print("-" * 78)
    pid = int(m.body("peg_root").id)
    pj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == pid]
    print("OBJECT body=%s pos(world)=%s joints=%s freejoint=%s mass=%.4f kg"
          % (m.body(pid).name, np.round(d.xpos[pid], 4),
             [m.joint(j).name for j in pj],
             any(int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in pj),
             float(m.body_mass[pid])))
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == pid:
            print("   geom %d %s type=%d size=%s contype=%d conaffinity=%d friction=%s"
                  % (g, m.geom(g).name, int(m.geom_type[g]), np.round(m.geom_size[g][:3], 4),
                     int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
                     np.round(m.geom_friction[g][:3], 3)))

    # ---------------- TCP and pad faces vs object ----------------
    print("-" * 78)
    for body in ("item_1/right_wrist_pitch_link", "item_1/right_jaw_left_finger_link",
                 "item_1/right_jaw_right_finger_link"):
        b = int(m.body(body).id)
        print("%-42s world pos=%s" % (body, np.round(d.xpos[b], 4)))
    print("object world pos = %s" % np.round(d.xpos[pid], 4))
    for body in ("item_1/right_jaw_left_finger_link", "item_1/right_jaw_right_finger_link"):
        b = int(m.body(body).id)
        dist = float(np.linalg.norm(d.xpos[b] - d.xpos[pid]))
        print("  distance(%s -> peg) = %.4f m" % (body.split("/")[-1], dist))

    # ---------------- pad opening sweep ----------------
    print("-" * 78)
    lj = int(m.joint("item_1/right_jaw_left_finger_joint").id)
    rj = int(m.joint("item_1/right_jaw_right_finger_joint").id)
    lq, rq = int(m.jnt_qposadr[lj]), int(m.jnt_qposadr[rj])
    lb = int(m.jnt_bodyid[lj])
    rb = int(m.jnt_bodyid[rj])
    print("finger qpos (open=%.4f, closed=%.4f) -> gap between finger link origins" % (m.qpos0[lq], m.qpos0[rq]))
    for lv, rv in ((m.qpos0[lq], m.qpos0[rq]), (-0.040, 0.040), (0.0, 0.0),
                   (float(m.jnt_range[lj][1]), float(m.jnt_range[rj][0]))):
        d.qpos[lq] = lv
        d.qpos[rq] = rv
        mujoco.mj_forward(m, d)
        gap = float(np.linalg.norm(d.xpos[lb] - d.xpos[rb]))
        mid = 0.5 * (d.xpos[lb] + d.xpos[rb])
        print("   q_left=%+.4f q_right=%+.4f  |finger_origins|=%.4f m  mid=%s"
              % (lv, rv, gap, np.round(mid, 4)))
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())