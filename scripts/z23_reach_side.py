"""M2.3 stage 1b - side-grasp reachability and collision map for R_SIDE = identity.

For a grid of TCP poses it reports: IK residual, joint-limit margin (rad) and whether any robot
geom is in contact with the object, the pedestal or the floor at that pose. The pose must have a
large margin AND no contact for the approach to be usable.
"""
from __future__ import annotations
import sys
from pathlib import Path
import mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import RightArmKinematics  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

R_SIDE = np.eye(3)


def contacts_of(m, d):
    """Return the set of body names involved in any contact."""
    names = set()
    for i in range(d.ncon):
        for g in (int(d.contact[i].geom1), int(d.contact[i].geom2)):
            names.add(m.body(int(m.geom_bodyid[g])).name)
    return names


def main():
    scene = build_scene()
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    ik = RightArmKinematics(m)
    sik = StateIK(m, d, ik)
    obj = np.asarray(d.xpos[int(m.body("cyl_root").id)], dtype=float)
    print("object centre = %s  (dia 22 mm, height 140 mm)" % np.round(obj, 4))
    print("R_SIDE = identity: tool x -> world +x (approach), tool y -> world +y (jaw), tool z -> world z")
    print()
    q_backup = d.qpos.copy()
    for y in (-0.20, -0.175, -0.15):
        print("--- approach line y = %.3f m  (jaw opens along y)" % y)
        print("%7s %7s %7s %10s %10s %-8s %s" % ("tcp_x", "tcp_y", "tcp_z", "ik_mm", "margin", "verdict", "contacts"))
        for x in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            for z in (0.10, 0.15, 0.20, 0.25, 0.30):
                d.qpos[:] = q_backup
                mujoco.mj_forward(m, d)
                sol = sik.solve(np.array([x, y, z]), R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
                d.qpos[ik.qadr] = sol["q"]
                mujoco.mj_forward(m, d)
                err = 1000 * sol["pos_error"]
                mg = sol["joint_margin"]
                names = contacts_of(m, d)
                bad = [n for n in names if n.startswith("item_1") and
                       (n.endswith("finger_link") or "wrist" in n or "jaw" in n)]
                verdict = "OK" if (err < 3.0 and mg > 0.05 and not bad) else ("MARGIN" if mg <= 0.05 else ("ERR" if err >= 3.0 else "HIT"))
                if verdict == "OK" or (verdict == "HIT" and x in (0.40, 0.45)):
                    print("%7.3f %7.3f %7.3f %10.2f %10.3f %-8s %s"
                          % (x, y, z, err, mg, verdict, sorted(n.split("/")[-1] for n in bad)[:3]))
        d.qpos[:] = q_backup
        mujoco.mj_forward(m, d)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())