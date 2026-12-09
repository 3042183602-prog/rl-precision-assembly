#!/usr/bin/env python3
"""Print the ZERITH-H1-PRO arm joint / actuator mapping and limits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zerith_common import (  # noqa: E402
    actuator_for_joint,
    actuator_kind,
    all_arm_joint_names,
    control_range,
    dump_json,
    ensure_dirs,
    joint_qpos,
    joint_range,
    load_config,
    load_model,
    settle,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--settle", type=float, default=1.5, help="settle time before reading current qpos")
    parser.add_argument("--json-out", default="logs/joint_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    model, data, scene = load_model(cfg)
    settle(model, data, args.settle)

    print("=" * 100)
    print("ZERITH-H1-PRO arm joint inspection")
    print("=" * 100)
    print(f"scene: {scene}")
    print(f"settle: {args.settle} s (position actuators hold the initial target; upstream model unmodified)")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu}")
    print()

    all_rows = []
    for side in ("left", "right"):
        print(f"-- {side.upper()} ARM --")
        print(f"{'joint':42s} {'actuator':40s} {'kind':8s} {'joint range (rad/m)':24s} {'ctrl range':24s} {'qpos0':>9s} {'q now':>9s}")
        for jn in all_arm_joint_names(cfg, side):
            j = int(model.joint(jn).id)
            a = actuator_for_joint(model, j)
            jr = joint_range(model, j)
            cr = control_range(model, a) if a is not None else None
            kind = actuator_kind(model, a) if a is not None else "NONE"
            q0 = float(model.qpos0[int(model.jnt_qposadr[j])])
            q = joint_qpos(model, data, j)
            an = model.actuator(a).name if a is not None else "NONE"
            jrs = f"[{jr[0]:+.4f}, {jr[1]:+.4f}]" if jr else "continuous"
            crs = f"[{cr[0]:+.4f}, {cr[1]:+.4f}]" if cr else "NONE"
            print(f"{jn:42s} {an:40s} {kind:8s} {jrs:24s} {crs:24s} {q0:+9.4f} {q:+9.4f}")
            all_rows.append({
                "side": side, "joint": jn, "actuator": an, "actuator_kind": kind,
                "joint_range": jr, "ctrl_range": cr, "qpos0": q0, "qpos_after_settle": q,
            })
        ee = cfg["arms"][side]["ee_body"]
        ee_id = model.body(ee).id
        print(f"{side:5s} end-effector body: {ee}  world_pos={[round(float(x), 6) for x in data.xpos[ee_id]]}")
        print()

    controlled = set(int(x) for x in model.actuator_trnid[:, 0])
    arm_controlled = []
    for side in ("left", "right"):
        for jn in all_arm_joint_names(cfg, side):
            j = int(model.joint(jn).id)
            arm_controlled.append(j in controlled)
    print(f"actuator-controlled joints: {len(controlled)}/{model.njnt}")
    print(f"all 18 arm+gripper joints have actuators: {all(arm_controlled)}")
    print(f"wheel actuators (velocity): {[model.actuator(i).name for i in range(model.nu) if actuator_kind(model, i) == 'velocity']}")
    print("Note: left/right gripper joints are position actuators but are NOT moved by control_arms.py;")
    print("      the arm test moves the seven proximal joints per side only.")

    report = {
        "scene": str(scene),
        "settle_s": args.settle,
        "joints": all_rows,
        "actuator_controlled_joints": len(controlled),
        "arm_joints_all_actuated": bool(all(arm_controlled)),
    }
    out = dump_json(report, args.json_out)
    print(f"report: {out}")
    return 0 if all(arm_controlled) else 6


if __name__ == "__main__":
    raise SystemExit(main())
