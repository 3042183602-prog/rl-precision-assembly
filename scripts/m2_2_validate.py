#!/usr/bin/env python3
"""M2.2 headless validation: repeated assembly episodes with perturbations.

Each trial rebuilds the scene, offsets the presented peg (and optionally the
tool start pose), runs the same motion pipeline as m2_2_assembly_demo.py and
records the final assembly metrics. Results go to logs/m2_2_validation.json.

The run is fully headless and uses no viewer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT, build, resolve
from m2_2_grasp_scene import activate_weld, deactivate_weld, load_grasp_model
from m2_2_kinematics import R_TOP, RightArmKinematics
from m2_2_servo import TipServo

GRIP_ABOVE_CENTRE = 0.020
PEG_HALF = 0.025


def run_trial(peg_dxy=(0.0, 0.0), hole_dxy=(0.0, 0.0), seed=0, verbose=False):
    cfg_path = PROJECT_ROOT / "config/m2_2_assembly.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    build(cfg_path)
    model = load_grasp_model(resolve(cfg, "scene_out"))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    ik = RightArmKinematics(model)
    servo = TipServo(model, data, ik)
    peg_id = int(model.body("peg_root").id)
    hole_top = float(model.body("hole_root").pos[2] + float(cfg["hole"]["outer_z_m"]) / 2.0)
    hole_xy = np.array([float(cfg["hole"]["center_xy_m"][0]) + hole_dxy[0],
                        float(cfg["hole"]["center_xy_m"][1]) + hole_dxy[1]])

    # presented peg position (test setup only; written before the rollout)
    qp = int(model.jnt_qposadr[model.joint("peg_free").id])
    data.qpos[qp] += peg_dxy[0]
    data.qpos[qp + 1] += peg_dxy[1]

    q_home = ik.solve_tip(np.array([hole_xy[0], 0.06 + peg_dxy[1], 0.57]), R_TOP, np.zeros(7), max_iter=800).q
    data.qpos[ik.qadr] = q_home
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[int(model.actuator_trnid[a, 0])]
    servo.apply_q(q_home)
    mujoco.mj_forward(model, data)
    servo.physics(1.5)

    peg_start = np.asarray(data.xpos[peg_id]).copy()
    grip = peg_start + np.array([0.0, 0.0, GRIP_ABOVE_CENTRE])
    trace = []
    log = servo.move_joint(np.array([hole_xy[0], peg_start[1], 0.535]), R_TOP, settle=0.8)
    trace.append(("pre_grasp", log.final_pos_error, log.final_rot_error))
    log = servo.move_joint(grip, R_TOP, sub_iters=4, settle=0.8)
    trace.append(("grasp_pose", log.final_pos_error, log.final_rot_error))
    servo.close_gripper(1.0)
    activate_weld(model, data)
    servo.physics(0.2)
    log = servo.move_joint(grip + np.array([0.0, 0.0, 0.050]), R_TOP, settle=0.8)
    trace.append(("lift", log.final_pos_error, log.final_rot_error))
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], 0.505]), R_TOP, settle=0.9)
    trace.append(("above_hole", log.final_pos_error, log.final_rot_error))
    entry_xy = float(np.linalg.norm(np.asarray(data.xpos[peg_id])[:2] - hole_xy))
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], 0.470]), R_TOP, settle=0.9)
    trace.append(("entry", log.final_pos_error, log.final_rot_error))
    insert_tip_z = hole_top - float(cfg["hole"]["hole_depth_m"]) + GRIP_ABOVE_CENTRE + PEG_HALF
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], insert_tip_z]), R_TOP, sub_iters=5, settle=1.0)
    trace.append(("insert", log.final_pos_error, log.final_rot_error))

    pos = np.asarray(data.xpos[peg_id]).copy()
    R = np.asarray(data.xmat[peg_id]).reshape(3, 3)
    depth = float(max(0.0, hole_top - (pos[2] - PEG_HALF)))
    xy = float(np.linalg.norm(pos[:2] - hole_xy))
    verticality = float(abs(R[2, 2]))
    success = bool(depth >= 0.015 and xy < 0.003 and verticality > 0.9)
    release_ok = None
    if success:
        deactivate_weld(data)
        servo.finger_hold = None
        servo.grip_closed = False
        servo.physics(0.3)
        servo.move_joint(np.array([hole_xy[0], hole_xy[1], insert_tip_z + 0.060]), R_TOP,
                         sub_iters=3, settle=1.2)
        pos2 = np.asarray(data.xpos[peg_id]).copy()
        R2 = np.asarray(data.xmat[peg_id]).reshape(3, 3)
        depth2 = float(max(0.0, hole_top - (pos2[2] - PEG_HALF)))
        xy2 = float(np.linalg.norm(pos2[:2] - hole_xy))
        release_ok = bool(depth2 >= 0.015 and xy2 < 0.005 and abs(R2[2, 2]) > 0.9)
    if verbose:
        print(f"  entry_xy={entry_xy*1000:.2f}mm depth={depth*1000:.2f}mm xy={xy*1000:.2f}mm vert={verticality:.3f}")
    return {
        "peg_offset_mm": [1000.0 * peg_dxy[0], 1000.0 * peg_dxy[1]],
        "hole_offset_mm": [1000.0 * hole_dxy[0], 1000.0 * hole_dxy[1]],
        "entry_xy_error_mm": round(1000.0 * entry_xy, 3),
        "insertion_depth_mm": round(1000.0 * depth, 3),
        "xy_error_mm": round(1000.0 * xy, 3),
        "verticality": round(verticality, 4),
        "success": success,
        "release_retract_success": release_ok,
        "trace": [{"phase": n, "pos_err_mm": round(1000.0 * p, 3), "rot_err_rad": round(float(r), 4)}
                  for n, p, r in trace],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--json-out", default="logs/m2_2_validation.json")
    args = p.parse_args()
    cases = [((0.0, 0.0), (0.0, 0.0)),
             ((0.004, 0.004), (0.0, 0.0)),
             ((-0.004, 0.003), (0.0, 0.0)),
             ((0.0, 0.0), (0.003, -0.003))]
    results = []
    for i, (peg, hole) in enumerate(cases[: max(1, args.trials)]):
        print(f"trial {i + 1}: peg offset {peg} m, hole offset {hole} m")
        results.append(run_trial(peg, hole, verbose=True))
    rate = sum(1 for r in results if r["success"]) / len(results)
    payload = {
        "trials": len(results),
        "successes": sum(1 for r in results if r["success"]),
        "success_rate": round(rate, 3),
        "results": results,
        "notes": ("Insertion requires the peg axis within the bore clearance of the hole axis; "
                  "the measured placement error of the position-controlled arm is reported per trial."),
    }
    print(json.dumps({k: payload[k] for k in ("trials", "successes", "success_rate")}, indent=2))
    out = PROJECT_ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
