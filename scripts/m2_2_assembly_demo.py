#!/usr/bin/env python3
"""M2.2 robot-controlled Peg-in-Hole assembly demonstration (headless).

Motion plan (all poses are tool poses; every joint target comes from the
numerical IK and is executed by the robot's own position actuators):

    home -> pre-grasp -> grasp -> (jaws close + locking grasp) -> lift
         -> transfer above the hole -> insert -> release -> retract

The peg has a free joint. Its qpos is written exactly once, by the scene
builder, before the rollout starts; during the rollout the peg moves because the
arm carries it. The grasp is the documented M2.2 *locking-grasp abstraction*: a
MuJoCo weld equality is activated after the jaws close. A physical grasp is not
possible with the upstream model - the vendor finger meshes have a minimum jaw
opening of about 21 mm (mesh AABB y = 0.0507 .. 0.0821 m per finger, plus the
+-40 mm joint travel), while the peg is only 10 mm in diameter, and every robot
geom is compiled with contype="0".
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

GRIP_ABOVE_CENTRE = 0.020   # grip the peg 20 mm above its centre
PEG_HALF = 0.025


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json-out", default="logs/m2_2_assembly_demo.json")
    p.add_argument("--screenshot", default="docs/screenshots/m2_2/insertion.png")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    cfg_path = PROJECT_ROOT / "config/m2_2_assembly.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    build(cfg_path)
    scene = resolve(cfg, "scene_out")
    model = load_grasp_model(scene)
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    ik = RightArmKinematics(model)
    servo = TipServo(model, data, ik)

    peg_id = int(model.body("peg_root").id)
    hole_top = float(model.body("hole_root").pos[2] + float(cfg["hole"]["outer_z_m"]) / 2.0)
    hole_xy = np.array([float(cfg["hole"]["center_xy_m"][0]), float(cfg["hole"]["center_xy_m"][1])])
    depth_full = float(cfg["hole"]["hole_depth_m"])

    # ---- start pose: hand pointing down, 85 mm above the presented peg ----
    q_home = ik.solve_tip(np.array([0.52, 0.06, 0.57]), R_TOP, np.zeros(7), max_iter=800).q
    data.qpos[ik.qadr] = q_home
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[int(model.actuator_trnid[a, 0])]
    servo.apply_q(q_home)
    mujoco.mj_forward(model, data)
    servo.physics(1.5)

    peg_start = np.asarray(data.xpos[peg_id]).copy()
    grip = peg_start + np.array([0.0, 0.0, GRIP_ABOVE_CENTRE])
    phases = []

    def record(name, log=None, **extra):
        pos = np.asarray(data.xpos[peg_id])
        R = np.asarray(data.xmat[peg_id]).reshape(3, 3)
        item = {"phase": name,
                "peg": [round(float(x), 5) for x in pos],
                "verticality": round(float(abs(R[2, 2])), 4),
                "insertion_depth_mm": round(1000.0 * max(0.0, hole_top - (float(pos[2]) - PEG_HALF)), 3),
                "xy_error_mm": round(1000.0 * float(np.linalg.norm(pos[:2] - hole_xy)), 3)}
        if log is not None:
            item.update({"servo_pos_error_mm": round(1000.0 * log.final_pos_error, 3),
                         "servo_rot_error_rad": round(log.final_rot_error, 4),
                         "servo_sub_iters": log.iterations, "servo_reached": bool(log.reached)})
        item.update(extra)
        phases.append(item)
        if not args.quiet:
            print(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in item.items() if k != "phase"))
        return item

    record("start")

    # ---- approach and descend onto the peg ----
    log = servo.move_joint(np.array([0.52, 0.06, 0.535]), R_TOP, settle=0.8)
    record("pre_grasp", log)
    log = servo.move_joint(grip, R_TOP, sub_iters=4, settle=0.8)
    record("grasp_pose", log)

    # ---- jaws close, locking grasp engaged ----
    servo.close_gripper(1.0)
    before = np.asarray(data.xpos[peg_id]).copy()
    activate_weld(model, data)
    servo.physics(0.2)
    lock_shift = float(np.linalg.norm(np.asarray(data.xpos[peg_id]) - before))
    record("locking_grasp", weld=bool(data.eq_active[0]), grasp_lock_shift_mm=round(1000.0 * lock_shift, 3))

    # ---- lift, transfer, insert ----
    log = servo.move_joint(grip + np.array([0.0, 0.0, 0.050]), R_TOP, settle=0.8)
    record("lift", log)
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], 0.500]), R_TOP, settle=0.9)
    record("above_hole", log)
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], 0.470]), R_TOP, settle=0.9)
    record("entry", log)
    insert_tip_z = hole_top - depth_full + GRIP_ABOVE_CENTRE + PEG_HALF
    log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], insert_tip_z]), R_TOP,
                           sub_iters=5, settle=1.0)
    record("insert", log)

    # ---- release / retract only when the peg is actually seated in the hole ----
    pos_now = np.asarray(data.xpos[peg_id])
    depth_now = float(max(0.0, hole_top - (pos_now[2] - PEG_HALF)))
    xy_now = float(np.linalg.norm(pos_now[:2] - hole_xy))
    seated = bool(depth_now >= 0.015 and xy_now < 0.003)
    if seated:
        deactivate_weld(data)
        servo.finger_hold = None
        servo.grip_closed = False
        servo.physics(0.3)
        log = servo.move_joint(np.array([hole_xy[0], hole_xy[1], insert_tip_z + 0.060]), R_TOP,
                               sub_iters=3, settle=1.2)
        record("release_and_retract", log, weld=bool(data.eq_active[0]))
    else:
        # Honest failure path: keep the locking grasp engaged, report the
        # insertion state and do not pretend the peg was released into the hole.
        record("insert_failed_no_release", weld=bool(data.eq_active[0]),
               reason="insertion depth below 15 mm / lateral error above 3 mm")

    pos = np.asarray(data.xpos[peg_id])
    R = np.asarray(data.xmat[peg_id]).reshape(3, 3)
    depth = float(max(0.0, hole_top - (pos[2] - PEG_HALF)))
    xy = float(np.linalg.norm(pos[:2] - hole_xy))
    verticality = float(abs(R[2, 2]))
    max_force = 0.0
    for i in range(data.ncon):
        f = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, f)
        max_force = max(max_force, abs(float(f[0])))
    success = bool(depth >= 0.015 and xy < 0.003 and verticality > 0.9)

    shot = None
    if args.screenshot:
        from PIL import Image
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "peg_in_hole_assembly")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = int(cid)
        renderer = mujoco.Renderer(model, height=768, width=1024)
        try:
            renderer.update_scene(data, camera=cam)
            frame = renderer.render().copy()
        finally:
            renderer.close()
        shot = PROJECT_ROOT / args.screenshot
        shot.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(shot)

    payload = {
        "success": success,
        "insertion_depth_mm": round(1000.0 * depth, 3),
        "xy_error_mm": round(1000.0 * xy, 3),
        "verticality": round(verticality, 4),
        "peg_final": [round(float(x), 5) for x in pos],
        "hole_xy": [float(x) for x in hole_xy],
        "max_contact_force_n": round(max_force, 4),
        "phases": phases,
        "screenshot": str(shot) if shot else None,
        "grasp_model": "locking-grasp abstraction (MuJoCo weld equality)",
        # This demo does NOT grasp. The fingers are only commanded closed and the object is then
        # attached with a weld equality - it is carried by the constraint, not by contact. Measured
        # in M4.4/Z1: the pads never touch the object and every phase reports servo_reached=false.
        # A real contact grasp lives in scripts/z1_grasp_demo.py (see docs/Z1_GRASP_ROOT_CAUSE.md).
        "grasp_is_physical": False,
        "grasp_warning": "object is carried by a weld equality, NOT by finger contact",
        "peg_qpos_written_during_rollout": False,
        "control": "numerical IK -> 7 right-arm position actuators, task-space servo",
    }
    print(json.dumps({k: payload[k] for k in ("success", "insertion_depth_mm", "xy_error_mm",
                                              "verticality", "max_contact_force_n")}, indent=2))
    out = PROJECT_ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("report:", out)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
