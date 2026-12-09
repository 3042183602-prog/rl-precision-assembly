#!/usr/bin/env python3
"""Validate the M2.1 Peg-in-Hole scene with actual MuJoCo simulation.

Checks include scene structure, YAML-to-model consistency, wheel/floor
clearance, 10 s stability, real hole insertion, lateral wall contact, camera
outputs, right-arm workspace sampling, and existing arm control compatibility.
No VLA/DRL/IK is used.
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT, build, resolve  # noqa: E402
from zerith_common import assert_simulation_only, dump_json, render_camera, render_frame  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "peg_in_hole.yaml"


def name(model, obj_type, idx):
    return mujoco.mj_id2name(model, obj_type, int(idx))


def body_name(model, bid):
    return name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"


def geom_name(model, gid):
    return name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"


def geom_body(model, gid):
    return int(model.geom_bodyid[int(gid)])


def contact_force(model, data, i):
    """Return (normal force, world force, contact-frame torque)."""
    f6 = np.zeros(6)
    mujoco.mj_contactForce(model, data, int(i), f6)
    frame = np.asarray(data.contact[int(i)].frame).reshape(3, 3)
    return abs(float(f6[0])), frame @ f6[:3], f6[3:]


def contact_rows(model, data):
    rows = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = geom_body(model, c.geom1), geom_body(model, c.geom2)
        normal, f_world, tau = contact_force(model, data, i)
        rows.append({
            "geom1": geom_name(model, c.geom1),
            "geom2": geom_name(model, c.geom2),
            "body1": body_name(model, b1),
            "body2": body_name(model, b2),
            "distance": float(c.dist),
            "normal_force": float(normal),
        })
    return rows


def robot_floor_contacts(model, data):
    out = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = geom_body(model, c.geom1), geom_body(model, c.geom2)
        n1, n2 = body_name(model, b1), body_name(model, b2)
        if (n1 == "world" and n2.startswith("item_1")) or (n2 == "world" and n1.startswith("item_1")):
            out.append((geom_name(model, c.geom1), geom_name(model, c.geom2), float(c.dist)))
    return out


def bottom_z_of_body(model, data, bid):
    """Lowest world z among all AABB corners of geoms in a body."""
    low = float("inf")
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) != int(bid):
            continue
        R = np.asarray(data.geom_xmat[i]).reshape(3, 3)
        p = np.asarray(data.geom_xpos[i])
        # MuJoCo geom_aabb is [local AABB center (3), local AABB half-size (3)].
        aabb = np.asarray(model.geom_aabb[i])
        center, half = aabb[:3], aabb[3:]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    corner = center + np.array([sx * half[0], sy * half[1], sz * half[2]])
                    low = min(low, float((p + R @ corner)[2]))
    return low


def quat_angle_deg(q0, q1):
    a = np.asarray(q0, dtype=float)
    b = np.asarray(q1, dtype=float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    d = min(1.0, abs(float(np.dot(a, b))))
    return math.degrees(2.0 * math.acos(d))


def reset_data(model):
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    d.qvel[:] = 0.0
    d.ctrl[:] = 0.0
    mujoco.mj_forward(model, d)
    return d


def simulate(model, d, seconds):
    n = max(1, int(round(seconds / float(model.opt.timestep))))
    for _ in range(n):
        mujoco.mj_step(model, d)


def camera_segmentation(model, data, camera_name, width, height):
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = int(cid)
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(data, camera=cam)
        frame = renderer.render().copy()
    finally:
        renderer.close()
    seg = frame[:, :, 0] if frame.ndim == 3 else frame
    groups = {"robot": [], "table": [], "hole": [], "peg": [], "world": []}
    for i in range(model.ngeom):
        bn = body_name(model, model.geom_bodyid[i])
        if bn.startswith("item_1"):
            g = "robot"
        elif bn.startswith("table"):
            g = "table"
        elif bn.startswith("hole"):
            g = "hole"
        elif bn.startswith("peg"):
            g = "peg"
        else:
            g = "world"
        ys, xs = np.where(seg == i)
        if len(xs):
            groups[g].append((int(i), int(len(xs)), int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    out = {}
    for g, rows in groups.items():
        if rows:
            arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows])
            out[g] = {
                "geoms_visible": len(rows),
                "pixels": int(sum(r[1] for r in rows)),
                "bbox": [int(arr[:, 0].min()), int(arr[:, 1].min()), int(arr[:, 2].max()), int(arr[:, 3].max())],
            }
        else:
            out[g] = {"geoms_visible": 0, "pixels": 0, "bbox": None}
    return out


def image_stats(path):
    im = np.asarray(Image.open(path).convert("RGB"))
    return {"path": str(path), "shape": list(im.shape), "mean": float(im.mean()), "std": float(im.std())}


def sample_workspace(model, cfg, hole_world, peg_world):
    d = mujoco.MjData(model)
    arm = [
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint",
    ]
    jids = [int(model.joint("item_1/" + n).id) for n in arm]
    qadr = [int(model.jnt_qposadr[j]) for j in jids]
    lo = np.array([float(model.jnt_range[j, 0]) + 0.05 for j in jids])
    hi = np.array([float(model.jnt_range[j, 1]) - 0.05 for j in jids])
    rng = np.random.default_rng(20261126)
    best = {"hole": (1e9, None, None), "peg": (1e9, None, None)}
    for _ in range(12000):
        d.qpos[:] = model.qpos0
        d.qpos[qadr] = rng.uniform(lo, hi)
        mujoco.mj_forward(model, d)
        p1 = np.asarray(d.body("item_1/right_jaw_left_finger_link").xpos)
        p2 = np.asarray(d.body("item_1/right_jaw_right_finger_link").xpos)
        hand = (p1 + p2) / 2.0
        for key, target in (("hole", hole_world), ("peg", peg_world)):
            dist = float(np.linalg.norm(hand - np.asarray(target)))
            if dist < best[key][0]:
                best[key] = (dist, hand.tolist(), d.qpos[qadr].tolist())
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--json-out", default="logs/m2_1_validation.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    assert_simulation_only(cfg)
    scene_path = resolve(cfg, "scene_out")
    screenshot_dir = resolve(cfg, "screenshot_dir")
    if not args.no_build:
        info = build(Path(args.config))
        scene_path = Path(info["scene"])
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = reset_data(model)
    initial_pose = reset_data(model)
    checks = {}
    report = {
        "stage": "M2.1",
        "config": str(Path(args.config)),
        "scene": str(scene_path),
        "model": {
            "nbody": int(model.nbody), "njnt": int(model.njnt), "nq": int(model.nq),
            "nv": int(model.nv), "nu": int(model.nu), "ngeom": int(model.ngeom),
            "ncam": int(model.ncam), "nsensor": int(model.nsensor),
            "cameras": [name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)],
        },
        "layout": {},
        "contacts": {},
        "checks": checks,
    }

    # 1. scene structure and YAML/model consistency
    t = cfg["table"]
    p = cfg["peg"]
    h = cfg["hole"]
    table = "table_root"
    hole = "hole_root"
    peg = "peg_root"
    table_id, hole_id, peg_id = (model.body(x).id for x in (table, hole, peg))
    table_top = float(t["height_m"])
    hole_center = np.array([float(h["center_xy_m"][0]), float(h["center_xy_m"][1]),
                            table_top + float(h["outer_z_m"]) / 2.0 + float(h["table_gap_m"])])
    peg_z = table_top + float(p["diameter_m"]) / 2.0 + float(p["table_gap_m"])
    peg_center = np.array([float(p["initial_xy_m"][0]), float(p["initial_xy_m"][1]), peg_z])
    hole_top = float(hole_center[2] + float(h["outer_z_m"]) / 2.0)
    hole_bottom = float(hole_top - float(h["hole_depth_m"]))
    peg_qadr = int(model.jnt_qposadr[model.joint("peg_free").id])

    report["layout"] = {
        "table": {
            "size_x_m": float(t["size_x_m"]), "size_y_m": float(t["size_y_m"]), "height_m": table_top,
            "top_thickness_m": float(t["top_thickness_m"]), "center_xy_m": t["center_xy_m"],
            "body_world_pos": [float(x) for x in data.body(table).xpos],
        },
        "peg": {
            "diameter_m": float(p["diameter_m"]), "length_m": float(p["length_m"]),
            "effective_insertion_m": float(p["effective_insertion_m"]), "mass_kg": float(p["mass_kg"]),
            "body_world_pos": [float(x) for x in data.body(peg).xpos], "initial_axis": p["initial_axis"],
        },
        "hole": {
            "outer_size_m": [float(h["outer_x_m"]), float(h["outer_y_m"]), float(h["outer_z_m"])],
            "hole_diameter_m": float(h["hole_diameter_m"]), "hole_depth_m": float(h["hole_depth_m"]),
            "center_xy_m": h["center_xy_m"], "body_world_pos": [float(x) for x in data.body(hole).xpos],
            "wall_pieces": int(h["segments"]),
            "radial_clearance_m": (float(h["hole_diameter_m"]) - float(p["diameter_m"])) / 2.0,
        },
        "robot_lift_m": float(cfg["robot"]["base_lift_m"]),
    }

    structure_ok = (
        model.nbody == 31 and model.njnt == 26 and model.nq == 32 and model.nv == 31
        and model.nu == 25 and model.ngeom == 80 and model.ncam == 6
        and int(model.body_jntnum[table_id]) == 0
        and int(model.body_jntnum[hole_id]) == 0
        and int(model.body_jntnum[peg_id]) == 1
        and int(model.opt.disableflags) == 0
    )
    checks["scene_loaded_and_structure"] = bool(structure_ok)
    checks["contact_engine_enabled"] = not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)
    checks["cameras_6_with_original_4"] = set(
        ["global_overview", "item_1/left_d405", "item_1/right_d405", "item_1/neck_d435"]
    ).issubset(set(report["model"]["cameras"]))
    object_body_ids = {int(table_id), int(hole_id), int(peg_id)}
    object_geom_masks = [
        (int(model.geom_contype[i]), int(model.geom_conaffinity[i]))
        for i in range(model.ngeom) if int(model.geom_bodyid[i]) in object_body_ids
    ]
    checks["objects_collision_enabled"] = bool(
        object_geom_masks and all(ct != 0 and ca != 0 for ct, ca in object_geom_masks)
    )
    report["object_collision_masks"] = {
        "geom_count": len(object_geom_masks),
        "all_nonzero_contype_conaffinity": all(ct != 0 and ca != 0 for ct, ca in object_geom_masks),
        "unique_masks": sorted(set(object_geom_masks)),
    }

    # 2. initial clearance / wheel-floor and layout synchronization
    mujoco.mj_forward(model, data)
    wheel_bodies = ["item_1/left_middle_wheel_link", "item_1/right_middle_wheel_link"]
    wheel_low = min(bottom_z_of_body(model, data, model.body(x).id) for x in wheel_bodies)
    robot_floor = robot_floor_contacts(model, data)
    initial_contacts = contact_rows(model, data)
    initial_max_force = max([row["normal_force"] for row in initial_contacts] + [0.0])
    # Let gravity settle the 0.5 mm peg clearance, then check the static scene.
    simulate(model, data, 0.5)
    settled_contacts = contact_rows(model, data)
    settled_max_force = max([row["normal_force"] for row in settled_contacts] + [0.0])
    robot_floor_settled = robot_floor_contacts(model, data)
    report["contacts"]["initial"] = initial_contacts
    report["contacts"]["settled"] = settled_contacts
    report["contacts"]["wheel_lowest_z_m"] = wheel_low
    report["contacts"]["robot_floor_initial"] = robot_floor
    report["contacts"]["robot_floor_settled"] = robot_floor_settled
    report["contacts"]["initial_max_force_n"] = initial_max_force
    report["contacts"]["settled_max_force_n"] = settled_max_force
    checks["wheel_floor_clearance"] = bool(wheel_low >= -0.0005 and not robot_floor and not robot_floor_settled)
    checks["no_nonphysical_initial_force"] = bool(initial_max_force < cfg["validation"]["max_initial_contact_force_n"] and settled_max_force < cfg["validation"]["max_initial_contact_force_n"])
    checks["object_positions_yaml_synced"] = bool(
        np.linalg.norm(np.asarray(initial_pose.body(table).xpos) - np.array([t["center_xy_m"][0], t["center_xy_m"][1], 0.0])) < 1e-5
        and np.linalg.norm(np.asarray(initial_pose.body(hole).xpos) - hole_center) < 1e-5
        and np.linalg.norm(np.asarray(initial_pose.body(peg).xpos) - peg_center) < 1e-5
    )

    # 3. 10 s stability
    data = reset_data(model)
    peg_pos0 = np.asarray(data.body(peg).xpos).copy()
    peg_quat0 = np.asarray(data.body(peg).xquat).copy()
    table_pos0 = np.asarray(data.body(table).xpos).copy()
    hole_pos0 = np.asarray(data.body(hole).xpos).copy()
    max_force_10 = 0.0
    robot_floor_10 = 0
    robot_object_10 = 0
    contact_union = {}
    for _ in range(int(round(cfg["validation"]["duration_s"] / float(model.opt.timestep)))):
        mujoco.mj_step(model, data)
        robot_floor_10 += len(robot_floor_contacts(model, data))
        for i in range(data.ncon):
            c = data.contact[i]
            names = [body_name(model, geom_body(model, c.geom1)), body_name(model, geom_body(model, c.geom2))]
            if any(n.startswith("item_1") for n in names) and any(n.startswith(("table", "hole", "peg")) for n in names):
                robot_object_10 += 1
            c = data.contact[i]
            normal, _, _ = contact_force(model, data, i)
            max_force_10 = max(max_force_10, float(normal))
            key = tuple(sorted([body_name(model, geom_body(model, c.geom1)), body_name(model, geom_body(model, c.geom2))]))
            contact_union[key] = contact_union.get(key, 0) + 1
    peg_disp = float(np.linalg.norm(np.asarray(data.body(peg).xpos) - peg_pos0))
    peg_rot = quat_angle_deg(peg_quat0, np.asarray(data.body(peg).xquat))
    table_moved = float(np.linalg.norm(np.asarray(data.body(table).xpos) - table_pos0))
    hole_moved = float(np.linalg.norm(np.asarray(data.body(hole).xpos) - hole_pos0))
    finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    report["stability"] = {
        "duration_s": float(data.time), "final_ncon": int(data.ncon),
        "max_contact_force_n": max_force_10, "robot_floor_contact_samples": int(robot_floor_10),
        "robot_object_contact_samples": int(robot_object_10),
        "peg_translation_m": peg_disp, "peg_rotation_deg": peg_rot,
        "table_motion_m": table_moved, "hole_motion_m": hole_moved,
        "max_abs_qvel": float(np.max(np.abs(data.qvel))), "finite": finite,
        "contact_pairs": {" + ".join(k): int(v) for k, v in sorted(contact_union.items())},
    }
    checks["peg_stable_on_table_10s"] = bool(
        peg_disp < float(cfg["validation"]["peg_stability_translation_m"])
        and peg_rot < float(cfg["validation"]["peg_stability_rotation_deg"])
    )
    checks["hole_fixed_and_stable"] = bool(int(model.body_jntnum[hole_id]) == 0 and hole_moved < 1e-9)
    checks["continuous_10s_no_divergence"] = bool(
        finite and max_force_10 < float(cfg["validation"]["max_initial_contact_force_n"])
        and robot_floor_10 == 0 and robot_object_10 == 0
    )

    # 4. actual coaxial insertion (free peg; no robot control)
    length = float(p["length_m"])
    start_z = hole_top + length / 2.0 + float(cfg["validation"]["insertion_start_clearance_m"])
    insertion = reset_data(model)
    insertion.qpos[peg_qadr:peg_qadr + 3] = [float(h["center_xy_m"][0]), float(h["center_xy_m"][1]), start_z]
    insertion.qpos[peg_qadr + 3:peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, insertion)
    max_insert_force = 0.0
    wall_contacts = 0
    bottom_contacts = 0
    table_contacts = 0
    tip_site = model.site("peg_tip").id
    for _ in range(int(round(float(cfg["validation"]["insertion_settle_s"]) / float(model.opt.timestep)))):
        mujoco.mj_step(model, insertion)
        tip_z = float(insertion.site_xpos[tip_site][2])
        for i in range(insertion.ncon):
            c = insertion.contact[i]
            n1, n2 = geom_name(model, c.geom1), geom_name(model, c.geom2)
            normal, _, _ = contact_force(model, insertion, i)
            max_insert_force = max(max_insert_force, float(normal))
            pair = (n1, n2)
            if "peg_peg_cylinder" in pair:
                if any(x.startswith("hole_wall_") for x in pair):
                    wall_contacts += 1
                elif any("hole_bottom" == x for x in pair):
                    bottom_contacts += 1
                elif any(x.startswith("table_") for x in pair):
                    table_contacts += 1
    final_tip_z = float(insertion.site_xpos[tip_site][2])
    insertion_depth = float(hole_top - final_tip_z)
    report["insertion"] = {
        "start_tip_z": float(start_z - length / 2.0), "hole_top_z": hole_top, "hole_bottom_z": hole_bottom,
        "final_tip_z": final_tip_z, "insertion_depth_m": insertion_depth,
        "max_force_n": max_insert_force, "wall_contact_samples": wall_contacts,
        "bottom_contact_samples": bottom_contacts, "table_contact_samples": table_contacts,
        "final_quat": [float(x) for x in insertion.body(peg).xquat],
    }
    checks["coaxial_peg_inserts"] = bool(insertion_depth >= float(cfg["validation"]["insertion_min_depth_m"]) and table_contacts == 0)
    checks["hole_has_no_collision_fill"] = bool(insertion_depth > float(h["hole_depth_m"]) - 0.003 and bottom_contacts > 0)

    # 5. lateral offset: must contact the hole wall and must not pass through
    lateral = reset_data(model)
    lateral.qpos[peg_qadr:peg_qadr + 3] = [float(h["center_xy_m"][0]) + float(cfg["validation"]["lateral_offset_m"]),
                                           float(h["center_xy_m"][1]), start_z]
    lateral.qpos[peg_qadr + 3:peg_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, lateral)
    lat_wall = 0
    lat_max_force = 0.0
    lat_first_wall = None
    for _ in range(int(round(float(cfg["validation"]["lateral_settle_s"]) / float(model.opt.timestep)))):
        mujoco.mj_step(model, lateral)
        for i in range(lateral.ncon):
            c = lateral.contact[i]
            n1, n2 = geom_name(model, c.geom1), geom_name(model, c.geom2)
            pair = (n1, n2)
            if "peg_peg_cylinder" in pair and any(x.startswith("hole_wall_") for x in pair):
                lat_wall += 1
                if lat_first_wall is None:
                    lat_first_wall = float(lateral.time)
                normal, _, _ = contact_force(model, lateral, i)
                lat_max_force = max(lat_max_force, float(normal))
    lat_tip_z = float(lateral.site_xpos[tip_site][2])
    lat_depth = float(hole_top - lat_tip_z)
    report["lateral"] = {
        "offset_m": float(cfg["validation"]["lateral_offset_m"]), "wall_contact_samples": lat_wall,
        "first_wall_contact_s": lat_first_wall, "max_wall_force_n": lat_max_force,
        "final_tip_z": lat_tip_z, "insertion_depth_m": lat_depth,
    }
    checks["lateral_offset_hits_wall"] = bool(lat_wall > 0 and lat_first_wall is not None)
    checks["lateral_offset_does_not_fill_through"] = bool(lat_depth < 0.005)

    # 6. workspace sampling (static, no IK)
    workspace = sample_workspace(model, cfg, np.array([float(h["center_xy_m"][0]), float(h["center_xy_m"][1]), hole_top + 0.005]), peg_center)
    report["workspace"] = {
        "right_hand_to_hole_min_m": workspace["hole"][0], "right_hand_to_peg_min_m": workspace["peg"][0],
        "best_hole_hand": workspace["hole"][1], "best_peg_hand": workspace["peg"][1],
        "samples": 12000,
    }
    checks["right_arm_reaches_hole_and_peg"] = bool(workspace["hole"][0] < 0.05 and workspace["peg"][0] < 0.05)

    # 7. camera images and visibility
    camera_files = {}
    for cam in report["model"]["cameras"]:
        safe = cam.replace("/", "_").replace(" ", "_")
        if cam == "peg_in_hole_global":
            w, hgt = int(cfg["cameras"]["global"]["width"]), int(cfg["cameras"]["global"]["height"])
            out = screenshot_dir / "global.png"
        elif cam == "peg_in_hole_assembly":
            w, hgt = int(cfg["cameras"]["assembly"]["width"]), int(cfg["cameras"]["assembly"]["height"])
            out = screenshot_dir / "assembly.png"
        else:
            w, hgt = 1280, 720
            out = screenshot_dir / f"camera_{safe}.png"
        render_camera(model, initial_pose, cam, out, width=w, height=hgt)
        camera_files[cam] = str(out)
    hole_local = render_frame(
        model, initial_pose, screenshot_dir / "hole_local.png", {"viewer": {}},
        lookat=[float(h["center_xy_m"][0]), float(h["center_xy_m"][1]), float(hole_center[2])],
        distance=0.28, azimuth=135.0, elevation=-25.0, width=1024, height=768,
    )
    report["cameras"] = camera_files
    report["hole_local"] = str(hole_local)
    image_checks = {}
    for cam, path in camera_files.items():
        s = image_stats(path)
        image_checks[cam] = s
    hole_stats = image_stats(hole_local)
    report["image_stats"] = image_checks
    report["hole_local_stats"] = hole_stats
    all_image_ok = all(s["std"] >= float(cfg["validation"]["camera_min_std"]) for s in image_checks.values())
    checks["all_cameras_render"] = bool(len(camera_files) == 6 and all_image_ok and hole_stats["std"] >= float(cfg["validation"]["camera_min_std"]))
    global_seg = camera_segmentation(model, initial_pose, "peg_in_hole_global",
                                     int(cfg["cameras"]["global"]["width"]), int(cfg["cameras"]["global"]["height"]))
    assembly_seg = camera_segmentation(model, initial_pose, "peg_in_hole_assembly",
                                       int(cfg["cameras"]["assembly"]["width"]), int(cfg["cameras"]["assembly"]["height"]))
    report["global_visibility"] = global_seg
    report["assembly_visibility"] = assembly_seg
    gb = global_seg["robot"]["bbox"]
    global_robot_visible = bool(global_seg["robot"]["pixels"] > 1000 and gb is not None and gb[0] > 0 and gb[1] > 0 and gb[2] < 1279 and gb[3] < 719)
    global_parts_visible = all(global_seg[k]["pixels"] > 0 for k in ("table", "hole", "peg"))
    assembly_parts_visible = bool(assembly_seg["hole"]["pixels"] > 100 and assembly_seg["peg"]["pixels"] > 100)
    checks["global_camera_full_scene"] = bool(global_robot_visible and global_parts_visible)
    checks["assembly_camera_clear_parts"] = assembly_parts_visible

    # 8. existing arm control on the new scene
    control_json = PROJECT_ROOT / "logs" / "m2_1_control.json"
    control_proc = subprocess.run(
        [sys.executable, "scripts/control_arms.py", "--arm", "both", "--scene", str(scene_path),
         "--json-out", str(control_json)],
        cwd=str(PROJECT_ROOT), text=True, capture_output=True, timeout=180,
    )
    control_ok = False
    control_detail = {"returncode": control_proc.returncode}
    if control_proc.returncode == 0 and control_json.is_file():
        control_detail.update(yaml.safe_load(control_json.read_text(encoding="utf-8")))
        control_ok = bool(control_detail.get("checks_passed"))
    else:
        control_detail["stderr_tail"] = control_proc.stderr[-2000:]
    report["existing_control"] = control_detail
    checks["existing_arm_control_still_works"] = control_ok

    # 9. force hardware remains disabled
    hw = cfg.get("hardware", {})
    checks["hardware_force_disabled"] = bool(
        model.nsensor == 0
        and not bool(hw.get("enable_h1_sdk", True))
        and not bool(hw.get("enable_force_sensor", True))
    )

    report["passed"] = bool(all(checks.values()))
    report["summary"] = {
        "conditions_passed": sum(1 for v in checks.values() if v),
        "conditions_total": len(checks),
        "contact_engine_enabled": not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT),
        "hole_effective_min_diameter_m": float(h["hole_diameter_m"]),
        "radial_clearance_m": (float(h["hole_diameter_m"]) - float(p["diameter_m"])) / 2.0,
        "wheel_floor_removed": bool(checks["wheel_floor_clearance"]),
    }
    out = dump_json(report, args.json_out)
    print("=" * 90)
    print("M2.1 Peg-in-Hole validation")
    print("=" * 90)
    print(f"scene: {scene_path}")
    print(f"cameras: {report['model']['cameras']}")
    print(f"wheel lowest z: {wheel_low:.6f} m; robot-floor contacts: {len(robot_floor)}")
    print(f"initial/settled max contact force: {initial_max_force:.4f} / {settled_max_force:.4f} N")
    print(f"10 s: max force={max_force_10:.4f} N, peg disp={peg_disp:.6f} m, rot={peg_rot:.3f} deg, finite={finite}")
    print(f"insertion depth: {insertion_depth:.6f} m (target >= {cfg['validation']['insertion_min_depth_m']})")
    print(f"lateral wall contacts: {lat_wall}, depth={lat_depth:.6f} m")
    print(f"workspace min distances: hole={workspace['hole'][0]:.4f} m, peg={workspace['peg'][0]:.4f} m")
    print(f"existing control: {control_ok}")
    print("\nchecks:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"\nresult: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"json: {out}")
    return 0 if report["passed"] else 7


if __name__ == "__main__":
    raise SystemExit(main())
