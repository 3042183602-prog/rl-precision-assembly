#!/usr/bin/env python3
"""Validate native MuJoCo contact physics without editing the upstream MJCF.

Two layers are reported:

1. The unmodified upstream scene: contact constraints are enabled and eight
   floor/wheel contacts are present, but the fixed base plus a 2.38 cm wheel
   penetration produces an unrealistically large constraint force. This is an
   upstream model issue and is left untouched.
2. An in-memory validation scene: a free 50 g sphere is dropped onto the left
   wrist/finger collision geometry. The robot root is lifted only inside this
   process to remove the known wheel-floor penetration, and collision masks are
   enabled only on the hand geoms. No XML file, mass, inertia, friction or joint
   parameter is changed.

The validation then reads contact state, normal force and contact torque using
mj_contactForce and r x f. No force/torque sensor exists in the asset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zerith_common import (  # noqa: E402
    PROJECT_ROOT,
    body_name,
    contact_force_world,
    dump_json,
    ensure_dirs,
    geom_label,
    load_config,
    load_model,
    project_path,
    render_frame,
)


def hand_body_ids(model) -> set[int]:
    ids = set()
    for side in ("left", "right"):
        for part in ("wrist_pitch_link", "jaw_left_finger_link", "jaw_right_finger_link"):
            ids.add(int(model.body(f"item_1/{side}_{part}").id))
    return ids


def geom_body(model, gid: int) -> int:
    return int(model.geom_bodyid[int(gid)])


def side_label(model, gid: int) -> str:
    return geom_label(model, gid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--json-out", default="logs/contact_validation.json")
    parser.add_argument("--screenshot", default="docs/screenshots/03_contact_probe.png")
    parser.add_argument("--no-screenshot", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    cv = cfg["contact_validation"]

    # --- Layer 1: exact upstream scene, no edits ---
    model, data, scene = load_model(cfg)
    mujoco = __import__("mujoco")
    mujoco.mj_forward(model, data)
    contact_disabled = bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)
    original_contacts = []
    max_original_force = 0.0
    for i in range(data.ncon):
        f, torque, pos = contact_force_world(model, data, i)
        nf = abs(float(f[0]))
        max_original_force = max(max_original_force, nf)
        original_contacts.append({
            "geom1": side_label(model, int(data.contact[i].geom1)),
            "geom2": side_label(model, int(data.contact[i].geom2)),
            "body1": body_name(model, geom_body(model, int(data.contact[i].geom1))),
            "body2": body_name(model, geom_body(model, int(data.contact[i].geom2))),
            "distance_m": float(data.contact[i].dist),
            "normal_force_n": nf,
        })

    print("=" * 82)
    print("ZERITH-H1-PRO contact validation")
    print("=" * 82)
    print(f"scene: {scene}")
    print(f"contact dynamics enabled: {not contact_disabled} (mjDSBL_CONTACT={contact_disabled})")
    print(f"upstream initial contacts: {data.ncon}")
    for c in original_contacts:
        print(f"  {c['geom1']} <-> {c['geom2']}  dist={c['distance_m']:+.6f} m  |Fn|={c['normal_force_n']:.6g} N")
    if data.ncon:
        print("  NOTE: fixed base + wheel penetration; force magnitude is not physically calibrated.")

    # --- Layer 2: in-memory validation scene ---
    spec = mujoco.MjSpec.from_file(str(scene))
    probe = spec.worldbody.add_body(name="contact_probe", pos=cv["probe_start"])
    probe.add_freejoint(name="contact_probe_free")
    probe.add_geom(
        name="contact_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[float(cv["probe_radius_m"]), 0.0, 0.0],
        mass=float(cv["probe_mass_kg"]),
        contype=1,
        conaffinity=1,
        rgba=[1.0, 0.1, 0.1, 1.0],
    )
    vm = spec.compile()
    vd = mujoco.MjData(vm)

    # Validation-only pose adjustment: remove the known 2.38 cm wheel-floor
    # penetration so the probe test is not contaminated by the huge fixed-base
    # constraint forces. This is not written to any upstream file.
    vm.body_pos[vm.body("item_1/robot_root").id, 2] += float(cv["robot_root_lift_m"])
    hands = hand_body_ids(vm)
    enabled_geoms = []
    for i in range(vm.ngeom):
        if geom_body(vm, i) in hands:
            vm.geom_contype[i] = 2  # active against floor/probe (conaffinity bit 0)
            vm.geom_conaffinity[i] = 1
            enabled_geoms.append(i)
    mujoco.mj_forward(vm, vd)
    validation_initial_ncon = int(vd.ncon)

    probe_id = int(vm.body("contact_probe").id)
    hand_contacts = []
    floor_contacts = []
    first_hand_t = None
    first_floor_t = None
    max_hand_force = 0.0
    max_hand_torque = 0.0
    screenshot_path = None
    rendered = False
    dt = float(vm.opt.timestep)
    nsteps = int(round(float(cv["duration_s"]) / dt))

    for k in range(nsteps):
        mujoco.mj_step(vm, vd)
        for i in range(vd.ncon):
            c = vd.contact[i]
            b1 = geom_body(vm, int(c.geom1))
            b2 = geom_body(vm, int(c.geom2))
            is_probe = probe_id in (b1, b2)
            if not is_probe:
                continue
            other = b2 if b1 == probe_id else b1
            f, torque, pos = contact_force_world(vm, vd, i)
            row = {
                "time_s": float(vd.time),
                "geom1": side_label(vm, int(c.geom1)),
                "geom2": side_label(vm, int(c.geom2)),
                "other_body": body_name(vm, other),
                "distance_m": float(c.dist),
                "normal_force_n": abs(float(f[0])),
                "force_world_n": [float(x) for x in f],
                "torque_world_about_body2_nm": [float(x) for x in torque],
                "position_world": [float(x) for x in pos],
            }
            if other in hands:
                if first_hand_t is None:
                    first_hand_t = float(vd.time)
                max_hand_force = max(max_hand_force, row["normal_force_n"])
                max_hand_torque = max(max_hand_torque, float(np.linalg.norm(torque)))
                hand_contacts.append(row)
                if not rendered and not args.no_screenshot:
                    screenshot_path = str(render_frame(
                        vm, vd, args.screenshot, cfg,
                        lookat=[0.40, 0.18, 0.33], distance=0.9,
                        azimuth=135.0, elevation=-12.0,
                        width=int(cv["render_width"]), height=int(cv["render_height"]),
                    ))
                    rendered = True
            elif other == 0 and "floor" in (side_label(vm, int(c.geom1)), side_label(vm, int(c.geom2))):
                if first_floor_t is None:
                    first_floor_t = float(vd.time)
                floor_contacts.append(row)

    # Trim long contact lists for the report; keep maxima/first rows.
    hand_contacts = hand_contacts[:20]
    floor_contacts = floor_contacts[:20]
    max_actuator_force = float(np.max(np.abs(vd.actuator_force))) if vm.nu else 0.0
    total_mass = float(sum(vm.body_mass))
    finite = bool(all(np.isfinite(vd.qpos)) and all(np.isfinite(vd.qvel)))
    robot_contact = first_hand_t is not None
    floor_contact = first_floor_t is not None

    print("\n-- in-memory probe scene --")
    print(f"collision-enabled hand geoms: {enabled_geoms}")
    print(f"root lift for validation only: +{cv['robot_root_lift_m']:.4f} m")
    print(f"probe: sphere r={cv['probe_radius_m']} m, m={cv['probe_mass_kg']} kg at {cv['probe_start']}")
    print(f"validation initial ncon: {validation_initial_ncon}")
    print(f"first robot contact: {first_hand_t if robot_contact else 'NONE'} s")
    print(f"first floor contact: {first_floor_t if floor_contact else 'NONE'} s")
    print(f"max robot contact normal force: {max_hand_force:.6f} N")
    print(f"max contact torque about hand body: {max_hand_torque:.6f} N*m")
    print(f"actuator force reading available: max|actuator_force|={max_actuator_force:.4f} N/Nm")
    print(f"probe final state finite: {finite}; total scene mass={total_mass:.4f} kg")
    print(f"final ncon: {vd.ncon}")
    for row in hand_contacts[:3]:
        print(f"  robot contact t={row['time_s']:.3f}s {row['geom1']} <-> {row['geom2']} |Fn|={row['normal_force_n']:.6f} N")
    for row in floor_contacts[:3]:
        print(f"  floor contact t={row['time_s']:.3f}s {row['geom1']} <-> {row['geom2']} |Fn|={row['normal_force_n']:.6f} N")
    if screenshot_path:
        print(f"screenshot: {screenshot_path}")

    hw = cfg.get("hardware", {})
    print(f"hardware H1 SDK enabled: {bool(hw.get('enable_h1_sdk', False))}")
    print(f"hardware force sensor enabled: {bool(hw.get('enable_force_sensor', False))}")
    print("vendor SDK force API exists but is not imported by this simulation path")

    passed = bool(robot_contact and max_hand_force > 0 and finite and not contact_disabled)
    report = {
        "scene": str(scene),
        "contact_dynamics_enabled": not contact_disabled,
        "upstream_initial_ncon": int(data.ncon),
        "upstream_max_contact_force_n": max_original_force,
        "upstream_contacts": original_contacts,
        "upstream_note": "Fixed base plus 2.38 cm wheel-floor penetration gives a nonphysical constraint force; no model parameters were changed.",
        "validation": {
            "root_lift_m": float(cv["robot_root_lift_m"]),
            "enabled_hand_geoms": enabled_geoms,
            "initial_ncon": validation_initial_ncon,
            "probe": {"radius_m": float(cv["probe_radius_m"]), "mass_kg": float(cv["probe_mass_kg"]), "start": cv["probe_start"]},
            "first_robot_contact_s": first_hand_t,
            "first_floor_contact_s": first_floor_t,
            "max_robot_normal_force_n": max_hand_force,
            "max_contact_torque_about_hand_nm": max_hand_torque,
            "max_abs_actuator_force": max_actuator_force,
            "robot_contacts": hand_contacts,
            "floor_contacts": floor_contacts,
            "finite": finite,
            "final_ncon": int(vd.ncon),
            "screenshot": screenshot_path,
        },
        "hardware_force_sensor": {
            "mjcf_sensor_count": 0,
            "vendor_sdk_api_present": True,
            "vendor_sdk_api": "H1Robot.getForceSensorState() / ForceSensorState",
            "vendor_sdk_imported_by_simulation": False,
            "enable_h1_sdk": bool(hw.get("enable_h1_sdk", False)),
            "enable_force_sensor": bool(hw.get("enable_force_sensor", False)),
        },
        "passed": passed,
    }
    out = dump_json(report, args.json_out)
    print(f"result: {'PASS' if passed else 'FAIL'}")
    print(f"report: {out}")
    return 0 if passed else 7


if __name__ == "__main__":
    raise SystemExit(main())
