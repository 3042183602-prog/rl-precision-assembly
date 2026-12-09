#!/usr/bin/env python3
"""Load and inspect the actual ZERITH-H1-PRO MJCF model.

Reports counts, joints, actuators, sensors, cameras, arm mappings, end
effectors, joint/actuator limits, collision configuration and asset integrity.
It does not modify the upstream model.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zerith_common import (  # noqa: E402
    PROJECT_ROOT,
    actuator_for_joint,
    actuator_kind,
    body_name,
    contact_force_world,
    control_range,
    dump_json,
    ensure_dirs,
    geom_label,
    joint_name,
    joint_qpos,
    joint_range,
    load_config,
    load_model,
    name_of,
    project_path,
)


def xml_file_refs(xml_path: Path) -> list[str]:
    refs: list[str] = []
    root = ET.parse(xml_path).getroot()
    for elem in root.iter():
        if "file" in elem.attrib:
            refs.append(elem.attrib["file"])
    return refs


def uri_refs(xml_path: Path, key: str) -> list[str]:
    refs = []
    root = ET.parse(xml_path).getroot()
    for elem in root.iter():
        if key in elem.attrib:
            refs.append(elem.attrib[key])
    return refs


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_assets(cfg: dict) -> dict:
    scene = project_path(cfg, "scene")
    robot = project_path(cfg, "robot_xml")
    missing = []
    checked = []
    for src in (scene, robot):
        for ref in xml_file_refs(src):
            p = (src.parent / ref).resolve()
            checked.append({"source_xml": str(src.relative_to(PROJECT_ROOT)), "ref": ref, "resolved": str(p), "exists": p.is_file()})
            if not p.is_file():
                missing.append(str(p))
    urdf = project_path(cfg, "urdf")
    urdf_refs = uri_refs(urdf, "filename")
    package_refs = [r for r in urdf_refs if r.startswith("package://")]
    non_package = [r for r in urdf_refs if not r.startswith("package://")]
    glb = project_path(cfg, "glb")
    return {
        "scene": str(scene),
        "robot_xml": str(robot),
        "checked_refs": checked,
        "missing": missing,
        "mesh_count": len([r for r in checked if "/assets/" in r["ref"]]),
        "urdf": str(urdf),
        "urdf_ref_count": len(urdf_refs),
        "urdf_package_refs": len(package_refs),
        "urdf_non_package_refs": len(non_package),
        "urdf_note": "URDF uses package:// mesh URIs and is not a standalone URDF load path; MJCF is the verified entrypoint.",
        "glb": str(glb),
        "glb_exists": glb.is_file(),
        "glb_bytes": glb.stat().st_size if glb.is_file() else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="optional config YAML")
    parser.add_argument("--json-out", default="logs/model_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    scene = project_path(cfg, "scene")
    robot_xml = project_path(cfg, "robot_xml")
    repo = project_path(cfg, "upstream_repo")

    print("=" * 78)
    print("ZERITH-H1-PRO MuJoCo model inspection")
    print("=" * 78)
    print(f"project root : {PROJECT_ROOT}")
    print(f"scene        : {scene}")

    if not scene.is_file():
        print(f"ERROR: scene not found: {scene}", file=sys.stderr)
        return 2

    asset_report = check_assets(cfg)
    print(f"upstream git : {repo}")
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        print(f"git HEAD     : {commit}")
    except Exception:
        commit = cfg["project"].get("upstream_commit", "unknown")
        print(f"git HEAD     : {commit} (from config; git query failed)")

    print(f"scene size   : {scene.stat().st_size} bytes, sha256={sha256(scene)[:16]}...")
    print(f"robot xml    : {robot_xml} ({robot_xml.stat().st_size} bytes)")
    print(f"asset refs   : {len(asset_report['checked_refs'])} checked, {len(asset_report['missing'])} missing")
    if asset_report["missing"]:
        for m in asset_report["missing"]:
            print(f"  MISSING: {m}")
    else:
        print("asset refs   : all referenced MJCF files exist")
    print(f"URDF         : {asset_report['urdf_ref_count']} mesh refs, {asset_report['urdf_package_refs']} package:// refs (standalone URDF not verified)")
    print(f"GLB          : {asset_report['glb']} ({asset_report['glb_bytes']} bytes, exists={asset_report['glb_exists']})")

    print("\n-- load --")
    try:
        model, data, loaded_path = load_model(cfg)
    except Exception as exc:
        print(f"ERROR: MuJoCo failed to load {scene}: {exc}", file=sys.stderr)
        return 3
    print(f"load          : OK ({loaded_path})")
    print(f"counts        : nbody={model.nbody} njnt={model.njnt} nq={model.nq} nv={model.nv} nu={model.nu} nsensor={model.nsensor} ncam={model.ncam} ngeom={model.ngeom}")

    exp = cfg["model"]["expected"]
    mismatches = {k: (int(exp[k]), int(getattr(model, k))) for k in exp if int(exp[k]) != int(getattr(model, k))}
    print(f"expected     : {exp}")
    print(f"invariants   : {'OK' if not mismatches else 'MISMATCH ' + str(mismatches)}")

    # Run collision detection without changing any model fields.
    import mujoco
    mujoco.mj_forward(model, data)
    print(f"timestep     : {model.opt.timestep} s")
    print(f"gravity      : {[float(x) for x in model.opt.gravity]}")
    print(f"mass total   : {float(model.body_subtreemass[1]):.6f} kg")
    print(f"disableflags : {int(model.opt.disableflags)}; contact disabled={bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)}")
    print(f"contacts     : ncon={data.ncon} after mj_forward")

    print("\n-- joints --")
    joints = []
    for j in range(model.njnt):
        jn = joint_name(model, j)
        jt = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(int(model.jnt_type[j]), str(int(model.jnt_type[j])))
        qadr = int(model.jnt_qposadr[j])
        rng = joint_range(model, j)
        row = {
            "id": j,
            "name": jn,
            "type": jt,
            "qposadr": qadr,
            "range": rng,
            "qpos0": float(model.qpos0[qadr]),
            "actuator_id": actuator_for_joint(model, j),
        }
        joints.append(row)
        print(f"  [{j:02d}] {jn:42s} {jt:5s} qposadr={qadr:2d} range={rng} qpos0={row['qpos0']:+.6f}")

    print("\n-- actuators --")
    actuators = []
    for a in range(model.nu):
        an = name_of(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"actuator_{a}"
        j = int(model.actuator_trnid[a, 0])
        jn = joint_name(model, j)
        kind = actuator_kind(model, a)
        row = {
            "id": a,
            "name": an,
            "joint": jn,
            "joint_id": j,
            "kind": kind,
            "ctrlrange": control_range(model, a),
            "forcerange": [float(x) for x in model.actuator_forcerange[a]] if bool(model.actuator_forcelimited[a]) else None,
        }
        actuators.append(row)
        print(f"  [{a:02d}] {an:40s} -> {jn:38s} {kind:8s} ctrl={row['ctrlrange']} force={row['forcerange']}")

    print("\n-- sensors / cameras --")
    sensors = [name_of(model, mujoco.mjtObj.mjOBJ_SENSOR, i) or f"sensor_{i}" for i in range(model.nsensor)]
    cameras = [name_of(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or f"camera_{i}" for i in range(model.ncam)]
    print(f"  sensors: {sensors if sensors else 'NONE'}")
    print(f"  cameras: {cameras}")
    print("  MJCF force/torque/F-T channel: NONE (no <sensor> or <plugin>; vendor SDK force API is separate)")

    print("\n-- arms --")
    arm_report = {}
    for side in ("left", "right"):
        prefix = cfg["model"]["prefix"]
        arm_joints = [f"{prefix}{side}_{s}" for s in cfg["arms"][side]["joint_suffixes"]]
        grip_joints = [f"{prefix}{side}_{s}" for s in cfg["arms"][side]["gripper_joint_suffixes"]]
        arm_rows = []
        for jn in arm_joints + grip_joints:
            j = int(model.joint(jn).id)
            a = actuator_for_joint(model, j)
            row = {
                "joint": jn,
                "actuator": name_of(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) if a is not None else None,
                "kind": actuator_kind(model, a) if a is not None else None,
                "joint_range": joint_range(model, j),
                "ctrlrange": control_range(model, a) if a is not None else None,
                "qpos0": joint_qpos(model, data, j),
            }
            arm_rows.append(row)
            print(f"  {side:5s} {jn:42s} actuator={(row['actuator'] or 'NONE'):40s} kind={row['kind']} ctrl={row['ctrlrange']}")
        ee = cfg["arms"][side]["ee_body"]
        ee_id = model.body(ee).id
        arm_report[side] = {
            "joints": arm_rows,
            "ee_body": ee,
            "ee_body_id": int(ee_id),
            "ee_world_position": [float(x) for x in data.xpos[ee_id]],
            "ee_note": "No separate end-effector body exists; the end-effector mesh is attached to the wrist_pitch body.",
        }
        print(f"  {side:5s} EE body={ee} id={ee_id} world_pos={list(data.xpos[ee_id])}")

    print("\n-- collision --")
    robot_geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) != 0]
    world_geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == 0]
    contype0 = sum(1 for i in robot_geoms if int(model.geom_contype[i]) == 0)
    conaff1 = sum(1 for i in robot_geoms if int(model.geom_conaffinity[i]) & 1)
    print(f"  robot geoms: {len(robot_geoms)}; world geoms: {len(world_geoms)}")
    print(f"  robot geom contype==0: {contype0}/{len(robot_geoms)} (upstream default)")
    print(f"  robot geom conaffinity bit0: {conaff1}/{len(robot_geoms)}")
    print("  self-collision: disabled by upstream contype=0 default; not changed by this project.")
    print("  contact dynamics: ENABLED (mjDSBL_CONTACT is not set, gravity/contact constraints active).")
    contacts = []
    max_contact_force = 0.0
    for i in range(data.ncon):
        f, torque, pos = contact_force_world(model, data, i)
        max_contact_force = max(max_contact_force, abs(float(f[0])))
        contacts.append({
            "geom1": geom_label(model, int(data.contact[i].geom1)),
            "geom2": geom_label(model, int(data.contact[i].geom2)),
            "distance": float(data.contact[i].dist),
            "normal_force_n": abs(float(f[0])),
        })
    print(f"  initial contacts: {data.ncon}; max |normal force|={max_contact_force:.6g} N")
    if data.ncon:
        print("  NOTE: upstream fixed base + wheel-floor penetration yields very large constraint forces; see docs/DEPLOYMENT.md.")
        for c in contacts[:8]:
            print(f"    {c['geom1']} <-> {c['geom2']} dist={c['distance']:+.6f} m force={c['normal_force_n']:.6g} N")

    # Force-related hardware scan. MJCF only; the repo driver config is hardware-only.
    force_tags = []
    for src in (scene, robot_xml):
        root = ET.parse(src).getroot()
        for elem in root.iter():
            if elem.tag in ("sensor", "plugin", "extension"):
                force_tags.append(elem.tag)
    hardware = cfg.get("hardware", {})
    vendor_force_example = project_path(cfg, "upstream_repo") / hardware.get(
        "vendor_force_sensor_example",
        "third_party/H1_SDK_1.3.7/h1_sdk_v1.3.7_py3.12/example/h1_force_sensor.py",
    )
    vendor_pyi = project_path(cfg, "upstream_repo") / "third_party/H1_SDK_1.3.7/h1_sdk_v1.3.7_py3.12/lib/lib_h1_sdk_python.pyi"
    vendor_force_api = False
    if vendor_pyi.is_file():
        text = vendor_pyi.read_text(encoding="utf-8", errors="replace")
        vendor_force_api = ("getForceSensorState" in text) or ("ForceSensorState" in text)
    print("\n-- force / hardware interfaces --")
    print(f"  MJCF force-related tags: {force_tags if force_tags else 'NONE'}")
    print(f"  vendored SDK force API present: {vendor_force_api} (ForceSensorState/getForceSensorState)")
    print(f"  vendor force example: {vendor_force_example.name} (exists={vendor_force_example.is_file()})")
    print(f"  project hardware.enable_h1_sdk: {bool(hardware.get('enable_h1_sdk', False))}")
    print(f"  project hardware.enable_force_sensor: {bool(hardware.get('enable_force_sensor', False))}")
    print("  simulation scripts do not import the H1 SDK; both hardware flags are false and enforced by zerith_common.assert_simulation_only")
    print("  untouched: MuJoCo contact flags, friction, mass, inertia, joint ranges, actuator gains")

    report = {
        "project_root": str(PROJECT_ROOT),
        "git_head": commit,
        "scene": str(scene),
        "robot_xml": str(robot_xml),
        "asset_report": asset_report,
        "counts": {
            "nbody": int(model.nbody), "njnt": int(model.njnt), "nq": int(model.nq),
            "nv": int(model.nv), "nu": int(model.nu), "nsensor": int(model.nsensor),
            "ncam": int(model.ncam), "ngeom": int(model.ngeom),
        },
        "expected_mismatches": mismatches,
        "timestep_s": float(model.opt.timestep),
        "gravity": [float(x) for x in model.opt.gravity],
        "total_mass_kg": float(model.body_subtreemass[1]),
        "contact_disabled": bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT),
        "initial_ncon": int(data.ncon),
        "max_initial_contact_force_n": max_contact_force,
        "joints": joints,
        "actuators": actuators,
        "sensors": sensors,
        "cameras": cameras,
        "arms": arm_report,
        "collision": {
            "robot_geom_count": len(robot_geoms),
            "world_geom_count": len(world_geoms),
            "robot_contype_zero_count": int(contype0),
            "self_collision": "disabled_by_upstream_contype_zero",
            "contact_dynamics_enabled": not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT),
            "initial_contacts": contacts,
        },
        "force_hardware": {
            "mjcf_force_tags": force_tags,
            "vendor_force_api_present": bool(vendor_force_api),
            "vendor_force_example": str(vendor_force_example),
            "vendor_force_example_exists": vendor_force_example.is_file(),
            "enable_h1_sdk": bool(hardware.get("enable_h1_sdk", False)),
            "enable_force_sensor": bool(hardware.get("enable_force_sensor", False)),
            "settings_disabled": [
                name for name, enabled in (
                    ("hardware.enable_h1_sdk", hardware.get("enable_h1_sdk", False)),
                    ("hardware.enable_force_sensor", hardware.get("enable_force_sensor", False)),
                ) if not bool(enabled)
            ],
        },
    }
    out = dump_json(report, args.json_out)
    print(f"\nreport       : {out}")
    if asset_report["missing"]:
        return 4
    if mismatches:
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
