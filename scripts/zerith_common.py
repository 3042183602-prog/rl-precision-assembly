#!/usr/bin/env python3
"""Shared helpers for the ZERITH-H1-PRO MuJoCo deployment.

Keep this module small and side-effect free. It loads the YAML configuration,
resolves project-relative paths, and wraps the MuJoCo operations shared by the
inspection, viewer, control and contact-validation programs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

# The current desktop is Wayland + Xwayland. MuJoCo 4.0's GLFW wheel is
# Wayland-capable; forcing the GLFW backend avoids trying EGL/DRI on this host.
os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("GSETTINGS_BACKEND", "memory")
os.environ.setdefault("NO_AT_BRIDGE", "1")

import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "robot_config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def assert_simulation_only(cfg: dict[str, Any]) -> None:
    """Refuse accidentally enabling the real-robot paths in this simulation.

    The upstream vendored SDK has a force-sensor API, but this project is
    simulation-only. Both flags are explicitly false in config/robot_config.yaml;
    the loader enforces them instead of silently importing hardware code.
    """
    hw = cfg.get("hardware", {})
    if bool(hw.get("enable_h1_sdk", False)):
        raise RuntimeError("hardware.enable_h1_sdk must be false in this simulation-only project")
    if bool(hw.get("enable_force_sensor", False)):
        raise RuntimeError("hardware.enable_force_sensor must be false in this simulation-only project")


def project_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a path from cfg['paths'] against the project root."""
    value = cfg["paths"][key]
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs(cfg: dict[str, Any]) -> None:
    for key in ("logs", "screenshots"):
        project_path(cfg, key).mkdir(parents=True, exist_ok=True)


def load_model(cfg: dict[str, Any], scene: str | Path | None = None):
    assert_simulation_only(cfg)
    scene_path = Path(scene) if scene else project_path(cfg, "scene")
    if not scene_path.is_absolute():
        scene_path = PROJECT_ROOT / scene_path
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    return model, data, scene_path


def name_of(model, obj_type, index: int) -> str | None:
    return mujoco.mj_id2name(model, obj_type, int(index))


def joint_name(model, joint_id: int) -> str:
    return name_of(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or f"joint_{joint_id}"


def body_name(model, body_id: int) -> str:
    return name_of(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"


def geom_label(model, geom_id: int) -> str:
    n = name_of(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    if n:
        return n
    return f"unnamed_geom[{geom_id}]@{body_name(model, model.geom_bodyid[geom_id])}"


def actuator_kind(model, actuator_id: int) -> str:
    """Classify a MuJoCo actuator from its gain/bias parameters.

    Position actuators have a nonzero position feedback term biasprm[0].
    Velocity actuators have zero biasprm[0] and a negative biasprm[1].
    Motor/general actuators fall through to 'other'.
    """
    bias = model.actuator_biasprm[int(actuator_id)]
    gain = model.actuator_gainprm[int(actuator_id)]
    # Position servo: gain=kp, bias=[0, -kp, -kv, ...].
    # Velocity servo: gain=kv, bias=[0, 0, -kv, ...].
    if abs(float(bias[1])) > 1e-12:
        return "position"
    if abs(float(gain[0])) > 1e-12 and abs(float(bias[1])) <= 1e-12 and float(bias[2]) < 0.0:
        return "velocity"
    return "other"


def actuator_for_joint(model, joint_id: int) -> int | None:
    hits = np.flatnonzero(model.actuator_trnid[:, 0] == int(joint_id))
    return int(hits[0]) if hits.size else None


def control_range(model, actuator_id: int) -> tuple[float, float] | None:
    if not bool(model.actuator_ctrllimited[int(actuator_id)]):
        return None
    lo, hi = model.actuator_ctrlrange[int(actuator_id)]
    return float(lo), float(hi)


def joint_range(model, joint_id: int) -> tuple[float, float] | None:
    if not bool(model.jnt_limited[int(joint_id)]):
        return None
    lo, hi = model.jnt_range[int(joint_id)]
    return float(lo), float(hi)


def joint_qpos(model, data, joint_id: int) -> float:
    return float(data.qpos[int(model.jnt_qposadr[int(joint_id)])])


def hold_controls(model, data) -> np.ndarray:
    """Return a control vector that holds the current state.

    Position actuators are commanded to the measured joint position; velocity
    actuators are commanded to zero. This is used after settling and for
    emergency-stop holding, and it never writes joint/mass/friction parameters.
    """
    ctrl = np.array(data.ctrl, copy=True)
    for a in range(model.nu):
        j = int(model.actuator_trnid[a, 0])
        kind = actuator_kind(model, a)
        if kind == "position":
            ctrl[a] = joint_qpos(model, data, j)
        elif kind == "velocity":
            ctrl[a] = 0.0
    return ctrl


def step_n(model, data, n: int) -> None:
    for _ in range(int(n)):
        mujoco.mj_step(model, data)


def settle(model, data, seconds: float) -> None:
    """Simulate with hold controls, preserving the upstream model exactly."""
    data.ctrl[:] = hold_controls(model, data)
    n = max(1, int(round(seconds / float(model.opt.timestep))))
    step_n(model, data, n)


def smoothstep_fraction(k: int, n: int) -> float:
    """Cosine ease-in/ease-out on [0, 1]."""
    if n <= 0:
        return 1.0
    x = min(max(k / float(n), 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def all_arm_joint_names(cfg: dict[str, Any], side: str, include_gripper: bool = True) -> list[str]:
    prefix = cfg["model"]["prefix"]
    suffixes = list(cfg["arms"][side]["joint_suffixes"])
    if include_gripper:
        suffixes += list(cfg["arms"][side]["gripper_joint_suffixes"])
    return [f"{prefix}{side}_{s}" for s in suffixes]


def arm_joint_ids(model, cfg: dict[str, Any], side: str, include_gripper: bool = True) -> list[int]:
    ids = []
    for n in all_arm_joint_names(cfg, side, include_gripper):
        ids.append(int(model.joint(n).id))
    return ids


def contact_force_world(model, data, contact_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (world_force, contact_torque_about_body, contact_position)."""
    c = data.contact[int(contact_index)]
    f6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_contactForce(model, data, int(contact_index), f6)
    frame = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
    world_force = frame @ f6[:3]
    body_id = int(model.geom_bodyid[int(c.geom2)])
    body_pos = np.asarray(data.xpos[body_id], dtype=np.float64)
    contact_pos = np.asarray(c.pos, dtype=np.float64)
    torque = np.cross(contact_pos - body_pos, world_force)
    return world_force, torque, contact_pos


def contact_summary(model, data, floor_only: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(data.ncon):
        c = data.contact[i]
        f_world, torque, pos = contact_force_world(model, data, i)
        row = {
            "index": i,
            "geom1": geom_label(model, int(c.geom1)),
            "geom2": geom_label(model, int(c.geom2)),
            "body1": body_name(model, int(model.geom_bodyid[int(c.geom1)])),
            "body2": body_name(model, int(model.geom_bodyid[int(c.geom2)])),
            "distance_m": float(c.dist),
            "position_world": [float(x) for x in pos],
            "normal_force_n": float(abs(f_world[0])),
            "force_world_n": [float(x) for x in f_world],
            "torque_world_about_body2_nm": [float(x) for x in torque],
        }
        if floor_only and not (row["geom1"] == "floor" or row["geom2"] == "floor"):
            continue
        out.append(row)
    return out


def render_frame(
    model,
    data,
    output_path: str | Path,
    cfg: dict[str, Any],
    lookat: Iterable[float] | None = None,
    distance: float | None = None,
    azimuth: float | None = None,
    elevation: float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> Path:
    """Render an offscreen frame with the official MuJoCo Renderer.

    This is also the deterministic screenshot path for the Wayland desktop:
    the interactive viewer itself is not captured through X11 here.
    """
    from PIL import Image

    vcfg = cfg.get("viewer", {})
    width = int(width or vcfg.get("width", 1280))
    height = int(height or vcfg.get("height", 720))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat if lookat is not None else vcfg.get("lookat", [0, 0, 0.75]), dtype=np.float64)
    cam.distance = float(distance if distance is not None else vcfg.get("distance", 3.4))
    cam.azimuth = float(azimuth if azimuth is not None else vcfg.get("azimuth", 135.0))
    cam.elevation = float(elevation if elevation is not None else vcfg.get("elevation", -18.0))

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam)
        frame = renderer.render().copy()
    finally:
        renderer.close()

    out = Path(output_path)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out)
    return out


def render_camera(
    model,
    data,
    camera_name: str,
    output_path: str | Path,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Render one fixed scene camera to PNG using the official Renderer."""
    from PIL import Image

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise KeyError(f"camera not found: {camera_name}")
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = int(cam_id)
    renderer = mujoco.Renderer(model, height=int(height), width=int(width))
    try:
        renderer.update_scene(data, camera=cam)
        frame = renderer.render().copy()
    finally:
        renderer.close()
    out = Path(output_path)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out)
    return out


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return out


def json_default(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def dump_json(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=json_default)
        f.write("\n")
    return out
