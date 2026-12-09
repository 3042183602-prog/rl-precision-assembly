#!/usr/bin/env python3
"""Collect one real PPO episode with native 256x256 RGB and the 30-D contract.

This script is intentionally conservative: it uses a real rl_games checkpoint,
does not fall back to zero actions, and fails loudly if the camera or any
required observation field is missing. It writes frames as JPEG quality 95 and
stores the raw 6-D environment action, the 19-D official policy observation, a
30-D observable-only proprio vector, and a separate privileged_state array.

Usage:
  cd ~/IsaacLab
  ./env_isaaclab/bin/python ~/m3_1_collect_real.py \
    --episodes 1 --steps 200 --camera 1 \
    --ckpt ~/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth \
    --out ~/m3_1_real_rgb
"""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--ckpt", type=str, required=True)
ap.add_argument("--out", type=str, default="<home>/m3_1_real_rgb")
ap.add_argument("--task", type=str, default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--cfg", type=str, default="<home>/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--device", type=str, default="cuda:0")
ap.add_argument("--camera", type=int, default=1)
ap.add_argument("--camera-name", type=str, default="tiled_camera")
ap.add_argument("--camera-pos", type=float, nargs=3, default=(0.5, 0.0, 1.2))
ap.add_argument("--camera-rot", type=float, nargs=4, default=(0.0, 0.0, 0.0, 1.0))
ap.add_argument("--image-size", type=int, default=256)
ap.add_argument("--jpeg-quality", type=int, default=95)
ap.add_argument("--seed", type=int, default=1)
a, _ = ap.parse_known_args()

from isaaclab.app import AppLauncher

launcher = AppLauncher({"headless": True, "enable_cameras": bool(a.camera)})
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

_orig_load = torch.load


def _load_any(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)


torch.load = _load_any

import yaml
import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.sensors import CameraCfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

if a.image_size < 256:
    raise ValueError("image_size must be >=256; do not store downsampled 64x64 data")
if not (1 <= a.jpeg_quality <= 100):
    raise ValueError("jpeg-quality must be in [1, 100]")

out_root = Path(a.out).expanduser().resolve()
out_root.mkdir(parents=True, exist_ok=True)

env_cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
camera_cfg = CameraCfg(
    prim_path="/World/envs/env_.*/Camera",
    offset=CameraCfg.OffsetCfg(
        pos=tuple(float(x) for x in a.camera_pos),
        rot=tuple(float(x) for x in a.camera_rot),
        convention="opengl",
    ),
    data_types=["rgb"],
    width=int(a.image_size),
    height=int(a.image_size),
    update_period=0.0,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 20.0),
    ),
)
# InteractiveSceneCfg is a dataclass-like config; dynamic field assignment is
# the documented pattern for adding a sensor to a direct task scene.
setattr(env_cfg.scene, a.camera_name, camera_cfg)
env = gym.make(a.task, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, a.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register(
    "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv}
)
env.reset(seed=a.seed)

agent_cfg = yaml.safe_load(open(a.cfg, encoding="utf-8"))
runner = Runner()
runner.load(agent_cfg)
runner.reset()
player = runner.create_player()
player.restore(a.ckpt)
player.is_deterministic = True
player.reset()

camera = env.unwrapped.scene[a.camera_name]
step_dt = float(getattr(env.unwrapped, "step_dt", env.unwrapped.physics_dt * env.unwrapped.cfg.decimation))
PROPRIO_LAYOUT = (
    "joint_pos[7],joint_vel[7],fingertip_quat[4],ee_linvel[3],"
    "ee_angvel[3],prev_actions[6]"
)
OBS_LAYOUT = (
    "fingertip_pos_rel_fixed[3],fingertip_quat[4],ee_linvel[3],"
    "ee_angvel[3],prev_actions[6]"
)
PRIV_LAYOUT = "fixed_pos[3],fixed_quat[4],held_pos[3],held_quat[4],fingertip_pos[3],fingertip_quat[4],fingertip_pos_rel_fixed[3]"


def scalar_bool(value):
    try:
        return bool(float(torch.as_tensor(value).reshape(-1)[0].item()) > 0.0)
    except Exception:
        return False


def step_success(info):
    if not isinstance(info, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in info:
            return scalar_bool(info[key])
    for container_key in ("log", "episode"):
        container = info.get(container_key)
        if isinstance(container, dict):
            for key in ("logs_rew_curr_success", "Metrics/success_rate"):
                if key in container:
                    return scalar_bool(container[key])
    return False


def read_rgb():
    env.unwrapped.sim.render()
    rgb = camera.data.output["rgb"]
    if rgb is None:
        raise RuntimeError("camera returned no rgb")
    if rgb.ndim != 4 or rgb.shape[0] < 1:
        raise RuntimeError(f"unexpected camera rgb shape {tuple(rgb.shape)}")
    array = rgb[0].detach().cpu().numpy()
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[0] != a.image_size or array.shape[1] != a.image_size:
        raise RuntimeError(f"camera frame is {array.shape[:2]}, expected {a.image_size}x{a.image_size}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def policy_obs_tensor(obs):
    if isinstance(obs, dict):
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    if obs.ndim != 2 or obs.shape[1] != 19:
        raise RuntimeError(f"policy obs must be [N,19], got {tuple(obs.shape)}")
    return obs


def proprio_from_state(obs_policy):
    joint_pos = env.unwrapped.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    joint_vel = env.unwrapped.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(obs[13:19], env.unwrapped.prev_actions[0, :6].detach().cpu().numpy()):
        raise RuntimeError("official policy obs prev_actions[13:19] does not match env.prev_actions[0,:6]")
    proprio = np.concatenate(
        (joint_pos, joint_vel, obs[3:7], obs[7:10], obs[10:13], obs[13:19]), axis=0
    ).astype(np.float32)
    if proprio.shape != (30,):
        raise RuntimeError(f"proprio shape {proprio.shape}, expected (30,)")
    return proprio


def privileged_from_state(obs_policy):
    def vec(value):
        return value[0].detach().cpu().numpy().astype(np.float32)

    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate(
        (
            vec(env.unwrapped.fixed_pos),
            vec(env.unwrapped.fixed_quat),
            vec(env.unwrapped.held_pos),
            vec(env.unwrapped.held_quat),
            vec(env.unwrapped.fingertip_midpoint_pos),
            vec(env.unwrapped.fingertip_midpoint_quat),
            obs[0:3],
        ),
        axis=0,
    ).astype(np.float32)


records = []
episode_infos = []
for ep in range(a.episodes):
    player.reset()
    obs, reset_info = env.reset()
    obs_policy = policy_obs_tensor(obs)
    rows = {
        "frame": [],
        "step": [],
        "sim_time_s": [],
        "obs_policy": [],
        "proprio": [],
        "action": [],
        "reward": [],
        "success_step": [],
        "terminated": [],
        "truncated": [],
        "privileged_state": [],
    }
    ep_dir = out_root / f"ep_{ep:03d}"
    rgb_dir = ep_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    success_any = False
    steps = 0
    for t in range(a.steps):
        frame = read_rgb()
        rows["frame"].append(t)
        rows["step"].append(t)
        rows["sim_time_s"].append(float(t * step_dt))
        obs_np = obs_policy[0].detach().cpu().numpy().astype(np.float32)
        rows["obs_policy"].append(obs_np)
        rows["proprio"].append(proprio_from_state(obs_policy))
        rows["privileged_state"].append(privileged_from_state(obs_policy))
        Image.fromarray(frame).save(
            rgb_dir / f"frame_{t:06d}.jpg", format="JPEG", quality=a.jpeg_quality, subsampling=0
        )
        action = player.get_action(obs_policy, is_deterministic=True)
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.reshape(1, 6).to(a.device)
        rows["action"].append(action[0].detach().cpu().numpy().astype(np.float32))
        obs, reward, terminated, truncated, info = env.step(action)
        obs_policy = policy_obs_tensor(obs)
        rows["reward"].append(float(torch.as_tensor(reward).reshape(-1)[0].item()))
        succ = step_success(info)
        success_any = success_any or succ
        rows["success_step"].append(float(succ))
        term = bool(torch.as_tensor(terminated).reshape(-1)[0].item())
        trunc = bool(torch.as_tensor(truncated).reshape(-1)[0].item())
        rows["terminated"].append(float(term))
        rows["truncated"].append(float(trunc))
        steps += 1
        if term or trunc:
            break
    if steps != len(rows["frame"]) or steps != len(rows["action"]):
        raise RuntimeError("frame/action length mismatch")
    arrays = {key: np.asarray(value, dtype=np.float32) for key, value in rows.items() if key not in ("step",)}
    arrays["step"] = np.asarray(rows["step"], dtype=np.int64)
    arrays["success_step"] = np.asarray(rows["success_step"], dtype=np.uint8)
    arrays["terminated"] = np.asarray(rows["terminated"], dtype=np.uint8)
    arrays["truncated"] = np.asarray(rows["truncated"], dtype=np.uint8)
    np.savez_compressed(ep_dir / "arrays.npz", **arrays)
    meta = {
        "episode_id": f"ep_{ep:03d}",
        "task": a.task,
        "ckpt": a.ckpt,
        "policy_kind": "rl_games_formal_checkpoint",
        "seed": a.seed,
        "steps": steps,
        "success": bool(success_any),
        "episode_success": bool(success_any),
        "success_definition": "any step with logs_rew_curr_success > 0",
        "instruction": "Insert the peg into the hole.",
        "instruction_id": 0,
        "image_size": a.image_size,
        "jpeg_quality": a.jpeg_quality,
        "jpeg_subsampling": 0,
        "camera_name": a.camera_name,
        "camera_pos": list(a.camera_pos),
        "camera_rot_xyzw": list(a.camera_rot),
        "camera_convention": "opengl",
        "proprio_layout": PROPRIO_LAYOUT,
        "obs_policy_layout": OBS_LAYOUT,
        "prev_actions_source": "official policy obs[13:19] == env.prev_actions (EMA)",
        "privileged_layout": PRIV_LAYOUT,
        "privileged_used_as_model_input": False,
        "action_layout": "raw env action [6]: xyz displacement, axis-angle rotation",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    episode_infos.append(meta)
    records.append({k: meta[k] for k in ("episode_id", "steps", "episode_success")})
    print("EPISODE " + json.dumps(records[-1]), flush=True)

summary = {
    "task": a.task,
    "ckpt": a.ckpt,
    "episodes": len(episode_infos),
    "successful_episodes": sum(1 for item in episode_infos if item["episode_success"]),
    "total_frames": sum(item["steps"] for item in episode_infos),
    "image_size": a.image_size,
    "jpeg_quality": a.jpeg_quality,
    "proprio_layout": PROPRIO_LAYOUT,
    "out": str(out_root),
}
(out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("SUMMARY " + json.dumps(summary), flush=True)
env.close()
app.close()
