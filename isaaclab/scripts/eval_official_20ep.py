#!/usr/bin/env python3
"""Independent PPO evaluation for the IsaacContrib Factory PegInsert task.

Fixes the previous eval failure by initializing the rl_games RNN state with
player.reset() before get_action(). Records both any-step success and success
at the final step, because the official environment only logs success_rate at
episode reset and the prior M3.1 report warned against a raw step-OR claim.

Usage on the GPU host:
  cd ~/IsaacLab
  ./env_isaaclab/bin/python ~/m3_1_eval.py \
      --episodes 20 --ckpt logs/rl_games/Factory/<run>/nn/Factory.pth \
      --out ~/m3_1_eval_formal --max_steps 200
"""
import argparse
import json
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--ckpt", type=str, default="")
ap.add_argument("--out", type=str, default="<home>/m3_1_eval")
ap.add_argument("--max_steps", type=int, default=200)
ap.add_argument("--task", type=str, default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--cfg", type=str, default="<home>/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--device", type=str, default="cuda:0")
a, _ = ap.parse_known_args()

from isaaclab.app import AppLauncher

launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym
import numpy as np
import torch

_orig_load = torch.load


def _load_any(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)


torch.load = _load_any

import yaml
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

os.makedirs(a.out, exist_ok=True)
env_cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
env = gym.make(a.task, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, a.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register(
    "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv}
)
agent_cfg = yaml.safe_load(open(a.cfg, encoding="utf-8"))
runner = Runner()
runner.load(agent_cfg)
runner.reset()
player = runner.create_player()
loaded = False
if a.ckpt:
    player.restore(a.ckpt)
    loaded = True
player.is_deterministic = True
# This is the key fix: PpoPlayerContinuous.get_action reads self.states, which
# is None until BasePlayer.init_rnn() runs (player.reset() does that).
player.reset()


def unwrap_obs(obs):
    if isinstance(obs, dict):
        if "obs" in obs:
            return obs["obs"]
        if "policy" in obs:
            return obs["policy"]
        return next(iter(obs.values()))
    return obs


def scalar_bool(value):
    try:
        return bool(float(torch.as_tensor(value).reshape(-1)[0].item()) > 0.0)
    except Exception:
        return False


def success_from_infos(infos):
    if not isinstance(infos, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in infos:
            return scalar_bool(infos[key])
    episode = infos.get("episode")
    if isinstance(episode, dict):
        for key in ("logs_rew_curr_success", "Metrics/success_rate"):
            if key in episode:
                return scalar_bool(episode[key])
    return False


# Probe without permanently advancing the RNN state.
obs = unwrap_obs(wenv.reset())
probe_action = player.get_action(obs, is_deterministic=True)
player.reset()
probe = {
    "shape": list(np.asarray(probe_action.detach().cpu()).reshape(-1).shape),
    "a0": np.asarray(probe_action.detach().cpu(), dtype=float).reshape(-1).tolist()[:6],
}

res = {
    "ckpt": a.ckpt,
    "loaded": loaded,
    "task": a.task,
    "probe": probe,
    "episodes": [],
    "success_definition": {
        "any_step": "any environment step with logs_rew_curr_success > 0",
        "final_step": "logs_rew_curr_success > 0 on the last step before done/timeout",
        "caution": "official Metrics/success_rate is logged at episode reset; both values are reported",
    },
}

for ep in range(a.episodes):
    player.reset()
    obs = unwrap_obs(wenv.reset())
    reward_sum = 0.0
    steps = 0
    success_any = False
    success_final = False
    last_info = {}
    last_done = False
    for _ in range(a.max_steps):
        action = player.get_action(obs, is_deterministic=True)
        obs_and_states, reward, dones, infos = wenv.step(action)
        obs = unwrap_obs(obs_and_states)
        reward_sum += float(torch.as_tensor(reward).reshape(-1)[0].item())
        steps += 1
        is_success = success_from_infos(infos)
        success_any = success_any or is_success
        success_final = is_success
        if isinstance(infos, dict):
            last_info = {
                key: float(torch.as_tensor(value).reshape(-1)[0].item())
                for key, value in infos.items()
                if key not in ("episode", "time_outs")
                and (torch.is_tensor(value) or isinstance(value, (int, float)))
            }
        last_done = bool(torch.as_tensor(dones).reshape(-1)[0].item())
        if last_done:
            break
    record = {
        "episode": ep,
        "steps": steps,
        "reward": round(reward_sum, 6),
        "success_any_step": success_any,
        "success_final_step": success_final,
        "done": last_done,
        "last_info": last_info,
    }
    res["episodes"].append(record)
    print("EP " + json.dumps(record), flush=True)

n = max(1, len(res["episodes"]))
res["episodes_evaluated"] = len(res["episodes"])
res["success_rate_any_step"] = round(
    sum(1 for item in res["episodes"] if item["success_any_step"]) / n, 6
)
res["success_rate_final_step"] = round(
    sum(1 for item in res["episodes"] if item["success_final_step"]) / n, 6
)
res["mean_reward"] = round(
    float(np.mean([item["reward"] for item in res["episodes"]])), 6
)
res["mean_steps"] = round(
    float(np.mean([item["steps"] for item in res["episodes"]])), 3
)
print("SUMMARY " + json.dumps({
    "loaded": loaded,
    "episodes": len(res["episodes"]),
    "success_rate_any_step": res["success_rate_any_step"],
    "success_rate_final_step": res["success_rate_final_step"],
    "mean_reward": res["mean_reward"],
    "mean_steps": res["mean_steps"],
}), flush=True)
with open(os.path.join(a.out, "eval.json"), "w", encoding="utf-8") as handle:
    json.dump(res, handle, indent=2)
env.close()
app.close()
