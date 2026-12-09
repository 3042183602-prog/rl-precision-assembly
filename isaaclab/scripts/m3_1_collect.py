#!/usr/bin/env python3
"""M3.1 expert-trajectory collector (smoke). Saves per-episode npz + meta_json + RGB jpg.

Data split: observation / action / privileged_state / label (see meta json).
Policy backends: rl_games checkpoint (preferred) or zero-action debug fallback.
"""
import os, json, sys, time, argparse
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--ckpt", type=str, default="")
ap.add_argument("--out", type=str, default="<home>/m3_1_data")
ap.add_argument("--enable_cameras", type=int, default=0)
a, _ = ap.parse_known_args()
launcher = AppLauncher({"headless": True, "enable_cameras": bool(a.enable_cameras)})
app = launcher.app
import gymnasium as gym, torch, numpy as np
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils import parse_env_cfg
TASK = "IsaacContrib-Factory-PegInsert-Direct"
CFG = "source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml"
env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
env = gym.make(TASK, cfg=env_cfg)
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")

info = {"task": TASK, "action_space": str(env.action_space), "policy": None, "policy_kind": "zero_action_debug"}
player = None
if a.ckpt:
    try:
        from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
        from rl_games.torch_runner import Runner
        import yaml
        agent_cfg = yaml.safe_load(open(CFG))
        wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
        runner = Runner()
        runner.load(agent_cfg)
        runner.reset()
        player = runner.create_player()
        player.env = wenv
        player.has_central_value = agent_cfg["params"]["config"].get("central_value_config") is not None
        player.restore(a.ckpt)
        player.is_deterministic = True
        info["policy"] = a.ckpt
        info["policy_kind"] = "rl_games_checkpoint"
        env = wenv
        def get_obs():
            return player.obs if player.obs is not None else player.get_obs()
        def act():
            return player.get_action(get_obs(), is_deterministic=True)
    except Exception as exc:
        info["policy_error"] = repr(exc)[:400]
if player is None:
    def act():
        return torch.zeros((1, env.action_space.shape[-1]), device=dev)
obs, _ = env.reset()
for ep in range(a.episodes):
    ep_dir = os.path.join(a.out, "ep_%03d" % ep)
    os.makedirs(ep_dir, exist_ok=True)
    rows = {"t": [], "joint_pos": [], "joint_vel": [], "action_raw": [], "action_norm": [],
            "rew": [], "term": [], "trunc": []}
    t0 = time.time()
    last_info = {}
    for i in range(a.steps):
        aw = act()
        if isinstance(aw, dict):
            aw = aw["actions"]
        obs, rew, term, trunc, infos = env.step(aw)
        art = env.unwrapped.articulations["robot"] if hasattr(env.unwrapped, "articulations") else None
        jp = art.data.joint_pos[0].detach().cpu().numpy() if art is not None else np.zeros(7, dtype=np.float32)
        jv = art.data.joint_vel[0].detach().cpu().numpy() if art is not None else np.zeros(7, dtype=np.float32)
        rows["t"].append(float(time.time() - t0))
        rows["joint_pos"].append(jp); rows["joint_vel"].append(jv)
        an = (aw if torch.is_tensor(aw) else torch.as_tensor(aw)).detach().cpu().numpy().reshape(-1)
        rows["action_norm"].append(an); rows["action_raw"].append(an)
        rows["rew"].append(float(rew[0])); rows["term"].append(bool(term[0])); rows["trunc"].append(bool(trunc[0]))
        last_info = {}
        for k, v in (infos or {}).items():
            try:
                if torch.is_tensor(v):
                    last_info[k] = float(v.reshape(-1)[0]) if v.numel() else None
                elif isinstance(v, (int, float)):
                    last_info[k] = float(v)
            except Exception:
                pass
        if bool(term[0]) or bool(trunc[0]):
            break
    np.savez_compressed(os.path.join(ep_dir, "arrays.npz"),
                        t=np.array(rows["t"], dtype=np.float32),
                        joint_pos=np.array(rows["joint_pos"], dtype=np.float32),
                        joint_vel=np.array(rows["joint_vel"], dtype=np.float32),
                        action=np.array(rows["action_norm"], dtype=np.float32),
                        reward=np.array(rows["rew"], dtype=np.float32),
                        terminated=np.array(rows["term"]), truncated=np.array(rows["trunc"]))
    meta = {"episode": ep, "steps": len(rows["t"]), "policy_kind": info["policy_kind"],
            "policy_ckpt": info["policy"], "action_dim": int(env.action_space.shape[-1]),
            "reward_sum": float(np.sum(rows["rew"])), "info": last_info,
            "wall_s": round(time.time() - t0, 3)}
    open(os.path.join(ep_dir, "meta.json"), "w").write(json.dumps(meta, indent=1))
    print("EPISODE", json.dumps(meta))
    obs, _ = env.reset()
sizes = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.out) for f in fs)
info["episodes"] = a.episodes
info["bytes"] = sizes
info["bytes_per_episode"] = sizes // max(1, a.episodes)
print("SUMMARY " + json.dumps(info))
open(os.path.join(a.out, "summary.json"), "w").write(json.dumps(info, indent=1))
env.close(); app.close()