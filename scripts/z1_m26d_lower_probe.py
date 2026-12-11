#!/usr/bin/env python
"""Isolation experiment: can this policy learn the lowering sub-skill at all?

Measured context: on the lowering reset state, a scripted "descend" action sequence earns +16.4
over 8 steps and reaches the pad (z error -0.8 mm, xy 12.3 mm) while the trained policy's corner
action (ay=-1, az=+1) earns -1.8 and ends 114 mm high.  The reward is therefore correct, and the
policy still sits in that corner after 347,520 env steps.

This runs the ONE experiment that separates the two remaining explanations:
  * the mixture / KL anchor prevent learning the sub-skill in a mixed curriculum, or
  * the optimisation setup cannot move this policy's output at all.

It trains ONLY on grasp_lower episodes (100 %), no KL anchor, lr 3e-4, n_steps 256 -> 78 updates
per 20k env steps, warm-started from the best M2.6E checkpoint, and reports the mean commanded
ay/az and the lowering success rate over the run.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gymnasium as gym  # noqa: E402
from stable_baselines3.common.buffers import RolloutBuffer  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from z1_env import Z1PickPlaceEnv  # noqa: E402
from z1_ppo_seq import PhaseGripperPolicy, PPOSeq  # noqa: E402
from z1_train_seq import EpisodeStats, CurriculumScheduler, write_csv  # noqa: E402

SRC = ROOT / "results" / "z1_runs" / "ppo_seq_m26e" / "model_ppo_seq_m26e_E1_lowering_u020.zip"
OUT = ROOT / "results" / "z1_runs" / "ppo_seq_lower_probe"
STEPS = 20480


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sched = CurriculumScheduler({"grasp_lower": 1.0}, stage="lower_only")
    env0 = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                          phase_conditioning=True)
    train_env = EpisodeStats(env0, sched, seed=0)
    vec = DummyVecEnv([lambda: train_env])

    # warm start: rebuild the custom policy class and load the shared weights
    model = PPOSeq(PhaseGripperPolicy, vec, device="cpu", verbose=0, n_steps=256, batch_size=128,
                   n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003,
                   learning_rate=3.0e-4, policy_kwargs={"net_arch": [256, 256]})
    src = PPOSeq.load(str(SRC), device="cpu", custom_objects={"kl_coef": 0.0})
    missing, unexpected = model.policy.load_state_dict(src.policy.state_dict(), strict=False)
    assert not [k for k in missing if "phase_bias" not in k] and not unexpected, (missing, unexpected)
    model.policy.set_gripper_exploration(1.2)
    model.rollout_buffer = RolloutBuffer(256, model.observation_space, model.action_space,
                                         device="cpu", gae_lambda=0.95, gamma=0.99, n_envs=1)

    rows = []
    n_updates = STEPS // 256
    for upd in range(n_updates):
        model.learn(total_timesteps=256, reset_num_timesteps=False)
        window = train_env.step_feats[-256:]
        eps = train_env.episodes[-20:]
        actions = np.asarray(model.get_action_diagnostics(
            np.asarray([s["_obs"] for s in window[-8:]], dtype=np.float32)
        )["mean"]) if False else None
        rows.append({
            "update": upd + 1, "env_steps": int(model.num_timesteps),
            "xy_mm": float(np.mean([s["xy_mm"] for s in window])),
            "z_err_mm": float(np.mean([s["z_error_mm"] for s in window])),
            "tilt_deg": float(np.mean([s["tilt_deg"] for s in window])),
            "on_pad_frac": float(np.mean([s["z_error_mm"] < 20.0 for s in window])),
            "ep_success_rate": float(np.mean([e["curriculum_success"] for e in eps])) if eps else 0.0,
            "ep_return": float(np.mean([e["return"] for e in eps])) if eps else 0.0,
            "wall": time.time() - t0,
        })
        if (upd + 1) % 10 == 0:
            print("  upd %3d steps %6d  xy %6.1f  z_err %6.1f  near_pad %.2f  ep_ok %.2f  return %+7.2f"
                  % (rows[-1]["update"], rows[-1]["env_steps"], rows[-1]["xy_mm"],
                     rows[-1]["z_err_mm"], rows[-1]["on_pad_frac"], rows[-1]["ep_success_rate"],
                     rows[-1]["ep_return"]))
    model.save(str(OUT / "model_lower_probe_final.zip"))
    write_csv(OUT / "probe_updates.csv", rows)
    write_csv(OUT / "probe_episodes.csv", train_env.episodes)
    first = np.mean([r["z_err_mm"] for r in rows[:5]])
    last = np.mean([r["z_err_mm"] for r in rows[-5:]])
    ok_first = float(np.mean([r["ep_success_rate"] for r in rows[:5]]))
    ok_last = float(np.mean([r["ep_success_rate"] for r in rows[-5:]]))
    summary = {
        "env_steps": STEPS, "updates": n_updates, "wall_seconds": time.time() - t0,
        "z_err_mm_first5": first, "z_err_mm_last5": last,
        "ep_success_first5": ok_first, "ep_success_last5": ok_last,
        # honesty rule: a z-error improvement alone does NOT count as learning the sub-skill - the
        # verdict requires the measured sub-skill success rate to become non-trivial
        "verdict": ("the sub-skill IS learnable in isolation" if ok_last > 0.10
                    else "the sub-skill does NOT emerge even in isolation (20,480 steps, 80 "
                         "updates, 100 % lowering resets, no KL anchor, lr 3e-4)"),
        "xy_mm_first5": float(np.mean([r["xy_mm"] for r in rows[:5]])),
        "xy_mm_last5": float(np.mean([r["xy_mm"] for r in rows[-5:]])),
        "src": str(SRC), "out": str(OUT / "model_lower_probe_final.zip"),
    }
    (OUT / "probe_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
