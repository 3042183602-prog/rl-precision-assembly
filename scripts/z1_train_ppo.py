#!/usr/bin/env python
"""M2.5 step 3: PPO + curriculum learning for the Z1 pick-and-place MDP.

This script deliberately keeps the environment and the scripted expert untouched.  It only
wraps Z1PickPlaceEnv in a Stable-Baselines3 PPO learner, runs a measured 2k-step
throughput probe first, then trains the four curriculum stages.  Stage k is initialised from
the held-out-evaluated best checkpoint of stage k-1, with the same seed.

Artifacts per run (under results/z1_runs/<tag>/):
  config.json                 full configuration (hyperparameters, seeds, budgets)
  train_manifest.json         wall seconds, env steps, per-stage eval/checkpoint records
  throughput_probe.json       measured random-action steps/s used to choose the budget
  train_episodes.csv          one row per training episode (stochastic policy return)
  eval_log.jsonl              one row per deterministic held-out checkpoint evaluation
  model_<tag>_stage{k}_best.zip
  model_<tag>_stage{k}_final.zip
  model_<tag>_stage4_best.zip  (alias of the best stage-4 checkpoint)
  model_<tag>.zip             deliverable alias of the best stage-4 checkpoint

The default budgets (30k / 50k / 50k / 150k) were chosen after measuring 700 steps/s on the
stage-4 env: 280k steps is about 7 minutes per seed on this machine, leaving ample headroom
inside the 90-minute compute cap for three seeds, held-out selection and formal evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from z1_env import (  # noqa: E402
    ACTION_DIM, CONTROL_DT, STAGE_MAX_STEPS, STAGE_NAMES, Z1PickPlaceEnv,
)

DEFAULT_BUDGETS: Dict[int, int] = {1: 30_000, 2: 50_000, 3: 50_000, 4: 150_000}
DEFAULT_EVAL_EPISODES = 8
DEFAULT_EVAL_EVERY = 10_000


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path,)):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable) + chr(10), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EpisodeStatsCallback(BaseCallback):
    """Collect stochastic training episode returns without relying on Monitor CSV files."""

    def __init__(self, out_csv: Path, verbose: int = 0):
        super().__init__(verbose)
        self.out_csv = out_csv
        self.rows: List[Dict[str, Any]] = []
        self._ret = 0.0
        self._steps = 0
        self._stage: Optional[int] = None

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", []), dtype=float).reshape(-1)
        dones = np.asarray(self.locals.get("dones", []), dtype=bool).reshape(-1)
        infos = self.locals.get("infos", [])
        # This learner uses one DummyVecEnv worker; keep the callback robust to a longer vector.
        for i, done in enumerate(dones):
            r = float(rewards[i]) if i < len(rewards) else 0.0
            self._ret += r
            self._steps += 1
            if done:
                info = infos[i] if i < len(infos) else {}
                self._stage = int(info.get("stage", self._stage or 0))
                row = {
                    "global_env_step": int(self.num_timesteps),
                    "stage": self._stage,
                    "episode_return": self._ret,
                    "episode_steps": self._steps,
                    "success": bool(info.get("success", False)),
                    "failure": info.get("failure"),
                    "truncated": bool(info.get("failure") is None and not info.get("success", False)),
                    "lift_mm": 1000.0 * float(info.get("lift_m", 0.0)),
                    "goal_dist_mm": 1000.0 * float(info.get("goal_dist_m", 0.0)),
                }
                self.rows.append(row)
                self._ret = 0.0
                self._steps = 0
        return True

    def _on_training_end(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["global_env_step", "stage", "episode_return", "episode_steps", "success",
                  "failure", "truncated", "lift_mm", "goal_dist_mm"]
        with open(self.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for row in self.rows:
                w.writerow({k: row.get(k, "") for k in fields})


def probe_throughput(seed: int = 20240601, n_steps: int = 2000,
                     stage: int = 4) -> Dict[str, Any]:
    """Measure random-action env throughput with an independent 2,000-step probe."""
    env = Z1PickPlaceEnv(stage=stage)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    wall0 = time.perf_counter()
    steps = 0
    episodes = 0
    while steps < n_steps:
        a = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
        _, _, terminated, truncated, _ = env.step(a)
        steps += 1
        if terminated or truncated:
            episodes += 1
            env.reset(seed=seed + 1009 * episodes)
    wall = time.perf_counter() - wall0
    out = {
        "stage": int(stage),
        "requested_steps": int(n_steps),
        "measured_steps": int(steps),
        "episodes_completed": int(episodes),
        "wall_seconds": round(float(wall), 4),
        "steps_per_second": round(float(steps / wall), 2),
        "control_dt_s": CONTROL_DT,
        "seed": int(seed),
        "policy": "random uniform [-1, 1]",
    }
    env.close()
    return out


def evaluate_deterministic(model: PPO, env: Z1PickPlaceEnv, stage: int,
                           seeds: Sequence[int], domain_randomisation: bool = True,
                           max_steps: Optional[int] = None) -> Dict[str, Any]:
    """Held-out deterministic evaluation used for checkpoint selection (not training reward)."""
    successes: List[bool] = []
    returns: List[float] = []
    steps_list: List[int] = []
    lifts: List[float] = []
    goal_dist: List[float] = []
    failures: Dict[str, int] = {}
    for seed in seeds:
        obs, info = env.reset(seed=int(seed), options={
            "stage": int(stage),
            "domain_randomisation": bool(domain_randomisation),
        })
        ret, steps = 0.0, 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ret += float(reward)
            steps += 1
            if terminated or truncated:
                break
            if max_steps is not None and steps >= int(max_steps):
                break
        successes.append(bool(info.get("success", False)))
        returns.append(float(ret))
        steps_list.append(int(steps))
        lifts.append(1000.0 * float(info.get("lift_m", 0.0)))
        goal_dist.append(1000.0 * float(info.get("goal_dist_m", 0.0)))
        key = "success" if info.get("success") else (info.get("failure") or "truncated")
        failures[key] = failures.get(key, 0) + 1
    n = max(1, len(successes))
    return {
        "stage": int(stage),
        "episodes": int(len(successes)),
        "seeds": [int(s) for s in seeds],
        "deterministic": True,
        "domain_randomisation": bool(domain_randomisation),
        "successes": int(sum(successes)),
        "success_rate": float(sum(successes) / n),
        "return_mean": float(np.mean(returns)) if returns else 0.0,
        "return_std": float(np.std(returns)) if returns else 0.0,
        "steps_mean": float(np.mean(steps_list)) if steps_list else 0.0,
        "lift_mm_mean": float(np.mean(lifts)) if lifts else 0.0,
        "goal_dist_mm_mean": float(np.mean(goal_dist)) if goal_dist else 0.0,
        "failures": failures,
    }


def _selection_key(result: Dict[str, Any]) -> Tuple[float, float, float]:
    """Higher is better: success rate, then return, then fewer steps."""
    return (float(result["success_rate"]), float(result["return_mean"]), -float(result["steps_mean"]))


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=_jsonable) + chr(10))


def train(args: argparse.Namespace) -> Dict[str, Any]:
    stage_budgets = {int(k): int(v) for k, v in args.stage_budgets.items()}
    if set(stage_budgets) != {1, 2, 3, 4}:
        raise ValueError("--stage-budgets must specify stages 1,2,3,4")
    if any(v <= 0 for v in stage_budgets.values()):
        raise ValueError("stage budgets must be positive")

    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.torch_deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    tag = args.tag or "ppo_curriculum_seed%d" % args.seed
    out_dir = Path(args.out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidates").mkdir(parents=True, exist_ok=True)
    eval_log = out_dir / "eval_log.jsonl"
    if eval_log.exists():
        eval_log.unlink()

    wall0 = time.perf_counter()
    print("=" * 92, flush=True)
    print("Z1 PPO curriculum training | tag=%s seed=%d" % (tag, args.seed), flush=True)
    print("stage budgets:", stage_budgets, "total", sum(stage_budgets.values()), "steps", flush=True)
    print("=" * 92, flush=True)

    # ---------------------------------------------------------------- 1. throughput probe
    probe = probe_throughput(seed=int(args.seed) + 20240601, n_steps=2000, stage=4)
    _write_json(out_dir / "throughput_probe.json", probe)
    print("throughput probe: %.1f steps/s (stage 4, %d random steps, %.2f s)"
          % (probe["steps_per_second"], probe["measured_steps"], probe["wall_seconds"]), flush=True)
    estimated = sum(stage_budgets.values()) / max(1.0, probe["steps_per_second"])
    print("estimated pure training wall for this seed: %.1f s (%.1f min)"
          % (estimated, estimated / 60.0), flush=True)

    # ---------------------------------------------------------------- 2. environments
    # Training uses the environment's existing domain randomisation (object xy +-8 mm,
    # yaw +-0.4 rad).  The formal eval isolates nominal vs randomised conditions explicitly.
    train_env = Z1PickPlaceEnv(stage=1, domain_randomisation=True)
    venv = DummyVecEnv([lambda: train_env])
    eval_env = Z1PickPlaceEnv(stage=1, domain_randomisation=True)

    scene_sha = _sha256(train_env.scene_path)
    config = {
        "tag": tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "stage_budgets": stage_budgets,
        "stage_names": {str(k): v for k, v in STAGE_NAMES.items()},
        "stage_max_steps": {str(k): v for k, v in STAGE_MAX_STEPS.items()},
        "curriculum": {
            "order": [1, 2, 3, 4],
            "initialise_stage_k_from_stage_k_minus_1": True,
            "initialise_from": "held-out-evaluated best checkpoint of the previous stage",
            "same_seed_across_stages": True,
        },
        "training_env": {
            "class": "Z1PickPlaceEnv",
            "domain_randomisation": True,
            "reward_version": train_env.reward_version,
            "scene": str(train_env.scene_path),
            "scene_sha256": scene_sha,
            "control_dt_s": CONTROL_DT,
        },
        "ppo": {
            "policy": "MlpPolicy",
            "net_arch": [256, 256],
            "gamma": 0.99,
            "n_steps": 1024,
            "batch_size": 256,
            "learning_rate": 3e-4,
            "clip_range": 0.2,
            "ent_coef": 0.005,
            "n_epochs": 10,
            "gae_lambda": 0.95,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "device": "cpu",
            "torch_threads": int(args.torch_threads),
            "torch_deterministic": bool(args.torch_deterministic),
        },
        "checkpoint_selection": {
            "method": "deterministic held-out evaluation (not training return)",
            "episodes_per_candidate": int(args.eval_episodes),
            "eval_every_env_steps": int(args.eval_every),
            "eval_seed_base": int(args.eval_seed_base),
            "domain_randomisation": True,
            "metric_order": ["success_rate", "return_mean", "fewer_steps"],
        },
        "throughput_probe": probe,
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    _write_json(out_dir / "config.json", config)

    episode_csv = out_dir / "train_episodes.csv"
    callback = EpisodeStatsCallback(episode_csv)
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=int(args.seed),
        verbose=int(args.verbose),
        device="cpu",
    )

    manifest: Dict[str, Any] = {
        "tag": tag,
        "seed": int(args.seed),
        "config": "config.json",
        "throughput_probe": probe,
        "stage_ladder": [],
        "total_env_steps": 0,
        "wall_seconds_total": 0.0,
        "deliverable_checkpoint": None,
        "status": "running",
    }
    _write_json(out_dir / "train_manifest.json", manifest)

    best_paths: Dict[int, Path] = {}
    for stage in (1, 2, 3, 4):
        if stage == 1:
            init_from = Path(args.init_from) if args.init_from else None
        else:
            init_from = best_paths.get(stage - 1)
        if init_from is not None:
            if not init_from.exists():
                raise FileNotFoundError("stage %d init checkpoint missing: %s" % (stage, init_from))
            print("loading stage-%d model from %s" % (stage, init_from), flush=True)
            model = PPO.load(str(init_from), env=venv, device="cpu")
            model.set_random_seed(int(args.seed))
        train_env.set_stage(stage)
        train_env.reset(seed=int(args.seed) * 1000 + stage)
        eval_env.set_stage(stage)

        stage_wall0 = time.perf_counter()
        start_num = int(model.num_timesteps)
        target_num = start_num + int(stage_budgets[stage])
        best_result: Optional[Dict[str, Any]] = None
        best_path: Optional[Path] = None
        final_result: Optional[Dict[str, Any]] = None
        eval_count = 0
        print("-" * 92, flush=True)
        print("STAGE %d (%s): budget %d env steps (from %d to %d)"
              % (stage, STAGE_NAMES[stage], stage_budgets[stage], start_num, target_num), flush=True)

        while int(model.num_timesteps) < target_num:
            remaining = target_num - int(model.num_timesteps)
            chunk = min(int(args.eval_every), remaining)
            model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                        callback=callback, progress_bar=False)
            eval_count += 1
            seeds = [int(args.eval_seed_base) + 10000 * stage + 100 * int(args.seed) + k
                     for k in range(int(args.eval_episodes))]
            result = evaluate_deterministic(model, eval_env, stage, seeds,
                                            domain_randomisation=True)
            result.update({
                "checkpoint_env_steps": int(model.num_timesteps),
                "checkpoint_stage_env_steps": int(model.num_timesteps - start_num),
                "stage": int(stage),
                "seed": int(args.seed),
                "tag": tag,
                "eval_index": int(eval_count),
            })
            _append_jsonl(eval_log, result)
            improved = best_result is None or _selection_key(result) > _selection_key(best_result)
            print("  stage %d  env_step %7d  eval succ %2d/%2d  ret %7.2f  steps %6.1f%s"
                  % (stage, model.num_timesteps, result["successes"], result["episodes"],
                     result["return_mean"], result["steps_mean"],
                     "  *best*" if improved else ""), flush=True)
            if improved:
                best_result = result
                candidate_path = out_dir / "candidates" / ("stage%d_step%d.zip"
                                                           % (stage, model.num_timesteps))
                model.save(str(candidate_path))
                best_path = candidate_path
                shutil.copyfile(candidate_path, out_dir / ("model_%s_stage%d_best.zip" % (tag, stage)))

        # A final checkpoint is always saved, even when the best was earlier.
        final_path = out_dir / ("model_%s_stage%d_final.zip" % (tag, stage))
        model.save(str(final_path))
        final_seeds = [int(args.eval_seed_base) + 20000 + 10000 * stage + 100 * int(args.seed) + k
                       for k in range(int(args.eval_episodes))]
        final_result = evaluate_deterministic(model, eval_env, stage, final_seeds,
                                              domain_randomisation=True)
        final_result.update({"checkpoint": str(final_path), "kind": "final", "stage": int(stage)})
        best_paths[stage] = out_dir / ("model_%s_stage%d_best.zip" % (tag, stage))
        if not best_paths[stage].exists():
            shutil.copyfile(final_path, best_paths[stage])
        stage_wall = time.perf_counter() - stage_wall0
        stage_record = {
            "stage": int(stage),
            "stage_name": STAGE_NAMES[stage],
            "budget_env_steps": int(stage_budgets[stage]),
            "env_steps": int(model.num_timesteps - start_num),
            "model_num_timesteps_after": int(model.num_timesteps),
            "wall_seconds": round(float(stage_wall), 3),
            "init_from": str(init_from) if init_from is not None else None,
            "best_checkpoint": str(best_paths[stage]),
            "best_eval": best_result,
            "final_checkpoint": str(final_path),
            "final_eval": final_result,
            "candidate_evaluations": int(eval_count),
        }
        manifest["stage_ladder"].append(stage_record)
        manifest["total_env_steps"] += int(stage_record["env_steps"])
        manifest["wall_seconds_total"] = round(time.perf_counter() - wall0, 3)
        manifest["status"] = "stage_%d_done" % stage
        _write_json(out_dir / "train_manifest.json", manifest)
        print("STAGE %d done: %.1f s, best held-out %d/%d, final %d/%d"
              % (stage, stage_wall, best_result["successes"], best_result["episodes"],
                 final_result["successes"], final_result["episodes"]), flush=True)

    # Stage-4 deliverable alias: best by held-out evaluation, NEVER by training return.
    stage4_best = best_paths[4]
    deliverable = out_dir / ("model_%s.zip" % tag)
    shutil.copyfile(stage4_best, deliverable)
    shutil.copyfile(stage4_best, out_dir / ("model_%s_stage4_best_alias.zip" % tag))
    manifest["deliverable_checkpoint"] = str(deliverable)
    manifest["deliverable_source"] = str(stage4_best)
    manifest["status"] = "complete"
    manifest["wall_seconds_total"] = round(time.perf_counter() - wall0, 3)
    _write_json(out_dir / "train_manifest.json", manifest)
    callback._on_training_end()

    print("=" * 92, flush=True)
    print("TRAINING COMPLETE: %s" % tag, flush=True)
    print("  total env steps: %d" % manifest["total_env_steps"], flush=True)
    print("  total wall: %.1f s (%.1f min)" % (manifest["wall_seconds_total"],
                                               manifest["wall_seconds_total"] / 60.0), flush=True)
    print("  stage-4 deliverable: %s" % deliverable, flush=True)
    for rec in manifest["stage_ladder"]:
        be = rec["best_eval"]
        print("  stage %d: best %d/%d (%.1f%%) at %d steps, final %d/%d"
              % (rec["stage"], be["successes"], be["episodes"], 100.0 * be["success_rate"],
                 be["checkpoint_env_steps"], rec["final_eval"]["successes"],
                 rec["final_eval"]["episodes"]), flush=True)
    print("=" * 92, flush=True)
    return manifest


def _parse_budgets(values: Optional[Sequence[str]]) -> Dict[int, int]:
    if not values:
        return dict(DEFAULT_BUDGETS)
    out: Dict[int, int] = {}
    for token in values:
        for part in str(token).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                k, v = part.split(":", 1)
                out[int(k)] = int(v)
            elif "=" in part:
                k, v = part.split("=", 1)
                out[int(k)] = int(v)
            else:
                raise ValueError("budget must look like 1:30000 or 1=30000, got %r" % part)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="run tag; default ppo_curriculum_seed<seed>")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "z1_runs"))
    ap.add_argument("--stage-budgets", nargs="*", default=None,
                    help="stage budgets, e.g. 1:30000 2:50000 3:50000 4:150000 "
                         "(default: 30k/50k/50k/150k)")
    ap.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES,
                    help="held-out deterministic episodes per checkpoint evaluation")
    ap.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY,
                    help="env steps between held-out checkpoint evaluations")
    ap.add_argument("--eval-seed-base", type=int, default=800000)
    ap.add_argument("--init-from", default=None, help="optional checkpoint for stage 1")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--torch-deterministic", action="store_true")
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args(argv)
    args.stage_budgets = _parse_budgets(args.stage_budgets)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
