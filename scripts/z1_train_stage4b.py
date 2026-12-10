#!/usr/bin/env python
"""Stage-4b (lower + release + settle) PPO fine-tuning for the Z1 task.

This is a dedicated runner for the corrected stage-4b round.  It reuses the battle-tested
pieces in scripts/z1_train_stage4.py (held-out deterministic evaluation and checkpoint
selection) but logs the full per-episode 4b evidence required by the task:

  measured on-pad contact, lowering distance, xy error, z error against the resting centre
  (0.185 m), object tilt, jaw opening, release flag, settled-release window length and the
  failure reason, plus the PPO update losses and return.

The warm start is the corrected 4a seed-0 best checkpoint.  PPO.load restores the policy and
the Adam optimizer state stored inside the SB3 .zip (policy.optimizer.pth).  There is no
VecNormalize / running observation statistics and SB3 does not persist the RNG state, so this
is a policy+optimizer warm start, not a bit-exact resume.  Formal evaluation always starts
from the ORIGINAL reset; hold_ready is a training-only curriculum option.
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
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from z1_env import (
    GOAL_TOL_XY_M, GOAL_TOL_Z_M, RELEASE_SETTLE_STEPS, STAGE_4A_HOLD_STEPS,
    STAGE_4A_Z_TOL_M, STAGE_MAX_STEPS, STAGE_NAMES, Z1PickPlaceEnv,
)
from z1_train_stage4 import (
    _jsonable, _logger_value, _selection_key, _sha256, _summary_for_manifest, _write_json,
    _write_sha256sums, evaluate_stage,
)

PHASE = "4b"
STAGE = 4
DEFAULT_INIT = ROOT / "results/z1_runs/ppo_stage4a_seed0/model_ppo_stage4a_seed0_best.zip"
DEFAULT_CLEARANCE = 0.492          # measured 4a seed-0 carrying height above the pad top


class EpisodeDiagnosticsCallback(BaseCallback):
    """Per-step trackers + one row per finished episode, all from measured env info."""

    def __init__(self, out_csv: Path, goal_rest_z: float):
        super().__init__(0)
        self.out_csv = out_csv
        self.goal_rest_z = float(goal_rest_z)
        self.rows: List[Dict[str, Any]] = []
        self._ret = 0.0
        self._steps = 0
        self._reset_trackers()

    def _reset_trackers(self) -> None:
        self._max_obj_z = -1e9
        self._min_goal_dist_mm = 1e9
        self._peak_force = 0.0
        self._grasped = False
        self._on_pad_seen = False
        self._max_release_clear = 0
        self._max_opening_mm = 0.0
        self._min_tilt_deg = 1e9

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", []), dtype=float).reshape(-1)
        dones = np.asarray(self.locals.get("dones", []), dtype=bool).reshape(-1)
        infos = self.locals.get("infos", [])
        for i, done in enumerate(dones):
            info = infos[i] if i < len(infos) else {}
            self._ret += float(rewards[i]) if i < len(rewards) else 0.0
            self._steps += 1
            obj = info.get("obj_pos") or [0.0, 0.0, 0.0]
            self._max_obj_z = max(self._max_obj_z, float(obj[2]))
            self._min_goal_dist_mm = min(self._min_goal_dist_mm,
                                         1000.0 * float(info.get("goal_dist_m", 1e9)))
            self._peak_force = max(self._peak_force, float(info.get("force_total_n", 0.0)))
            self._grasped = self._grasped or bool(info.get("in_gripper", False))
            self._on_pad_seen = self._on_pad_seen or bool(info.get("on_goal_pad", False))
            self._max_release_clear = max(
                self._max_release_clear, int(info.get("release_clear_steps", 0)))
            self._max_opening_mm = max(self._max_opening_mm,
                                       1000.0 * float(info.get("opening_m", 0.0)))
            if info.get("object_tilt_deg") is not None:
                self._min_tilt_deg = min(self._min_tilt_deg,
                                         float(info.get("object_tilt_deg", 1e9)))
            if not done:
                continue
            final_z = float(obj[2])
            self.rows.append({
                "global_env_step": int(self.num_timesteps),
                "stage": int(info.get("stage", 0)),
                "episode_return": float(self._ret),
                "episode_steps": int(self._steps),
                "success": bool(info.get("success", False)),
                "failure": info.get("failure"),
                "grasped_seen": bool(self._grasped),
                "lift_mm": 1000.0 * float(info.get("lift_m", 0.0)),
                "lowering_mm": 1000.0 * (self._max_obj_z - final_z),
                "final_obj_z_m": final_z,
                "goal_dist_mm": 1000.0 * float(info.get("goal_dist_m", 0.0)),
                "z_error_mm": 1000.0 * abs(final_z - self.goal_rest_z),
                "tilt_deg": float(info.get("object_tilt_deg", 0.0)),
                "min_tilt_deg": float(self._min_tilt_deg) if self._min_tilt_deg < 1e8 else "",
                "opening_mm": 1000.0 * float(info.get("opening_m", 0.0)),
                "max_opening_mm": float(self._max_opening_mm),
                "on_goal_pad": bool(info.get("on_goal_pad", False)),
                "on_goal_pad_seen": bool(self._on_pad_seen),
                "hold_ok": bool(info.get("hold_ok", False)),
                "released": bool(info.get("released", False)),
                "release_started": bool(info.get("release_started", False)),
                "release_start_z_m": info.get("release_start_z_m"),
                "release_early": bool(info.get("release_early", False)),
                "release_clear_steps": int(info.get("release_clear_steps", 0)),
                "settle_time_steps": int(self._max_release_clear),
                "release_bonus_paid": bool(info.get("release_bonus_paid", False)),
                "peak_contact_force_n": float(self._peak_force),
                "final_speed_mps": float(info.get("object_speed_mps", 0.0)),
            })
            self._ret = 0.0
            self._steps = 0
            self._reset_trackers()
        return True

    def recent(self, n: int = 20) -> Dict[str, Any]:
        rows = self.rows[-int(n):]
        if not rows:
            return {"episodes": 0, "return_mean": None, "success_rate": None,
                    "release_rate": None, "on_pad_rate": None, "bonus_rate": None,
                    "lowering_mm_mean": None, "xy_error_mm_mean": None,
                    "z_error_mm_mean": None, "tilt_deg_mean": None,
                    "opening_mm_mean": None, "settle_steps_mean": None}
        return {
            "episodes": len(rows),
            "return_mean": float(np.mean([r["episode_return"] for r in rows])),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "release_rate": float(np.mean([r["released"] for r in rows])),
            "on_pad_rate": float(np.mean([r["on_goal_pad"] for r in rows])),
            "bonus_rate": float(np.mean([r["release_bonus_paid"] for r in rows])),
            "lowering_mm_mean": float(np.mean([r["lowering_mm"] for r in rows])),
            "xy_error_mm_mean": float(np.mean([r["goal_dist_mm"] for r in rows])),
            "z_error_mm_mean": float(np.mean([r["z_error_mm"] for r in rows])),
            "tilt_deg_mean": float(np.mean([r["tilt_deg"] for r in rows])),
            "opening_mm_mean": float(np.mean([r["opening_mm"] for r in rows])),
            "settle_steps_mean": float(np.mean([r["settle_time_steps"] for r in rows])),
        }

    def _on_training_end(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = list(self.rows[0].keys()) if self.rows else ["global_env_step"]
        with open(self.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(self.rows)


def _load_ppo(path: Path, venv: DummyVecEnv, seed: int, lr: float, ent_coef: float) -> PPO:
    model = PPO.load(str(path), env=venv, device="cpu")
    model.learning_rate = float(lr)
    model.lr_schedule = lambda _: float(lr)
    model.ent_coef = float(ent_coef)
    model.set_random_seed(int(seed))
    return model


def train(args: argparse.Namespace) -> Dict[str, Any]:
    tag = args.tag or ("ppo_stage4b_seed%d" % args.seed)
    out_dir = Path(args.out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidates").mkdir(parents=True, exist_ok=True)
    init_from = Path(args.init_from)
    if not init_from.is_absolute():
        init_from = ROOT / init_from
    if not init_from.exists():
        raise FileNotFoundError("warm-start checkpoint missing: %s" % init_from)

    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    wall0 = time.perf_counter()

    reward_version = "r2-stage4"
    train_max_steps = int(args.train_max_steps)
    train_env = Z1PickPlaceEnv(
        stage=STAGE, domain_randomisation=True, reward_version=reward_version,
        max_episode_steps=train_max_steps, reset_mode=args.reset_mode,
        stage4a_clearance_m=float(args.stage4a_clearance))
    eval_env = Z1PickPlaceEnv(
        stage=STAGE, domain_randomisation=True, reward_version=reward_version,
        stage4a_clearance_m=float(args.stage4a_clearance))
    venv = DummyVecEnv([lambda: train_env])
    callback = EpisodeDiagnosticsCallback(out_dir / "train_episodes.csv",
                                          train_env.goal_rest_z)
    model = _load_ppo(init_from, venv, int(args.seed), float(args.learning_rate),
                      float(args.ent_coef))
    start_num = int(model.num_timesteps)
    target_new = int(args.budget)
    eval_seeds = [int(args.eval_seed_base) + 100 * int(args.seed) + k
                  for k in range(int(args.eval_episodes))]
    config = {
        "tag": tag, "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": PHASE, "internal_stage": STAGE, "stage_name": STAGE_NAMES[STAGE],
        "seed": int(args.seed), "budget_new_env_steps_requested": target_new,
        "init_from": str(init_from), "init_from_sha256": _sha256(init_from),
        "init_num_timesteps": start_num, "reward_version": reward_version,
        "reward_params": train_env.reward_p.as_dict(),
        "training_env": {
            "domain_randomisation": True, "reset_mode": str(args.reset_mode),
            "stage_max_steps": STAGE_MAX_STEPS[STAGE],
            "train_max_episode_steps": train_max_steps,
            "goal_tol_xy_m": GOAL_TOL_XY_M, "goal_tol_z_m": GOAL_TOL_Z_M,
            "stage4a_hold_steps": STAGE_4A_HOLD_STEPS,
            "stage4a_z_tol_m": STAGE_4A_Z_TOL_M,
            "release_settle_steps": RELEASE_SETTLE_STEPS,
            "scene": str(train_env.scene_path), "scene_sha256": _sha256(train_env.scene_path),
            "hold_z_m": train_env.hold_z, "stage4a_clearance_m": train_env.stage4a_clearance_m,
            "goal_pad_top_z_m": train_env.goal_top_z, "object_half_height_m": train_env.obj_half_height,
            "goal_rest_z_m": train_env.goal_rest_z,
        },
        "ppo": {
            "policy": "MlpPolicy", "net_arch": [256, 256],
            "learning_rate": float(args.learning_rate), "ent_coef": float(args.ent_coef),
            "n_steps": int(model.n_steps), "batch_size": int(model.batch_size),
            "n_epochs": int(model.n_epochs), "gamma": float(model.gamma),
            "gae_lambda": float(model.gae_lambda), "clip_range": 0.2,
            "device": "cpu", "torch_threads": int(args.torch_threads),
        },
        "checkpoint_selection": {
            "protocol": "deterministic held-out evaluation, DR on, original reset, every update",
            "episodes": int(args.eval_episodes), "seed_base": int(args.eval_seed_base),
            "metric_order": ["success_rate", "release_bonus_rate", "release_rate",
                             "return_mean", "fewer_steps"],
        },
        "software": {"python": sys.version.split()[0], "platform": platform.platform(),
                     "torch": torch.__version__, "numpy": np.__version__},
    }
    _write_json(out_dir / "config.json", config)
    print("=" * 100, flush=True)
    print("Z1 4b training | seed=%d stage=%d reward=%s init=%s reset=%s"
          % (args.seed, STAGE, reward_version, init_from, args.reset_mode), flush=True)
    print("geometry: pad_top=%.4f m + half_height=%.4f m -> goal_rest_z=%.4f m"
          % (train_env.goal_top_z, train_env.obj_half_height, train_env.goal_rest_z), flush=True)
    print("start_num_timesteps=%d requested_new=%d" % (start_num, target_new), flush=True)
    print("=" * 100, flush=True)

    log_fields = [
        "update", "global_env_step", "stage_env_steps", "policy_loss", "value_loss",
        "entropy_loss", "approx_kl", "clip_fraction", "explained_variance",
        "train_episodes", "train_ep_return_mean", "train_success_rate", "train_release_rate",
        "train_on_pad_rate", "train_release_bonus_rate", "train_lowering_mm",
        "train_xy_error_mm", "train_z_error_mm", "train_tilt_deg", "train_opening_mm",
        "train_settle_steps",
        "eval_success_rate", "eval_release_rate", "eval_release_bonus_rate",
        "eval_on_goal_pad_rate", "eval_xy_error_mm", "eval_z_error_mm", "eval_tilt_deg",
        "eval_opening_mm", "eval_lowering_mm", "eval_hold_steps", "eval_steps_mean",
        "eval_peak_contact_force_n", "wall_seconds",
    ]
    log_rows: List[Dict[str, Any]] = []
    best_summary: Optional[Dict[str, Any]] = None
    best_path: Optional[Path] = None
    env_steps_done = 0
    update = 0
    ever_released = False
    ever_on_pad = False
    stopped_for_no_release = False
    while env_steps_done < target_new:
        chunk = min(int(model.n_steps), target_new - env_steps_done)
        t0 = time.perf_counter()
        model.learn(total_timesteps=chunk, reset_num_timesteps=False,
                    callback=callback, progress_bar=False)
        env_steps_done = int(model.num_timesteps) - start_num
        update += 1
        summary = evaluate_stage(model, eval_env, STAGE, eval_seeds, True)
        recent = callback.recent(20)
        eval_rel = any(r["released"] for r in summary["rows"])
        eval_pad = any(r["on_goal_pad"] for r in summary["rows"])
        ever_released = ever_released or eval_rel or any(r["released"] for r in callback.rows[-50:])
        ever_on_pad = ever_on_pad or eval_pad or any(r["on_goal_pad"] for r in callback.rows[-50:])
        row = {
            "update": update, "global_env_step": int(model.num_timesteps),
            "stage_env_steps": env_steps_done,
            "policy_loss": _logger_value(model, "train/policy_gradient_loss", "train/policy_loss"),
            "value_loss": _logger_value(model, "train/value_loss"),
            "entropy_loss": _logger_value(model, "train/entropy_loss"),
            "approx_kl": _logger_value(model, "train/approx_kl"),
            "clip_fraction": _logger_value(model, "train/clip_fraction"),
            "explained_variance": _logger_value(model, "train/explained_variance"),
            "train_episodes": recent["episodes"],
            "train_ep_return_mean": recent["return_mean"],
            "train_success_rate": recent["success_rate"],
            "train_release_rate": recent["release_rate"],
            "train_on_pad_rate": recent["on_pad_rate"],
            "train_release_bonus_rate": recent["bonus_rate"],
            "train_lowering_mm": recent["lowering_mm_mean"],
            "train_xy_error_mm": recent["xy_error_mm_mean"],
            "train_z_error_mm": recent["z_error_mm_mean"],
            "train_tilt_deg": recent["tilt_deg_mean"],
            "train_opening_mm": recent["opening_mm_mean"],
            "train_settle_steps": recent["settle_steps_mean"],
            "eval_success_rate": summary["success_rate"],
            "eval_release_rate": summary["release_rate"],
            "eval_release_bonus_rate": summary["release_bonus_rate"],
            "eval_on_goal_pad_rate": summary["on_goal_pad_rate"],
            "eval_xy_error_mm": summary["final_xy_error_mm_mean"],
            "eval_z_error_mm": summary["final_z_error_mm_mean"],
            "eval_tilt_deg": summary["tilt_deg_mean"],
            "eval_opening_mm": summary["opening_mm_mean"],
            "eval_lowering_mm": summary["lowering_mm_mean"],
            "eval_hold_steps": summary["hold_steps_mean"],
            "eval_steps_mean": summary["steps_mean"],
            "eval_peak_contact_force_n": summary["peak_contact_force_n_max"],
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        log_rows.append(row)
        with open(out_dir / "train_updates.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=log_fields)
            w.writeheader()
            w.writerows(log_rows)
        improved = best_summary is None or _selection_key(summary) > _selection_key(best_summary)
        print("  update %3d  steps %6d  eval %d/%d  rel %.0f%%  bonus %.0f%%  onpad %.0f%%  "
              "xy %6.1f mm  z %6.1f mm  tilt %5.1f  open %5.1f mm  lower %5.1f mm  %s"
              % (update, env_steps_done, summary["successes"], summary["episodes"],
                 100.0 * summary["release_rate"], 100.0 * summary["release_bonus_rate"],
                 100.0 * summary["on_goal_pad_rate"], summary["final_xy_error_mm_mean"],
                 summary["final_z_error_mm_mean"], summary["tilt_deg_mean"],
                 summary["opening_mm_mean"], summary["lowering_mm_mean"],
                 "*best*" if improved else ""), flush=True)
        if improved:
            best_summary = summary
            candidate = out_dir / "candidates" / ("update%03d_step%d" % (update, env_steps_done))
            model.save(str(candidate))
            best_path = out_dir / ("model_%s_best.zip" % tag)
            shutil.copyfile(str(candidate) + ".zip", best_path)
        if args.stop_if_no_release_at > 0 and env_steps_done >= args.stop_if_no_release_at and not ever_released:
            stopped_for_no_release = True
            print("STOP: no released episode by %d new steps; not extending budget."
                  % env_steps_done, flush=True)
            break
        if env_steps_done >= target_new:
            break

    final_save_base = out_dir / ("model_%s_final" % tag)
    model.save(str(final_save_base))
    final_path = Path(str(final_save_base) + ".zip")
    final_summary = evaluate_stage(model, eval_env, STAGE, eval_seeds, True)
    if best_path is None:
        best_path = out_dir / ("model_%s_best.zip" % tag)
        shutil.copyfile(final_path, best_path)
    alias = out_dir / ("model_%s_stage4b_best.zip" % tag)
    shutil.copyfile(best_path, alias)
    callback._on_training_end()
    _write_sha256sums(out_dir)
    manifest = {
        "tag": tag, "phase": PHASE, "internal_stage": STAGE, "seed": int(args.seed),
        "budget_new_env_steps_requested": target_new,
        "env_steps_actual": env_steps_done,
        "num_timesteps_before": start_num, "num_timesteps_after": int(model.num_timesteps),
        "warm_start_source": str(init_from), "warm_start_sha256": _sha256(init_from),
        "warm_start_state": {
            "policy_weights": "present (policy.pth)",
            "adam_optimizer": "present (policy.optimizer.pth) - restored by PPO.load",
            "vecnormalize": "none - raw 42-D observations, no running statistics",
            "rng_state": "not stored by SB3; not a bit-exact resume",
        },
        "best_checkpoint": str(best_path), "best_checkpoint_sha256": _sha256(best_path),
        "final_checkpoint": str(final_path), "final_checkpoint_sha256": _sha256(final_path),
        "best_eval": _summary_for_manifest(best_summary) if best_summary else None,
        "final_eval": _summary_for_manifest(final_summary),
        "updates": len(log_rows), "wall_seconds": round(time.perf_counter() - wall0, 3),
        "ever_released_observed": bool(ever_released),
        "ever_on_goal_pad_observed": bool(ever_on_pad),
        "stopped_for_no_release_at_15k": bool(stopped_for_no_release),
        "training_episodes": len(callback.rows),
        "status": "stopped_no_release" if stopped_for_no_release else "complete",
    }
    _write_json(out_dir / "train_manifest.json", manifest)
    _write_sha256sums(out_dir)
    print("DONE %s: %d new steps, %.1f s, best %d/%d, final %d/%d"
          % (tag, env_steps_done, manifest["wall_seconds"],
             best_summary["successes"] if best_summary else -1,
             best_summary["episodes"] if best_summary else -1,
             final_summary["successes"], final_summary["episodes"]), flush=True)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default=str(DEFAULT_INIT))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "z1_runs"))
    ap.add_argument("--budget", type=int, default=30000)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--eval-seed-base", type=int, default=910000)
    ap.add_argument("--reset-mode", choices=["original", "hold_ready", "mixed"],
                    default="original")
    ap.add_argument("--stage4a-clearance", type=float, default=DEFAULT_CLEARANCE)
    ap.add_argument("--train-max-steps", type=int, default=450)
    ap.add_argument("--stop-if-no-release-at", type=int, default=15000)
    ap.add_argument("--learning-rate", type=float, default=1.0e-4)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--torch-threads", type=int, default=4)
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
