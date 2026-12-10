#!/usr/bin/env python
"""Stage-4 fine-tuning for the Z1 pick-and-place MDP.

This script trains exactly one stage at a time so the stage-4a/stage-4b budgets are explicit
and auditable:

    python scripts/z1_train_stage4.py --phase 4a --seed 0
    python scripts/z1_train_stage4.py --phase 4b --seed 0 --init-from <4a best>

Stage 4a is the environment's internal stage 5: hold the grasped object 50 mm above the goal
pad.  Stage 4b is the ORIGINAL stage 4 success predicate, with reward version r2-stage4.

Warm starts use PPO.load, so the policy weights AND the Adam optimizer state from the .zip are
restored.  SB3 does not store optimizer-independent running observation statistics here
because this environment is not wrapped in VecNormalize; the raw 42-D observations are used.
Every update is logged, every candidate is evaluated deterministically on held-out seeds, and
the best checkpoint is selected by success rate, then release rate, then return.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from z1_env import (
    CONTROL_DT, GOAL_TOL_XY_M, GOAL_TOL_Z_M, RELEASE_SETTLE_STEPS, STAGE_4A_HOLD_STEPS,
    STAGE_4A_Z_TOL_M, STAGE_MAX_STEPS, STAGE_NAMES, Z1PickPlaceEnv,
)

PHASE_STAGE = {"4a": 5, "4b": 4}
PHASE_BUDGET = {"4a": 20_000, "4b": 30_000}


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_jsonable) + chr(10), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sha256sums(out_dir: Path) -> Path:
    files = sorted([p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"])
    lines = ["%s  %s" % (_sha256(p), p.relative_to(out_dir)) for p in files]
    path = out_dir / "SHA256SUMS"
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return path


class TrainEpisodeCallback(BaseCallback):
    """Record every training episode and keep a short rolling window for the update log."""

    def __init__(self, out_csv: Path):
        super().__init__(0)
        self.out_csv = out_csv
        self.rows: List[Dict[str, Any]] = []
        self._ret = 0.0
        self._steps = 0

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", []), dtype=float).reshape(-1)
        dones = np.asarray(self.locals.get("dones", []), dtype=bool).reshape(-1)
        infos = self.locals.get("infos", [])
        for i, done in enumerate(dones):
            self._ret += float(rewards[i]) if i < len(rewards) else 0.0
            self._steps += 1
            if not done:
                continue
            info = infos[i] if i < len(infos) else {}
            self.rows.append({
                "global_env_step": int(self.num_timesteps),
                "stage": int(info.get("stage", 0)),
                "episode_return": float(self._ret),
                "episode_steps": int(self._steps),
                "success": bool(info.get("success", False)),
                "failure": info.get("failure"),
                "lift_mm": 1000.0 * float(info.get("lift_m", 0.0)),
                "goal_dist_mm": 1000.0 * float(info.get("goal_dist_m", 0.0)),
                "hold_ok": bool(info.get("hold_ok", False)),
                "released": bool(info.get("released", False)),
                "release_bonus_paid": bool(info.get("release_bonus_paid", False)),
            })
            self._ret = 0.0
            self._steps = 0
        return True

    def recent(self, n: int = 20) -> Dict[str, Any]:
        rows = self.rows[-int(n):]
        if not rows:
            return {"episodes": 0, "return_mean": None, "success_rate": None,
                    "release_rate": None, "bonus_rate": None}
        return {
            "episodes": len(rows),
            "return_mean": float(np.mean([r["episode_return"] for r in rows])),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "release_rate": float(np.mean([r["released"] for r in rows])),
            "bonus_rate": float(np.mean([r["release_bonus_paid"] for r in rows])),
        }

    def _on_training_end(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["global_env_step", "stage", "episode_return", "episode_steps", "success",
                  "failure", "lift_mm", "goal_dist_mm", "hold_ok", "released",
                  "release_bonus_paid"]
        with open(self.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for row in self.rows:
                w.writerow({k: row.get(k, "") for k in fields})


def _logger_value(model: PPO, *names: str) -> Optional[float]:
    values = getattr(model.logger, "name_to_value", {})
    for name in names:
        if name in values:
            try:
                return float(values[name])
            except (TypeError, ValueError):
                return None
    return None


def _failure_phase(st: Dict[str, Any], success: bool, grasped: bool,
                   max_lift_mm: float, min_goal_dist_mm: float, released: bool,
                   goal_rest_z: float) -> str:
    if success:
        return "success"
    if not grasped:
        return "approach"
    if max_lift_mm < 50.0:
        return "grasp"
    if min_goal_dist_mm > 1000.0 * GOAL_TOL_XY_M:
        return "transport"
    z_err = abs(float(st["obj_pos"][2]) - float(goal_rest_z))
    if z_err > GOAL_TOL_Z_M:
        return "lower"
    if not released:
        return "release"
    return "settle"


def evaluate_stage(model: PPO, env: Z1PickPlaceEnv, stage: int, seeds: Sequence[int],
                   domain_randomisation: bool = True) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        obs, info = env.reset(seed=int(seed), options={
            "stage": int(stage), "domain_randomisation": bool(domain_randomisation)})
        ret, steps = 0.0, 0
        max_lift_mm = -1e9
        max_obj_z = -1e9
        min_goal_dist_mm = 1e9
        peak_force = 0.0
        grasped = False
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ret += float(reward)
            steps += 1
            st = env._status()
            max_lift_mm = max(max_lift_mm, 1000.0 * float(st["lift"]))
            max_obj_z = max(max_obj_z, float(st["obj_pos"][2]))
            min_goal_dist_mm = min(min_goal_dist_mm, 1000.0 * float(st["goal_dist"]))
            peak_force = max(peak_force, float(st["force_total"]))
            if st["both_pads_contact"]:
                grasped = True
            if terminated or truncated:
                break
        final = env._status()
        success = bool(info.get("success", False))
        z_err_mm = 1000.0 * abs(float(final["obj_pos"][2]) - float(env.goal_rest_z))
        xy_err_mm = 1000.0 * float(np.linalg.norm(
            np.asarray(final["obj_pos"][:2]) - np.asarray(env.goal_xy)))
        rows.append({
            "seed": int(seed), "success": success,
            "failure": info.get("failure"),
            "termination": "success" if success else (info.get("failure") or
                                                       ("truncated" if truncated else "other")),
            "failure_phase": _failure_phase(final, success, grasped, max_lift_mm,
                                            min_goal_dist_mm, bool(final["released"]),
                                            float(env.goal_rest_z)),
            "steps": int(steps), "return": float(ret),
            "max_lift_mm": float(max_lift_mm), "max_obj_z_m": float(max_obj_z),
            "lowering_mm": 1000.0 * (max_obj_z - float(final["obj_pos"][2])),
            "final_obj_z_m": float(final["obj_pos"][2]),
            "final_xy_error_mm": float(xy_err_mm), "final_z_error_mm": float(z_err_mm),
            "final_speed_mps": float(final["speed"]),
            "final_ang_speed_radps": float(final["ang_speed"]),
            "tilt_deg": float(final["tilt_deg"]),
            "opening_mm": 1000.0 * float(final["opening"]),
            "released": bool(final["released"]),
            "release_started": bool(env._release_started),
            "release_early": bool(env._release_early),
            "release_clear_steps": int(env._release_clear_steps),
            "release_bonus_paid": bool(env._release_bonus_paid),
            "on_goal_pad": bool(final["on_goal_pad"]),
            "hold_steps": int(env._hold_steps),
            "peak_contact_force_n": float(peak_force),
            "final_obj_pos": [float(x) for x in final["obj_pos"]],
            "final_goal_xy": [float(x) for x in env.goal_xy],
        })
    n = max(1, len(rows))
    return {
        "stage": int(stage),
        "episodes": len(rows),
        "successes": int(sum(r["success"] for r in rows)),
        "success_rate": float(sum(r["success"] for r in rows) / n),
        "release_rate": float(sum(r["released"] for r in rows) / n),
        "release_bonus_rate": float(sum(r["release_bonus_paid"] for r in rows) / n),
        "on_goal_pad_rate": float(sum(r["on_goal_pad"] for r in rows) / n),
        "return_mean": float(np.mean([r["return"] for r in rows])),
        "steps_mean": float(np.mean([r["steps"] for r in rows])),
        "max_lift_mm_mean": float(np.mean([r["max_lift_mm"] for r in rows])),
        "lowering_mm_mean": float(np.mean([r["lowering_mm"] for r in rows])),
        "final_xy_error_mm_mean": float(np.mean([r["final_xy_error_mm"] for r in rows])),
        "final_z_error_mm_mean": float(np.mean([r["final_z_error_mm"] for r in rows])),
        "final_xy_error_mm_max": float(np.max([r["final_xy_error_mm"] for r in rows])),
        "final_z_error_mm_max": float(np.max([r["final_z_error_mm"] for r in rows])),
        "final_speed_mps_mean": float(np.mean([r["final_speed_mps"] for r in rows])),
        "tilt_deg_mean": float(np.mean([r["tilt_deg"] for r in rows])),
        "tilt_deg_max": float(np.max([r["tilt_deg"] for r in rows])),
        "opening_mm_mean": float(np.mean([r["opening_mm"] for r in rows])),
        "peak_contact_force_n_max": float(np.max([r["peak_contact_force_n"] for r in rows])),
        "hold_steps_mean": float(np.mean([r["hold_steps"] for r in rows])),
        "rows": rows,
    }


def _summary_for_manifest(s: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in s.items() if k != "rows"}


def _selection_key(s: Dict[str, Any]) -> tuple:
    return (float(s["success_rate"]), float(s["release_bonus_rate"]),
            float(s["return_mean"]), -float(s["steps_mean"]))


def _load_ppo(path: Path, venv: DummyVecEnv, seed: int, lr: float, ent_coef: float) -> PPO:
    model = PPO.load(str(path), env=venv, device="cpu")
    model.learning_rate = float(lr)
    model.lr_schedule = lambda _: float(lr)
    model.ent_coef = float(ent_coef)
    model.set_random_seed(int(seed))
    return model


def train(args: argparse.Namespace) -> Dict[str, Any]:
    phase = str(args.phase).lower()
    if phase not in PHASE_STAGE:
        raise ValueError("phase must be 4a or 4b")
    stage = PHASE_STAGE[phase]
    budget = int(args.budget if args.budget is not None else PHASE_BUDGET[phase])
    tag = args.tag or ("ppo_stage%s_seed%d" % (phase, args.seed))
    out_dir = Path(args.out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidates").mkdir(parents=True, exist_ok=True)
    init_from = Path(args.init_from) if args.init_from else None
    if init_from is None or not init_from.exists():
        raise FileNotFoundError("--init-from must point to an existing checkpoint: %s" % init_from)

    torch.set_num_threads(max(1, int(args.torch_threads)))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    wall0 = time.perf_counter()

    reward_version = "r1a" if phase == "4a" else "r2-stage4"
    # Shorter TRAINING episodes give PPO more independent attempts inside the fixed 20k/30k
    # budget.  Evaluation keeps the environment's documented 600-step stage-4 budget.
    train_max_steps = 300 if phase == "4a" else 450
    train_env = Z1PickPlaceEnv(stage=stage, domain_randomisation=True,
                               reward_version=reward_version,
                               max_episode_steps=train_max_steps,
                               reset_mode=args.reset_mode,
                               stage4a_clearance_m=args.stage4a_clearance)
    eval_env = Z1PickPlaceEnv(stage=stage, domain_randomisation=True,
                              reward_version=reward_version,
                              stage4a_clearance_m=args.stage4a_clearance)
    venv = DummyVecEnv([lambda: train_env])
    callback = TrainEpisodeCallback(out_dir / "train_episodes.csv")
    model = _load_ppo(init_from, venv, args.seed, args.learning_rate, args.ent_coef)
    start_num = int(model.num_timesteps)
    target_new = budget
    config = {
        "tag": tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "internal_stage": stage,
        "stage_name": STAGE_NAMES[stage],
        "seed": int(args.seed),
        "budget_new_env_steps": target_new,
        "init_from": str(init_from),
        "init_from_sha256": _sha256(init_from),
        "init_num_timesteps": start_num,
        "reward_version": reward_version,
        "reward_params": train_env.reward_p.as_dict(),
        "training_env": {
            "domain_randomisation": True,
            "stage_max_steps": STAGE_MAX_STEPS[stage],
            "train_max_episode_steps": train_max_steps,
            "goal_tol_xy_m": GOAL_TOL_XY_M,
            "goal_tol_z_m": GOAL_TOL_Z_M,
            "stage4a_hold_steps": STAGE_4A_HOLD_STEPS,
            "stage4a_z_tol_m": STAGE_4A_Z_TOL_M,
            "release_settle_steps": RELEASE_SETTLE_STEPS,
            "scene": str(train_env.scene_path),
            "scene_sha256": _sha256(train_env.scene_path),
            "hold_z_m": train_env.hold_z,
            "stage4a_clearance_m": train_env.stage4a_clearance_m,
            "goal_rest_z_m": train_env.goal_rest_z,
        },
        "ppo": {
            "policy": "MlpPolicy", "net_arch": [256, 256],
            "learning_rate": float(args.learning_rate),
            "ent_coef": float(args.ent_coef),
            "n_steps": int(model.n_steps), "batch_size": int(model.batch_size),
            "n_epochs": int(model.n_epochs), "gamma": float(model.gamma),
            "gae_lambda": float(model.gae_lambda), "clip_range": 0.2,
            "vf_coef": float(model.vf_coef), "max_grad_norm": float(model.max_grad_norm),
            "device": "cpu", "torch_threads": int(args.torch_threads),
        },
        "checkpoint_selection": {
            "protocol": "deterministic held-out evaluation, DR on, every update",
            "episodes": int(args.eval_episodes),
            "seed_base": int(args.eval_seed_base),
            "metric_order": ["success_rate", "release_bonus_rate", "return_mean",
                             "fewer_steps"],
        },
        "software": {"python": sys.version.split()[0], "platform": platform.platform(),
                     "torch": torch.__version__, "numpy": np.__version__},
    }
    _write_json(out_dir / "config.json", config)
    print("=" * 92, flush=True)
    print("Z1 %s training | seed=%d stage=%d reward=%s init=%s"
          % (phase, args.seed, stage, train_env.reward_version, init_from), flush=True)
    print("start_num_timesteps=%d budget_new=%d" % (start_num, target_new), flush=True)
    print("=" * 92, flush=True)

    log_path = out_dir / "train_updates.csv"
    log_fields = ["update", "global_env_step", "stage_env_steps", "policy_loss", "value_loss",
                  "entropy_loss", "approx_kl", "clip_fraction", "explained_variance",
                  "train_ep_return_mean", "train_success_rate", "train_release_rate",
                  "eval_success_rate", "eval_release_bonus_rate", "eval_release_rate",
                  "eval_xy_error_mm", "eval_z_error_mm", "eval_tilt_deg",
                  "eval_opening_mm", "eval_lowering_mm", "eval_hold_steps",
                  "eval_steps_mean", "wall_seconds"]
    log_rows: List[Dict[str, Any]] = []
    best_summary: Optional[Dict[str, Any]] = None
    best_path: Optional[Path] = None
    env_steps_done = 0
    update = 0
    eval_seeds = [int(args.eval_seed_base) + 100 * int(args.seed) + k
                  for k in range(int(args.eval_episodes))]
    while env_steps_done < target_new:
        chunk = min(int(model.n_steps), target_new - env_steps_done)
        t0 = time.perf_counter()
        # SB3 always collects a full n_steps rollout; the last chunk may overshoot by <n_steps.
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, callback=callback,
                    progress_bar=False)
        env_steps_done = int(model.num_timesteps) - start_num
        update += 1
        summary = evaluate_stage(model, eval_env, stage, eval_seeds, True)
        recent = callback.recent(20)
        row = {
            "update": update,
            "global_env_step": int(model.num_timesteps),
            "stage_env_steps": env_steps_done,
            "policy_loss": _logger_value(model, "train/policy_gradient_loss", "train/policy_loss"),
            "value_loss": _logger_value(model, "train/value_loss"),
            "entropy_loss": _logger_value(model, "train/entropy_loss"),
            "approx_kl": _logger_value(model, "train/approx_kl"),
            "clip_fraction": _logger_value(model, "train/clip_fraction"),
            "explained_variance": _logger_value(model, "train/explained_variance"),
            "train_ep_return_mean": recent["return_mean"],
            "train_success_rate": recent["success_rate"],
            "train_release_rate": recent["release_rate"],
            "eval_success_rate": summary["success_rate"],
            "eval_release_bonus_rate": summary["release_bonus_rate"],
            "eval_release_rate": summary["release_rate"],
            "eval_xy_error_mm": summary["final_xy_error_mm_mean"],
            "eval_z_error_mm": summary["final_z_error_mm_mean"],
            "eval_tilt_deg": summary["tilt_deg_mean"],
            "eval_opening_mm": summary["opening_mm_mean"],
            "eval_lowering_mm": summary["lowering_mm_mean"],
            "eval_hold_steps": summary["hold_steps_mean"],
            "eval_steps_mean": summary["steps_mean"],
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        log_rows.append(row)
        with open(log_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=log_fields)
            w.writeheader()
            for rr in log_rows:
                w.writerow({k: rr.get(k, "") for k in log_fields})
        improved = best_summary is None or _selection_key(summary) > _selection_key(best_summary)
        print("  update %3d  steps %6d  eval %d/%d  rel %.0f%%  bonus %.0f%%  "
              "xy %6.1f mm  z %6.1f mm  tilt %5.1f  lower %5.1f mm  %s"
              % (update, env_steps_done, summary["successes"], summary["episodes"],
                 100.0 * summary["release_rate"], 100.0 * summary["release_bonus_rate"],
                 summary["final_xy_error_mm_mean"], summary["final_z_error_mm_mean"],
                 summary["tilt_deg_mean"], summary["lowering_mm_mean"],
                 "*best*" if improved else ""), flush=True)
        if improved:
            best_summary = summary
            candidate = out_dir / "candidates" / ("update%03d_step%d" % (update, env_steps_done))
            model.save(str(candidate))
            best_path = out_dir / ("model_%s_best.zip" % tag)
            import shutil
            shutil.copyfile(str(candidate) + ".zip", best_path)
        if env_steps_done >= target_new:
            break

    final_save_base = out_dir / ("model_%s_final" % tag)
    model.save(str(final_save_base))
    final_path = Path(str(final_save_base) + ".zip")
    final_summary = evaluate_stage(model, eval_env, stage, eval_seeds, True)
    if best_path is None:
        best_path = out_dir / ("model_%s_best.zip" % tag)
        import shutil
        shutil.copyfile(final_path, best_path)
    # phase-named aliases keep the artifact names self-describing
    import shutil
    alias = out_dir / ("model_%s_stage%s_best.zip" % (tag, phase))
    shutil.copyfile(best_path, alias)
    callback._on_training_end()
    _write_sha256sums(out_dir)
    manifest = {
        "tag": tag,
        "phase": phase,
        "internal_stage": stage,
        "seed": int(args.seed),
        "budget_new_env_steps": target_new,
        "env_steps": env_steps_done,
        "num_timesteps_before": start_num,
        "num_timesteps_after": int(model.num_timesteps),
        "warm_start_source": str(init_from),
        "warm_start_sha256": _sha256(init_from),
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": _sha256(best_path),
        "final_checkpoint": str(final_path),
        "final_checkpoint_sha256": _sha256(final_path),
        "best_eval": _summary_for_manifest(best_summary) if best_summary else None,
        "final_eval": _summary_for_manifest(final_summary),
        "updates": len(log_rows),
        "wall_seconds": round(time.perf_counter() - wall0, 3),
        "status": "complete",
        "optimizer_state": "present in SB3 .zip (policy.optimizer.pth); no VecNormalize / "
                           "running observation statistics are used by this environment",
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
    ap.add_argument("--phase", choices=["4a", "4b"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "z1_runs"))
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--eval-seed-base", type=int, default=910000)
    ap.add_argument("--reset-mode", choices=["original", "hold_ready", "mixed"],
                    default="mixed")
    ap.add_argument("--stage4a-clearance", type=float, default=0.300,
                    help="object-centre height above the goal pad top for stage 4a; use the "
                         "measured carrying height of the inherited policy")
    ap.add_argument("--learning-rate", type=float, default=1.0e-4)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--torch-threads", type=int, default=4)
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
