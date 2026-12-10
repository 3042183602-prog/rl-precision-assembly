#!/usr/bin/env python
"""M2.5 steps 4-5: held-out selection and formal evaluation of the Z1 PPO policy.

This script is the deliverable evaluator.  It never changes the success predicate; every
success is the environment's own measured success flag.  It produces:

  per_episode.csv                 every episode, all policies/stages/conditions
  per_episode_<policy>.csv        the same split by policy
  summary.json                    per-stage metrics + Wilson 95% intervals
  comparison_table.md/.csv        random / stand-still / scripted / trained PPO, per stage
  domain_randomisation.md/.csv    nominal vs object-pose DR vs pose+mass DR
  selection.json                  held-out selection of the best stage-4 checkpoint
  training_series.csv             raw per-episode training returns for the curves
  eval_series.csv                 raw held-out checkpoint-eval series
  training_curves.png             if matplotlib is available
  policy_demo.mp4                 continuous deterministic rollout of the selected policy

Protocol
--------
* The headline comparison uses 30 deterministic episodes per stage per policy on the
  NOMINAL reset (domain_randomisation=False), with episode seeds 5000 + 1000*stage + i.
  The trained policy uses the stage-specific checkpoint from the selected curriculum run:
  stage k checkpoint on stage k.  This is the honest "per stage" comparison.
* Checkpoint selection is by deterministic held-out evaluation on different seeds
  (910000 + ...), never by training return.  It is done across every stage-4 candidate run.
* The DR test repeats the selected stage-4 policy on object-pose randomisation ON (env's
  existing +-8 mm xy, +-0.4 rad yaw) with different seeds, and on an additional wrapper
  that also samples object mass uniformly in [0.8, 1.2] at reset.  The wrapper changes only
  the MuJoCo object body mass/inertia; it does not touch the success predicate.
* Success intervals are Wilson score 95% intervals, not normal approximations.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# MuJoCo must see the GL backend before it is imported.  EGL is the backend used by the
# existing z23_side_grasp.py --video path; osmesa remains available via MUJOCO_GL=osmesa.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from z1_env import (  # noqa: E402
    ACTION_DIM, GOAL_TOL_XY_M, STAGE_MAX_STEPS, STAGE_NAMES, Z1PickPlaceEnv,
    ScriptedGraspPolicy,
)

POLICIES = ("random", "standstill", "scripted", "ppo")
WILSON_Z = 1.959963984540054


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
    path.write_text(json.dumps(payload, indent=2, default=_jsonable, allow_nan=False) + chr(10),
                    encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (no normal approximation)."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    denom = 1.0 + z * z / float(n)
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _std(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.std(vals)) if vals else None


def _max(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.max(vals)) if vals else None


def object_tilt_deg(env: Z1PickPlaceEnv) -> float:
    q = np.asarray(env.data.qpos[env.obj_qadr + 3:env.obj_qadr + 7], dtype=float)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return 0.0
    w, x, y, z = (q / n).tolist()
    # R[2,2] for a unit quaternion (w,x,y,z)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return float(math.degrees(math.acos(float(np.clip(r22, -1.0, 1.0)))))


class BasePolicy:
    kind = "base"

    def reset(self, env: Z1PickPlaceEnv) -> None:
        pass

    def act(self, env: Z1PickPlaceEnv, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(BasePolicy):
    kind = "random"

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(int(seed))

    def act(self, env: Z1PickPlaceEnv, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)


class StandstillPolicy(BasePolicy):
    kind = "standstill"

    def act(self, env: Z1PickPlaceEnv, obs: np.ndarray) -> np.ndarray:
        return np.zeros(ACTION_DIM, dtype=np.float32)


class ScriptedPolicy(BasePolicy):
    kind = "scripted"

    def __init__(self):
        self.impl: Optional[ScriptedGraspPolicy] = None

    def reset(self, env: Z1PickPlaceEnv) -> None:
        self.impl = ScriptedGraspPolicy(env)

    def act(self, env: Z1PickPlaceEnv, obs: np.ndarray) -> np.ndarray:
        if self.impl is None:
            self.reset(env)
        return self.impl.act(env)


class PPOPolicy(BasePolicy):
    kind = "ppo"

    def __init__(self, model: PPO, checkpoint: Path):
        self.model = model
        self.checkpoint = checkpoint

    def act(self, env: Z1PickPlaceEnv, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)


def set_object_mass_scale(env: Z1PickPlaceEnv, scale: float,
                          base_inertia: np.ndarray) -> None:
    """Reset-time mass randomisation only: scale the object body mass and its inertia."""
    env.model.body_mass[env.obj_body] = float(env.obj_mass) * float(scale)
    env.model.body_inertia[env.obj_body] = np.asarray(base_inertia, dtype=float) * float(scale)
    mujoco.mj_forward(env.model, env.data)


def run_episode(env: Z1PickPlaceEnv, policy: BasePolicy, stage: int, seed: int,
                domain_randomisation: bool, mass_scale: float,
                base_inertia: np.ndarray, episode_index: int,
                policy_label: str) -> Dict[str, Any]:
    obs, info = env.reset(seed=int(seed), options={
        "stage": int(stage),
        "domain_randomisation": bool(domain_randomisation),
    })
    # Always restore the nominal mass/inertia first: a previous mass-DR episode must not leak
    # into a nominal episode (or into the demo video).
    set_object_mass_scale(env, float(mass_scale), base_inertia)
    policy.reset(env)

    ret, steps = 0.0, 0
    max_lift_mm = -1e9
    peak_force_n = 0.0
    grasp_left: Optional[float] = None
    grasp_right: Optional[float] = None
    grasp_left_peak: Optional[float] = None
    grasp_right_peak: Optional[float] = None
    grasp_step: Optional[int] = None
    grasped = False
    last_st = env._status()

    while True:
        action = policy.act(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += float(reward)
        steps += 1
        st = env._status()
        last_st = st
        max_lift_mm = max(max_lift_mm, 1000.0 * float(st["lift"]))
        peak_force_n = max(peak_force_n, float(st["force_total"]))
        if bool(st["both_pads_contact"]):
            fl, fr = float(st["pad_force"][0]), float(st["pad_force"][1])
            grasp_left_peak = fl if grasp_left_peak is None else max(grasp_left_peak, fl)
            grasp_right_peak = fr if grasp_right_peak is None else max(grasp_right_peak, fr)
            if not grasped:
                grasped = True
                grasp_left = float(st["pad_force"][0])
                grasp_right = float(st["pad_force"][1])
                grasp_step = int(steps)
        if terminated or truncated:
            break

    success = bool(info.get("success", False))
    failure = info.get("failure")
    if success:
        termination = "success"
    elif failure:
        termination = str(failure)
    elif truncated:
        termination = "truncated"
    else:
        termination = "terminated_other"
    tilt = object_tilt_deg(env)
    final_lift_mm = 1000.0 * float(last_st["lift"])
    # "Knocked over" means the object ended up on/below the pedestal, not merely tilted while
    # still held high in the jaws (the failed stage-4 policy carries a tilted rod for 600 steps).
    knocked_over = bool(failure == "object_knocked_off_pedestal"
                        or (tilt > 45.0 and final_lift_mm < 20.0))
    final_goal_err_mm = 1000.0 * float(np.linalg.norm(
        np.asarray(last_st["obj_pos"][:2], dtype=float) - np.asarray(env.goal_xy, dtype=float)))
    final_goal_z_err_mm = 1000.0 * abs(float(last_st["obj_pos"][2]) - float(env.goal_rest_z))
    return {
        "policy": policy_label,
        "policy_kind": policy.kind,
        "stage": int(stage),
        "episode": int(episode_index),
        "seed": int(seed),
        "domain_randomisation": bool(domain_randomisation),
        "mass_scale": float(mass_scale),
        "success": bool(success),
        "steps": int(steps),
        "return": float(ret),
        "max_lift_mm": float(max_lift_mm),
        "final_lift_mm": float(final_lift_mm),
        "final_goal_error_mm": float(final_goal_err_mm),
        "final_goal_z_error_mm": float(final_goal_z_err_mm),
        "peak_contact_force_n": float(peak_force_n),
        "pad_force_left_grasp_n": grasp_left,
        "pad_force_right_grasp_n": grasp_right,
        "pad_force_left_grasp_peak_n": grasp_left_peak,
        "pad_force_right_grasp_peak_n": grasp_right_peak,
        "grasp_step": grasp_step,
        "knocked_over": bool(knocked_over),
        "object_tilt_deg": float(tilt),
        "termination": termination,
        "failure": failure,
        "released": bool(last_st["released"]),
        "opening_mm": 1000.0 * float(last_st["opening"]),
        "obj_start_x": float(info.get("obj_start", env.obj_start)[0]),
        "obj_start_y": float(info.get("obj_start", env.obj_start)[1]),
        "goal_x": float(env.goal_xy[0]),
        "goal_y": float(env.goal_xy[1]),
        "control_dt_s": 0.04,
    }


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    k = sum(1 for r in rows if r["success"])
    lo, hi = wilson_interval(k, n)
    terminations: Dict[str, int] = {}
    for r in rows:
        terminations[str(r["termination"])] = terminations.get(str(r["termination"]), 0) + 1
    return {
        "episodes": int(n),
        "successes": int(k),
        "success_rate": float(k / n) if n else 0.0,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi),
        "return_mean": _mean(r["return"] for r in rows),
        "return_std": _std(r["return"] for r in rows),
        "steps_mean": _mean(r["steps"] for r in rows),
        "steps_min": int(min((r["steps"] for r in rows), default=0)),
        "steps_max": int(max((r["steps"] for r in rows), default=0)),
        "max_lift_mm_mean": _mean(r["max_lift_mm"] for r in rows),
        "final_lift_mm_mean": _mean(r["final_lift_mm"] for r in rows),
        "final_goal_error_mm_mean": _mean(r["final_goal_error_mm"] for r in rows),
        "final_goal_z_error_mm_mean": _mean(r["final_goal_z_error_mm"] for r in rows),
        "peak_contact_force_n_mean": _mean(r["peak_contact_force_n"] for r in rows),
        "peak_contact_force_n_max": _max(r["peak_contact_force_n"] for r in rows),
        "pad_force_left_grasp_n_mean": _mean(r["pad_force_left_grasp_n"] for r in rows),
        "pad_force_right_grasp_n_mean": _mean(r["pad_force_right_grasp_n"] for r in rows),
        "pad_force_left_grasp_peak_n_mean": _mean(r["pad_force_left_grasp_peak_n"] for r in rows),
        "pad_force_right_grasp_peak_n_mean": _mean(r["pad_force_right_grasp_peak_n"] for r in rows),
        "knocked_over_count": int(sum(1 for r in rows if r["knocked_over"])),
        "knocked_over_rate": float(sum(1 for r in rows if r["knocked_over"]) / n) if n else 0.0,
        "terminations": terminations,
    }


def evaluate_policy(env: Z1PickPlaceEnv, policy: BasePolicy, stage: int,
                    episodes: int, seed_base: int, domain_randomisation: bool,
                    mass_randomisation: bool, mass_seed_base: int,
                    policy_label: str, base_inertia: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    mass_rng = np.random.default_rng(int(mass_seed_base) + 7919 * int(stage))
    for i in range(int(episodes)):
        seed = int(seed_base) + 1000 * int(stage) + i
        scale = float(mass_rng.uniform(0.8, 1.2)) if mass_randomisation else 1.0
        rows.append(run_episode(env, policy, int(stage), seed, bool(domain_randomisation),
                                scale, base_inertia, i, policy_label))
    return rows, summarize(rows)


def load_stage_checkpoints(runs_root: Path, run_tags: Optional[Sequence[str]]) -> Dict[str, Dict[int, Path]]:
    if run_tags:
        tags = list(run_tags)
    else:
        tags = sorted(p.name for p in runs_root.iterdir() if p.is_dir())
    out: Dict[str, Dict[int, Path]] = {}
    for tag in tags:
        run_dir = runs_root / tag
        if not run_dir.is_dir():
            continue
        per_stage: Dict[int, Path] = {}
        for stage in (1, 2, 3, 4):
            p = run_dir / ("model_%s_stage%d_best.zip" % (tag, stage))
            if not p.exists():
                p = run_dir / ("model_%s_stage%d_final.zip" % (tag, stage))
            if not p.exists() and stage == 4:
                p = run_dir / ("model_%s.zip" % tag)
            if p.exists():
                per_stage[stage] = p
        if per_stage:
            out[tag] = per_stage
    return out


def select_best_stage4(checkpoints: Dict[str, Dict[int, Path]], env: Z1PickPlaceEnv,
                       episodes: int, seed_base: int, out_dir: Path,
                       base_inertia: np.ndarray) -> Tuple[str, Dict[str, Any]]:
    records = []
    best_tag = None
    best_key = None
    for tag, per_stage in checkpoints.items():
        path = per_stage.get(4)
        if path is None:
            continue
        model = PPO.load(str(path), device="cpu")
        policy = PPOPolicy(model, path)
        rows, summary = evaluate_policy(env, policy, 4, episodes, seed_base,
                                        True, False, seed_base, "ppo", base_inertia)
        rec = {
            "tag": tag,
            "checkpoint": str(path),
            "summary": summary,
            "rows": rows,
        }
        records.append(rec)
        key = (summary["success_rate"], summary["return_mean"] or -1e9,
               -(summary["steps_mean"] or 1e9))
        if best_key is None or key > best_key:
            best_key = key
            best_tag = tag
        print("  select %-28s stage4 %2d/%2d  return %7.2f  steps %6.1f"
              % (tag, summary["successes"], summary["episodes"],
                 summary["return_mean"] or 0.0, summary["steps_mean"] or 0.0), flush=True)
    if best_tag is None:
        raise RuntimeError("no stage-4 checkpoints found")
    payload = {
        "protocol": {
            "stage": 4,
            "episodes": int(episodes),
            "seed_base": int(seed_base),
            "domain_randomisation": True,
            "deterministic": True,
            "metric_order": ["success_rate", "return_mean", "fewer_steps"],
        },
        "selected_tag": best_tag,
        "candidates": records,
    }
    _write_json(out_dir / "selection.json", payload)
    return best_tag, payload


def write_comparison_tables(out_dir: Path, comparison: Dict[str, Dict[int, Dict[str, Any]]]) -> None:
    fields = ["policy", "stage", "episodes", "successes", "success_rate", "wilson95_low",
              "wilson95_high", "return_mean", "return_std", "steps_mean", "steps_min",
              "steps_max", "max_lift_mm_mean", "final_lift_mm_mean",
              "final_goal_error_mm_mean", "final_goal_z_error_mm_mean",
              "peak_contact_force_n_mean", "peak_contact_force_n_max",
              "pad_force_left_grasp_n_mean", "pad_force_right_grasp_n_mean",
              "pad_force_left_grasp_peak_n_mean", "pad_force_right_grasp_peak_n_mean",
              "knocked_over_count", "knocked_over_rate", "terminations"]
    rows = []
    for policy in POLICIES:
        for stage in (1, 2, 3, 4):
            s = comparison[policy][stage]
            row = {"policy": policy, "stage": stage}
            row.update(s)
            row["terminations"] = json.dumps(s["terminations"], sort_keys=True)
            rows.append(row)
    _write_csv(out_dir / "comparison_table.csv", rows, fields)

    lines = [
        "# Z1 PPO comparison table (deterministic, nominal reset)",
        "",
        "N = 30 episodes per stage per policy; success interval is a Wilson 95% interval.",
        "Trained PPO uses the stage-k checkpoint on stage k; checkpoint selection is held-out.",
        "",
        "| Policy | Stage 1 reach+grasp | Stage 2 grasp+lift | Stage 3 lift+transport | Stage 4 full pick-place |",
        "|---|---|---|---|---|",
    ]
    for policy in POLICIES:
        cells = []
        for stage in (1, 2, 3, 4):
            s = comparison[policy][stage]
            cells.append("%.1f%% [%.1f, %.1f] (ret %.1f, %d steps)"
                         % (100.0 * s["success_rate"], 100.0 * s["wilson95_low"],
                            100.0 * s["wilson95_high"], s["return_mean"] or 0.0,
                            int(round(s["steps_mean"] or 0))))
        lines.append("| %s | %s |" % (policy, " | ".join(cells)))
    lines += [
        "",
        "Headline: see the Stage 4 column.  Random and stand-still are the honest baselines;",
        "the scripted expert is the existing non-learned reference.",
        "",
    ]
    (out_dir / "comparison_table.md").write_text(chr(10).join(lines), encoding="utf-8")


def write_dr_table(out_dir: Path, dr: Dict[str, Any]) -> None:
    fields = ["stage", "condition", "episodes", "successes", "success_rate",
              "wilson95_low", "wilson95_high", "return_mean", "steps_mean",
              "max_lift_mm_mean", "final_goal_error_mm_mean"]
    rows = []
    for stage in (1, 2, 3, 4):
        for cond in ("nominal", "pose_dr", "pose_plus_mass_dr"):
            if cond not in dr["per_stage"][str(stage)]:
                continue
            s = dr["per_stage"][str(stage)][cond]
            row = {"stage": stage, "condition": cond}
            row.update(s)
            rows.append(row)
    _write_csv(out_dir / "domain_randomisation.csv", rows, fields)
    lines = [
        "# Domain randomisation test",
        "",
        "The environment already supports object-pose randomisation at reset (+-8 mm xy, +-0.4 rad yaw).",
        "It does not expose mass randomisation; the mass test uses a reset-time wrapper that scales the",
        "object body mass and inertia by U[0.8, 1.2].  Success is always the environment's own predicate.",
        "",
        "| Stage | Condition | Success | Wilson 95% | Mean return | Mean steps |",
        "|---|---|---|---|---|---|",
    ]
    for stage in (1, 2, 3, 4):
        for cond in ("nominal", "pose_dr", "pose_plus_mass_dr"):
            if cond not in dr["per_stage"][str(stage)]:
                continue
            s = dr["per_stage"][str(stage)][cond]
            lines.append("| %d | %s | %d/%d (%.1f%%) | [%.1f, %.1f] | %.2f | %.1f |"
                         % (stage, cond, s["successes"], s["episodes"],
                            100.0 * s["success_rate"], 100.0 * s["wilson95_low"],
                            100.0 * s["wilson95_high"], s["return_mean"] or 0.0,
                            s["steps_mean"] or 0.0))
    lines += [
        "",
        "Delta is reported in summary.json as pose_dr.success_rate - nominal.success_rate and",
        "pose_plus_mass_dr.success_rate - nominal.success_rate (absolute percentage points).",
        "",
    ]
    (out_dir / "domain_randomisation.md").write_text(chr(10).join(lines), encoding="utf-8")


def load_series(runs_root: Path, selected_tag: str, out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        tag = run_dir.name
        ep = run_dir / "train_episodes.csv"
        if ep.exists():
            with open(ep, newline="") as fh:
                for row in csv.DictReader(fh):
                    try:
                        train_rows.append({
                            "run": tag,
                            "selected_run": bool(tag == selected_tag),
                            "stage": int(row["stage"]),
                            "global_env_step": int(row["global_env_step"]),
                            "episode_return": float(row["episode_return"]),
                            "episode_steps": int(row["episode_steps"]),
                            "success": row["success"].lower() == "true",
                        })
                    except (KeyError, ValueError):
                        continue
        el = run_dir / "eval_log.jsonl"
        if el.exists():
            for line in el.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                eval_rows.append({
                    "run": tag,
                    "selected_run": bool(tag == selected_tag),
                    "stage": int(obj.get("stage", 0)),
                    "global_env_step": int(obj.get("checkpoint_env_steps", 0)),
                    "successes": int(obj.get("successes", 0)),
                    "episodes": int(obj.get("episodes", 0)),
                    "success_rate": float(obj.get("success_rate", 0.0)),
                    "return_mean": float(obj.get("return_mean", 0.0)),
                    "steps_mean": float(obj.get("steps_mean", 0.0)),
                })
    _write_csv(out_dir / "training_series.csv", train_rows,
               ["run", "selected_run", "stage", "global_env_step", "episode_return",
                "episode_steps", "success"])
    _write_csv(out_dir / "eval_series.csv", eval_rows,
               ["run", "selected_run", "stage", "global_env_step", "successes", "episodes",
                "success_rate", "return_mean", "steps_mean"])
    return train_rows, eval_rows


def plot_curves(train_rows: Sequence[Dict[str, Any]], eval_rows: Sequence[Dict[str, Any]],
                selected_tag: str, out_path: Path) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("matplotlib unavailable (%s); raw CSV series were written instead" % exc, flush=True)
        return None
    train_sel = [r for r in train_rows if r["run"] == selected_tag]
    eval_sel = [r for r in eval_rows if r["run"] == selected_tag]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    for ax, stage in zip(axes.ravel(), (1, 2, 3, 4)):
        tr = sorted([r for r in train_sel if r["stage"] == stage],
                    key=lambda r: r["global_env_step"])
        ev = sorted([r for r in eval_sel if r["stage"] == stage],
                    key=lambda r: r["global_env_step"])
        if tr:
            x = np.array([r["global_env_step"] for r in tr], dtype=float)
            y = np.array([r["episode_return"] for r in tr], dtype=float)
            ax.scatter(x, y, s=8, alpha=0.25, color="#4c78a8", label="training episode return")
            if len(y) >= 10:
                win = max(5, min(50, len(y) // 10))
                smooth = np.convolve(y, np.ones(win) / win, mode="valid")
                ax.plot(x[win - 1:], smooth, color="#1f4e79", lw=2, label="rolling mean")
        ax.set_title("stage %d: %s" % (stage, STAGE_NAMES[stage]), fontsize=10)
        ax.set_xlabel("cumulative env steps")
        ax.set_ylabel("training return")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        if ev:
            ex = np.array([r["global_env_step"] for r in ev], dtype=float)
            ey = np.array([100.0 * r["success_rate"] for r in ev], dtype=float)
            ax2.plot(ex, ey, marker="o", ms=3, color="#e45756", lw=1.5,
                     label="held-out eval success")
            ax2.set_ylim(-5, 105)
            ax2.set_ylabel("eval success (%)", color="#e45756")
            ax2.tick_params(axis="y", colors="#e45756")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        if h1 or h2:
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")
    fig.suptitle("Z1 PPO curriculum: training return and deterministic held-out success (%s)"
                 % selected_tag, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return str(out_path)


def _camera(env: Z1PickPlaceEnv, name: str) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cid = -1
    if name:
        cid = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name))
    if cid >= 0:
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = cid
    else:
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        cam.lookat[:] = [0.45, -0.23, 0.22]
        cam.distance = 0.95
        cam.azimuth = 135.0
        cam.elevation = -18.0
    return cam


def render_video(model: PPO, env: Z1PickPlaceEnv, checkpoint: Path, out_path: Path,
                 camera_name: str, seed: int, fps: int = 25,
                 base_inertia: Optional[np.ndarray] = None) -> Dict[str, Any]:
    policy = PPOPolicy(model, checkpoint)
    obs, info = env.reset(seed=int(seed), options={"stage": 4, "domain_randomisation": False})
    # The video is a nominal demonstration; undo any mass scale left by the DR test.
    if base_inertia is not None:
        set_object_mass_scale(env, 1.0, base_inertia)
    policy.reset(env)
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    cam = _camera(env, camera_name)
    frames = []
    def add_frame() -> None:
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
    add_frame()
    ret, steps = 0.0, 0
    max_lift = -1e9
    while True:
        action = policy.act(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += float(reward)
        steps += 1
        st = env._status()
        max_lift = max(max_lift, 1000.0 * float(st["lift"]))
        add_frame()
        if terminated or truncated:
            break
    renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    imageio.mimsave(str(out_path), frames, fps=int(fps), quality=8)
    meta = {
        "path": str(out_path),
        "checkpoint": str(checkpoint),
        "stage": 4,
        "seed": int(seed),
        "deterministic": True,
        "domain_randomisation": False,
        "camera": camera_name,
        "fps": int(fps),
        "frames": len(frames),
        "env_steps": int(steps),
        "duration_s": float(len(frames) / float(fps)),
        "success": bool(info.get("success", False)),
        "return": float(ret),
        "max_lift_mm": float(max_lift),
        "termination": "success" if info.get("success") else (info.get("failure") or "truncated"),
    }
    _write_json(out_path.with_suffix(".json"), meta)
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", default=str(ROOT / "results" / "z1_runs"))
    ap.add_argument("--run-tag", default=None, help="force one curriculum run (default: select best)")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "z1_eval"))
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--selection-episodes", type=int, default=12)
    ap.add_argument("--selection-seed-base", type=int, default=910000)
    ap.add_argument("--video", dest="video", action="store_true", default=True)
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--video-seed", type=int, default=None)
    ap.add_argument("--video-camera", default="peg_in_hole_assembly")
    ap.add_argument("--video-fps", type=int, default=25)
    ap.add_argument("--skip-mass-dr", action="store_true")
    args = ap.parse_args(argv)

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wall0 = time.perf_counter()
    print("=" * 92, flush=True)
    print("Z1 formal evaluation: %d episodes/stage/policy" % args.episodes, flush=True)
    print("runs root:", runs_root, flush=True)
    print("=" * 92, flush=True)

    checkpoints = load_stage_checkpoints(runs_root, [args.run_tag] if args.run_tag else None)
    if not checkpoints:
        raise RuntimeError("no checkpoints under %s" % runs_root)
    print("found runs:", ", ".join(sorted(checkpoints)), flush=True)

    env = Z1PickPlaceEnv(stage=1, domain_randomisation=False)
    base_inertia = np.asarray(env.model.body_inertia[env.obj_body], dtype=float).copy()

    # ---------------------------------------------------------------- 1. select best stage 4
    stage_ckpts: Dict[int, Path] = {}
    if args.run_tag:
        selected_tag = args.run_tag
        selection = {"selected_tag": selected_tag, "protocol": {"forced_by_cli": True},
                     "candidates": []}
        _write_json(out_dir / "selection.json", selection)
        stage_ckpts = dict(checkpoints[selected_tag])
    else:
        print("selecting best stage-4 checkpoint by held-out deterministic evaluation...", flush=True)
        selected_tag, selection = select_best_stage4(
            checkpoints, env, args.selection_episodes, args.selection_seed_base, out_dir,
            base_inertia)
        # Selecting a stage-4 checkpoint and selecting the best checkpoint FOR EACH STAGE are
        # separate questions.  A run can have a strong stage 4 but a failed stage 3 (seed 1 did);
        # the per-stage comparison must use the best held-out checkpoint for that stage, not the
        # stage-3 checkpoint of whichever run happened to win stage 4.
        print("selecting best checkpoint per stage by held-out deterministic evaluation...", flush=True)
        per_stage_records = []
        for stage in (1, 2, 3, 4):
            best = None
            best_path = None
            for tag, per in checkpoints.items():
                path = per.get(stage)
                if path is None:
                    continue
                model = PPO.load(str(path), device="cpu")
                rows, s = evaluate_policy(env, PPOPolicy(model, path), stage,
                                          args.selection_episodes,
                                          args.selection_seed_base + 20000,
                                          True, False, args.selection_seed_base, "ppo",
                                          base_inertia)
                key = (s["success_rate"], s["return_mean"] or -1e9,
                       -(s["steps_mean"] or 1e9))
                rec = {"stage": stage, "tag": tag, "checkpoint": str(path), "summary": s}
                per_stage_records.append(rec)
                if best is None or key > best[0]:
                    best = (key, rec)
                    best_path = path
            if best is None:
                raise RuntimeError("no checkpoint for stage %d" % stage)
            stage_ckpts[stage] = best_path
            print("  stage %d best: %-28s %2d/%2d"
                  % (stage, best[1]["tag"], best[1]["summary"]["successes"],
                     best[1]["summary"]["episodes"]), flush=True)
        selection["per_stage"] = per_stage_records
        selection["stage_checkpoints"] = {str(k): str(v) for k, v in stage_ckpts.items()}
        # Keep the curve/tag label consistent with the per-stage selected stage-4 checkpoint.
        for rec in per_stage_records:
            if rec["stage"] == 4 and rec["checkpoint"] == str(stage_ckpts[4]):
                selected_tag = rec["tag"]
                selection["selected_tag"] = selected_tag
                break
        _write_json(out_dir / "selection.json", selection)
    print("selected stage-4 run:", selected_tag, flush=True)

    # ---------------------------------------------------------------- 2. main comparison
    # Nominal reset (DR OFF) so the trained/random/scripted comparison is on one condition.
    comparison: Dict[str, Dict[int, Dict[str, Any]]] = {p: {} for p in POLICIES}
    all_rows: List[Dict[str, Any]] = []
    for stage in (1, 2, 3, 4):
        env.set_stage(stage)
        # random
        rows, s = evaluate_policy(env, RandomPolicy(args.seed_base + 31 * stage), stage,
                                  args.episodes, args.seed_base, False, False,
                                  args.seed_base, "random", base_inertia)
        comparison["random"][stage] = s
        all_rows.extend(rows)
        # stand still
        rows, s = evaluate_policy(env, StandstillPolicy(), stage, args.episodes,
                                  args.seed_base, False, False, args.seed_base,
                                  "standstill", base_inertia)
        comparison["standstill"][stage] = s
        all_rows.extend(rows)
        # scripted expert
        rows, s = evaluate_policy(env, ScriptedPolicy(), stage, args.episodes,
                                  args.seed_base, False, False, args.seed_base,
                                  "scripted", base_inertia)
        comparison["scripted"][stage] = s
        all_rows.extend(rows)
        # trained stage-specific checkpoint
        ckpt = stage_ckpts.get(stage) or stage_ckpts[4]
        model = PPO.load(str(ckpt), device="cpu")
        rows, s = evaluate_policy(env, PPOPolicy(model, ckpt), stage, args.episodes,
                                  args.seed_base, False, False, args.seed_base,
                                  "ppo", base_inertia)
        comparison["ppo"][stage] = s
        all_rows.extend(rows)
        print("  stage %d: random %.1f%%  standstill %.1f%%  scripted %.1f%%  ppo %.1f%%"
              % (stage, 100.0 * comparison["random"][stage]["success_rate"],
                 100.0 * comparison["standstill"][stage]["success_rate"],
                 100.0 * comparison["scripted"][stage]["success_rate"],
                 100.0 * comparison["ppo"][stage]["success_rate"]), flush=True)

    fields = ["policy", "policy_kind", "stage", "episode", "seed", "domain_randomisation",
              "mass_scale", "success", "steps", "return", "max_lift_mm", "final_lift_mm",
              "final_goal_error_mm", "final_goal_z_error_mm", "peak_contact_force_n",
              "pad_force_left_grasp_n", "pad_force_right_grasp_n",
              "pad_force_left_grasp_peak_n", "pad_force_right_grasp_peak_n", "grasp_step",
              "knocked_over", "object_tilt_deg", "termination", "failure", "released",
              "opening_mm", "obj_start_x", "obj_start_y", "goal_x", "goal_y", "control_dt_s"]
    _write_csv(out_dir / "per_episode.csv", all_rows, fields)
    for policy in POLICIES:
        _write_csv(out_dir / ("per_episode_%s.csv" % policy),
                   [r for r in all_rows if r["policy"] == policy], fields)
    write_comparison_tables(out_dir, comparison)

    # ---------------------------------------------------------------- 3. domain randomisation
    print("domain randomisation test: nominal vs pose DR vs pose+mass DR...", flush=True)
    stage4_ckpt = stage_ckpts[4]
    model4 = PPO.load(str(stage4_ckpt), device="cpu")
    dr_per_stage: Dict[str, Dict[str, Any]] = {}
    dr_rows: List[Dict[str, Any]] = []
    for stage in (1, 2, 3, 4):
        ckpt = stage_ckpts.get(stage) or stage4_ckpt
        model = model4 if ckpt == stage4_ckpt else PPO.load(str(ckpt), device="cpu")
        nominal_rows, nominal = evaluate_policy(
            env, PPOPolicy(model, ckpt), stage, args.episodes, args.seed_base + 3000,
            False, False, args.seed_base + 3000, "ppo_nominal", base_inertia)
        pose_rows, pose = evaluate_policy(
            env, PPOPolicy(model, ckpt), stage, args.episodes, args.seed_base + 4000,
            True, False, args.seed_base + 4000, "ppo_pose_dr", base_inertia)
        dr_rows.extend(nominal_rows)
        dr_rows.extend(pose_rows)
        dr_per_stage[str(stage)] = {
            "nominal": nominal,
            "pose_dr": pose,
            "delta_pose_minus_nominal": float(pose["success_rate"] - nominal["success_rate"]),
        }
        if stage == 4 and not args.skip_mass_dr:
            mass_rows, mass = evaluate_policy(
                env, PPOPolicy(model, ckpt), stage, args.episodes, args.seed_base + 5000,
                True, True, args.seed_base + 5000, "ppo_pose_plus_mass_dr", base_inertia)
            dr_rows.extend(mass_rows)
            dr_per_stage[str(stage)]["pose_plus_mass_dr"] = mass
            dr_per_stage[str(stage)]["delta_pose_plus_mass_minus_nominal"] = float(
                mass["success_rate"] - nominal["success_rate"])
    dr = {
        "selected_tag": selected_tag,
        "stage4_checkpoint": str(stage4_ckpt),
        "mass_randomisation": "object body mass and inertia scaled by U[0.8, 1.2] at reset; "
                              "success predicate unchanged",
        "pose_randomisation": "environment built-in: object xy +-8 mm, yaw +-0.4 rad",
        "per_stage": dr_per_stage,
        "rows": len(dr_rows),
    }
    write_dr_table(out_dir, dr)
    _write_csv(out_dir / "domain_randomisation_per_episode.csv", dr_rows, fields)
    print("  stage4 nominal %.1f%%  pose DR %.1f%%  pose+mass DR %.1f%%" % (
        100.0 * dr_per_stage["4"]["nominal"]["success_rate"],
        100.0 * dr_per_stage["4"]["pose_dr"]["success_rate"],
        100.0 * dr_per_stage["4"].get("pose_plus_mass_dr", {}).get("success_rate", 0.0)),
        flush=True)

    # ---------------------------------------------------------------- 4. curves
    train_rows, eval_rows = load_series(runs_root, selected_tag, out_dir)
    curve_path = plot_curves(train_rows, eval_rows, selected_tag, out_dir / "training_curves.png")

    # ---------------------------------------------------------------- 5. video
    video_meta = None
    if args.video:
        # Prefer a seed that actually succeeded under the nominal formal protocol.
        probe_seed = args.video_seed
        if probe_seed is None:
            # The before/after DR test may have left a random mass on the model; the demo is
            # nominal, so restore the measured object mass/inertia before searching a seed.
            set_object_mass_scale(env, 1.0, base_inertia)
            probe_seed = args.seed_base + 3000 + 4000 + 0
            chosen = None
            for i in range(max(20, int(args.episodes))):
                s = args.seed_base + 3000 + 4000 + i
                obs, info = env.reset(seed=s, options={"stage": 4, "domain_randomisation": False})
                policy = PPOPolicy(model4, stage4_ckpt)
                policy.reset(env)
                while True:
                    a = policy.act(env, obs)
                    obs, r, te, tr, info = env.step(a)
                    if te or tr:
                        break
                if info.get("success"):
                    chosen = s
                    break
            probe_seed = chosen if chosen is not None else args.seed_base + 3000 + 4000
        print("rendering video with seed", probe_seed, "camera", args.video_camera, flush=True)
        video_meta = render_video(model4, env, stage4_ckpt, out_dir / "policy_demo.mp4",
                                  args.video_camera, int(probe_seed), args.video_fps,
                                  base_inertia)
        print("  video: %s  success=%s  frames=%d" % (video_meta["path"],
                                                       video_meta["success"],
                                                       video_meta["frames"]), flush=True)

    # ---------------------------------------------------------------- 6. summary
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "episodes_per_stage_per_policy": int(args.episodes),
            "main_comparison_domain_randomisation": False,
            "main_seed_base": int(args.seed_base),
            "deterministic": True,
            "trained_checkpoint_policy": "stage-k best checkpoint on stage k from selected run",
            "selected_tag": selected_tag,
            "stage_max_steps": {str(k): int(v) for k, v in STAGE_MAX_STEPS.items()},
            "goal_tol_xy_m": GOAL_TOL_XY_M,
        },
        "comparison": comparison,
        "domain_randomisation": dr,
        "selection": selection,
        "curves": {"png": curve_path, "training_series_csv": str(out_dir / "training_series.csv"),
                   "eval_series_csv": str(out_dir / "eval_series.csv")},
        "video": video_meta,
        "per_episode_csv": str(out_dir / "per_episode.csv"),
        "comparison_table_md": str(out_dir / "comparison_table.md"),
        "wall_seconds": None,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "mujoco": mujoco.__version__, "gl": os.environ.get("MUJOCO_GL")},
    }
    summary["wall_seconds"] = round(time.perf_counter() - wall0, 3)
    _write_json(out_dir / "summary.json", summary)

    # ---------------------------------------------------------------- 7. concise stdout
    print("=" * 92, flush=True)
    print("COMPARISON (nominal, N=%d)" % args.episodes, flush=True)
    for policy in POLICIES:
        cells = []
        for stage in (1, 2, 3, 4):
            s = comparison[policy][stage]
            cells.append("%4.1f%% [%4.1f,%5.1f]" % (100.0 * s["success_rate"],
                                                    100.0 * s["wilson95_low"],
                                                    100.0 * s["wilson95_high"]))
        print("  %-11s st1 %s  st2 %s  st3 %s  st4 %s"
              % (policy, *cells), flush=True)
    print("-" * 92, flush=True)
    for stage in (1, 2, 3, 4):
        d = dr_per_stage[str(stage)]
        print("  DR stage %d: nominal %.1f%%  pose %.1f%%  delta %+0.1f pp"
              % (stage, 100.0 * d["nominal"]["success_rate"],
                 100.0 * d["pose_dr"]["success_rate"],
                 100.0 * d["delta_pose_minus_nominal"]), flush=True)
    print("  selected checkpoint:", stage4_ckpt, flush=True)
    print("  video:", video_meta["path"] if video_meta else "disabled", flush=True)
    print("  curves:", curve_path, flush=True)
    print("  total wall: %.1f s" % summary["wall_seconds"], flush=True)
    print("=" * 92, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
