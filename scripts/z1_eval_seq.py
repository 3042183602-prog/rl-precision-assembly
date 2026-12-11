#!/usr/bin/env python
"""Formal evaluation for M2.6c: the full pick-and-place from the ORIGINAL reset.

Protocol
--------
* N = 30 episodes per policy and condition, deterministic actions (policy mean).
* Primary condition: object-pose domain randomisation ON, so the 30 episodes have 30 DIFFERENT
  initial states (the M2.6b report showed that with DR off every "episode" is the same rollout,
  which makes a Wilson interval meaningless).
* Secondary condition: nominal (DR off), reported separately as the deterministic baseline.
* Every episode starts from the ORIGINAL reset (init="original"), i.e. the object on the
  pedestal, the arm parked, no curriculum state, no phase hint.  The phase-conditioned policy
  only ever sees the phase that the env derives from measured physics.
* Success is the FROZEN stage-4 predicate (released + at goal xy + at rest height, held for
  HOLD_STEPS).  Nothing in this file changes it.
* The scripted expert is reported as an environment-feasibility reference and is never counted
  as a DRL result.

Outputs: per_episode.csv, summary.json (Wilson intervals), comparison_table.md/.csv, and
continuous 25 fps videos from the reset for the requested checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from z1_env import (  # noqa: E402
    GOAL_TOL_XY_M, GOAL_TOL_Z_M, OBS_DIM_SEQ, Z1PickPlaceEnv,
)
from z1_ppo_seq import PPOSeq  # noqa: E402

RUNS = ROOT / "results" / "z1_runs"
OUT_DEFAULT = ROOT / "results" / "z1_eval" / "seq"
PHASES = ("transport", "align_xy", "lower", "release")


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def failure_phase(row: Dict[str, Any]) -> str:
    if row["success"]:
        return "success"
    if not row["grasped"]:
        return "approach_grasp"
    if row["max_lift_mm"] < 50.0:
        return "lift"
    if row["min_goal_mm"] > 1000.0 * GOAL_TOL_XY_M:
        return "align_xy"
    if not row["on_goal_pad_seen"]:
        return "lower"
    if not row["released"]:
        return "release_open"
    if row["z_error_mm"] > 1000.0 * GOAL_TOL_Z_M:
        return "place_height"
    return "settle"


def run_episode(env: Z1PickPlaceEnv, model, seed: int, dr: bool,
                render: bool = False) -> Dict[str, Any]:
    obs, info = env.reset(seed=int(seed), options={
        "stage": 4, "init": "original", "domain_randomisation": bool(dr)})
    frames: List[np.ndarray] = []
    renderer = None
    cam = None
    if render:
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA,
                                               "grasp_closeup"))
    ret, steps = 0.0, 0
    max_lift, min_goal, opening_max = -1e9, 1e9, 0.0
    grasped = on_pad_seen = released_seen = False
    phase_visits = [0, 0, 0, 0]
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, term, trunc, info = env.step(action)
        ret += float(rew)
        steps += 1
        max_lift = max(max_lift, 1000.0 * float(info["lift_m"]))
        min_goal = min(min_goal, 1000.0 * float(info["goal_dist_m"]))
        opening_max = max(opening_max, 1000.0 * float(info["opening_m"]))
        grasped = grasped or bool(info["both_pads_contact"])
        on_pad_seen = on_pad_seen or bool(info["on_goal_pad"])
        released_seen = released_seen or bool(info["released"])
        phase_visits[int(info["phase"])] += 1
        if renderer is not None:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
        if term or trunc:
            break
    st = env._status()
    row = {
        "policy": "", "condition": ("pose_dr" if dr else "nominal"), "seed": int(seed),
        "success": bool(info.get("success")), "failure": info.get("failure"),
        "steps": int(steps), "return": float(ret),
        "max_lift_mm": float(max_lift), "min_goal_mm": float(min_goal),
        "final_goal_mm": 1000.0 * float(info["goal_dist_m"]),
        "final_obj_z": float(info["obj_pos"][2]),
        "z_error_mm": 1000.0 * abs(float(info["obj_pos"][2]) - env.goal_rest_z),
        "tilt_deg": float(info["object_tilt_deg"]),
        "opening_mm": 1000.0 * float(info["opening_m"]),
        "opening_max_mm": float(opening_max),
        "released": bool(info["released"]), "released_seen": bool(released_seen),
        "on_goal_pad": bool(info["on_goal_pad"]), "on_goal_pad_seen": bool(on_pad_seen),
        "grasped": bool(grasped),
        "peak_contact_force_n": float(st["force_total"]),
        "phase_final": int(info["phase"]),
        "phase_final_name": info["phase_name"],
        "phase_visits": "/".join(str(v) for v in phase_visits),
        "terminal_conditions": json.dumps(info.get("terminal_conditions")),
        "video": None, "label": None,
    }
    row["failure_phase"] = failure_phase(row)
    if renderer is not None:
        renderer.close()
    row["_frames"] = frames
    return row


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    k = int(sum(r["success"] for r in rows))
    lo, hi = wilson_interval(k, n)
    def m(key: str) -> float:
        return float(np.mean([float(r[key]) for r in rows])) if rows else 0.0
    return {
        "episodes": n, "successes": k, "success_rate": (k / n if n else 0.0),
        "wilson95": [lo, hi],
        "release_rate": float(np.mean([r["released"] for r in rows])) if rows else 0.0,
        "on_pad_rate": float(np.mean([r["on_goal_pad_seen"] for r in rows])) if rows else 0.0,
        "grasp_rate": float(np.mean([r["grasped"] for r in rows])) if rows else 0.0,
        "steps_mean": m("steps"), "return_mean": m("return"),
        "max_lift_mm_mean": m("max_lift_mm"), "min_goal_mm_mean": m("min_goal_mm"),
        "final_goal_mm_mean": m("final_goal_mm"), "z_error_mm_mean": m("z_error_mm"),
        "tilt_deg_mean": m("tilt_deg"), "opening_mm_mean": m("opening_mm"),
        "opening_max_mm_mean": m("opening_max_mm"),
        "peak_contact_force_n_max": max([float(r["peak_contact_force_n"]) for r in rows]) if rows else 0.0,
        "failure_phase_counts": dict(Counter(r["failure_phase"] for r in rows)),
        "terminations": dict(Counter((r["failure"] or ("success" if r["success"] else "truncated"))
                                     for r in rows)),
    }


def write_video(frames: Sequence[np.ndarray], path: Path, fps: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8,
                           macro_block_size=None)
    for f in frames:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()


def load_any(path: Path):
    """Load a 42-D stock PPO, a 46-D PPOSeq, or a 46-D PPOSeq with the phase-gripper policy."""
    from z1_ppo_seq import PhaseGripperPolicy
    try:
        return PPOSeq.load(str(path), device="cpu", custom_objects={"kl_coef": 0.0}), True
    except Exception:
        pass
    try:
        return PPOSeq.load(str(path), device="cpu",
                           custom_objects={"kl_coef": 0.0,
                                           "policy_class": PhaseGripperPolicy}), True
    except Exception:
        return PPO.load(str(path), device="cpu"), False


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=13000)
    ap.add_argument("--video-seeds", default="13000")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    policies = []
    stage3 = RUNS / "ppo_curriculum_seed0" / "model_ppo_curriculum_seed0_stage3_best.zip"
    init46 = RUNS / "ppo_seq_seed0" / "init_policy_46.zip"
    final46 = RUNS / "ppo_seq_seed0" / "model_ppo_seq_seed0_final.zip"
    best46 = RUNS / "ppo_seq_seed0" / "model_ppo_seq_seed0_best.zip"
    corr_final = (RUNS / "ppo_seq_seed0_correction"
                  / "model_ppo_seq_seed0_correction_S5_correction_u030.zip")
    m26e_best = (RUNS / "ppo_seq_m26e"
                 / "model_ppo_seq_m26e_E1_lowering_u020.zip")
    m26e_final = (RUNS / "ppo_seq_m26e" / "model_ppo_seq_m26e_final.zip")
    for label, path, kind in (
            ("stage3_seed0_42d", stage3, "baseline_stage3"),
            ("seq_correction_46d", corr_final, "phase_conditioned_drl_corrected"),
            ("seq_m26e_best_46d", m26e_best, "phase_conditioned_drl_m26e"),
            ("seq_m26e_final_46d", m26e_final, "phase_conditioned_drl_m26e")):
        if Path(path).exists():
            policies.append((label, Path(path), kind))
    if not policies:
        raise SystemExit("no checkpoints found")
    print("[policies] %s" % [p[0] for p in policies])

    env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r3-seq",
                         phase_conditioning=True)
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for label, path, kind in policies:
        model, _ = load_any(path)
        # the policy's OWN observation dimension decides the env: a 42-D stage-3 checkpoint must
        # be evaluated in the 42-D env, a 46-D sequential checkpoint in the phase-conditioned one
        model_obs_dim = int(np.prod(model.observation_space.shape))
        want_seq = model_obs_dim == OBS_DIM_SEQ
        if env.observation_space.shape[0] != (OBS_DIM_SEQ if want_seq else 42):
            env.close()
            env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r3-seq",
                                 phase_conditioning=bool(want_seq))
        print("[%s] obs_dim=%d phase_conditioned=%s" % (label, model_obs_dim, want_seq))
        summary[label] = {"kind": kind, "checkpoint": str(path), "conditions": {}}
        for dr in (False, True):
            cond = "pose_dr" if dr else "nominal"
            sub = []
            for i in range(int(args.episodes)):
                row = run_episode(env, model, int(args.seed_base) + i, dr)
                row["policy"] = label
                sub.append(row)
            for r in sub:
                rows.append({k: v for k, v in r.items() if not k.startswith("_")})
            summary[label]["conditions"][cond] = summarize(sub)
            s = summary[label]["conditions"][cond]
            print("[%s/%s] %d/%d  wilson %.1f-%.1f  release %.0f%%  on-pad %.0f%%  xy %.1f mm"
                  % (label, cond, s["successes"], s["episodes"], 100 * s["wilson95"][0],
                     100 * s["wilson95"][1], 100 * s["release_rate"], 100 * s["on_pad_rate"],
                     s["final_goal_mm_mean"]))
        env.close()
        env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r3-seq",
                             phase_conditioning=True)

    # ---- videos: the final trained policy, continuous from the reset, labelled honestly
    videos: Dict[str, Any] = {}
    for label, path, kind in policies:
        if not kind.startswith("phase_conditioned_drl"):
            continue
        model, _ = load_any(path)
        if int(np.prod(model.observation_space.shape)) != OBS_DIM_SEQ:
            continue
        best_row, best_frames = None, None
        fallback_row, fallback_frames = None, None
        for seed in [int(s) for s in args.video_seeds.split(",") if s.strip()]:
            row = run_episode(env, model, seed, False, render=True)
            frames = row.pop("_frames")
            if row["success"] and best_row is None:
                best_row, best_frames = row, frames
            if fallback_row is None or (not row["success"]
                                        and row["min_goal_mm"] < fallback_row["min_goal_mm"]):
                fallback_row, fallback_frames = row, frames
        if best_row is not None:
            p = out / ("%s_success_seed%d.mp4" % (label, best_row["seed"]))
            write_video(best_frames, p)
            best_row["video"] = str(p)
            best_row["label"] = "SUCCESS - full pick-and-place from the original reset"
            videos[p.name] = best_row
        if fallback_row is not None:
            p = out / ("%s_failure_seed%d.mp4" % (label, fallback_row["seed"]))
            write_video(fallback_frames, p)
            fallback_row["video"] = str(p)
            fallback_row["label"] = "FAILURE - not a successful demonstration"
            videos[p.name] = fallback_row
    env.close()
    (out / "videos.json").write_text(json.dumps(videos, indent=1, default=str))

    key_order = ["policy", "condition", "seed", "success", "failure", "failure_phase", "steps",
                 "return", "max_lift_mm", "min_goal_mm", "final_goal_mm", "final_obj_z",
                 "z_error_mm", "tilt_deg", "opening_mm", "opening_max_mm", "released",
                 "released_seen", "on_goal_pad", "on_goal_pad_seen", "grasped",
                 "peak_contact_force_n", "phase_final", "phase_final_name", "phase_visits",
                 "terminal_conditions"]
    with (out / "per_episode.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=key_order)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in key_order})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    lines = ["# M2.6c formal evaluation (N=%d, original reset)" % args.episodes, ""]
    for cond in ("pose_dr", "nominal"):
        lines += ["## Condition: %s" % cond, "",
                  "| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error "
                  "| Tilt | Opening | Steps | Failure phases |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, _, _ in policies:
            s = summary[label]["conditions"][cond]
            lines.append("| %s | %d/%d (%.0f%%) | [%.1f, %.1f] | %.0f%% | %.0f%% | %.1f mm | "
                         "%.1f mm | %.1f mm | %.1f deg | %.1f mm | %.1f | %s |"
                         % (label, s["successes"], s["episodes"], 100 * s["success_rate"],
                            100 * s["wilson95"][0], 100 * s["wilson95"][1],
                            100 * s["release_rate"], 100 * s["on_pad_rate"],
                            s["max_lift_mm_mean"], s["final_goal_mm_mean"], s["z_error_mm_mean"],
                            s["tilt_deg_mean"], s["opening_mm_mean"], s["steps_mean"],
                            ", ".join("%s %d" % (k, v) for k, v in
                                      sorted(s["failure_phase_counts"].items()))))
        lines.append("")
    (out / "comparison_table.md").write_text("\n".join(lines) + "\n")
    print("[done] wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
