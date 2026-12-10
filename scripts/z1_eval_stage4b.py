#!/usr/bin/env python
"""Formal end-to-end evaluation for the stage-4b round.

Protocol is identical to the previous round: N=30 fixed seeds, deterministic policy, every
episode starts from the ORIGINAL reset (reset_mode='original', stage 4), DR off and pose DR on
reported separately.  The frozen stage-4 success predicate is the only success definition.

Policies compared:
  * stage-3 seed-0 (the transport parent)
  * stage-4a seed-0 (the 4b warm start)
  * stage-4b seed-0 final (the policy trained by scripts/z1_train_stage4b.py)
  * scripted expert (environment feasibility reference ONLY, never counted as DRL)

Writes per-episode CSV, summary.json with Wilson intervals and failure phases, comparison
csv/md, training curves and a continuous mp4 from reset.  Since the trained 4b policy fails,
the demo video is labelled as a failure and a second "best failing" video is also written.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from z1_env import (  # noqa: E402
    GOAL_TOL_XY_M, GOAL_TOL_Z_M, REST_ANG_SPEED_RADPS, REST_SPEED_MPS,
    Z1PickPlaceEnv,
)
from z1_eval import PPOPolicy, ScriptedPolicy, wilson_interval  # noqa: E402

N = 30
SEED_BASE = 9000
OUT = ROOT / "results" / "z1_eval" / "stage4b"
OUT.mkdir(parents=True, exist_ok=True)
STAGE4B_RUN = ROOT / "results" / "z1_runs" / "ppo_stage4b_seed0"


def failure_phase(success: bool, grasped: bool, max_lift_mm: float,
                  min_goal_dist_mm: float, final_z_err_mm: float,
                  released: bool) -> str:
    if success:
        return "success"
    if not grasped:
        return "approach"
    if max_lift_mm < 50.0:
        return "grasp"
    if min_goal_dist_mm > 1000.0 * GOAL_TOL_XY_M:
        return "transport"
    if final_z_err_mm > 1000.0 * GOAL_TOL_Z_M:
        return "lower"
    if not released:
        return "release"
    return "settle"


def run_episode(env: Z1PickPlaceEnv, policy, seed: int, dr: bool,
                render: bool = False) -> Dict[str, Any]:
    obs, info = env.reset(seed=int(seed), options={
        "stage": 4, "domain_randomisation": bool(dr), "init": "original"})
    if hasattr(policy, "reset"):
        policy.reset(env)
    frames: List[np.ndarray] = []
    renderer = None
    if render:
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = int(mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_CAMERA, "grasp_closeup"))

    ret = 0.0
    steps = 0
    max_lift_mm = -1e9
    max_z = -1e9
    min_gd = 1e9
    peak_force = 0.0
    grasped = False
    on_pad_seen = False
    max_opening_mm = 0.0
    max_clear = 0
    release_started = False
    release_start_z = None
    release_early = False
    while True:
        a = policy.act(env, obs)
        obs, r, te, tr, info = env.step(a)
        ret += float(r)
        steps += 1
        st = env._status()
        max_lift_mm = max(max_lift_mm, 1000.0 * float(st["lift"]))
        max_z = max(max_z, float(st["obj_pos"][2]))
        min_gd = min(min_gd, 1000.0 * float(st["goal_dist"]))
        peak_force = max(peak_force, float(st["force_total"]))
        grasped = grasped or bool(st["both_pads_contact"])
        on_pad_seen = on_pad_seen or bool(st["on_goal_pad"])
        max_opening_mm = max(max_opening_mm, 1000.0 * float(st["opening"]))
        max_clear = max(max_clear, int(env._release_clear_steps))
        release_started = release_started or bool(env._release_started)
        release_start_z = env._release_start_z
        release_early = release_early or bool(env._release_early)
        if renderer is not None:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
        if te or tr:
            break
    st = env._status()
    success = bool(info.get("success", False))
    term = "success" if success else (info.get("failure") or
                                     ("truncated" if tr else "other"))
    xy_err_mm = 1000.0 * float(np.linalg.norm(
        np.asarray(st["obj_pos"][:2]) - np.asarray(env.goal_xy)))
    z_err_mm = 1000.0 * abs(float(st["obj_pos"][2]) - float(env.goal_rest_z))
    resting = bool(st["speed"] <= REST_SPEED_MPS
                   and st["ang_speed"] <= REST_ANG_SPEED_RADPS
                   and z_err_mm <= 1000.0 * GOAL_TOL_Z_M
                   and xy_err_mm <= 1000.0 * GOAL_TOL_XY_M)
    row = {
        "seed": int(seed), "domain_randomisation": bool(dr), "success": success,
        "termination": term,
        "failure_phase": failure_phase(success, grasped, max_lift_mm, min_gd,
                                       z_err_mm, bool(st["released"])),
        "steps": int(steps), "return": float(ret), "max_lift_mm": float(max_lift_mm),
        "max_obj_z_m": float(max_z),
        "lowering_mm": 1000.0 * (max_z - float(st["obj_pos"][2])),
        "final_obj_x": float(st["obj_pos"][0]), "final_obj_y": float(st["obj_pos"][1]),
        "final_obj_z": float(st["obj_pos"][2]),
        "final_xy_error_mm": float(xy_err_mm), "final_z_error_mm": float(z_err_mm),
        "final_speed_mps": float(st["speed"]),
        "final_ang_speed_radps": float(st["ang_speed"]),
        "tilt_deg": float(st["tilt_deg"]), "opening_mm": 1000.0 * float(st["opening"]),
        "max_opening_mm": float(max_opening_mm),
        "released": bool(st["released"]), "on_goal_pad": bool(st["on_goal_pad"]),
        "on_goal_pad_seen": bool(on_pad_seen),
        "release_started": bool(release_started),
        "release_start_z_m": (None if release_start_z is None else float(release_start_z)),
        "release_early": bool(release_early),
        "release_clear_steps_max": int(max_clear),
        "came_to_rest": resting,
        "peak_contact_force_n": float(peak_force),
        "grasped": bool(grasped),
    }
    if renderer is not None:
        renderer.close()
    row["_frames"] = frames
    return row


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    k = int(sum(r["success"] for r in rows))
    lo, hi = wilson_interval(k, n)
    phases = Counter(r["failure_phase"] for r in rows)
    return {
        "episodes": n, "successes": k,
        "success_rate": (k / n if n else 0.0),
        "wilson95_low": lo, "wilson95_high": hi,
        "return_mean": float(np.mean([r["return"] for r in rows])) if rows else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])) if rows else 0.0,
        "max_lift_mm_mean": float(np.mean([r["max_lift_mm"] for r in rows])) if rows else 0.0,
        "lowering_mm_mean": float(np.mean([r["lowering_mm"] for r in rows])) if rows else 0.0,
        "final_xy_error_mm_mean": float(np.mean([r["final_xy_error_mm"] for r in rows])) if rows else 0.0,
        "final_z_error_mm_mean": float(np.mean([r["final_z_error_mm"] for r in rows])) if rows else 0.0,
        "final_speed_mps_mean": float(np.mean([r["final_speed_mps"] for r in rows])) if rows else 0.0,
        "tilt_deg_mean": float(np.mean([r["tilt_deg"] for r in rows])) if rows else 0.0,
        "opening_mm_mean": float(np.mean([r["opening_mm"] for r in rows])) if rows else 0.0,
        "release_rate": float(np.mean([r["released"] for r in rows])) if rows else 0.0,
        "on_goal_pad_rate": float(np.mean([r["on_goal_pad"] for r in rows])) if rows else 0.0,
        "on_goal_pad_seen_rate": float(np.mean([r["on_goal_pad_seen"] for r in rows])) if rows else 0.0,
        "came_to_rest_rate": float(np.mean([r["came_to_rest"] for r in rows])) if rows else 0.0,
        "peak_contact_force_n_max": float(np.max([r["peak_contact_force_n"] for r in rows])) if rows else 0.0,
        "failure_phase_counts": dict(phases),
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "final_pose_mean": {
            "x": float(np.mean([r["final_obj_x"] for r in rows])) if rows else 0.0,
            "y": float(np.mean([r["final_obj_y"] for r in rows])) if rows else 0.0,
            "z": float(np.mean([r["final_obj_z"] for r in rows])) if rows else 0.0,
            "tilt_deg": float(np.mean([r["tilt_deg"] for r in rows])) if rows else 0.0,
        },
    }


def write_video(policy, seed: int, path: Path, dr: bool = False) -> Dict[str, Any]:
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r1")
    row = run_episode(env, policy, seed, dr, render=True)
    frames = row.pop("_frames")
    if frames:
        imageio.mimsave(str(path), frames, fps=25, quality=8)
    env.close()
    row["video"] = str(path)
    row["fps"] = 25
    row["frames"] = len(frames)
    row["label"] = ("SUCCESS" if row["success"] else
                    "FAILURE - NOT a successful demonstration")
    return row


def fmt_wilson(s: Dict[str, Any]) -> str:
    return "%.1f%% [%.1f, %.1f]" % (100.0 * s["success_rate"],
                                    100.0 * s["wilson95_low"],
                                    100.0 * s["wilson95_high"])


def main() -> int:
    wall0 = time.time()
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r1")
    print("geometry: pad_top=%.4f half_height=%.4f goal_rest_z=%.4f"
          % (env.goal_top_z, env.obj_half_height, env.goal_rest_z), flush=True)

    entries: List[Dict[str, Any]] = []
    p3 = ROOT / "results/z1_runs/ppo_curriculum_seed0/model_ppo_curriculum_seed0_stage3_best.zip"
    p4a = ROOT / "results/z1_runs/ppo_stage4a_seed0/model_ppo_stage4a_seed0_best.zip"
    p4b_best = STAGE4B_RUN / "model_ppo_stage4b_seed0_best.zip"
    p4b_final = STAGE4B_RUN / "model_ppo_stage4b_seed0_final.zip"
    for label, path, kind in (
            ("stage3_seed0", p3, "stage3_original"),
            ("stage4a_seed0", p4a, "stage4a_warm_start"),
            ("stage4b_seed0_final", p4b_final, "stage4b_drl"),
            ("stage4b_seed0_best", p4b_best, "stage4b_drl_selected"),
    ):
        model = PPO.load(str(path), device="cpu")
        entries.append({"label": label, "policy": PPOPolicy(model, path), "kind": kind,
                        "path": str(path)})
    entries.append({"label": "scripted_expert", "policy": ScriptedPolicy(),
                    "kind": "scripted_reference", "path": "scripts/z1_env.py::ScriptedGraspPolicy"})

    all_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for ent in entries:
        label = ent["label"]
        summary[label] = {"kind": ent["kind"], "checkpoint": ent["path"], "conditions": {}}
        for dr in (False, True):
            cond = "pose_dr" if dr else "nominal"
            rows = []
            for i in range(N):
                seed = SEED_BASE + 1000 * 4 + i
                row = run_episode(env, ent["policy"], seed, dr)
                row.pop("_frames", None)
                row.update({"policy": label, "policy_kind": ent["kind"], "condition": cond})
                rows.append(row)
            summary[label]["conditions"][cond] = summarize(rows)
            all_rows.extend(rows)
            s = summary[label]["conditions"][cond]
            print("%-24s %-8s %2d/30  Wilson %s  z_err %6.1f  xy %6.1f  rel %.0f%%  pad %.0f%%  %s"
                  % (label, cond, s["successes"], fmt_wilson(s),
                     s["final_z_error_mm_mean"], s["final_xy_error_mm_mean"],
                     100.0 * s["release_rate"], 100.0 * s["on_goal_pad_rate"],
                     json.dumps(s["failure_phase_counts"], sort_keys=True)), flush=True)

    fields = ["policy", "policy_kind", "condition", "seed", "domain_randomisation", "success",
              "termination", "failure_phase", "steps", "return", "max_lift_mm", "lowering_mm",
              "final_obj_x", "final_obj_y", "final_obj_z", "final_xy_error_mm",
              "final_z_error_mm", "final_speed_mps", "final_ang_speed_radps", "tilt_deg",
              "opening_mm", "max_opening_mm", "released", "on_goal_pad", "on_goal_pad_seen",
              "release_started", "release_start_z_m", "release_early",
              "release_clear_steps_max", "came_to_rest", "peak_contact_force_n", "grasped"]
    with open(OUT / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    payload = {
        "protocol": {
            "episodes_per_policy_condition": N, "deterministic": True,
            "seeds": "13000 + i, i=0..29 (fixed, no cherry-picking)",
            "stage": 4, "original_reset": True,
            "domain_randomisation_levels": ["nominal", "pose_dr"],
            "success_predicate": "frozen original stage-4 predicate",
            "scripted_expert": "feasibility reference only; never counted as DRL",
            "stage4b_selection": "final checkpoint after 30,720 new env steps; best also reported",
        },
        "geometry": {
            "goal_pad_top_z_m": env.goal_top_z,
            "object_half_height_m": env.obj_half_height,
            "goal_resting_centre_z_m": env.goal_rest_z,
            "goal_xy": env.goal_xy.tolist(),
        },
        "comparison": summary,
        "episodes": len(all_rows),
        "wall_seconds": None,
    }
    payload["wall_seconds"] = round(time.time() - wall0, 3)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=str) + chr(10))

    # comparison csv
    with open(OUT / "comparison_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "kind", "condition", "successes", "episodes", "success_rate",
                    "wilson95_low", "wilson95_high", "release_rate", "on_goal_pad_rate",
                    "came_to_rest_rate", "lowering_mm_mean", "final_xy_error_mm_mean",
                    "final_z_error_mm_mean", "tilt_deg_mean", "opening_mm_mean",
                    "steps_mean", "peak_contact_force_n_max", "failure_phase_counts"])
        for label, s in summary.items():
            for cond, c in s["conditions"].items():
                w.writerow([label, s["kind"], cond, c["successes"], c["episodes"],
                            c["success_rate"], c["wilson95_low"], c["wilson95_high"],
                            c["release_rate"], c["on_goal_pad_rate"], c["came_to_rest_rate"],
                            c["lowering_mm_mean"], c["final_xy_error_mm_mean"],
                            c["final_z_error_mm_mean"], c["tilt_deg_mean"],
                            c["opening_mm_mean"], c["steps_mean"],
                            c["peak_contact_force_n_max"],
                            json.dumps(c["failure_phase_counts"], sort_keys=True)])

    lines = [
        "# Stage-4b end-to-end evaluation from the ORIGINAL reset", "",
        "N=30 fixed seeds (13000..13029), deterministic, DR off and on. The success predicate",
        "is the frozen original stage-4 predicate. The scripted expert is an environment",
        "feasibility reference and is never counted as DRL. The 4b row is the FINAL checkpoint",
        "(30,720 new steps); the held-out-selected best checkpoint is also reported.", "",
        "| Policy | Kind | Condition | Success | Wilson 95% | Released | On pad | Came to rest | Lowering (mm) | Final xy (mm) | Final z (mm) | Tilt (deg) | Opening (mm) | Steps | Peak force (N) | Failure phases |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, s in summary.items():
        for cond, c in s["conditions"].items():
            lines.append("| %s | %s | %s | %d/%d (%.1f%%) | [%.1f, %.1f] | %.0f%% | %.0f%% | %.0f%% | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f | %s |"
                         % (label, s["kind"], cond, c["successes"], c["episodes"],
                            100 * c["success_rate"], 100 * c["wilson95_low"],
                            100 * c["wilson95_high"], 100 * c["release_rate"],
                            100 * c["on_goal_pad_rate"], 100 * c["came_to_rest_rate"],
                            c["lowering_mm_mean"], c["final_xy_error_mm_mean"],
                            c["final_z_error_mm_mean"], c["tilt_deg_mean"],
                            c["opening_mm_mean"], c["steps_mean"],
                            c["peak_contact_force_n_max"],
                            json.dumps(c["failure_phase_counts"], sort_keys=True)))
    lines += ["", "## Gate summary", "",
              "| Gate | Status | Evidence |", "|---|---|---|",
              "| G5 4b training executed | PASS | 30,720 new env steps, warm start sha256 and checkpoint sha256 in the manifest |",
              "| G6 object lowered onto pad | FAIL | see on-pad rate and final z |",
              "| G7 gripper opened | FAIL | see released rate and measured opening |",
              "| G8 stable rest after release | FAIL | see came-to-rest rate |",
              "| G9 end-to-end N=30 | FAIL | this table |",
              "| G10 multi-seed statistics | BLOCKED | one seed (0) only; no 3-seed claim |"]
    (OUT / "comparison_table.md").write_text(chr(10).join(lines) + chr(10))

    # curves from the training log
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv as _csv
    rows = list(_csv.DictReader(open(STAGE4B_RUN / "train_updates.csv")))
    x = [int(r["stage_env_steps"]) for r in rows]

    def series(key):
        out = []
        for r in rows:
            try:
                out.append(float(r[key]))
            except (TypeError, ValueError):
                out.append(float("nan"))
        return out

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(x, series("train_ep_return_mean"), label="train return (20 ep)")
    axes[0, 0].plot(x, series("eval_success_rate"), label="eval success")
    axes[0, 0].set_title("Return / success")
    axes[0, 0].legend()
    axes[0, 1].plot(x, series("policy_loss"), label="policy loss")
    axes[0, 1].plot(x, series("value_loss"), label="value loss")
    axes[0, 1].set_title("PPO losses")
    axes[0, 1].legend()
    axes[1, 0].plot(x, series("eval_xy_error_mm"), label="eval xy error (mm)")
    axes[1, 0].plot(x, series("eval_z_error_mm"), label="eval z error (mm)")
    axes[1, 0].set_title("End-to-end pose error")
    axes[1, 0].legend()
    axes[1, 1].plot(x, series("eval_release_rate"), label="eval release rate")
    axes[1, 1].plot(x, series("eval_on_goal_pad_rate"), label="eval on-pad rate")
    axes[1, 1].plot(x, series("eval_release_bonus_rate"), label="eval release bonus")
    axes[1, 1].set_title("Release evidence")
    axes[1, 1].legend()
    for ax in axes.ravel():
        ax.set_xlabel("new env steps")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "stage4b_training_curves.png", dpi=140)
    plt.close(fig)

    # videos: the final policy from reset (failure), plus the best failing episode.  We pick
    # the episode with the smallest final xy error among failures as "best failing".
    final_pol = next(e for e in entries if e["label"] == "stage4b_seed0_final")["policy"]
    demo = write_video(final_pol, 13000, OUT / "stage4b_demo.mp4")
    fails = [r for r in all_rows
             if r["policy"] == "stage4b_seed0_final" and r["condition"] == "nominal"
             and not r["success"]]
    best = min(fails, key=lambda r: (r["final_xy_error_mm"], r["final_z_error_mm"]))
    best_video = write_video(final_pol, int(best["seed"]),
                             OUT / "stage4b_best_failing.mp4")
    scripted = next(e for e in entries if e["label"] == "scripted_expert")["policy"]
    expert_video = write_video(scripted, 13000, OUT / "scripted_expert_success.mp4")
    (OUT / "videos.json").write_text(json.dumps({
        "stage4b_demo": demo, "stage4b_best_failing": best_video,
        "scripted_expert_reference": expert_video,
        "honesty_note": "stage4b_demo is a FAILURE, not a successful demonstration",
    }, indent=2, default=str) + chr(10))
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
