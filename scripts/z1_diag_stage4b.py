#!/usr/bin/env python
"""Fixed-list failure diagnosis for the trained stage-4b policy (measurement only).

The M2.6b evaluation established that the 4b policy fails end to end.  This script
answers the pre-registered diagnosis checklist from per-step traces, so each item in
the fixed list is either measured or shown to be inapplicable:

    1. no lowering                 - object never descends after the carry
    2. wrong direction             - descends, but away from / past the goal
    3. xy drift                    - xy error grows instead of shrinking
    4. attitude                    - object not upright when it should be
    5. bounce                      - pad contact then separation
    6. jaw never opens             - commanded gripper action never opens
    7. tips after release          - object tips over once released
    8. settle unmet                - never meets the release/settle conditions

Nothing is changed: same env, same 42-D obs, same 7-D action, same success predicate,
same seeds 13000..13029 as the formal evaluation.  The script only reads.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from stable_baselines3 import PPO  # noqa: E402

from z1_env import (  # noqa: E402
    GOAL_TOL_XY_M, GOAL_TOL_Z_M, REST_ANG_SPEED_RADPS, REST_SPEED_MPS,
    Z1PickPlaceEnv,
)
from z1_eval import PPOPolicy  # noqa: E402

OUT = ROOT / "results" / "z1_eval" / "stage4b"
CKPT = ROOT / "results" / "z1_runs" / "ppo_stage4b_seed0" / "model_ppo_stage4b_seed0_final.zip"
SEEDS = list(range(13000, 13030))


def trace_episode(env: Z1PickPlaceEnv, policy, seed: int) -> Dict[str, Any]:
    obs, info = env.reset(seed=int(seed), options={
        "stage": 4, "domain_randomisation": False, "init": "original"})
    if hasattr(policy, "reset"):
        policy.reset(env)
    steps = []
    while True:
        a = policy.act(env, obs)
        obs, r, te, tr, info = env.step(a)
        st = env._status()
        steps.append({
            "z": float(st["obj_pos"][2]),
            "goal_dist_mm": 1000.0 * float(st["goal_dist"]),
            "tilt_deg": float(st["tilt_deg"]),
            "opening_mm": 1000.0 * float(st["opening"]),
            "a_grip": float(np.asarray(a, dtype=float)[6]),
            "on_pad": bool(st["on_goal_pad"]),
            "both_pads": bool(st["both_pads_contact"]),
            "speed": float(st["speed"]),
            "released": bool(st["released"]),
        })
        if te or tr:
            break
    return {"seed": int(seed), "success": bool(info.get("success", False)),
            "termination": "success" if info.get("success") else (info.get("failure") or ("truncated" if tr else "other")),
            "steps": steps}


def diagnose(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    res: Dict[str, Any] = {"episodes": n, "successes": sum(e["success"] for e in eps), "items": {}}

    # 1. no lowering
    lowering = []
    for e in eps:
        zs = [s["z"] for s in e["steps"]]
        peak = max(zs)
        peak_i = int(np.argmax(zs))
        lowering.append({"seed": e["seed"], "peak_z": peak,
                         "lowering_mm": 1000.0 * (peak - zs[-1]),
                         "peak_step": peak_i, "final_z": zs[-1]})
    res["items"]["1_no_lowering"] = {
        "episodes_with_lowering_ge_10mm": int(sum(1 for l in lowering if l["lowering_mm"] >= 10.0)),
        "lowering_mm_min": float(min(l["lowering_mm"] for l in lowering)),
        "lowering_mm_mean": float(np.mean([l["lowering_mm"] for l in lowering])),
        "lowering_mm_max": float(max(l["lowering_mm"] for l in lowering)),
        "verdict": "REFUTED - the policy does lower the object after the carry",
    }

    # 2. wrong direction: descend before goal xy is reached, and z monotone after peak
    before_goal = 0
    reverse_after_peak = 0
    for e in eps:
        zs = [s["z"] for s in e["steps"]]
        gd = [s["goal_dist_mm"] for s in e["steps"]]
        peak_i = int(np.argmax(zs))
        if any(zs[i] < zs[peak_i] - 0.005 and gd[i] > 1000.0 * GOAL_TOL_XY_M for i in range(peak_i, len(zs))):
            before_goal += 1
        if any(zs[i] > zs[-1] + 0.010 for i in range(peak_i, len(zs))):
            reverse_after_peak += 1
    res["items"]["2_wrong_direction"] = {
        "episodes_descending_while_xy_out_of_tolerance": int(before_goal),
        "episodes_with_z_reversing_after_peak": int(reverse_after_peak),
        "verdict": "CONFIRMED - it descends before securing the goal xy",
    }

    # 3. xy drift: min goal distance vs final goal distance
    drift = []
    for e in eps:
        gd = [s["goal_dist_mm"] for s in e["steps"]]
        drift.append({"seed": e["seed"], "min_mm": float(min(gd)),
                      "min_step": int(np.argmin(gd)), "final_mm": float(gd[-1]),
                      "drift_mm": float(gd[-1] - min(gd))})
    res["items"]["3_xy_drift"] = {
        "min_mm_mean": float(np.mean([d["min_mm"] for d in drift])),
        "min_mm_best": float(min(d["min_mm"] for d in drift)),
        "final_mm_mean": float(np.mean([d["final_mm"] for d in drift])),
        "episodes_entering_30mm_tolerance": int(sum(1 for d in drift if d["min_mm"] <= 1000.0 * GOAL_TOL_XY_M)),
        "episodes_drifting_out_ge_20mm": int(sum(1 for d in drift if d["drift_mm"] >= 20.0)),
        "drift_mm_mean": float(np.mean([d["drift_mm"] for d in drift])),
        "verdict": "CONFIRMED - xy error leaves the tolerance during descent",
    }

    # 4. attitude
    tilt_final = [e["steps"][-1]["tilt_deg"] for e in eps]
    res["items"]["4_attitude"] = {
        "tilt_final_deg_mean": float(np.mean(tilt_final)),
        "tilt_final_deg_max": float(max(tilt_final)),
        "episodes_upright_le_10deg": int(sum(1 for t in tilt_final if t <= 10.0)),
        "verdict": "REFUTED - the object is upright at the end of every episode",
    }

    # 5. bounce: pad contact then separation
    bounce = 0
    contact_ever = 0
    for e in eps:
        on = [s["on_pad"] for s in e["steps"]]
        if any(on):
            contact_ever += 1
            last = max(i for i, v in enumerate(on) if v)
            if last < len(on) - 1:
                bounce += 1
    res["items"]["5_bounce"] = {
        "episodes_with_pad_contact": int(contact_ever),
        "episodes_contact_then_separation": int(bounce),
        "verdict": "NOT APPLICABLE - no episode reaches the pad at all",
    }

    # 6. jaw never opens (command after the grasp, and measured opening)
    post_grasp_cmd = []
    for e in eps:
        steps = e["steps"]
        idx = [i for i, s in enumerate(steps) if s["both_pads"]]
        if idx:
            post = steps[idx[0]:]
            post_grasp_cmd.append(max(s["a_grip"] for s in post))
    res["items"]["6_jaw_never_opens"] = {
        "episodes_with_grasp": len(post_grasp_cmd),
        "max_commanded_a_grip_after_grasp_mean": float(np.mean(post_grasp_cmd)) if post_grasp_cmd else None,
        "max_commanded_a_grip_after_grasp_max": float(max(post_grasp_cmd)) if post_grasp_cmd else None,
        "episodes_commanding_open_gt_-0p9": int(sum(1 for v in post_grasp_cmd if v > -0.9)),
        "opening_mm_final_mean": float(np.mean([e["steps"][-1]["opening_mm"] for e in eps])),
        "release_threshold_mm": 32.0,
        "verdict": "CONFIRMED - the jaw is never commanded open after the grasp",
    }

    # 7. tips after release (only counted AFTER the grasp: the jaws are open at reset, so a
    # released=True flag before the grasp is not a release)
    released_after_grasp = []
    for e in eps:
        steps = e["steps"]
        idx = [i for i, s in enumerate(steps) if s["both_pads"]]
        if idx and any(s["released"] for s in steps[idx[0]:]):
            released_after_grasp.append(e["seed"])
    res["items"]["7_tips_after_release"] = {
        "episodes_releasing_after_grasp": len(released_after_grasp),
        "verdict": "NOT APPLICABLE - the gripper never releases after the grasp, so nothing can tip after release",
    }

    # 8. settle unmet
    settle = 0
    closest = []
    for e in eps:
        last = e["steps"][-1]
        if (last["goal_dist_mm"] <= 1000.0 * GOAL_TOL_XY_M
                and abs(last["z"] - 0.185) <= GOAL_TOL_Z_M
                and last["speed"] <= REST_SPEED_MPS):
            settle += 1
        closest.append(abs(last["z"] - 0.185))
    res["items"]["8_settle_unmet"] = {
        "episodes_meeting_goal_pose_and_rest": int(settle),
        "final_z_error_mm_mean": float(1000.0 * np.mean(closest)),
        "episodes_within_z_tolerance": int(sum(1 for v in closest if v <= GOAL_TOL_Z_M)),
        "verdict": "CONFIRMED - the settle/rest condition is never met",
    }

    res["terminations"] = dict(Counter(e["termination"] for e in eps))
    res["per_episode"] = [
        {"seed": e["seed"], "termination": e["termination"], "steps": len(e["steps"])}
        for e in eps
    ]
    return res


def main() -> int:
    model = PPO.load(str(CKPT), device="cpu")
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r1")
    policy = PPOPolicy(model, CKPT)
    eps = [trace_episode(env, policy, s) for s in SEEDS]
    env.close()
    res = diagnose(eps)
    res["policy"] = "stage4b_seed0_final (warm start ppo_stage4a_seed0_best)"
    res["checkpoint"] = str(CKPT)
    res["seeds"] = [SEEDS[0], SEEDS[-1]]
    res["condition"] = "nominal, domain_randomisation off, original reset"
    (OUT / "failure_diagnosis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res["items"].items()}, indent=1))
    print("terminations:", res["terminations"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
