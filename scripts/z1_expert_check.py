#!/usr/bin/env python
"""M2.7 expert verification: interface audit + closed-loop success of the stateless expert.

Two things are proved here before any dataset is collected:

  1. the ACTION INTERFACE: what a unit action does to the measured TCP, the gripper sign, the
     control rate, the clipping and the absence of an EMA - measured through env.step;
  2. the EXPERT reproduces the task in the real environment: N episodes from the original reset,
     reporting the frozen stage-4 predicate, with the pose-DR condition on/off.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from z1_env import Z1PickPlaceEnv  # noqa: E402
from z1_expert import ExpertLabeler, describe_action_interface  # noqa: E402

OUT = ROOT / "results" / "z1_expert"


def run_expert_episode(env: Z1PickPlaceEnv, seed: int, dr: bool):
    obs, info = env.reset(seed=seed, options={"stage": 4, "init": "original",
                                              "domain_randomisation": bool(dr)})
    expert = ExpertLabeler(env)
    steps, phases = 0, []
    while True:
        action, meta = expert.label(env)
        obs, rew, term, trunc, info = env.step(action)
        steps += 1
        phases.append(meta["phase"])
        if term or trunc:
            break
    return {
        "seed": int(seed), "steps": steps, "success": bool(info.get("success")),
        "failure": info.get("failure"),
        "phase_counts": {p: phases.count(p) for p in sorted(set(phases))},
        "final_goal_mm": 1000.0 * float(info["goal_dist_m"]),
        "final_z": float(info["obj_pos"][2]),
        "released": bool(info["released"]), "on_pad": bool(info["on_goal_pad"]),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                         phase_conditioning=True)
    report = {"action_interface": describe_action_interface(env), "episodes": {}}
    for dr in (False, True):
        rows = [run_expert_episode(env, seed=12000 + i, dr=dr) for i in range(30)]
        ok = sum(1 for r in rows if r["success"])
        report["episodes"]["pose_dr" if dr else "nominal"] = {
            "successes": ok, "episodes": len(rows),
            "steps_mean": float(np.mean([r["steps"] for r in rows])),
            "failures": [r for r in rows if not r["success"]],
        }
        print("[expert %s] %d/%d success, mean %.1f steps"
              % ("pose_dr" if dr else "nominal", ok, len(rows),
                 np.mean([r["steps"] for r in rows])))
        if ok != len(rows):
            for r in rows:
                if not r["success"]:
                    print("   FAIL seed %d: %s  goal %.1f mm  phases %s"
                          % (r["seed"], r["failure"], r["final_goal_mm"], r["phase_counts"]))
    (OUT / "expert_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["action_interface"], indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
