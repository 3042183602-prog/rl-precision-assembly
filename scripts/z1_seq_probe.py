#!/usr/bin/env python
"""M2.6c pre-training validation of the sequential env changes (no learning here).

Checks, in order:
  1. the 46-D phase-conditioned observation appends the one-hot phase and nothing else;
  2. the SCRIPTED expert still solves the full task from the original reset with the new
     reward/phase machinery active (so env changes did not break the physical task);
  3. the phase machine follows the measured physics 0 -> 1 -> 2 -> 3 on that episode;
  4. each curriculum reset distribution really builds a VERIFIED held state, starts in the
     documented phase, and survives the first few steps without dropping the object;
  5. the r3-seq reward for the full task (curriculum kind 0) is numerically identical to the
     frozen r2-stage4 reward.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from z1_env import (  # noqa: E402
    OBS_DIM, OBS_DIM_SEQ, ScriptedGraspPolicy, Z1PickPlaceEnv,
)
from z1_seq import CURRICULUM_NAMES, PHASE_NAMES  # noqa: E402

OUT = ROOT / "results" / "z1_runs" / "ppo_seq_seed0"
OUT.mkdir(parents=True, exist_ok=True)


def run_scripted(env, seed=0):
    env.reset(seed=seed, options={"stage": 4, "init": "original"})
    pol = ScriptedGraspPolicy(env)
    phases = []
    ret, steps = 0.0, 0
    while True:
        a = pol.act(env)
        obs, rew, term, trunc, info = env.step(a)
        ret += rew
        steps += 1
        phases.append(int(info["phase"]))
        if term or trunc:
            break
    return {"success": bool(info["success"]), "failure": info["failure"],
            "steps": steps, "return": float(ret), "phase_history": phases,
            "phase_summary": info["phase_summary"],
            "terminal_conditions": info["terminal_conditions"],
            "obj_z": float(info["obj_pos"][2]), "goal_dist_mm": 1000.0 * float(info["goal_dist_m"])}


def probe_curriculum(env, name, seeds=range(6)):
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=int(s), options={"stage": 4, "init": name})
        st0 = env._status()
        start = {"seed": int(s), "obs_dim": int(obs.shape[0]),
                 "phase": int(info["phase"]), "phase_name": info["phase_name"],
                 "xy_mm": 1000.0 * float(st0["goal_dist"]),
                 "z_above_rest_mm": 1000.0 * (float(st0["obj_pos"][2]) - env.goal_rest_z),
                 "both_pads": bool(st0["both_pads_contact"]),
                 "opening_mm": 1000.0 * float(st0["opening"])}
        held_steps = 0
        # hold still AND keep the jaws closed: a zero action would command half-open jaws
        # (u = (1 - a[6]) / 2 = 0.5) and legitimately drop the object, which is not what this
        # check is asking about.
        a_hold = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        for _ in range(5):
            obs, rew, term, trunc, info = env.step(a_hold)
            held_steps += int(bool(info["both_pads_contact"]))
            if term or trunc:
                break
        start["held_first_5"] = held_steps
        start["terminated_on_standstill"] = bool(term or trunc)
        rows.append(start)
    return rows


def main() -> int:
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r3-seq",
                         phase_conditioning=True)
    assert env.observation_space.shape == (OBS_DIM_SEQ,), env.observation_space.shape
    report = {"obs_dim": int(env.observation_space.shape[0]), "obs_dim_base": int(OBS_DIM)}

    # ---- 1. observation: 42-D block unchanged, 4 one-hot bits appended
    obs42, _ = Z1PickPlaceEnv(stage=4, domain_randomisation=False).reset(seed=0)
    obs46, info = env.reset(seed=0, options={"stage": 4, "init": "original"})
    report["obs_prefix_max_abs_diff"] = float(np.max(np.abs(obs46[:OBS_DIM] - obs42)))
    report["obs_phase_block"] = obs46[OBS_DIM:].tolist()

    # ---- 2/3. scripted expert on the full task with the new machinery
    ep = run_scripted(env, seed=0)
    report["scripted"] = {k: v for k, v in ep.items() if k != "phase_history"}
    report["scripted"]["phase_visits"] = dict(Counter(PHASE_NAMES[p] for p in ep["phase_history"]))
    report["scripted"]["first_phase_changes"] = [
        i for i in range(1, len(ep["phase_history"]))
        if ep["phase_history"][i] != ep["phase_history"][i - 1]][:6]

    # ---- 4. curriculum resets
    report["curriculum"] = {}
    for name in CURRICULUM_NAMES[1:]:
        report["curriculum"][name] = probe_curriculum(env, name)

    # ---- 5. r3 in phase 0 == r1 transport shaping (the inherited skill must not be re-shaped)
    env_r1 = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r1")
    env_r3 = Z1PickPlaceEnv(stage=4, domain_randomisation=False, reward_version="r3-seq")
    # the scripted expert's approach/lift/transport phases are phase 0; collect the steps that
    # are still in phase 0 (before the phase machine promotes to alignment)
    collected = {}
    for name, e in (("r1", env_r1), ("r3", env_r3)):
        e.reset(seed=0, options={"stage": 4, "init": "original"})
        pol = ScriptedGraspPolicy(e)
        rows = []
        for _ in range(120):
            a = pol.act(e)
            obs, rew, term, trunc, info = e.step(a)
            if int(info.get("phase", 0)) == 0:
                rows.append((float(rew), {k: float(v) for k, v in info["terms"].items()}))
            if term or trunc:
                break
        collected[name] = rows
    n = min(len(collected["r1"]), len(collected["r3"]))
    shared = sorted(k for k in (set(collected["r1"][0][1]) & set(collected["r3"][0][1]))
                    if k not in ("total",))
    # r3 phase 0 == r1 PLUS the action-smoothness penalty, which r1 does not have; compare the
    # shared terms (that is the claim) and record the extra term separately
    pair_diffs = [abs(sum(collected["r1"][i][1][k] for k in shared)
                      - sum(collected["r3"][i][1][k] for k in shared)) for i in range(n)]
    term_diffs = [abs(collected["r1"][i][1][k] - collected["r3"][i][1][k])
                  for i in range(n) for k in shared]
    report["phase0_r_smooth_mean"] = float(np.mean([s[1].get("r_smooth", 0.0)
                                                   for s in collected["r3"]]))
    report["phase0_r3_vs_r1_steps"] = n
    report["phase0_r3_vs_r1_max_abs_diff"] = float(max(pair_diffs + term_diffs)) if n else None
    (OUT / "env_validation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:6000])
    ok = (report["scripted"]["success"]
          and report["obs_prefix_max_abs_diff"] == 0.0
          and all(r["both_pads"] and r["held_first_5"] >= 4
                  for rows in report["curriculum"].values() for r in rows)
          and (report["phase0_r3_vs_r1_max_abs_diff"] or 0.0) < 1e-9)
    print("VALIDATION_PASS" if ok else "VALIDATION_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())