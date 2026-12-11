#!/usr/bin/env python
"""M2.6D calibration: what actually happens at the FIRST contact of a lowering episode.

Not an audit - a parameter measurement.  The M2.6C diagnosis said "the object ends 50 mm below its
resting height", which localises WHEN the failure appears but not WHY.  This script replays the
trained checkpoint on lowering-curriculum episodes and records, for every episode:

  * the state at the FIRST step where the object really touches the goal pad
    (height relative to the resting height, xy error, tilt, grip, pad forces, the commanded dz),
  * what the policy does in the following steps (does it keep commanding downwards?),
  * whether the object stays on the pad, tips over, or is pushed off.

The numbers decide the M2.6D stop mechanism's parameters (contact dwell length, tolerated
height band, tilt band, downward-command penalty scale) instead of guessing them.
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
from z1_ppo_seq import PhaseGripperPolicy, PPOSeq  # noqa: E402

CKPT = (ROOT / "results" / "z1_runs" / "ppo_seq_seed0_correction"
        / "model_ppo_seq_seed0_correction_S5_correction_u030.zip")
OUT = ROOT / "results" / "z1_runs" / "m26d_calibration.json"
EPISODES = 24


def main() -> int:
    model = PPOSeq.load(str(CKPT), device="cpu",
                        custom_objects={"kl_coef": 0.0, "policy_class": PhaseGripperPolicy})
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r3-seq",
                         phase_conditioning=True)
    rows = []
    for i in range(EPISODES):
        obs, info = env.reset(seed=20000 + i, options={
            "stage": 4, "init": "grasp_lower", "domain_randomisation": True})
        first = None
        after = []
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            steps += 1
            st = env._status()
            rec = {
                "step": steps,
                "z_rel_mm": 1000.0 * (float(st["obj_pos"][2]) - env.goal_rest_z),
                "xy_mm": 1000.0 * float(st["goal_dist"]),
                "tilt_deg": float(st["tilt_deg"]),
                "on_pad": bool(st["on_goal_pad"]),
                "grip": bool(st["both_pads_contact"]),
                "pad_l": float(st["pad_force"][0]), "pad_r": float(st["pad_force"][1]),
                "speed": float(st["speed"]),
                "cmd_dz_mm": 1000.0 * 0.010 * float(np.asarray(action).reshape(-1)[2]),
                "cmd_grip": float(np.asarray(action).reshape(-1)[6]),
                "opening_mm": 1000.0 * float(st["opening"]),
            }
            if first is None and rec["on_pad"]:
                first = rec
            elif first is not None and len(after) < 8:
                after.append(rec)
            if term or trunc:
                break
        rows.append({
            "seed": 20000 + i, "steps": steps, "failure": info.get("failure"),
            "first_contact": first, "after": after,
            "final_z_rel_mm": 1000.0 * (float(env._status()["obj_pos"][2]) - env.goal_rest_z),
        })
    env.close()

    contacts = [r for r in rows if r["first_contact"] is not None]
    summary = {
        "episodes": len(rows),
        "episodes_with_contact": len(contacts),
        "contact_z_rel_mm": [round(r["first_contact"]["z_rel_mm"], 2) for r in contacts],
        "contact_xy_mm": [round(r["first_contact"]["xy_mm"], 2) for r in contacts],
        "contact_tilt_deg": [round(r["first_contact"]["tilt_deg"], 2) for r in contacts],
        "contact_grip": [r["first_contact"]["grip"] for r in contacts],
        "contact_cmd_dz_mm": [round(r["first_contact"]["cmd_dz_mm"], 2) for r in contacts],
        "next8_cmd_dz_mm_mean": [],
        "next8_on_pad_frac": [],
        "still_on_pad_at_end": 0,
        "tipped_gt_20deg": 0,
        "final_z_rel_mm": [round(r["final_z_rel_mm"], 1) for r in rows],
    }
    for r in contacts:
        aft = r["after"]
        if aft:
            summary["next8_cmd_dz_mm_mean"].append(round(float(np.mean([a["cmd_dz_mm"] for a in aft])), 2))
            summary["next8_on_pad_frac"].append(round(float(np.mean([a["on_pad"] for a in aft])), 2))
            if r["after"][-1]["on_pad"]:
                summary["still_on_pad_at_end"] += 1
            if max(a["tilt_deg"] for a in aft) > 20.0:
                summary["tipped_gt_20deg"] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
