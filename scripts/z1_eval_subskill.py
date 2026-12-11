#!/usr/bin/env python
"""Sub-skill evaluation with the FIXED criteria (M2.6F gates).

Evaluates one checkpoint on ONE curriculum distribution over N independent reset seeds and
reports the sub-skill success rate with a Wilson interval, plus the per-episode measurements the
gates need.  The criteria are the environment's own curriculum outcomes (see
Z1PickPlaceEnv._curriculum_outcome) and the frozen stage-4 predicate; nothing here relaxes them.

Gate definitions used by M2.6F:
  P1 lowering : curriculum_success on grasp_lower  (held + real pad contact + XY tolerance +
                |z - resting| <= 20 mm, held for 3 consecutive steps)
  P2 release  : curriculum_success on grasp_release (jaws really open + no load-bearing pad force
                + object on the goal pad + XY in tolerance + speed <= 0.1)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from z1_env import Z1PickPlaceEnv  # noqa: E402
from z1_ppo_seq import PhaseGripperPolicy, PPOSeq  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate(model, kind: str, episodes: int, seed_base: int, dr: bool = True) -> Dict[str, Any]:
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=dr, reward_version="r4-seq",
                         phase_conditioning=True)
    rows: List[Dict[str, Any]] = []
    for i in range(int(episodes)):
        seed = int(seed_base) + i
        obs, info = env.reset(seed=seed, options={
            "stage": 4, "init": kind, "domain_randomisation": bool(dr)})
        ret, steps = 0.0, 0
        contact_steps = 0
        first_contact = None
        opening_max = 0.0
        min_goal = 1e9
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, inf = env.step(action)
            ret += float(rew)
            steps += 1
            st = env._status()
            z_rel = 1000.0 * (float(st["obj_pos"][2]) - env.goal_rest_z)
            min_goal = min(min_goal, 1000.0 * float(st["goal_dist"]))
            opening_max = max(opening_max, 1000.0 * float(st["opening"]))
            if bool(st["on_goal_pad"]):
                contact_steps += 1
                if first_contact is None:
                    first_contact = z_rel
            if term or trunc:
                break
        st = env._status()
        z_rel = 1000.0 * (float(st["obj_pos"][2]) - env.goal_rest_z)
        rows.append({
            "kind": kind, "seed": seed, "success": bool(info.get("curriculum_success")),
            "full_success": bool(info.get("success")), "failure": info.get("failure"),
            "steps": steps, "return": ret,
            "contact_steps": contact_steps,
            "first_contact_z_rel_mm": first_contact,
            "final_z_rel_mm": z_rel,
            "post_contact_descent_mm": (None if first_contact is None else first_contact - z_rel),
            "final_speed_mps": float(st["speed"]),
            "goal_xy_mm": 1000.0 * float(st["goal_dist"]), "min_goal_mm": min_goal,
            "tilt_deg": float(st["tilt_deg"]), "opening_mm": 1000.0 * float(st["opening"]),
            "opening_max_mm": opening_max, "released": bool(st["released"]),
            "on_pad": bool(st["on_goal_pad"]),
            "gripped": bool(st["both_pads_contact"]),
            "phase_final": int(info["phase"]),
        })
    env.close()
    n = len(rows)
    k = int(sum(r["success"] for r in rows))
    lo, hi = wilson(k, n)
    with_contact = [r for r in rows if (r["contact_steps"] or 0) > 0]
    return {
        "kind": kind, "episodes": n, "successes": k, "success_rate": k / n if n else 0.0,
        "wilson95": [lo, hi],
        "contact_rate": float(np.mean([(r["contact_steps"] or 0) > 0 for r in rows])) if rows else 0.0,
        "release_rate": float(np.mean([r["released"] for r in rows])) if rows else 0.0,
        "grip_rate": float(np.mean([r["gripped"] for r in rows])) if rows else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])) if rows else 0.0,
        "final_z_rel_mm_mean": float(np.mean([r["final_z_rel_mm"] for r in rows])) if rows else 0.0,
        "goal_xy_mm_mean": float(np.mean([r["goal_xy_mm"] for r in rows])) if rows else 0.0,
        "tilt_deg_mean": float(np.mean([r["tilt_deg"] for r in rows])) if rows else 0.0,
        "post_contact_descent_mm_mean": (float(np.mean([r["post_contact_descent_mm"]
                                                       for r in with_contact]))
                                         if with_contact else None),
        "rows": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--kind", default="grasp_lower")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=31000)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-dr", action="store_true")
    args = ap.parse_args(argv)

    model = PPOSeq.load_compatible(args.checkpoint, policy_class=PhaseGripperPolicy)
    res = evaluate(model, args.kind, args.episodes, args.seed_base, dr=not args.no_dr)
    rows = res.pop("rows")
    print(json.dumps(res, indent=1))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        csv_path = out.with_suffix(".csv")
        keys = list(rows[0].keys()) if rows else []
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
