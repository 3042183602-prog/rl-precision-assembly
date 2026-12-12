"""M2.9 evaluation: measure a trained curriculum model at every stage and on the full task.

The final number that matters is the FULL task from the real reset (handoff=None): the policy must
grasp, lift, carry, insert and release on its own, with no expert in the loop.  Stage results are
reported alongside so a partial result is described honestly instead of being hidden.
"""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch as th

th.set_num_threads(1)

from stable_baselines3 import PPO

from z29_curriculum import stage_env
from z28_pipeline import wilson_interval


def rollout(model: PPO, env, seed: int) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed)
    steps, depth_max, released = 0, 0.0, False
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        st = env.base._status()
        depth_max = max(depth_max, float(st["insert_depth_m"]))
        released = released or bool(st["released"])
        if term or trunc:
            break
    st = env.base._status()
    return {"seed": seed, "condition": env.handoff or "full", "success": bool(info["success"]),
            "steps": steps, "depth_max_mm": 1000.0 * depth_max,
            "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
            "tilt_deg": float(st["tilt_deg"]), "xy_mm": 1000.0 * float(st["peg_xy_error"]),
            "released": released}


def evaluate(model: PPO, stage: str, episodes: int, seed_base: int, dr: bool) -> Dict[str, Any]:
    env = stage_env(stage, dr=dr)
    rows = [rollout(model, env, seed_base + i) for i in range(episodes)]
    env.close()
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    return {"stage": stage, "dr": dr, "episodes": len(rows), "success": ok,
            "rate": ok / len(rows), "wilson": [round(float(lo), 3), round(float(hi), 3)],
            "steps_mean": float(np.mean([r["steps"] for r in rows])),
            "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])), "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.9 evaluate a curriculum model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", default="insert,over_hole,lift,grasp,full")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=94000)
    ap.add_argument("--out", default="results/z29/eval")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = PPO.load(args.model, device="cpu")
    summary: Dict[str, Any] = {"model": args.model, "stages": {}}
    all_rows: List[Dict[str, Any]] = []
    for stage in [s for s in args.stages.split(",") if s]:
        for cond, dr, base in (("pose_dr", True, args.seed_base + 3000),
                               ("nominal", False, args.seed_base)):
            res = evaluate(model, stage, args.episodes, base, dr)
            summary["stages"]["%s/%s" % (stage, cond)] = {k: v for k, v in res.items()
                                                          if k != "rows"}
            all_rows.extend(res["rows"])
            print("[%s/%s] %d/%d  steps %.0f  depth_max %.1f mm" % (
                stage, cond, res["success"], res["episodes"], res["steps_mean"],
                res["depth_max_mm_mean"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print("written", out / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
