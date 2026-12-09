#!/usr/bin/env python3
"""Unified evaluation: checkpoint -> episode-level CSV + summary JSON.

Used for every comparison (E1 algorithm, E2 curriculum, E3 randomisation strength,
E4 seen vs unseen levels). Reports success rate, completion time/steps, peak contact
force, force integral, and final position/orientation error, plus the failure reasons.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from h1_assembly import spec  # noqa: E402
from h1_assembly.dr import DRConfig, eval_distribution, preset  # noqa: E402
from env_factory import make_env  # noqa: E402


def load_model(algo: str, path: str, device: str = "auto"):
    from stable_baselines3 import PPO, SAC
    cls = PPO if algo == "ppo" else SAC
    return cls.load(path, device=device)


def run_episode(env, model, seed: int):
    obs, info = env.reset(seed=seed)
    steps = 0
    fmax = 0.0
    fint = 0.0
    pen = 0.0
    total_reward = 0.0
    tilt_first_contact = None
    tilt_episode_max = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        total_reward += float(r)
        fmax = max(fmax, info["force_norm_n"])
        fint += info["force_norm_n"] / spec.CONTROL_HZ
        pen = max(pen, info["max_penetration_mm"])
        tilt_episode_max = max(tilt_episode_max, float(info["tilt_deg"]))
        # first-contact attitude is recorded separately from the episode maximum:
        # after a jam the peg is pushed over, so the episode max is a consequence of
        # the failure, not the attitude error at the moment of entry.
        if tilt_first_contact is None and info["force_norm_n"] > 0.5:
            tilt_first_contact = float(info["tilt_deg"])
        if term or trunc:
            break
    return {"seed": seed, "success": bool(info["success"]), "reason": info["term_reason"],
            "terminated": bool(term), "truncated": bool(trunc),
            "steps": steps, "time_s": round(steps / spec.CONTROL_HZ, 3),
            "total_reward": round(total_reward, 4),
            "tilt_first_contact_deg": (None if tilt_first_contact is None
                                       else round(tilt_first_contact, 4)),
            "tilt_episode_max_deg": round(tilt_episode_max, 4),
            "max_force_n": round(fmax, 4), "force_integral_ns": round(fint, 4),
            "max_penetration_mm": round(pen, 4),
            "final_depth_mm": round(info["depth_m"] * 1000, 3),
            "final_lateral_mm": round(info["lateral_m"] * 1000, 3),
            "final_tilt_deg": round(info["tilt_deg"], 3),
            "final_xy_err_mm": round(info["lateral_m"] * 1000, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="L0")
    ap.add_argument("--variants", default="chamfer")
    ap.add_argument("--dr", default="none", help="none|weak|strong|held_out")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=9000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    model = load_model(args.algo, args.model, args.device)
    dr = eval_distribution("held_out") if args.dr == "held_out" else preset(args.dr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.model).stem

    rows = []
    t0 = time.time()
    cells = {}
    for level in args.levels.split(","):
        for variant in args.variants.split(","):
            env = make_env(level=level, variant=variant, dr=dr, max_steps=args.max_steps)
            for k in range(args.episodes):
                r = run_episode(env, model, args.seed0 + k)
                r.update({"level": level, "variant": variant, "dr": dr.name,
                          "model": args.model})
                rows.append(r)
            env.close()
            cell = [r for r in rows if r["level"] == level and r["variant"] == variant]
            s = np.mean([1.0 if r["success"] else 0.0 for r in cell])
            tfc = [r["tilt_first_contact_deg"] for r in cell if r["tilt_first_contact_deg"] is not None]
            cells["%s_%s" % (level, variant)] = {
                "n": len(cell), "success": int(sum(r["success"] for r in cell)),
                "failures": int(len(cell) - sum(r["success"] for r in cell)),
                "success_rate": round(float(s), 4),
                "mean_steps": round(float(np.mean([r["steps"] for r in cell])), 2),
                "min_steps": int(min(r["steps"] for r in cell)),
                "max_steps_observed": int(max(r["steps"] for r in cell)),
                "mean_reward": round(float(np.mean([r["total_reward"] for r in cell])), 3),
                "terminated": int(sum(1 for r in cell if r["terminated"])),
                "truncated": int(sum(1 for r in cell if r["truncated"])),
                "mean_tilt_first_contact_deg": (round(float(np.mean(tfc)), 4) if tfc else None),
                "max_tilt_first_contact_deg": (round(float(np.max(tfc)), 4) if tfc else None),
                "mean_tilt_episode_max_deg": round(float(np.mean([r["tilt_episode_max_deg"] for r in cell])), 4),
                "max_tilt_episode_max_deg": round(float(np.max([r["tilt_episode_max_deg"] for r in cell])), 4),
                "max_force_n": round(float(np.max([r["max_force_n"] for r in cell])), 3),
                "mean_force_integral_ns": round(float(np.mean([r["force_integral_ns"] for r in cell])), 4),
                "mean_final_lateral_mm": round(float(np.mean([r["final_lateral_mm"] for r in cell])), 3),
                "reasons": {x: sum(1 for r in cell if r["reason"] == x)
                            for x in sorted({r["reason"] for r in cell})}}
            print("  %-3s %-8s success %d/%d  mean_steps %.1f" % (
                level, variant, cells["%s_%s" % (level, variant)]["success"],
                args.episodes, cells["%s_%s" % (level, variant)]["mean_steps"]), flush=True)

    csv_path = out / ("%s_episodes.csv" % tag)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_all = len(rows)
    k_all = int(sum(1 for r in rows if r["success"]))
    tfc_all = [r["tilt_first_contact_deg"] for r in rows if r["tilt_first_contact_deg"] is not None]

    def wilson(k, n):
        if n == 0:
            return [0.0, 0.0]
        z = 1.959963985
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
        return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]

    summary = {"tag": tag, "algo": args.algo, "model": args.model, "dr": dr.name,
               "episodes_per_cell": args.episodes, "levels": args.levels,
               "variants": args.variants, "wall_seconds": round(time.time() - t0, 1),
               "n": n_all, "success": k_all, "failures": n_all - k_all,
               "overall_success_rate": round(k_all / max(n_all, 1), 4),
               "wilson95": wilson(k_all, n_all),
               "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
               "min_steps": int(min(r["steps"] for r in rows)),
               "max_steps_observed": int(max(r["steps"] for r in rows)),
               "mean_reward": round(float(np.mean([r["total_reward"] for r in rows])), 3),
               "terminated": int(sum(1 for r in rows if r["terminated"])),
               "truncated": int(sum(1 for r in rows if r["truncated"])),
               "mean_tilt_first_contact_deg": (round(float(np.mean(tfc_all)), 4) if tfc_all else None),
               "max_tilt_first_contact_deg": (round(float(np.max(tfc_all)), 4) if tfc_all else None),
               "mean_tilt_episode_max_deg": round(float(np.mean([r["tilt_episode_max_deg"] for r in rows])), 4),
               "max_tilt_episode_max_deg": round(float(np.max([r["tilt_episode_max_deg"] for r in rows])), 4),
               "max_force_n": round(float(np.max([r["max_force_n"] for r in rows])), 3),
               "mean_force_integral_ns": round(float(np.mean([r["force_integral_ns"] for r in rows])), 4),
               "cells": cells, "csv": str(csv_path)}
    (out / ("%s_summary.json" % tag)).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("overall success rate %.3f -> %s" % (summary["overall_success_rate"], csv_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
