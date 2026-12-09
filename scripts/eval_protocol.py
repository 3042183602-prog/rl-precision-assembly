"""Official M4.4 evaluation protocol - the single entry point for every comparison.

Protocol (identical for PPO, SAC and the zero-action control):
  * initial state randomised ONLY in the horizontal offset (0 .. --lateral-max-mm),
    so episodes are genuinely independent samples (verified by
    scripts/t1_independence_check.py); friction stays at the compiled baseline
    unless --friction-lo/hi is given;
  * the ORIGINAL geometric success criterion, unchanged;
  * deterministic policy, fixed episode budget per (level, variant) cell;
  * every metric recorded per episode; peak force over the episode and the
    instantaneous force at termination are kept SEPARATE.
"""
import argparse, csv, json, sys
from math import sqrt
from pathlib import Path

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np

from h1_assembly import spec
from h1_assembly.dr import DRConfig
from env_factory import make_env


def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    p, z = k / n, 1.959963985
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load_policy(path):
    """PPO or SAC, detected from the archive rather than from the file name."""
    from stable_baselines3 import PPO, SAC
    try:
        return PPO.load(path, device="cpu"), "PPO"
    except Exception:
        return SAC.load(path, device="cpu"), "SAC"


def build_dr(args):
    fric = None if args.friction_lo is None else (args.friction_lo, args.friction_hi)
    if args.dr == "none":
        return DRConfig(name="none", enabled=False)
    return DRConfig(name="lateral_only", enabled=True,
                    lateral_offset_m=(0.0, args.lateral_max_mm / 1000.0),
                    tilt_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0),
                    peg_diameter_tol_frac=(0.0, 0.0), friction=fric,
                    start_height_m=(args.start_height, args.start_height))


def run_cell(env, policy, variant, n, seed0, max_steps, expert=None):
    rows = []
    for k in range(n):
        seed = seed0 + k
        obs, _ = env.reset(seed=seed)
        row = {"level": env.level, "variant": variant, "seed": seed,
               "initial_lateral_mm": round(env.perc.lateral_m() * 1000.0, 4),
               "initial_tilt_deg": round(float(np.degrees(env.perc.tilt_rad())), 4),
               "clearance_um": round(env.perc.radial_clearance_m() * 1.0e6, 3),
               "bore_radius_mm": round(float(env.perc.bore_radius_m) * 1000.0, 4),
               "usable_depth_mm": round(env.perc._usable_depth() * 1000.0, 4)}
        tot = 0.0; steps = 0; fmax = 0.0; fint = 0.0; pmax = 0.0
        tfc = None; tmax = 0.0; dmax = 0.0
        info = {}
        while True:
            if expert is not None:
                # Privileged scripted baseline: reads the measured peg/bore pose.
                a, _phase = expert.act(env)
            elif policy is None:
                a = np.zeros(spec.ACTION_DIM, dtype=np.float32)
            else:
                a, _ = policy.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            steps += 1; tot += float(r)
            fmax = max(fmax, float(info["force_norm_n"]))
            pmax = max(pmax, float(info["peak_force_n"]))
            fint += float(info["force_norm_n"]) / spec.CONTROL_HZ
            tmax = max(tmax, float(info["tilt_deg"]))
            dmax = max(dmax, float(info["raw_depth_m"]))
            if tfc is None and info["force_norm_n"] > 0.5:
                tfc = float(info["tilt_deg"])
            if te or tr:
                break
        row.update({"success": bool(info["success"]), "term_reason": info["term_reason"],
                    "steps": steps, "total_reward": round(tot, 4),
                    "terminal_depth_mm": round(float(info["depth_m"]) * 1000.0, 4),
                    "max_depth_mm": round(dmax * 1000.0, 4),
                    "peak_force_n": round(fmax, 4),
                    "peak_point_force_n": round(pmax, 4),
                    "force_at_termination_n": round(float(info["force_norm_n"]), 4),
                    "force_integral_ns": round(fint, 5),
                    "tilt_first_contact_deg": None if tfc is None else round(tfc, 4),
                    "tilt_episode_max_deg": round(tmax, 4),
                    "max_penetration_mm": round(float(info["max_penetration_mm"]), 4),
                    "final_lateral_mm": round(float(info["lateral_m"]) * 1000.0, 4),
                    "lateral_tolerance_mm": round(
                        (float(info["radial_clearance_m"]) + 0.0005) * 1000.0, 4),
                    # Criterion decomposition at the final step, so a "success" can be
                    # audited component by component instead of trusted as a boolean.
                    "chk_depth": bool(float(info["depth_m"]) >= 0.015),
                    "chk_lateral": bool(float(info["lateral_m"])
                                        <= float(info["radial_clearance_m"]) + 0.0005),
                    "chk_tilt": bool(float(info["tilt_deg"]) <= 5.0),
                    "chk_force": bool(float(info["force_norm_n"]) <= 30.0),
                    "chk_penetration": bool(float(info["max_penetration_mm"]) <= 0.5)})
        rows.append(row)
    return rows


def _stat(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    if not v:
        return None
    v = sorted(float(x) for x in v); n = len(v)
    return {"n": n, "mean": round(float(np.mean(v)), 4), "p50": round(v[n // 2], 4),
            "p90": round(v[min(n - 1, int(round(0.9 * (n - 1))))], 4),
            "max": round(v[-1], 4)}


def agg(rows):
    if not rows:
        return None
    k = sum(1 for r in rows if r["success"])
    out = {"n": len(rows), "success": k,
           "success_rate": round(k / len(rows), 4), "wilson95": wilson(k, len(rows))}
    for key in ("steps", "total_reward", "terminal_depth_mm", "max_depth_mm",
                "peak_force_n", "peak_point_force_n", "force_at_termination_n",
                "force_integral_ns", "tilt_first_contact_deg", "tilt_episode_max_deg",
                "max_penetration_mm", "initial_lateral_mm", "final_lateral_mm",
                "lateral_tolerance_mm", "clearance_um", "bore_radius_mm",
                "usable_depth_mm"):
        out[key] = _stat(rows, key)
    out["criterion_pass_on_success"] = {
        c: sum(1 for r in rows if r["success"] and r[c])
        for c in ("chk_depth", "chk_lateral", "chk_tilt", "chk_force", "chk_penetration")}
    out["reasons"] = {x: sum(1 for r in rows if r["term_reason"] == x)
                      for x in sorted({r["term_reason"] for r in rows})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="checkpoint; omit for the zero-action control")
    ap.add_argument("--levels", default="L2", help="comma separated, e.g. L2,L3,L4")
    ap.add_argument("--variants", default="chamfer,flat")
    ap.add_argument("--episodes", type=int, default=40, help="episodes PER (level,variant) cell")
    ap.add_argument("--dr", default="lateral", choices=["lateral", "none"])
    ap.add_argument("--lateral-max-mm", type=float, default=2.0)
    ap.add_argument("--friction-lo", type=float, default=None)
    ap.add_argument("--friction-hi", type=float, default=None)
    ap.add_argument("--start-height", type=float, default=0.070)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=15000)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="results/eval_protocol")
    ap.add_argument("--expert", action="store_true",
                    help="evaluate the privileged scripted Expert instead of a policy")
    args = ap.parse_args()

    policy, algo, expert = None, "zero_action", None
    if args.expert:
        from expert_baseline import ExpertController
        expert, algo = ExpertController(), "expert_priviledged"
    elif args.model:
        policy, algo = load_policy(args.model)

    dr = build_dr(args)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]

    cells, all_rows = {}, []
    for level in levels:
        for variant in variants:
            env = make_env(level=level, variant=variant, dr=dr,
                           max_steps=args.max_steps, seed=args.seed0)
            rows = run_cell(env, policy, variant, args.episodes, args.seed0, args.max_steps,
                            expert=expert)
            env.close()
            key = "%s_%s" % (level, variant)
            cells[key] = agg(rows)
            all_rows.extend(rows)

    k = sum(1 for r in all_rows if r["success"])
    summary = {"tag": args.tag, "algo": algo, "model": args.model,
               "protocol": {"dr": args.dr, "lateral_max_mm": args.lateral_max_mm,
                            "friction": None if args.friction_lo is None
                            else [args.friction_lo, args.friction_hi],
                            "episodes_per_cell": args.episodes, "seed0": args.seed0,
                            "max_steps": args.max_steps, "deterministic": True,
                            "levels": levels, "variants": variants},
               "n": len(all_rows), "success": k,
               "success_rate": round(k / len(all_rows), 4) if all_rows else 0.0,
               "wilson95": wilson(k, len(all_rows)),
               "cells": cells}
    (outdir / (args.tag + "_summary.json")).write_text(json.dumps(summary, indent=2))
    with open(outdir / (args.tag + "_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    print("%s  %s  %s" % (args.tag, algo, args.model))
    for key, c in cells.items():
        print("  %-12s %2d/%-3d rate %.3f CI %-18s steps p50 %-4s peakF p50 %-7s max %-7s "
              "Fint p50 %-8s termF max %-7s depth max %-6s %s" % (
                  key, c["success"], c["n"], c["success_rate"], c["wilson95"],
                  c["steps"]["p50"] if c["steps"] else "-",
                  c["peak_force_n"]["p50"] if c["peak_force_n"] else "-",
                  c["peak_force_n"]["max"] if c["peak_force_n"] else "-",
                  c["force_integral_ns"]["p50"] if c["force_integral_ns"] else "-",
                  c["force_at_termination_n"]["max"] if c["force_at_termination_n"] else "-",
                  c["max_depth_mm"]["max"] if c["max_depth_mm"] else "-",
                  c["reasons"]))


if __name__ == "__main__":
    main()