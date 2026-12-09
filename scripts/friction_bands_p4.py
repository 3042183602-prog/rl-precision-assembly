import json, sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from math import sqrt
import numpy as np, csv
from stable_baselines3 import PPO
from h1_assembly.dr import DRConfig
from h1_assembly import spec
from env_factory import make_env

# P4: four friction bands, >=40 independent episodes each, fixed protocol,
# independent seeds per band. No assumption of monotonicity is made anywhere.

def wilson(k, n):
    if n == 0: return [0.0, 0.0]
    p = k/n; z = 1.959963985; den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [round(max(0.0, c-h),4), round(min(1.0, c+h),4)]

def run(model_path, tag, episodes, outdir):
    model = PPO.load(model_path, device="cpu")
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    BANDS = [(0.20,0.40),(0.40,0.60),(0.60,0.80),(0.80,1.00)]
    for bi, (lo, hi) in enumerate(BANDS):
        dr = DRConfig(name="p4", enabled=True, lateral_offset_m=(0.0,0.003), tilt_deg=(0.0,0.0),
                      yaw_deg=(0.0,0.0), peg_diameter_tol_frac=(0.0,0.0), friction=(lo,hi),
                      start_height_m=(0.070,0.070))
        env = make_env(level="L0", variant="chamfer", dr=dr, max_steps=100, seed=6000 + bi*1000)
        for k in range(episodes):
            seed = 6000 + bi*1000 + k
            obs, info = env.reset(seed=seed)
            n = 0; fmax = 0.0; fint = 0.0; pen = 0.0
            while True:
                a, _ = model.predict(obs, deterministic=True)
                obs, r, te, tr, info = env.step(a)
                n += 1
                fmax = max(fmax, info["force_norm_n"])
                fint += info["force_norm_n"] / spec.CONTROL_HZ
                pen = max(pen, info["max_penetration_mm"])
                if te or tr: break
            rows.append({"band": "[%.2f,%.2f]" % (lo,hi), "mu_lo": lo, "mu_hi": hi,
                         "seed": seed, "success": bool(info["success"]),
                         "reason": info["term_reason"], "steps": n,
                         "time_s": round(n/spec.CONTROL_HZ,3),
                         "max_force_n": round(fmax,3), "force_integral_ns": round(fint,3),
                         "max_penetration_mm": round(pen,3),
                         "final_depth_mm": round(info["depth_m"]*1000,3),
                         "final_lateral_mm": round(info["lateral_m"]*1000,3),
                         "final_tilt_deg": round(info["tilt_deg"],3)})
        env.close()
    p = out / (tag + "_friction40_episodes.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    cells = {}
    for lo, hi in BANDS:
        sel = [r for r in rows if r["mu_lo"] == lo]
        kk = sum(1 for r in sel if r["success"])
        cells["[%.2f,%.2f]" % (lo,hi)] = {
            "n": len(sel), "success": kk, "success_rate": round(kk/len(sel),4),
            "wilson95": wilson(kk, len(sel)),
            "mean_steps": round(float(np.mean([r["steps"] for r in sel])),2),
            "mean_time_s": round(float(np.mean([r["time_s"] for r in sel])),3),
            "mean_max_force_n": round(float(np.mean([r["max_force_n"] for r in sel])),3),
            "max_force_n": round(float(np.max([r["max_force_n"] for r in sel])),3),
            "mean_force_integral_ns": round(float(np.mean([r["force_integral_ns"] for r in sel])),4),
            "max_penetration_mm": round(float(np.max([r["max_penetration_mm"] for r in sel])),3),
            "reasons": {x: sum(1 for r in sel if r["reason"]==x) for x in sorted({r["reason"] for r in sel})}}
    kall = sum(1 for r in rows if r["success"])
    summary = {"tag": tag, "model": model_path, "episodes_per_band": episodes,
               "protocol": "L0/chamfer, lateral 0-3mm, tilt 0, peg tol 0, start 70mm, 100 steps max",
               "n": len(rows), "success": kall, "success_rate": round(kall/len(rows),4),
               "wilson95": wilson(kall, len(rows)), "cells": cells, "csv": str(p)}
    (out / (tag + "_friction40_summary.json")).write_text(json.dumps(summary, indent=2))
    print("== %s ==" % tag)
    for k, v in cells.items():
        print("  mu %-12s %2d/%2d = %.3f  CI %s  steps %5.1f  Fmean %6.2f  Fint %.2f  %s" % (
            k, v["success"], v["n"], v["success_rate"], v["wilson95"], v["mean_steps"],
            v["mean_max_force_n"], v["mean_force_integral_ns"], v["reasons"]))
    print("  OVERALL %d/%d = %.3f CI %s" % (kall, len(rows), summary["success_rate"], summary["wilson95"]))

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40,
        sys.argv[4] if len(sys.argv) > 4 else "results/eval")
