import json, sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from math import sqrt
import numpy as np, csv
from stable_baselines3 import PPO
from h1_assembly.dr import DRConfig
from h1_assembly import spec
from env_factory import make_env

# Evaluation-only: vary the INITIAL LATERAL OFFSET so episodes are genuinely
# independent. Friction stays at the baseline (friction=None), as required.
model_path, level, lo_mm, hi_mm, n_ep, tag = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
model = PPO.load(model_path, device="cpu")
dr = DRConfig(name="lateral_only", enabled=True, lateral_offset_m=(lo_mm/1000.0, hi_mm/1000.0),
              tilt_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0), peg_diameter_tol_frac=(0.0, 0.0),
              friction=None, start_height_m=(0.070, 0.070))

def wilson(k, n):
    if n == 0: return [0.0, 0.0]
    p = k/n; z = 1.959963985; den = 1+z*z/n
    c = (p+z*z/(2*n))/den
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [round(max(0.0,c-h),4), round(min(1.0,c+h),4)]

rows = []
for variant in ("chamfer", "flat"):
    env = make_env(level=level, variant=variant, dr=dr, max_steps=100, seed=15000)
    for k in range(n_ep):
        seed = 15000 + k
        obs, info = env.reset(seed=seed)
        lat0 = env.perc.lateral_m()
        tot = 0.0; steps = 0; fmax = 0.0; fint = 0.0; tfc = None; tmax = 0.0
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            steps += 1; tot += float(r)
            fmax = max(fmax, info["force_norm_n"])
            fint += info["force_norm_n"] / spec.CONTROL_HZ
            tmax = max(tmax, float(info["tilt_deg"]))
            if tfc is None and info["force_norm_n"] > 0.5:
                tfc = float(info["tilt_deg"])
            if te or tr: break
        rows.append({"variant": variant, "seed": seed,
                     "initial_lateral_mm": round(lat0*1000, 4),
                     "success": bool(info["success"]), "reason": info["term_reason"],
                     "steps": steps, "total_reward": round(tot,3),
                     "tilt_first_contact_deg": None if tfc is None else round(tfc,4),
                     "tilt_episode_max_deg": round(tmax,4),
                     "max_force_n": round(fmax,4), "force_integral_ns": round(fint,5)})
    env.close()

out = Path("results/eval"); out.mkdir(parents=True, exist_ok=True)
with open(out / (tag + "_episodes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
cells = {}
for v in ("chamfer","flat"):
    sel = [r for r in rows if r["variant"] == v]; kk = sum(1 for r in sel if r["success"])
    tf = [r["tilt_first_contact_deg"] for r in sel if r["tilt_first_contact_deg"] is not None]
    cells[v] = {"n": len(sel), "success": kk, "success_rate": round(kk/len(sel),4),
                "wilson95": wilson(kk, len(sel)),
                "mean_steps": round(float(np.mean([r["steps"] for r in sel])),2),
                "mean_initial_lateral_mm": round(float(np.mean([r["initial_lateral_mm"] for r in sel])),4),
                "max_initial_lateral_mm": round(float(np.max([r["initial_lateral_mm"] for r in sel])),4),
                "mean_tilt_first_contact_deg": (round(float(np.mean(tf)),4) if tf else None),
                "mean_tilt_episode_max_deg": round(float(np.mean([r["tilt_episode_max_deg"] for r in sel])),4),
                "max_force_n": round(float(np.max([r["max_force_n"] for r in sel])),3),
                "mean_force_integral_ns": round(float(np.mean([r["force_integral_ns"] for r in sel])),5),
                "reasons": {x: sum(1 for r in sel if r["reason"]==x) for x in sorted({r["reason"] for r in sel})}}
kall = sum(1 for r in rows if r["success"])
summary = {"tag": tag, "model": model_path, "level": level,
           "dr": "lateral-only %.1f-%.1f mm, friction fixed at baseline" % (lo_mm, hi_mm),
           "n": len(rows), "success": kall, "overall_success_rate": round(kall/len(rows),4),
           "wilson95": wilson(kall, len(rows)), "cells": cells,
           "note": "episodes differ by initial lateral offset, so they are independent samples"}
(out / (tag + "_summary.json")).write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=1))
for v, c in cells.items():
    print("  %-8s %2d/%-2d rate %.3f CI %s lat0 mean %.2f max %.2f tiltFC %s F %s %s" % (
        v, c["success"], c["n"], c["success_rate"], c["wilson95"], c["mean_initial_lateral_mm"],
        c["max_initial_lateral_mm"], c["mean_tilt_first_contact_deg"], c["max_force_n"], c["reasons"]))
