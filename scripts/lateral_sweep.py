import json, sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from stable_baselines3 import PPO
from h1_assembly.dr import DRConfig
from h1_assembly import spec
from env_factory import make_env

model_path = sys.argv[1]
tag = sys.argv[2]
outdir = Path(sys.argv[3])
BANDS = [(0.0,0.003),(0.003,0.005),(0.005,0.008),(0.008,0.010),(0.010,0.012),(0.012,0.015)]
N = 8
model = PPO.load(model_path, device="cpu")
cells = []
for lo, hi in BANDS:
    dr = DRConfig(name="band", enabled=True, lateral_offset_m=(lo,hi), tilt_deg=(0.0,0.0),
                  yaw_deg=(0.0,0.0), peg_diameter_tol_frac=(0.0,0.0), friction=None,
                  start_height_m=(0.070,0.070))
    env = make_env(level="L0", variant="chamfer", dr=dr, max_steps=100, seed=5000)
    succ = 0; steps = []; fmax = 0.0; reasons = {}
    for k in range(N):
        obs, info = env.reset(seed=5000+k)
        n = 0
        while True:
            a,_ = model.predict(obs, deterministic=True)
            obs,r,te,trc,info = env.step(a)
            n += 1; fmax = max(fmax, info["force_norm_n"])
            if te or trc: break
        succ += int(info["success"]); steps.append(n)
        reasons[info["term_reason"]] = reasons.get(info["term_reason"], 0) + 1
    env.close()
    cells.append({"lateral_mm": [round(lo*1000,1), round(hi*1000,1)], "n": N,
                  "success": succ, "success_rate": round(succ/N,3),
                  "mean_steps": round(float(np.mean(steps)),1),
                  "max_force_n": round(fmax,2), "reasons": reasons})
    print("%-8s %5.1f-%-5.1f mm  %d/%d  steps %5.1f  F %6.2f  %s" % (
        tag, lo*1000, hi*1000, succ, N, float(np.mean(steps)), fmax, reasons))
outdir.mkdir(parents=True, exist_ok=True)
(outdir / (tag + "_lateral_sweep.json")).write_text(json.dumps({"tag": tag, "model": model_path, "cells": cells}, indent=2))
