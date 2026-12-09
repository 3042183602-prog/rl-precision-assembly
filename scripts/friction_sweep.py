import json, sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from stable_baselines3 import PPO
from h1_assembly.dr import DRConfig
from env_factory import make_env

model_path, tag, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
model = PPO.load(model_path, device="cpu")
BANDS = [(0.20,0.40),(0.40,0.60),(0.60,0.80),(0.80,1.00)]
N = 10
rows = []
def wilson(k,n):
    from math import sqrt
    if n==0: return [0.0,0.0]
    p=k/n; z=1.959963985; den=1+z*z/n
    c=(p+z*z/(2*n))/den; h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(max(0.0,c-h),4), round(min(1.0,c+h),4)]
print("=== %s ===" % tag)
for lo, hi in BANDS:
    dr = DRConfig(name="f", enabled=True, lateral_offset_m=(0.0,0.003), tilt_deg=(0.0,0.0),
                  yaw_deg=(0.0,0.0), peg_diameter_tol_frac=(0.0,0.0), friction=(lo,hi),
                  start_height_m=(0.070,0.070))
    env = make_env(level="L0", variant="chamfer", dr=dr, max_steps=100, seed=5300)
    succ=0; steps=[]; fmax=0.0; reasons={}; pen=0.0
    for k in range(N):
        obs, info = env.reset(seed=5300+k)
        m=0; done=False
        while not done and m < 100:
            a,_ = model.predict(obs, deterministic=True)
            obs,r,te,trc,info = env.step(a)
            m+=1; fmax=max(fmax, info["force_norm_n"]); pen=max(pen, info["max_penetration_mm"]); done=bool(te or trc)
        succ+=int(info["success"]); steps.append(m)
        reasons[info["term_reason"]] = reasons.get(info["term_reason"],0)+1
    env.close()
    rows.append({"friction":[lo,hi],"n":N,"success":succ,
                 "success_rate":round(succ/N,3),"wilson95":wilson(succ,N),
                 "mean_steps":round(float(np.mean(steps)),1),
                 "max_force_n":round(fmax,2),"max_penetration_mm":round(pen,3),"reasons":reasons})
    print("  %-12s %2d/%d  steps %5.1f  Fmax %6.2f  %s" % (
        "mu %.2f-%.2f" % (lo,hi), succ, N, float(np.mean(steps)), fmax, reasons))
outdir.mkdir(parents=True, exist_ok=True)
(outdir/(tag+"_friction_sweep.json")).write_text(json.dumps({"tag":tag,"model":model_path,"cells":rows}, indent=2))
