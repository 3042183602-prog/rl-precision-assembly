import json, sys, csv
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from stable_baselines3 import PPO
from h1_assembly.dr import DRConfig
from h1_assembly import spec
from env_factory import make_env

model_path = sys.argv[1]
lo, hi = float(sys.argv[2]), float(sys.argv[3])
out = sys.argv[4]
dr = DRConfig(name="trace", enabled=True, lateral_offset_m=(lo, hi), tilt_deg=(0.0,0.0),
              yaw_deg=(0.0,0.0), peg_diameter_tol_frac=(0.0,0.0), friction=None,
              start_height_m=(0.070,0.070))
model = PPO.load(model_path, device="cpu")
rows = []
for seed in (7000, 7001, 7002, 7003):
    env = make_env(level="L0", variant="chamfer", dr=dr, max_steps=100, seed=seed)
    obs, info = env.reset(seed=seed)
    p = env.perc
    lat0 = p.lateral_m()
    ep = {"seed": seed, "initial_lateral_mm": round(lat0*1000,3), "steps": []}
    for k in range(100):
        a, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr_, info = env.step(a)
        ep["steps"].append({"k": k,
                            "action": [round(float(x),3) for x in a],
                            "lateral_mm": round(info["lateral_m"]*1000,3),
                            "depth_mm": round(info["depth_m"]*1000,3),
                            "force_n": round(info["force_norm_n"],3),
                            "in_bore": bool(info["in_bore"]),
                            "tilt_deg": round(info["tilt_deg"],3)})
        if te or tr_:
            ep["success"] = bool(info["success"])
            ep["reason"] = info["term_reason"]
            break
    rows.append(ep)
    env.close()

# summarise the lateral trajectory: does the policy actively reduce |lateral|?
summary = []
for ep in rows:
    lats = [s["lateral_mm"] for s in ep["steps"]]
    a0 = ep["initial_lateral_mm"]
    amin = min(lats)
    nb = [s for s in ep["steps"] if s["in_bore"]]
    first_in_bore = nb[0]["k"] if nb else None
    summary.append({"seed": ep["seed"], "initial_lateral_mm": a0,
                    "min_lateral_mm": round(amin,3),
                    "lateral_reduction_mm": round(a0 - amin,3),
                    "first_in_bore_step": first_in_bore,
                    "steps": len(ep["steps"]), "success": ep.get("success"),
                    "reason": ep.get("reason")})

with open(out, "w") as f:
    json.dump({"model": model_path, "lateral_range_mm": [lo*1000, hi*1000],
               "summary": summary, "episodes": rows}, f, indent=1)
print(json.dumps(summary, indent=1))
