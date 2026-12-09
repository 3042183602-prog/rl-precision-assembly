"""Record per-step contact/depth traces for representative episodes (for figures)."""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from h1_assembly import spec
from h1_assembly.dr import DRConfig
from env_factory import make_env


def load_policy(path):
    from stable_baselines3 import PPO, SAC
    try:
        return PPO.load(path, device="cpu"), "PPO"
    except Exception:
        return SAC.load(path, device="cpu"), "SAC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="L2,L3,L4")
    ap.add_argument("--variants", default="chamfer,flat")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=15000)
    ap.add_argument("--out", default="results/traces")
    args = ap.parse_args()
    policy, algo = load_policy(args.model)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dr = DRConfig(name="lat", enabled=True, lateral_offset_m=(0.0, 0.002), tilt_deg=(0.0, 0.0),
                  yaw_deg=(0.0, 0.0), peg_diameter_tol_frac=(0.0, 0.0), friction=None,
                  start_height_m=(0.070, 0.070))
    rows = []
    for level in [x.strip() for x in args.levels.split(",")]:
        for variant in [x.strip() for x in args.variants.split(",")]:
            env = make_env(level=level, variant=variant, dr=dr, max_steps=100, seed=args.seed0)
            for k in range(args.episodes):
                obs, _ = env.reset(seed=args.seed0 + k)
                t = 0
                while True:
                    a, _ = policy.predict(obs, deterministic=True)
                    obs, r, te, tr, info = env.step(a)
                    t += 1
                    rows.append({"level": level, "variant": variant, "episode": k,
                                 "t_s": round(t / spec.CONTROL_HZ, 4), "step": t,
                                 "force_n": round(float(info["force_norm_n"]), 5),
                                 "depth_mm": round(float(info["depth_m"]) * 1000.0, 4),
                                 "raw_depth_mm": round(float(info["raw_depth_m"]) * 1000.0, 4),
                                 "lateral_mm": round(float(info["lateral_m"]) * 1000.0, 4),
                                 "tilt_deg": round(float(info["tilt_deg"]), 4),
                                 "success": bool(info["success"]),
                                 "term_reason": info["term_reason"]})
                    if te or tr:
                        break
            env.close()
    p = out / "force_depth_traces.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", p, len(rows), "rows")


if __name__ == "__main__":
    main()