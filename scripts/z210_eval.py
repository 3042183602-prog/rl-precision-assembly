"""M2.10 formal evaluation of a hierarchical checkpoint on UNTOUCHED test seeds."""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, torch as th
th.set_num_threads(1)
from pathlib import Path
from stable_baselines3 import PPO
from z210_hier_env import make_hier_env, OPTIONS
from z28_pipeline import wilson_interval

model_path = sys.argv[1] if len(sys.argv) > 1 else "results/z210/hier/best"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/z210/final_eval")
test_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 140000
out.mkdir(parents=True, exist_ok=True)
model = PPO.load(model_path, device="cpu")


def run(seed, dr):
    env = make_hier_env("full", dr=dr)
    obs, info = env.reset(seed=seed)
    steps, options = 0, []
    while True:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        steps += 1
        options.append(info.get("option", "?"))
        if term or trunc:
            break
    st = env.base._status()
    env.close()
    return {"seed": seed, "success": bool(info.get("success")), "steps": steps,
            "depth_mm": 1000.0 * float(st["insert_depth_m"]), "tilt_deg": float(st["tilt_deg"]),
            "n_carry": options.count("carry"), "n_insert": options.count("insert"),
            "n_retreat": options.count("retreat")}


summary = {"model": model_path, "test_seed": test_seed}
rows_all = []
for cond, dr, base in (("nominal", False, test_seed), ("pose_dr", True, test_seed + 300)):
    rows = [run(base + i, dr) for i in range(30)]
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    summary[cond] = {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
                     "wilson": [round(float(lo), 3), round(float(hi), 3)],
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "depth_mm_mean": float(np.mean([r["depth_mm"] for r in rows])),
                     "retreats_mean": float(np.mean([r["n_retreat"] for r in rows]))}
    rows_all.extend({**r, "condition": cond} for r in rows)
    print("[%s] %d/%d  wilson [%.2f,%.2f]  depth %.1f mm  retreats %.1f" % (
        cond, ok, len(rows), lo, hi, summary[cond]["depth_mm_mean"],
        summary[cond]["retreats_mean"]), flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
import csv
with open(out / "per_episode.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_all[0].keys()))
    w.writeheader()
    for row in rows_all:
        w.writerow(row)
print("written", out / "summary.json", flush=True)
