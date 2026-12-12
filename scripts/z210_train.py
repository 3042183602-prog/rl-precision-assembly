"""M2.10 high-level PPO over discrete options {carry, insert, retreat}.

The two low-level skills are frozen; only the discrete decision policy is trained.  Reward comes from
the option-level potential in z210_hier_env (peg tip error, insertion depth, tilt, drop penalty,
success bonus).  Model selection is done on held-out validation seeds, never on the reported test set.
"""
from __future__ import annotations

import argparse, csv, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch as th

th.set_num_threads(1)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from z210_hier_env import OPTIONS, make_hier_env
from z28_pipeline import wilson_interval

OUT = Path("results/z210/hier")


def _fn(stage: str, dr: bool, seed: int):
    def thunk():
        env = make_hier_env(stage, dr=dr)
        env.reset(seed=seed)
        return env
    return thunk


def build_vec(stage: str, n_envs: int, seed: int, subproc: bool = True):
    fns = [_fn(stage, True, seed + 131 * i) for i in range(n_envs)]
    return SubprocVecEnv(fns) if subproc else DummyVecEnv(fns)


def rollout(model: PPO, env, seed: int, deterministic: bool = True) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed)
    decisions, options = 0, []
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(int(action))
        decisions += 1
        options.append(info.get("option", "?"))
        if term or trunc:
            break
    st = env.base._status()
    return {"seed": seed, "success": bool(info.get("success")), "decisions": decisions,
            "steps": int(info.get("steps", 0)),
            "depth_mm": 1000.0 * float(st["insert_depth_m"]),
            "tilt_deg": float(st["tilt_deg"]),
            "n_carry": options.count("carry"), "n_insert": options.count("insert"),
            "n_retreat": options.count("retreat")}


def evaluate(model: PPO, episodes: int, seed_base: int, dr: bool, stage: str = "full") -> Dict[str, Any]:
    env = make_hier_env(stage, dr=dr)
    rows = [rollout(model, env, seed_base + i) for i in range(episodes)]
    env.close()
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    return {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
            "wilson": [round(float(lo), 3), round(float(hi), 3)],
            "decisions_mean": float(np.mean([r["decisions"] for r in rows])),
            "depth_mm_mean": float(np.mean([r["depth_mm"] for r in rows])),
            "retreats_mean": float(np.mean([r["n_retreat"] for r in rows])), "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.10 high-level PPO over options")
    ap.add_argument("--steps", type=int, default=20000, help="high-level decisions")
    ap.add_argument("--n-envs", type=int, default=6)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1024)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--resume", default="")
    ap.add_argument("--final-episodes", type=int, default=30)
    ap.add_argument("--test-seed", type=int, default=130000)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    vec = build_vec("full", args.n_envs, args.seed)
    if args.resume and Path(args.resume).exists():
        model = PPO.load(args.resume, env=vec, device="cpu")
        print("[z210] resumed %s" % args.resume, flush=True)
    else:
        model = PPO("MlpPolicy", vec, device="cpu", verbose=0, n_steps=args.n_steps,
                    batch_size=128, n_epochs=10, gamma=0.98, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=args.ent_coef, learning_rate=args.lr,
                    policy_kwargs={"net_arch": [128, 128]})
        print("[z210] high-level policy over %s" % (OPTIONS,), flush=True)
    history: List[Dict[str, Any]] = []
    # NEVER start the best-tracker from -1 on a resume: that would happily overwrite a good
    # checkpoint with the first (possibly collapsed) evaluation.  Seed it with the loaded model.
    seed_val = evaluate(model, args.eval_episodes, 125000, dr=True)
    best = {"rate": seed_val["rate"], "step": int(model.num_timesteps),
            "val_success": seed_val["success"], "val_episodes": seed_val["episodes"]}
    model.save(str(out / "best"))
    print("[z210] resume baseline val %d/%d (kept as the incumbent best)" % (
        seed_val["success"], seed_val["episodes"]), flush=True)
    done = 0
    t0 = time.time()
    while done < args.steps:
        model.learn(total_timesteps=args.eval_every, reset_num_timesteps=False)
        done += args.eval_every
        val = evaluate(model, args.eval_episodes, 125000, dr=True)   # held-out validation band
        history.append({"steps": int(model.num_timesteps), "val_success": val["success"],
                        "val_episodes": val["episodes"], "val_depth_mm": val["depth_mm_mean"],
                        "val_retreats": val["retreats_mean"], "decisions_mean": val["decisions_mean"]})
        print("  %6d decisions  val %d/%d  depth %.1f mm  retreats %.1f  wall %.0fs" % (
            done, val["success"], val["episodes"], val["depth_mm_mean"], val["retreats_mean"],
            time.time() - t0), flush=True)
        if val["rate"] > best["rate"]:
            best = {"rate": val["rate"], "step": int(model.num_timesteps),
                    "val_success": val["success"], "val_episodes": val["episodes"]}
            model.save(str(out / "best"))
            print("    new best val %d/%d -> %s" % (val["success"], val["episodes"], out / "best.zip"),
                  flush=True)
    model.save(str(out / "final"))
    (out / "train_history.json").write_text(json.dumps(history, indent=1))
    with open(out / "train_history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader()
        for row in history:
            w.writerow(row)
    best_model = PPO.load(str(out / "best"), device="cpu")
    summary: Dict[str, Any] = {"options": list(OPTIONS), "best": best, "history": history,
                               "config": vars(args)}
    print("[z210] formal evaluation on FRESH seeds %d+" % args.test_seed, flush=True)
    for cond, dr, base in (("nominal", False, int(args.test_seed)),
                           ("pose_dr", True, int(args.test_seed) + 300)):
        res = evaluate(best_model, args.final_episodes, base, dr=dr)
        summary[cond] = {k: v for k, v in res.items() if k != "rows"}
        summary[cond + "_rows"] = res["rows"]
        print("[%s] %d/%d  wilson [%.2f,%.2f]  depth %.1f mm  retreats %.1f" % (
            cond, res["success"], res["episodes"], res["wilson"][0], res["wilson"][1],
            res["depth_mm_mean"], res["retreats_mean"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    rows = summary["nominal_rows"] + summary["pose_dr_rows"]
    with open(out / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print("[z210] nominal %d/%d  pose_dr %d/%d" % (
        summary["nominal"]["success"], summary["nominal"]["episodes"],
        summary["pose_dr"]["success"], summary["pose_dr"]["episodes"]), flush=True)
    vec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
