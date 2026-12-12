"""M2.9: curriculum PPO that learns the INSERTION sub-skill and then the whole peg-in-hole task.

Pipeline: reset-distribution curriculum over the M2.9 handoff envs

    insert  -> over_hole -> lift -> grasp -> full

with PPO on the M2.8 task (43-D observation, 7-D action, unchanged success predicate).  The actor is
initialised from the DAgger-r3 behaviour-cloning student, which already grasps, lifts and carries
30/30 but never inserts: the network cannot represent the expert discrete "descend now" decision.

Promotion rule (measured, not scheduled): a stage is promoted when a deterministic 8-episode
evaluation at that stage reaches >= 6 successes.  Every promotion is logged with its numbers.

The final report is always run on the FULL task from the real reset (handoff=None), 30 nominal
(deterministic) + 30 pose-DR episodes on fresh seeds - the same protocol as M2.8.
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
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from z29_curriculum import STAGE_DEFAULTS, stage_env
from z28_pipeline import load_student, wilson_interval

OUT = Path("results/z29")
STAGES = ("insert", "over_hole", "lift", "grasp", "full")
ACTOR_COPY = (
    ("net.0.weight", "mlp_extractor.policy_net.0.weight"),
    ("net.0.bias", "mlp_extractor.policy_net.0.bias"),
    ("net.2.weight", "mlp_extractor.policy_net.2.weight"),
    ("net.2.bias", "mlp_extractor.policy_net.2.bias"),
    ("net.4.weight", "action_net.weight"),
    ("net.4.bias", "action_net.bias"),
)


def _env_fn(stage: str, seed: int):
    def thunk():
        env = stage_env(stage, dr=True)
        env.reset(seed=seed)
        return env
    return thunk


def build_vec(stage: str, n_envs: int, seed: int, subproc: bool = True):
    fns = [_env_fn(stage, seed + 97 * i) for i in range(n_envs)]
    return SubprocVecEnv(fns) if subproc else DummyVecEnv(fns)


def make_model(vec, out: Path) -> PPO:
    model = PPO("MlpPolicy", vec, device="cpu", verbose=0, n_steps=512, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.001,
                learning_rate=3.0e-4, policy_kwargs={"net_arch": [256, 256]})
    # small exploration: the peg hangs 80 mm below the grip like a pendulum (period ~0.57 s) and a
    # lateral action beyond ~1.5 mm/step rolls it out of the jaws, so log_std -2.5 = 0.082 action
    # units = 0.8 mm/step and 0.23 deg/step is the largest noise that survives contact
    with th.no_grad():
        model.policy.log_std.data.fill_(-2.5)
        model.policy.log_std.data[6] = -4.0      # the gripper channel must not explore: letting go
        #                                          before the peg is in the bore ends the attempt
    return model


def init_actor_from_student(model: PPO, student: Path) -> int:
    net = load_student(student)
    sd, target = net.state_dict(), model.policy.state_dict()
    copied = 0
    for k_src, k_dst in ACTOR_COPY:
        if k_src in sd and k_dst in target:
            with th.no_grad():
                target[k_dst].copy_(sd[k_src])
            copied += 1
    model.policy.load_state_dict(target)
    return copied


def rollout(model: PPO, env, seed: int, deterministic: bool = True) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed)
    steps, depth_max = 0, 0.0
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        depth_max = max(depth_max, float(env.base._status()["insert_depth_m"]))
        if term or trunc:
            break
    st = env.base._status()
    return {"seed": seed, "handoff": env.handoff or "full", "success": bool(info["success"]),
            "steps": steps, "depth_max_mm": 1000.0 * depth_max,
            "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
            "tilt_deg": float(st["tilt_deg"]), "xy_mm": 1000.0 * float(st["peg_xy_error"])}


def eval_stage(model: PPO, stage: str, episodes: int, seed_base: int) -> Dict[str, Any]:
    env = stage_env(stage, dr=True)
    rows = [rollout(model, env, seed_base + i) for i in range(episodes)]
    env.close()
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    return {"stage": stage, "episodes": len(rows), "success": ok,
            "rate": ok / len(rows), "wilson": [round(float(lo), 3), round(float(hi), 3)],
            "steps_mean": float(np.mean([r["steps"] for r in rows])),
            "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])), "rows": rows}


def eval_full(model: PPO, episodes: int, seed_base: int) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for cond, dr, base in (("nominal", False, seed_base), ("pose_dr", True, seed_base + 3000)):
        env = stage_env("full", dr=dr)
        rows = [rollout(model, env, base + i) for i in range(episodes)]
        env.close()
        ok = sum(r["success"] for r in rows)
        lo, hi = wilson_interval(ok, len(rows))
        res[cond] = {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
                     "wilson": [round(float(lo), 3), round(float(hi), 3)],
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])),
                     "rows": rows}
        print("[full %s] %d/%d  steps %.0f  depth_max %.1f mm" % (
            cond, ok, len(rows), res[cond]["steps_mean"], res[cond]["depth_max_mm_mean"]), flush=True)
    return res


def train_stage(model: PPO, stage: str, steps: int, eval_every: int, eval_episodes: int,
                promote_at: float, out: Path, seed_base: int, history: List[Dict]) -> bool:
    done = 0
    best_rate = -1.0
    while done < steps:
        model.learn(total_timesteps=eval_every, reset_num_timesteps=False)
        done += eval_every
        res = eval_stage(model, stage, eval_episodes, seed_base)
        history.append({"stage": stage, "steps": int(model.num_timesteps), "eval": res["success"],
                        "episodes": res["episodes"], "rate": res["rate"],
                        "depth_max_mm_mean": res["depth_max_mm_mean"],
                        "steps_mean": res["steps_mean"]})
        print("  [%s] %6d steps  eval %d/%d  depth_max %.1f mm" % (
            stage, done, res["success"], res["episodes"], res["depth_max_mm_mean"]), flush=True)
        if res["rate"] > best_rate:
            best_rate = res["rate"]
            model.save(str(out / ("best_%s" % stage)))
        if res["rate"] >= promote_at:
            print("  [%s] promoted at %d steps (%.2f)" % (stage, done, res["rate"]), flush=True)
            return True
    return False


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.9 curriculum PPO")
    ap.add_argument("--student", default="results/z28/dagger/round03/student_dagger_r3.pt")
    ap.add_argument("--stages", default="insert,over_hole,lift,grasp,full")
    ap.add_argument("--steps-per-stage", type=int, default=120000)
    ap.add_argument("--n-envs", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=3072)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--promote-at", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--resume", default="")
    ap.add_argument("--final-episodes", type=int, default=30)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    stages = [s for s in args.stages.split(",") if s in STAGE_DEFAULTS]
    history: List[Dict] = []
    stage = stages[0]
    vec = build_vec(stage, args.n_envs, args.seed)
    if args.resume and Path(args.resume).exists():
        model = PPO.load(args.resume, env=vec, device="cpu")
        print("[z29] resumed %s" % args.resume, flush=True)
    else:
        model = make_model(vec, out)
        n = init_actor_from_student(model, Path(args.student))
        print("[z29] actor initialised from %s (%d tensors); stage %s" % (args.student, n, stage),
              flush=True)
    model.learning_rate = float(args.lr)
    for idx, stage in enumerate(stages):
        if idx > 0 or stage != stages[0]:
            pass
        if stage != model.get_env().get_attr("handoff")[0] if hasattr(model.get_env(), "get_attr") else False:
            pass
        promoted = train_stage(model, stage, args.steps_per_stage, args.eval_every,
                               args.eval_episodes, args.promote_at, out, 50000 + 1000 * idx,
                               history)
        model.save(str(out / ("final_%s" % stage)))
        if not promoted:
            print("  [%s] NOT promoted after %d steps; stopping the curriculum here" % (
                stage, args.steps_per_stage), flush=True)
            break
        if idx + 1 < len(stages):
            next_stage = stages[idx + 1]
            vec.close()
            vec = build_vec(next_stage, args.n_envs, args.seed + 1)
            model.set_env(vec)
            print("[z29] promoted to stage %s" % next_stage, flush=True)
    (out / "train_history.json").write_text(json.dumps(history, indent=1))
    with open(out / "train_history.csv", "w", newline="") as fh:
        if history:
            w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            w.writeheader()
            for row in history:
                w.writerow(row)
    final_model = PPO.load(str(out / "final_full"), device="cpu") if (out / "final_full.zip").exists() else model
    full = eval_full(final_model, args.final_episodes, 94000)
    summary = {"student": args.student, "stages": stages, "history": history,
               "nominal": {k: v for k, v in full["nominal"].items() if k != "rows"},
               "pose_dr": {k: v for k, v in full["pose_dr"].items() if k != "rows"},
               "config": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(full["pose_dr"]["rows"][0].keys()) + ["condition"])
        w.writeheader()
        for cond in ("nominal", "pose_dr"):
            for row in full[cond]["rows"]:
                w.writerow({**row, "condition": cond})
    print("[z29] FINAL full task: nominal %d/%d  pose_dr %d/%d" % (
        full["nominal"]["success"], full["nominal"]["episodes"],
        full["pose_dr"]["success"], full["pose_dr"]["episodes"]), flush=True)
    vec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
