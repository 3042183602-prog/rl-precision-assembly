"""Heuristic warm start for the M2.10 high-level policy (labels only; the executed policy is learned).

A discrete decision policy over {carry, insert, retreat} is hard to discover from scratch with PPO:
measured 0/8 for 7k decisions when the insert option had never paid off.  This script generates a
decision-level dataset with a transparent heuristic and behaviour-clones it into the PPO actor, so
the high level starts from "carry, and insert once the carry has stalled" and then improves by RL.

Heuristic (used ONLY for labels):
    hold nothing yet            -> carry
    peg held, tip error improving over the last option -> carry
    peg held, tip error stalled -> insert
    peg dropped                 -> retreat (recover posture) then carry
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch as th

th.set_num_threads(1)

from z210_hier_env import OPTIONS, make_hier_env


def heuristic(env, obs: np.ndarray, best_tip: float, stall: int, ever_held: bool = False,
              retreat_pending: bool = False) -> int:
    st = env.base._status()
    tip = float(np.linalg.norm(env.base.peg_tip_xy() - env.base.hole_xy))
    held = bool(st["in_gripper"]) and float(st["opening_m"]) < 0.045
    if not held:
        # before the first grasp the right move is CARRY; after a drop, back off and reseat
        if ever_held and float(st["insert_depth_m"]) < 0.012 and retreat_pending:
            return OPTIONS.index("retreat")      # one recovery option, then try again
        return OPTIONS.index("carry")
    if not (tip <= 0.006 or stall >= 3):
        return OPTIONS.index("carry")
    return OPTIONS.index("insert")


def collect(episodes: int, seed_base: int, stage: str = "full") -> Tuple[np.ndarray, np.ndarray]:
    env = make_hier_env(stage, dr=True)
    X: List[np.ndarray] = []
    Y: List[int] = []
    for i in range(episodes):
        obs, info = env.reset(seed=seed_base + i)
        best_tip, stall, ever_held, retreat_pending = 1e9, 0, False, False
        while True:
            st0 = env.base._status()
            held0 = bool(st0["in_gripper"]) and float(st0["opening_m"]) < 0.045
            if ever_held and not held0 and float(st0["insert_depth_m"]) < 0.012:
                retreat_pending = True
            ever_held = ever_held or held0
            a = heuristic(env, obs, best_tip, stall, ever_held, retreat_pending)
            if a == OPTIONS.index("retreat"):
                retreat_pending = False
            # Only MEANINGFUL decisions are labelled: once the peg has left the jaws without being
            # inserted the attempt is decided, and those states dominate the raw data (measured:
            # 1051 of 1265 labels were "retreat", which biases the warm start into retreating).
            if held0 or not ever_held:
                X.append(np.asarray(obs, np.float32).copy())
                Y.append(int(a))
            obs, r, term, trunc, info = env.step(a)
            st = env.base._status()
            tip = float(np.linalg.norm(env.base.peg_tip_xy() - env.base.hole_xy))
            if tip < best_tip - 2e-4:
                best_tip, stall = tip, 0
            else:
                stall += 1
            if term or trunc:
                break
    env.close()
    return np.stack(X), np.asarray(Y, np.int64)


def bc_into_policy(model, X: np.ndarray, Y: np.ndarray, epochs: int, lr: float) -> float:
    """Supervised warm start of the PPO actor (policy + value share the trunk)."""
    policy = model.policy
    opt = th.optim.Adam(policy.parameters(), lr=lr)
    obs_t = th.as_tensor(X)
    act_t = th.as_tensor(Y)
    n = len(X)
    for ep in range(epochs):
        perm = th.randperm(n)
        for start in range(0, n, 128):
            b = perm[start:start + 128]
            dist = policy.get_distribution(obs_t[b])
            logits = dist.distribution.logits
            loss = th.nn.functional.cross_entropy(logits, act_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with th.no_grad():
        dist = policy.get_distribution(obs_t)
        acc = float((dist.distribution.logits.argmax(1) == act_t).float().mean())
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description="M2.10 high-level BC warm start")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--out", default="results/z210/hier_warm.pt")
    args = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from z210_hier_env import make_hier_env as mk
    vec = DummyVecEnv([lambda: mk("full", dr=True)])
    model = PPO("MlpPolicy", vec, device="cpu", verbose=0, n_steps=64, batch_size=64, n_epochs=4,
                policy_kwargs={"net_arch": [128, 128]})
    X, Y = collect(args.episodes, 50000)
    acc = bc_into_policy(model, X, Y, args.epochs, args.lr)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print("[warm] samples %d  heuristic imitation accuracy %.3f  -> %s" % (len(X), acc, args.out),
          flush=True)
    counts = {OPTIONS[i]: int((Y == i).sum()) for i in range(len(OPTIONS))}
    print("[warm] label counts", json.dumps(counts), flush=True)
    vec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
