"""M2.8 phase-gated student: one network, two heads (action regression + phase classification).

WHY.  Plain BC / DAgger regression on the 43-D observation reaches val MAE 0.04 and still scores
0/30: the expert's insertion depends on a DISCRETE decision ("the peg tip is aligned and levelled -
now descend"), and a smooth regression head averages descend and hold into a small downward action
that stands the peg on the plate ring and stalls (measured: depth stays 0 for 700 steps, 30/30 in
both conditions for BC and four DAgger rounds).

WHAT.  The same MLP gets a second head that predicts the expert PHASE (approach / grasp / lift /
over_hole / insert / release / hold) from the observation, and the executed action is the network's
own regression action PROJECTED onto the decision its own phase prediction implies:

    predicted "approach" / "hold"   -> gripper open, no descend
    predicted "grasp"               -> gripper closed
    predicted "lift" / "over_hole"  -> gripper closed, no descend
    predicted "insert"              -> gripper closed and a_z <= -0.35 (commit to the descent)
    predicted "release"             -> gripper open, hold the pose

Nothing here reads the simulator's hidden phase: the label comes from the network's own
classification of the 43-D observation, and the translation is a fixed phase->action projection
(the same idea as the phase-conditioned gripper policy of M2.6/M2.7).  The success criterion is
untouched.
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch as th
import torch.nn as nn

th.set_num_threads(int(os.environ.get("Z28_TORCH_THREADS", "1")))

from z28_pipeline import make_env, wilson_interval
from z28_expert import PHASES

PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}
OUT = Path("results/z28/phase_bc")


class PhaseStudent(nn.Module):
    """Shared trunk (43 -> 256 -> 256) with an action head (7) and a phase-classifier head (7)."""

    def __init__(self, obs_dim: int = 43, act_dim: int = 7, n_phases: int = len(PHASES),
                 hidden: int = 256) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh())
        self.action_head = nn.Linear(hidden, act_dim)
        self.phase_head = nn.Linear(hidden, n_phases)

    def forward(self, x: th.Tensor):
        h = self.trunk(x)
        return self.action_head(h), self.phase_head(h)


def load_aggregate(path: Path) -> Dict[str, np.ndarray]:
    blob = np.load(path, allow_pickle=True)
    phase = np.asarray(blob["phase"]).astype(str)
    labels = np.array([PHASE_INDEX[p] for p in phase], np.int64)
    return {"obs": np.asarray(blob["obs"], np.float32),
            "action": np.asarray(blob["action"], np.float32),
            "phase": labels, "train": np.asarray(blob["train_mask"], bool),
            "val": np.asarray(blob["val_mask"], bool)}


def train(data: Dict[str, np.ndarray], epochs: int, lr: float, coef_phase: float, seed: int,
          hidden: int = 256) -> PhaseStudent:
    th.manual_seed(seed)
    net = PhaseStudent(hidden=hidden)
    opt = th.optim.Adam(net.parameters(), lr=lr)
    obs = th.as_tensor(data["obs"])
    act = th.as_tensor(data["action"])
    ph = th.as_tensor(data["phase"])
    tr = th.as_tensor(data["train"])
    va = th.as_tensor(data["val"])
    for ep in range(1, epochs + 1):
        net.train()
        perm = th.randperm(int(tr.sum()))
        idx = th.nonzero(tr).squeeze(1)[perm]
        for start in range(0, len(idx), 256):
            b = idx[start:start + 256]
            a_hat, p_hat = net(obs[b])
            loss = nn.functional.mse_loss(a_hat, act[b]) + coef_phase * nn.functional.cross_entropy(
                p_hat, ph[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % max(1, epochs // 5) == 0 or ep == epochs:
            net.eval()
            with th.no_grad():
                a_va, p_va = net(obs[va])
                mse = float(nn.functional.mse_loss(a_va, act[va]))
                acc = float((p_va.argmax(1) == ph[va]).float().mean())
            print("  epoch %3d  val mse %.5f  val phase acc %.3f" % (ep, mse, acc), flush=True)
    return net


def gated_policy(net: PhaseStudent):
    """Network action + the phase->action projection described in the docstring."""
    def policy(obs: np.ndarray) -> np.ndarray:
        with th.no_grad():
            a_hat, p_hat = net(th.as_tensor(np.asarray(obs, np.float32)[None, :]))
        a = np.clip(a_hat[0].numpy(), -1.0, 1.0).astype(np.float32)
        phase = PHASES[int(p_hat[0].argmax())]
        if phase in ("approach", "hold"):
            a[6] = +1.0
            a[2] = max(a[2], 0.0)
        elif phase == "grasp":
            a[6] = -1.0
        elif phase in ("lift", "over_hole"):
            a[6] = -1.0
            a[2] = max(a[2], 0.0)
        elif phase == "insert":
            a[6] = -1.0
            a[2] = min(a[2], -0.35)      # the network says "insert": commit to descending
        elif phase == "release":
            a[6] = +1.0
            a[0:3] = 0.0
        return a.astype(np.float32)
    return policy


def evaluate(policy, episodes: int, seed_base: int) -> Dict[str, Any]:
    res = {}
    for cond, dr, base in (("nominal", False, seed_base), ("pose_dr", True, seed_base + 3000)):
        env = make_env(dr=dr)
        rows = []
        for i in range(episodes):
            obs, info = env.reset(seed=base + i, options={"peg_jitter": 1.0 if dr else 0.0})
            steps, depth_max = 0, 0.0
            while True:
                obs, r, term, trunc, info = env.step(policy(obs))
                steps += 1
                depth_max = max(depth_max, float(env._status()["insert_depth_m"]))
                if term or trunc:
                    break
            st = env._status()
            rows.append({"success": bool(info["success"]), "steps": steps,
                         "depth_max_mm": 1000.0 * depth_max,
                         "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
                         "tilt_deg": float(st["tilt_deg"])})
        env.close()
        ok = sum(r["success"] for r in rows)
        lo, hi = wilson_interval(ok, len(rows))
        res[cond] = {"episodes": len(rows), "success": ok,
                     "wilson": [round(float(lo), 3), round(float(hi), 3)],
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])),
                     "rows": rows}
        print("[phase_bc %s] %d/%d  steps %.0f  depth_max %.1f mm" % (
            cond, ok, len(rows), res[cond]["steps_mean"], res[cond]["depth_max_mm_mean"]),
            flush=True)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.8 phase-gated behaviour cloning")
    ap.add_argument("--dataset", default="results/z28/dataset/aggregate.npz")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--phase-coef", type=float, default=1.0)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=94000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_aggregate(Path(args.dataset))
    print("[phase_bc] dataset %d states (train %d / val %d)" % (
        len(data["obs"]), int(data["train"].sum()), int(data["val"].sum())), flush=True)
    net = train(data, args.epochs, args.lr, args.phase_coef, args.seed)
    th.save({"state_dict": net.state_dict()}, out / "student_phase_bc.pt")
    res = evaluate(gated_policy(net), args.eval_episodes, args.seed_base)
    summary = {"dataset": args.dataset, "epochs": args.epochs, "phase_coef": args.phase_coef,
               "nominal": {k: v for k, v in res["nominal"].items() if k != "rows"},
               "pose_dr": {k: v for k, v in res["pose_dr"].items() if k != "rows"}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("[phase_bc] nominal %d/%d  pose_dr %d/%d" % (
        res["nominal"]["success"], res["nominal"]["episodes"],
        res["pose_dr"]["success"], res["pose_dr"]["episodes"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
