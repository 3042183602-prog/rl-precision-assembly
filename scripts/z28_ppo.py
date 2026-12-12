"""M2.8 PPO fine-tuning of a behaviour-cloned peg-in-hole student (43-D obs, 7-D action).

Why this stage exists (all measured, see results/z28):
  * the scripted expert inserts 30/30 nominal and 30/30 pose-DR in 103 / 133 steps;
  * BC (val MAE 0.040) and four DAgger rounds reach 0/30 pose-DR: the student grasps, lifts and
    carries correctly but cannot reproduce the sub-millimetre tip alignment, so it hovers over the
    bore and never enters (it is a feed-forward MLP imitating a closed-loop controller).

Design:
  * actor initialised from the student, critic re-initialised, KL anchor to the frozen student on a
    bank of expert states plus a small BC term on the same bank (PPOSeq from z1_ppo_seq, which
    implements the analytic reference KL);
  * exploration is deliberately SMALL (log_std = -2.0); a BC student is destroyed by large noise;
  * dense shaping is added ONLY here, in a training wrapper, and only as a potential on measured
    quantities, so the environment's own success predicate is untouched:
        r_shape = 0.30 * (-min(1, tip_err/0.010))          alignment potential
                + 0.30 *  min(1, depth/0.020)              insertion potential
                + 1.00 *  max(0, depth_t - depth_t-1)/0.020 depth progress
    where tip_err is the lateral distance of the PEG TIP from the hole axis (the quantity the task
    actually needs) and depth is the measured insertion depth;
  * best checkpoint is kept by pose-DR success, and the formal report is 30 nominal +
    30 pose-DR episodes on fresh seeds.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np
import torch as th

# MuJoCo stepping is single-threaded and the networks are tiny: letting torch spawn one thread per
# core makes the two competing processes thrash (measured: < 50 env steps/s versus 170/s on one
# thread), so pin the intra-op thread count unless the caller asks otherwise.
th.set_num_threads(int(os.environ.get("Z28_TORCH_THREADS", "1")))

from z28_peg_env import Z28PegHoleEnv, MAX_STEPS
from z28_pipeline import load_student, make_env, wilson_interval
from z1_ppo_seq import PPOSeq

OUT = Path("results/z28/ppo")
ACTOR_COPY = (
    ("net.0.weight", "mlp_extractor.policy_net.0.weight"),
    ("net.0.bias", "mlp_extractor.policy_net.0.bias"),
    ("net.2.weight", "mlp_extractor.policy_net.2.weight"),
    ("net.2.bias", "mlp_extractor.policy_net.2.bias"),
    ("net.4.weight", "action_net.weight"),
    ("net.4.bias", "action_net.bias"),
)


class PPOSeq43(PPOSeq):
    """PPOSeq with the reference-bank shape check relaxed from the Z1 46-D obs to the 43-D task."""

    def set_kl_reference(self, obs: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray,
                         coef: float) -> None:  # type: ignore[override]
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        mean = np.asarray(ref_mean, dtype=np.float32)
        if mean.ndim == 1:
            mean = np.tile(mean.reshape(1, -1), (obs.shape[0], 1))
        std = np.asarray(ref_std, dtype=np.float32)
        if std.ndim == 1:
            std = np.tile(std.reshape(1, -1), (obs.shape[0], 1))
        if mean.shape[0] != obs.shape[0] or std.shape[0] != obs.shape[0]:
            raise ValueError("reference bank rows must match obs rows")
        self.kl_ref_obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        self.kl_ref_mean = th.as_tensor(mean, dtype=th.float32, device=self.device)
        self.kl_ref_std = th.as_tensor(std, dtype=th.float32, device=self.device)
        self.set_kl_coef(coef)


class ShapingEnv(gym.Wrapper):
    """Gymnasium wrapper that adds the dense alignment/insertion potential from the module docstring."""

    def __init__(self, env: Z28PegHoleEnv) -> None:
        super().__init__(env)
        self._prev_depth = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_depth = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        st = self.env._status()
        tip_err = float(np.linalg.norm(self.env.peg_tip_xy() - self.env.hole_xy))
        depth = float(st["insert_depth_m"])
        shape = (0.30 * (-min(1.0, tip_err / 0.010))
                 + 0.30 * min(1.0, depth / 0.020)
                 + 1.00 * max(0.0, depth - self._prev_depth) / 0.020)
        self._prev_depth = depth
        return obs, float(reward) + shape, terminated, truncated, info


def make_training_env(dr: bool = True) -> ShapingEnv:
    return ShapingEnv(make_env(dr=dr))


def build_model(student: Path, kl_obs: np.ndarray, kl_mean: np.ndarray, kl_std: np.ndarray,
                bc_obs: np.ndarray, bc_act: np.ndarray, n_steps: int, lr: float,
                kl_coef: float, bc_coef: float, seed: int = 0):
    from stable_baselines3.common.vec_env import DummyVecEnv
    vec = DummyVecEnv([lambda: make_training_env(True)])
    model = PPOSeq43("MlpPolicy", vec, device="cpu", verbose=0, n_steps=int(n_steps),
                     batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                     ent_coef=0.0005, learning_rate=float(lr), seed=int(seed),
                     kl_coef=float(kl_coef),
                     policy_kwargs={"net_arch": [256, 256]})
    net = load_student(student)
    sd, target = net.state_dict(), model.policy.state_dict()
    for k_src, k_dst in ACTOR_COPY:
        with th.no_grad():
            target[k_dst].copy_(sd[k_src])
    model.policy.load_state_dict(target)
    with th.no_grad():
        model.policy.log_std.data.fill_(-2.0)
    model.set_kl_reference(kl_obs, kl_mean, kl_std, float(kl_coef))
    model.set_bc_bank(bc_obs, bc_act, float(bc_coef))
    return model


def student_reference_bank(student: Path, dataset: Path, n_ref: int = 512, n_bc: int = 512,
                           seed: int = 0):
    """Reference statistics of the frozen student and a BC bank drawn from the expert dataset."""
    blob = np.load(dataset, allow_pickle=True)
    obs, act = np.asarray(blob["obs"], np.float32), np.asarray(blob["action"], np.float32)
    phase = np.asarray(blob["phase"]).astype(str) if "phase" in blob else None
    rng = np.random.default_rng(seed)
    idx_ref = rng.choice(len(obs), size=min(n_ref, len(obs)), replace=False)
    net = load_student(student)
    with th.no_grad():
        mean = net(th.as_tensor(obs[idx_ref])).numpy().astype(np.float32)
    std = np.full_like(mean, 0.135, dtype=np.float32)     # matches log_std = -2.0
    if phase is not None:
        keep = np.isin(phase, ("over_hole", "insert", "release"))
        pool = np.where(keep)[0] if keep.any() else np.arange(len(obs))
    else:
        pool = np.arange(len(obs))
    idx_bc = rng.choice(pool, size=min(n_bc, len(pool)), replace=False)
    return obs[idx_ref], mean, std, obs[idx_bc], act[idx_bc]


def rollout(model, dr: bool, seed: int) -> Dict[str, Any]:
    env = make_env(dr=dr)
    obs, info = env.reset(seed=seed, options={"peg_jitter": 1.0 if dr else 0.0})
    steps, stages = 0, {"grasped": False, "lifted": False, "over_hole": False, "inserted": False}
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(np.asarray(action, np.float32))
        st = env._status()
        steps += 1
        if st["in_gripper"] and st["opening_m"] < 0.045:
            stages["grasped"] = True
        if stages["grasped"] and float(st["peg_pos"][2]) > env.plate_top_z:
            stages["lifted"] = True
        if float(np.linalg.norm(st["peg_pos"][:2] - env.hole_xy)) <= 0.010 and                 float(st["peg_pos"][2]) > env.plate_top_z:
            stages["over_hole"] = True
        if float(st["insert_depth_m"]) >= 0.012:
            stages["inserted"] = True
        if term or trunc:
            break
    st = env._status()
    row = {"seed": seed, "success": bool(info["success"]), "steps": steps,
           "depth_mm": 1000.0 * float(st["insert_depth_m"]), "tilt_deg": float(st["tilt_deg"]),
           "xy_mm": 1000.0 * float(st["peg_xy_error"]), **stages}
    env.close()
    return row


def evaluate(model, episodes: int, seed_base: int, tag: str = "") -> Dict[str, Any]:
    res = {}
    for cond, dr, base in (("nominal", False, seed_base), ("pose_dr", True, seed_base + 3000)):
        rows = [rollout(model, dr, base + i) for i in range(episodes)]
        ok = sum(r["success"] for r in rows)
        lo, hi = wilson_interval(ok, len(rows))
        res[cond] = {"episodes": len(rows), "success": ok, "success_rate": ok / len(rows),
                     "wilson_lower": lo, "wilson_upper": hi,
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "depth_mm_mean": float(np.mean([r["depth_mm"] for r in rows])),
                     "grasped": int(sum(r["grasped"] for r in rows)),
                     "lifted": int(sum(r["lifted"] for r in rows)),
                     "over_hole": int(sum(r["over_hole"] for r in rows)),
                     "inserted": int(sum(r["inserted"] for r in rows)), "rows": rows}
        print("[eval %s%s] %s %d/%d  steps %.1f" % (tag, cond, cond, ok, len(rows),
                                                   res[cond]["steps_mean"]), flush=True)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.8 PPO fine-tuning")
    ap.add_argument("--student", default="results/z28/dagger/round03/student_dagger_r3.pt")
    ap.add_argument("--dataset", default="results/z28/dataset/peg_dataset.npz")
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--n-steps", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--kl-coef", type=float, default=0.5)
    ap.add_argument("--bc-coef", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--eval-only", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)

    if args.eval_only:
        model = PPOSeq43.load(args.eval_only, device="cpu")
        res = evaluate(model, 30, 94000, tag="best:")
        (out / "eval_summary.json").write_text(json.dumps(res, indent=1))
        return 0

    kl_obs, kl_mean, kl_std, bc_obs, bc_act = student_reference_bank(
        Path(args.student), Path(args.dataset), seed=args.seed)
    model = build_model(Path(args.student), kl_obs, kl_mean, kl_std, bc_obs, bc_act,
                        args.n_steps, args.lr, args.kl_coef, args.bc_coef, seed=args.seed)
    print("[ppo] actor initialised from %s; kl_coef %.2f bc_coef %.2f log_std -2.0"
          % (args.student, args.kl_coef, args.bc_coef), flush=True)

    before = evaluate(model, args.eval_episodes, 77000, tag="before:")
    (out / "eval_before_ppo.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items()
                                                               if kk != "rows"}
                                                          for k, v in before.items()}, indent=1))
    history: List[Dict[str, Any]] = []
    best = {"success": -1.0, "chunk": -1}
    n_chunks = max(1, int(args.steps) // int(args.n_steps))
    t0 = time.time()
    for chunk in range(1, n_chunks + 1):
        model.learn(total_timesteps=int(args.n_steps), reset_num_timesteps=False)
        if chunk % int(args.eval_every) == 0 or chunk == n_chunks:
            res = evaluate(model, args.eval_episodes, 77000, tag="chunk%d:" % chunk)
            rate = res["pose_dr"]["success"] / max(1, res["pose_dr"]["episodes"])
            kl = float(getattr(model, "last_kl_ref", 0.0))
            bc = float(getattr(model, "last_bc_aux", 0.0))
            history.append({"chunk": chunk, "steps": int(model.num_timesteps),
                            "pose_dr_successes": res["pose_dr"]["success"],
                            "nominal_successes": res["nominal"]["success"],
                            "kl_ref": kl, "bc_aux": bc})
            print("  chunk %3d  steps %6d  kl_ref %.3f  bc_aux %.4f  wall %.0fs"
                  % (chunk, model.num_timesteps, kl, bc, time.time() - t0), flush=True)
            if rate > best["success"]:
                best = {"success": rate, "chunk": chunk, "steps": int(model.num_timesteps),
                        "pose_dr_successes": res["pose_dr"]["success"],
                        "nominal_successes": res["nominal"]["success"]}
                model.save(str(out / "best"))
                print("   new best pose-DR %d/%d -> %s" % (res["pose_dr"]["success"],
                                                           res["pose_dr"]["episodes"],
                                                           out / "best.zip"), flush=True)
    model.save(str(out / "final"))
    (out / "train_history.json").write_text(json.dumps(history, indent=1))
    print("[ppo] best: %s" % json.dumps(best), flush=True)

    best_model = PPOSeq43.load(str(out / "best"), device="cpu") if (out / "best.zip").exists() else model
    final = evaluate(best_model, 30, 94000, tag="final:")
    summary = {"student": args.student, "best": best, "history": history,
               "nominal": {k: v for k, v in final["nominal"].items() if k != "rows"},
               "pose_dr": {k: v for k, v in final["pose_dr"].items() if k != "rows"},
               "before_ppo": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                              for k, v in before.items()},
               "config": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    import csv
    with open(out / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(final["pose_dr"]["rows"][0].keys()) + ["condition"])
        w.writeheader()
        for cond in ("nominal", "pose_dr"):
            for row in final[cond]["rows"]:
                w.writerow({**row, "condition": cond})
    print("[ppo] nominal %d/30  pose_dr %d/30" % (final["nominal"]["success"],
                                                  final["pose_dr"]["success"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
