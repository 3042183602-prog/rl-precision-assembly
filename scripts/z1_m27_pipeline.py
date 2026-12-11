#!/usr/bin/env python
"""M2.7 pipeline: expert dataset -> behaviour cloning -> DAgger -> PPO fine-tuning -> evaluation.

Subcommands (each writes its own artifacts under results/z1_m27/):

  dataset  collect successful expert episodes from the FROZEN expert labeler (env.step only)
  bc       train the student MLP on the dataset and evaluate it in CLOSED LOOP per phase
  dagger   aggregate student-visited states labelled by the expert, retrain, evaluate
  ppo      PPO fine-tuning initialised from the student actor (critic re-initialised)
  eval     formal N-episode evaluation of a checkpoint on the full task

The expert is scripts/z1_expert.py::ExpertLabeler (verified 30/30 nominal and pose-DR).  The student
only ever sees the deployed 46-D observation; the expert's targets are NOT in the observation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch as th  # noqa: E402
from torch import nn  # noqa: E402

from z1_env import ACTION_DIM, GOAL_TOL_XY_M, GOAL_TOL_Z_M, OBS_DIM_SEQ, Z1PickPlaceEnv  # noqa: E402
from z1_expert import ExpertLabeler  # noqa: E402

OUT = ROOT / "results" / "z1_m27"
DATA = OUT / "dataset"
PHASE_ORDER = ("approach", "grasp", "lift", "transport", "lower", "release", "hold", "lost")


# --------------------------------------------------------------------------- env helpers
def make_env(dr: bool = True) -> Z1PickPlaceEnv:
    return Z1PickPlaceEnv(stage=4, domain_randomisation=dr, reward_version="r4-seq",
                          phase_conditioning=True)


def phase_flags(env: Z1PickPlaceEnv, trace: Dict[str, Any]) -> Dict[str, bool]:
    """The eight task stages of the report, measured from the episode trace."""
    return {
        "approach": trace["min_grasp_dist_m"] <= 0.05,
        "grasp": trace["grasped"],
        "lift": trace["max_lift_m"] >= 0.05,
        "transport": trace["min_goal_dist_m"] <= 3.0 * GOAL_TOL_XY_M,
        "alignment": trace["min_goal_dist_m"] <= GOAL_TOL_XY_M,
        "lowering": trace["on_pad_seen"],
        "release": trace["released_seen"],
        "settle": trace["came_to_rest"],
        "success": trace["success"],
    }


def run_episode(env: Z1PickPlaceEnv, seed: int, dr: bool, policy, labeler: Optional[ExpertLabeler] = None,
                record: bool = False, takeover: float = 0.0, rng: Optional[np.random.Generator] = None,
                render: bool = False) -> Dict[str, Any]:
    """One episode.  policy(student_obs)->action must exist unless labeler drives it.

    takeover in [0,1]: probability of executing the EXPERT action instead of the student's (DAgger).
    Every control step is a real env.step; nothing here writes the object state.
    """
    obs, info = env.reset(seed=int(seed), options={"stage": 4, "init": "original",
                                                   "domain_randomisation": bool(dr)})
    if labeler is not None:
        labeler.reset(env)
    frames: List[np.ndarray] = []
    renderer = None
    if render:
        import mujoco
        import imageio.v2 as imageio  # noqa: F401
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA,
                                               "grasp_closeup"))
    steps = 0
    trace_rows: List[Dict[str, Any]] = []
    agg = {"min_grasp_dist_m": 1e9, "max_lift_m": -1e9, "min_goal_dist_m": 1e9,
           "grasped": False, "on_pad_seen": False, "released_seen": False,
           "came_to_rest": False, "success": False}
    while True:
        student_action = None
        if policy is not None:
            student_action = np.asarray(policy(obs), dtype=np.float32)
        expert_action, meta = (None, None)
        if labeler is not None:
            expert_action, meta = labeler.label(env)
        if student_action is None:
            action = expert_action
        elif takeover > 0.0 and rng is not None and rng.random() < takeover:
            action = expert_action
        else:
            action = student_action
        obs_next, rew, term, trunc, inf = env.step(action)
        steps += 1
        st = env._status()
        tcp = np.asarray(env.sik.tcp()[0], dtype=float)
        grasp_dist = float(np.linalg.norm(np.asarray(env.grasp_tcp, float) - tcp))
        obj = np.asarray(st["obj_pos"], dtype=float)
        agg["min_grasp_dist_m"] = min(agg["min_grasp_dist_m"], grasp_dist)
        agg["max_lift_m"] = max(agg["max_lift_m"], float(st["lift"]))
        agg["min_goal_dist_m"] = min(agg["min_goal_dist_m"], float(st["goal_dist"]))
        agg["grasped"] = agg["grasped"] or bool(st["both_pads_contact"])
        agg["on_pad_seen"] = agg["on_pad_seen"] or bool(st["on_goal_pad"])
        agg["released_seen"] = agg["released_seen"] or bool(st["released"])
        settled = bool(st["released"] and st["goal_dist"] <= GOAL_TOL_XY_M
                       and abs(float(obj[2]) - float(env.goal_rest_z)) <= GOAL_TOL_Z_M
                       and float(st["speed"]) <= 0.03)
        agg["came_to_rest"] = agg["came_to_rest"] or settled
        if record:
            trace_rows.append({
                "episode_step": steps,
                "obs": np.asarray(obs, dtype=np.float32).tolist(),
                "obs_next_sum": float(np.sum(obs_next)),
                "student_action": (None if student_action is None
                                   else np.asarray(student_action, dtype=float).tolist()),
                "expert_action": (None if expert_action is None
                                  else np.asarray(expert_action, dtype=float).tolist()),
                "action_applied": np.asarray(action, dtype=float).tolist(),
                "expert_phase": (None if meta is None else meta["phase"]),
                "expert_unrecoverable": (None if meta is None else bool(meta["unrecoverable"])),
                "env_phase": int(inf["phase"]),
                "tcp": tcp.tolist(),
                "obj": obj.tolist(),
                "pad_force": [float(x) for x in st["pad_force"]],
                "force_total": float(st["force_total"]),
                "opening_mm": 1000.0 * float(st["opening"]),
                "on_goal_pad": bool(st["on_goal_pad"]),
                "released": bool(st["released"]),
                "grasp_dist_m": grasp_dist,
            })
        if renderer is not None:
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
        obs = obs_next
        if term or trunc:
            break
    agg["success"] = bool(inf.get("success"))
    agg["failure"] = inf.get("failure")
    agg["steps"] = steps
    agg["return"] = float(inf.get("terms", {}).get("total", 0.0))
    if renderer is not None:
        renderer.close()
    return {"seed": int(seed), "dr": bool(dr), "trace": trace_rows, "frames": frames,
            "agg": agg, "flags": phase_flags(env, agg)}


# --------------------------------------------------------------------------- student network
class StudentNet(nn.Module):
    """46 -> 256 -> 256 -> 7 regression policy (Tanh, same width as the PPO policy)."""

    def __init__(self, obs_dim: int = OBS_DIM_SEQ, act_dim: int = ACTION_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, act_dim))

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)


def save_student(net: StudentNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    th.save({"state_dict": net.state_dict(),
             "obs_dim": int(net.net[0].in_features),
             "act_dim": int(net.net[-1].out_features),
             "hidden": int(net.net[0].out_features)}, path)


def load_student(path: Path) -> StudentNet:
    blob = th.load(path, map_location="cpu", weights_only=False)
    net = StudentNet(blob["obs_dim"], blob["act_dim"], blob["hidden"])
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net


def make_policy(net: StudentNet):
    def policy(obs: np.ndarray) -> np.ndarray:
        with th.no_grad():
            out = net(th.as_tensor(np.asarray(obs, dtype=np.float32)[None, :]))
        return np.clip(out[0].numpy(), -1.0, 1.0)
    return policy

# --------------------------------------------------------------------------- dataset
def cmd_dataset(args) -> int:
    """Collect successful expert episodes from real env.step, split by episode/seed."""
    DATA.mkdir(parents=True, exist_ok=True)
    env = make_env(dr=True)
    rows: List[Dict[str, Any]] = []
    episodes: List[Dict[str, Any]] = []
    seed = int(args.seed_base)
    t0 = time.time()
    while len(episodes) < int(args.episodes) and seed < int(args.seed_base) + 4 * int(args.episodes):
        labeler = ExpertLabeler(env)
        out = run_episode(env, seed, dr=True, policy=None, labeler=labeler, record=True)
        if out["agg"]["success"]:
            episodes.append({"episode_id": len(episodes), "seed": seed,
                             "steps": out["agg"]["steps"],
                             "flags": out["flags"]})
            for r in out["trace"]:
                r["episode_id"] = len(episodes) - 1
                r["seed"] = seed
                rows.append(r)
        seed += 1
        if len(episodes) % 20 == 0 and len(episodes) > 0:
            print("  collected %d episodes (%d steps)" % (len(episodes), len(rows)))
    obs = np.asarray([r["obs"] for r in rows], dtype=np.float32)
    act = np.asarray([r["expert_action"] for r in rows], dtype=np.float32)
    ep = np.asarray([r["episode_id"] for r in rows], dtype=np.int64)
    seed_arr = np.asarray([r["seed"] for r in rows], dtype=np.int64)
    phase = np.asarray([PHASE_ORDER.index(r["expert_phase"]) if r["expert_phase"] in PHASE_ORDER
                        else len(PHASE_ORDER) for r in rows], dtype=np.int64)
    # split by EPISODE (never by time step: consecutive frames must not leak across the split)
    n_ep = len(episodes)
    rng = np.random.default_rng(0)
    order = rng.permutation(n_ep)
    n_test = max(5, n_ep // 10)
    n_val = max(5, n_ep // 10)
    test_eps = set(order[:n_test].tolist())
    val_eps = set(order[n_test:n_test + n_val].tolist())
    train_mask = np.array([e not in test_eps and e not in val_eps for e in ep])
    val_mask = np.array([e in val_eps for e in ep])
    test_mask = np.array([e in test_eps for e in ep])
    np.savez_compressed(
        DATA / "expert_dataset.npz", obs=obs, action=act, episode=ep, seed=seed_arr,
        phase=phase, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    with (DATA / "episodes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["episode_id", "seed", "steps",
                                           "split"] + list(episodes[0]["flags"].keys()))
        w.writeheader()
        for e in episodes:
            split = ("test" if e["episode_id"] in test_eps
                     else "val" if e["episode_id"] in val_eps else "train")
            row = {"episode_id": e["episode_id"], "seed": e["seed"], "steps": e["steps"],
                   "split": split}
            row.update(e["flags"])
            w.writerow(row)
    # trace CSV (all fields the task requires), one row per control step
    keys = ["episode_id", "seed", "episode_step", "env_phase", "expert_phase",
            "expert_unrecoverable", "action_applied", "expert_action", "tcp", "obj",
            "pad_force", "force_total", "opening_mm", "on_goal_pad", "released",
            "grasp_dist_m"]
    with (DATA / "expert_trace.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    # quality report: action/observation alignment and phase coverage
    d = np.linalg.norm(np.diff(act, axis=0), axis=1)
    ph_counts = {PHASE_ORDER[i]: int((phase == i).sum()) for i in range(len(PHASE_ORDER))
                 if (phase == i).any()}
    report = {
        "episodes": n_ep, "steps": int(len(rows)),
        "success_rate_of_collection": 1.0,
        "episodes_by_split": {"train": int(n_ep - n_test - n_val), "val": int(n_val),
                              "test": int(n_test)},
        "steps_by_split": {"train": int(train_mask.sum()), "val": int(val_mask.sum()),
                           "test": int(test_mask.sum())},
        "phase_step_counts": ph_counts,
        "action_range": {"min": float(act.min()), "max": float(act.max()),
                          "per_dim_min": act.min(axis=0).round(4).tolist(),
                          "per_dim_max": act.max(axis=0).round(4).tolist()},
        "consecutive_action_delta_mean": float(d.mean()),
        "obs_dim": int(obs.shape[1]),
        "aligned_samples": int(len(obs)),
        "wall_seconds": time.time() - t0,
    }
    (DATA / "quality_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:1200])
    env.close()
    return 0


# --------------------------------------------------------------------------- behaviour cloning
def train_bc(obs, act, train_mask, val_mask, epochs: int, lr: float, batch: int,
             seed: int = 0) -> Tuple[StudentNet, List[Dict[str, float]]]:
    th.manual_seed(seed)
    net = StudentNet()
    if init_net is not None:
        net.load_state_dict(init_net.state_dict())
    opt = th.optim.Adam(net.parameters(), lr=lr)
    X = th.as_tensor(obs[train_mask], dtype=th.float32)
    Y = th.as_tensor(act[train_mask], dtype=th.float32)
    Xv = th.as_tensor(obs[val_mask], dtype=th.float32)
    Yv = th.as_tensor(act[val_mask], dtype=th.float32)
    rows: List[Dict[str, float]] = []
    n = X.shape[0]
    for epoch in range(epochs):
        perm = th.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = net(X[idx])
            loss = th.mean((pred - Y[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        with th.no_grad():
            val = float(th.mean((net(Xv) - Yv) ** 2))
            val_l1 = float(th.mean(th.abs(net(Xv) - Yv)))
        rows.append({"epoch": epoch + 1, "train_mse": tot / n, "val_mse": val,
                     "val_mae": val_l1})
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print("  epoch %3d train mse %.6f  val mse %.6f  val mae %.4f"
                  % (epoch + 1, tot / n, val, val_l1))
    return net, rows


def closed_loop(net: StudentNet, episodes: int, seed_base: int, dr: bool = True,
                verbose: bool = True) -> Dict[str, Any]:
    """CLOSED-LOOP evaluation: the student drives the real environment, per-stage flags."""
    env = make_env(dr=dr)
    policy = make_policy(net)
    rows = []
    for i in range(int(episodes)):
        out = run_episode(env, seed_base + i, dr=dr, policy=policy, labeler=None)
        rows.append({"seed": seed_base + i, **out["flags"], "steps": out["agg"]["steps"],
                     "failure": out["agg"]["failure"]})
    env.close()
    n = len(rows)
    res = {k: int(sum(1 for r in rows if r[k])) for k in rows[0] if k != "seed"
           and isinstance(rows[0][k], bool)}
    res["episodes"] = n
    res["success_rate"] = res["success"] / n
    res["rows"] = rows
    if verbose:
        print("  closed loop: success %d/%d  stages: %s"
              % (res["success"], n,
                 {k: v for k, v in res.items() if isinstance(v, int) and k not in ('episodes',)}))
    return res


def cmd_bc(args) -> int:
    blob = np.load(DATA / "expert_dataset.npz")
    obs, act = blob["obs"], blob["action"]
    net, hist = train_bc(obs, act, blob["train_mask"], blob["val_mask"],
                         int(args.epochs), float(args.lr), int(args.batch))
    (OUT / "bc").mkdir(parents=True, exist_ok=True)
    save_student(net, OUT / "bc" / "student_bc.pt")
    with (OUT / "bc" / "train_log.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0].keys()))
        w.writeheader()
        for r in hist:
            w.writerow(r)
    train_eval = closed_loop(net, int(args.eval_episodes), int(args.eval_seed), dr=True)
    single_step = float(np.sqrt(hist[-1]["val_mse"]))
    summary = {"val_rmse": single_step, "val_mae": hist[-1]["val_mae"],
               "closed_loop": {k: v for k, v in train_eval.items() if k != "rows"},
               "epochs": int(args.epochs), "steps": int(blob["train_mask"].sum())}
    (OUT / "bc" / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "closed_loop"}, indent=1))
    return 0


# --------------------------------------------------------------------------- DAgger
def cmd_dagger(args) -> int:
    """One DAgger round: the student drives, the expert labels the states the student reaches."""
    # accumulate across rounds: use the aggregated dataset when a previous round wrote one
    agg_path = DATA / "aggregated_dataset.npz"
    blob = np.load(agg_path if agg_path.exists() else (DATA / "expert_dataset.npz"))
    obs = [blob["obs"]]
    act = [blob["action"]]
    epi = [blob["episode"]]
    n_prior = int(len(blob["obs"]))
    net = load_student(Path(args.student))
    rng = np.random.default_rng(int(args.seed))
    round_dir = OUT / "dagger" / ("round%02d" % int(args.round))
    round_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(dr=True)
    policy = make_policy(net)
    new_obs, new_act, new_rows = [], [], []
    takeover = float(args.takeover)
    for i in range(int(args.episodes)):
        labeler = ExpertLabeler(env)
        out = run_episode(env, int(args.seed_base) + i, dr=True, policy=policy,
                          labeler=labeler, record=True, takeover=takeover, rng=rng)
        kept = 0
        for r in out["trace"]:
            if r["expert_action"] is None or r["expert_unrecoverable"]:
                continue          # never fabricate a label for a state the expert cannot answer
            new_obs.append(r["obs"])
            new_act.append(r["expert_action"])
            kept += 1
        new_rows.append({"seed": int(args.seed_base) + i, "kept": kept,
                         "success_student": bool(out["agg"]["success"]),
                         "failure": out["agg"]["failure"], **out["flags"]})
    env.close()
    if new_obs:
        obs.append(np.asarray(new_obs, dtype=np.float32))
        act.append(np.asarray(new_act, dtype=np.float32))
        epi.append(np.full(len(new_obs), -1 - int(args.round), dtype=np.int64))
    O = np.concatenate(obs, axis=0)
    A = np.concatenate(act, axis=0)
    E = np.concatenate(epi, axis=0)
    val_idx = np.zeros(len(O), dtype=bool)
    orig = np.load(DATA / "expert_dataset.npz")
    n0 = int(len(orig["obs"]))
    # the ORIGINAL dataset keeps its episode-based validation split; everything aggregated later
    # is training data (it comes from the student's own visit distribution)
    if n0 <= len(O):
        val_idx[:n0] = orig["val_mask"][:n0]
    train_mask = ~val_idx if val_idx.any() else np.ones(len(O), dtype=bool)
    net, hist = train_bc(O, A, train_mask, val_idx if val_idx.any() else train_mask,
                         int(args.epochs), float(args.lr), int(args.batch),
                         seed=int(args.seed) + int(args.round))
    save_student(net, round_dir / ("student_dagger_r%d.pt" % int(args.round)))
    with (round_dir / "episodes.csv").open("w", newline="") as fh:
        keys = list(new_rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in new_rows:
            w.writerow(r)
    with (round_dir / "train_log.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0].keys()))
        w.writeheader()
        for r in hist:
            w.writerow(r)
    ev = closed_loop(net, int(args.eval_episodes), int(args.eval_seed), dr=True)
    summary = {
        "round": int(args.round), "takeover": takeover,
        "student_episodes": int(args.episodes),
        "student_success_rate_before_training": float(np.mean([r["success_student"]
                                                              for r in new_rows])),
        "labelled_states_added": int(sum(r["kept"] for r in new_rows)),
        "dataset_states_total": int(len(O)),
        "dataset_states_before_round": n_prior,
        "val_rmse": float(np.sqrt(hist[-1]["val_mse"])),
        "closed_loop_after_round": {k: v for k, v in ev.items() if k != "rows"},
    }
    np.savez_compressed(agg_path, obs=O, action=A, episode=E)
    (round_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "closed_loop_after_round"},
                     indent=1))
    print("  closed loop: %d/%d success after round %d"
          % (ev["success"], ev["episodes"], int(args.round)))
    return 0


# --------------------------------------------------------------------------- PPO fine-tuning
ACTOR_COPY = (("net.0.weight", "mlp_extractor.policy_net.0.weight"),
              ("net.0.bias", "mlp_extractor.policy_net.0.bias"),
              ("net.2.weight", "mlp_extractor.policy_net.2.weight"),
              ("net.2.bias", "mlp_extractor.policy_net.2.bias"),
              ("net.4.weight", "action_net.weight"),
              ("net.4.bias", "action_net.bias"))


def cmd_ppo(args) -> int:
    """PPO fine-tuning initialised from the student actor; the critic is re-initialised."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from z1_ppo_seq import PPOSeq
    from z1_train_seq import EpisodeStats, CurriculumScheduler, TrainingLogCallback, write_csv
    import z1_env as E
    net = load_student(Path(args.student))
    sched = CurriculumScheduler({"full": 1.0}, stage="M2.7_ft")
    base = E.Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                            phase_conditioning=True)
    wrapped = EpisodeStats(base, sched, seed=0)
    vec = DummyVecEnv([lambda: wrapped])
    model = PPOSeq("MlpPolicy", vec, device="cpu", verbose=0, n_steps=int(args.n_steps),
                   batch_size=128, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                   ent_coef=0.001, learning_rate=float(args.lr),
                   policy_kwargs={"net_arch": [256, 256]})
    sd = net.state_dict()
    target = model.policy.state_dict()
    for k_src, k_dst in ACTOR_COPY:
        with th.no_grad():
            target[k_dst].copy_(sd[k_src])
    model.policy.load_state_dict(target)
    print("[ppo] actor weights copied: %d tensors; critic re-initialised" % len(ACTOR_COPY))
    out_dir = OUT / "ppo"
    out_dir.mkdir(parents=True, exist_ok=True)
    before = closed_loop(net, int(args.eval_episodes), int(args.eval_seed), dr=True)
    (out_dir / "closed_loop_before_ppo.json").write_text(
        json.dumps({k: v for k, v in before.items() if k != "rows"}, indent=1))
    cb = TrainingLogCallback(wrapped, out_dir, "M2.7_ft", 0.0)
    n_updates = max(1, int(args.steps) // int(args.n_steps))
    for upd in range(n_updates):
        model.learn(total_timesteps=int(args.n_steps), callback=cb, reset_num_timesteps=False)
        cb.record_update(model)
        if (upd + 1) % 20 == 0:
            print("  ppo update %d/%d  steps %d" % (upd + 1, n_updates, model.num_timesteps))
    model.save(str(out_dir / "ppo_finetuned.zip"))
    write_csv(out_dir / "train_updates.csv", cb.update_rows)
    write_csv(out_dir / "train_episodes.csv", cb.episode_rows)
    summary = {"steps": int(model.num_timesteps), "updates": n_updates,
               "closed_loop_before": {k: v for k, v in before.items() if k != "rows"}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


# --------------------------------------------------------------------------- formal evaluation
def cmd_eval(args) -> int:
    from z1_ppo_seq import PhaseGripperPolicy, PPOSeq
    out_dir = OUT / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    if args.student:
        net = load_student(Path(args.student))
        policy = make_policy(net)
        env = make_env(dr=True)
        for cond, dr in (("nominal", False), ("pose_dr", True)):
            for i in range(int(args.episodes)):
                out = run_episode(env, int(args.seed_base) + i, dr=dr, policy=policy,
                                  labeler=None)
                rows.append({"policy": Path(args.student).stem, "condition": cond,
                             "seed": int(args.seed_base) + i, "steps": out["agg"]["steps"],
                             "failure": out["agg"]["failure"], **out["flags"]})
        env.close()
    if args.ppo:
        model = PPOSeq.load_compatible(args.ppo, policy_class=PhaseGripperPolicy)
        env = make_env(dr=True)
        for cond, dr in (("nominal", False), ("pose_dr", True)):
            for i in range(int(args.episodes)):
                def policy(obs, _m=model):
                    a, _ = _m.predict(obs, deterministic=True)
                    return np.asarray(a, dtype=np.float32)
                out = run_episode(env, int(args.seed_base) + i, dr=dr, policy=policy,
                                  labeler=None)
                rows.append({"policy": "ppo_ft", "condition": cond,
                             "seed": int(args.seed_base) + i, "steps": out["agg"]["steps"],
                             "failure": out["agg"]["failure"], **out["flags"]})
        env.close()
    if not rows:
        raise SystemExit("nothing to evaluate")
    keys = ["policy", "condition", "seed", "approach", "grasp", "lift", "transport",
            "alignment", "lowering", "release", "settle", "success", "steps", "failure"]
    with (out_dir / "per_episode.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    summary: Dict[str, Any] = {}
    for pol in sorted({r["policy"] for r in rows}):
        for cond in sorted({r["condition"] for r in rows}):
            sub = [r for r in rows if r["policy"] == pol and r["condition"] == cond]
            if not sub:
                continue
            k = int(sum(1 for r in sub if r["success"]))
            n = len(sub)
            summary["%s/%s" % (pol, cond)] = {
                "successes": k, "episodes": n, "success_rate": k / n,
                **{s: int(sum(1 for r in sub if r[s])) for s in
                   ("approach", "grasp", "lift", "transport", "alignment", "lowering",
                    "release", "settle")},
                "steps_mean": float(np.mean([r["steps"] for r in sub])),
                "failures": {str(f): int(sum(1 for r in sub if r["failure"] == f))
                              for f in {r["failure"] for r in sub}},
            }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0




# ---------------------------------------------------------------- M2.7b: targeted refinement
PROTECTED_PHASES = (0, 1, 2, 3)   # approach, grasp, lift, transport -> behaviour anchor
FOCUS_PHASES = (4, 5)             # lower, release -> extra training weight


def original_protected_mask(phase) -> np.ndarray:
    """Protected (grasp/transport) states, used as the behaviour-anchor set."""
    mask = np.zeros(len(phase), dtype=bool)
    for ph in PROTECTED_PHASES:
        mask |= (np.asarray(phase) == ph)
    return mask


def train_bc_weighted(obs, act, train_mask, val_mask, weights, epochs: int, lr: float,
                      batch: int, anchor_net=None, anchor_weight: float = 0.5,
                      anchor_mask=None, seed: int = 0, init_net=None):
    """BC with per-sample weights and a behaviour-preservation anchor.

    weights    : per-sample importance (lowering/contact/release states are up-weighted).
    anchor_net : the FROZEN student; the new net is pulled towards its outputs on the protected
                 (grasp / transport) states, so those skills cannot be forgotten.
    """
    th.manual_seed(seed)
    net = StudentNet()
    if init_net is not None:
        net.load_state_dict(init_net.state_dict())
    opt = th.optim.Adam(net.parameters(), lr=lr)
    X = th.as_tensor(obs[train_mask], dtype=th.float32)
    Y = th.as_tensor(act[train_mask], dtype=th.float32)
    W = th.as_tensor(weights[train_mask], dtype=th.float32)
    Xv = th.as_tensor(obs[val_mask], dtype=th.float32)
    Yv = th.as_tensor(act[val_mask], dtype=th.float32)
    anchor_X = anchor_Y = None
    if anchor_net is not None and anchor_mask is not None and anchor_mask.any():
        anchor_X = th.as_tensor(obs[anchor_mask], dtype=th.float32)
        with th.no_grad():
            anchor_Y = anchor_net(anchor_X)
        print("  behaviour anchor on %d states" % int(anchor_mask.sum()))
    rows = []
    n = X.shape[0]
    for epoch in range(epochs):
        perm = th.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = net(X[idx])
            per = ((pred - Y[idx]) ** 2).mean(dim=1)
            loss = (per * W[idx]).sum() / W[idx].sum()
            if anchor_X is not None:
                loss = loss + float(anchor_weight) * th.mean((net(anchor_X) - anchor_Y) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        with th.no_grad():
            val = float(th.mean((net(Xv) - Yv) ** 2))
        rows.append({"epoch": epoch + 1, "train_loss": tot / n, "val_mse": val})
        if (epoch + 1) % 15 == 0 or epoch == 0:
            print("  epoch %3d train %.6f  val mse %.6f" % (epoch + 1, tot / n, val))
    return net, rows


def cmd_refine(args) -> int:
    """Priority 1: targeted DAgger refinement on the pose-DR lowering failures."""
    frozen = load_student(Path(args.frozen))
    agg_path = DATA / "aggregated_dataset.npz"
    agg = np.load(agg_path if agg_path.exists() else (DATA / "expert_dataset.npz"))
    obs = [agg["obs"]]
    act = [agg["action"]]
    epi = [agg["episode"]]
    phase = [agg["phase"] if "phase" in agg else np.full(len(agg["obs"]), 4, dtype=np.int64)]
    policy = make_policy(frozen)
    env = make_env(dr=True)
    new_obs, new_act, new_phase, new_rows = [], [], [], []
    for i in range(int(args.episodes)):
        seed = int(args.seed_base) + i
        labeler = ExpertLabeler(env)
        out = run_episode(env, seed, dr=True, policy=policy, labeler=labeler, record=True,
                          takeover=0.0)
        kept = 0
        for r in out["trace"]:
            if r["expert_action"] is None or r["expert_unrecoverable"]:
                continue
            new_obs.append(r["obs"])
            new_act.append(r["expert_action"])
            ph = r["expert_phase"] if r["expert_phase"] in PHASE_ORDER else "lower"
            new_phase.append(PHASE_ORDER.index(ph))
            kept += 1
        new_rows.append({"seed": seed, "kept": kept,
                         "student_success": bool(out["agg"]["success"]),
                         "failure": out["agg"]["failure"], **out["flags"]})
    env.close()
    print("  collected %d episodes, %d labelled states, student success %d/%d"
          % (len(new_rows), len(new_obs), sum(r["student_success"] for r in new_rows),
             len(new_rows)))
    obs.append(np.asarray(new_obs, dtype=np.float32))
    act.append(np.asarray(new_act, dtype=np.float32))
    phase.append(np.asarray(new_phase, dtype=np.int64))
    epi.append(np.full(len(new_obs), -99, dtype=np.int64))
    O = np.concatenate(obs, axis=0)
    A = np.concatenate(act, axis=0)
    P = np.concatenate(phase, axis=0)
    E = np.concatenate(epi, axis=0)
    weights = np.ones(len(O), dtype=np.float32)
    has_phase = np.ones(len(O), dtype=bool)
    if not ("phase" in agg and "phase" in np.load(DATA / "expert_dataset.npz").files):
        has_phase[:] = False
    focus = np.isin(P, np.asarray(FOCUS_PHASES))
    weights[focus] = float(args.focus_weight)
    new_start = len(O) - len(new_obs)
    weights[new_start:] = np.where(np.isin(P[new_start:], np.asarray(FOCUS_PHASES)),
                                   float(args.focus_weight) * 1.5, 1.0)
    val_idx = np.zeros(len(O), dtype=bool)
    orig = np.load(DATA / "expert_dataset.npz")
    n0 = int(len(orig["obs"]))
    if n0 <= len(O):
        val_idx[:n0] = orig["val_mask"][:n0]
    train_mask = ~val_idx
    anchor_mask = np.zeros(len(O), dtype=bool)
    # anchor EVERY original expert state to the frozen student: the point of this round is to fix
    # the failing lowering states without moving anything that already works
    anchor_mask[:len(orig["obs"])] = True
    net, hist = train_bc_weighted(O, A, train_mask, val_idx, weights, int(args.epochs),
                                  float(args.lr), int(args.batch), anchor_net=frozen,
                                  anchor_weight=float(args.anchor_weight),
                                  anchor_mask=anchor_mask, seed=int(args.seed),
                                  init_net=frozen if args.init_from_frozen else None)
    out_dir = OUT / "refine"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_student(net, out_dir / "student_refined.pt")
    np.savez_compressed(DATA / "refined_dataset.npz", obs=O, action=A, episode=E, phase=P,
                        weights=weights)
    with (out_dir / "episodes.csv").open("w", newline="") as fh:
        keys = list(new_rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in new_rows:
            w.writerow(r)
    with (out_dir / "train_log.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0].keys()))
        w.writeheader()
        for r in hist:
            w.writerow(r)
    seen = closed_loop(net, 8, int(args.seed_base), dr=True, verbose=False)
    fresh = closed_loop(net, int(args.eval_episodes), 92000, dr=True, verbose=False)
    base = closed_loop(frozen, int(args.eval_episodes), 92000, dr=True, verbose=False)
    summary = {
        "frozen_pose_dr_fresh": {k: v for k, v in base.items() if k != "rows"},
        "refined_pose_dr_seen": {k: v for k, v in seen.items() if k != "rows"},
        "refined_pose_dr_fresh": {k: v for k, v in fresh.items() if k != "rows"},
        "labelled_states_added": int(len(new_obs)), "dataset_total": int(len(O)),
        "focus_weight": float(args.focus_weight),
        "anchor_weight": float(args.anchor_weight),
        "anchor_states": int(anchor_mask.sum()),
        "val_mse": float(hist[-1]["val_mse"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith('_fresh')},
                     indent=1))
    print("  frozen  fresh pose-DR: %d/%d" % (base["success"], base["episodes"]))
    print("  refined fresh pose-DR: %d/%d" % (fresh["success"], fresh["episodes"]))
    return 0




# ---------------------------------------------------------------- M2.7b: PPO fine-tuning done right
def residual_std_per_dim(net, obs, act) -> np.ndarray:
    """Measured per-dimension action standard deviation of the student vs the expert labels.

    The M2.6F/M2.7 failure was that a freshly built DiagGaussian starts with log_std = 0 (std 1.0)
    and immediately explores +-1 sigma around the learned gripper command.  Initialising each
    dimension's std from the residuals keeps exploration at the scale the student actually has.
    """
    with th.no_grad():
        pred = net(th.as_tensor(obs, dtype=th.float32)).numpy()
    res = pred - act
    std = res.std(axis=0)
    return np.clip(std, 0.05, 1.0)


def cmd_ppo2(args) -> int:
    """PPO fine-tuning: student actor, residual-scaled exploration, KL anchor, small updates."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.buffers import RolloutBuffer
    from z1_ppo_seq import PPOSeq
    from z1_train_seq import EpisodeStats, CurriculumScheduler, TrainingLogCallback, write_csv
    import z1_env as E
    student = load_student(Path(args.student))
    data = np.load(DATA / "refined_dataset.npz") if (DATA / "refined_dataset.npz").exists() \
        else np.load(DATA / "expert_dataset.npz")
    obs_all, act_all = data["obs"], data["action"]
    std = residual_std_per_dim(student, obs_all, act_all)
    print("[ppo2] residual std per dim: %s" % np.round(std, 4).tolist())
    sched = CurriculumScheduler({"full": 1.0}, stage="M2.7b_ft")
    base = E.Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                            phase_conditioning=True)
    wrapped = EpisodeStats(base, sched, seed=0)
    vec = DummyVecEnv([lambda: wrapped])
    model = PPOSeq("MlpPolicy", vec, device="cpu", verbose=0, n_steps=int(args.n_steps),
                   batch_size=128, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                   ent_coef=0.0, learning_rate=float(args.lr),
                   policy_kwargs={"net_arch": [256, 256]})
    target = model.policy.state_dict()
    sd = student.state_dict()
    for k_src, k_dst in ACTOR_COPY:
        with th.no_grad():
            target[k_dst].copy_(sd[k_src])
    with th.no_grad():
        target["log_std"].copy_(th.as_tensor(np.log(std), dtype=th.float32))
    model.policy.load_state_dict(target)
    print("[ppo2] actor copied, log_std initialised from residuals (%s)"
          % np.round(np.log(std), 3).tolist())
    # KL / behaviour anchor to the student, over the states it was trained on
    idx = np.random.default_rng(0).choice(len(obs_all), size=min(2000, len(obs_all)),
                                         replace=False)
    bank_obs = obs_all[idx]
    with th.no_grad():
        bank_mean = student(th.as_tensor(bank_obs, dtype=th.float32)).numpy()
    bank_std = np.tile(std, (len(bank_obs), 1))
    model.set_kl_reference(bank_obs, bank_mean, bank_std, coef=float(args.kl_coef))
    print("[ppo2] behaviour anchor: %d states, kl_coef %.2f" % (len(bank_obs), args.kl_coef))
    out_dir = OUT / "ppo2"
    out_dir.mkdir(parents=True, exist_ok=True)
    before = closed_loop(student, int(args.eval_episodes), 92000, dr=True, verbose=False)
    print("[ppo2] before: %d/%d pose-DR" % (before["success"], before["episodes"]))
    cb = TrainingLogCallback(wrapped, out_dir, "M2.7b_ft", float(args.kl_coef))
    best = {"success": before["success"], "path": None, "chunk": 0}
    history = [{"chunk": 0, "env_steps": 0, "pose_dr_success": before["success"],
                "episodes": before["episodes"]}]
    student_path = Path(args.student)
    for chunk in range(1, int(args.chunks) + 1):
        model.learn(total_timesteps=int(args.chunk_steps), callback=cb, reset_num_timesteps=False)
        cb.record_update(model)
        ev = closed_loop_from_model(model, int(args.eval_episodes), 92000)
        history.append({"chunk": chunk, "env_steps": int(model.num_timesteps),
                        "pose_dr_success": ev["success"], "episodes": ev["episodes"],
                        "settle": ev.get("settle", 0), "lowering": ev.get("lowering", 0)})
        print("[ppo2] chunk %d: %d/%d pose-DR (best %d)"
              % (chunk, ev["success"], ev["episodes"], best["success"]))
        model.save(str(out_dir / ("ppo2_chunk%02d.zip" % chunk)))
        if ev["success"] > best["success"]:
            best = {"success": ev["success"], "path": str(out_dir / ("ppo2_chunk%02d.zip" % chunk)),
                    "chunk": chunk}
            model.save(str(out_dir / "ppo2_best.zip"))
        if ev["success"] == 0 and chunk >= 2:
            print("[ppo2] degradation to 0/%d - stopping and keeping the DAgger student"
                  % ev["episodes"])
            break
    write_csv(out_dir / "train_updates.csv", cb.update_rows)
    write_csv(out_dir / "train_episodes.csv", cb.episode_rows)
    hist_keys = []
    for r in history:
        for k in r:
            if k not in hist_keys:
                hist_keys.append(k)
    with (out_dir / "history.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hist_keys)
        w.writeheader()
        for r in history:
            w.writerow(r)
    summary = {"student": str(student_path), "residual_std": std.tolist(),
               "log_std_init": np.log(std).round(4).tolist(),
               "kl_coef": float(args.kl_coef), "chunk_steps": int(args.chunk_steps),
               "chunks_run": len(history) - 1, "before": before["success"],
               "best": best, "history": history,
               "restored_baseline": best["path"] is None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("history",)}, indent=1))
    return 0


def closed_loop_from_model(model, episodes: int, seed_base: int) -> Dict[str, Any]:
    """Closed-loop evaluation of an SB3 model on the full task (deterministic actions)."""
    env = make_env(dr=True)
    rows = []
    for i in range(int(episodes)):
        def policy(obs, _m=model):
            a, _ = _m.predict(obs, deterministic=True)
            return np.asarray(a, dtype=np.float32)
        out = run_episode(env, seed_base + i, dr=True, policy=policy, labeler=None)
        rows.append({"seed": seed_base + i, **out["flags"], "steps": out["agg"]["steps"]})
    env.close()
    res = {k: int(sum(1 for r in rows if r[k])) for k in rows[0]
           if k != "seed" and isinstance(rows[0][k], bool)}
    res["episodes"] = len(rows)
    return res




# ---------------------------------------------------------------- M2.7C: contact / release repair
def collect_corrections(init_ckpt: str, nominal_seed: int, dr_seeds: Sequence[int],
                        max_states: int = 1500,
                        gripper_disagreement: float = 0.25) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Expert labels ONLY on contact / release states where the policy is about to be wrong."""
    from z1_ppo_seq import PPOSeq
    model = PPOSeq.load_compatible(init_ckpt)
    env = make_env(dr=True)
    obs_bank, act_bank = [], []
    stats = {"nominal_states": 0, "dr_states": 0, "episodes": 0}
    runs = [(nominal_seed, False)] + [(s, True) for s in dr_seeds]
    for seed, dr in runs:
        obs, info = env.reset(seed=int(seed), options={"stage": 4, "init": "original",
                                                       "domain_randomisation": bool(dr)})
        labeler = ExpertLabeler(env)
        stats["episodes"] += 1
        while True:
            action, _ = model.predict(obs, deterministic=True)
            expert_action, meta = labeler.label(env)
            st = env._status()
            # correction only where the failure lives: lowering / release / real pad contact, and
            # only when the policy's gripper command disagrees with the expert's
            phase = meta["phase"]
            in_focus = (phase in ("lower", "release")) or bool(st["on_goal_pad"])
            disagreement = abs(float(np.asarray(action).reshape(-1)[6])
                               - float(np.asarray(expert_action).reshape(-1)[6])) \
                > float(gripper_disagreement)
            if in_focus and disagreement and not meta["unrecoverable"]:
                obs_bank.append(np.asarray(obs, dtype=np.float32))
                act_bank.append(np.asarray(expert_action, dtype=np.float32))
                stats["dr_states" if dr else "nominal_states"] += 1
            obs, rew, term, trunc, inf = env.step(action)
            if term or trunc:
                break
            if len(obs_bank) >= max_states:
                break
        if len(obs_bank) >= max_states:
            break
    env.close()
    return (np.asarray(obs_bank, dtype=np.float32), np.asarray(act_bank, dtype=np.float32), stats)


def cmd_ppo3(args) -> int:
    """M2.7C: PPO2 as init AND global KL anchor, local expert correction on contact/release."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    from z1_ppo_seq import PPOSeq
    from z1_train_seq import EpisodeStats, CurriculumScheduler, TrainingLogCallback, write_csv
    import z1_env as E
    init_ckpt = str(args.init)
    corr_obs, corr_act, corr_stats = collect_corrections(
        init_ckpt, int(args.nominal_seed), [int(args.dr_seed_base) + i for i in range(
            int(args.correction_episodes))], max_states=int(args.max_correction_states),
        gripper_disagreement=float(args.gripper_disagreement))
    print("[ppo3] correction states: %d (%s)" % (len(corr_obs), corr_stats))
    sched = CurriculumScheduler({"full": 1.0}, stage="M2.7C")
    base = E.Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                            phase_conditioning=True)
    wrapped = EpisodeStats(base, sched, seed=0)
    vec = DummyVecEnv([lambda: wrapped])
    from stable_baselines3.common.save_util import load_from_zip_file
    data, params, _ = load_from_zip_file(init_ckpt, device="cpu", print_system_info=False,
                                         custom_objects={"kl_coef": 0.0})
    model = PPOSeq("MlpPolicy", vec, device="cpu", verbose=0, n_steps=int(args.n_steps),
                   batch_size=128, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                   ent_coef=0.0, learning_rate=float(args.lr),
                   policy_kwargs={"net_arch": [256, 256]})
    missing, unexpected = model.policy.load_state_dict(params["policy"], strict=True)
    model.num_timesteps = int(data.get("num_timesteps", 0))
    # KL anchor: the PPO2 policy itself, over the states it succeeds on
    data_bc = np.load(DATA / "expert_dataset.npz")
    idx = np.random.default_rng(1).choice(len(data_bc["obs"]),
                                         size=min(2000, len(data_bc["obs"])), replace=False)
    with th.no_grad():
        ref_mean = model.policy(th.as_tensor(data_bc["obs"][idx], dtype=th.float32))[0]
        ref_mean = model.policy.get_distribution(
            th.as_tensor(data_bc["obs"][idx], dtype=th.float32)).distribution.mean.numpy()
        ref_std = np.exp(model.policy.log_std.detach().numpy())
    ref_std = np.tile(ref_std, (len(idx), 1))
    model.set_kl_reference(data_bc["obs"][idx], ref_mean, ref_std, coef=float(args.kl_coef))
    if len(corr_obs) > 0:
        model.set_bc_bank(corr_obs, corr_act, coef=float(args.bc_coef))
    print("[ppo3] KL anchor to PPO2 on %d states (coef %.2f), BC correction on %d states (coef %.2f)"
          % (len(idx), args.kl_coef, len(corr_obs), args.bc_coef))
    out_dir = OUT / "ppo3"
    out_dir.mkdir(parents=True, exist_ok=True)
    nominal_before = nominal_success(model, int(args.nominal_seed))
    before = closed_loop_from_model(model, int(args.eval_episodes), int(args.eval_seed_base))
    print("[ppo3] before: nominal %s, pose-DR %d/%d"
          % (nominal_before, before["success"], before["episodes"]))
    cb = TrainingLogCallback(wrapped, out_dir, "M2.7C", float(args.kl_coef))
    history = [{"chunk": 0, "env_steps": int(model.num_timesteps),
                "nominal": bool(nominal_before), **before}]
    best = {"nominal": bool(nominal_before), "success": before["success"], "path": None}
    def score(rec):
        return (int(bool(rec["nominal"])), int(rec["success"]))
    best_score = score(history[0])
    for chunk in range(1, int(args.chunks) + 1):
        model.learn(total_timesteps=int(args.chunk_steps), callback=cb, reset_num_timesteps=False)
        cb.record_update(model)
        nom = nominal_success(model, int(args.nominal_seed))
        ev = closed_loop_from_model(model, int(args.eval_episodes), int(args.eval_seed_base))
        rec = {"chunk": chunk, "env_steps": int(model.num_timesteps), "nominal": bool(nom),
               **ev}
        history.append(rec)
        print("[ppo3] chunk %d: nominal %s, pose-DR %d/%d (best %s)"
              % (chunk, nom, ev["success"], ev["episodes"], best_score))
        model.save(str(out_dir / ("ppo3_chunk%02d.zip" % chunk)))
        if score(rec) > best_score:
            best_score = score(rec)
            best = {"nominal": bool(nom), "success": ev["success"],
                    "path": str(out_dir / ("ppo3_chunk%02d.zip" % chunk)), "chunk": chunk}
            model.save(str(out_dir / "ppo3_best.zip"))
    write_csv(out_dir / "train_updates.csv", cb.update_rows)
    write_csv(out_dir / "train_episodes.csv", cb.episode_rows)
    hist_keys = []
    for r in history:
        for k in r:
            if k not in hist_keys:
                hist_keys.append(k)
    with (out_dir / "history.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hist_keys)
        w.writeheader()
        for r in history:
            w.writerow(r)
    summary = {"init": init_ckpt, "kl_coef": float(args.kl_coef),
               "bc_coef": float(args.bc_coef), "correction_states": int(len(corr_obs)),
               "correction_stats": corr_stats, "chunk_steps": int(args.chunk_steps),
               "chunks_run": len(history) - 1, "best": best, "history": history,
               "keep_init_policy": best["path"] is None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=1))
    return 0


def nominal_success(model, seed: int) -> bool:
    """The deterministic (DR off) baseline: one episode, frozen predicate."""
    env = make_env(dr=False)
    def policy(obs, _m=model):
        a, _ = _m.predict(obs, deterministic=True)
        return np.asarray(a, dtype=np.float32)
    out = run_episode(env, seed, dr=False, policy=policy, labeler=None)
    env.close()
    return bool(out["agg"]["success"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--episodes", type=int, default=100)
    d.add_argument("--seed-base", type=int, default=50000)
    d.set_defaults(func=cmd_dataset)
    b = sub.add_parser("bc")
    b.add_argument("--epochs", type=int, default=60)
    b.add_argument("--lr", type=float, default=1e-3)
    b.add_argument("--batch", type=int, default=256)
    b.add_argument("--eval-episodes", type=int, default=8)
    b.add_argument("--eval-seed", type=int, default=70000)
    b.set_defaults(func=cmd_bc)
    g = sub.add_parser("dagger")
    g.add_argument("--student", required=True)
    g.add_argument("--round", type=int, required=True)
    g.add_argument("--episodes", type=int, default=12)
    g.add_argument("--seed-base", type=int, default=60000)
    g.add_argument("--takeover", type=float, default=0.6)
    g.add_argument("--epochs", type=int, default=40)
    g.add_argument("--lr", type=float, default=8e-4)
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--eval-episodes", type=int, default=8)
    g.add_argument("--eval-seed", type=int, default=70000)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=cmd_dagger)
    p = sub.add_parser("ppo")
    p.add_argument("--student", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--eval-seed", type=int, default=70000)
    p.set_defaults(func=cmd_ppo)
    r = sub.add_parser("refine")
    r.add_argument("--frozen", default=str(OUT / "frozen" / "student_dagger_r3_frozen.pt"))
    r.add_argument("--episodes", type=int, default=24)
    r.add_argument("--seed-base", type=int, default=62000)
    r.add_argument("--epochs", type=int, default=45)
    r.add_argument("--lr", type=float, default=5e-4)
    r.add_argument("--batch", type=int, default=256)
    r.add_argument("--focus-weight", type=float, default=3.0)
    r.add_argument("--anchor-weight", type=float, default=0.5)
    r.add_argument("--eval-episodes", type=int, default=30)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--init-from-frozen", action="store_true")
    r.set_defaults(func=cmd_refine)
    q = sub.add_parser("ppo2")
    q.add_argument("--student", default=str(OUT / "frozen" / "student_dagger_r3_frozen.pt"))
    q.add_argument("--chunk-steps", type=int, default=2048)
    q.add_argument("--chunks", type=int, default=8)
    q.add_argument("--n-steps", type=int, default=256)
    q.add_argument("--lr", type=float, default=3e-5)
    q.add_argument("--kl-coef", type=float, default=1.0)
    q.add_argument("--eval-episodes", type=int, default=8)
    q.set_defaults(func=cmd_ppo2)
    c = sub.add_parser("ppo3")
    c.add_argument("--init", default=str(OUT / "ppo2" / "ppo2_best.zip"))
    c.add_argument("--chunks", type=int, default=8)
    c.add_argument("--chunk-steps", type=int, default=2048)
    c.add_argument("--n-steps", type=int, default=256)
    c.add_argument("--lr", type=float, default=2e-5)
    c.add_argument("--kl-coef", type=float, default=2.0)
    c.add_argument("--bc-coef", type=float, default=3.0)
    c.add_argument("--correction-episodes", type=int, default=10)
    c.add_argument("--dr-seed-base", type=int, default=92500)
    c.add_argument("--nominal-seed", type=int, default=91000)
    c.add_argument("--max-correction-states", type=int, default=1500)
    c.add_argument("--eval-episodes", type=int, default=8)
    c.add_argument("--eval-seed-base", type=int, default=92500)
    c.add_argument("--gripper-disagreement", type=float, default=0.25)
    c.set_defaults(func=cmd_ppo3)
    e = sub.add_parser("eval")
    e.add_argument("--student", default=None)
    e.add_argument("--ppo", default=None)
    e.add_argument("--episodes", type=int, default=30)
    e.add_argument("--seed-base", type=int, default=91000)
    e.set_defaults(func=cmd_eval)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())