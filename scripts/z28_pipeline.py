#!/usr/bin/env python
"""M2.8 peg-in-hole pipeline: expert dataset -> behaviour cloning -> DAgger -> evaluation.

Subcommands (each writes its own artifacts under results/z28/):

  dataset  collect successful expert episodes from z28_expert.PegExpertLabeler (env.step only)
  bc       train the 43-D observation student MLP and evaluate it in CLOSED LOOP
  dagger   aggregate student-visited states labelled on the SAME state by the expert, retrain
  eval     formal nominal / pose-DR evaluation of a student checkpoint

The expert is scripts/z28_expert.py::PegExpertLabeler (the lead engineer's peg labeler).  The
student only ever sees the deployed 43-D observation from Z28PegHoleEnv; expert targets or
expert internals are never inputs.  Every control step is a real env.step(), and this module
never writes object qpos and never adds constraints.

Stage flags reported by BC/DAgger/eval are measured from env info only:
  grasped  == in_gripper was True at any step
  lifted   == peg z was above table_top_z + 0.05 m at any step
  over_hole== measured peg xy error was below 0.03 m at any step
  inserted == measured insertion depth reached 0.012 m at any step
  released == measured jaws-open predicate was True at any step
  success  == the frozen env success predicate at episode end
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import torch as th  # noqa: E402
from torch import nn  # noqa: E402

from z28_peg_env import INSERT_DEPTH_MIN_M, OBS_DIM, Z28PegHoleEnv  # noqa: E402

OUT = ROOT / "results" / "z28"
DATA = OUT / "dataset"
ACTION_DIM = 7
TABLE_TOP_Z = 0.360
LIFT_DELTA_M = 0.050
OVER_HOLE_XY_M = 0.030
STAGE_KEYS = ("grasped", "lifted", "over_hole", "inserted", "released")
CSV_FLAGS = STAGE_KEYS + ("success",)


# --------------------------------------------------------------------------- small helpers
def make_env(dr: bool = True) -> Z28PegHoleEnv:
    """Create the peg environment with the requested domain-randomisation setting.

    The task configuration is pinned here (upright 120 mm peg, no env defaults) so the dataset,
    the students and the evaluation all see the SAME task: the env's own default is the M2.2
    "lying" peg pose, which cannot be inserted at all.
    """
    return Z28PegHoleEnv(domain_randomisation=bool(dr), peg_mode="upright", peg_length_m=0.120)


EnvFactory = Callable[..., Any]
Policy = Callable[[np.ndarray], np.ndarray]


def _make_env_from(factory: Optional[EnvFactory], dr: bool) -> Any:
    """Use an injected environment factory (tests) or the real Z28 peg env."""
    if factory is None:
        return make_env(dr=dr)
    try:
        return factory(dr=dr)
    except TypeError:
        return factory(domain_randomisation=dr)


def _load_expert_class() -> Any:
    """Import the lead engineer's expert lazily, with an explicit not-ready message."""
    try:
        from z28_expert import PegExpertLabeler  # noqa: WPS433 (deliberate lazy import)
    except Exception as exc:  # the expert is developed in parallel; any import failure is fatal
        raise SystemExit("expert not ready: cannot import PegExpertLabeler from "
                         "scripts/z28_expert.py (%s)" % exc) from exc
    if not callable(PegExpertLabeler):
        raise SystemExit("expert not ready: scripts/z28_expert.PegExpertLabeler is not callable")
    return PegExpertLabeler


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]],
               fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _phase_strings(values: Any, length: int) -> np.ndarray:
    """Normalise phase labels to a NumPy unicode array."""
    if values is None:
        return np.asarray(["unknown"] * length, dtype=str)
    arr = np.asarray(values)
    if arr.shape == () or len(arr) != length:
        return np.asarray(["unknown"] * length, dtype=str)
    return np.asarray([str(v) for v in arr.tolist()], dtype=str)


def wilson_interval(successes: int, episodes: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial success fraction."""
    if episodes <= 0:
        return 0.0, 1.0
    p = float(successes) / float(episodes)
    denom = 1.0 + z * z / float(episodes)
    centre = (p + z * z / (2.0 * episodes)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * episodes)) / episodes) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def split_episode_masks(episode: Any, seed: int = 0) -> Dict[str, Any]:
    """80/10/10 split by EPISODE id; every episode lands in exactly one split.

    Small datasets are handled conservatively: with two episodes the split is train/val, and
    with one episode everything is training.  Time steps are never split independently.
    """
    ep = np.asarray(episode, dtype=np.int64)
    ids = np.unique(ep)
    n = int(len(ids))
    train_mask = np.zeros(ep.shape, dtype=bool)
    val_mask = np.zeros(ep.shape, dtype=bool)
    test_mask = np.zeros(ep.shape, dtype=bool)
    labels = np.full(ep.shape, "train", dtype="U5")
    if n == 0:
        return {"train_mask": train_mask, "val_mask": val_mask, "test_mask": test_mask,
                "split": labels, "episode_ids": ids}
    order = np.random.default_rng(int(seed)).permutation(ids)
    n_val = 0
    n_test = 0
    if n >= 3:
        n_val = max(1, int(round(0.1 * n)))
        n_test = max(1, int(round(0.1 * n)))
        while n_val + n_test >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
    elif n == 2:
        n_val = 1
    test_ids = set(int(v) for v in order[:n_test].tolist())
    val_ids = set(int(v) for v in order[n_test:n_test + n_val].tolist())
    for i, ep_id in enumerate(ep.tolist()):
        if int(ep_id) in test_ids:
            test_mask[i] = True
            labels[i] = "test"
        elif int(ep_id) in val_ids:
            val_mask[i] = True
            labels[i] = "val"
        else:
            train_mask[i] = True
    return {"train_mask": train_mask, "val_mask": val_mask, "test_mask": test_mask,
            "split": labels, "episode_ids": ids}


def _load_dataset(path: Path) -> Dict[str, Any]:
    """Load an npz dataset, normalising optional keys and episode-based masks."""
    path = Path(path)
    if not path.exists():
        raise SystemExit("dataset not found: %s" % path)
    with np.load(path, allow_pickle=False) as blob:
        keys = set(blob.files)
        if not {"obs", "action", "episode"}.issubset(keys):
            missing = sorted({"obs", "action", "episode"} - keys)
            raise SystemExit("dataset %s is missing keys: %s" % (path, missing))
        obs = np.asarray(blob["obs"], dtype=np.float32)
        action = np.asarray(blob["action"], dtype=np.float32)
        episode = np.asarray(blob["episode"], dtype=np.int64)
        seed = (np.asarray(blob["seed"], dtype=np.int64) if "seed" in keys
                else np.full(len(obs), -1, dtype=np.int64))
        phase = _phase_strings(blob["phase"], len(obs)) if "phase" in keys \
            else np.asarray(["unknown"] * len(obs), dtype=str)
        saved = {name: np.asarray(blob[name], dtype=bool)
                 for name in ("train_mask", "val_mask", "test_mask") if name in keys}
    if obs.ndim != 2 or action.ndim != 2 or len(obs) != len(action) or len(obs) != len(episode):
        raise SystemExit("dataset %s has inconsistent obs/action/episode shapes" % path)
    if len(seed) != len(obs) or len(phase) != len(obs):
        raise SystemExit("dataset %s has inconsistent seed/phase lengths" % path)
    if (saved and all(len(v) == len(obs) for v in saved.values())
            and bool(saved.get("train_mask", np.zeros(0, dtype=bool)).any())):
        masks = saved
        split = np.full(len(obs), "train", dtype="U5")
        if "val_mask" in masks:
            split[masks["val_mask"]] = "val"
        if "test_mask" in masks:
            split[masks["test_mask"]] = "test"
    else:
        split_info = split_episode_masks(episode, seed=0)
        masks = {name: split_info[name] for name in ("train_mask", "val_mask", "test_mask")}
        split = split_info["split"]
    return {"obs": obs, "action": action, "episode": episode, "seed": seed, "phase": phase,
            "split": split, **masks}


# --------------------------------------------------------------------------- dataset
def collect_expert_dataset(episodes: int, seed_base: int, out_dir: Path,
                           env_factory: Optional[EnvFactory] = None,
                           max_attempts: Optional[int] = None) -> Dict[str, Any]:
    """Collect only successful expert episodes; every row is one real env.step transition."""
    expert_cls = _load_expert_class()
    target = int(episodes)
    if target <= 0:
        raise SystemExit("dataset: --episodes must be positive")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = int(max_attempts) if max_attempts is not None else max(target * 10, target + 20)
    env = _make_env_from(env_factory, True)
    rows: List[Dict[str, Any]] = []
    episode_rows: List[Dict[str, Any]] = []
    attempts = 0
    seed = int(seed_base)
    t0 = time.time()
    try:
        while len(episode_rows) < target and attempts < limit:
            attempt_seed = seed + attempts
            attempts += 1
            obs, _ = env.reset(seed=attempt_seed, options={"peg_jitter": 1.0})
            labeler = expert_cls(env)
            buffer: List[Tuple[np.ndarray, np.ndarray, str]] = []
            steps = 0
            last_info: Dict[str, Any] = {}
            while True:
                expert_action, meta = labeler.label(env)
                action = np.asarray(expert_action, dtype=np.float32).reshape(-1)
                if action.shape != (ACTION_DIM,):
                    raise RuntimeError("expert action shape %s, expected (7,)" % (action.shape,))
                if not np.all(np.isfinite(action)):
                    raise RuntimeError("expert returned a non-finite action")
                action = np.clip(action, -1.0, 1.0)
                meta = meta or {}
                phase = str(meta.get("phase", "unknown"))
                unrecoverable = bool(meta.get("unrecoverable", False))
                obs_next, _reward, terminated, truncated, last_info = env.step(action)
                steps += 1
                if not unrecoverable:
                    buffer.append((np.asarray(obs, dtype=np.float32).copy(), action.copy(), phase))
                obs = obs_next
                if terminated or truncated:
                    break
                if steps >= 2000:
                    raise RuntimeError("episode exceeded 2000 control steps without truncation")
            if bool(last_info.get("success", False)):
                episode_id = len(episode_rows)
                phases_here = [entry[2] for entry in buffer]
                for obs_row, action_row, phase in buffer:
                    rows.append({"obs": obs_row, "action": action_row, "episode": episode_id,
                                 "seed": attempt_seed, "phase": phase})
                episode_rows.append({"episode_id": episode_id, "seed": attempt_seed,
                                     "steps": steps, "phases": ";".join(phases_here)})
                if len(episode_rows) % 10 == 0:
                    print("  collected %d/%d episodes (%d steps)"
                          % (len(episode_rows), target, len(rows)))
    finally:
        env.close()
    if not episode_rows:
        raise SystemExit("dataset: no successful expert episodes were collected "
                         "in %d attempts" % attempts)

    episode = np.asarray([r["episode"] for r in rows], dtype=np.int64)
    seed_arr = np.asarray([r["seed"] for r in rows], dtype=np.int64)
    phase_arr = np.asarray([r["phase"] for r in rows], dtype=str)
    obs_arr = np.asarray([r["obs"] for r in rows], dtype=np.float32)
    act_arr = np.asarray([r["action"] for r in rows], dtype=np.float32)
    split_info = split_episode_masks(episode, seed=0)
    dataset_path = out_dir / "peg_dataset.npz"
    np.savez_compressed(dataset_path, obs=obs_arr, action=act_arr, episode=episode,
                        seed=seed_arr, phase=phase_arr, split=split_info["split"],
                        train_mask=split_info["train_mask"], val_mask=split_info["val_mask"],
                        test_mask=split_info["test_mask"])

    episode_rows_out: List[Dict[str, Any]] = []
    for row in episode_rows:
        mask = episode == int(row["episode_id"])
        split = str(split_info["split"][mask][0]) if bool(mask.any()) else "train"
        episode_rows_out.append({**row, "split": split})
    ledger_keys = ["episode_id", "seed", "steps", "split", "phases"]
    _write_csv(out_dir / "episodes.csv", episode_rows_out, ledger_keys)

    phase_values, phase_counts = np.unique(phase_arr, return_counts=True)
    d_act = np.linalg.norm(np.diff(act_arr, axis=0), axis=1) if len(act_arr) > 1 else np.zeros(1)
    by_split = {}
    for name, mask_name in (("train", "train_mask"), ("val", "val_mask"),
                            ("test", "test_mask")):
        mask = split_info[mask_name]
        by_split[name] = {
            "episodes": int(len(np.unique(episode[mask]))) if bool(mask.any()) else 0,
            "steps": int(mask.sum()),
        }
    report = {
        "episodes": int(len(episode_rows_out)),
        "steps": int(len(rows)),
        "attempted_episodes": int(attempts),
        "failed_episodes_attempted": int(attempts - len(episode_rows_out)),
        "success_rate_of_collection": float(len(episode_rows_out)) / float(attempts),
        "episodes_by_split": {name: by_split[name]["episodes"] for name in by_split},
        "steps_by_split": {name: by_split[name]["steps"] for name in by_split},
        "phase_step_counts": {str(k): int(v) for k, v in zip(phase_values, phase_counts)},
        "action_range": {"min": float(act_arr.min()), "max": float(act_arr.max()),
                         "per_dim_min": act_arr.min(axis=0).round(6).tolist(),
                         "per_dim_max": act_arr.max(axis=0).round(6).tolist()},
        "consecutive_action_delta_mean": float(d_act.mean()),
        "obs_dim": int(obs_arr.shape[1]),
        "action_dim": int(act_arr.shape[1]),
        "aligned_samples": int(len(obs_arr)),
        "wall_seconds": float(time.time() - t0),
    }
    _write_json(out_dir / "quality_report.json", report)
    print(json.dumps(report, indent=1)[:1600])
    return {"dataset": str(dataset_path), "report": report,
            "episodes": len(episode_rows_out), "steps": len(rows)}


def cmd_dataset(args: argparse.Namespace) -> int:
    """Collect successful expert episodes from real env.step, split by episode."""
    collect_expert_dataset(int(args.episodes), int(args.seed_base), Path(args.out),
                           env_factory=None, max_attempts=args.max_attempts)
    return 0


# --------------------------------------------------------------------------- student network
class StudentNet(nn.Module):
    """43 -> 256 -> 256 -> 7 regression policy (dimensions read from the dataset)."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACTION_DIM,
                 hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.net = nn.Sequential(nn.Linear(self.obs_dim, self.hidden), nn.Tanh(),
                                 nn.Linear(self.hidden, self.hidden), nn.Tanh(),
                                 nn.Linear(self.hidden, self.act_dim))

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)


def save_student(net: StudentNet, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    th.save({"state_dict": net.state_dict(), "obs_dim": int(net.obs_dim),
             "act_dim": int(net.act_dim), "hidden": int(net.hidden)}, path)


def load_student(path: Path) -> StudentNet:
    path = Path(path)
    if not path.exists():
        raise SystemExit("student checkpoint not found: %s" % path)
    blob = th.load(path, map_location="cpu", weights_only=False)
    net = StudentNet(int(blob["obs_dim"]), int(blob["act_dim"]), int(blob["hidden"]))
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net


def make_policy(net: StudentNet) -> Policy:
    """Deterministic student policy: the MLP mean, clipped to the action box."""
    def policy(obs: np.ndarray) -> np.ndarray:
        with th.no_grad():
            out = net(th.as_tensor(np.asarray(obs, dtype=np.float32)[None, :]))
        return np.clip(out[0].detach().cpu().numpy(), -1.0, 1.0).astype(np.float32)
    return policy


def train_bc(obs: np.ndarray, action: np.ndarray, train_mask: np.ndarray,
             val_mask: np.ndarray, epochs: int, lr: float = 1.0e-3, batch: int = 256,
             seed: int = 0, hidden: int = 256) -> Tuple[StudentNet, List[Dict[str, float]]]:
    """Train MSE regression of the expert action; deterministic validation metrics."""
    obs = np.asarray(obs, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=bool)
    val_mask = np.asarray(val_mask, dtype=bool)
    if len(obs) != len(action) or len(obs) != len(train_mask) or len(obs) != len(val_mask):
        raise ValueError("training arrays are not aligned")
    if not bool(train_mask.any()):
        raise ValueError("no training samples")
    if not bool(val_mask.any()):
        val_mask = train_mask.copy()
    th.manual_seed(int(seed))
    net = StudentNet(int(obs.shape[1]), int(action.shape[1]), int(hidden))
    opt = th.optim.Adam(net.parameters(), lr=float(lr))
    x_train = th.as_tensor(obs[train_mask], dtype=th.float32)
    y_train = th.as_tensor(action[train_mask], dtype=th.float32)
    x_val = th.as_tensor(obs[val_mask], dtype=th.float32)
    y_val = th.as_tensor(action[val_mask], dtype=th.float32)
    n = int(x_train.shape[0])
    batch = max(1, int(batch))
    history: List[Dict[str, float]] = []
    for epoch in range(int(epochs)):
        perm = th.randperm(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            pred = net(x_train[idx])
            loss = th.mean((pred - y_train[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        with th.no_grad():
            diff = net(x_val) - y_val
            val_mse = float(th.mean(diff ** 2))
            val_mae = float(th.mean(th.abs(diff)))
        row = {"epoch": float(epoch + 1), "train_mse": float(total / n),
               "val_mse": val_mse, "val_rmse": float(math.sqrt(max(0.0, val_mse))),
               "val_mae": val_mae}
        history.append(row)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == int(epochs):
            print("  epoch %3d train mse %.6f  val mse %.6f  val mae %.4f"
                  % (epoch + 1, row["train_mse"], val_mse, val_mae))
    net.eval()
    return net, history


# --------------------------------------------------------------------------- closed-loop helpers
def _new_flags() -> Dict[str, bool]:
    return {key: False for key in CSV_FLAGS}


def _update_flags(flags: Dict[str, bool], info: Dict[str, Any], table_top_z: float) -> None:
    flags["grasped"] = bool(flags["grasped"] or bool(info.get("in_gripper", False)))
    peg_pos = info.get("peg_pos")
    if peg_pos is not None:
        peg = np.asarray(peg_pos, dtype=float).reshape(-1)
        if peg.shape[0] >= 3:
            flags["lifted"] = bool(flags["lifted"]
                                   or float(peg[2]) > float(table_top_z) + LIFT_DELTA_M)
    if info.get("peg_xy_error") is not None:
        flags["over_hole"] = bool(flags["over_hole"]
                                  or float(info["peg_xy_error"]) < OVER_HOLE_XY_M)
    if info.get("insert_depth_m") is not None:
        flags["inserted"] = bool(flags["inserted"]
                                 or float(info["insert_depth_m"]) >= INSERT_DEPTH_MIN_M)
    flags["released"] = bool(flags["released"] or bool(info.get("released", False)))


def run_student_episode(env: Any, seed: int, policy: Policy) -> Dict[str, Any]:
    """One closed-loop episode driven ONLY by policy(obs); every control step is env.step."""
    obs, _ = env.reset(seed=int(seed), options={"peg_jitter": 1.0})
    table_top_z = float(getattr(env, "table_top_z", TABLE_TOP_Z))
    flags = _new_flags()
    steps = 0
    min_xy = float("inf")
    max_depth = 0.0
    info: Dict[str, Any] = {}
    while True:
        action = np.asarray(policy(obs), dtype=np.float32).reshape(-1)
        if action.shape != (ACTION_DIM,):
            raise RuntimeError("student action shape %s, expected (7,)" % (action.shape,))
        if not np.all(np.isfinite(action)):
            raise RuntimeError("student returned a non-finite action")
        action = np.clip(action, -1.0, 1.0)
        obs, _reward, terminated, truncated, info = env.step(action)
        steps += 1
        _update_flags(flags, info, table_top_z)
        if info.get("peg_xy_error") is not None:
            min_xy = min(min_xy, float(info["peg_xy_error"]))
        if info.get("insert_depth_m") is not None:
            max_depth = max(max_depth, float(info["insert_depth_m"]))
        if terminated or truncated:
            break
        if steps >= 2000:
            raise RuntimeError("episode exceeded 2000 control steps without truncation")
    flags["success"] = bool(info.get("success", False))
    return {"seed": int(seed), "steps": int(steps), **flags,
            "min_peg_xy_error": float(min_xy) if math.isfinite(min_xy) else None,
            "max_insert_depth_m": float(max_depth),
            "final_insert_depth_m": (float(info["insert_depth_m"])
                                     if info.get("insert_depth_m") is not None else None),
            "final_tilt_deg": (float(info["tilt_deg"])
                               if info.get("tilt_deg") is not None else None)}


def summarize_episodes(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Success and per-stage counts with Wilson-style intervals."""
    n = int(len(rows))
    summary: Dict[str, Any] = {"episodes": n}
    for key in CSV_FLAGS:
        count = int(sum(1 for row in rows if bool(row.get(key, False))))
        rate = float(count) / float(n) if n else 0.0
        low, high = wilson_interval(count, n)
        summary[key] = count
        summary["%s_rate" % key] = rate
        summary["%s_wilson_lower" % key] = low
        summary["%s_wilson_upper" % key] = high
    k = int(summary["success"])
    summary["successes"] = k
    summary["success_rate"] = float(k) / float(n) if n else 0.0
    summary["wilson_lower"] = summary["success_wilson_lower"]
    summary["wilson_upper"] = summary["success_wilson_upper"]
    summary["stages"] = {
        key: {"count": int(summary[key]), "rate": float(summary["%s_rate" % key]),
              "wilson_lower": float(summary["%s_wilson_lower" % key]),
              "wilson_upper": float(summary["%s_wilson_upper" % key])}
        for key in CSV_FLAGS
    }
    summary["steps_mean"] = float(np.mean([row["steps"] for row in rows])) if rows else 0.0
    return summary


def closed_loop(net: StudentNet, episodes: int, seed_base: int, dr: bool = True,
                env_factory: Optional[EnvFactory] = None) -> Dict[str, Any]:
    """Drive the real environment with the deterministic student and count stages."""
    env = _make_env_from(env_factory, dr)
    policy = make_policy(net)
    rows: List[Dict[str, Any]] = []
    try:
        for i in range(int(episodes)):
            rows.append(run_student_episode(env, int(seed_base) + i, policy))
    finally:
        env.close()
    summary = summarize_episodes(rows)
    summary["rows"] = rows
    print("  closed loop: %d/%d success" % (summary["successes"], summary["episodes"]))
    return summary


def cmd_bc(args: argparse.Namespace) -> int:
    """Train the student on the dataset and evaluate it closed loop."""
    dataset_path = Path(args.dataset)
    data = _load_dataset(dataset_path)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    net, history = train_bc(data["obs"], data["action"], data["train_mask"],
                            data["val_mask"], int(args.epochs), float(args.lr),
                            int(args.batch), int(args.seed), int(args.hidden))
    student_path = out_dir / "student_bc.pt"
    save_student(net, student_path)
    _write_csv(out_dir / "train_log.csv", history)
    closed = closed_loop(net, int(args.eval_episodes), int(args.eval_seed), dr=True,
                         env_factory=None)
    closed_rows = [{"policy": "student_bc", "condition": "pose_dr",
                    "domain_randomisation": True, **row} for row in closed["rows"]]
    _write_csv(out_dir / "per_episode.csv", closed_rows,
               ["policy", "condition", "domain_randomisation", "seed", "steps"]
               + list(CSV_FLAGS)
               + ["min_peg_xy_error", "max_insert_depth_m", "final_insert_depth_m",
                  "final_tilt_deg"])
    final = history[-1]
    summary = {
        "dataset": str(dataset_path), "student": str(student_path),
        "obs_dim": int(data["obs"].shape[1]), "action_dim": int(data["action"].shape[1]),
        "epochs": int(args.epochs), "hidden": int(args.hidden),
        "train_samples": int(data["train_mask"].sum()),
        "val_samples": int(data["val_mask"].sum()),
        "val_mse": float(final["val_mse"]), "val_rmse": float(final["val_rmse"]),
        "val_mae": float(final["val_mae"]),
        "closed_loop": {key: value for key, value in closed.items()
                        if key not in ("rows", "stages")},
        "closed_loop_stages": closed["stages"],
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("closed_loop", "closed_loop_stages")}, indent=1))
    return 0


# --------------------------------------------------------------------------- DAgger
def cmd_dagger(args: argparse.Namespace) -> int:
    """One DAgger round: the student drives, the expert labels the same visited state."""
    expert_cls = _load_expert_class()
    aggregate_path = Path(args.aggregate)
    if aggregate_path.exists():
        prior = _load_dataset(aggregate_path)
        source = str(aggregate_path)
    else:
        prior = _load_dataset(Path(args.dataset))
        source = str(args.dataset)
    net = load_student(Path(args.student))
    round_dir = Path(args.out) / ("round%02d" % int(args.round))
    round_dir.mkdir(parents=True, exist_ok=True)
    env = _make_env_from(None, True)
    policy = make_policy(net)
    rng = np.random.default_rng(int(args.seed))
    takeover = float(np.clip(float(args.takeover), 0.0, 1.0))
    prior_episode = prior["episode"]
    next_episode = int(prior_episode.max()) + 1 if len(prior_episode) else 0
    added_obs: List[np.ndarray] = []
    added_action: List[np.ndarray] = []
    added_episode: List[int] = []
    added_seed: List[int] = []
    added_phase: List[str] = []
    episode_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        for i in range(int(args.episodes)):
            episode_seed = int(args.seed_base) + i
            obs, _ = env.reset(seed=episode_seed, options={"peg_jitter": 1.0})
            labeler = expert_cls(env)
            table_top_z = float(getattr(env, "table_top_z", TABLE_TOP_Z))
            flags = _new_flags()
            steps = 0
            labelled_here = 0
            info: Dict[str, Any] = {}
            while True:
                student_action = np.asarray(policy(obs), dtype=np.float32).reshape(-1)
                expert_action, meta = labeler.label(env)
                expert_action = np.asarray(expert_action, dtype=np.float32).reshape(-1)
                meta = meta or {}
                unrecoverable = bool(meta.get("unrecoverable", False))
                label_ok = (expert_action.shape == (ACTION_DIM,)
                            and bool(np.all(np.isfinite(expert_action)))
                            and not unrecoverable)
                if label_ok:
                    added_obs.append(np.asarray(obs, dtype=np.float32).copy())
                    added_action.append(np.clip(expert_action, -1.0, 1.0).copy())
                    added_episode.append(next_episode + i)
                    added_seed.append(episode_seed)
                    added_phase.append(str(meta.get("phase", "unknown")))
                    labelled_here += 1
                use_expert = bool(label_ok and takeover > 0.0 and rng.random() < takeover)
                action = expert_action if use_expert else student_action
                action = np.clip(action, -1.0, 1.0)
                obs, _reward, terminated, truncated, info = env.step(action)
                steps += 1
                _update_flags(flags, info, table_top_z)
                if terminated or truncated:
                    break
                if steps >= 2000:
                    raise RuntimeError("episode exceeded 2000 control steps without truncation")
            episode_rows.append({"seed": episode_seed, "steps": steps,
                                 "labelled_states": labelled_here,
                                 "student_success_before": bool(info.get("success", False)),
                                 **flags})
    finally:
        env.close()

    obs_all = prior["obs"]
    action_all = prior["action"]
    episode_all = prior["episode"]
    seed_all = prior["seed"]
    phase_all = prior["phase"]
    if added_obs:
        obs_all = np.concatenate([obs_all, np.asarray(added_obs, dtype=np.float32)], axis=0)
        action_all = np.concatenate([action_all,
                                     np.asarray(added_action, dtype=np.float32)], axis=0)
        episode_all = np.concatenate([episode_all,
                                      np.asarray(added_episode, dtype=np.int64)], axis=0)
        seed_all = np.concatenate([seed_all, np.asarray(added_seed, dtype=np.int64)], axis=0)
        phase_all = np.concatenate([np.asarray(phase_all, dtype=str),
                                    np.asarray(added_phase, dtype=str)], axis=0)
    split_info = split_episode_masks(episode_all, seed=0)
    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(aggregate_path, obs=obs_all, action=action_all,
                        episode=episode_all, seed=seed_all, phase=phase_all,
                        split=split_info["split"], train_mask=split_info["train_mask"],
                        val_mask=split_info["val_mask"], test_mask=split_info["test_mask"])

    net, history = train_bc(obs_all, action_all, split_info["train_mask"],
                            split_info["val_mask"], int(args.epochs), float(args.lr),
                            int(args.batch), int(args.seed) + int(args.round),
                            int(args.hidden))
    student_path = round_dir / ("student_dagger_r%d.pt" % int(args.round))
    save_student(net, student_path)
    _write_csv(round_dir / "train_log.csv", history)
    episode_keys = ["seed", "steps", "labelled_states", "student_success_before"] \
        + list(CSV_FLAGS)
    _write_csv(round_dir / "episodes.csv", episode_rows, episode_keys)

    closed = closed_loop(net, int(args.eval_episodes), int(args.eval_seed), dr=True,
                         env_factory=None)
    closed_rows = [{"policy": "student_dagger_r%d" % int(args.round),
                    "condition": "pose_dr", "domain_randomisation": True, **row}
                   for row in closed["rows"]]
    _write_csv(round_dir / "closed_loop.csv", closed_rows,
               ["policy", "condition", "domain_randomisation", "seed", "steps"]
               + list(CSV_FLAGS)
               + ["min_peg_xy_error", "max_insert_depth_m", "final_insert_depth_m",
                  "final_tilt_deg"])
    final = history[-1]
    summary = {
        "round": int(args.round), "takeover": takeover,
        "aggregate": str(aggregate_path), "aggregate_source_before": source,
        "dataset_states_before": int(len(prior["obs"])),
        "labelled_states_added": int(len(added_obs)),
        "dataset_states_total": int(len(obs_all)),
        "student_episodes": int(args.episodes),
        "student_success_rate_before_training": (
            float(np.mean([row["student_success_before"] for row in episode_rows]))
            if episode_rows else 0.0),
        "obs_dim": int(obs_all.shape[1]), "action_dim": int(action_all.shape[1]),
        "epochs": int(args.epochs), "hidden": int(args.hidden),
        "student": str(student_path),
        "val_mse": float(final["val_mse"]), "val_rmse": float(final["val_rmse"]),
        "val_mae": float(final["val_mae"]),
        "closed_loop": {key: value for key, value in closed.items()
                        if key not in ("rows", "stages")},
        "closed_loop_stages": closed["stages"],
        "wall_seconds": float(time.time() - t0),
    }
    _write_json(round_dir / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("closed_loop", "closed_loop_stages")}, indent=1))
    return 0


# --------------------------------------------------------------------------- formal evaluation
EVAL_CSV_KEYS = (["policy", "condition", "domain_randomisation", "seed", "steps"]
                 + list(CSV_FLAGS)
                 + ["min_peg_xy_error", "max_insert_depth_m", "final_insert_depth_m",
                    "final_tilt_deg"])


def cmd_eval(args: argparse.Namespace) -> int:
    """Formal evaluation with nominal physics and with pose/jitter domain randomisation."""
    path = Path(args.student)
    net = load_student(path)
    policy = make_policy(net)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_name = path.stem
    rows: List[Dict[str, Any]] = []
    conditions = (("nominal", False), ("pose_dr", True))
    for condition, dr in conditions:
        env = _make_env_from(None, dr)
        try:
            for i in range(int(args.episodes)):
                episode = run_student_episode(env, int(args.seed_base) + i, policy)
                rows.append({"policy": policy_name, "condition": condition,
                             "domain_randomisation": bool(dr), **episode})
        finally:
            env.close()
    _write_csv(out_dir / "per_episode.csv", rows, EVAL_CSV_KEYS)
    summary: Dict[str, Any] = {
        "policy": str(path), "episodes_per_condition": int(args.episodes),
        "seed_base": int(args.seed_base),
    }
    for condition, dr in conditions:
        subset = [row for row in rows if row["condition"] == condition]
        condition_summary = summarize_episodes(subset)
        condition_summary.pop("rows", None)
        condition_summary["domain_randomisation"] = bool(dr)
        summary[condition] = condition_summary
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    return 0


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    dataset = sub.add_parser("dataset")
    dataset.add_argument("--episodes", type=int, default=100)
    dataset.add_argument("--seed-base", type=int, default=50000)
    dataset.add_argument("--out", default=str(DATA))
    dataset.add_argument("--max-attempts", type=int, default=None)
    dataset.set_defaults(func=cmd_dataset)

    bc = sub.add_parser("bc")
    bc.add_argument("--dataset", default=str(DATA / "peg_dataset.npz"))
    bc.add_argument("--out", default=str(OUT / "bc"))
    bc.add_argument("--epochs", type=int, default=60)
    bc.add_argument("--eval-episodes", type=int, default=8)
    bc.add_argument("--eval-seed", type=int, default=70000)
    bc.add_argument("--lr", type=float, default=1.0e-3)
    bc.add_argument("--batch", type=int, default=256)
    bc.add_argument("--hidden", type=int, default=256)
    bc.add_argument("--seed", type=int, default=0)
    bc.set_defaults(func=cmd_bc)

    dagger = sub.add_parser("dagger")
    dagger.add_argument("--student", required=True)
    dagger.add_argument("--round", type=int, required=True)
    dagger.add_argument("--takeover", type=float, required=True)
    dagger.add_argument("--episodes", type=int, required=True)
    dagger.add_argument("--epochs", type=int, required=True)
    dagger.add_argument("--dataset", default=str(DATA / "peg_dataset.npz"))
    dagger.add_argument("--aggregate", default=str(DATA / "aggregate.npz"))
    dagger.add_argument("--out", default=str(OUT / "dagger"))
    dagger.add_argument("--seed-base", type=int, default=60000)
    dagger.add_argument("--seed", type=int, default=0)
    dagger.add_argument("--lr", type=float, default=8.0e-4)
    dagger.add_argument("--batch", type=int, default=256)
    dagger.add_argument("--hidden", type=int, default=256)
    dagger.add_argument("--eval-episodes", type=int, default=8)
    dagger.add_argument("--eval-seed", type=int, default=70000)
    dagger.set_defaults(func=cmd_dagger)

    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--student", required=True)
    evaluate.add_argument("--episodes", type=int, default=30)
    evaluate.add_argument("--seed-base", type=int, default=94000)
    evaluate.add_argument("--out", default=str(OUT / "eval"))
    evaluate.set_defaults(func=cmd_eval)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
