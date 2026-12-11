#!/usr/bin/env python
"""M2.6c sequential curriculum training: phase-conditioned PPO for the full pick-and-place.

One policy, one action space, one observation.  What changes with respect to M2.6b:

  1. the observation is 46-D: the frozen 42-D state block plus a 4-D one-hot phase block that
     the ENV derives from measured physics (scripts/z1_seq.py).  The extra input columns of the
     first layer start at exactly zero, so the initial policy is numerically identical to the
     stage-3 checkpoint (verified to 2.4e-7 by scripts/z1_ppo_seq.py);
  2. the reset distribution is a curriculum of four VALID physical initial states - the original
     full-task reset plus "already grasped, 40-110 mm from the goal", "already grasped above the
     pad at a random height" and "already grasped, resting on the pad with the jaws closed" -
     whose sampling ratios move from sub-skill-heavy to full-task-heavy;
  3. the reward is r3-seq: XY progress potential in phase 1 with a safe-height term, gated Z
     potential in phase 2 (and a penalty for descending out of tolerance), and a release term
     that pays only the MEASURED jaw-opening increase while the object rests on the pad;
  4. transport states of the frozen stage-3 policy carry a KL constraint, so the inherited
     carry skill is not overwritten while the new sub-skills are learned.

Nothing in the physics, the gripper geometry, the action mapping, the success predicate or the
stage 1-3 checkpoints is touched.  The scripted expert never acts during training or evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gymnasium as gym  # noqa: E402
import torch as th  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from z1_env import ACTION_DIM, GOAL_TOL_XY_M, OBS_DIM_SEQ, Z1PickPlaceEnv  # noqa: E402
from z1_ppo_seq import PPOSeq, expand_policy_obs  # noqa: E402
from z1_seq import CURRICULUM_NAMES, phase_one_hot  # noqa: E402

RUNS = ROOT / "results" / "z1_runs"


@dataclass
class CurriculumSchedule:
    """Sampling weights and optimiser settings for one training stage."""

    stage: str
    steps: int
    weights: Dict[str, float]
    learning_rate: float = 2.0e-4
    kl_coef: float = 0.5
    ent_coef: float = 0.003
    note: str = ""

    def normalised(self) -> Dict[str, float]:
        total = float(sum(self.weights.values()))
        return {k: float(v) / total for k, v in self.weights.items()}


class CurriculumScheduler:
    """Holds the current reset mixture.  Read by the env at reset time ONLY."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, stage: str = "init"):
        self.stage = stage
        self.set_weights(weights or {CURRICULUM_NAMES[0]: 1.0})

    def set_weights(self, weights: Dict[str, float]) -> None:
        clean = {k: float(v) for k, v in weights.items() if float(v) > 0.0}
        bad = [k for k in clean if k not in CURRICULUM_NAMES]
        if bad:
            raise ValueError("unknown curriculum kind(s) %s (known: %s)" % (bad, CURRICULUM_NAMES))
        if not clean:
            raise ValueError("at least one curriculum kind must have a positive weight")
        total = float(sum(clean.values()))
        self.weights = {k: v / total for k, v in clean.items()}
        self.kinds = list(self.weights.keys())
        self.probs = np.array([self.weights[k] for k in self.kinds], dtype=float)

    def sample(self, rng: np.random.Generator) -> str:
        return str(rng.choice(self.kinds, p=self.probs))


class EpisodeStats(gym.Wrapper):
    """Records per-episode and per-step MEASURED quantities; chooses the curriculum at reset."""

    def __init__(self, env: Z1PickPlaceEnv, scheduler: CurriculumScheduler, seed: int = 0):
        super().__init__(env)
        self.scheduler = scheduler
        self.rng = np.random.default_rng(int(seed))
        self.episode: Dict[str, Any] = {}
        self.episodes: List[Dict[str, Any]] = []
        self.step_feats: List[Dict[str, float]] = []

    def reset(self, **kwargs):
        kind = str(kwargs.pop("curriculum", None) or self.scheduler.sample(self.rng))
        options = dict(kwargs.pop("options", {}) or {})
        options.update({"stage": 4, "init": kind, "domain_randomisation": True})
        obs, info = self.env.reset(options=options, **kwargs)
        self.episode = {
            "curriculum": kind, "start_phase": int(info.get("phase", 0)),
            "return": 0.0, "steps": 0, "grasped": False, "max_lift_mm": -1e9,
            "min_goal_mm": 1e9, "success": False, "curriculum_success": False,
            "failure": None, "opening_max_mm": 0.0, "tilt_deg": 0.0,
            "z_error_mm": 0.0, "on_goal_pad_seen": False,
            "phase_visits": [0, 0, 0, 0], "grip_steps": 0, "grip_frac": 0.0,
            "release_bonus": 0.0, "curriculum_bonus": 0.0,
        }
        if "curriculum_state" in info:
            self.episode["curriculum_state"] = info["curriculum_state"]
        return obs, info

    def step(self, action):
        obs, rew, term, trunc, info = self.env.step(action)
        ep = self.episode
        ep["return"] += float(rew)
        ep["steps"] += 1
        gd = 1000.0 * float(info["goal_dist_m"])
        ep["min_goal_mm"] = min(ep["min_goal_mm"], gd)
        ep["max_lift_mm"] = max(ep["max_lift_mm"], 1000.0 * float(info["lift_m"]))
        ep["opening_max_mm"] = max(ep["opening_max_mm"], 1000.0 * float(info["opening_m"]))
        ep["tilt_deg"] = float(info["object_tilt_deg"])
        ep["z_error_mm"] = 1000.0 * abs(float(info["obj_pos"][2]) - self.env.goal_rest_z)
        ep["on_goal_pad_seen"] = ep["on_goal_pad_seen"] or bool(info["on_goal_pad"])
        ep["grasped"] = ep["grasped"] or bool(info["both_pads_contact"])
        ep["grip_steps"] += int(bool(info["both_pads_contact"]))
        ep["phase_visits"][int(info["phase"])] += 1
        terms = info.get("terms", {})
        ep["release_bonus"] += float(terms.get("release_bonus", 0.0))
        ep["curriculum_bonus"] += float(terms.get("curriculum_bonus", 0.0))
        self.step_feats.append({
            "xy_mm": gd, "z_error_mm": ep["z_error_mm"], "tilt_deg": ep["tilt_deg"],
            "opening_mm": 1000.0 * float(info["opening_m"]), "phase": int(info["phase"]),
            "grasp_ok": float(bool(info["both_pads_contact"])),
            "released": float(bool(info["released"])),
        })
        if term or trunc:
            ep["success"] = bool(info.get("success"))
            ep["curriculum_success"] = bool(info.get("curriculum_success"))
            ep["failure"] = info.get("failure")
            ep["terminal_conditions"] = info.get("terminal_conditions")
            ep["grip_frac"] = ep["grip_steps"] / max(1, ep["steps"])
            self.episodes.append(dict(ep))
        return obs, rew, term, trunc, info


def evaluate(model, env_factory, kind: str, episodes: int, seed_base: int,
             domain_randomisation: bool = True) -> Dict[str, Any]:
    """Deterministic evaluation on FRESH reset seeds; success is the env success predicate."""
    env = env_factory()
    rows: List[Dict[str, Any]] = []
    for i in range(int(episodes)):
        seed = int(seed_base) + i
        obs, info = env.reset(seed=seed, options={
            "stage": 4, "init": kind, "domain_randomisation": bool(domain_randomisation)})
        ret, steps = 0.0, 0
        max_lift, min_goal, opening_max = -1e9, 1e9, 0.0
        grasped = False
        on_pad_seen = False
        release_steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            ret += float(rew)
            steps += 1
            max_lift = max(max_lift, 1000.0 * float(info["lift_m"]))
            min_goal = min(min_goal, 1000.0 * float(info["goal_dist_m"]))
            opening_max = max(opening_max, 1000.0 * float(info["opening_m"]))
            grasped = grasped or bool(info["both_pads_contact"])
            on_pad_seen = on_pad_seen or bool(info["on_goal_pad"])
            release_steps += int(bool(info["released"]))
            if term or trunc:
                break
        rows.append({
            "kind": kind, "seed": seed, "domain_randomisation": bool(domain_randomisation),
            "success": bool(info.get("success")),
            "curriculum_success": bool(info.get("curriculum_success")),
            "failure": info.get("failure"), "steps": steps, "return": ret,
            "max_lift_mm": max_lift, "min_goal_mm": min_goal,
            "final_goal_mm": 1000.0 * float(info["goal_dist_m"]),
            "final_z_m": float(info["obj_pos"][2]),
            "z_error_mm": 1000.0 * abs(float(info["obj_pos"][2]) - env.goal_rest_z),
            "tilt_deg": float(info["object_tilt_deg"]),
            "opening_mm": 1000.0 * float(info["opening_m"]),
            "opening_max_mm": opening_max,
            "released": bool(info["released"]), "release_steps": int(release_steps),
            "on_goal_pad": bool(info["on_goal_pad"]), "on_goal_pad_seen": bool(on_pad_seen),
            "grasped": bool(grasped), "phase_final": int(info["phase"]),
            "phase_visits": info["phase_summary"]["phase_visits"],
            "terminal_conditions": info.get("terminal_conditions"),
        })
    env.close()
    n = len(rows)
    k = int(sum(r["success"] for r in rows))
    return {
        "kind": kind, "episodes": n, "successes": k,
        "success_rate": (k / n if n else 0.0),
        "release_rate": float(np.mean([r["released"] for r in rows])) if rows else 0.0,
        "on_pad_rate": float(np.mean([r["on_goal_pad_seen"] for r in rows])) if rows else 0.0,
        "steps_mean": float(np.mean([r["steps"] for r in rows])) if rows else 0.0,
        "return_mean": float(np.mean([r["return"] for r in rows])) if rows else 0.0,
        "min_goal_mm_mean": float(np.mean([r["min_goal_mm"] for r in rows])) if rows else 0.0,
        "final_goal_mm_mean": float(np.mean([r["final_goal_mm"] for r in rows])) if rows else 0.0,
        "z_error_mm_mean": float(np.mean([r["z_error_mm"] for r in rows])) if rows else 0.0,
        "tilt_deg_mean": float(np.mean([r["tilt_deg"] for r in rows])) if rows else 0.0,
        "opening_mm_mean": float(np.mean([r["opening_mm"] for r in rows])) if rows else 0.0,
        "rows": rows,
    }


class TrainingLogCallback(BaseCallback):
    """One CSV row per PPO update with the quantities this project must not skip."""

    def __init__(self, env: EpisodeStats, out_dir: Path, tag: str, kl_coef: float,
                 verbose: int = 0):
        super().__init__(verbose)
        self.ep_stats = env
        self.out_dir = Path(out_dir)
        self.tag = tag
        self.kl_coef = float(kl_coef)
        self.update_rows: List[Dict[str, Any]] = []
        self.episode_rows: List[Dict[str, Any]] = []
        self.start_wall = time.time()

    def _on_step(self) -> bool:
        eps = self.ep_stats.episodes
        while len(self.episode_rows) < len(eps):
            self.episode_rows.append(dict(eps[len(self.episode_rows)]))
        return True

    def record_update(self, model) -> None:
        """Snapshot one completed PPO update.

        This is called explicitly right AFTER model.learn() returns, because stable-baselines3
        calls callback.on_rollout_end() BEFORE self.train() - logging from inside the callback
        would record the previous update (measured: every logger field came back NaN, which is
        exactly the kind of silently-broken diagnostic that hid the stage-4b failure).
        """
        logger = model.logger.name_to_value
        window = self.ep_stats.step_feats[-1024:]

        def mean(key: str) -> float:
            return float(np.mean([w[key] for w in window])) if window else 0.0

        obs = np.asarray(model._last_obs, dtype=np.float32).reshape(1, -1)
        try:
            diag = model.get_action_diagnostics(obs)
            grip_mean = float(np.asarray(diag["gripper_mean"]).reshape(-1)[0])
            grip_std = float(np.asarray(diag["gripper_std"]).reshape(-1)[0])
            grip_logstd = float(np.asarray(diag["gripper_log_std"]).reshape(-1)[0])
        except Exception:
            grip_mean = grip_std = grip_logstd = float("nan")
        recent = self.episode_rows[-20:]
        self.update_rows.append({
            "tag": self.tag, "env_steps": int(model.num_timesteps),
            "n_updates": int(model._n_updates),
            "policy_loss": float(logger.get("train/policy_gradient_loss", float("nan"))),
            "value_loss": float(logger.get("train/value_loss", float("nan"))),
            "entropy_loss": float(logger.get("train/entropy_loss", float("nan"))),
            "approx_kl": float(logger.get("train/approx_kl", float("nan"))),
            "clip_fraction": float(logger.get("train/clip_fraction", float("nan"))),
            "explained_variance": float(logger.get("train/explained_variance", float("nan"))),
            "kl_ref": float(logger.get("train/kl_ref", 0.0) or 0.0),
            "kl_coef": self.kl_coef,
            "gripper_mean": grip_mean, "gripper_std": grip_std, "gripper_log_std": grip_logstd,
            "xy_mm_mean": mean("xy_mm"), "z_error_mm_mean": mean("z_error_mm"),
            "tilt_deg_mean": mean("tilt_deg"), "opening_mm_mean": mean("opening_mm"),
            "grasp_ok_frac": mean("grasp_ok"), "released_frac": mean("released"),
            "phase_mean": mean("phase"),
            "ep_success": float(np.mean([e["success"] for e in recent])) if recent else 0.0,
            "ep_curriculum_success": (float(np.mean([e["curriculum_success"] for e in recent]))
                                      if recent else 0.0),
            "ep_release_frac": (float(np.mean([e["opening_max_mm"] >= 32.0 for e in recent]))
                                if recent else 0.0),
            "ep_return_mean": float(np.mean([e["return"] for e in recent])) if recent else 0.0,
            "ep_grip_frac": float(np.mean([e["grip_frac"] for e in recent])) if recent else 0.0,
            "wall_seconds": time.time() - self.start_wall,
        })


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def collect_reference_bank(policy, env: Z1PickPlaceEnv, episodes: int = 24,
                           seed_base: int = 77000) -> Dict[str, np.ndarray]:
    """Transport states actually visited by the stage-3 policy plus its action distribution.

    "Transport state" = object held between both pads, lifted clear of the pedestal, still
    OUTSIDE the goal XY tolerance.  These are the states the inherited carry skill owns and the
    only states the KL constraint is allowed to protect.
    """
    obs46: List[np.ndarray] = []
    obs42: List[np.ndarray] = []
    for i in range(int(episodes)):
        obs, info = env.reset(seed=int(seed_base) + i, options={
            "stage": 4, "init": "original", "domain_randomisation": True})
        while True:
            action, _ = policy.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            st = env._status()
            held = bool(st["in_gripper"]) and bool(st["both_pads_contact"])
            # Protected states: everything the stage-3 skill owns EXCEPT the states that the new
            # sub-skills must be free to change:
            #   * the approach/grasp phase (object not yet held) - so grasping cannot be traded
            #     away while the curriculum trains only already-grasped states;
            #   * the transport phase (held, lifted, still outside the goal tolerance).
            # The align/lower/release states are deliberately NOT protected.
            protect = (not held) or (held and float(st["lift"]) >= 0.05
                                     and float(st["goal_dist"]) > GOAL_TOL_XY_M)
            if protect:
                o42 = np.asarray(obs, dtype=np.float32).copy()
                obs42.append(o42)
                # the 46-D observation the new policy will see in the same state
                obs46.append(np.concatenate([o42, phase_one_hot(env.phase)]).astype(np.float32))
            if term or trunc:
                break
    bank42 = np.asarray(obs42, dtype=np.float32)
    bank46 = np.asarray(obs46, dtype=np.float32)
    if len(bank46) == 0:
        raise RuntimeError("no transport states were visited by the reference policy")
    obs_t = th.as_tensor(bank42, device=policy.device)
    with th.no_grad():
        dist = policy.policy.get_distribution(obs_t).distribution
        mean = dist.mean.cpu().numpy().astype(np.float32)
        std = dist.stddev.cpu().numpy().astype(np.float32)
    return {"obs46": bank46, "obs42": bank42, "mean": mean, "std": std}


def default_schedule() -> List[CurriculumSchedule]:
    """Documented curriculum: sub-skill heavy first, full task heavy last."""
    return [
        CurriculumSchedule("S1_align_xy", 20000,
                           {"full": 0.20, "grasp_xy": 0.35, "grasp_lower": 0.25,
                            "grasp_release": 0.20}, learning_rate=2.0e-4, kl_coef=0.5,
                           note="XY alignment focus"),
        CurriculumSchedule("S2_lower", 25000,
                           {"full": 0.30, "grasp_xy": 0.20, "grasp_lower": 0.35,
                            "grasp_release": 0.15}, learning_rate=2.0e-4, kl_coef=0.5,
                           note="controlled lowering focus"),
        CurriculumSchedule("S3_release", 20000,
                           {"full": 0.40, "grasp_xy": 0.15, "grasp_lower": 0.20,
                            "grasp_release": 0.25}, learning_rate=2.0e-4, kl_coef=0.5,
                           note="release focus"),
        CurriculumSchedule("S4_full_task", 55000,
                           {"full": 0.70, "grasp_xy": 0.10, "grasp_lower": 0.10,
                            "grasp_release": 0.10}, learning_rate=1.0e-4, kl_coef=1.0,
                           note="mixed: full task dominates, sub-skills are revision"),
    ]


def _build_with_policy(policy_cls, init46: Path, vec_env):
    """Build a PPOSeq whose policy is policy_cls, with the inherited weights loaded on top.

    The extra parameters of the custom policy (the phase bias) are zero-initialised, so the
    resulting policy is numerically identical to the checkpoint.  Only those extra keys may be
    missing when the state dict is loaded - anything else missing is an error.
    """
    model = PPOSeq(policy_cls, vec_env, device="cpu", verbose=0,
                   n_steps=1024, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                   clip_range=0.2, ent_coef=0.003, learning_rate=1.0e-4,
                   policy_kwargs={"net_arch": [256, 256]})
    src = PPOSeq.load(str(init46), device="cpu", custom_objects={"kl_coef": 0.0})
    state = src.policy.state_dict()
    missing, unexpected = model.policy.load_state_dict(state, strict=False)
    extra = [k for k in missing if "phase_bias" not in k]
    if extra or unexpected:
        raise RuntimeError("state-dict mismatch: missing=%s unexpected=%s" % (extra, unexpected))
    model.num_timesteps = int(src.num_timesteps)
    model._n_updates = int(getattr(src, "_n_updates", 0))
    return model


def _load_with_policy(path: Path, env, policy_cls):
    """Load a checkpoint, falling back to the custom policy class when the archive needs it."""
    try:
        return PPOSeq.load(str(path), env=env, device="cpu", custom_objects={"kl_coef": 0.0})
    except Exception as first:
        if policy_cls is None:
            raise
        print("[load] stock load failed (%s); retrying with %s" % (type(first).__name__,
                                                                  policy_cls.__name__))
        return PPOSeq.load(str(path), env=env, device="cpu",
                           custom_objects={"kl_coef": 0.0, "policy_class": policy_cls})


def correction_schedule(steps: int = 30720) -> CurriculumSchedule:
    """The fixed-budget correction stage (M2.6c part 2), driven by measured failures.

    Diagnosed from the first 117,760-step run:
      * XY alignment learned (204/755 curriculum episodes) but lowering never completed
        (4/1039) and every lowering failure was the object 50 mm BELOW the resting height -
        i.e. pushed through the pad - which is what the new r_lower_floor / r_rest_dwell terms
        and the wider KL bank address;
      * release never happened because the gripper action mean sat at -3.0 (outside the action
        bounds) so "open" was never sampled; that is what the phase-conditioned gripper bias and
        the widened gripper exploration address;
      * the full-task episodes degraded because the KL bank covered only transport states, so
        the approach/grasp phase was unprotected.
    """
    return CurriculumSchedule(
        "S5_correction", int(steps),
        {"full": 0.45, "grasp_xy": 0.10, "grasp_lower": 0.25, "grasp_release": 0.20},
        learning_rate=2.0e-4, kl_coef=2.0,
        note="targeted correction: lowering stop signal, gripper opening, protected approach")


def m26d_schedule() -> List[CurriculumSchedule]:
    """M2.6D: fix lowering (stop at contact) and release (from real contact), keep transport.

    Measured basis (results/z1_runs/m26d_calibration.json): in the M2.6C lowering-reset states
    both the trained and the untouched stage-3 policy commanded a[2]=+1 (climb) and a[1]~-0.6
    (away from the goal), the object rose, drifted 6 -> 160 mm off the goal, the arm hit its joint
    limit and the object ended 46-83 mm below the resting height WITHOUT ever touching the pad.
    The plan therefore (a) replaces the escapable absolute height penalty with a bounded,
    one-sided hold, (b) keeps the XY potential active in every phase, (c) stops the descent
    payment at real contact and pays for holding it, (d) trains release from verified contact
    states, and (e) clamps infeasible commands so the arm cannot be dragged out of its range.
    """
    return [
        CurriculumSchedule("D1_lowering", 30000,
                           {"full": 0.25, "grasp_xy": 0.05, "grasp_lower": 0.50,
                            "grasp_release": 0.20}, learning_rate=2.0e-4, kl_coef=1.0,
                           note="lowering: stop at contact, hold it"),
        CurriculumSchedule("D2_release", 25000,
                           {"full": 0.30, "grasp_xy": 0.05, "grasp_lower": 0.25,
                            "grasp_release": 0.40}, learning_rate=2.0e-4, kl_coef=1.0,
                           note="release from verified contact states"),
        CurriculumSchedule("D3_mixed", 40000,
                           {"full": 0.55, "grasp_xy": 0.10, "grasp_lower": 0.20,
                            "grasp_release": 0.15}, learning_rate=1.0e-4, kl_coef=1.5,
                           note="mixed: the full task dominates, sub-skills are revision"),
        CurriculumSchedule("D4_correction", 25000,
                           {"full": 0.60, "grasp_xy": 0.10, "grasp_lower": 0.15,
                            "grasp_release": 0.15}, learning_rate=1.0e-4, kl_coef=2.0,
                           note="targeted correction with narrower gripper exploration"),
    ]


def m26e_schedule() -> List[CurriculumSchedule]:
    """M2.6E: M2.6D with the two measured regressions removed.

    Removed (both measured in results/z1_eval/m26d/):
      * the IK feasibility clamp, which changed EVERY inherited checkpoint's behaviour (the
        stage-3 baseline's final height error went 47 -> 287 mm and it started truncating at 600
        steps).  It is now an opt-in env flag, off by default.
      * the "keep the jaws open" collapse: with the opening reward plus a wide gripper
        exploration, the M2.6D policy grasped 0/30 evaluation episodes with the opening at 76 mm
        from step 1 and lost the object in 16 steps.  r4 now charges an explicit r_dropped
        penalty, the gripper exploration is narrowed to 1.2, and the KL anchor is stronger.

    Kept (both measured to help): the always-on XY potential, the bounded one-sided height hold,
    the stop-at-contact payment, and the release curriculum built from VERIFIED real contact
    states (96 % of those episodes end with the object resting on the pad at 8.7 mm z error).
    """
    return [
        CurriculumSchedule("E1_lowering", 25000,
                           {"full": 0.35, "grasp_xy": 0.10, "grasp_lower": 0.40,
                            "grasp_release": 0.15}, learning_rate=1.5e-4, kl_coef=2.0,
                           note="lowering with the dropped-object penalty active"),
        CurriculumSchedule("E2_release", 20000,
                           {"full": 0.40, "grasp_xy": 0.10, "grasp_lower": 0.25,
                            "grasp_release": 0.25}, learning_rate=1.5e-4, kl_coef=2.0,
                           note="release from verified contact, narrow gripper exploration"),
        CurriculumSchedule("E3_full_task", 35000,
                           {"full": 0.65, "grasp_xy": 0.10, "grasp_lower": 0.15,
                            "grasp_release": 0.10}, learning_rate=1.0e-4, kl_coef=2.5,
                           note="full task dominates"),
    ]


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="ppo_seq_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--stage3", default=str(RUNS / "ppo_curriculum_seed0"
                                            / "model_ppo_curriculum_seed0_stage3_best.zip"))
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--stages", default="")
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--reference-episodes", type=int, default=24)
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--resume-from", default=None,
                    help="warm start from an existing 46-D checkpoint instead of the initial one")
    ap.add_argument("--correction", action="store_true",
                    help="run only the fixed-budget S5 correction stage")
    ap.add_argument("--m26d", action="store_true", help="run the M2.6D four-stage schedule")
    ap.add_argument("--m26e", action="store_true", help="run the M2.6E three-stage schedule")
    ap.add_argument("--reward-version", default="r4-seq")
    ap.add_argument("--correction-steps", type=int, default=30720)
    ap.add_argument("--policy-class", default="stock", choices=("stock", "phase_gripper"))
    ap.add_argument("--gripper-std", type=float, default=0.0,
                    help="if >0, set the gripper action dimension's exploration std")
    args = ap.parse_args(argv)

    th.set_num_threads(int(args.torch_threads))
    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    init46 = out_dir / "init_policy_46.zip"
    if args.init_from:
        init46 = Path(args.init_from)
    elif not init46.exists():
        expand_policy_obs(Path(args.stage3), init46)

    def env_factory() -> Z1PickPlaceEnv:
        return Z1PickPlaceEnv(stage=4, domain_randomisation=True,
                              reward_version=str(args.reward_version), phase_conditioning=True)

    scheduler = CurriculumScheduler()
    env0 = env_factory()
    train_env = EpisodeStats(env0, scheduler, seed=int(args.seed))
    vec_env = DummyVecEnv([lambda: train_env])

    policy_cls = None
    if args.policy_class == "phase_gripper":
        from z1_ppo_seq import PhaseGripperPolicy
        policy_cls = PhaseGripperPolicy
        print("[policy] phase-conditioned gripper bias policy")

    if args.resume_from:
        source = Path(args.resume_from)
        print("[resume] %s" % source)
        if policy_cls is None:
            model = PPOSeq.load(str(source), env=vec_env, device="cpu",
                                custom_objects={"kl_coef": 0.0})
        else:
            # custom policy class: rebuild with the class and load the shared weights with
            # strict=False (only the zero-initialised phase bias may be missing).  Documented
            # consequence: the Adam moments start fresh in this path.
            model = _build_with_policy(policy_cls, source, vec_env)
            print("[resume] optimizer state NOT restored (custom policy class path)")
    elif policy_cls is None:
        model = PPOSeq.load(str(init46), env=vec_env, device="cpu",
                            custom_objects={"kl_coef": 0.0})
    else:
        model = _build_with_policy(policy_cls, init46, vec_env)
    if args.gripper_std and args.gripper_std > 0.0:
        if not hasattr(model.policy, "set_gripper_exploration"):
            raise RuntimeError("--gripper-std needs the phase_gripper policy")
        model.policy.set_gripper_exploration(float(args.gripper_std))
        print("[policy] gripper exploration std set to %.2f" % args.gripper_std)
    old_n_steps = int(model.n_steps)
    model.n_steps = int(args.n_steps)
    model.batch_size = int(args.batch_size)
    model.n_epochs = int(args.n_epochs)
    model.gamma = float(args.gamma)
    if int(args.n_steps) != old_n_steps:
        # the rollout buffer is allocated with the algorithm's n_steps, so changing n_steps
        # (e.g. to trade env steps for more gradient updates at the same budget) requires a
        # matching buffer - otherwise every update raises "assert self.full"
        from stable_baselines3.common.buffers import RolloutBuffer
        model.rollout_buffer = RolloutBuffer(
            int(args.n_steps), model.observation_space, model.action_space, device=model.device,
            gae_lambda=model.gae_lambda, gamma=model.gamma, n_envs=model.n_envs)
        print("[config] rollout buffer rebuilt for n_steps=%d (%d updates per 1000 env steps)"
              % (int(args.n_steps), int(1000 * model.n_epochs
                                        * max(1, int(args.n_steps) // int(args.batch_size))
                                        / int(args.n_steps))))
    print("[init] loaded %s  num_timesteps=%d  obs=%s"
          % (init46.name, model.num_timesteps, model.observation_space.shape))

    stage3 = PPOSeq.load(str(args.stage3), device="cpu", custom_objects={"kl_coef": 0.0})
    # the reference policy was trained on the 42-D observation, so its trajectories are
    # collected in the 42-D env and lifted to 46-D with the measured phase one-hot
    env42 = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r1")
    bank = collect_reference_bank(stage3, env42, episodes=int(args.reference_episodes),
                                  seed_base=77000)
    env42.close()
    np.savez_compressed(out_dir / "reference_bank.npz", **bank)
    print("[bank] %d transport observations from %d stage-3 episodes"
          % (len(bank["obs46"]), args.reference_episodes))

    if args.m26e:
        schedules = m26e_schedule()
    elif args.m26d:
        schedules = m26d_schedule()
    elif args.correction:
        schedules = [correction_schedule(int(args.correction_steps))]
    else:
        schedules = default_schedule()
    if args.stages:
        wanted = {s.strip() for s in args.stages.split(",") if s.strip()}
        schedules = [s for s in schedules if s.stage in wanted]
    if args.steps_scale != 1.0 and not args.correction:
        for s in schedules:
            s.steps = max(int(args.n_steps),
                          int(round(s.steps * float(args.steps_scale) / float(args.n_steps)))
                          * int(args.n_steps))

    all_updates: List[Dict[str, Any]] = []
    all_episodes: List[Dict[str, Any]] = []
    stage_summary: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    best: Dict[str, Any] = {"score": None, "path": None}

    for sch in schedules:
        scheduler.stage = sch.stage
        scheduler.set_weights(sch.weights)
        model.learning_rate = float(sch.learning_rate)
        model.ent_coef = float(sch.ent_coef)
        model.set_kl_reference(bank["obs46"], bank["mean"], bank["std"], coef=float(sch.kl_coef))
        cb = TrainingLogCallback(train_env, out_dir, sch.stage, sch.kl_coef)
        steps0 = int(model.num_timesteps)
        n_updates_target = max(1, int(sch.steps) // int(args.n_steps))
        print("[%s] %d steps (%d updates), weights=%s lr=%.1e kl=%.2f"
              % (sch.stage, n_updates_target * int(args.n_steps), n_updates_target,
                 sch.normalised(), sch.learning_rate, sch.kl_coef))
        for upd in range(n_updates_target):
            model.learn(total_timesteps=int(args.n_steps), callback=cb,
                        reset_num_timesteps=False)
            cb.record_update(model)
            if (upd + 1) % int(args.eval_every) == 0 or upd == n_updates_target - 1:
                ev = evaluate(model, env_factory, "full", int(args.eval_episodes),
                              seed_base=910000 + 1000 * len(stage_summary),
                              domain_randomisation=True)
                ev_sum = {k: v for k, v in ev.items() if k != "rows"}
                ev_sum.update({"stage": sch.stage, "env_steps": int(model.num_timesteps),
                               "update_in_stage": upd + 1})
                stage_summary.append(ev_sum)
                score = (ev["successes"], -ev["final_goal_mm_mean"], -ev["z_error_mm_mean"])
                ckpt = out_dir / ("model_%s_%s_u%03d.zip" % (args.tag, sch.stage, upd + 1))
                model.save(str(ckpt))
                candidates.append({"path": str(ckpt), "stage": sch.stage,
                                   "env_steps": int(model.num_timesteps),
                                   "score": list(score), "successes": ev["successes"],
                                   "episodes": ev["episodes"],
                                   "release_rate": ev["release_rate"],
                                   "on_pad_rate": ev["on_pad_rate"],
                                   "final_goal_mm_mean": ev["final_goal_mm_mean"],
                                   "z_error_mm_mean": ev["z_error_mm_mean"]})
                if best["score"] is None or tuple(score) > tuple(best["score"]):
                    best = {"score": list(score), "path": str(ckpt)}
                    model.save(str(out_dir / ("model_%s_best.zip" % args.tag)))
                print("    upd %3d steps %6d eval %d/%d rel %.0f%% pad %.0f%% xy %.1f mm"
                      % (upd + 1, model.num_timesteps, ev["successes"], ev["episodes"],
                         100.0 * ev["release_rate"], 100.0 * ev["on_pad_rate"],
                         ev["final_goal_mm_mean"]))
        model.save(str(out_dir / ("model_%s_%s_final.zip" % (args.tag, sch.stage))))
        all_updates.extend(cb.update_rows)
        all_episodes.extend(cb.episode_rows)
        print("[%s] done: %d env steps in stage, %d episodes logged"
              % (sch.stage, int(model.num_timesteps) - steps0, len(cb.episode_rows)))
        write_csv(out_dir / "train_updates.csv", all_updates)
        write_csv(out_dir / "train_episodes.csv", all_episodes)

    model.save(str(out_dir / ("model_%s_final.zip" % args.tag)))
    write_csv(out_dir / "train_updates.csv", all_updates)
    write_csv(out_dir / "train_episodes.csv", all_episodes)
    write_csv(out_dir / "eval_during_training.csv", stage_summary)
    manifest = {
        "tag": args.tag, "seed": int(args.seed),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "init_policy_46": str(init46), "init_policy_46_sha256": _sha256(init46),
        "stage3_reference": str(args.stage3),
        "stage3_reference_sha256": _sha256(Path(args.stage3)),
        "reward_version": "r3-seq",
        "observation_dim": int(OBS_DIM_SEQ), "action_dim": int(ACTION_DIM),
        "phase_conditioning": True,
        "curriculum": [{"stage": s.stage, "steps": s.steps, "weights": s.normalised(),
                        "learning_rate": s.learning_rate, "kl_coef": s.kl_coef,
                        "note": s.note} for s in schedules],
        "ppo": {"n_steps": args.n_steps, "batch_size": args.batch_size,
                "n_epochs": args.n_epochs, "gamma": args.gamma, "device": "cpu"},
        "reference_bank": {"n": int(len(bank["obs46"])),
                           "episodes": int(args.reference_episodes),
                           "stage3_sha256": _sha256(Path(args.stage3))},
        "env_steps_total": int(model.num_timesteps),
        "wall_seconds": time.time() - t_start,
        "best": best, "candidates": candidates,
    }
    (out_dir / "train_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("[done] total env steps %d, wall %.1f s, best %s"
          % (model.num_timesteps, time.time() - t_start, best["path"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
