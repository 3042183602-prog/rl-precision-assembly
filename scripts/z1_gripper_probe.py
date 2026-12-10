#!/usr/bin/env python
"""End-to-end probe of the phase-conditioned gripper exploration problem.

Loads the real 46-D transfer checkpoint into a PhaseGripperPolicy, then measures the
probability of sampling an open gripper command under three conditions:

  1. the inherited checkpoint mean and log_std,
  2. after widening only the gripper standard deviation to 2.5,
  3. after also adding the phase-3 bias [0, 0, 0, 3].

The observations are 200 random rows from the measured reference bank with their trailing
phase block forced to the release phase (phase 3).  No environment rollout and no training
is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch as th
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from z1_ppo_seq import (  # noqa: E402
    GRIPPER_DIM,
    OBS_DIM_SEQ,
    PHASE_DIM,
    PhaseGripperPolicy,
    PPOSeq,
)

INIT_ZIP = ROOT / "results" / "z1_runs" / "ppo_seq_seed0" / "init_policy_46.zip"
REFERENCE_BANK = ROOT / "results" / "z1_runs" / "ppo_seq_seed0" / "reference_bank.npz"
OUT_JSON = ROOT / "results" / "z1_runs" / "ppo_seq_seed0" / "gripper_exploration_probe.json"
N_OBS = 200
N_SAMPLES = 2000
SEED = 20240601
EXPLORATION_STD = 2.5
PHASE_BIAS = (0.0, 0.0, 0.0, 3.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_phase_model() -> PPOSeq:
    model = PPOSeq(
        policy=PhaseGripperPolicy,
        env=None,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        policy_kwargs={
            "net_arch": [256, 256],
            "phase_dim": PHASE_DIM,
            "gripper_action_index": GRIPPER_DIM,
            "phase_bias_init": 0.0,
        },
        seed=0,
        device="cpu",
        verbose=0,
        _init_setup_model=False,
    )
    model.observation_space = spaces.Box(
        low=-np.inf, high=np.inf, shape=(OBS_DIM_SEQ,), dtype=np.float32
    )
    model.action_space = spaces.Box(
        low=-1.0, high=1.0, shape=(GRIPPER_DIM + 1,), dtype=np.float32
    )
    model.n_envs = 1
    model._setup_model()
    return model


def _copy_inherited_weights(model: PPOSeq, source: PPOSeq) -> None:
    source_state = source.policy.state_dict()
    target_state = model.policy.state_dict()
    for name, value in source_state.items():
        target_state[name].copy_(value.detach().cpu())
    model.policy.load_state_dict(target_state, strict=True)


def _gripper_stats(policy: PhaseGripperPolicy, obs: th.Tensor) -> Dict[str, float]:
    with th.no_grad():
        distribution = policy.get_distribution(obs).distribution
        mean = distribution.mean[:, GRIPPER_DIM].detach().cpu()
    return {
        "gripper_mean_of_means": float(mean.mean().item()),
        "gripper_mean_min": float(mean.min().item()),
        "gripper_mean_max": float(mean.max().item()),
        "gripper_std": float(th.exp(policy.log_std[GRIPPER_DIM]).item()),
        "gripper_log_std": float(policy.log_std[GRIPPER_DIM].item()),
    }


def _probabilities(mean: th.Tensor, std: float, indices: th.Tensor, noise: th.Tensor) -> Dict[str, float]:
    samples = mean[indices] + std * noise
    return {
        "p_gripper_gt_0": float((samples > 0.0).float().mean().item()),
        "p_gripper_gt_0p5": float((samples > 0.5).float().mean().item()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)

    source = PPOSeq.load(INIT_ZIP, device="cpu")
    model = _make_phase_model()
    _copy_inherited_weights(model, source)
    policy = model.policy
    assert isinstance(policy, PhaseGripperPolicy)
    assert th.count_nonzero(policy.phase_bias).item() == 0

    bank = np.load(REFERENCE_BANK)
    rng = np.random.default_rng(SEED)
    indices = rng.choice(int(bank["obs46"].shape[0]), size=N_OBS, replace=False)
    obs_np = np.asarray(bank["obs46"][indices], dtype=np.float32).copy()
    obs_np[:, -PHASE_DIM:] = 0.0
    obs_np[:, OBS_DIM_SEQ - 1] = 1.0
    obs = th.as_tensor(obs_np, dtype=th.float32)

    generator = th.Generator().manual_seed(SEED)
    sample_indices = th.randint(0, N_OBS, (N_SAMPLES,), generator=generator)
    noise = th.randn(N_SAMPLES, generator=generator)

    with th.no_grad():
        inherited_dist = policy.get_distribution(obs).distribution
        inherited_mean = inherited_dist.mean[:, GRIPPER_DIM].detach().cpu()
    inherited = _gripper_stats(policy, obs)
    inherited.update(_probabilities(inherited_mean, inherited["gripper_std"], sample_indices, noise))

    policy.set_gripper_exploration(EXPLORATION_STD)
    with th.no_grad():
        explored_dist = policy.get_distribution(obs).distribution
        explored_mean = explored_dist.mean[:, GRIPPER_DIM].detach().cpu()
    explored = _gripper_stats(policy, obs)
    explored.update(_probabilities(explored_mean, explored["gripper_std"], sample_indices, noise))

    with th.no_grad():
        policy.phase_bias.copy_(th.tensor(PHASE_BIAS, dtype=th.float32))
        biased_dist = policy.get_distribution(obs).distribution
        biased_mean = biased_dist.mean[:, GRIPPER_DIM].detach().cpu()
    biased = _gripper_stats(policy, obs)
    biased.update(_probabilities(biased_mean, biased["gripper_std"], sample_indices, noise))
    biased["phase_bias"] = [float(value) for value in PHASE_BIAS]

    report: Dict[str, Any] = {
        "checkpoint": str(INIT_ZIP.resolve()),
        "checkpoint_sha256": _sha256(INIT_ZIP),
        "policy_class": type(policy).__name__,
        "n_observations": N_OBS,
        "n_samples": N_SAMPLES,
        "seed": SEED,
        "observation_source": (
            "200 random rows from reference_bank.npz with the trailing phase block "
            "forced to the phase-3 one-hot vector"
        ),
        "inherited": inherited,
        "exploration_2p5": explored,
        "exploration_2p5_phase_bias_3": biased,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    rows = [
        ("inherited mean/log_std", inherited),
        ("set_gripper_exploration(2.5)", explored),
        ("exploration + phase_bias [0,0,0,3]", biased),
    ]
    print(f"{'scenario':<38} {'mean(a6)':>10} {'std(a6)':>9} {'P(a6>0)':>9} {'P(a6>0.5)':>11}")
    for label, row in rows:
        print(
            f"{label:<38} {row['gripper_mean_of_means']:>10.4f} "
            f"{row['gripper_std']:>9.4f} {row['p_gripper_gt_0']:>9.4f} "
            f"{row['p_gripper_gt_0p5']:>11.4f}"
        )
    print(f"json: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
