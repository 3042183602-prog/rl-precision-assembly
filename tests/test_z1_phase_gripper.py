"""Tests for the phase-conditioned gripper bias policy.

The tests load the real 46-D transfer checkpoint, copy its weights into a
PhaseGripperPolicy, and verify that the phase bias affects only the gripper mean through
the trailing one-hot phase block.  All artifacts are temporary; the repository results tree
is only read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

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
NET_ARCH = [256, 256]


def _make_phase_model(phase_bias_init: float = 0.0) -> PPOSeq:
    """Build a PPOSeq whose policy is PhaseGripperPolicy on 46-D observations."""
    model = PPOSeq(
        policy=PhaseGripperPolicy,
        env=None,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        policy_kwargs={
            "net_arch": NET_ARCH,
            "phase_dim": PHASE_DIM,
            "gripper_action_index": GRIPPER_DIM,
            "phase_bias_init": phase_bias_init,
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
    """Copy every shared parameter from the 46-D checkpoint into the phase policy."""
    source_sd = source.policy.state_dict()
    target_sd = model.policy.state_dict()
    assert set(source_sd).issubset(target_sd), set(source_sd) - set(target_sd)
    # M2.6F adds the zero-initialised position bias; it is the only other new parameter
    assert set(target_sd) - set(source_sd) == {"phase_bias", "position_bias"}
    for name, value in source_sd.items():
        target_sd[name].copy_(value.detach().cpu())
    model.policy.load_state_dict(target_sd, strict=True)
    assert th.count_nonzero(model.policy.phase_bias).item() == 0


def _phase_obs(
    rng: np.random.Generator, n: int, phase: int | None = None
) -> np.ndarray:
    """Return n random 46-D observations with a one-hot phase block in the last four entries."""
    obs = rng.normal(size=(n, OBS_DIM_SEQ)).astype(np.float32)
    obs[:, -PHASE_DIM:] = 0.0
    phases = rng.integers(0, PHASE_DIM, size=n) if phase is None else np.full(n, phase)
    obs[np.arange(n), OBS_DIM_SEQ - PHASE_DIM + phases] = 1.0
    return obs


def _mean(model: PPOSeq, obs: np.ndarray) -> np.ndarray:
    model.policy.set_training_mode(False)
    with th.no_grad():
        tensor = th.as_tensor(np.asarray(obs, dtype=np.float32), dtype=th.float32)
        mean = model.policy.get_distribution(tensor).distribution.mean
    return mean.cpu().numpy().astype(np.float64)


@pytest.fixture(scope="module")
def inherited_model() -> PPOSeq:
    return PPOSeq.load(INIT_ZIP, device="cpu")


@pytest.fixture()
def phase_model(inherited_model: PPOSeq) -> PPOSeq:
    model = _make_phase_model(phase_bias_init=0.0)
    _copy_inherited_weights(model, inherited_model)
    return model


def test_zero_bias_is_bit_identical_to_inherited_policy(
    inherited_model: PPOSeq, phase_model: PPOSeq
) -> None:
    """Deterministic actions and action means match the loaded 46-D PPOSeq checkpoint."""
    rng = np.random.default_rng(20240601)
    obs = _phase_obs(rng, 200, phase=None)

    inherited_model.policy.set_training_mode(False)
    phase_model.policy.set_training_mode(False)
    with th.no_grad():
        tensor = th.as_tensor(obs, dtype=th.float32)
        inherited_mean = inherited_model.policy.get_distribution(tensor).distribution.mean
        phase_mean = phase_model.policy.get_distribution(tensor).distribution.mean
        mean_diff = float((phase_mean - inherited_mean).abs().max().item())

        inherited_actions = inherited_model.policy.predict(obs, deterministic=True)[0]
        phase_actions = phase_model.policy.predict(obs, deterministic=True)[0]
        action_diff = float(np.max(np.abs(inherited_actions - phase_actions)))

    assert mean_diff < 1.0e-6, mean_diff
    assert action_diff < 1.0e-6, action_diff


def test_bias_only_moves_gripper_and_only_through_phase_block(
    phase_model: PPOSeq,
) -> None:
    """A +3 phase-3 bias shifts only action dim 6, and only for phase-3 observations."""
    rng = np.random.default_rng(11)
    obs3 = _phase_obs(rng, 1, phase=3)
    obs0 = obs3.copy()
    obs0[:, -PHASE_DIM:] = 0.0
    obs0[:, OBS_DIM_SEQ - PHASE_DIM] = 1.0

    base3 = _mean(phase_model, obs3)
    base0 = _mean(phase_model, obs0)
    with th.no_grad():
        phase_model.policy.phase_bias.copy_(th.tensor([0.0, 0.0, 0.0, 3.0]))
    biased3 = _mean(phase_model, obs3)
    biased0 = _mean(phase_model, obs0)

    diff3 = biased3 - base3
    assert diff3[0, GRIPPER_DIM] == pytest.approx(3.0, abs=1.0e-6)
    assert np.max(np.abs(diff3[0, :GRIPPER_DIM])) < 1.0e-9
    assert np.max(np.abs(biased0 - base0)) < 1.0e-9


def test_forward_evaluate_actions_and_distribution_agree(phase_model: PPOSeq) -> None:
    """All three paths see the same biased mean and the same log probability."""
    rng = np.random.default_rng(12)
    obs = _phase_obs(rng, 64, phase=None)
    tensor = th.as_tensor(obs, dtype=th.float32)
    with th.no_grad():
        phase_model.policy.phase_bias.copy_(th.tensor([0.1, -0.2, 0.3, 3.0]))

    phase_model.policy.set_training_mode(False)
    with th.no_grad():
        actions, values, log_prob = phase_model.policy.forward(tensor, deterministic=False)
        values_eval, log_prob_eval, entropy = phase_model.policy.evaluate_actions(
            tensor, actions
        )
        phase_distribution = phase_model.policy.get_distribution(tensor)
        biased_mean = phase_distribution.distribution.mean.detach().clone()
        log_prob_dist = phase_distribution.log_prob(actions)

        bias_before = phase_model.policy.phase_bias.detach().clone()
        phase_model.policy.phase_bias.zero_()
        base_mean = phase_model.policy.get_distribution(tensor).distribution.mean.detach().clone()
        phase_model.policy.phase_bias.copy_(bias_before)

    assert float((log_prob - log_prob_eval).abs().max().item()) < 1.0e-6
    assert float((log_prob - log_prob_dist).abs().max().item()) < 1.0e-6
    assert float((values - values_eval).abs().max().item()) < 1.0e-6
    assert entropy is not None
    bias = th.tensor([0.1, -0.2, 0.3, 3.0], dtype=tensor.dtype)
    expected = base_mean[:, GRIPPER_DIM] + tensor[:, -PHASE_DIM:] @ bias
    assert float((biased_mean[:, GRIPPER_DIM] - expected).abs().max().item()) < 1.0e-6
    assert float(
        (biased_mean[:, :GRIPPER_DIM] - base_mean[:, :GRIPPER_DIM]).abs().max().item()
    ) < 1.0e-9


def test_gripper_exploration_only_changes_gripper_log_std(phase_model: PPOSeq) -> None:
    """A 2.5 std makes opening reachable while preserving the other six log-std entries."""
    bank = np.load(REFERENCE_BANK)
    rng = np.random.default_rng(13)
    chosen = rng.choice(int(bank["obs46"].shape[0]), size=200, replace=False)
    obs = np.asarray(bank["obs46"][chosen], dtype=np.float32).copy()
    obs[:, -PHASE_DIM:] = 0.0
    obs[:, OBS_DIM_SEQ - 1] = 1.0

    mean_before = _mean(phase_model, obs)[:, GRIPPER_DIM]
    assert -3.3 < float(mean_before.mean()) < -2.6, float(mean_before.mean())
    log_std_before = phase_model.policy.log_std.detach().clone()

    phase_model.policy.set_gripper_exploration(2.5)
    assert float(th.exp(phase_model.policy.log_std[GRIPPER_DIM]).item()) == pytest.approx(
        2.5, abs=1.0e-7
    )
    other = [index for index in range(log_std_before.numel()) if index != GRIPPER_DIM]
    assert th.equal(log_std_before[other], phase_model.policy.log_std[other])

    th.manual_seed(17)
    samples = th.as_tensor(np.repeat(mean_before, 10)) + 2.5 * th.randn(2000)
    probability_open = float((samples > 0.0).float().mean().item())
    assert probability_open > 0.10, probability_open


def test_save_load_preserves_bias_and_predictions(
    phase_model: PPOSeq, tmp_path: Path
) -> None:
    """PPOSeq.load restores the extra nn.Parameters and the exact policy output."""
    rng = np.random.default_rng(14)
    obs = _phase_obs(rng, 25, phase=3)
    with th.no_grad():
        phase_model.policy.phase_bias.copy_(th.tensor([0.1, -0.2, 0.3, 3.0]))
    phase_model.policy.set_gripper_exploration(2.5)
    with th.no_grad():
        predictions = phase_model.policy.predict(obs, deterministic=True)[0]

    path = tmp_path / "phase_gripper.zip"
    phase_model.save(path)
    loaded = PPOSeq.load(
        path, device="cpu", custom_objects={"policy_class": PhaseGripperPolicy}
    )

    assert isinstance(loaded.policy, PhaseGripperPolicy)
    assert th.equal(loaded.policy.phase_bias, phase_model.policy.phase_bias)
    assert th.equal(loaded.policy.log_std, phase_model.policy.log_std)
    assert loaded.policy.gripper_phase_bias() == pytest.approx(
        phase_model.policy.gripper_phase_bias()
    )
    with th.no_grad():
        loaded_predictions = loaded.policy.predict(obs, deterministic=True)[0]
    assert np.array_equal(predictions, loaded_predictions)


class _TinyPhaseEnv(gym.Env):
    """Minimal 46-D observation / 7-D action environment for the KL training smoke test."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM_SEQ,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(GRIPPER_DIM + 1,), dtype=np.float32
        )
        self._rng = np.random.default_rng(7)
        self._steps = 0

    def _obs(self) -> np.ndarray:
        obs = self._rng.normal(size=(OBS_DIM_SEQ,)).astype(np.float32)
        obs[-PHASE_DIM:] = 0.0
        obs[OBS_DIM_SEQ - PHASE_DIM + int(self._rng.integers(0, PHASE_DIM))] = 1.0
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        self._steps += 1
        return (
            self._obs(),
            float(self._rng.normal(0.0, 0.5)),
            False,
            self._steps >= 1000,
            {},
        )


def test_kl_training_path_runs_with_phase_policy() -> None:
    """Two PPOSeq updates with a live KL bank run through evaluate_actions without error."""
    venv = DummyVecEnv([lambda: _TinyPhaseEnv()])
    model = PPOSeq(
        policy=PhaseGripperPolicy,
        env=venv,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        kl_coef=0.25,
        policy_kwargs={
            "net_arch": [32, 32],
            "phase_dim": PHASE_DIM,
            "gripper_action_index": GRIPPER_DIM,
        },
        seed=0,
        device="cpu",
        verbose=0,
    )
    rng = np.random.default_rng(15)
    bank_obs = _phase_obs(rng, 96, phase=3)
    with th.no_grad():
        dist = model.policy.get_distribution(th.as_tensor(bank_obs)).distribution
        ref_mean = dist.mean.cpu().numpy()
        ref_std = dist.stddev.cpu().numpy()
    model.set_kl_reference(bank_obs, ref_mean, ref_std, coef=0.25)

    model.learn(total_timesteps=128)
    venv.close()

    assert len(model.kl_ref_history) >= 2
    assert all(np.isfinite(value) for value in model.kl_ref_history)
    assert np.isfinite(model.last_kl_ref)
    assert model.last_kl_ref >= 0.0
    assert "train/kl_ref" in model.logger.name_to_value
