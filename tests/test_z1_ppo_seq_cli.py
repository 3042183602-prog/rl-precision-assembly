"""Tests for the 46-D sequence expansion and PPOSeq reference-KL machinery.

The stage-3 checkpoint is real, so these tests also enforce the transfer guarantee: the
expanded policy must be numerically identical to the original on the first 42 inputs.  Every
artifact is written under pytest's temporary directories; the repository results/ tree is only read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from z1_ppo_seq import (  # noqa: E402
    OBS_DIM_BASE,
    OBS_DIM_SEQ,
    POLICY_FIRST_WEIGHT,
    PPOSeq,
    VALUE_FIRST_WEIGHT,
    analytic_kl,
    expand_policy_obs,
)

SRC_ZIP = (
    ROOT / "results" / "z1_runs" / "ppo_curriculum_seed0"
    / "model_ppo_curriculum_seed0_stage3_best.zip"
)
FIRST_WEIGHTS = (POLICY_FIRST_WEIGHT, VALUE_FIRST_WEIGHT)


def _stats(model, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = th.as_tensor(np.asarray(obs, dtype=np.float32), dtype=th.float32)
    model.policy.set_training_mode(False)
    with th.no_grad():
        distribution = model.policy.get_distribution(tensor).distribution
        mean = distribution.mean.cpu().numpy().astype(np.float64)
        std = distribution.stddev.cpu().numpy().astype(np.float64)
    return mean, std


@pytest.fixture(scope="module")
def source_model():
    return PPO.load(SRC_ZIP, device="cpu")


@pytest.fixture(scope="module")
def expanded_artifact(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("z1_ppo_seq")
    dst = out_dir / "init_policy_46.zip"
    report = expand_policy_obs(SRC_ZIP, dst)
    return dst, report


def test_expansion_equivalence_and_parameters(source_model, expanded_artifact):
    """42 -> 46 is exact on the original inputs and bitwise on every unaffected parameter."""
    dst, report = expanded_artifact
    model = PPOSeq.load(dst, device="cpu")
    assert model.observation_space.shape == (OBS_DIM_SEQ,)
    assert model.action_space.shape == (7,)
    assert type(model.policy.action_dist).__name__ == "DiagGaussianDistribution"
    assert model.policy.squash_output is False
    assert report["zero_columns_verified"] is True
    assert report["n_params_copied"] == len(source_model.policy.state_dict())

    rng = np.random.default_rng(12345)
    obs_old = rng.normal(size=(200, OBS_DIM_BASE)).astype(np.float32)
    mean_old, std_old = _stats(source_model, obs_old)
    max_mean_diff = 0.0
    max_logstd_diff = 0.0
    for phase_index in range(OBS_DIM_SEQ - OBS_DIM_BASE):
        phase = np.zeros(OBS_DIM_SEQ - OBS_DIM_BASE, dtype=np.float32)
        phase[phase_index] = 1.0
        block = np.repeat(phase.reshape(1, -1), obs_old.shape[0], axis=0)
        obs_new = np.concatenate([obs_old, block], axis=1)
        mean_new, std_new = _stats(model, obs_new)
        max_mean_diff = max(max_mean_diff, float(np.max(np.abs(mean_new - mean_old))))
        max_logstd_diff = max(
            max_logstd_diff, float(np.max(np.abs(np.log(std_new) - np.log(std_old))))
        )

    assert max_mean_diff < 1.0e-6, max_mean_diff
    assert max_logstd_diff < 1.0e-9, max_logstd_diff

    src_sd = source_model.policy.state_dict()
    dst_sd = model.policy.state_dict()
    assert set(src_sd) == set(dst_sd)
    for name in src_sd:
        if name in FIRST_WEIGHTS:
            assert tuple(src_sd[name].shape) == (256, OBS_DIM_BASE)
            assert tuple(dst_sd[name].shape) == (256, OBS_DIM_SEQ)
            assert th.count_nonzero(dst_sd[name][:, OBS_DIM_BASE:]).item() == 0
            assert th.equal(dst_sd[name][:, :OBS_DIM_BASE], src_sd[name])
        else:
            assert th.equal(dst_sd[name], src_sd[name]), name
    assert th.count_nonzero(dst_sd["log_std"] - src_sd["log_std"]).item() == 0


def test_phase_invariance(expanded_artifact):
    """All four one-hot phase vectors give exactly the same deterministic action mean."""
    dst, _ = expanded_artifact
    model = PPOSeq.load(dst, device="cpu")
    rng = np.random.default_rng(99)
    obs_old = rng.normal(size=(1, OBS_DIM_BASE)).astype(np.float32)
    means = []
    for phase_index in range(OBS_DIM_SEQ - OBS_DIM_BASE):
        phase = np.zeros(OBS_DIM_SEQ - OBS_DIM_BASE, dtype=np.float32)
        phase[phase_index] = 1.0
        obs_new = np.concatenate([obs_old, phase.reshape(1, -1)], axis=1)
        mean, _ = _stats(model, obs_new)
        means.append(mean)
    for value in means[1:]:
        assert np.array_equal(value, means[0])


def test_reference_kl_matches_closed_form(expanded_artifact):
    """KL to the current policy is zero; a +0.5 mean offset has the analytic value."""
    dst, _ = expanded_artifact
    model = PPOSeq.load(dst, device="cpu")
    rng = np.random.default_rng(2024)
    obs46 = rng.normal(size=(64, OBS_DIM_SEQ)).astype(np.float32)
    ref_mean, ref_std = _stats(model, obs46)

    model.set_kl_reference(obs46, ref_mean, ref_std, coef=0.1)
    assert model.kl_coef == pytest.approx(0.1)
    assert model.reference_kl(obs46) < 1.0e-8

    mu = th.as_tensor(ref_mean, dtype=th.float32)
    sd = th.as_tensor(ref_std, dtype=th.float32)
    mu_offset = mu.clone()
    mu_offset[:, 0] += 0.5
    kl_rows = analytic_kl(mu, sd, mu_offset, sd).numpy()
    expected_rows = 0.5 * (0.25 / np.square(ref_std[:, 0]))
    np.testing.assert_allclose(kl_rows, expected_rows, rtol=0.0, atol=1.0e-6)
    expected_mean = float(np.mean(expected_rows))
    assert model.reference_kl(obs46, ref_mean + np.array([0.5] + [0.0] * 6, dtype=np.float32),
                              ref_std) == pytest.approx(expected_mean, abs=1.0e-6)


class _TinyEnv(gym.Env):
    """Minimal 46-D observation / 7-D action environment for the training smoke test."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM_SEQ,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        self._rng = np.random.default_rng(7)
        self._steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        return np.zeros(OBS_DIM_SEQ, dtype=np.float32), {}

    def step(self, action):
        self._steps += 1
        obs = self._rng.normal(0.0, 0.1, size=OBS_DIM_SEQ).astype(np.float32)
        reward = float(self._rng.normal(0.0, 0.5))
        terminated = False
        truncated = self._steps >= 1000
        return obs, reward, terminated, truncated, {}


def test_training_with_kl_reference_runs():
    """Two PPO updates with a live KL bank stay finite and record the KL history."""
    venv = DummyVecEnv([lambda: _TinyEnv()])
    model = PPOSeq(
        "MlpPolicy",
        venv,
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        kl_coef=0.25,
        policy_kwargs={"net_arch": [32, 32]},
        seed=0,
        device="cpu",
        verbose=0,
    )
    rng = np.random.default_rng(8)
    bank_obs = rng.normal(size=(96, OBS_DIM_SEQ)).astype(np.float32)
    ref_mean, ref_std = _stats(model, bank_obs)
    model.set_kl_reference(bank_obs, ref_mean, ref_std, coef=0.25)
    model.learn(total_timesteps=128)
    venv.close()

    assert len(model.kl_ref_history) >= 2
    assert all(np.isfinite(value) for value in model.kl_ref_history)
    assert np.isfinite(model.last_kl_ref)
    assert model.last_kl_ref >= 0.0
    assert "train/kl_ref" in model.logger.name_to_value
    diagnostics = model.get_action_diagnostics(bank_obs[:5])
    assert diagnostics["mean"].shape == (5, 7)
    assert diagnostics["std"].shape == (5, 7)
    assert diagnostics["sampled_action"].shape == (5, 7)
    assert diagnostics["clipped_action"].shape == (5, 7)
    assert diagnostics["gripper_mean"].shape == (5,)
    assert diagnostics["gripper_std"].shape == (5,)
    assert diagnostics["gripper_log_std"].shape == (5,)
    assert np.all(np.isfinite(diagnostics["mean"]))
    assert np.all(diagnostics["gripper_std"] > 0.0)
    assert np.all((-1.0 <= diagnostics["clipped_action"]) & (diagnostics["clipped_action"] <= 1.0))


def test_zero_kl_matches_stock_ppo():
    """With kl_coef = 0 and no bank, PPOSeq must reproduce stock PPO parameter-for-parameter."""
    kwargs = dict(
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        policy_kwargs={"net_arch": [32, 32]},
        seed=3,
        device="cpu",
        verbose=0,
    )
    stock = PPO("MlpPolicy", DummyVecEnv([lambda: _TinyEnv()]), **kwargs)
    stock.learn(total_timesteps=128)
    ours = PPOSeq("MlpPolicy", DummyVecEnv([lambda: _TinyEnv()]), **kwargs)
    ours.learn(total_timesteps=128)

    stock_sd = stock.policy.state_dict()
    ours_sd = ours.policy.state_dict()
    assert set(stock_sd) == set(ours_sd)
    for name in stock_sd:
        assert th.equal(stock_sd[name], ours_sd[name]), name
    assert ours.kl_ref_history
    assert all(value == 0.0 for value in ours.kl_ref_history)


def test_save_load_round_trip(expanded_artifact, tmp_path):
    """A saved PPOSeq predicts identically after reload, and kl_coef survives the round trip."""
    dst, _ = expanded_artifact
    model = PPOSeq.load(dst, device="cpu")
    model.set_kl_coef(0.125)
    rng = np.random.default_rng(77)
    obs = rng.normal(size=(100, OBS_DIM_SEQ)).astype(np.float32)
    before, _ = model.predict(obs, deterministic=True)

    saved = tmp_path / "roundtrip.zip"
    model.save(saved)
    loaded = PPOSeq.load(saved, device="cpu")
    after, _ = loaded.predict(obs, deterministic=True)

    assert loaded.kl_coef == pytest.approx(0.125)
    assert np.array_equal(before, after)


def test_expanded_checkpoint_matches_original_stage3(expanded_artifact):
    """A freshly loaded 46-D checkpoint reproduces the original deterministic actions."""
    dst, report = expanded_artifact
    source = PPO.load(SRC_ZIP, device="cpu")
    expanded = PPOSeq.load(dst, device="cpu")
    rng = np.random.default_rng(4242)
    obs_old = rng.normal(size=(100, OBS_DIM_BASE)).astype(np.float32)
    phase = np.zeros(OBS_DIM_SEQ - OBS_DIM_BASE, dtype=np.float32)
    phase[0] = 1.0
    obs_new = np.concatenate(
        [obs_old, np.repeat(phase.reshape(1, -1), obs_old.shape[0], axis=0)], axis=1
    )
    action_old, _ = source.predict(obs_old, deterministic=True)
    action_new, _ = expanded.predict(obs_new, deterministic=True)
    np.testing.assert_allclose(action_new, action_old, rtol=0.0, atol=1.0e-6)
    assert report["action_distribution"] == "DiagGaussianDistribution"
    assert report["squash_output"] is False
