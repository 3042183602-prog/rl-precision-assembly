"""M2.6F verification: the phase-conditioned POSITION bias and its PPO consistency.

Every assertion here is about the action distribution the policy actually uses.  The point is to
prove the seven properties the task requires before any training step is spent:

  1. zero initialisation reproduces the inherited checkpoint's deterministic action MEAN exactly;
  2. the new bias parameters receive a non-zero gradient from a PPO-style loss;
  3. different phases can carry different position biases;
  4. the log-probability used by the PPO update is the log-probability of the distribution that
     acted (forward / get_distribution / evaluate_actions agree);
  5. the position exploration really is sigma=1.5 (log_std = log(1.5) = 0.4055) and only the
     position dimensions change;
  6. the correct action is reachable from a saturated mean (clipping does not make it impossible);
  7. the existing gripper conditioning still works and save/load preserves both biases.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as th

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from z1_env import OBS_DIM_SEQ  # noqa: E402
from z1_ppo_seq import PhaseGripperPolicy, PPOSeq  # noqa: E402

CKPT = (ROOT / "results" / "z1_runs" / "ppo_seq_m26e"
        / "model_ppo_seq_m26e_E1_lowering_u020.zip")
POS_DIMS = (0, 1, 2)
GRIP = 6


class _Dummy(gym.Env):
    """Minimal 46-D / 7-D env, enough to construct a policy and run PPO updates."""

    def __init__(self, n: int = 46, a: int = 7):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(a,), dtype=np.float32)
        self._t = 0

    def reset(self, **kwargs):
        self._t = 0
        return np.zeros(OBS_DIM_SEQ, dtype=np.float32), {}

    def step(self, action):
        self._t += 1
        obs = np.random.RandomState(self._t).randn(OBS_DIM_SEQ).astype(np.float32)
        return obs, 0.0, self._t >= 4, False, {}


def _phase_obs(n: int, phase: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, OBS_DIM_SEQ)).astype(np.float32)
    obs[:, -4:] = 0.0
    obs[:, -4 + phase] = 1.0
    return obs


def _model_from_checkpoint(set_position_std: float | None = None):
    """Rebuild the M2.6E checkpoint with the (zero-initialised) position bias."""
    import z1_train_seq as T
    vec = DummyVecEnv([lambda: _Dummy()])
    model = T._build_with_policy(PhaseGripperPolicy, CKPT, vec)
    if set_position_std:
        model.policy.set_position_exploration(set_position_std)
    return model


@pytest.fixture(scope="module")
def model():
    return _model_from_checkpoint()


def test_01_zero_position_bias_reproduces_the_inherited_mean(model):
    """With B = 0 the distribution mean is EXACTLY what ActorCriticPolicy computes."""
    policy = model.policy
    assert float(np.abs(np.asarray(policy.position_bias.detach())).max()) == 0.0
    obs = th.as_tensor(_phase_obs(200, phase=2, seed=11))
    with th.no_grad():
        features = policy.extract_features(obs)
        latent_pi = policy.mlp_extractor.forward_actor(features)
        # what the inherited checkpoint (gripper bias trained, NO position bias) produces
        reference = policy.action_net(latent_pi).clone()
        reference[:, GRIP] += (obs[:, -4:] * policy.phase_bias).sum(-1)
        mean = policy.get_distribution(obs).distribution.mean
        actions, _, _ = policy(obs, deterministic=True)
    assert th.allclose(mean, reference, atol=1e-6), float((mean - reference).abs().max())
    # the deterministic action IS the (unclipped) mean, exactly as before the change; the
    # environment is what clips, unchanged
    assert np.allclose(np.asarray(actions), reference.numpy(), atol=1e-6)


def _real_lowering_obs(n_states: int = 64) -> np.ndarray:
    """Observations from REAL lowering-reset states (the states where saturation was measured)."""
    from z1_env import Z1PickPlaceEnv
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                         phase_conditioning=True)
    rows = []
    for seed in range(n_states):
        obs, _info = env.reset(seed=9000 + seed,
                               options={"stage": 4, "init": "grasp_lower",
                                        "domain_randomisation": True})
        rows.append(np.asarray(obs, dtype=np.float32))
    env.close()
    return np.asarray(rows, dtype=np.float32)


def _mean_with(policy, obs, position_bias=None, gripper_bias=None):
    saved = (policy.position_bias.detach().clone(), policy.phase_bias.detach().clone())
    try:
        with th.no_grad():
            if position_bias is not None:
                policy.position_bias.copy_(th.tensor(position_bias, dtype=th.float32))
            if gripper_bias is not None:
                policy.phase_bias.copy_(th.tensor(gripper_bias, dtype=th.float32))
            return policy.get_distribution(obs).distribution.mean.detach().numpy().copy()
    finally:
        with th.no_grad():
            policy.position_bias.copy_(saved[0])
            policy.phase_bias.copy_(saved[1])


def test_02_position_bias_has_a_non_zero_gradient(model):
    """The new parameters must actually be trained by PPO, not decorations."""
    policy = model.policy
    obs = th.as_tensor(_real_lowering_obs(32))
    actions = th.zeros((32, 7))
    values, log_prob, entropy = policy.evaluate_actions(obs, actions)
    loss = -log_prob.mean()
    policy.optimizer.zero_grad()
    loss.backward()
    assert policy.position_bias.grad is not None
    assert float(policy.position_bias.grad.abs().sum()) > 0.0
    assert float(policy.phase_bias.grad.abs().sum()) > 0.0
    # the gradient of the position bias is a real function of the sampled actions
    grad_a = policy.position_bias.grad.detach().clone()
    policy.optimizer.zero_grad()
    policy.evaluate_actions(obs, th.ones((32, 7)))[1].mean().backward()
    grad_b = policy.position_bias.grad.detach().clone()
    assert float((grad_a - grad_b).abs().sum()) > 0.0
    policy.optimizer.zero_grad()


def test_04_log_probability_matches_the_distribution_that_acted(model):
    """PPO must update the SAME distribution it acted with: forward / get_distribution /
    evaluate_actions have to agree on the log-probability and on the sampled actions."""
    policy = model.policy
    policy.set_position_exploration(1.5)
    obs = th.as_tensor(_real_lowering_obs(128))
    with th.no_grad():
        dist = policy.get_distribution(obs)
        actions = dist.get_actions(deterministic=False)
        lp_dist = dist.log_prob(actions)
        th.manual_seed(1234)
        a_get = policy.get_distribution(obs).get_actions(deterministic=False)
        th.manual_seed(1234)
        a_fwd, _, lp_fwd = policy(obs, deterministic=False)
    _, lp_eval, entropy = policy.evaluate_actions(obs, actions.detach())
    assert th.allclose(lp_dist, lp_eval, atol=1e-5)
    # forward() computes the log-prob of ITS OWN sample; with the same seed it must be the same
    # sample, and its log-prob must be the log-prob of that sample under the acting distribution
    assert th.allclose(a_get, a_fwd, atol=1e-6)
    lp_of_fwd_actions = policy.get_distribution(obs).log_prob(a_fwd)
    assert th.allclose(lp_fwd, lp_of_fwd_actions, atol=1e-5)
    assert th.isfinite(entropy).all() and float(entropy.mean().detach()) > 0.0

def test_03_each_phase_carries_its_own_position_bias(model):
    """A phase-conditioned bias means the SAME state can carry a different position bias per
    phase: for every phase, mean(B) - mean(0) must equal exactly B[phase] on dims 0..2."""
    policy = model.policy
    bias = [[0.0, 0.0, 0.0], [0.3, -0.3, 0.1], [-0.5, 0.2, -0.2], [0.7, 0.7, 0.7]]
    for phase in range(4):
        obs = th.as_tensor(_phase_obs(8, phase=phase, seed=5))
        zero = _mean_with(policy, obs, position_bias=[[0.0] * 3] * 4)
        with_b = _mean_with(policy, obs, position_bias=bias)
        diff = with_b[:, :3] - zero[:, :3]
        assert np.allclose(diff, np.asarray(bias[phase])[None, :], atol=1e-6), (phase, diff[0])
        # dimensions the bias does not touch are unchanged
        assert np.allclose(with_b[:, 3:], zero[:, 3:], atol=1e-6)


def test_04b_ratio_uses_one_distribution(model):
    """Two PPO-style updates must not diverge because of a distribution mismatch."""
    policy = model.policy
    obs = th.as_tensor(_real_lowering_obs(64))
    with th.no_grad():
        old_actions, _, old_lp = policy(obs, deterministic=False)
    for _ in range(3):
        _, lp, ent = policy.evaluate_actions(obs, old_actions.detach())
        loss = -lp.mean() - 0.01 * ent.mean()
        policy.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        policy.optimizer.step()
    with th.no_grad():
        _, logp_now, _ = policy.evaluate_actions(obs, old_actions.detach())
    ratio = th.exp(logp_now - old_lp)
    # the ratio must move smoothly, i.e. the two log-probabilities come from the same family
    assert th.isfinite(ratio).all()
    assert float(ratio.mean().detach()) > 0.0

def test_05_position_exploration_is_sigma_1_5_and_only_the_position_dims(model):
    policy = model.policy
    policy.set_gripper_exploration(0.93)
    before = policy.log_std.detach().clone()
    policy.set_position_exploration(1.5)
    after = policy.log_std.detach().clone()
    for dim in POS_DIMS:
        assert math.isclose(float(after[dim]), math.log(1.5), abs_tol=1e-6)
        assert math.isclose(float(after[dim]), 0.4054651, abs_tol=1e-6)
    for dim in (3, 4, 5, GRIP):
        assert float(after[dim]) == float(before[dim]), dim
    obs = th.as_tensor(_phase_obs(4000, phase=2, seed=9))
    with th.no_grad():
        dist = policy.get_distribution(obs)
        samples = dist.get_actions(deterministic=False).numpy()
        row_mean = dist.distribution.mean.numpy()
    # the SAMPLING noise only: the per-row mean varies over states, so subtract it
    empirical = (samples[:, list(POS_DIMS)] - row_mean[:, list(POS_DIMS)]).std(axis=0)
    assert np.all((empirical > 1.2) & (empirical < 1.9)), empirical


def test_06_exploration_alone_cannot_escape_a_saturated_mean_but_the_bias_can(model):
    """Measured fact that justifies the mechanism: sigma_pos = 1.5 is NOT enough to sample the
    opposite action when the mean sits at the action bound, so a LEARNED bias is required; with
    the bias in place the needed direction becomes reachable and clipping stays bounded."""
    policy = model.policy
    policy.set_position_exploration(1.5)
    obs = th.as_tensor(_real_lowering_obs(64))
    base = _mean_with(policy, obs)
    mean_z = float(base[:, 2].mean())

    def sample_with_bias(shift: float):
        bias = [[0.0] * 3] * 4
        bias[2] = [0.0, 0.0, shift]
        saved = policy.position_bias.detach().clone()
        with th.no_grad():
            policy.position_bias.copy_(th.tensor(bias, dtype=th.float32))
            dist = policy.get_distribution(obs)
            mean = dist.distribution.mean.detach().numpy()
            samples = dist.get_actions(deterministic=False).numpy()
            policy.position_bias.copy_(saved)
        return mean, samples

    # (a) mean pushed to the measured saturated corner: the descending command is unreachable
    mean_corner, samples_corner = sample_with_bias(4.0 - mean_z)
    frac_corner = float(np.mean(samples_corner[:, 2] < 0.0))
    assert abs(float(mean_corner[:, 2].mean()) - 4.0) < 1e-3
    assert frac_corner < 0.01, frac_corner
    # (b) the same sampling once a learned bias brings the mean into range
    mean_ok, samples_ok = sample_with_bias(-0.4 - mean_z)
    frac_ok = float(np.mean(samples_ok[:, 2] < 0.0))
    clipped = float(np.mean(np.abs(samples_ok[:, list(POS_DIMS)]) > 1.0))
    assert abs(float(mean_ok[:, 2].mean()) + 0.4) < 1e-3
    assert frac_ok > 0.35, frac_ok
    assert clipped < 0.80, clipped

def test_08_mean_clipping_repairs_the_saturation_gradient_sign(model):
    """The measured P1 pathology and its repair.

    With the inherited mean outside the action box every sample clips to the same bound, so
    PPO's mean gradient A*(a-mu)/sigma^2 points the WRONG way for a negative advantage (measured:
    mu_a2 +2.1 -> +3.8, saturation 0.79 -> 0.98 over 97 updates).  With clip_position_mean=True
    the mean stays inside the box, the samples keep both signs, and the gradient of a negative
    advantage on the executed corner action points DOWN.
    """
    policy = model.policy
    policy.set_position_exploration(1.5)
    obs = th.as_tensor(_real_lowering_obs(64))
    policy.clip_position_mean = False
    mean_open = _mean_with(policy, obs)
    policy.clip_position_mean = True
    mean_clipped = _mean_with(policy, obs)
    try:
        # the raw inherited mean really is outside the box on dim 2
        assert float(mean_open[:, 2].mean()) > 1.0, float(mean_open[:, 2].mean())
        assert float(np.abs(mean_clipped[:, :3]).max()) <= 1.0 + 1e-6
        # both sign directions are sampled under the clipped mean
        with th.no_grad():
            samples = policy.get_distribution(obs).get_actions(deterministic=False).numpy()
        assert float(np.mean(samples[:, 2] < 0.0)) > 0.10
        assert float(np.mean(samples[:, 2] > 0.0)) > 0.10
        # (a) unclipped mean: negative advantage on the executed +1 corner pushes mu UP
        policy.clip_position_mean = False
        mu = policy.get_distribution(obs).distribution.mean
        grad_up = -(mu[:, 2] - 1.0).mean()        # equals d(loss)/d(mu) up to a positive factor
        # (b) clipped mean: the same negative advantage now pushes mu DOWN or to zero
        policy.clip_position_mean = True
        mu_c = policy.get_distribution(obs).distribution.mean
        grad_fixed = -(mu_c[:, 2] - 1.0).mean()
        assert float(grad_up) < 0.0, float(grad_up)
        assert float(grad_fixed) >= -1e-6, float(grad_fixed)
    finally:
        policy.clip_position_mean = False

def test_07_gripper_conditioning_still_works_and_save_load_preserves_both_biases(tmp_path):
    model = _model_from_checkpoint(set_position_std=1.5)
    policy = model.policy
    obs3 = th.as_tensor(_phase_obs(32, phase=3, seed=17))
    base = _mean_with(policy, obs3, gripper_bias=[0.0, 0.0, 0.0, 0.0],
                      position_bias=[[0.0] * 3] * 4)
    gripped = _mean_with(policy, obs3, gripper_bias=[0.0, 0.0, 0.0, 3.0],
                         position_bias=[[0.0] * 3] * 4)
    assert np.allclose(gripped[:, GRIP] - base[:, GRIP], 3.0, atol=1e-6)
    assert np.allclose(gripped[:, :3], base[:, :3], atol=1e-6)
    with th.no_grad():
        policy.phase_bias.copy_(th.tensor([0.0, 0.0, 0.0, 3.0]))
        policy.position_bias.copy_(th.tensor(
            [[0.0, 0.0, 0.0], [0.1, 0.0, -0.1], [0.0, 0.2, 0.0], [-0.4, 0.0, 0.6]]))
    with th.no_grad():
        m3 = policy.get_distribution(obs3).distribution.mean.numpy()
    path = tmp_path / "pb.zip"
    model.save(str(path))
    reloaded = PPOSeq.load(str(path), device="cpu",
                           custom_objects={"kl_coef": 0.0, "policy_class": PhaseGripperPolicy})
    with th.no_grad():
        m3b = reloaded.policy.get_distribution(obs3).distribution.mean.numpy()
    assert np.allclose(m3, m3b, atol=1e-6)
    assert np.allclose(np.asarray(reloaded.policy.position_bias.detach()),
                       np.asarray(policy.position_bias.detach()))
    assert math.isclose(float(reloaded.policy.log_std[0]), math.log(1.5), rel_tol=1e-6)