#!/usr/bin/env python
"""M2.6c follow-up: PPO with a 46-D phase observation and a reference-policy KL anchor.

The stage-3 checkpoint in results/z1_runs/ppo_curriculum_seed0 was trained on the 42-D
observation.  The sequential MDP adds a four-bin, one-hot phase block, so its input is 46-D.
This module provides two things:

  expand_policy_obs()  exact 42 -> 46 observation expansion.  The first layer of the policy
                       and value MLPs gains four zero input columns; every other parameter is
                       copied unchanged.  The expanded policy is therefore numerically identical
                       to the source policy whenever the phase block is zero, and completely
                       independent of the phase value at initialisation.
  PPOSeq              a PPO subclass whose only training change is an optional KL penalty
                       against a bank of (observation, reference mean, reference std) rows.
                       The penalty is evaluated on the new policy's DiagGaussian, so no tanh
                       squashing is introduced and the checkpoint's action distribution stays
                       a plain DiagGaussian.  Gripper diagnostics are exposed for saturation
                       analysis (action dimension 6 is the gripper).

The expansion deliberately performs no random initialisation: a fresh 46-D actor that forgot
the stage-3 skill would defeat the purpose of transferring the checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TypeVar

import numpy as np
import torch as th
import gymnasium as gym
from gymnasium import spaces
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.type_aliases import GymEnv
from stable_baselines3.common.utils import explained_variance

__all__ = [
    "PPOSeq", "PhaseGripperPolicy", "expand_policy_obs", "analytic_kl", "GRIPPER_DIM",
    "OBS_DIM_BASE", "OBS_DIM_SEQ", "POLICY_FIRST_WEIGHT", "VALUE_FIRST_WEIGHT",
]

ROOT = Path(__file__).resolve().parents[1]

#: Original state/action dimensions of the stage-3 checkpoint.
OBS_DIM_BASE = 42
OBS_DIM_SEQ = 46
ACTION_DIM = 7
GRIPPER_DIM = 6
PHASE_DIM = OBS_DIM_SEQ - OBS_DIM_BASE

#: First linear layer of each MLP branch.  These are the only parameters whose shape changes.
POLICY_FIRST_WEIGHT = "mlp_extractor.policy_net.0.weight"
VALUE_FIRST_WEIGHT = "mlp_extractor.value_net.0.weight"
_FIRST_WEIGHTS = (POLICY_FIRST_WEIGHT, VALUE_FIRST_WEIGHT)

SelfPPOSeq = TypeVar("SelfPPOSeq", bound="PPOSeq")


class _DummySeqEnv(gym.Env):
    """Minimal 46-D / 7-D env used only to CONSTRUCT a policy for evaluation."""

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM_SEQ,),
                                                dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

    def reset(self, **kwargs):
        return np.zeros(OBS_DIM_SEQ, dtype=np.float32), {}

    def step(self, action):
        return (np.zeros(OBS_DIM_SEQ, dtype=np.float32), 0.0, True, False, {})


def analytic_kl(
    mu1: th.Tensor | np.ndarray,
    sd1: th.Tensor | np.ndarray,
    mu2: th.Tensor | np.ndarray,
    sd2: th.Tensor | np.ndarray,
) -> th.Tensor:
    """Diagonal-Gaussian KL(N(mu1, sd1) || N(mu2, sd2)) summed over the last axis.

    Inputs may be torch tensors or numpy arrays and must be broadcastable, with the action
    dimension last.  The result has the broadcasted shape without the last dimension: one
    non-negative value per row.  This is the exact closed form used by the reference-policy
    penalty.
    """
    if not isinstance(mu1, th.Tensor):
        mu1 = th.as_tensor(mu1)
    if not isinstance(sd1, th.Tensor):
        sd1 = th.as_tensor(sd1)
    if not isinstance(mu2, th.Tensor):
        mu2 = th.as_tensor(mu2)
    if not isinstance(sd2, th.Tensor):
        sd2 = th.as_tensor(sd2)
    sd1 = sd1.clamp_min(1.0e-12)
    sd2 = sd2.clamp_min(1.0e-12)
    var1 = sd1 * sd1
    var2 = sd2 * sd2
    return (
        th.log(sd2 / sd1)
        + (var1 + (mu1 - mu2) ** 2) / (2.0 * var2)
        - 0.5
    ).sum(dim=-1)


class PPOSeq(PPO):
    """PPO with an optional KL anchor to a reference policy and gripper diagnostics.

    Extra constructor keyword arguments are optional so that PPOSeq.load can rebuild the
    object through SB3's normal custom_objects/data machinery.

    :param kl_coef: weight of the reference KL term; 0.0 disables the penalty while the
        reference bank, if supplied, is kept.
    """

    def __init__(self, *args: Any, kl_coef: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if float(kl_coef) < 0.0:
            raise ValueError("kl_coef must be non-negative")
        self.kl_coef: float = float(kl_coef)
        #: M2.7C: local behaviour-cloning auxiliary loss on a small correction bank
        #: (contact / release states where the expert disagrees with the policy).
        self.bc_coef: float = 0.0
        self.bc_obs: Optional[th.Tensor] = None
        self.bc_act: Optional[th.Tensor] = None
        self.last_bc_aux: float = 0.0
        self.kl_ref_obs: Optional[th.Tensor] = None
        self.kl_ref_mean: Optional[th.Tensor] = None
        self.kl_ref_std: Optional[th.Tensor] = None
        self.last_kl_ref: float = 0.0
        self.kl_ref_history: List[float] = []

    # ------------------------------------------------------------------ persistence
    def _excluded_save_params(self) -> List[str]:
        """Keep the (potentially large) reference bank out of the checkpoint's JSON data.

        The scalar hyperparameter kl_coef is still saved and restored by SB3, so a loaded
        model keeps its constraint setting.  The reference bank is training-time state and is
        re-attached explicitly with set_kl_reference().
        """
        return super()._excluded_save_params() + [
            "kl_ref_obs", "kl_ref_mean", "kl_ref_std", "bc_obs", "bc_act",
        ]

    @classmethod
    def load(  # type: ignore[override]
        cls: type[SelfPPOSeq],
        path: Any,
        env: Optional[GymEnv] = None,
        device: th.device | str = "auto",
        custom_objects: Optional[Dict[str, Any]] = None,
        print_system_info: bool = False,
        force_reset: bool = True,
        **kwargs: Any,
    ) -> SelfPPOSeq:
        """Load a PPOSeq checkpoint, preserving every optional extra argument.

        This is a thin wrapper around PPO.load; custom_objects is forwarded unchanged so
        callers can replace non-deserialisable entries in the archive.
        """
        model = super().load(
            path,
            env=env,
            device=device,
            custom_objects=custom_objects,
            print_system_info=print_system_info,
            force_reset=force_reset,
            **kwargs,
        )
        model._move_reference_bank_to_device()
        return model

    @classmethod
    def load_compatible(
        cls: type[SelfPPOSeq],
        path: Any,
        env: Optional[GymEnv] = None,
        device: th.device | str = "cpu",
        policy_class: Optional[Any] = None,
        extra_keys: Sequence[str] = ("phase_bias", "position_bias"),
        **policy_kwargs: Any,
    ) -> SelfPPOSeq:
        """Load a checkpoint into a possibly extended policy class, tolerating new parameters.

        M2.6F adds the phase-conditioned POSITION bias to the policy.  Checkpoints written before
        it (M2.6C/D/E) do not contain that tensor, so a strict state-dict load fails.  This loader
        builds the model with the requested policy class and copies the stored tensors with
        strict=False, accepting ONLY missing keys named in extra_keys (they keep their zero
        initialisation); any other mismatch raises.  The result is the old policy plus
        zero-initialised new parameters, i.e. numerically identical behaviour.
        """
        from stable_baselines3.common.save_util import load_from_zip_file

        if policy_class is None:
            return cls.load(str(path), env=env, device=device, custom_objects={"kl_coef": 0.0})
        data, params, _ = load_from_zip_file(
            str(path), device=device, print_system_info=False,
            custom_objects={"kl_coef": 0.0, "policy_class": policy_class})
        net_arch = policy_kwargs.pop("net_arch", [256, 256])
        if env is None:
            from stable_baselines3.common.vec_env import DummyVecEnv
            env = DummyVecEnv([lambda: _DummySeqEnv()])
        model = cls(policy_class, env, device=device, verbose=0, n_steps=1024, batch_size=256,
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003,
                    learning_rate=1.0e-4, policy_kwargs={"net_arch": net_arch})
        state = params.get("policy", params)
        missing, unexpected = model.policy.load_state_dict(state, strict=False)
        bad = [k for k in missing if not any(key in k for key in extra_keys)]
        if bad or unexpected:
            raise RuntimeError("state-dict mismatch: missing=%s unexpected=%s" % (bad, unexpected))
        model.num_timesteps = int(data.get("num_timesteps", 0))
        model._n_updates = int(data.get("_n_updates", 0))
        model._move_reference_bank_to_device()
        return model

    def _move_reference_bank_to_device(self) -> None:
        for name in ("kl_ref_obs", "kl_ref_mean", "kl_ref_std"):
            value = getattr(self, name, None)
            if isinstance(value, th.Tensor):
                setattr(self, name, value.to(self.device))

    # ------------------------------------------------------------------ KL reference bank
    def set_kl_reference(
        self,
        obs46: np.ndarray,
        ref_mean: np.ndarray,
        ref_std: np.ndarray,
        coef: float,
    ) -> None:
        """Attach reference-policy statistics and set the penalty coefficient.

        :param obs46: (N, 46) float32 observations measured under the reference policy.
        :param ref_mean: (N, 7) reference DiagGaussian means at those observations.
        :param ref_std: (N, 7) reference DiagGaussian standard deviations.
        :param coef: non-negative penalty weight; 0.0 disables the term but keeps the bank.
        """
        obs = np.asarray(obs46, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        if obs.ndim != 2 or obs.shape[1] != OBS_DIM_SEQ:
            raise ValueError(
                f"obs46 must have shape (N, {OBS_DIM_SEQ}), got {obs.shape}"
            )
        n = int(obs.shape[0])
        if n == 0:
            raise ValueError("the reference bank must contain at least one row")

        mean = np.asarray(ref_mean, dtype=np.float32)
        std = np.asarray(ref_std, dtype=np.float32)
        if mean.ndim == 1:
            mean = mean.reshape(1, -1)
        if std.ndim == 1:
            std = std.reshape(1, -1)
        if mean.shape == (1, ACTION_DIM) and n > 1:
            mean = np.repeat(mean, n, axis=0)
        if std.shape == (1, ACTION_DIM) and n > 1:
            std = np.repeat(std, n, axis=0)
        if mean.shape != (n, ACTION_DIM):
            raise ValueError(
                f"ref_mean must have shape ({n}, {ACTION_DIM}), got {mean.shape}"
            )
        if std.shape != (n, ACTION_DIM):
            raise ValueError(
                f"ref_std must have shape ({n}, {ACTION_DIM}), got {std.shape}"
            )
        if np.any(std <= 0.0) or not np.all(np.isfinite(std)):
            raise ValueError("ref_std must be finite and strictly positive")

        self.kl_ref_obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        self.kl_ref_mean = th.as_tensor(mean, dtype=th.float32, device=self.device)
        self.kl_ref_std = th.as_tensor(std, dtype=th.float32, device=self.device)
        self.set_kl_coef(coef)

    def set_bc_bank(self, obs: np.ndarray, actions: np.ndarray, coef: float) -> None:
        """Attach a small expert correction bank and its loss weight (M2.7C).

        The term is MSE between the policy's action MEAN and the expert action on those states,
        added to the SAME PPO loss.  It is used only on contact / release states, so the grasp and
        transport behaviour that already works is not pulled anywhere.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        if obs.ndim != 2:
            raise ValueError("bc bank: obs must be 1-D or 2-D")
        act = np.asarray(actions, dtype=np.float32)
        if act.ndim == 1:
            act = act.reshape(1, -1)
        if obs.shape[0] != act.shape[0]:
            raise ValueError("bc bank: obs and actions must have the same number of rows")
        self.bc_obs = th.as_tensor(obs, dtype=th.float32, device=self.device)
        self.bc_act = th.as_tensor(act, dtype=th.float32, device=self.device)
        self.bc_coef = float(coef)

    def set_bc_coef(self, coef: float) -> None:
        self.bc_coef = float(coef)

    def set_kl_coef(self, coef: float) -> None:
        """Enable, disable, or rescale the reference KL penalty."""
        coef = float(coef)
        if coef < 0.0:
            raise ValueError("kl_coef must be non-negative")
        self.kl_coef = coef

    def _has_reference_bank(self) -> bool:
        return (
            self.kl_ref_obs is not None
            and self.kl_ref_mean is not None
            and self.kl_ref_std is not None
        )

    def _reference_kl_batch(self, sample_size: int = 256) -> th.Tensor:
        """Mean reference KL on a random sub-batch of the bank (differentiable in mu/sd)."""
        if not self._has_reference_bank():
            raise RuntimeError("set_kl_reference() must be called first")
        assert self.kl_ref_obs is not None
        assert self.kl_ref_mean is not None
        assert self.kl_ref_std is not None

        n = int(self.kl_ref_obs.shape[0])
        k = min(n, int(sample_size))
        if k == n:
            indices = th.arange(n, device=self.device)
        else:
            indices = th.randint(0, n, (k,), device=self.device)

        obs = self.kl_ref_obs[indices]
        ref_mean = self.kl_ref_mean[indices].detach()
        ref_std = self.kl_ref_std[indices].detach()
        distribution = self.policy.get_distribution(obs).distribution
        kl_rows = analytic_kl(
            distribution.mean, distribution.stddev, ref_mean, ref_std
        )
        return kl_rows.mean()

    def reference_kl(
        self,
        obs46: Optional[np.ndarray] = None,
        ref_mean: Optional[np.ndarray] = None,
        ref_std: Optional[np.ndarray] = None,
    ) -> float:
        """Mean reference KL over a whole observation set, without sampling.

        With no explicit reference arguments, the stored bank and its observations are used.
        Supplying all three arguments evaluates an arbitrary (obs, mean, std) set instead.
        This helper is deterministic and is also used by the tests.
        """
        if obs46 is None:
            if not self._has_reference_bank():
                raise RuntimeError("obs46 is required when no reference bank is set")
            obs = self.kl_ref_obs
            mean = self.kl_ref_mean
            std = self.kl_ref_std
        else:
            obs = th.as_tensor(
                np.asarray(obs46, dtype=np.float32).reshape(-1, OBS_DIM_SEQ),
                dtype=th.float32,
                device=self.device,
            )
            if ref_mean is None or ref_std is None:
                if not self._has_reference_bank():
                    raise RuntimeError("reference mean and std are required")
                mean = self.kl_ref_mean
                std = self.kl_ref_std
            else:
                mean_array = np.asarray(ref_mean, dtype=np.float32)
                std_array = np.asarray(ref_std, dtype=np.float32)
                if mean_array.ndim == 1:
                    mean_array = mean_array.reshape(1, -1)
                if std_array.ndim == 1:
                    std_array = std_array.reshape(1, -1)
                n = int(obs.shape[0])
                if mean_array.shape == (1, ACTION_DIM) and n > 1:
                    mean_array = np.repeat(mean_array, n, axis=0)
                if std_array.shape == (1, ACTION_DIM) and n > 1:
                    std_array = np.repeat(std_array, n, axis=0)
                mean = th.as_tensor(
                    mean_array, dtype=th.float32, device=self.device
                )
                std = th.as_tensor(
                    std_array, dtype=th.float32, device=self.device
                )
        assert obs is not None and mean is not None and std is not None
        if obs.shape[0] != mean.shape[0] or obs.shape[0] != std.shape[0]:
            raise ValueError("obs46, ref_mean and ref_std must have the same number of rows")
        with th.no_grad():
            distribution = self.policy.get_distribution(obs).distribution
            kl_rows = analytic_kl(
                distribution.mean, distribution.stddev, mean.detach(), std.detach()
            )
        return float(kl_rows.mean().item())

    # ------------------------------------------------------------------ training
    def train(self) -> None:
        """Update the policy with PPO and, when enabled, the reference KL penalty.

        This is the stable-baselines3 2.9.2 PPO.train implementation verbatim apart from one
        optional loss term.  With kl_coef == 0 or no reference bank, no RNG is consumed and
        the loss and optimizer steps are exactly the stock implementation.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        kl_ref_values: List[float] = []
        bc_values: List[float] = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # Reference-policy KL anchor.  The reference tensors are detached inside
                # _reference_kl_batch(), so gradients flow only through the current policy.
                if self.kl_coef > 0.0 and self._has_reference_bank():
                    kl_ref_batch = self._reference_kl_batch()
                    loss = loss + self.kl_coef * kl_ref_batch
                    kl_ref_values.append(float(kl_ref_batch.detach().cpu().item()))

                # M2.7C: local expert correction on contact / release states
                if self.bc_coef > 0.0 and self.bc_obs is not None and self.bc_act is not None:
                    n_bank = int(self.bc_obs.shape[0])
                    k = min(n_bank, 128)
                    idx = (th.arange(n_bank, device=self.device) if k == n_bank
                           else th.randint(0, n_bank, (k,), device=self.device))
                    mean_actions = self.policy.get_distribution(
                        self.bc_obs[idx]).distribution.mean
                    bc_aux = F.mse_loss(mean_actions, self.bc_act[idx])
                    loss = loss + self.bc_coef * bc_aux
                    bc_values.append(float(bc_aux.detach().cpu().item()))

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.last_kl_ref = float(np.mean(kl_ref_values)) if kl_ref_values else 0.0
        self.kl_ref_history.append(self.last_kl_ref)
        self.logger.record("train/kl_ref", self.last_kl_ref)
        self.last_bc_aux = float(np.mean(bc_values)) if bc_values else 0.0
        self.logger.record("train/bc_aux", self.last_bc_aux)

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

    # ------------------------------------------------------------------ diagnostics
    def get_action_diagnostics(self, obs: np.ndarray) -> Dict[str, Any]:
        """Return deterministic and distribution diagnostics for one or many observations.

        The observation is reshaped to (n, 46).  sampled_action is one stochastic draw from
        the current DiagGaussian; clipped_action is that draw clipped to the action bounds.
        The gripper is action dimension 6 (+1 open, -1 closed), so its pre-tanh mean,
        standard deviation, and log standard deviation are reported separately.
        frac_clipped is the fraction of all sampled action entries outside the bounds;
        gripper_frac_clipped restricts that fraction to the gripper dimension.
        """
        array = np.asarray(obs, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != OBS_DIM_SEQ:
            raise ValueError(
                f"obs must have shape ({OBS_DIM_SEQ},) or (n, {OBS_DIM_SEQ}), got {array.shape}"
            )
        obs_tensor = th.as_tensor(array, dtype=th.float32, device=self.device)
        self.policy.set_training_mode(False)
        with th.no_grad():
            distribution = self.policy.get_distribution(obs_tensor).distribution
            mean = distribution.mean
            std = distribution.stddev
            sampled = distribution.sample()
            low = th.as_tensor(self.action_space.low, dtype=th.float32, device=self.device)
            high = th.as_tensor(self.action_space.high, dtype=th.float32, device=self.device)
            clipped = th.clamp(sampled, low, high)
            outside = (sampled < low) | (sampled > high)
            frac_clipped = float(outside.float().mean().item())
            gripper_frac_clipped = float(outside[:, GRIPPER_DIM].float().mean().item())
            log_std = getattr(self.policy, "log_std", None)
            if log_std is None:
                gripper_log_std = th.log(std[:, GRIPPER_DIM])
            else:
                gripper_log_std = th.full_like(
                    mean[:, GRIPPER_DIM], float(log_std[GRIPPER_DIM].item())
                )

        return {
            "mean": mean.cpu().numpy(),
            "std": std.cpu().numpy(),
            "sampled_action": sampled.cpu().numpy(),
            "clipped_action": clipped.cpu().numpy(),
            "gripper_mean": mean[:, GRIPPER_DIM].cpu().numpy(),
            "gripper_std": std[:, GRIPPER_DIM].cpu().numpy(),
            "gripper_log_std": gripper_log_std.cpu().numpy(),
            "frac_clipped": frac_clipped,
            "gripper_frac_clipped": gripper_frac_clipped,
        }


# ============================================================================ utilities
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distribution_stats(policy: Any, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the DiagGaussian mean and std for a batch of observations as float64 arrays."""
    tensor = th.as_tensor(np.asarray(obs, dtype=np.float32), dtype=th.float32)
    policy.set_training_mode(False)
    with th.no_grad():
        distribution = policy.get_distribution(tensor).distribution
        mean = distribution.mean.cpu().numpy().astype(np.float64)
        std = distribution.stddev.cpu().numpy().astype(np.float64)
    return mean, std


def _build_expanded_model(src: PPO, obs_dim_new: int, net_arch: Sequence[int]) -> PPOSeq:
    """Construct a PPOSeq with source hyperparameters and a larger observation space."""
    policy_kwargs: Dict[str, Any] = dict(src.policy_kwargs)
    policy_kwargs["net_arch"] = [int(v) for v in net_arch]
    # The source is a plain DiagGaussian; never silently switch the new one to gSDE/tanh.
    policy_kwargs.pop("squash_output", None)
    policy_kwargs.pop("use_sde", None)

    model = PPOSeq(
        policy="MlpPolicy",
        env=None,
        learning_rate=src.learning_rate,
        n_steps=int(src.n_steps),
        batch_size=int(src.batch_size),
        n_epochs=int(src.n_epochs),
        gamma=float(src.gamma),
        gae_lambda=float(src.gae_lambda),
        clip_range=src.clip_range,
        clip_range_vf=src.clip_range_vf,
        normalize_advantage=bool(src.normalize_advantage),
        ent_coef=float(src.ent_coef),
        vf_coef=float(src.vf_coef),
        max_grad_norm=float(src.max_grad_norm),
        use_sde=False,
        sde_sample_freq=int(src.sde_sample_freq),
        rollout_buffer_class=src.rollout_buffer_class,
        rollout_buffer_kwargs=dict(src.rollout_buffer_kwargs),
        target_kl=src.target_kl,
        stats_window_size=int(src._stats_window_size),
        tensorboard_log=src.tensorboard_log,
        policy_kwargs=policy_kwargs,
        verbose=0,
        seed=src.seed,
        device="cpu",
        _init_setup_model=False,
    )
    model.observation_space = spaces.Box(
        low=-np.inf, high=np.inf, shape=(obs_dim_new,), dtype=np.float32
    )
    model.action_space = src.action_space
    model.n_envs = int(src.n_envs)
    model._setup_model()
    return model


def expand_policy_obs(
    src_zip: Path,
    dst_zip: Path,
    obs_dim_old: int = OBS_DIM_BASE,
    obs_dim_new: int = OBS_DIM_SEQ,
    net_arch: Sequence[int] = (256, 256),
    out_path_report: Optional[Path] = None,
) -> Dict[str, Any]:
    """Expand a 42-D PPO checkpoint to 46-D without changing its behaviour on 42 inputs.

    Both MLP first layers receive four extra zero input columns.  Every other parameter,
    including log_std, is copied bit-for-bit.  The saved model is a PPOSeq whose action
    distribution remains a plain DiagGaussianDistribution.

    :param src_zip: existing stage-3 checkpoint (42-D observation).
    :param dst_zip: destination checkpoint (46-D observation).
    :param obs_dim_old: source observation dimension (must match the checkpoint).
    :param obs_dim_new: destination observation dimension.
    :param net_arch: policy/value hidden sizes, default (256, 256).
    :param out_path_report: JSON report path; defaults to dst_zip.with_suffix('.json').
    :return: the JSON report as a dictionary.
    """
    src_path = Path(src_zip)
    dst_path = Path(dst_zip)
    report_path = Path(out_path_report) if out_path_report is not None else dst_path.with_suffix(".json")
    if obs_dim_new <= obs_dim_old:
        raise ValueError("obs_dim_new must be greater than obs_dim_old")
    if not src_path.is_file():
        raise FileNotFoundError(src_path)

    src = PPO.load(src_path, device="cpu")
    src_shape = tuple(int(v) for v in src.observation_space.shape)
    if src_shape != (obs_dim_old,):
        raise ValueError(
            f"source checkpoint observation shape is {src_shape}, expected ({obs_dim_old},)"
        )
    if not isinstance(src.action_space, spaces.Box) or tuple(src.action_space.shape) != (ACTION_DIM,):
        raise ValueError(f"source action space is not Box({ACTION_DIM},)")

    model = _build_expanded_model(src, obs_dim_new, net_arch)
    src_sd = src.policy.state_dict()
    expanded_sd = model.policy.state_dict()
    if set(src_sd) != set(expanded_sd):
        raise RuntimeError("source and expanded policies have different parameter names")

    parameters_copied: List[str] = []
    n_scalar_params_copied = 0
    weight_shapes: Dict[str, Dict[str, List[int]]] = {}
    for name, source_value in src_sd.items():
        target = expanded_sd[name]
        value = source_value.detach().cpu()
        if name in _FIRST_WEIGHTS:
            expected_new = (int(target.shape[0]), obs_dim_new)
            if tuple(value.shape) != (int(target.shape[0]), obs_dim_old):
                raise ValueError(
                    f"{name} has shape {tuple(value.shape)}, expected "
                    f"({int(target.shape[0])}, {obs_dim_old})"
                )
            if tuple(target.shape) != expected_new:
                raise ValueError(
                    f"expanded {name} has shape {tuple(target.shape)}, expected {expected_new}"
                )
            target.zero_()
            target[:, :obs_dim_old] = value
            weight_shapes[name] = {
                "source": [int(v) for v in value.shape],
                "expanded": [int(v) for v in target.shape],
            }
        else:
            if tuple(target.shape) != tuple(value.shape):
                raise ValueError(
                    f"{name} shape changed: source {tuple(value.shape)}, "
                    f"expanded {tuple(target.shape)}"
                )
            target.copy_(value)
        parameters_copied.append(name)
        n_scalar_params_copied += int(value.numel())

    model.policy.load_state_dict(expanded_sd, strict=True)
    model.policy.to("cpu")
    model.policy.set_training_mode(False)

    zero_columns = {
        name: bool(th.count_nonzero(model.policy.state_dict()[name][:, obs_dim_old:]).item() == 0)
        for name in _FIRST_WEIGHTS
    }
    if not all(zero_columns.values()):
        raise RuntimeError(f"expanded first-layer zero columns are not zero: {zero_columns}")

    # Equivalence evaluation: 200 random 42-D states crossed with all one-hot phase vectors.
    rng = np.random.default_rng(20240601)
    obs_old = rng.normal(size=(200, obs_dim_old)).astype(np.float32)
    phases = np.eye(PHASE_DIM, dtype=np.float32)
    max_abs_mean_diff = 0.0
    max_abs_logstd_diff = 0.0
    for phase in phases:
        block = np.repeat(phase.reshape(1, -1), obs_old.shape[0], axis=0)
        obs_new = np.concatenate([obs_old, block], axis=1)
        mean_old, std_old = _distribution_stats(src.policy, obs_old)
        mean_new, std_new = _distribution_stats(model.policy, obs_new)
        max_abs_mean_diff = max(
            max_abs_mean_diff, float(np.max(np.abs(mean_new - mean_old)))
        )
        max_abs_logstd_diff = max(
            max_abs_logstd_diff, float(np.max(np.abs(np.log(std_new) - np.log(std_old))))
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(dst_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "src_zip": str(src_path.resolve()),
        "dst_zip": str(dst_path.resolve()),
        "src_path": str(src_path.resolve()),
        "dst_path": str(dst_path.resolve()),
        "sha256_src": _sha256(src_path),
        "sha256_dst": _sha256(dst_path),
        "sha256": {
            "src": _sha256(src_path),
            "dst": _sha256(dst_path),
        },
        "obs_dim_old": int(obs_dim_old),
        "obs_dim_new": int(obs_dim_new),
        "phase_dim": int(obs_dim_new - obs_dim_old),
        "net_arch": [int(v) for v in net_arch],
        "policy_class": type(src.policy).__name__,
        "action_distribution": type(model.policy.action_dist).__name__,
        "squash_output": bool(model.policy.squash_output),
        "use_sde": bool(model.use_sde),
        "parameters_copied": parameters_copied,
        "weight_shapes": weight_shapes,
        "n_params_copied": int(len(parameters_copied)),
        "n_scalar_params_copied": int(n_scalar_params_copied),
        "first_layer_zero_columns": zero_columns,
        "zero_columns_verified": all(zero_columns.values()),
        "n_eval_obs": int(obs_old.shape[0]),
        "n_phase_variants": int(phases.shape[0]),
        "max_abs_mean_diff": max_abs_mean_diff,
        "max_abs_logstd_diff": max_abs_logstd_diff,
    }
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point.  --selftest writes the 46-D stage-3 initialisation artifact."""
    parser = argparse.ArgumentParser(
        description="Exact 42 -> 46 observation expansion for the Z1 stage-3 PPO checkpoint."
    )
    parser.add_argument("--selftest", action="store_true", help="run the checkpoint expansion")
    parser.add_argument("--src", type=Path, default=None, help="source 42-D checkpoint")
    parser.add_argument("--dst", type=Path, default=None, help="destination 46-D checkpoint")
    parser.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args(argv)

    if not args.selftest:
        parser.error("this script is intended to be run with --selftest")

    src = args.src or (
        ROOT / "results" / "z1_runs" / "ppo_curriculum_seed0"
        / "model_ppo_curriculum_seed0_stage3_best.zip"
    )
    dst = args.dst or (
        ROOT / "results" / "z1_runs" / "ppo_seq_seed0" / "init_policy_46.zip"
    )
    report = expand_policy_obs(src, dst, out_path_report=args.report)

    print(f"source (42-D):      {report['src_zip']}")
    print(f"destination (46-D): {report['dst_zip']}")
    print(f"report:             {Path(args.report).resolve() if args.report else Path(report['dst_zip']).with_suffix('.json')}")
    print(f"obs_dim:            {report['obs_dim_old']} -> {report['obs_dim_new']}")
    print(f"max_abs_mean_diff:   {report['max_abs_mean_diff']:.9e}")
    print(f"max_abs_logstd_diff:{report['max_abs_logstd_diff']:.9e}")
    print(f"zero_columns:       {report['zero_columns_verified']}")
    print(f"sha256 src:         {report['sha256_src']}")
    print(f"sha256 dst:         {report['sha256_dst']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# ============================================================================ phase-gripper policy
import math as _math

from torch import nn

from stable_baselines3.common.distributions import DiagGaussianDistribution as _DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class PhaseGripperPolicy(ActorCriticPolicy):
    """ActorCriticPolicy whose gripper action dim gets a LEARNED, PHASE-CONDITIONED bias.

    The four one-hot phase entries live in the last phase_dim observation columns.  Only
    action dimension gripper_action_index is modified::

        delta = (obs[:, -phase_dim:] * phase_bias).sum(-1)

    With phase_bias_init=0.0 (the default) the policy is bit-identical to the inherited
    ActorCriticPolicy.  forward(), evaluate_actions() and get_distribution() all apply the
    same bias, so action selection, the PPO loss, and PPOSeq's KL/statistics path see one
    consistent DiagGaussian mean.

    :param phase_dim: number of trailing one-hot phase entries in the observation.
    :param gripper_action_index: action dimension that receives the phase bias.
    :param phase_bias_init: initial value of every phase_bias entry.
    """

    def __init__(
        self,
        *args: Any,
        phase_dim: int = PHASE_DIM,
        gripper_action_index: int = GRIPPER_DIM,
        phase_bias_init: float = 0.0,
        position_action_dims: tuple = (0, 1, 2),
        position_bias_init: float = 0.0,
        clip_position_mean: bool = False,
        **kwargs: Any,
    ) -> None:
        phase_dim = int(phase_dim)
        gripper_action_index = int(gripper_action_index)
        phase_bias_init = float(phase_bias_init)
        position_action_dims = tuple(int(d) for d in position_action_dims)
        position_bias_init = float(position_bias_init)
        clip_position_mean = bool(clip_position_mean)
        if phase_dim <= 0:
            raise ValueError("phase_dim must be positive")
        if gripper_action_index < 0:
            raise ValueError("gripper_action_index must be non-negative")

        super().__init__(*args, **kwargs)

        obs_shape = getattr(self.observation_space, "shape", None)
        if obs_shape is None or len(obs_shape) != 1:
            raise ValueError(
                "PhaseGripperPolicy requires a flat Box observation space"
            )
        if int(obs_shape[0]) < phase_dim:
            raise ValueError(
                f"observation has {int(obs_shape[0])} entries, fewer than phase_dim={phase_dim}"
            )

        action_shape = getattr(self.action_space, "shape", None)
        n_actions = int(np.prod(action_shape)) if action_shape else 1
        if gripper_action_index >= n_actions:
            raise ValueError(
                f"gripper_action_index={gripper_action_index} is outside the "
                f"{n_actions}-dimensional action space"
            )
        if not isinstance(self.action_dist, _DiagGaussianDistribution):
            raise TypeError(
                "PhaseGripperPolicy only supports a DiagGaussian action distribution"
            )

        self.phase_dim = phase_dim
        self.gripper_action_index = gripper_action_index
        self.phase_bias_init = phase_bias_init
        self.position_action_dims = position_action_dims
        self.position_bias_init = position_bias_init
        self.clip_position_mean = clip_position_mean
        for dim in self.position_action_dims:
            if dim < 0 or dim >= n_actions:
                raise ValueError(f"position_action_dims entry {dim} is outside the action space")
            if dim == self.gripper_action_index:
                raise ValueError("the gripper dimension cannot also receive the position bias")
        self.phase_bias = nn.Parameter(
            th.full(
                (self.phase_dim,),
                self.phase_bias_init,
                dtype=th.float32,
                device=self.device,
            )
        )
        # M2.6F: phase-conditioned bias on the POSITION action dimensions,
        #   delta_a_pos = B^T phi_phase,  B of shape (phase_dim, n_position_dims).
        # Zero-initialised, so the deterministic action MEAN of the inherited checkpoint is
        # reproduced exactly (unit-tested).  The bias enters the DiagGaussian MEAN, so rollout,
        # sampling, log-probability, PPO ratio, entropy and the update all use one distribution.
        self.position_bias = nn.Parameter(
            th.full(
                (self.phase_dim, len(self.position_action_dims)),
                self.position_bias_init,
                dtype=th.float32,
                device=self.device,
            )
        )
        # _build() created the optimizer before these parameters existed, so register them
        # explicitly.  Otherwise the "learned" biases would never be updated by PPO.
        self.optimizer.add_param_group({"params": [self.phase_bias, self.position_bias]})

    def _get_constructor_parameters(self) -> dict[str, Any]:
        """Keep the phase-gripper configuration in standalone policy checkpoints."""
        data = super()._get_constructor_parameters()
        data.update(
            phase_dim=self.phase_dim,
            gripper_action_index=self.gripper_action_index,
            phase_bias_init=self.phase_bias_init,
            position_action_dims=self.position_action_dims,
            position_bias_init=self.position_bias_init,
            clip_position_mean=self.clip_position_mean,
        )
        return data

    def _phase_bias_delta(self, obs: Any) -> th.Tensor:
        """Return the per-row phase-conditioned bias for the gripper dimension."""
        if isinstance(obs, dict):
            obs = obs["observation"]
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(
                np.asarray(obs), dtype=self.phase_bias.dtype, device=self.phase_bias.device
            )
        phase_block = obs[..., -self.phase_dim:].to(
            dtype=self.phase_bias.dtype, device=self.phase_bias.device
        )
        return (phase_block * self.phase_bias).sum(dim=-1)

    def _position_bias_delta(self, obs: Any) -> th.Tensor:
        """Per-row phase-conditioned bias for the position dimensions, shape (n, k)."""
        if isinstance(obs, dict):
            obs = obs["observation"]
        if not isinstance(obs, th.Tensor):
            obs = th.as_tensor(
                np.asarray(obs), dtype=self.position_bias.dtype, device=self.position_bias.device
            )
        phase_block = obs[..., -self.phase_dim:].to(
            dtype=self.position_bias.dtype, device=self.position_bias.device
        )
        return phase_block @ self.position_bias

    def _apply_phase_bias(
        self, mean_actions: th.Tensor, obs: Any
    ) -> th.Tensor:
        """Add the phase-conditioned biases to the MEAN of the action distribution.

        The gripper dimension receives phase_bias, the position dimensions receive
        position_bias, every other dimension is untouched.  It is applied inside
        _distribution_from_latent(), so action selection, sampling, log-probability, the PPO
        ratio and the entropy are all computed from the SAME biased DiagGaussian.
        """
        delta = self._phase_bias_delta(obs)
        pos_delta = self._position_bias_delta(obs)
        bias = th.zeros_like(mean_actions)
        bias[:, self.gripper_action_index] = delta
        index = th.as_tensor(list(self.position_action_dims), device=mean_actions.device)
        bias = bias.index_copy(1, index, pos_delta.to(mean_actions.dtype))
        biased = mean_actions + bias
        if self.clip_position_mean:
            # OFF by default: with the flag off the initial policy is bit-identical to the
            # inherited checkpoint (the equivalence requirement).  Turned ON for the M2.6F repair
            # runs only, where the measured pathology below makes it necessary.
            # MEASURED defect (M2.6F P1, 97 updates): with the inherited mean at a[2] ~ +2.1 and
            # sigma_pos = 1.5, EVERY sampled a[2] clips to +1.  PPO's mean gradient is
            # A * (a - mu) / sigma^2, so a negative advantage on an action that always clips to +1
            # pushes mu FURTHER UP (measured: mu_a2 +2.1 -> +3.8, saturation 0.79 -> 0.98).  Keeping
            # the position mean inside the action box removes that sign pathology: the samples keep
            # both signs, so the gradient carries the right direction.  The gripper dimension is
            # left untouched (its mapping is u = (1 - a)/2 and it was already fixed by the
            # phase bias + exploration).
            pos_index = th.as_tensor(list(self.position_action_dims), device=biased.device)
            clipped_values = th.clamp(biased.index_select(1, pos_index), -1.0, 1.0)
            biased = biased.index_copy(1, pos_index, clipped_values)
        return biased

    def _distribution_from_latent(
        self, latent_pi: th.Tensor, obs: Any
    ) -> _DiagGaussianDistribution:
        """Build the DiagGaussian exactly as SB3 does, then apply the gripper bias."""
        mean_actions = self.action_net(latent_pi)
        mean_actions = self._apply_phase_bias(mean_actions, obs)
        return self.action_dist.proba_distribution(mean_actions, self.log_std)

    def forward(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """SB3 ActorCriticPolicy.forward with the phase bias added to the gripper mean."""
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        values = self.value_net(latent_vf)
        distribution = self._distribution_from_latent(latent_pi, obs)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def evaluate_actions(
        self, obs: Any, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        """SB3 ActorCriticPolicy.evaluate_actions with the phase bias applied."""
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._distribution_from_latent(latent_pi, obs)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(self, obs: Any) -> _DiagGaussianDistribution:
        """SB3 ActorCriticPolicy.get_distribution with the phase bias applied."""
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._distribution_from_latent(latent_pi, obs)

    def set_gripper_exploration(self, std: float) -> None:
        """Set only the gripper log-std entry to log(std); leave the other six dims."""
        std = float(std)
        if not np.isfinite(std) or std <= 0.0:
            raise ValueError("std must be finite and strictly positive")
        with th.no_grad():
            self.log_std[self.gripper_action_index] = _math.log(std)

    def set_position_exploration(self, std: float) -> None:
        """Set only the POSITION log-std entries to log(std); other dimensions untouched.

        log_std is a logarithmic parameterisation, so the value written is log(std)
        (log(1.5) = 0.4055), never std itself.
        """
        std = float(std)
        if not np.isfinite(std) or std <= 0.0:
            raise ValueError("std must be finite and strictly positive")
        with th.no_grad():
            for dim in self.position_action_dims:
                self.log_std[dim] = _math.log(std)

    def position_phase_bias(self) -> list:
        """Current (phase_dim, n_position_dims) position bias, for logging."""
        return self.position_bias.detach().cpu().numpy().round(6).tolist()

    def gripper_phase_bias(self) -> Dict[str, float]:
        """Return the current phase bias values as a small logging dictionary."""
        return {
            f"phase_{index}": float(self.phase_bias[index].detach().cpu().item())
            for index in range(self.phase_dim)
        }

