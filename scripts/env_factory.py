"""Shared env construction so every script builds the task identically."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from h1_assembly.dr import DRConfig, preset  # noqa: E402
from h1_assembly.env import EnvConfig, H1AssemblyEnv  # noqa: E402


def make_env(level: str = "L0", variant: str = "chamfer", dr="none",
             obs_vision: bool = False, max_steps: int = 150, seed: int | None = None,
             render_mode: str | None = None,
             start_height_m: float | None = None,
             reward_version: str = "R5",
             obs_mask: tuple = ()) -> H1AssemblyEnv:
    if isinstance(dr, str):
        dr = preset(dr)
    if dr is not None and not isinstance(dr, DRConfig):
        dr = DRConfig.from_dict(dr)
    cfg = EnvConfig(level=level, variant=variant, max_steps=max_steps,
                    obs_vision=obs_vision, seed=seed, dr=dr, render_mode=render_mode,
                    reward_version=reward_version, obs_mask=tuple(obs_mask))
    if start_height_m is not None:
        cfg.start_height_m = float(start_height_m)
    return H1AssemblyEnv(cfg)


def make_vec_env(level: str, variant: str, dr, n_envs: int, seed: int,
                 obs_vision: bool = False, max_steps: int = 150, subproc: bool = True,
                 start_height_m: float | None = None, reward_version: str = "R5"):
    """Vectorised env factory for SB3. Each worker gets its own seed stream."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    def _thunk(rank: int):
        def _init():
            e = make_env(level=level, variant=variant, dr=dr, obs_vision=obs_vision,
                         max_steps=max_steps, seed=seed + rank,
                         start_height_m=start_height_m, reward_version=reward_version)
            e.reset(seed=seed + rank)
            return e
        return _init

    thunks = [_thunk(i) for i in range(int(n_envs))]
    if subproc and n_envs > 1:
        vec = SubprocVecEnv(thunks, start_method="forkserver")
    else:
        vec = DummyVecEnv(thunks)
    # SB3 only wraps a NON-VecEnv with Monitor, so an externally built VecEnv gets no
    # episode statistics unless it is wrapped here. Without this, rollout/ep_rew_mean
    # is never logged and there is no training curve at all.
    return VecMonitor(vec)
