"""M2.10 hierarchical policy: a high level decides WHEN to carry, insert, or retreat.

Both low-level skills are FROZEN (no gradients, no retraining here):
  * carry  - the M2.7/2.8 DAgger student (grasp, lift, transport)          results/z28/dagger/round03
  * insert - the M2.9 learned insertion sub-skill                          results/z29/insert_dagger2

The high level chooses one of three options and the option runs until its own termination or a fixed
horizon; the choice is a DISCRETE decision over a 3-action space:

    carry   - execute the frozen carry student, up to OPTION_STEPS low-level steps
    insert  - execute the frozen insert skill, up to OPTION_STEPS low-level steps
    retreat - measured primitive: lift the TCP 28 mm with the jaws closed (stall recovery)

This replaces the M2.9 hand-coded latch ("hand over when the tip is within 6 mm") with a learned
decision, which is the point of M2.10: the robot has to decide itself whether to keep aligning, start
descending, or back off and retry.

Nothing is teleported and no object state is written: every option executes real physics, the success
predicate is the M2.8 one, and the expert never acts - it only produced the labels used to train the
frozen skills in M2.8/M2.9.
"""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces

th.set_num_threads(1)

from z29_curriculum import make_handoff_env
from z29_insert_dagger import InsertNet, policy_from
from z28_pipeline import load_student, make_policy

OPTIONS = ("carry", "insert", "retreat")
OPTION_INDEX = {name: i for i, name in enumerate(OPTIONS)}
OPTION_STEPS = 20          # low-level steps per option (0.8 s of control at 25 Hz)
RETREAT_STEPS = 8          # the retreat primitive is shorter than a full option
RETREAT_UP_RATE = 0.35     # a[2] during retreat: 0.35 x 10 mm/step = 3.5 mm/step -> 28 mm total
HI_OBS_DIM = 43 + len(OPTIONS) + 1

CARRY_STUDENT = "results/z28/dagger/round03/student_dagger_r3.pt"
INSERT_SKILL = "results/z29/insert_dagger2/final_insert_skill.pt"


def load_low_level(carry_path: str = CARRY_STUDENT, insert_path: str = INSERT_SKILL):
    """Load both frozen skills once (deterministic policies, gradients disabled)."""
    carry = make_policy(load_student(carry_path))
    net = InsertNet()
    net.load_state_dict(th.load(insert_path, map_location="cpu")["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return carry, policy_from(net)


class HierOptionEnv(gym.Env):
    """Option-level view of the M2.8/M2.9 peg task for a discrete high-level policy."""

    metadata = {"render_modes": []}

    def __init__(self, stage: str = "full", dr: bool = True, option_steps: int = OPTION_STEPS,
                 carry_path: str = CARRY_STUDENT, insert_path: str = INSERT_SKILL) -> None:
        super().__init__()
        self.stage = stage
        self.dr = bool(dr)
        self.option_steps = int(option_steps)
        self.inner = make_handoff_env(None if stage == "full" else
                                      ("insert" if stage.startswith("insert") else stage),
                                      max_steps=600, dr=dr, shaping=False)
        self.carry, self.insert = load_low_level(carry_path, insert_path)
        self.observation_space = spaces.Box(-np.inf, np.inf, (HI_OBS_DIM,), np.float32)
        self.action_space = spaces.Discrete(len(OPTIONS))
        self._prev_phi = 0.0
        self._last_option = 0
        self._option_t = 0.0

    # ------------------------------------------------------------------ helpers
    @property
    def base(self):
        return self.inner.base

    def _phi(self) -> float:
        st = self.base._status()
        held = bool(st["in_gripper"]) and float(st["opening_m"]) < 0.045
        if not held:
            return -0.03
        tip = float(np.linalg.norm(self.base.peg_tip_xy() - self.base.hole_xy))
        depth = float(st["insert_depth_m"])
        tilt = float(np.radians(st["tilt_deg"]))
        return -tip - max(0.0, 0.020 - depth) - 0.005 * tilt

    def _hi_obs(self, obs43: np.ndarray) -> np.ndarray:
        onehot = np.zeros(len(OPTIONS), np.float32)
        onehot[int(self._last_option)] = 1.0
        return np.concatenate([np.asarray(obs43, np.float32), onehot,
                               np.array([self._option_t / self.option_steps], np.float32)])

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        obs, info = self.inner.reset(seed=seed, options=options)
        self._prev_phi = self._phi()
        self._last_option = 0
        self._option_t = 0.0
        return self._hi_obs(obs), dict(info)

    def _option_action(self, option: int, obs: np.ndarray, k: int) -> np.ndarray:
        if option == OPTION_INDEX["carry"]:
            return self.carry(obs)
        if option == OPTION_INDEX["insert"]:
            return self.insert(obs)
        action = np.zeros(7, np.float32)          # retreat: straight up, jaws closed
        action[2] = RETREAT_UP_RATE
        action[6] = -1.0
        return action

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        option = int(action)
        budget = RETREAT_STEPS if option == OPTION_INDEX["retreat"] else self.option_steps
        terminated, truncated, info = False, False, {}
        low = self.base._observe()
        used = 0
        dropped = False
        for k in range(budget):
            a = self._option_action(option, low, k)
            low, r, terminated, truncated, info = self.inner.step(a)
            used += 1
            st = self.base._status()
            held = bool(st["in_gripper"]) and float(st["opening_m"]) < 0.045
            if (not held) and float(st["insert_depth_m"]) < 0.012:
                dropped = True
            if terminated or truncated:
                break
        phi = self._phi()
        reward = 100.0 * (phi - self._prev_phi)
        self._prev_phi = phi
        reward -= 0.05 * used / self.option_steps          # small time cost per option
        if dropped:
            reward -= 1.0                                  # the attempt was destroyed
        if bool(info.get("success")):
            reward += 10.0
        self._last_option = option
        self._option_t = float(used)
        info = dict(info)
        info.update({"option": OPTIONS[option], "option_steps": used, "dropped": dropped,
                     "phi": phi})
        return self._hi_obs(low), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.inner.close()


def make_hier_env(stage: str = "full", dr: bool = True, option_steps: int = OPTION_STEPS) -> HierOptionEnv:
    return HierOptionEnv(stage=stage, dr=dr, option_steps=option_steps)
