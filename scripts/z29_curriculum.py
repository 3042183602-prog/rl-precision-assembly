"""M2.9 curriculum environments: hand the task over to the LEARNED policy part-way through.

WHY THIS EXISTS.  M2.8 measured why behaviour cloning stalls on this task:
  * the scripted expert inserts 30/30 nominal and 30/30 pose-DR;
  * BC (val MAE 0.040) and four DAgger rounds score 0/30 in BOTH conditions and never reach depth 0;
  * the students grasp, lift and carry 30/30, so only the INSERTION sub-skill is missing;
  * PPO fine-tuned on the full task from the student stayed 0/8 for 122880 steps, because within a
    700-step episode only a handful of steps are spent at the insertion decision.

M2.9 therefore trains the insertion sub-skill directly and widens the start state only after the
sub-skill is solved (classic reset-distribution curriculum).

NO STATE IS TELEPORTED.  A "handoff" reset simply runs the scripted expert with real physics until
the episode reaches the named phase, then hands control to the learned policy:

    handoff="insert"     the peg is grasped, lifted, transported and hovering over the bore
    handoff="over_hole"  as above but the fine alignment has not started
    handoff="lift"       the peg is grasped and lifted
    handoff="grasp"      the jaws have just closed on the peg
    handoff=None         the real reset (trained last, and the only setting used for the final report)

The success predicate, the dynamics and the observation are the M2.8 ones, untouched; the expert is
only a reset-distribution generator, never part of the executed policy.
"""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np

from z28_peg_env import Z28PegHoleEnv
from z28_expert import PegExpertLabeler
from z28_pipeline import make_env

#: phases of the expert that may be used as a handoff point
HANDOFF_PHASES = ("insert", "over_hole", "lift", "grasp", "stall")

#: M2.10: the CARRY student parks the peg ~1.6 mm above the plate and 1.6-11 mm off the bore axis,
#: which is far outside the expert hover the M2.9 insert skill was trained on (10 mm above the plate).
#: A "stall" handoff reproduces exactly that deployment state by running the frozen carry student
#: until its tip error stops improving, so the insert skill can be trained where it actually has to act.
CARRY_STUDENT_PATH = "results/z28/dagger/round03/student_dagger_r3.pt"
STALL_STEPS = 6


class Z29HandoffEnv(gym.Wrapper):
    """M2.8 peg task with a curriculum start state plus dense insertion shaping for RL."""

    def __init__(self, handoff: Optional[str] = "insert", max_steps: int = 250,
                 dr: bool = True, shaping: bool = True, handoff_extra_max: int = 0,
                 handoff_extra_min: int = 0) -> None:
        base = make_env(dr=dr)                      # upright 120 mm peg, 2.5 mm chamfer
        super().__init__(base)
        if handoff is not None and handoff not in HANDOFF_PHASES:
            raise ValueError("handoff must be one of %s or None" % (HANDOFF_PHASES,))
        self.handoff = handoff
        self.max_steps = int(max_steps)
        self.shaping = bool(shaping)
        #: after reaching the handoff phase, keep running the expert for k ~ U{0..handoff_extra_max}
        #: extra steps.  This is an IN-STAGE start-state curriculum: at k = 0 the peg tip is 5-6 mm
        #: off the bore axis (the expert's over_hole exit condition), at large k the expert's slow
        #: alignment has already brought it within 1-2 mm, so the learner first sees insertions that
        #: are nearly solved and the start state is widened as it improves.  All of it is real
        #: physics - nothing is teleported.
        self.handoff_extra_max = int(handoff_extra_max)
        self.handoff_extra_min = int(min(handoff_extra_min, self.handoff_extra_max))
        self._t = 0
        self._prev_depth = 0.0
        self._warmup_phase = ""
        self._phi = 0.0
        self._handoff_extra = 0
        self._carry = None

    # ------------------------------------------------------------------ helpers
    @property
    def base(self) -> Z28PegHoleEnv:
        return self.env

    def _expert_warmup(self, target: str, lab: Optional[PegExpertLabeler] = None
                       ) -> Tuple[np.ndarray, Dict]:
        """Run the scripted expert with real physics until it reaches the target phase.

        The SAME labeler instance must be reused for any extra steps: constructing a new one calls
        its reset(), which recomputes the grasp targets from wherever the peg currently is (inside
        the gripper, already over the bore) and drags the arm back to a nonsense pose - measured as
        a handoff with the peg tip 60-285 mm off the axis instead of 1-6 mm.
        """
        lab = lab if lab is not None else PegExpertLabeler(self.base)
        obs = self.base._observe()
        info: Dict = dict(self.base.info_reset)
        reached = ""
        for _ in range(400):
            action, meta = lab.label(self.base)
            obs, _reward, term, trunc, info = self.base.step(action)
            reached = meta["phase"]
            if reached == target or term or trunc:
                break
        self._warmup_phase = reached
        return obs, info

    def _student_stall_warmup(self, seed: Optional[int]) -> Tuple[np.ndarray, Dict]:
        """Run the FROZEN carry student until its tip error stalls, then hand over.

        This is the deployment distribution of the insert skill: the student brings the peg to the
        bore, parks ~1.6 mm above the plate (measured) and stops improving.  Real physics throughout -
        the student's own actions produce the state, nothing is written.
        """
        from z28_pipeline import load_student, make_policy
        if self._carry is None:
            self._carry = make_policy(load_student(CARRY_STUDENT_PATH))
        obs = self.base._observe()
        best, stall = 1e9, 0
        info: Dict = {}
        # the student needs ~20 low-level steps just to reach and close on the peg before its carry
        # can stall, so the loop bound has to cover reach + grasp + carry
        for _ in range(80):
            st = self.base._status()
            tip = float(np.linalg.norm(self.base.peg_tip_xy() - self.base.hole_xy))
            held = bool(st["in_gripper"]) and float(st["opening_m"]) < 0.045
            # the tip-error stall only means anything once the peg has actually been LIFTED off the
            # table: during the approach the error plateaus for long stretches and would otherwise
            # be mistaken for the carry stall (measured: handoff at tip 193 mm, peg still on the table)
            lifted = float(st["peg_pos"][2]) > float(self.base.plate_top_z) + 0.03
            if not lifted:
                stall = 0
            elif tip < best - 2e-4:
                best, stall = tip, 0
            else:
                stall += 1
            near_hole = tip <= 0.030          # only a peg that has reached the bore can "stall"
            if held and lifted and near_hole and (tip <= 0.006 or stall >= STALL_STEPS):
                break
            obs, _r, term, trunc, info = self.base.step(self._carry(obs))
            if term or trunc:
                break
        self._warmup_phase = "stall"
        return obs, dict(info)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        options = dict(options or {})
        jitter = options.pop("peg_jitter", 1.0 if self.base.domain_randomisation else 0.0)
        obs, info = self.base.reset(seed=seed, options={"peg_jitter": jitter, **options})
        self._handoff_extra = 0
        if self.handoff == "stall":
            obs, info = self._student_stall_warmup(seed)
        elif self.handoff is not None:
            lab = PegExpertLabeler(self.base)
            obs, info = self._expert_warmup(self.handoff, lab)
            if self.handoff_extra_max > 0:
                rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
                extra = int(rng.integers(self.handoff_extra_min, self.handoff_extra_max + 1))
                for _ in range(extra):
                    action, _meta = lab.label(self.base)
                    obs, _r, term, trunc, info = self.base.step(action)
                    if term or trunc:
                        break
                self._handoff_extra = extra
        # the learned policy gets its own step budget, counted from the handoff
        self.base._steps = 0
        self._t = 0
        st = self.base._status()
        self._prev_depth = float(st["insert_depth_m"])
        self._phi = self._potential()
        info = dict(info)
        info.update({"handoff": self.handoff or "full", "warmup_phase": self._warmup_phase,
                     "handoff_extra": self._handoff_extra,
                     "handoff_tip_err_mm": 1000.0 * float(
                         np.linalg.norm(self.base.peg_tip_xy() - self.base.hole_xy)),
                     "handoff_depth_mm": 1000.0 * self._prev_depth})
        return obs, info

    def _potential(self) -> float:
        """Potential of the insertion state: how close the HELD peg's tip is to being seated.

        phi = -tip_err - max(0, BORE_DEPTH - depth) while the peg is actually held in the jaws, and a
        flat floor of -0.50 otherwise.

        The floor is not cosmetic.  With the potential defined on the peg tip alone, DROPPING the peg
        paid: a tumbling peg sweeps its tip across the bore, so phi "improved" by 0.09 m in one step
        and the reward spiked +9.27 exactly when the peg had been flung away (measured).  Once the
        peg is out of the jaws there is no insertion state left to improve, so the potential is
        pinned to a floor and the release-before-insertion action gets an explicit penalty.
        """
        st = self.base._status()
        held = bool(st["in_gripper"]) and float(st["opening_m"]) < 0.045
        if not held:
            # Floor chosen by MEASUREMENT, not taste: an inserted-and-released peg is worth about
            # +10 (5 here + 5 in the base env) and the typical held potential is -0.005, so a floor
            # of -0.03 makes a dropped peg cost ~2.5 - worse than failing to insert, but far CHEAPER
            # than the +10 pay-off.  At -0.50 the drop cost ~50 and PPO converged to the safe
            # behaviour: hover forever, never descend (measured: 0/6 with depth 0 for 60k steps).
            return -0.03
        tip_err = float(np.linalg.norm(self.base.peg_tip_xy() - self.base.hole_xy))
        depth = float(st["insert_depth_m"])
        # a tilted peg cannot enter the bore even with a small tip error (the bore mouth needs
        # tilt <= ~3 deg at this clearance), so the potential carries a small tilt term as well;
        # 0.005 m per radian makes a 10 deg lean worth 0.9 mm of tip error
        tilt = float(np.radians(st["tilt_deg"]))
        return -tip_err - max(0.0, 0.020 - depth) - 0.005 * tilt

    def step(self, action):
        obs, reward, terminated, truncated, info = self.base.step(action)
        st = self.base._status()
        depth = float(st["insert_depth_m"])
        shape = 0.0
        if self.shaping:
            # potential-based shaping (policy-invariant, cannot be farmed by hovering) plus a
            # terminal bonus for actually leaving the peg standing in the bore
            phi = self._potential()
            shape = 100.0 * (phi - self._phi)
            self._phi = phi
            if st["released"] and st["pad_clear"] and depth >= 0.012:
                shape += 10.0
            # releasing before the peg is in the bore only destroys the attempt
            if float(action[6]) > -0.3 and depth < 0.012:
                shape -= 0.05
            # a peg that left the jaws without being inserted earns nothing further
            if (not st["in_gripper"]) and depth < 0.012:
                shape -= 0.02
        self._prev_depth = depth
        self._t += 1
        truncated = bool(truncated or (not terminated and self._t >= self.max_steps))
        info = dict(info)
        info["handoff"] = self.handoff or "full"
        return obs, float(reward) + shape, terminated, truncated, info

    def set_handoff(self, handoff: Optional[str]) -> None:
        self.handoff = handoff


def make_handoff_env(handoff: Optional[str] = "insert", max_steps: int = 250, dr: bool = True,
                     shaping: bool = True, handoff_extra_max: int = 0,
                     handoff_extra_min: int = 0) -> Z29HandoffEnv:
    return Z29HandoffEnv(handoff=handoff, max_steps=max_steps, dr=dr, shaping=shaping,
                         handoff_extra_max=handoff_extra_max, handoff_extra_min=handoff_extra_min)


#: step budgets per curriculum stage
STAGE_DEFAULTS = {
    #: first stage: the expert has already done most of the alignment (tip 0.2-1.5 mm off the axis),
    #: so only the descent and the release are left to learn
    "insert_near": {"max_steps": 160, "handoff_extra_min": 25, "handoff_extra_max": 40},
    #: graded widening of the start state: the lateral error the learner must close grows stage by stage
    "insert_mid": {"max_steps": 180, "handoff_extra_min": 12, "handoff_extra_max": 30},
    "insert": {"max_steps": 200, "handoff_extra_min": 0, "handoff_extra_max": 20},
    #: M2.10: hand over from the carry student's own stall state (deployment distribution)
    "stall": {"max_steps": 240, "handoff_extra_min": 0, "handoff_extra_max": 0},
    "over_hole": {"max_steps": 250, "handoff_extra_max": 0},
    "lift": {"max_steps": 320, "handoff_extra_max": 0},
    "grasp": {"max_steps": 400, "handoff_extra_max": 0},
    "full": {"max_steps": 500, "handoff_extra_max": 0},
}


def stage_env(name: str, dr: bool = True) -> Z29HandoffEnv:
    """Build a stage env by name (insert | over_hole | lift | grasp | full)."""
    key = name if name in STAGE_DEFAULTS else "full"
    handoff = ("insert" if key in ("insert_near", "insert_mid")
               else ("stall" if key == "stall" else (None if key == "full" else key)))
    cfg = STAGE_DEFAULTS[key]
    return make_handoff_env(handoff, cfg["max_steps"], dr=dr,
                            handoff_extra_max=cfg.get("handoff_extra_max", 0),
                            handoff_extra_min=cfg.get("handoff_extra_min", 0))


if __name__ == "__main__":       # tiny sanity report, no training
    for name in ("insert", "over_hole", "lift", "grasp", "full"):
        env = stage_env(name, dr=True)
        for seed in (0, 1):
            obs, info = env.reset(seed=seed)
            print("%-9s seed %d  handoff %-9s reached %-9s tip %.1f mm depth %.1f mm obs %s"
                  % (name, seed, info["handoff"], info["warmup_phase"],
                     info["handoff_tip_err_mm"], info["handoff_depth_mm"], obs.shape))
        env.close()
