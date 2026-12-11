"""Sequential phase logic and curriculum reset specifications for M2.6c.

Why this module exists
----------------------
Stage 4b (M2.6b) measured a hard limitation: the 42-D observation does not tell the policy
WHICH sub-task it is currently supposed to do.  The state "object held ~100 mm from the goal at
carry height" is nearly identical whether the learner should (a) keep transporting, (b) finish
the XY alignment, or (c) start lowering, and the reward is a different function of the state in
each case.  Training a single policy on top of such an aliased signal produced the measured
debacle in docs/M2_6B_STAGE4B_RESULT.md: the policy descended early, drifted out of the goal,
and never opened the jaws.

This module adds the missing information as an explicit, PHYSICS-DERIVED phase and provides the
curriculum reset specifications.  Two hard rules:

1. The phase manager is a pure function of MEASURED state.  It never sees the future, never
   sees the action, and never commands the robot.  It only labels the state.
2. The phase transitions are what the physics did, not what a script wanted: grasp + lift
   before alignment, XY tolerance held for several steps before lowering, real object-pad
   contact before release.  Hysteresis bands stop the label from chattering between phases.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

import numpy as np

__all__ = [
    "PHASE_TRANSPORT", "PHASE_ALIGN", "PHASE_LOWER", "PHASE_RELEASE",
    "PHASE_DIM", "PHASE_NAMES", "PHASE_LABELS", "CURRICULUM_KINDS", "CURRICULUM_NAMES",
    "PhaseConfig", "PhaseManager", "phase_one_hot",
    "CURRICULUM_SPECS", "CurriculumSpec",
]

#: Phase 0 keeps the inherited transport behaviour; 1..3 are the new sub-skills.
PHASE_TRANSPORT = 0
PHASE_ALIGN = 1
PHASE_LOWER = 2
PHASE_RELEASE = 3
PHASE_DIM = 4
PHASE_NAMES = ("transport", "align_xy", "lower", "release")
#: Observation labels for the appended one-hot block (obs dim 42 -> 46).
PHASE_LABELS = ["phase_%d_%s" % (i, n) for i, n in enumerate(PHASE_NAMES)]

#: Curriculum reset kinds.  Kind 0 is the ORIGINAL full-task reset and is the only one used by
#: formal evaluation and by the demos.
CURRICULUM_NAMES = ("full", "grasp_xy", "grasp_lower", "grasp_release")
CURRICULUM_KINDS = {name: i for i, name in enumerate(CURRICULUM_NAMES)}


def phase_one_hot(phase: int, dtype=np.float32) -> np.ndarray:
    """One-hot phase indicator, shape (4,)."""
    p = int(phase)
    if not 0 <= p < PHASE_DIM:
        raise ValueError("phase must be in [0, %d], got %r" % (PHASE_DIM - 1, phase))
    e = np.zeros(PHASE_DIM, dtype=dtype)
    e[p] = 1.0
    return e


@dataclass(frozen=True)
class PhaseConfig:
    """Measured-state thresholds for the phase machine and its hysteresis bands."""

    # ---- transport -> align: grasped, lifted and inside the approach region
    align_enter_dist_m: float = 0.080
    align_abort_dist_m: float = 0.130      # align -> transport (wider than enter: hysteresis)
    lift_min_m: float = 0.050
    # ---- align -> lower: XY inside the frozen tolerance for several consecutive steps
    align_tol_m: float = 0.030             # == GOAL_TOL_XY_M, the frozen task tolerance
    align_hold_steps: int = 3
    # ---- lower -> align rollback when the XY wanders out (hysteresis above 0.030)
    lower_abort_dist_m: float = 0.045
    # ---- lower -> release: real object-pad contact, XY in tolerance, upright enough
    release_tilt_max_deg: float = 30.0
    release_z_tol_m: float = 0.020

    def as_dict(self) -> Dict[str, float]:
        return dict(self.__dict__)


class PhaseManager:
    """Measured-state phase machine with hysteresis.  No actions, no rewards, no futures.

    update() is called once per environment step with the status dict produced by
    Z1PickPlaceEnv._status() and returns the new phase index.  The manager is monotone in the
    sense that it only advances when the physics condition for the next sub-skill has actually
    been met, and it only falls back when the condition for the current one has clearly been
    lost (the abort thresholds sit outside the enter thresholds).
    """

    def __init__(self, cfg: PhaseConfig | None = None):
        self.cfg = cfg or PhaseConfig()
        self.phase = PHASE_TRANSPORT
        self.align_hold = 0            # consecutive steps inside the XY tolerance
        self.advances = 0              # number of forward transitions (diagnostics)
        self.rollbacks = 0             # number of backward transitions (diagnostics)
        self.history = [PHASE_TRANSPORT]

    def reset(self, phase: int = PHASE_TRANSPORT) -> int:
        self.phase = int(phase)
        self.align_hold = 0
        self.advances = 0
        self.rollbacks = 0
        self.history = [self.phase]
        return self.phase

    # ------------------------------------------------------------------ helpers
    def _held(self, st: Mapping[str, Any]) -> bool:
        return bool(st["in_gripper"] and st["both_pads_contact"])

    def _describe(self, st: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "held": self._held(st),
            "lift": float(st["lift"]),
            "goal_dist": float(st["goal_dist"]),
            "obj_z": float(np.asarray(st["obj_pos"])[2]),
            "tilt_deg": float(st["tilt_deg"]),
            "on_goal_pad": bool(st["on_goal_pad"]),
            "released": bool(st["released"]),
            "align_hold": int(self.align_hold),
        }

    # ------------------------------------------------------------------ update
    def update(self, st: Mapping[str, Any]) -> int:
        cfg = self.cfg
        d = self._describe(st)
        prev = self.phase

        if self.phase == PHASE_TRANSPORT:
            if (d["held"] and d["lift"] >= cfg.lift_min_m
                    and d["goal_dist"] <= cfg.align_enter_dist_m):
                self.phase = PHASE_ALIGN
                self.align_hold = 0

        elif self.phase == PHASE_ALIGN:
            if not d["held"] or d["goal_dist"] > cfg.align_abort_dist_m:
                self.phase = PHASE_TRANSPORT
                self.align_hold = 0
            else:
                self.align_hold = (self.align_hold + 1
                                   if d["goal_dist"] <= cfg.align_tol_m else 0)
                if self.align_hold >= cfg.align_hold_steps:
                    self.phase = PHASE_LOWER

        elif self.phase == PHASE_LOWER:
            if d["goal_dist"] > cfg.lower_abort_dist_m or not d["held"]:
                self.phase = PHASE_ALIGN
                self.align_hold = 0
            elif (d["on_goal_pad"] and d["goal_dist"] <= cfg.align_tol_m
                  and d["tilt_deg"] <= cfg.release_tilt_max_deg):
                self.phase = PHASE_RELEASE

        # PHASE_RELEASE is terminal for the phase machine: the episode either pays the terminal
        # reward (object resting at the goal) or fails.  Falling back would let the policy label
        # an open-jaw state as "lower" again and re-enter the reward that pays for closing.

        if self.phase > prev:
            self.advances += 1
        elif self.phase < prev:
            self.rollbacks += 1
        self.history.append(self.phase)
        return self.phase

    def summary(self) -> Dict[str, Any]:
        return {
            "phase": int(self.phase),
            "phase_name": PHASE_NAMES[int(self.phase)],
            "advances": int(self.advances),
            "rollbacks": int(self.rollbacks),
            "n_updates": int(len(self.history) - 1),
            "phase_visits": {PHASE_NAMES[i]: int(sum(1 for p in self.history if p == i))
                             for i in range(PHASE_DIM)},
        }


@dataclass(frozen=True)
class CurriculumSpec:
    """One curriculum reset distribution.

    xy_m:    (low, high) radius of the random XY offset from the goal, metres
    z_m:     (low, high) object-centre height above the goal resting height, metres
    xy_jitter_m: uniform +- jitter on the object xy after the offset is applied
    phase:   the phase the episode starts in
    step_cap: episode length cap for this curriculum (env steps)
    bonus:   one-shot payment when the sub-skill condition is measured
    """

    name: str
    phase: int
    xy_m: Tuple[float, float]
    z_m: Tuple[float, float]
    xy_jitter_m: float
    step_cap: int
    bonus: float
    description: str
    #: M2.6D: the state builder must verify REAL object-to-goal-pad contact before the episode
    #: starts (used by the release curriculum, which must learn to release from a real
    #: post-lowering contact state instead of an idealised hovering one).
    require_contact: bool = False


#: Reset distributions.  The XY offsets deliberately span 40-110 mm: the stage-3 checkpoint
#: measures 20-30 mm on its held-out seeds, so these offsets are OUTSIDE what the inherited
#: skill solves and force the align sub-skill to be learned rather than inherited.
CURRICULUM_SPECS: Dict[str, CurriculumSpec] = {
    "grasp_xy": CurriculumSpec(
        name="grasp_xy", phase=PHASE_ALIGN,
        xy_m=(0.040, 0.110), z_m=(0.200, 0.320), xy_jitter_m=0.0,
        step_cap=150, bonus=15.0,
        description="object already grasped at carry height, 40-110 mm from the goal xy"),
    "grasp_lower": CurriculumSpec(
        name="grasp_lower", phase=PHASE_LOWER,
        xy_m=(0.0, 0.0), z_m=(0.020, 0.330), xy_jitter_m=0.010,
        step_cap=150, bonus=15.0,
        description="object already grasped above the goal pad, xy at goal +-10 mm jitter"),
    "grasp_release": CurriculumSpec(
        name="grasp_release", phase=PHASE_RELEASE,
        xy_m=(0.0, 0.0), z_m=(0.002, 0.008), xy_jitter_m=0.006,
        step_cap=120, bonus=25.0, require_contact=True,
        description="object already grasped, lowered onto the goal pad by physics, jaws still "
                    "closed (verified real contact)"),
}
