"""Versioned reward functions for the H1 peg-in-hole MDP.

Why this module exists: round 1 produced three reward versions that each looked
reasonable and each failed differently, and the failing versions were only visible as
a diff in env.py. They are preserved here as EXECUTABLE code (R1/R2/R3, plus R4 the
last round-1 variant) so that the bad versions can be unit tested and replayed, and so
that the claim "success pays more than every exploit" is a test rather than a sentence.

R5 is the fixed version used for the recovery training. Physical meaning of each term:
  lateral_m  distance from the peg TIP to the bore axis, measured in the mouth plane [m]
  tilt_deg   angle between the peg axis and the bore axis [deg]
  depth_m    peg tip below the bore mouth plane, clamped at >= 0 [m]
  height_m   peg tip ABOVE the mouth plane, clamped at >= 0 [m]
  in_bore    peg shaft radially inside the bore (+0.5 mm tolerance)

Shaping is potential based (Ng, Harada & Russell 1999): F(s,s') = gamma*Phi(s') - Phi(s).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RState:
    """Everything a reward function may look at, in SI units."""
    lateral_m: float = 0.0
    tilt_deg: float = 0.0
    depth_m: float = 0.0
    raw_depth_m: float = 0.0
    height_m: float = 0.0
    in_bore: bool = False
    usable_depth_m: float = 0.020
    force_n: float = 0.0
    peak_force_n: float = 0.0
    penetration_m: float = 0.0
    action: np.ndarray = field(default_factory=lambda: np.zeros(6))
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(6))
    success: bool = False
    terminated: bool = False
    truncated: bool = False
    term_reason: str = "running"


DESTRUCTIVE_SOME = ("penetration", "depth_overshoot", "unsafe_force")
DESTRUCTIVE_ALL = DESTRUCTIVE_SOME + ("tilt_collapse", "peg_lost")


class RewardBase:
    name = "base"
    gamma = 0.99
    success_bonus = 50.0
    time_penalty = -0.02
    force_penalty_gain = 0.002
    force_free_n = 5.0
    force_penalty_cap = 5.0
    impact_penalty = -1.0
    impact_force_n = 40.0
    smoothness_penalty = 0.01
    destructive_penalty = 0.0
    destructive_reasons = ()

    def __init__(self):
        self.prev_phi = 0.0
        self.reset()

    def reset(self, st: RState | None = None):
        self.prev_phi = self.potential(st) if st is not None else 0.0
        self._crossed = set()
        self.last_breakdown: dict = {}

    def potential(self, st: RState) -> float:
        raise NotImplementedError

    def step_bonus(self, st: RState) -> float:
        """One-off bonuses that need per-episode memory (sub-goals, success)."""
        b = 0.0
        if st.success:
            b += self.success_bonus
        return b

    def _smoothness(self, st: RState) -> float:
        da = np.asarray(st.action, dtype=float) - np.asarray(st.prev_action, dtype=float)
        return self.smoothness_penalty * float(np.sum(da ** 2))

    def step_cost(self, st: RState) -> float:
        c = self.time_penalty
        if st.force_n > self.force_free_n:
            pen = self.force_penalty_gain * (st.force_n - self.force_free_n) ** 2
            c -= min(pen, self.force_penalty_cap)
        if st.peak_force_n > self.impact_force_n:
            c += self.impact_penalty
        c -= self._smoothness(st)
        return c

    def termination_cost(self, st: RState) -> float:
        if st.terminated and st.term_reason in self.destructive_reasons:
            return self.destructive_penalty
        return 0.0

    def step(self, st: RState):
        phi = self.potential(st)
        shaping = self.gamma * phi - self.prev_phi
        self.prev_phi = phi
        bonus = self.step_bonus(st)
        cost = self.step_cost(st)
        term = self.termination_cost(st)
        total = shaping + bonus + cost + term
        self.last_breakdown = {"shaping": shaping, "bonus": bonus, "cost": cost,
                               "termination": term, "total": total, "phi": phi}
        return total, self.last_breakdown


class RewardR1(RewardBase):
    """ROUND-1 v1 (runs: smoke_ppo, ppo_curriculum_s0, ppo_strong_dr_s2).

    ERROR 1  the depth term is UNBOUNDED: depth_m keeps growing past the bore floor,
             so forcing the peg through the fixture is progressively rewarded. This is
             the 300k-step run whose reward climbed to -2.3 while 10/10 evaluations
             ended in depth_overshoot.
    ERROR 2  no vertical guidance other than depth, and depth only counts while
             in_bore, so nothing tells the policy to come DOWN.
    ERROR 3  no penalty for any destructive ending.
    """
    name = "R1_uncapped_depth_no_destructive"
    destructive_penalty = 0.0
    destructive_reasons = ()

    def potential(self, st: RState) -> float:
        phi = -1.0 * (st.lateral_m / 0.02) - 0.5 * (st.tilt_deg / 20.0)
        if st.in_bore:
            phi += 3.0 * (max(0.0, st.depth_m) / 0.015)
        return float(phi)


class RewardR2(RewardBase):
    """ROUND-1 v2 (runs: ppo_flat_L0_v5, ppo_curriculum_v3).

    FIXED  depth capped at 0.017 m.
    ERROR  -10 applies only to penetration / depth_overshoot / unsafe_force, so
           tilt_collapse and peg_lost are free. "Fall over quickly" then escapes the
           time penalty: reward reached -0.92 with 10/10 tilt_collapse.
    ERROR  still no vertical guidance term.
    """
    name = "R2_depth_capped_destructive10_some"
    destructive_penalty = -10.0
    destructive_reasons = DESTRUCTIVE_SOME
    depth_cap_m = 0.017

    def potential(self, st: RState) -> float:
        phi = -1.0 * (st.lateral_m / 0.02) - 0.5 * (st.tilt_deg / 20.0)
        if st.in_bore:
            phi += 3.0 * (min(max(0.0, st.depth_m), self.depth_cap_m) / 0.015)
        return float(phi)


class RewardR3(RewardR2):
    """ROUND-1 v3 (runs: ppo_flat_L0_v4, ppo_curriculum_v4 - both crashed mid-run).

    FIXED  every destructive ending now costs -10.
    ERROR  -10 is large next to a +50 success bonus the policy cannot reach yet, so the
           expected value of trying to descend is negative and hovering becomes
           optimal. This is the direct cause of the measured mean a_z = +0.57 climb
           with depth pinned at 0.00 mm.
    """
    name = "R3_destructive10_all_endings"
    destructive_reasons = DESTRUCTIVE_ALL


class RewardR4(RewardBase):
    """ROUND-1 v4 (runs: ppo_flat_L0_v7, ppo_curriculum_v7, ppo_low_L0_v8).

    FIXED  a vertical approach term was added and the destructive penalty cut to -3.
    ERROR  the approach term is a 3-D distance, so it is dominated by whatever lateral
           excursion the policy makes, and it is already near its maximum at reset
           because the peg starts centred. With no intermediate goal, and -3 still
           competing with a +50 that is never reached, 10/10 evaluations were timeout.
    """
    name = "R4_capped_plus_approach_destructive3"
    destructive_penalty = -3.0
    destructive_reasons = DESTRUCTIVE_ALL
    depth_cap_m = 0.017
    w_approach = 2.0
    approach_scale_m = 0.050

    def potential(self, st: RState) -> float:
        phi = -1.0 * (st.lateral_m / 0.02) - 0.5 * (st.tilt_deg / 20.0)
        if st.in_bore:
            phi += 3.0 * (min(max(0.0, st.depth_m), self.depth_cap_m) / 0.015)
        d_appr = float(np.hypot(st.lateral_m, st.height_m))
        phi += -self.w_approach * min(d_appr, self.approach_scale_m) / self.approach_scale_m
        return float(phi)


class RewardR5(RewardBase):
    """FIXED reward for the recovery round. Four changes, each with a stated reason.

    FIX 1  the approach term uses the VERTICAL height above the mouth only. Lateral is
           already its own term, so folding it in double counted it and let random
           lateral wander look like progress.
    FIX 2  NO termination penalty. With correct potential shaping a bad ending already
           forfeits the future potential gain; adding -3/-10 on top made "try and
           fail" worse than "hover", which is exactly the trap that produced the
           climb-and-hover policy.
    FIX 3  SUB-GOAL bonuses at depth crossings 3/6/9/12 mm (+2 each, once per episode).
           This is the ladder that makes success discoverable: real insertion progress
           pays long before the +50 becomes reachable.
    FIX 4  the contact-force penalty is CAPPED at 5.0 so a violent contact is
           discouraged but cannot dominate the return.

    Anti-exploit invariants (unit tested in scripts/reward_tests.py):
      depth beyond the bore floor earns nothing; a floor overshoot ends the episode
      with no bonus; depth is credited only while the shaft is inside the bore; the
      success bonus requires the full geometric criterion including no penetration;
      hovering collects only the negative time penalty and never a sub-goal.
    """
    name = "R5_fixed"
    # FIX 5: shaping uses gamma = 1.0, not the RL discount. With gamma < 1 the shaping
    # telescopes to gamma^T*Phi_T - Phi_0, which REFUNDS Phi_0 to an agent that simply
    # survives to the time limit: the hover trajectory measured +0.66 return, i.e.
    # doing nothing was profitable. With gamma = 1 the sum telescopes exactly to
    # Phi_T - Phi_0 = 0 for hovering, so hover earns only the negative step costs.
    gamma = 1.0
    destructive_penalty = 0.0
    destructive_reasons = ()
    depth_cap_m = 0.016
    w_approach = 1.5
    height_scale_m = 0.070
    subgoal_depths_m = (0.003, 0.006, 0.009, 0.012)
    subgoal_bonus = 2.0
    time_penalty = -0.01

    def potential(self, st: RState) -> float:
        phi = -1.0 * (st.lateral_m / 0.02)
        phi += -0.5 * (st.tilt_deg / 20.0)
        if st.in_bore:
            phi += 3.0 * (min(max(0.0, st.depth_m), self.depth_cap_m) / 0.015)
        phi += -self.w_approach * min(max(0.0, st.height_m), self.height_scale_m) / self.height_scale_m
        return float(phi)

    def step_bonus(self, st: RState) -> float:
        b = super().step_bonus(st)
        if st.in_bore and st.term_reason != "penetration":
            for thr in self.subgoal_depths_m:
                key = "d%.4f" % thr
                if st.depth_m >= thr and key not in self._crossed:
                    self._crossed.add(key)
                    b += self.subgoal_bonus
        return b




class RewardR6(RewardBase):
    """SEARCH-phase reward (MILESTONE 2). R5 is left untouched; this is a separate
    version so the frozen L0 checkpoint stays comparable.

    R6 = R5 structure + three changes, two of which fix the discount bookkeeping:

    FIX A (discount consistency). PPO runs with gamma = 0.99, but R5 shapes with
          gamma = 1.0. Potential-based shaping is policy invariant only when the
          shaping discount equals the return discount, so the pair is inconsistent.
          R6 uses gamma = 0.99 to match PPO.
    FIX B (terminal potential). With gamma matched, the shaped return telescopes to
          gamma^T * Phi_T - Phi_0. If Phi_T is kept, an episode that merely SURVIVES
          longer keeps more potential and the return depends on episode length, which
          is the same refund artefact that made hovering profitable under R4 (measured
          +0.66). R6 forces Phi(terminal) = 0, so the shaped return is exactly -Phi_0
          for every policy and the comparison across episode lengths is clean.
    NEW  (blocked-descent penalty). The MILESTONE-2 failure mode is: lateral offset
          exceeds the clearance, the peg rests on the block, and the policy keeps
          pressing down (measured: 5.04-5.22 mm lateral against a 5 mm clearance,
          penetration 2.2-2.6 mm, terminated by the penetration guard). R6 charges a
          small penalty for commanding downward motion while NOT inside the bore and
          already in contact, which is precisely the "blind push" behaviour.

    Everything else (sub-goal ladder, capped force penalty, success-only +50,
    no explicit termination fine) is inherited from R5 unchanged.
    """
    name = "R6_search"
    gamma = 0.99
    destructive_penalty = 0.0
    destructive_reasons = ()
    depth_cap_m = 0.016
    w_approach = 1.5
    height_scale_m = 0.070
    subgoal_depths_m = (0.003, 0.006, 0.009, 0.012)
    subgoal_bonus = 2.0
    time_penalty = -0.01
    # blocked-descent penalty
    blocked_descend_action: float = -0.2
    blocked_contact_force_n: float = 3.0
    blocked_penalty: float = -0.5

    def potential(self, st: RState) -> float:
        # The approach term is written w*(1 - h/h_scale) rather than -w*h/h_scale.
        # The two differ only by the constant w, but that constant matters: with
        # Phi(reset) = -w and Phi(terminal) = 0 the shaped return of ANY episode is
        # -Phi_0 = +w, so hovering was refunded +1.5 and measured +2.44 (positive).
        # Anchoring the approach term at 0 in the start state gives Phi(reset) = 0, so
        # a do-nothing episode earns exactly 0 shaping and only its negative costs.
        phi = -1.0 * (st.lateral_m / 0.02)
        phi += -0.5 * (st.tilt_deg / 20.0)
        if st.in_bore:
            phi += 3.0 * (min(max(0.0, st.depth_m), self.depth_cap_m) / 0.015)
        h = min(max(0.0, st.height_m), self.height_scale_m)
        phi += self.w_approach * (1.0 - h / self.height_scale_m)
        return float(phi)

    def step_bonus(self, st: RState) -> float:
        b = super().step_bonus(st)
        if st.in_bore and st.term_reason != "penetration":
            for thr in self.subgoal_depths_m:
                key = "d%.4f" % thr
                if st.depth_m >= thr and key not in self._crossed:
                    self._crossed.add(key)
                    b += self.subgoal_bonus
        return b

    def step_cost(self, st: RState) -> float:
        c = super().step_cost(st)
        a_z = float(np.asarray(st.action)[2])
        if (a_z < self.blocked_descend_action
                and (not st.in_bore)
                and st.force_n > self.blocked_contact_force_n):
            c += self.blocked_penalty
        return c

    def step(self, st: RState):
        phi_now = 0.0 if st.terminated or st.truncated else self.potential(st)
        prev = self.prev_phi
        self.prev_phi = phi_now
        shaping = self.gamma * phi_now - prev
        bonus = self.step_bonus(st)
        cost = self.step_cost(st)
        term = self.termination_cost(st)
        total = shaping + bonus + cost + term
        self.last_breakdown = {"shaping": shaping, "bonus": bonus, "cost": cost,
                               "termination": term, "total": total, "phi": phi_now}
        return total, self.last_breakdown

VERSIONS = {
    "R1": RewardR1, "R2": RewardR2, "R3": RewardR3, "R4": RewardR4, "R5": RewardR5,
    "R6": RewardR6,
}


def make_reward(version: str = "R5") -> RewardBase:
    if version not in VERSIONS:
        raise ValueError("unknown reward version %r (have %s)" % (version, sorted(VERSIONS)))
    return VERSIONS[version]()
