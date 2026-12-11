"""Reward terms for the Z1 side-grasp / pick-and-place MDP.  Versioned.

Why a separate module
---------------------
The reward is where an RL environment most easily starts lying: a shaping term can pay for
*approaching* an object so well that the policy learns to lean on it, or for *lifting* one that
was never actually held.  Keeping the terms in a pure function over an explicit feature dict
means every one of them can be unit-tested with synthetic features (see
tests/test_z1_env.py::test_no_reward_for_moving_object_without_contact).

Design rules enforced here
--------------------------
1. **No motion without a grasp.**  Every object-motion term (lift, transport, place) is
   multiplied by `carry_gate`: the object centre must be BETWEEN the pads (`in_gripper`),
   BOTH pads must touch the object, and no pad penetration may be detected.  Pushing the
   object around with a fingertip, or dragging it with a closed jaw from the outside, earns
   exactly zero from those terms.
2. **Every distance/height term is potential-based** (approach, alignment, lift, transport):
   they pay `w * (phi_now - phi_prev)`.  Holding a pose earns nothing, the shaping cannot change
   the optimal policy (Ng et al. 1999), and - the reason it matters here - an absolute distance
   penalty (`-d` every step) makes an EARLY FAILURE better than an honest attempt, because the
   failure ends the episode and stops the penalty.  Measured before the change: random policy
   -783, random policy that knocked the object off in ~100 steps -96.
3. **Bounded per-step contact reward.**  The remaining dense positive term is 0.05 per pad in
   contact (<= 0.1/step).  Over a full 400-step timeout that is <= 40, below every
   success-terminal bonus (grasp 5 + lift 15 + success 40 = 60), so finishing the task always
   beats stalling in contact.  See docs/M2_4_MDP.md section "no farming".
4. **Penetration is penalised**, never rewarded: a pad that sinks into the object drives the
   contact force up and the score down.

Versions
--------
`r1` is the default and the only implemented version.  `REWARD_VERSIONS` maps the version
string to its parameter object, so a training script can pin a version explicitly
(`Z1PickPlaceEnv(..., reward_version="r1")`) and older runs stay reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np

__all__ = [
    "R1Params", "R1", "R1AParams", "R1A", "R2Params", "R2", "R3SeqParams", "R3",
    "REWARD_VERSIONS", "DEFAULT_REWARD_VERSION",
    "FEATURE_KEYS", "carry_gate", "reward_v1", "reward_v1a", "reward_v2_stage4",
    "reward_v3_seq", "R4SeqParams", "R4", "reward_v4_seq", "compute_reward",
]


@dataclass(frozen=True)
class R1Params:
    """All R1 weights and shape scales.  Units are metres, radians, newtons."""

    # ---- approach: potential = -(TCP distance to the frozen grasp pose)
    w_approach: float = 1.0
    approach_scale_m: float = 0.20          # distance that saturates the potential
    # ---- alignment: potential = -(lateral miss off the approach axis + orientation error)
    w_align: float = 0.5
    align_lateral_scale_m: float = 0.05     # lateral miss that saturates its share
    align_rot_scale_rad: float = math.pi / 2.0
    align_rot_weight: float = 0.5           # orientation share of the alignment potential
    # ---- grasp: small per-pad contact reward + one-shot bonus for a real in-jaw hold
    w_grasp_per_pad: float = 0.05
    grasp_bonus: float = 5.0
    # ---- lift: potential-based height shaping + one-shot bonus at LIFT_MIN
    w_lift: float = 2.0
    lift_scale_m: float = 0.10              # height at which the potential saturates
    lift_bonus: float = 15.0
    # ---- transport: potential-based progress from the initial object-goal distance
    w_transport: float = 3.0
    # ---- placement: per-step reward while released and resting at the goal (stage 4)
    w_place: float = 2.0
    # ---- penalties
    w_contact_force: float = 0.02           # per newton above force_soft_n
    force_soft_n: float = 5.0               # |F| below this is free (a normal grasp is 1-4 N)
    force_penalty_cap_n: float = 25.0
    contact_force_penalty_cap: float = 0.5
    w_action: float = 0.05                  # mean square of the clipped action
    penetration_eps_m: float = 0.004        # pad overlap beyond this counts as penetration
    penetration_penalty: float = 2.0
    # ---- terminal
    success_bonus: float = 40.0

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


R1 = R1Params()


@dataclass(frozen=True)
class R2Params(R1Params):
    """R1 plus stage-4 shaping (r2 core + the r2b release-approach additions).

    r2's vertical term and one-shot release payment are unchanged.  The 4a -> 4b failure was
    measured as: the policy carries at ~0.547 m, dives at 0.2-0.47 m/s through the pad, carries
    at ~54 deg tilt while the release gate needs <=30 deg, and never commands the jaws open.
    r2b therefore adds only *potential-based* approach terms (they pay progress and cannot be
    farmed by an early failure) plus a positive opening-command term at the release pose, and
    reduces the per-pad contact payment so holding cannot beat releasing.
    """

    w_z: float = 1.0
    z_scale_m: float = 0.100
    # the one-shot release payment (stage 4 only; the env decides eligibility and pays once)
    release_bonus: float = 20.0
    # potential-based 3-D approach to the release pose (goal xy, resting centre z), carried
    # only.  This is the same construction that made 4a learn to stop at its measured hold.
    w_release_approach: float = 20.0
    release_scale_m: float = 0.300
    # potential-based upright approach: pays becoming more upright while held over the goal.
    w_tilt_approach: float = 2.0
    tilt_scale_deg: float = 30.0
    # dense opening command at the release pose: the inherited policy never opened its jaws,
    # so give the otherwise sparse one-shot release payment a local gradient.
    w_open: float = 1.0
    release_pose_xy_m: float = 0.030
    release_pose_z_tol_m: float = 0.012
    # one-sided soft floor while held over the goal: stops the measured push-through-the-pad
    # overshoot; it is zero at and above the resting centre.
    w_floor: float = 2.0
    floor_scale_m: float = 0.050
    # R1 pays 0.05 per pad per step while held (0.10/step); over a 450-step attempt that is
    # 45, comparable to the success terminal and a measured reason to keep holding.  4a reduced
    # it to 0.01 for the same reason; 4b does too, so releasing can win.
    w_grasp_per_pad: float = 0.01


@dataclass(frozen=True)
class R3SeqParams(R2Params):
    """M2.6c sequential reward: one term set per phase, all potential-based.

    Measured motivation (docs/M2_6B_STAGE4B_RESULT.md): stage 4b paid its release bonus 0/429
    times and the policy descended 226 mm while 116 mm away from the goal, because a single
    monotone "distance to the goal pose" potential makes descending better than holding height
    even when the XY is wrong.  r3 splits the objective along the task order instead:

      phase 1 (align)   r_xy = w_xy * clip(d_xy(t-1) - d_xy(t)) and r_h = -w_h |z - z_safe|,
                        so descending during alignment is a cost, not progress;
      phase 2 (lower)   r_z = w_z * clip(d_z(t-1) - d_z(t)) ONLY inside the frozen XY tolerance;
                        descending outside the tolerance is penalised (r_invalid_descent);
      phase 3 (release) r_open pays the MEASURED opening increase only while the object is in
                        real contact with the goal pad, and opening before support is penalised.

    Every term is a difference of measured quantities, so none of them can be farmed by holding
    still, and an early failure cannot score better than an honest attempt.
    """

    #: Phase 0 must reproduce the stage-3 transport shaping EXACTLY, and stage 3 used R1's
    #: 0.05 per pad.  (r2 cut it to 0.01 because in stage 4b the per-pad payment made holding
    #: beat releasing; r3 pays release through its own phase-3 term instead, so the phase-0
    #: value can stay at the value the inherited skill was trained with.)
    w_grasp_per_pad: float = 0.05
    # ---- phase 1: XY alignment
    w_xy: float = 30.0
    xy_delta_clip_m: float = 0.020          # per-step clip of the XY potential difference
    w_hold_height: float = 4.0              # per metre of |z_obj - z_safe|
    # ---- phase 2: controlled lowering
    w_z_lower: float = 30.0
    z_delta_clip_m: float = 0.020           # per-step clip of the Z potential difference
    w_invalid_descent: float = 10.0         # per 10 mm of descent while XY is out of tolerance
    invalid_descent_scale_m: float = 0.010
    # ---- phase 3: release
    w_open_progress: float = 3.0            # per 10 mm of measured opening increase
    open_delta_clip_m: float = 0.010
    w_early_open: float = 5.0               # per 10 mm of opening before pad support
    # ---- phase 2: do not push the object through the pad (measured: 950/1039 lowering episodes
    # ended with the object knocked off the pedestal, 50 mm BELOW the resting height, because
    # nothing stopped the descent once the object touched the pad)
    w_lower_floor: float = 6.0
    lower_floor_scale_m: float = 0.030
    #: capped dwell payment for holding the object AT the resting height with real pad support;
    #: it is the local "stop here" signal the descent potential cannot provide on its own.
    w_rest_dwell: float = 1.5
    rest_dwell_cap: float = 9.0
    rest_dwell_z_tol_m: float = 0.020
    # ---- keepers (curriculum phases only)
    w_grasp_lost: float = 0.5               # per step the object is no longer held
    w_tilt_keep: float = 0.5                # per step, clip(tilt / 30 deg, 0, 1)
    w_smooth: float = 0.02                  # ||a - a_prev||^2
    # ---- curriculum sub-skill one-shot (env-gated, paid at most once per episode)
    curriculum_bonus: float = 15.0
    #: Consecutive fully-settled steps the REWARD asks for before it pays its release window.
    #: This is a reward parameter, NOT the success criterion (the frozen stage-4 predicate is
    #: untouched).  Measured: the scripted expert's best run reached 3 consecutive settled steps,
    #: so the old 15-step window could never be paid by anyone - it was a dead term (the same
    #: class of defect that made stage-4b pay its bonus 0/429 times).
    release_settle_steps: int = 3


@dataclass(frozen=True)
class R4SeqParams(R3SeqParams):
    """M2.6D: the reward fixes that the measured lowering trace demanded.

    Measured with the S5 checkpoint AND with the untouched stage-3 checkpoint on the same
    lowering-reset states (scripts/z1_m26d_calibrate.py + the trace in
    results/z1_runs/m26d_calibration.json): in phase 2 the policy commanded a[2] = +1 (up) and
    a[1] ~ -0.6 (away from the goal) every step, the object rose and drifted from 6 mm to 160 mm
    off the goal, the arm hit its joint limit (margin 0.675 -> 0.000) and the object ended
    46-83 mm BELOW the resting height without ever touching the pad.

    Two reward defects produce exactly that behaviour, and r4 removes both:

    1. phase 1 carried an ABSOLUTE height penalty (-w_h |z - z_safe|).  An absolute penalty can be
       escaped by climbing (and by leaving the phase), so it pays the policy to go UP.  r4 uses a
       one-sided, bounded penalty against the object height measured when the phase was ENTERED
       (z_ref), so it only says "do not sink", never "climb".
    2. phase 2 had NO XY term at all, so the object could drift out of tolerance for free.  r4
       keeps the XY potential active in EVERY phase - it is a genuine potential, so it cannot be
       farmed, and it makes "stay over the goal" a permanent objective.

    It also implements the stop-at-contact behaviour measured to be missing: the descent payment
    stops at the moment the object really touches the goal pad, and a capped contact-hold payment
    takes over, which is the "recognise support contact and stop descending" signal.
    """

    # ---- phase 1: one-sided, bounded height hold against the height at phase entry
    w_hold_height: float = 6.0
    hold_height_scale_m: float = 0.060
    # ---- XY potential is always on (all phases)
    w_xy_all: float = 20.0
    # ---- phase 2: descent pays only while NOT in contact
    w_contact_hold: float = 2.0
    contact_hold_cap: float = 14.0
    contact_hold_z_tol_m: float = 0.010
    contact_hold_tilt_max_deg: float = 12.0
    contact_hold_speed_mps: float = 0.060
    # ---- phase 3: opening is only welcome from a supported, upright, still state
    early_open_tilt_max_deg: float = 20.0
    early_open_speed_mps: float = 0.100
    #: MEASURED regression (M2.6D): with the opening reward and a wide gripper exploration the
    #: policy learned "keep the jaws open", grasped 0/30 evaluation episodes (opening 76 mm from
    #: step 1) and lost the object in 16 steps.  Dropping an object that WAS grasped, while it is
    #: NOT resting on the goal pad, is therefore charged explicitly in every phase.
    w_dropped: float = 3.0


@dataclass(frozen=True)
class R1AParams(R1Params):
    """Stage 4a helper: a potential-based 3-D approach to the hold pose above the goal pad.

    This is deliberately NOT the absolute vertical penalty used by r2-stage4.  Stage 4a must
    first learn to STOP at a pose it has never been rewarded for stopping at; an absolute
    penalty that switches on inside the goal xy region made the policy avoid that region
    (measured: xy error grew to 200 mm during the first 4a attempt).  A potential cannot be
    farmed: it pays only progress toward the hold pose and is zero while holding it.
    """

    w_hold: float = 20.0
    hold_scale_m: float = 0.30
    # One-shot payment the first time the object is held at the 4a pose.  It is paid at most
    # once per episode and is far smaller than the success terminal, so it cannot substitute
    # for the 13-step hold.
    hold_bonus: float = 20.0
    # Capped dwell payment: a local gradient for staying at the hold pose, but the episode
    # total is capped well below the 40-point success terminal, so it cannot be farmed.
    w_hold_dwell: float = 0.5
    hold_dwell_cap: float = 5.0
    # One-sided soft floor: discourage pushing the object below its goal resting height while
    # it is still held over the pad (the first 4a attempt overshot into the pedestal).
    w_floor: float = 2.0
    # A small capped contact payment keeps the gripper closed while the policy learns to
    # lower; 0.01/pad * 300 steps = 6, far below the 40 success terminal, so it cannot farm.
    w_grasp_per_pad: float = 0.01


R1A = R1AParams()
R2 = R2Params()
R3 = R3SeqParams()
R4 = R4SeqParams()
REWARD_VERSIONS: Dict[str, R1Params] = {
    "r1": R1, "r1a": R1A, "r2-stage4": R2, "r3-seq": R3, "r4-seq": R4,
}
DEFAULT_REWARD_VERSION = "r1"

#: Every key `reward_v1` reads.  The env builds exactly this dict; tests fabricate it.
FEATURE_KEYS = (
    "tcp_pos",              # (3,) measured TCP position, world frame
    "tcp_pos_prev",         # (3,) the same one step ago (approach potential delta)
    "grasp_tcp_pos",        # (3,) frozen grasp TCP target, world frame
    "rot_error_rad",        # scalar: |rotvec(R_SIDE @ R_tcp^T)|
    "rot_error_prev_rad",   # scalar: the same one step ago
    "lateral_m",            # scalar: perpendicular distance TCP -> object approach axis
    "lateral_prev_m",       # scalar: the same one step ago
    "pad_force_left_n",     # scalar
    "pad_force_right_n",    # scalar
    "force_total_n",        # scalar: |sum of contact forces on the object|
    "in_gripper",           # bool: object centre inside the jaw box (TCP frame)
    "both_pads_contact",    # bool: both pads touch the object
    "penetration_m",        # scalar: max(0, object diameter - measured jaw opening)
    "lift_m",               # scalar: object centre height above its rest height
    "lift_phi",             # scalar: clip(lift_m / lift_scale_m, 0, 1)  (current potential)
    "lift_phi_prev",        # scalar: the same potential one step ago
    "goal_dist_m",          # scalar: |object xy - goal xy|
    "transport_phi",        # scalar: clip(1 - goal_dist / goal_dist0, 0, 1) (current)
    "transport_phi_prev",   # scalar: the same potential one step ago
    "goal_ok",              # bool: released and resting within tolerance of the goal
    "obj_z",                # scalar: object centre world z
    "z_goal_m",             # scalar: target object-centre z (4a hold or 4b rest)
    "z_shape_gate",         # bool: held, xy inside goal tolerance, not released
    "release_ok",           # bool: env-measured settled release window is complete
    "hold_phi",             # scalar: clipped negative 3-D distance to the 4a hold pose
    "hold_phi_prev",        # scalar: the same potential one step ago
    "pay_hold_bonus",       # bool: env-gated one-shot for first reaching the 4a hold pose
    "hold_ok",              # bool: at the 4a hold pose (grasped, xy/z within tolerance)
    "hold_dwell_pay",       # float: env-capped dwell payment for this step
    "below_rest_m",         # scalar: max(0, goal_rest_z - obj_z)
    "opening_m",            # scalar: measured jaw opening (finger qpos), metres
    "obj_diameter_m",       # scalar: measured object diameter, metres
    "tilt_deg",             # scalar: measured object tilt from world +z, degrees
    "on_goal_pad",          # bool: measured object <-> goal-pad contact
    "release_phi",          # scalar: -clip(distance(obj, release pose) / release_scale, 0, 1)
    "release_phi_prev",     # scalar: the same potential one step ago
    "tilt_phi",             # scalar: -clip(tilt_deg / tilt_scale_deg, 0, 1)
    "tilt_phi_prev",        # scalar: the same potential one step ago
    "action",               # (7,) clipped action
    "stage",                # int 1..5 (5 == stage 4a; 4 == stage 4b)
    "pay_grasp_bonus",      # bool: env-gated one-shot
    "pay_lift_bonus",       # bool: env-gated one-shot
    "pay_success_bonus",    # bool: env-gated one-shot
    "pay_release_bonus",    # bool: env-gated one-shot
    # ---- M2.6c sequential reward (r3-seq); the r1/r2 functions ignore these keys
    "phase",                # int 0..3: measured-state phase from z1_seq.PhaseManager
    "xy_dist_prev_m",       # scalar: |object xy - goal xy| one step ago
    "z_dist_m",             # scalar: |object z - goal resting z|
    "z_dist_prev_m",        # scalar: the same one step ago
    "z_safe_m",             # scalar: safe carrying height (goal rest + 150 mm)
    "opening_prev_m",       # scalar: measured jaw opening one step ago
    "grasp_ok",             # bool: object between the pads with both pads in contact
    "pad_clear",            # bool: no load-bearing pad force
    "released",             # bool: measured opening >= diameter + 10 mm
    "action_prev",          # (7,) previous clipped action
    "curriculum_kind_id",   # int 0..3: 0 == original full-task reset
    "pay_curriculum_bonus",  # bool: env-gated one-shot sub-skill payment
    "curriculum_bonus",     # float: the amount the env has approved for this step
    "rest_dwell_paid",      # float: cumulative rest-dwell payment so far this episode (capped)
    # ---- M2.6D (r4-seq)
    "z_ref_m",              # scalar: object z when the current phase was entered (latched)
    "contact_hold_paid",    # float: cumulative contact-hold payment this episode (capped)
    "ever_grasped",         # bool: the object has been held between both pads this episode
)


def carry_gate(f: Mapping[str, Any], p: R1Params = R1) -> float:
    """1.0 only when the object is genuinely held between both pads and is not penetrated."""
    if not bool(f["in_gripper"]) or not bool(f["both_pads_contact"]):
        return 0.0
    if float(f["penetration_m"]) > p.penetration_eps_m:
        return 0.0
    return 1.0


def _dc(data: Any, key: str, default: Any) -> Any:
    """dict-or-dataclass access, so the env may pass either."""
    if isinstance(data, Mapping):
        return data.get(key, default)
    return getattr(data, key, default)


def _approach_potential(tcp_pos, grasp_pos, p: R1Params) -> float:
    d_ap = float(np.linalg.norm(np.asarray(tcp_pos, float) - np.asarray(grasp_pos, float)))
    return -_dc(p, "w_approach", 1.0) * min(d_ap / _dc(p, "approach_scale_m", 0.20), 1.0)


def _alignment_potential(lateral_m, rot_error_rad, p: R1Params) -> float:
    lat = min(float(lateral_m) / _dc(p, "align_lateral_scale_m", 0.05), 1.0)
    rot = min(float(rot_error_rad) / _dc(p, "align_rot_scale_rad", math.pi / 2.0), 1.0)
    return -_dc(p, "w_align", 0.5) * (lat + _dc(p, "align_rot_weight", 0.5) * rot)


def reward_v1(f: Mapping[str, Any], params: Any = R1) -> Tuple[float, Dict[str, float]]:
    """R1 reward.  Pure function of `f` (keys: FEATURE_KEYS) and the parameter object.

    Returns `(total, terms)` where `terms` is the per-term breakdown, used for logging and
    for tests that must prove a given term is exactly zero.

    Approach, alignment, lift and transport are all POTENTIAL-BASED:
    `w * (phi_now - phi_prev)`.  An absolute distance penalty (e.g. `-d`) would pay
    `-d * n_steps` for standing still, which makes an early failure (episode ends, penalty
    stops) *better* than a long honest attempt - measured: a random policy scored -783 while a
    random policy that knocked the object off in ~100 steps scored -96.  Potentials remove
    both that fail-fast exploit and any reward for idling.
    """
    p = params
    stage = int(f["stage"])
    gate = carry_gate(f, p)

    # ---------------------------------------------------------------- approach (potential)
    approach = (_approach_potential(f["tcp_pos"], f["grasp_tcp_pos"], p)
                - _approach_potential(f["tcp_pos_prev"], f["grasp_tcp_pos"], p))

    # ---------------------------------------------------------------- alignment (potential)
    alignment = (_alignment_potential(f["lateral_m"], f["rot_error_rad"], p)
                 - _alignment_potential(f["lateral_prev_m"], f["rot_error_prev_rad"], p))

    # ---------------------------------------------------------------- grasp (small dense + one-shot)
    both = bool(f["both_pads_contact"])
    n_contact = 2.0 if both else (
        (1.0 if float(f["pad_force_left_n"]) > 0.05 else 0.0)
        + (1.0 if float(f["pad_force_right_n"]) > 0.05 else 0.0))
    grasp = _dc(p, "w_grasp_per_pad", 0.05) * n_contact
    grasp_bonus = _dc(p, "grasp_bonus", 5.0) if (bool(f["pay_grasp_bonus"]) and gate > 0.0) else 0.0

    # ---------------------------------------------------------------- lift (potential, gated)
    lift_delta = float(f["lift_phi"]) - float(f["lift_phi_prev"])
    lift = gate * _dc(p, "w_lift", 2.0) * lift_delta
    lift_bonus = _dc(p, "lift_bonus", 15.0) if (bool(f["pay_lift_bonus"]) and gate > 0.0) else 0.0

    # ---------------------------------------------------------------- transport (potential, gated, stages 3-4)
    transport = 0.0
    if stage >= 3:
        transport = gate * _dc(p, "w_transport", 3.0) * (float(f["transport_phi"]) - float(f["transport_phi_prev"]))

    # ---------------------------------------------------------------- placement (gated, stage 4)
    place = _dc(p, "w_place", 2.0) * gate if (stage >= 4 and bool(f["goal_ok"])) else 0.0

    # ---------------------------------------------------------------- penalties
    force_excess = float(np.clip(float(f["force_total_n"]) - _dc(p, "force_soft_n", 5.0),
                                 0.0, _dc(p, "force_penalty_cap_n", 25.0)))
    force_pen = -min(_dc(p, "w_contact_force", 0.02) * force_excess,
                     _dc(p, "contact_force_penalty_cap", 0.5))
    act = np.clip(np.asarray(f["action"], float).reshape(-1), -1.0, 1.0)
    action_pen = -_dc(p, "w_action", 0.05) * float(np.mean(act ** 2))
    pen_pen = (-_dc(p, "penetration_penalty", 2.0)
               if float(f["penetration_m"]) > _dc(p, "penetration_eps_m", 0.004) else 0.0)
    success_bonus = _dc(p, "success_bonus", 40.0) if bool(f["pay_success_bonus"]) else 0.0

    terms = {
        "approach": approach,
        "alignment": alignment,
        "grasp": grasp,
        "grasp_bonus": grasp_bonus,
        "lift": lift,
        "lift_bonus": lift_bonus,
        "transport": transport,
        "place": place,
        "contact_force_penalty": force_pen,
        "action_penalty": action_pen,
        "penetration_penalty": pen_pen,
        "success_bonus": success_bonus,
    }
    terms["carry_gate"] = gate
    total = float(sum(v for k, v in terms.items() if k != "carry_gate"))
    terms["total"] = total
    return total, terms


def reward_v1a(f: Mapping[str, Any], params: Any = R1A) -> Tuple[float, Dict[str, float]]:
    """R1 plus a potential-based 3-D approach to the stage-4a hold pose.

    phi = -clip(distance(object centre, hold pose) / hold_scale_m, 0, 1); the term is
    w_hold * (phi_now - phi_prev) and is gated by the same carry gate as every other object
    motion term.  It pays progress toward the hold pose and pays zero while holding it.
    """
    p = params
    base_total, terms = reward_v1(f, p)
    gate = carry_gate(f, p)
    hold = float(gate) * float(_dc(p, "w_hold", 2.0)) * (
        float(f["hold_phi"]) - float(f["hold_phi_prev"]))
    hold_bonus = (float(_dc(p, "hold_bonus", 20.0))
                  if (bool(f["pay_hold_bonus"]) and gate > 0.0) else 0.0)
    dwell = float(f["hold_dwell_pay"]) if gate > 0.0 else 0.0
    below = max(0.0, float(f["below_rest_m"]))
    floor = 0.0
    if gate > 0.0 and float(f["goal_dist_m"]) <= 0.030 and below > 0.0:
        floor = -float(_dc(p, "w_floor", 2.0)) * min(below / 0.050, 1.0)
    terms["hold_approach"] = hold
    terms["hold_bonus"] = hold_bonus
    terms["hold_dwell"] = dwell
    terms["below_rest_penalty"] = floor
    total = float(base_total + hold + hold_bonus + dwell + floor)
    terms["total"] = total
    return total, terms


def reward_v2_stage4(f: Mapping[str, Any], params: Any = R2) -> Tuple[float, Dict[str, float]]:
    """R1 plus the stage-4 terms.

    1. vertical_shaping: -w_z * min(|z_obj - z_goal|/z_scale, 1), gated by z_shape_gate.
    2. release_bonus: one-shot 20 paid only after the env has measured a complete settled
       release window (release_ok) and the one-shot flag is clear.
    3. release_approach: w * (release_phi - release_phi_prev), carry-gated, stage 4 only.
       Potential-based: it pays lowering/centering progress and pays zero at the release pose,
       so it cannot be farmed by hovering and does not reward an early failure.
    4. tilt_approach: w * (tilt_phi - tilt_phi_prev) while carried over the goal, again
       potential-based.  It pays becoming upright, not a per-step penalty for being tilted.
    5. release_open_shaping: dense payment for commanding the jaws open while the object is
       held at the release pose.  It pays a commanded action, never a success.
    6. below_rest_floor: one-sided soft penalty when the still-held object is pushed below its
       goal resting centre over the goal pad (the measured 4b overshoot).

    Everything else is the unchanged R1 reward.  The frozen success predicate, release gate,
    observation layout, action layout and physics are untouched.
    """
    p = params
    base_total, terms = reward_v1(f, p)
    stage = int(f["stage"])
    gate = carry_gate(f, p)
    z_term = 0.0
    if stage in (4, 5) and bool(f["z_shape_gate"]) and gate > 0.0:
        dz = abs(float(f["obj_z"]) - float(f["z_goal_m"]))
        z_term = -float(_dc(p, "w_z", 1.0)) * min(dz / float(_dc(p, "z_scale_m", 0.10)), 1.0)
    release = 0.0
    if stage == 4 and bool(f["release_ok"]) and bool(f["pay_release_bonus"]):
        release = float(_dc(p, "release_bonus", 20.0))

    release_approach = 0.0
    tilt_approach = 0.0
    open_shaping = 0.0
    floor = 0.0
    if stage == 4 and gate > 0.0 and not bool(f.get("released", False)):
        release_approach = float(_dc(p, "w_release_approach", 20.0)) * (
            float(f["release_phi"]) - float(f["release_phi_prev"]))
        if float(f["goal_dist_m"]) <= float(_dc(p, "release_pose_xy_m", 0.030)):
            tilt_approach = float(_dc(p, "w_tilt_approach", 2.0)) * (
                float(f["tilt_phi"]) - float(f["tilt_phi_prev"]))
        goal_dist = float(f["goal_dist_m"])
        obj_z = float(f["obj_z"])
        z_goal = float(f["z_goal_m"])
        if goal_dist <= float(_dc(p, "release_pose_xy_m", 0.030)):
            below = max(0.0, z_goal - obj_z)
            floor = -float(_dc(p, "w_floor", 2.0)) * min(
                below / float(_dc(p, "floor_scale_m", 0.050)), 1.0)
            if abs(obj_z - z_goal) <= float(_dc(p, "release_pose_z_tol_m", 0.012)):
                a6 = float(np.clip(np.asarray(f["action"], float).reshape(-1)[6], -1.0, 1.0))
                open_shaping = float(_dc(p, "w_open", 1.0)) * float(
                    np.clip(0.5 * (1.0 + a6), 0.0, 1.0))

    terms["vertical_shaping"] = float(z_term)
    terms["release_bonus"] = float(release)
    terms["release_approach"] = float(release_approach)
    terms["tilt_approach"] = float(tilt_approach)
    terms["release_open_shaping"] = float(open_shaping)
    terms["below_rest_floor"] = float(floor)
    total = float(base_total + z_term + release + release_approach + tilt_approach
                  + open_shaping + floor)
    terms["total"] = total
    return total, terms


def reward_v3_seq(f: Mapping[str, Any], params: Any = R3) -> Tuple[float, Dict[str, float]]:
    """M2.6c sequential reward: the payment follows the MEASURED phase, not the clock.

    Structure
    ---------
    phase 0 (transport): the unchanged R1 shaping (approach, alignment, grasp, lift, transport
        potentials plus the force / penetration / action penalties).  Identical to r1 on the same
        features, so the inherited carry skill is not re-shaped.
    phase 1 (align):     r_xy = w_xy * clip(d_xy(t-1) - d_xy(t)) - the XY progress potential -
        and r_h = -w_h |z_obj - z_safe|.  Descending during alignment is a cost, never progress.
    phase 2 (lower):     r_z = w_z * clip(d_z(t-1) - d_z(t)) ONLY while XY is inside the frozen
        tolerance.  Outside it, r_z is exactly zero and r_invalid_descent penalises the descent.
    phase 3 (release):   r_open pays the MEASURED jaw-opening increase while the object really
        rests on the goal pad; r_early_open penalises opening without pad support.
    any phase:           keepers (grasp must be kept, the object must stay upright in phases 1-2),
        effort/smoothness/force/penetration penalties, and the environment-gated one-shot
        payments: the frozen success terminal and the release window for the full task, the
        sub-skill payment for a curriculum episode.

    Every term is a difference of measured quantities, so none of them pays for holding still and
    none can be farmed by failing early.
    """
    p = params
    phase = int(f["phase"])
    kind = int(f["curriculum_kind_id"])
    held = bool(f["grasp_ok"])
    goal_dist = float(f["goal_dist_m"])
    obj_z = float(f["obj_z"])
    z_dist = float(f["z_dist_m"])
    z_dist_prev = float(f["z_dist_prev_m"])
    z_safe = float(f["z_safe_m"])
    xy_prev = float(f["xy_dist_prev_m"])
    opening = float(f["opening_m"])
    opening_prev = float(f["opening_prev_m"])
    a = np.clip(np.asarray(f["action"], dtype=float).reshape(-1), -1.0, 1.0)
    a_prev = np.clip(np.asarray(f["action_prev"], dtype=float).reshape(-1), -1.0, 1.0)
    tol_xy = float(_dc(p, "release_pose_xy_m", 0.030))

    terms: Dict[str, float] = {k: 0.0 for k in (
        "r_xy_progress", "r_height_hold", "r_z_lower", "r_invalid_descent",
        "r_open_progress", "r_early_open", "r_grasp_keep", "r_tilt_keep", "r_smooth",
        "r_lower_floor", "r_rest_dwell", "curriculum_bonus", "release_bonus", "success_bonus")}

    # ---- phase 0 keeps the frozen R1 transport shaping, term for term and name for name
    if phase == 0:
        base_total, base_terms = reward_v1(f, p)
        terms.update({k: float(v) for k, v in base_terms.items() if k != "total"})
        total = float(base_total)
    else:
        terms.update({k: 0.0 for k in (
            "force", "penetration", "action", "grasp_keep_note", "tilt_keep_note")})
        total = 0.0

    # ---- always-on effort / safety terms (same shapes as r1, applied in every phase)
    force_over = max(0.0, float(f["force_total_n"]) - float(_dc(p, "force_soft_n", 5.0)))
    r_force = -float(_dc(p, "w_contact_force", 0.02)) * min(
        force_over, float(_dc(p, "force_penalty_cap_n", 25.0)))
    r_pen = (-float(_dc(p, "penetration_penalty", 2.0))
             if float(f["penetration_m"]) > float(_dc(p, "penetration_eps_m", 0.004)) else 0.0)
    r_effort = -float(_dc(p, "w_action", 0.05)) * float(np.mean(a * a))
    r_smooth = -float(_dc(p, "w_smooth", 0.02)) * float(np.sum((a - a_prev) ** 2))
    if phase == 0:
        # r1 already charged force / penetration / action under its own names; only the extra
        # action-smoothness term is added, so phase 0 is exactly r1 plus r_smooth
        terms["r_smooth"] = r_smooth
        total += r_smooth
    else:
        terms["force"] = r_force
        terms["penetration"] = r_pen
        terms["action"] = r_effort
        terms["r_smooth"] = r_smooth
        total += r_force + r_pen + r_effort + r_smooth

    # ---- keepers (phases 1-2): the object must stay held and upright
    if phase in (1, 2):
        if not held:
            terms["r_grasp_keep"] = -float(_dc(p, "w_grasp_lost", 0.5))
        else:
            terms["r_tilt_keep"] = -float(_dc(p, "w_tilt_keep", 0.5)) * float(
                np.clip(float(f["tilt_deg"]) / float(_dc(p, "tilt_scale_deg", 30.0)), 0.0, 1.0))
        total += terms["r_grasp_keep"] + terms["r_tilt_keep"]

    # ---- phase terms
    if phase == 1:
        clip_xy = float(_dc(p, "xy_delta_clip_m", 0.020))
        step_gain = float(np.clip(xy_prev - goal_dist, -clip_xy, clip_xy))
        terms["r_xy_progress"] = float(_dc(p, "w_xy", 30.0)) * step_gain
        terms["r_height_hold"] = -float(_dc(p, "w_hold_height", 4.0)) * abs(obj_z - z_safe)
        total += terms["r_xy_progress"] + terms["r_height_hold"]
    elif phase == 2:
        if goal_dist <= tol_xy:
            clip_z = float(_dc(p, "z_delta_clip_m", 0.020))
            terms["r_z_lower"] = float(_dc(p, "w_z_lower", 30.0)) * float(
                np.clip(z_dist_prev - z_dist, -clip_z, clip_z))
        else:
            descend = max(0.0, z_dist_prev - z_dist)
            terms["r_invalid_descent"] = -float(_dc(p, "w_invalid_descent", 10.0)) * float(
                np.clip(descend / float(_dc(p, "invalid_descent_scale_m", 0.010)), 0.0, 5.0))
        # the object must not be pushed THROUGH the pad: one-sided floor below the resting height
        below = max(0.0, float(f["z_goal_m"]) - obj_z)
        terms["r_lower_floor"] = -float(_dc(p, "w_lower_floor", 6.0)) * float(
            np.clip(below / float(_dc(p, "lower_floor_scale_m", 0.030)), 0.0, 1.0))
        # capped "stop here" payment while the object really rests on the pad and is still held
        dwell = 0.0
        if (held and bool(f["on_goal_pad"]) and goal_dist <= tol_xy
                and abs(obj_z - float(f["z_goal_m"])) <= float(_dc(p, "rest_dwell_z_tol_m", 0.020))):
            dwell = min(float(_dc(p, "w_rest_dwell", 1.5)),
                        float(_dc(p, "rest_dwell_cap", 9.0)) - float(f.get("rest_dwell_paid", 0.0)))
        terms["r_rest_dwell"] = float(max(0.0, dwell))
        total += (terms["r_z_lower"] + terms["r_invalid_descent"] + terms["r_lower_floor"]
                  + terms["r_rest_dwell"])
    elif phase == 3:
        clip_open = float(_dc(p, "open_delta_clip_m", 0.010))
        delta_open = float(np.clip(opening - opening_prev, 0.0, clip_open))
        supported = bool(f["on_goal_pad"]) and goal_dist <= tol_xy
        if supported:
            terms["r_open_progress"] = float(_dc(p, "w_open_progress", 3.0)) * (
                delta_open / clip_open)
        else:
            terms["r_early_open"] = -float(_dc(p, "w_early_open", 5.0)) * (delta_open / clip_open)
        total += terms["r_open_progress"] + terms["r_early_open"]

    # ---- environment-gated one-shot payments, valid in every phase
    if bool(f["pay_success_bonus"]):
        terms["success_bonus"] = float(_dc(p, "success_bonus", 40.0))
    if bool(f["pay_release_bonus"]) and bool(f["release_ok"]):
        terms["release_bonus"] = float(_dc(p, "release_bonus", 20.0))
    if bool(f["pay_curriculum_bonus"]):
        terms["curriculum_bonus"] = float(_dc(p, "curriculum_bonus", 15.0))
    total += terms["success_bonus"] + terms["release_bonus"] + terms["curriculum_bonus"]

    terms["total"] = float(total)
    return float(total), terms


def reward_v4_seq(f: Mapping[str, Any], params: Any = R4) -> Tuple[float, Dict[str, float]]:
    """M2.6D reward: XY potential always on, bounded one-sided height hold, stop at contact.

    Differences against r3-seq, each one pinned by a measurement (see R4SeqParams):

    * r_xy is paid in EVERY phase (r3 paid it only in phase 1 and had nothing in phase 2, so the
      object drifted 6 -> 160 mm off the goal for free);
    * the phase-1 height term is one-sided and bounded, measured against the object height at
      phase entry (z_ref), so "do not sink" but never "climb" (r3's absolute |-penalty could be
      escaped by climbing, and both the trained and the untouched checkpoint did exactly that);
    * the phase-2 descent payment stops the moment the object really touches the goal pad, and a
      capped contact-hold payment takes over - the measured "recognise support and stop" signal;
    * phase 3 pays the measured opening increase only from a supported, upright, still state and
      penalises opening otherwise.
    """
    p = params
    phase = int(f["phase"])
    held = bool(f["grasp_ok"])
    goal_dist = float(f["goal_dist_m"])
    xy_prev = float(f["xy_dist_prev_m"])
    obj_z = float(f["obj_z"])
    z_rest = float(f["z_goal_m"])
    z_ref = float(f.get("z_ref_m", obj_z))
    z_dist = float(f["z_dist_m"])
    z_dist_prev = float(f["z_dist_prev_m"])
    opening = float(f["opening_m"])
    opening_prev = float(f["opening_prev_m"])
    on_pad = bool(f["on_goal_pad"])
    tilt = float(f["tilt_deg"])
    speed = float(f["speed_mps"]) if "speed_mps" in f else float(f.get("object_speed_mps", 0.0))
    a = np.clip(np.asarray(f["action"], dtype=float).reshape(-1), -1.0, 1.0)
    a_prev = np.clip(np.asarray(f["action_prev"], dtype=float).reshape(-1), -1.0, 1.0)
    tol_xy = float(_dc(p, "release_pose_xy_m", 0.030))

    terms: Dict[str, float] = {}
    total = 0.0

    # ---- 1. XY potential, every phase (cannot be farmed: it is a potential)
    clip_xy = float(_dc(p, "xy_delta_clip_m", 0.020))
    terms["r_xy_progress"] = float(_dc(p, "w_xy_all", 20.0)) * float(
        np.clip(xy_prev - goal_dist, -clip_xy, clip_xy))
    total += terms["r_xy_progress"]

    # ---- 2. phase 1: one-sided height hold against the entry height (never "climb")
    terms["r_height_hold"] = 0.0
    if phase == 1 and held:
        sink = max(0.0, z_ref - obj_z)
        terms["r_height_hold"] = -float(_dc(p, "w_hold_height", 6.0)) * float(
            np.clip(sink / float(_dc(p, "hold_height_scale_m", 0.060)), 0.0, 1.0))
        total += terms["r_height_hold"]

    # ---- 3. phase 2: descent pays only ABOVE the support; contact stops the payment
    terms["r_z_lower"] = 0.0
    terms["r_invalid_descent"] = 0.0
    terms["r_lower_floor"] = 0.0
    terms["r_contact_hold"] = 0.0
    if phase == 2:
        if goal_dist > tol_xy:
            descend = max(0.0, z_dist_prev - z_dist)
            # MEASURED (M2.6F P1): in the lowering curriculum the object starts INSIDE the goal
            # tolerance, so this penalty is only ever paid after the policy has already drifted
            # out - and then it pays for NOT descending, which taught the measured "climb away"
            # behaviour (a[2] saturating at +1 in every step).  The penalty therefore applies to
            # the FULL TASK only (where descending while misaligned really is a failure); in a
            # sub-skill curriculum the XY potential (active in every phase) is the recovery signal.
            if int(f["curriculum_kind_id"]) == 0:
                terms["r_invalid_descent"] = -float(_dc(p, "w_invalid_descent", 10.0)) * float(
                    np.clip(descend / float(_dc(p, "invalid_descent_scale_m", 0.010)), 0.0, 5.0))
        elif not on_pad:
            terms["r_z_lower"] = float(_dc(p, "w_z_lower", 30.0)) * float(
                np.clip(z_dist_prev - z_dist,
                        -float(_dc(p, "z_delta_clip_m", 0.020)),
                        float(_dc(p, "z_delta_clip_m", 0.020))))
        if obj_z < z_rest:
            terms["r_lower_floor"] = -float(_dc(p, "w_lower_floor", 6.0)) * float(
                np.clip((z_rest - obj_z) / float(_dc(p, "lower_floor_scale_m", 0.030)), 0.0, 1.0))
        # the stop signal: real support contact, at the right height, upright and still
        if (held and on_pad and goal_dist <= tol_xy
                and abs(obj_z - z_rest) <= float(_dc(p, "contact_hold_z_tol_m", 0.010))
                and tilt <= float(_dc(p, "contact_hold_tilt_max_deg", 12.0))
                and speed <= float(_dc(p, "contact_hold_speed_mps", 0.060))):
            remaining = (float(_dc(p, "contact_hold_cap", 14.0))
                         - float(f.get("contact_hold_paid", 0.0)))
            terms["r_contact_hold"] = float(min(float(_dc(p, "w_contact_hold", 2.0)),
                                                max(0.0, remaining)))
        total += (terms["r_z_lower"] + terms["r_invalid_descent"] + terms["r_lower_floor"]
                  + terms["r_contact_hold"])

    # ---- 4. phase 3: release from a supported, upright, still state only
    terms["r_open_progress"] = 0.0
    terms["r_early_open"] = 0.0
    if phase == 3:
        clip_open = float(_dc(p, "open_delta_clip_m", 0.010))
        delta_open = float(np.clip(opening - opening_prev, 0.0, clip_open)) / clip_open
        supported = (on_pad and goal_dist <= tol_xy
                     and tilt <= float(_dc(p, "early_open_tilt_max_deg", 20.0))
                     and speed <= float(_dc(p, "early_open_speed_mps", 0.100)))
        if supported:
            terms["r_open_progress"] = float(_dc(p, "w_open_progress", 3.0)) * delta_open
        else:
            terms["r_early_open"] = -float(_dc(p, "w_early_open", 5.0)) * delta_open
        total += terms["r_open_progress"] + terms["r_early_open"]

    # ---- 5. keepers and penalties (all phases)
    terms["r_dropped"] = 0.0
    if (bool(f.get("ever_grasped", False)) and not held
            and not (on_pad and goal_dist <= tol_xy)):
        terms["r_dropped"] = -float(_dc(p, "w_dropped", 3.0))
        total += terms["r_dropped"]
    terms["r_grasp_keep"] = 0.0
    terms["r_tilt_keep"] = 0.0
    if phase in (1, 2) and held:
        terms["r_tilt_keep"] = -float(_dc(p, "w_tilt_keep", 0.5)) * float(
            np.clip(tilt / float(_dc(p, "tilt_scale_deg", 30.0)), 0.0, 1.0))
    elif phase in (1, 2) and not held:
        terms["r_grasp_keep"] = -float(_dc(p, "w_grasp_lost", 0.5))
    total += terms["r_grasp_keep"] + terms["r_tilt_keep"]

    force_over = max(0.0, float(f["force_total_n"]) - float(_dc(p, "force_soft_n", 5.0)))
    terms["r_force"] = -float(_dc(p, "w_contact_force", 0.02)) * min(
        force_over, float(_dc(p, "force_penalty_cap_n", 25.0)))
    terms["r_penetration"] = (-float(_dc(p, "penetration_penalty", 2.0))
                              if float(f["penetration_m"]) > float(_dc(p, "penetration_eps_m", 0.004))
                              else 0.0)
    terms["r_effort"] = -float(_dc(p, "w_action", 0.05)) * float(np.mean(a * a))
    terms["r_smooth"] = -float(_dc(p, "w_smooth", 0.02)) * float(np.sum((a - a_prev) ** 2))
    total += (terms["r_force"] + terms["r_penetration"] + terms["r_effort"] + terms["r_smooth"])

    # ---- 6. environment-gated one-shots
    terms["success_bonus"] = (float(_dc(p, "success_bonus", 40.0))
                              if bool(f["pay_success_bonus"]) else 0.0)
    terms["release_bonus"] = (float(_dc(p, "release_bonus", 20.0))
                              if (bool(f["pay_release_bonus"]) and bool(f["release_ok"])) else 0.0)
    terms["curriculum_bonus"] = (float(f.get("curriculum_bonus", 0.0))
                                 if bool(f["pay_curriculum_bonus"]) else 0.0)
    total += terms["success_bonus"] + terms["release_bonus"] + terms["curriculum_bonus"]

    terms["total"] = float(total)
    return float(total), terms


def compute_reward(f: Mapping[str, Any], version: str = DEFAULT_REWARD_VERSION,
                   params: Any = None) -> Tuple[float, Dict[str, float]]:
    """Dispatch by version string.  R1 is frozen; r2-stage4 adds only the two terms above."""
    if version not in REWARD_VERSIONS:
        raise ValueError("unknown reward version %r (known: %s)"
                         % (version, sorted(REWARD_VERSIONS)))
    base = REWARD_VERSIONS[version]
    if params is None:
        p = base
    elif isinstance(params, R1Params):
        p = params
    else:
        merged = {**base.as_dict(), **{k: v for k, v in dict(params).items()}}
        p = type(base)(**merged)
    if version == "r1":
        return reward_v1(f, p)
    if version == "r1a":
        return reward_v1a(f, p)
    if version == "r2-stage4":
        return reward_v2_stage4(f, p)
    if version == "r3-seq":
        return reward_v3_seq(f, p)
    if version == "r4-seq":
        return reward_v4_seq(f, p)
    raise ValueError(version)
