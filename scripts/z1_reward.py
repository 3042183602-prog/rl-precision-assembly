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
    "R1Params", "R1", "R1AParams", "R1A", "R2Params", "R2",
    "REWARD_VERSIONS", "DEFAULT_REWARD_VERSION",
    "FEATURE_KEYS", "carry_gate", "reward_v1", "reward_v1a", "reward_v2_stage4",
    "compute_reward",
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
REWARD_VERSIONS: Dict[str, R1Params] = {
    "r1": R1, "r1a": R1A, "r2-stage4": R2,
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
    raise ValueError(version)
