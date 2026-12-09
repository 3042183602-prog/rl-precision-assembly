"""MDP specification, frozen constants and observation layout for the H1 peg-in-hole task.

This module is the single source of truth for dims/units/frames. Everything the
environment exposes is declared here so that MDP_SPEC.md and the unit tests can
be generated from (and checked against) the code rather than prose.

Frames
------
world   : MuJoCo world frame, metres, z up.
tool    : right wrist-pitch body frame carried by the arm (the frame the IK and
          the grasp weld use).
hole    : world-axis-aligned frame at the bore axis, origin at the bore *mouth*
          (top plane). +z is up, i.e. out of the hole.

Units are SI (m, rad, N, N.m) everywhere except where a field name says _mm/_deg.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# --------------------------------------------------------------------------- geometry
PEG_RADIUS_M = 0.005          # peg cylinder radius (10 mm diameter)
PEG_HALF_LENGTH_M = 0.025     # peg half length  (50 mm total)
PEG_LENGTH_M = 0.050          # full peg length
# Grasp geometry, identical to the validated M2.2.1 expert (scripts/m2_2_1_expert.py):
# the peg centre sits 20 mm below the tool tip, so the peg bottom is 45 mm below it.
GRIP_ABOVE_CENTRE_M = 0.020
TIP_TO_PEG_BOTTOM_M = PEG_HALF_LENGTH_M + GRIP_ABOVE_CENTRE_M   # 0.045

HOLE_DEPTH_M = 0.020          # usable bore depth below the mouth plane
BORE_DIAMETERS_M = {          # per level (from config/m2_2_1/*.yaml)
    "L0": 0.0200, "L1": 0.0160, "L2": 0.0120, "L3": 0.0110, "L4": 0.0105,
}

# --------------------------------------------------------------------------- action
ACTION_DIM = 6                       # dx, dy, dz, droll, dpitch, dyaw
# The arm's position servos deliver only ~10-25% of a commanded Cartesian
# displacement per control period, so an action scale far above what is reachable
# makes the action magnitude meaningless (saturated) and the residual couples into
# lateral drift. Calibrated: at a 50 ms control period a 10 mm command delivers
# ~2.5 mm, which keeps the action->motion map monotone over the whole range.
ACTION_POS_SCALE_M = 0.010           # metres   per unit action
ACTION_ROT_SCALE_RAD = 0.06          # radians  per unit action
IK_DAMPING = 0.35                    # fraction of the IK solution applied per step
# Cartesian PI outer loop. The ZERITH-H1 arm has finite position-servo stiffness:
# holding one joint target still lets the tool sag several mm under load, so the
# numerical IK alone leaves a steady-state error the policy cannot command away.
# The outer loop integrates that error and biases the IK target past it.
# Resolved-rate (Jacobian) step. The action is realised by a damped least-squares
# joint step about the CURRENT pose instead of a numerical IK jump, because the
# numerical IK can report 0.03 mm residual while returning a solution on a different
# branch that moves the tool -9.4 mm in z (measured). Rate limiting keeps the
# action->motion map monotone.
JAC_DAMPING = 0.05                   # damping lambda for J J^T + lam^2 I
MAX_JOINT_STEP_RAD = 0.06            # per control period, per joint
MAX_Q_LAG_RAD = 0.15                 # anti-windup: re-baseline the persistent joint
                                     # target when the measured joint lags this far
Q_INT_GAIN = 0.10                    # joint-space integral gain per control period
Q_INT_LIMIT_RAD = 0.20               # anti-windup clamp on that integral
CART_KP = 0.0                        # outer bias is OFF: it doubled the commanded
                                     # displacement and amplified lateral coupling
CART_KI = 0.0                        # integral gain: 0, see the note below
# A constant servo offset e_ss is cancelled exactly by aiming the IK at
# goal + kp*(goal - measured) with kp = 1: the servo then lands on goal.
# An integral term on top of that overshoots into the fixture (measured 220 N),
# so it stays off; CART_INT_* only clamp it if it is ever switched on.
CART_AIM_CLIP_M = 0.020              # clamp on the kp*(error) bias
CART_AIM_CLIP_RAD = 0.10
CART_INT_LIMIT_M = 0.030             # anti-windup clamp on the translation integral
CART_INT_LIMIT_RAD = 0.15            # anti-windup clamp on the rotation integral
CONTROL_HZ = 20                      # control frequency (env decision frequency)

# --------------------------------------------------------------------------- success
SUCCESS_DEPTH_M = 0.015              # must clear this insertion depth ...
SUCCESS_TILT_DEG = 5.0               # ... with the peg axis this vertical ...
SUCCESS_LATERAL_MARGIN_M = 0.0005    # ... and the shaft inside the bore (+0.5 mm)
SUCCESS_FORCE_LIMIT_N = 30.0         # ... without abusing contact force
DEPTH_OVERSHOOT_LIMIT_M = 0.003      # do not count floor penetration as insertion
SUCCESS_MAX_PENETRATION_M = 0.0005   # ... and without interpenetrating the fixture

# --------------------------------------------------------------------------- safety / termination
TERM_FORCE_LIMIT_N = 40.0            # terminate: unsafe contact (expert aborts at 8 N)
TERM_PENETRATION_M = 0.002           # terminate: peg forced into the fixture
TERM_TILT_DEG = 35.0                 # terminate: peg fell over / constraint broke
TERM_PEG_DROP_DIST_M = 0.12          # terminate: peg lost from the grasp

# --------------------------------------------------------------------------- reward
@dataclass(frozen=True)
class RewardConfig:
    """Potential-based shaping + sparse bonus (Ng et al. 1999 invariant form)."""
    w_lateral: float = 1.0       # weight on |lateral| term of the potential
    w_tilt: float = 0.5          # weight on tilt term
    w_depth: float = 3.0         # weight on insertion progress term
    lat_scale_m: float = 0.02
    tilt_scale_deg: float = 20.0
    depth_scale_m: float = 0.015
    shaping_gamma: float = 0.99  # potential shaping must use the env discount
    success_bonus: float = 50.0
    time_penalty: float = -0.02
    force_penalty_gain: float = 0.002   # quadratic above force_free_n
    force_free_n: float = 5.0
    impact_penalty: float = -1.0        # one-off when a step exceeds impact_force_n
    impact_force_n: float = 40.0
    smoothness_penalty: float = 0.01    # on ||a_t - a_{t-1}||^2
    destructive_penalty: float = -3.0   # penetration / overshoot / force / tilt loss
    depth_cap_m: float = 0.017          # depth beyond this earns nothing (success is 15 mm)
    # Vertical approach term. Without it the potential only rewards being centred and
    # upright, so the highest-reward behaviour is to HOVER above the bore: measured on
    # a 250k-step run, the policy settled at mean a_z = +0.57 (climbing) with depth
    # pinned at 0.00 mm for all 150 steps.
    w_approach: float = 2.0
    approach_scale_m: float = 0.050
    # anti-exploit: insertion progress only counts while the peg is inside the bore
    depth_requires_in_bore: bool = True


# --------------------------------------------------------------------------- observation
@dataclass(frozen=True)
class ObsLayout:
    """Explicit, ordered observation layout. Tests assert the total dimension."""
    q_pos: int = 7                # right-arm joint positions [rad]
    q_vel: int = 7                # right-arm joint velocities [rad/s]
    pos_err: int = 3              # peg tip relative to bore axis, hole frame [m]
    rot_err: int = 3              # peg axis orientation error vs +z, rotvec [rad]
    wrench: int = 6               # 6-D contact wrench at the peg, tool frame [N, N.m]
    peg_vel: int = 3              # peg linear velocity, world [m/s]
    scalars: int = 3              # lateral distance [m], tilt [rad], insertion depth [m]
    vision: int = 0               # filled in at runtime when vision features are enabled

    @property
    def base_dim(self) -> int:
        return (self.q_pos + self.q_vel + self.pos_err + self.rot_err + self.wrench
                + self.peg_vel + self.scalars)

    @property
    def total_dim(self) -> int:
        return self.base_dim + self.vision


# --------------------------------------------------------------------------- obs normalisation
OBS_SCALE = {
    "q_pos": 1.0,
    "q_vel": 0.1,
    "pos_err": 50.0,      # 20 mm full scale
    "rot_err": 10.0,      # 0.1 rad full scale
    "wrench": 0.02,       # 50 N full scale
    "peg_vel": 2.0,       # 0.5 m/s full scale
    "scalars": 20.0,      # 20 mm / 50 mrad / 20 mm
    "vision": 1.0,
}

# --------------------------------------------------------------------------- termination reasons
TermReason = Literal[
    "success", "timeout", "unsafe_force", "peg_lost", "tilt_collapse",
    "joint_limit", "nonfinite", "depth_overshoot", "penetration",
]
TERM_REASONS: tuple[str, ...] = (
    "success", "timeout", "unsafe_force", "peg_lost", "tilt_collapse",
    "joint_limit", "nonfinite", "depth_overshoot", "penetration",
)


def bore_radius(level: str) -> float:
    return BORE_DIAMETERS_M[level] / 2.0


def radial_clearance(level: str) -> float:
    """Free radial clearance between peg shaft and bore wall [m]."""
    return bore_radius(level) - PEG_RADIUS_M


def spec_as_dict() -> dict:
    """Machine-readable copy of the frozen spec (written to JSON by the selftest)."""
    lay = ObsLayout()
    return {
        "action": {
            "dim": ACTION_DIM,
            "names": ["dx", "dy", "dz", "droll", "dpitch", "dyaw"],
            "pos_scale_m": ACTION_POS_SCALE_M,
            "rot_scale_rad": ACTION_ROT_SCALE_RAD,
            "frame": "tool (right wrist-pitch body)",
            "ik": "damped least squares, applied fraction %.2f" % IK_DAMPING,
            "control_hz": CONTROL_HZ,
        },
        "observation": {
            "base_dim": lay.base_dim,
            "layout": [
                ["q_pos", lay.q_pos, "rad", "right arm joints"],
                ["q_vel", lay.q_vel, "rad/s", "right arm joint velocities"],
                ["pos_err", lay.pos_err, "m", "peg tip minus bore axis, hole frame"],
                ["rot_err", lay.rot_err, "rad", "peg axis error vs world +z (rotvec)"],
                ["wrench", lay.wrench, "N,N.m", "6-D contact wrench on the peg, tool frame"],
                ["peg_vel", lay.peg_vel, "m/s", "peg linear velocity, world"],
                ["scalars", lay.scalars, "-", "lateral m, tilt rad, depth m"],
            ],
            "obs_scale": OBS_SCALE,
            "vision": "optional, appended; derived from rendered camera images only",
        },
        "success": {
            "depth_m": SUCCESS_DEPTH_M,
            "tilt_deg": SUCCESS_TILT_DEG,
            "lateral_margin_m": SUCCESS_LATERAL_MARGIN_M,
            "force_limit_n": SUCCESS_FORCE_LIMIT_N,
            "depth_overshoot_limit_m": DEPTH_OVERSHOOT_LIMIT_M,
            "note": ("geometric: peg tip below the bore mouth by >= depth AND the shaft "
                     "radially inside the bore AND the axis within the tilt limit AND no "
                     "force abuse; not a bare depth threshold"),
        },
        "termination": {
            "reasons": list(TERM_REASONS),
            "force_limit_n": TERM_FORCE_LIMIT_N,
            "tilt_deg": TERM_TILT_DEG,
            "peg_drop_dist_m": TERM_PEG_DROP_DIST_M,
        },
        "levels": {k: {"bore_diameter_m": v, "radial_clearance_m": radial_clearance(k)}
                   for k, v in BORE_DIAMETERS_M.items()},
    }
