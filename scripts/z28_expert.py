"""M2.8 peg-in-hole expert: 120 mm peg standing upright on the M2.2 table, no navigation.

Measured basis (results/z28_geometry.json + scripts/z28_geometry_probe.py):

* table top 0.360 m; hole plate top 0.390 m, floor 0.370 m, bore 10.5 mm (depth 20 mm);
  hole centre (0.640, -0.180);
* peg r = 5 mm, length 120 mm, standing upright on the table at (0.640, 0.020): centre z 0.420,
  top 0.480, tip on the table;
* the TWO-FINGER GRIPPER is what limits this task, and both limits are measured:
    - with the tool unrotated its lowest point is 30.6 mm below the TCP, so the pads straddle the
      peg from 30.6 mm above the grip down to 30.6 mm below it -> the grip must sit at least
      0.0305 m above the table (measured pad_half_z = 0.0305);
    - with the peg turned downwards the finger body reaches 62.6 mm below the TCP, which is why a
      LYING peg cannot be turned and inserted (the fingers get deeper than a 50/120 mm peg tip);
* the arm CAN rotate 90 deg (measured 106 deg with 0.16 mm IK error from a lifted posture), but with
  an upright peg no reorientation is needed, so the expert simply lifts, transports and inserts.

Phases (forward only, all transitions from measured state):
  approach -> grasp -> lift -> over_hole -> insert -> release -> hold
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from z28_peg_env import INSERT_DEPTH_MIN_M, ROT_STEP_RAD, Z28PegHoleEnv

__all__ = ["PegExpertLabeler", "PHASES", "PHASE_INDEX"]

PHASES = ("approach", "grasp", "lift", "over_hole", "insert", "release", "hold")
PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}

#: grip this far below the peg's top (must exceed pad_half_z above the table; 40 mm is comfortable)
GRIP_BELOW_TOP_M = 0.040
#: carry height added to the grip pose before transporting
LIFT_M = 0.060

#: The bore clearance is only bore_radius - peg_radius = 1.25 mm, and the tip hangs 80 mm below the
#: grip, so a 1 deg tilt moves the TIP by 80*sin(1 deg) = 1.4 mm.  Two consequences, both measured:
#: the TIP (not the peg centre) is what has to be aligned with the hole axis, and a 1.5 mm centre
#: threshold let the expert descend while the tip was still 1.7 mm outside the bore, where it stood
#: on the plate ring and ratcheted the tilt up to 15-18 deg over 600 steps (pose-DR 16/30).
INSERT_TIP_TOL_M = 0.0008
INSERT_TILT_TOL_DEG = 0.8
INSERT_SETTLE_STEPS = 3
INSERT_STALL_STEPS = 30
INSERT_MAX_ATTEMPTS = 6
#: Hover height for the align stage, expressed as how far the peg TIP sits above the plate top.
#: Measured bug: the old hover used an absolute grip height (plate_top + 30 mm) without the 80 mm of
#: peg hanging below the grip, so it put the tip 50 mm BELOW the plate top - the peg was already in
#: the bore during "align" (depth crept 0 -> 11 mm), and the descend target (grip 0.450 = tip on the
#: floor) then sat ABOVE that hover, so descend pulled the peg back OUT, ratcheted the tilt to 15 deg
#: and eventually stripped it out of the jaws (12/30 pose-DR lost).
INSERT_HOVER_TIP_ABOVE_PLATE_M = 0.010
#: Wrist rate that nulls the measured peg tilt.  Measured: at gain 0.8 the level loop overshoots and
#: STIRS THE PEG OUT OF THE JAWS (the pads only provide ~1.2 N of grip; nominal went 0/30 with the
#: peg dropped).  A gentle loop that only engages above LEVEL_TILT_DEADBAND corrects without slipping.
LEVEL_GAIN = 0.10
LEVEL_CLAMP = 0.10
LEVEL_TILT_DEADBAND_DEG = 0.8


class PegExpertLabeler:
    """Measured-state phase machine for the peg task: 7-D action out, phase label alongside."""

    def __init__(self, env: Z28PegHoleEnv, gain: float = 0.12, reach_tol_m: float = 0.006,
                 lift_m: float = LIFT_M):
        self.gain = float(gain)
        self.reach_tol_m = float(reach_tol_m)
        self.lift_m = float(lift_m)
        self.reset(env)

    # ------------------------------------------------------------------ setup
    def reset(self, env: Z28PegHoleEnv) -> None:
        self.env = env
        self.phase = "approach"
        self.unrecoverable = False
        peg = env.peg_pos()
        peg_top = float(peg[2] + env.peg_half_len)
        self.grip_z = peg_top - GRIP_BELOW_TOP_M
        self.grasp_tcp = np.array([peg[0] - env.pad_centre_x, peg[1], self.grip_z])
        self.approach_tcp = self.grasp_tcp - np.array([0.080, 0.0, 0.0])
        self.hole_xy = np.asarray(env.hole_xy, dtype=float)
        # measured: the pads straddle the grip by +-pad_half_z, so the fingers stay clear of the
        # table as long as the grip is higher than pad_half_z above it
        self.lift_tcp = self.grasp_tcp + np.array([0.0, 0.0, self.lift_m])
        self.over_hole_tcp = np.array([self.hole_xy[0] - env.pad_centre_x, self.hole_xy[1],
                                       self.lift_tcp[2]])
        # insertion: peg tip at the hole floor gives the full 20 mm depth; the fingers must stay
        # above the plate, which they do because the peg extends 80 mm below the grip
        # distance from the GRIP POINT down to the peg tip (not from the peg top!)
        self.peg_below_grip = float(env.peg_half_len) * 2.0 - GRIP_BELOW_TOP_M
        tip_target = float(env.hole_floor_z)
        grip_target = tip_target + self.peg_below_grip
        finger_limit = float(env.plate_top_z) + 0.003
        grip_target = max(grip_target, finger_limit + float(env.pad_half_z))
        self.insert_tcp = np.array([self.hole_xy[0] - env.pad_centre_x, self.hole_xy[1],
                                   grip_target])
        # hover for align: the TIP 10 mm above the plate, i.e. above the bore, so alignment happens
        # in free space and the descend is a straight 30 mm push into the chamfer
        self.hover_tcp = np.array([self.hole_xy[0] - env.pad_centre_x, self.hole_xy[1],
                                   float(env.plate_top_z) + INSERT_HOVER_TIP_ABOVE_PLATE_M
                                   + self.peg_below_grip])
        self.hover_tcp[2] = max(self.hover_tcp[2], finger_limit + float(env.pad_half_z))
        # insert sub-machine: align (level + null the TIP's xy) -> descend -> retract on stall
        self.insert_stage = "align"
        self.settle_good = 0
        self.stall_steps = 0
        self.best_depth = 0.0
        self.insert_attempts = 0

    # ------------------------------------------------------------------ helpers
    def _goto(self, target) -> np.ndarray:
        tcp, _ = self.env.sik.tcp()
        err = np.asarray(target, float) - np.asarray(tcp, float)
        return np.clip(self.gain * err / 0.010, -1.0, 1.0)

    def _at(self, target, tol=None) -> bool:
        tcp, _ = self.env.sik.tcp()
        return float(np.linalg.norm(np.asarray(target, float) - np.asarray(tcp, float))) <= (
            self.reach_tol_m if tol is None else tol)

    def _peg_feedback(self, st) -> np.ndarray:
        """Lateral correction that nulls the PEG's xy error (not the TCP's)."""
        peg = np.asarray(st["peg_pos"], float)
        err = np.asarray(self.hole_xy, float) - peg[:2]
        return np.clip(0.25 * err / 0.010, -0.3, 0.3) if np.linalg.norm(err) > 5e-4 else np.zeros(2)

    def _tip_xy(self, st, axis) -> np.ndarray:
        """Lateral position of the peg TIP: the peg extends peg_half_len from its centre along -axis."""
        s = -1.0 if float(axis[2]) >= 0.0 else 1.0
        return np.asarray(st["peg_pos"], float)[:2] + s * np.asarray(axis, float)[:2] * float(
            self.env.peg_half_len)

    def _level_cmd(self) -> np.ndarray:
        """Wrist rate that rotates the held peg towards vertical (closed loop on the meas. axis)."""
        ax = np.asarray(self.env._peg_axis_world(), float)
        n = float(np.linalg.norm(ax))
        if n < 1e-9:
            return np.zeros(3)
        ax = ax / n
        tgt = np.array([0.0, 0.0, 1.0 if ax[2] >= 0.0 else -1.0])
        ang = math.acos(float(np.clip(float(ax @ tgt), -1.0, 1.0)))
        k = np.cross(ax, tgt)
        kn = float(np.linalg.norm(k))
        if kn < 1e-9 or math.degrees(ang) <= LEVEL_TILT_DEADBAND_DEG:
            return np.zeros(3)
        return np.clip(LEVEL_GAIN * ang * (k / kn) / ROT_STEP_RAD, -LEVEL_CLAMP, LEVEL_CLAMP)

    @staticmethod
    def _pack_rot(dp, dr, finger: float) -> np.ndarray:
        dp = np.asarray(dp, dtype=float).reshape(3)
        dr = np.asarray(dr, dtype=float).reshape(3)
        return np.array([dp[0], dp[1], dp[2], dr[0], dr[1], dr[2], float(finger)], dtype=np.float32)

    @staticmethod
    def _pack(dp, finger: float) -> np.ndarray:
        dp = np.asarray(dp, dtype=float).reshape(-1)
        if dp.size == 2:                      # lateral-only correction
            dp = np.array([dp[0], dp[1], 0.0])
        return np.array([dp[0], dp[1], dp[2], 0.0, 0.0, 0.0, float(finger)], dtype=np.float32)

    # ------------------------------------------------------------------ labelling
    def label(self, env: Z28PegHoleEnv) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.env = env
        st = env._status()
        held = bool(st["in_gripper"]) and st["opening_m"] < 0.045
        info: Dict[str, Any] = {"phase": self.phase, "held": held,
                                "insert_depth_m": st["insert_depth_m"], "tilt_deg": st["tilt_deg"],
                                "peg_xy_error": st["peg_xy_error"], "released": st["released"],
                                "unrecoverable": False}

        if (self.phase in ("lift", "over_hole", "insert") and not held
                and st["insert_depth_m"] < INSERT_DEPTH_MIN_M):
            self.unrecoverable = True
            info.update({"phase": "lost", "unrecoverable": True})
            return self._pack(self._goto(np.asarray(st["tcp"], float)), -1.0), info

        if self.phase == "approach":
            if self._at(self.approach_tcp, 0.020):
                self.phase = "grasp"
        elif self.phase == "grasp":
            if held:
                self.phase = "lift"
        elif self.phase == "lift":
            if float(st["tcp"][2]) >= self.lift_tcp[2] - 0.012 and st["peg_pos"][2] >= (
                    self.grip_z + 0.5 * self.lift_m):
                self.phase = "over_hole"
        elif self.phase == "over_hole":
            if st["peg_xy_error"] <= 0.006:
                self.phase = "insert"
        elif self.phase == "insert":
            if st["insert_depth_m"] >= INSERT_DEPTH_MIN_M:
                self.phase = "release"
        elif self.phase == "release":
            if bool(st["released"]) and not held:
                self.phase = "hold"

        info["phase"] = self.phase
        if self.phase == "approach":
            return self._pack(self._goto(self.approach_tcp), +1.0), info
        if self.phase == "grasp":
            finger = -1.0 if self._at(self.grasp_tcp, 0.020) else +1.0
            return self._pack(self._goto(self.grasp_tcp), finger), info
        if self.phase == "lift":
            return self._pack(self._goto(self.lift_tcp), -1.0), info
        if self.phase == "over_hole":
            dp = self._goto(self.over_hole_tcp)
            corr = self._peg_feedback(st)
            dp = np.asarray(dp, float) + np.array([corr[0], corr[1], 0.0])
            return self._pack(dp, -1.0), info
        if self.phase == "insert":
            # Insertion is a three-state sub-machine, all transitions from measured state:
            #   align   - level the peg with the wrist and null the TIP's xy while hovering
            #   descend - straight down, a tiny lateral guide only once the tip is inside the bore
            #   retract - the tip stood on the plate ring (no depth progress): back to hover, realign
            # Aligning while descending was measured to couple into a roll of the peg and topple it
            # (tilt 3.6 -> 90 deg), and descending with the old 1.5 mm CENTRE threshold left the tip
            # 1.7 mm outside the 1.25 mm clearance bore, ratcheting the tilt to 15-18 deg.
            hover_z = float(self.hover_tcp[2])
            tcp = np.asarray(st["tcp"], float)
            axis = np.asarray(self.env._peg_axis_world(), float)
            err_tip = np.asarray(self.hole_xy, float) - self._tip_xy(st, axis)
            depth = float(st["insert_depth_m"])
            info["align_err_mm"] = 1000.0 * float(np.linalg.norm(err_tip))
            if self.insert_stage == "align":
                lined_up = (float(np.linalg.norm(err_tip)) <= INSERT_TIP_TOL_M
                            and float(st["tilt_deg"]) <= INSERT_TILT_TOL_DEG)
                self.settle_good = self.settle_good + 1 if lined_up else 0
                dp = np.zeros(3)
                dp[2] = float(np.clip(0.10 * (hover_z - float(tcp[2])) / 0.010, -0.5, 0.5))
                if float(st["peg_speed"]) <= 0.06:
                    # Align SLOWLY: the peg hanging below the grip behaves like a pendulum
                    # (period ~0.57 s at 25 Hz); a fast correction rolled the peg out of the jaws
                    # (measured tilt 2.5 -> 67 -> 90 deg).  When the tip is swinging, wait it out
                    # instead of fighting it - that wait is what makes the last 2 mm converge.
                    far = float(np.linalg.norm(err_tip)) > 0.005
                    gain, clamp = (0.12, 0.30) if far else (0.05, 0.12)
                    dp[0:2] = np.clip(gain * err_tip / 0.010, -clamp, clamp)
                if self.settle_good >= INSERT_SETTLE_STEPS:
                    self.insert_stage = "descend"
                    self.best_depth = depth
                    self.stall_steps = 0
                    info["insert_stage"] = "descend"
                else:
                    info["insert_stage"] = "align"
                return self._pack_rot(dp, self._level_cmd(), -1.0), info
            # ---- descend / retract
            if depth > self.best_depth + 1e-4:
                self.best_depth, self.stall_steps = depth, 0
            else:
                self.stall_steps += 1
            if self.stall_steps >= INSERT_STALL_STEPS:
                self.insert_attempts += 1
                self.insert_stage = "align"
                self.settle_good = 0
                info["insert_stage"] = "retract"
                info["insert_retract"] = self.insert_attempts
                if self.insert_attempts >= INSERT_MAX_ATTEMPTS:
                    self.unrecoverable = True
                    info["unrecoverable"] = True
                dp = np.zeros(3)
                dp[2] = float(np.clip(0.25 * (hover_z - float(tcp[2])) / 0.010, -0.5, 0.5))
                return self._pack_rot(dp, self._level_cmd(), -1.0), info
            dp = np.zeros(3)
            dp[2] = float(np.clip(0.30 * (self.insert_tcp[2] - float(tcp[2])) / 0.010, -0.4, 0.4))
            if depth >= 0.002:      # the bore now guides the peg: null the CENTRE, not the tip
                err_c = np.asarray(self.hole_xy, float) - np.asarray(st["peg_pos"], float)[:2]
                dp[0:2] = np.clip(0.03 * err_c / 0.010, -0.05, 0.05)
            dr = self._level_cmd() if depth < 0.002 else np.zeros(3)
            info["insert_stage"] = "descend"
            return self._pack_rot(dp, dr, -1.0), info
        if self.phase == "release":
            return self._pack(self._goto(self.insert_tcp), +1.0), info
        return self._pack(np.zeros(3), +1.0), info
