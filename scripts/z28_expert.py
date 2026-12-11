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

from z28_peg_env import INSERT_DEPTH_MIN_M, Z28PegHoleEnv

__all__ = ["PegExpertLabeler", "PHASES", "PHASE_INDEX"]

PHASES = ("approach", "grasp", "lift", "over_hole", "insert", "release", "hold")
PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}

#: grip this far below the peg's top (must exceed pad_half_z above the table; 40 mm is comfortable)
GRIP_BELOW_TOP_M = 0.040
#: carry height added to the grip pose before transporting
LIFT_M = 0.060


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
            # Insertion is split into ALIGN (hover above the plate, null the PEG's xy) and
            # DESCEND (straight down, no lateral correction).  Aligning while descending was
            # measured to couple into a roll of the peg and topple it (tilt 3.6 -> 90 deg, object
            # dropped), and pushing while misaligned leaves the tip standing on the plate ring.
            hover_z = float(self.env.plate_top_z) + 0.030
            tcp = np.asarray(st["tcp"], float)
            err_xy = np.asarray(self.hole_xy, float) - np.asarray(st["peg_pos"], float)[:2]
            info["align_err_mm"] = 1000.0 * float(np.linalg.norm(err_xy))
            if float(np.linalg.norm(err_xy)) > 0.0012:
                # align: hold the hover height and null the peg xy
                dp = np.zeros(3)
                dp[2] = float(np.clip(0.12 * (hover_z - float(tcp[2])) / 0.010, -1, 1))
                corr = np.clip(0.8 * err_xy / 0.010, -0.8, 0.8)
                dp[0:2] = corr
                info["insert_stage"] = "align"
                return self._pack(dp, -1.0), info
            # descend straight down, rate limited, no lateral correction
            target = np.array([float(tcp[0]), float(tcp[1]),
                               self.insert_tcp[2] + (float(tcp[0]) - float(self.insert_tcp[0])) * 0.0])
            dp = self._goto(target)
            info["insert_stage"] = "descend"
            return self._pack(dp, -1.0), info
        if self.phase == "release":
            return self._pack(self._goto(self.insert_tcp), +1.0), info
        return self._pack(np.zeros(3), +1.0), info
