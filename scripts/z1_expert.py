"""M2.7 expert controller: a STATELESS 7-D action policy, plus the action-interface audit.

Why a second expert implementation
----------------------------------
scripts/z1_env.py::ScriptedGraspPolicy is a phase MACHINE with internal counters: it only produces
sensible actions along its own trajectory.  DAgger needs something different: at an ARBITRARY
student-visited state it must answer "what would you do here?".  ExpertController therefore derives
the sub-task from the MEASURED state only (object grasped? lifted? XY? on the pad? jaws open?) and
computes the target from the environment's own geometry.  It uses the same control law as the
scripted expert (measured-pose proportional servo with gain 0.12, clipped to the action box, and a
finger command of +1 open / -1 closed), so the two agree where both are defined.

Action interface (verified numerically by scripts/z1_expert_check.py)
--------------------------------------------------------------------
The environment's action is 7-D, already normalised:
    action[0:3] -> TCP delta in WORLD axes, 0.010 m per unit       (a[0] +x, a[1] +y, a[2] +z)
    action[3:6] -> tool rotation delta, 0.050 rad per unit          (unused by the expert: 0.0)
    action[6]   -> gripper: -1 closed, +1 open  (env maps u = (1 - a[6]) / 2)
The expert emits exactly this vector, so there is no coordinate conversion, no re-scaling and no
sign flip between expert and student; the audit script checks each of those claims against env.step.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from z1_env import (
    GOAL_TOL_XY_M, POS_STEP_M, Z1PickPlaceEnv,
)

__all__ = ["ExpertController", "ExpertLabeler", "describe_action_interface"]

#: Sub-task labels used in the dataset and in DAgger labelling.
PHASES = ("approach", "grasp", "lift", "transport", "lower", "release", "hold")
PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}


class ExpertController:
    """Stateless expert: measured state in, 7-D environment action out.

    Parameters mirror the scripted expert so the two produce the same behaviour where both are
    defined (gain 0.12, reach tolerance 10 mm, close when both pads carry >= 0.4 N, lift 110 mm).
    """

    def __init__(self, env: Z1PickPlaceEnv, gain: float = 0.12, reach_tol_m: float = 0.010,
                 close_force_n: float = 0.40, lift_m: float = 0.110):
        self.gain = float(gain)
        self.reach_tol_m = float(reach_tol_m)
        self.close_force_n = float(close_force_n)
        self.lift_m = float(lift_m)

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def _goal_tcp(env: Z1PickPlaceEnv) -> np.ndarray:
        """Goal-xy pose at a carry height that keeps the measured object clear of both pedestals."""
        st = env._status()
        z = max(float(env.grasp_tcp[2]) + 0.110,
                float(np.asarray(st["obj_pos"])[2]) + 0.030)
        return np.array([env.goal_xy[0] - env.pad_centre_x, env.goal_xy[1], z])

    @staticmethod
    def _lower_tcp(env: Z1PickPlaceEnv) -> np.ndarray:
        return np.array([env.goal_xy[0] - env.pad_centre_x, env.goal_xy[1],
                         float(env.goal_rest_z) + (float(env.grasp_tcp[2])
                                                   - float(env.obj_start[2]))])

    @staticmethod
    def _hold_tcp(env: Z1PickPlaceEnv) -> np.ndarray:
        tcp, _ = env.sik.tcp()
        return np.asarray(tcp, dtype=float)

    @staticmethod
    def _lift_tcp(env: Z1PickPlaceEnv) -> np.ndarray:
        """Carry pose: 110 mm above the grasp point, but never below the measured object height
        + 50 mm.  The held object creeps down through the tapered pads, so a purely absolute
        target lets the pads ride up while the object stays low (measured: the object then hits
        the pedestal during transport and the episode ends)."""
        st = env._status()
        g = np.asarray(env.grasp_tcp, dtype=float)
        z = max(float(g[2]) + 0.110, float(np.asarray(st["obj_pos"])[2]) + 0.050)
        return np.array([g[0], g[1], z])

    @staticmethod
    def _climb(env: Z1PickPlaceEnv, dz: float) -> np.ndarray:
        """Target dz metres above the MEASURED TCP (stateless continuous climb)."""
        tcp, _ = env.sik.tcp()
        return np.asarray(tcp, dtype=float) + np.array([0.0, 0.0, float(dz)])

    # ------------------------------------------------------------------ control
    def _servo(self, env: Z1PickPlaceEnv, target: np.ndarray) -> np.ndarray:
        """Measured-pose proportional step, expressed in the environment's action units."""
        tcp, _ = env.sik.tcp()
        err = np.asarray(target, dtype=float) - np.asarray(tcp, dtype=float)
        return np.clip(self.gain * err / POS_STEP_M, -1.0, 1.0)

    def act(self, env: Z1PickPlaceEnv) -> np.ndarray:
        """Return the 7-D environment action for the CURRENT measured state."""
        action, _info = self.act_with_label(env)
        return action

    def act_with_label(self, env: Z1PickPlaceEnv):
        """Return (action, info).

        info names the sub-task the expert answered and whether the state is one the expert can
        handle at all; states it cannot recover are FLAGGED (info["unrecoverable"]), never faked.
        """
        st = env._status()
        tcp, _ = env.sik.tcp()
        held = bool(st["in_gripper"] and st["both_pads_contact"])
        lifted = float(st["lift"]) >= 0.070
        at_goal_xy = float(st["goal_dist"]) <= 0.5 * GOAL_TOL_XY_M
        rest_err = float(st["obj_pos"][2]) - float(env.goal_rest_z)
        at_rest_height = abs(rest_err) <= 0.020 or bool(st["on_goal_pad"])
        dist_to_grasp = float(np.linalg.norm(np.asarray(env.grasp_tcp, float) - np.asarray(tcp, float)))

        info: Dict[str, Any] = {
            "held": held, "lift_m": float(st["lift"]), "goal_dist": float(st["goal_dist"]),
            "rest_err_m": float(rest_err), "on_goal_pad": bool(st["on_goal_pad"]),
            "released": bool(st["released"]), "tcp": np.asarray(tcp, float).tolist(),
            "unrecoverable": False, "target": None,
        }

        # 1. object already released and resting at the goal: hold still, jaws open
        if (bool(st["released"]) and self.ever_grasped and bool(st["on_goal_pad"])
                and float(st["goal_dist"]) <= GOAL_TOL_XY_M):
            info["phase"] = "hold"
            info["target"] = self._hold_tcp(env).tolist()
            return self._finish(env, self._hold_tcp(env), +1.0, info)

        # 2. object lost (was held, no longer, not at the goal): the expert cannot recover it
        if (not held) and (not bool(st["on_goal_pad"])) and float(st["lift"]) > 0.02:
            info["phase"] = "lost"
            info["unrecoverable"] = True
            info["target"] = self._hold_tcp(env).tolist()
            return self._finish(env, self._hold_tcp(env), +1.0, info)

        # 3. not held: approach, then close
        if not held:
            if dist_to_grasp > self.reach_tol_m:
                info["phase"] = "approach"
                return self._finish(env, np.asarray(env.grasp_tcp, float), +1.0, info)
            f_l, f_r = st["pad_force"]
            if min(f_l, f_r) < self.close_force_n:
                info["phase"] = "grasp"
                return self._finish(env, np.asarray(env.grasp_tcp, float), -1.0, info)
            info["phase"] = "lift"
            return self._finish(env, self._lift_tcp(env), -1.0, info)

        # 4. held: the phase is decided by MEASURED quantities with clean, non-overlapping
        #    boundaries (an earlier version tested lift >= 0.07 / XY / rest height separately and
        #    oscillated at every boundary: measured lift~0.08, phases flipping every 2-3 steps).
        #      far from the goal  -> transport at the carry pose (which also does the lifting)
        #      near the goal      -> lower
        #      at rest height     -> release
        if float(st["goal_dist"]) > 0.7 * GOAL_TOL_XY_M:
            info["phase"] = "transport"
            return self._finish(env, self._goal_tcp(env), -1.0, info)
        if abs(rest_err) > 0.020 and not bool(st["on_goal_pad"]):
            info["phase"] = "lower"
            return self._finish(env, self._lower_tcp(env), -1.0, info)
        info["phase"] = "release"
        return self._finish(env, np.asarray(tcp, dtype=float), +1.0, info)

    def _finish(self, env: Z1PickPlaceEnv, target: np.ndarray, finger: float,
                info: Dict[str, Any]) -> np.ndarray:
        dp = self._servo(env, target)
        info["target"] = np.asarray(target, float).tolist()
        # rotation dims are unused by the expert (the tool stays in the side-grasp orientation)
        action = np.array([dp[0], dp[1], dp[2], 0.0, 0.0, 0.0, float(finger)], dtype=np.float32)
        return action, info


def describe_action_interface(env: Z1PickPlaceEnv) -> Dict[str, Any]:
    """Measure the action interface so that "expert and student share one interface" is verified,
    not asserted.  Runs unit actions through env.step and reads the measured response."""
    out: Dict[str, Any] = {
        "action_dim": int(env.action_space.shape[0]),
        "action_low": float(env.action_space.low[0]),
        "action_high": float(env.action_space.high[0]),
        "pos_step_m_per_unit": float(POS_STEP_M),
        "goal_tol_xy_m": float(GOAL_TOL_XY_M),
        "gripper_mapping": "u_close = (1 - a[6]) / 2  (a[6] = -1 closed, +1 open)",
        "control_dt_s": float(env.control_dt),
        "ema_or_filter": "none in the env; the finger target is rate-limited to "
                         "FINGER_RATE_RAD per control step",
        "action_clipping": "env clips the gripper closure to [0, 1] and the commanded TCP to the "
                           "workspace box + 20 mm lead clamp; the policy's action itself is not "
                           "clipped by the env",
    }
    probes = {}
    for dim, label in ((0, "+x"), (1, "+y"), (2, "+z")):
        env.reset(seed=0, options={"stage": 4, "init": "original", "domain_randomisation": False})
        tcp0 = np.asarray(env.sik.tcp()[0], dtype=float)
        a = np.zeros(7, dtype=np.float32)
        a[dim] = 1.0
        a[6] = -1.0
        env.step(a)
        tcp1 = np.asarray(env.sik.tcp()[0], dtype=float)
        delta = tcp1 - tcp0
        probes[label] = {"delta_m": delta.round(4).tolist(),
                         "mm_along_dim": round(1000.0 * float(delta[dim]), 2)}
    out["positive_unit_action_response"] = probes
    # gripper sign
    grip = {}
    for value, label in ((-1.0, "closed"), (1.0, "open")):
        env.reset(seed=0, options={"stage": 4, "init": "original", "domain_randomisation": False})
        a = np.zeros(7, dtype=np.float32)
        a[6] = value
        for _ in range(12):
            env.step(a)
        grip[label] = round(1000.0 * float(env.jaw_opening()), 2)
    out["jaw_opening_mm_after_12_steps"] = grip
    out["gripper_direction_ok"] = grip["open"] > grip["closed"]
    return out

class ExpertLabeler:
    """Episode-scoped expert labeler: measured state in, 7-D action out, phases advance only forward.

    Why not the stateless controller above: at the lift / transport / lower boundaries the measured
    quantities hover right at their thresholds (measured: object lift ~0.075-0.09 m, phases flipping
    every 2-3 steps), which makes a pure threshold function chatter and fail.  The proven scripted
    expert avoids this with a monotone phase sequence.  This labeler keeps that monotonicity as a
    per-episode latch but derives every ADVANCE from measured state, so it can be queried at any
    state the student actually reaches - which is what DAgger needs.

    Phase sequence (forward only): approach -> grasp -> lift -> transport -> lower -> release -> hold.
    States the expert cannot recover (object lost after being held, but not resting on the pad) are
    FLAGGED, never given a fabricated label."""

    def __init__(self, env: Z1PickPlaceEnv, gain: float = 0.12, reach_tol_m: float = 0.010,
                 close_force_n: float = 0.40, lift_m: float = 0.110) -> None:
        self.gain = float(gain)
        self.reach_tol_m = float(reach_tol_m)
        self.close_force_n = float(close_force_n)
        self.lift_m = float(lift_m)
        self.reset(env)

    def reset(self, env: Z1PickPlaceEnv) -> None:
        self.env = env
        self.phase = "approach"
        self.unrecoverable = False
        #  the jaws START open, so st["released"] is true at reset: "released" only means
        #  something once the object has actually been grasped in this episode
        self.ever_grasped = False
        self.grasp_tcp = np.asarray(env.grasp_tcp, dtype=float)
        self.lift_tcp = self.grasp_tcp + np.array([0.0, 0.0, self.lift_m])
        self.goal_tcp = np.array([env.goal_xy[0] - env.pad_centre_x, env.goal_xy[1],
                                  self.grasp_tcp[2] + self.lift_m])
        self.lower_tcp = np.array([env.goal_xy[0] - env.pad_centre_x, env.goal_xy[1],
                                   float(env.goal_rest_z) + (self.grasp_tcp[2]
                                                             - float(env.obj_start[2]))])
        self.pregrasp_tcp = self.grasp_tcp - np.array([0.10, 0.0, 0.0])

    # ------------------------------------------------------------------ helpers
    def _goto(self, target) -> np.ndarray:
        tcp, _ = self.env.sik.tcp()
        err = np.asarray(target, float) - np.asarray(tcp, float)
        return np.clip(self.gain * err / POS_STEP_M, -1.0, 1.0)

    def _at(self, target, tol=None) -> bool:
        tcp, _ = self.env.sik.tcp()
        return float(np.linalg.norm(np.asarray(target, float) - np.asarray(tcp, float))) <= (
            self.reach_tol_m if tol is None else tol)

    @staticmethod
    def _pack(dp, finger: float) -> np.ndarray:
        return np.array([dp[0], dp[1], dp[2], 0.0, 0.0, 0.0, float(finger)], dtype=np.float32)

    # ------------------------------------------------------------------ labelling
    def sync_to_state(self, env: Z1PickPlaceEnv) -> None:
        """Advance the latch to the furthest phase CONSISTENT with the measured state.

        DAgger labels states the student reaches, which are not on the expert's own trajectory:
        the latch must be re-derived from the state, not from where the expert happens to be.
        It only ever moves FORWARD (the task is monotone), which is what keeps the labeler free of
        the boundary chatter a purely stateless threshold function showed.
        """
        st = env._status()
        tcp, _ = env.sik.tcp()
        held = bool(st["in_gripper"] and st["both_pads_contact"])
        if held:
            self.ever_grasped = True
        released_now = bool(st["released"]) and self.ever_grasped
        goal_ok = float(st["goal_dist"]) <= 0.7 * GOAL_TOL_XY_M
        rest_err = abs(float(st["obj_pos"][2]) - float(env.goal_rest_z))
        dist_to_grasp = float(np.linalg.norm(np.asarray(env.grasp_tcp, float)
                                             - np.asarray(tcp, float)))
        if released_now and bool(st["on_goal_pad"]) and goal_ok:
            target = "hold"
        elif released_now:
            target = "release"
        elif held and not goal_ok:
            target = "transport" if float(st["lift"]) >= 0.070 else "lift"
        elif held:
            target = "lower" if (rest_err > 0.020 and not bool(st["on_goal_pad"])) else "release"
        elif dist_to_grasp <= self.reach_tol_m:
            target = "grasp"
        else:
            target = "approach"
        if PHASE_INDEX[target] > PHASE_INDEX[self.phase]:
            self.phase = target

    def label(self, env: Z1PickPlaceEnv):
        """Return (action, info) for the current measured state, advancing the latch forward."""
        self.env = env
        self.sync_to_state(env)
        st = env._status()
        held = bool(st["in_gripper"] and st["both_pads_contact"])
        info: Dict[str, Any] = {"phase": self.phase, "held": held,
                                "lift_m": float(st["lift"]),
                                "goal_dist": float(st["goal_dist"]),
                                "on_goal_pad": bool(st["on_goal_pad"]),
                                "released": bool(st["released"]),
                                "unrecoverable": False}

        # object lost after a real grasp, and not resting at the goal: the expert has no label
        if (self.phase in ("lift", "transport", "lower") and not held
                and not bool(st["on_goal_pad"])):
            self.unrecoverable = True
            info.update({"phase": "lost", "unrecoverable": True})
            return self._pack(self._goto(self._hold()), +1.0), info

        # forward-only transitions, each from a MEASURED condition
        if self.phase == "approach":
            if self._at(self.pregrasp_tcp, 0.02):
                self.phase = "grasp"
        elif self.phase == "grasp":
            if held or (self._at(self.grasp_tcp, 0.5 * self.reach_tol_m)
                        and min(st["pad_force"]) > self.close_force_n):
                self.phase = "lift"
        elif self.phase == "lift":
            if float(st["lift"]) >= 0.070 or self._at(self.lift_tcp, 0.010):
                self.phase = "transport"
        elif self.phase == "transport":
            if float(st["goal_dist"]) <= 0.5 * GOAL_TOL_XY_M or self._at(self.goal_tcp, 0.010):
                self.phase = "lower"
        elif self.phase == "lower":
            if abs(float(st["obj_pos"][2]) - float(env.goal_rest_z)) <= 0.020 \
                    or bool(st["on_goal_pad"]) or self._at(self.lower_tcp, 0.008):
                self.phase = "release"
        elif self.phase == "release":
            if bool(st["released"]) and self.ever_grasped:
                self.phase = "hold"

        info["phase"] = self.phase
        if self.phase == "approach":
            return self._pack(self._goto(self.pregrasp_tcp), +1.0), info
        if self.phase == "grasp":
            finger = -1.0 if self._at(self.grasp_tcp, self.reach_tol_m) else +1.0
            return self._pack(self._goto(self.grasp_tcp), finger), info
        if self.phase == "lift":
            return self._pack(self._goto(self.lift_tcp), -1.0), info
        if self.phase == "transport":
            return self._pack(self._goto(self.goal_tcp), -1.0), info
        if self.phase == "lower":
            return self._pack(self._goto(self.lower_tcp), -1.0), info
        if self.phase == "release":
            # hold the measured pose while the jaws open: servoing down to the lower pose while
            # releasing drove the pads into the support (measured: 40 N contact, 7/30 pose-DR
            # episodes aborted on excessive_contact_force)
            return self._pack(self._goto(self._hold()), +1.0), info
        return self._pack(self._goto(self._hold()), +1.0), info

    def _hold(self) -> np.ndarray:
        tcp, _ = self.env.sik.tcp()
        return np.asarray(tcp, dtype=float)

