#!/usr/bin/env python3
"""M2.2.2 expert = M2.2.1 phase machine + six-axis admittance insertion.

Design choice: the M2.2.1 expert already reaches the hole with 0.4-0.8 mm lateral
accuracy and inserts 7-9 mm before jamming. M2.2.2 therefore reuses that proven
phase machine / position loop verbatim and adds exactly two things:

  1. a six-axis Cartesian admittance offset (tool frame) composed on top of the
     position loop command, so the peg yields laterally / rotates under contact
     and can follow the chamfer instead of being forced through it;
  2. a contact-force watchdog that runs after *every* MuJoCo physics step and
     aborts the episode immediately (raw force, not the filtered value, not once
     per control period).

The weld keeps torquescale = 1 (no rotational compliance hack). Actuator limits,
collision settings and the upstream model are untouched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from m2_2_1_expert import (DT, GRIP_ABOVE_CENTRE, PEG_HALF, R_TOP, SUCCESS_DEPTH_MM,
                           SUCCESS_VERT, SUCCESS_XY_MM, EpisodeConfig, EpisodeResult,
                           ExpertRunner, TIP_TO_PEG_BOTTOM)
from m2_2_1_control import rotvec_to_mat
from m2_2_2_admittance import AdmittanceController, load_admittance_config
from m2_2_2_contact import ContactObserver, raw_contact_force
from m2_2_kinematics import rotation_error


class M222Expert(ExpertRunner):
    def __init__(self, level="L0", variant="chamfer", seed=0, record=False,
                 admittance_cfg=None, image_every=6, image_size=160):
        super().__init__(EpisodeConfig(level=level, variant=variant, seed=seed,
                                       record=record, image_every=image_every,
                                       image_size=image_size))
        self.obs = ContactObserver(self.model, self.data, tool_offset=self.ctl.ik.tool_offset
                                   if hasattr(self.ctl.ik, "tool_offset") else 0.134)
        self.adm = AdmittanceController(load_admittance_config(admittance_cfg))
        self.acfg = self.adm.cfg
        self.abort_n = float(self.acfg["insertion"]["force_abort_n"])
        self.contact_thr = float(self.acfg["insertion"]["contact_force_threshold_n"])
        self.guard = {}

    # ---------------- reset: reuse M2.2.1 and clear new state ----------------
    def reset(self):
        start = super().reset()
        self.adm.reset()
        self.guard = {"first": None, "peak": 0.0, "abort": None, "trips": 0}
        w = self.obs.wrench()
        start["wrench0_tool"] = [round(float(x), 5) for x in w.force_tool]
        start["wrench0_norm_n"] = round(w.force_norm, 5)
        start["weld"] = self.obs.weld_error()
        return start

    def _watchdog(self, data) -> bool:
        f = raw_contact_force(data, self.model, self.peg_id)
        self.guard["peak"] = max(self.guard["peak"], f)
        if f > self.contact_thr and self.guard["first"] is None:
            self.guard["first"] = float(data.time)
        if f > self.abort_n:
            self.guard["abort"] = float(data.time)
            self.guard["trips"] += 1
            return True
        return False

    # ---------------- one control step (position loop + admittance) ----------------
    def step_control(self, target_p, target_R, gain: float = 0.6, step_clip: float = 0.0010,
                     rot_clip: float = 0.01):
        tip, R = self.ctl.ee_pose()
        ep = np.asarray(target_p, float) - tip
        er = rotation_error(R, np.asarray(target_R, float))
        n = float(np.linalg.norm(ep))
        d_inc = gain * (ep if n <= step_clip else ep * (step_clip / n))
        rn = float(np.linalg.norm(er))
        d_rot = gain * (er if rn <= rot_clip else er * (rot_clip / rn))
        self.cmd_p = self.cmd_p + d_inc
        off = self.cmd_p - np.asarray(target_p, float)
        off[:2] = np.clip(off[:2], -0.0015, 0.0015)
        off[2] = np.clip(off[2], -0.004, 0.004)
        self.cmd_p = np.asarray(target_p, float) + off
        self.cmd_R = rotvec_to_mat(d_rot) @ R

        w = self.obs.wrench()
        self.adm.update(w.force_tool, w.moment_tool, DT)
        p_cmd, R_cmd = self.adm.apply(self.cmd_p, self.cmd_R)

        res = self.ctl.ik.solve_tip(p_cmd, R_cmd, np.asarray(self.ctl.q_cmd, dtype=float),
                                    max_iter=250)
        margin = float(np.min(np.minimum(res.q - self.ctl.ik.lo, self.ctl.ik.hi - res.q)))
        if res.position_error < 2e-3 and margin > float(self.acfg["ik"]["min_joint_margin"]):
            self.ctl.q_cmd = np.asarray(res.q, dtype=float).copy()
        aborted = self.ctl.physics(DT, watchdog=self._watchdog)
        if aborted:
            raise _ForceAbort(f"raw contact force above {self.abort_n} N")
        action = np.concatenate([d_inc, d_rot, [1.0]])
        return action, n

    # ---------------- richer logging ----------------
    def _log(self, action, reward, phase, progress, done, fail_reason):
        super()._log(action, reward, phase, progress, done, fail_reason)
        w = self.obs.wrench()
        sat, ratio, nsat = self.obs.wrist_saturation()
        weld = self.obs.weld_error()
        rec = self.records[-1]
        rec["wrench_tool"] = np.asarray(w.as_array(), dtype=np.float32)
        rec["force_norm"] = np.float32(w.force_norm)
        rec["moment_norm"] = np.float32(w.moment_norm)
        rec["peak_point_force"] = np.float32(w.peak_point_force)
        rec["hole_force_tool"] = np.asarray(w.hole_only_force, dtype=np.float32)
        rec["weld_pos_mm"] = np.float32(weld["pos_mm"])
        rec["weld_rot_rad"] = np.float32(weld["rot_rad"])
        rec["wrist_sat"] = int(nsat)
        rec["wrist_ratio_max"] = np.float32(float(ratio.max()))
        rec["adm_offset_mm"] = np.asarray(self.adm.state.p_off * 1000.0, dtype=np.float32)
        rec["adm_rot_rad"] = np.asarray(self.adm.state.r_off, dtype=np.float32)
        self.gt_records[-1]["wrench_tool"] = w.as_array().round(5).tolist()
        self.gt_records[-1]["hole_force_tool"] = w.hole_only_force.round(5).tolist()
        self.gt_records[-1]["peak_point_force"] = round(w.peak_point_force, 5)
        self.gt_records[-1]["weld_pos_mm"] = round(weld["pos_mm"], 5)
        self.gt_records[-1]["weld_rot_rad"] = round(weld["rot_rad"], 6)
        self.gt_records[-1]["wrist_sat"] = int(nsat)

    # ---------------- run with force-abort handling ----------------
    def run(self):  # type: ignore[override]
        from m2_2_1_expert import EpisodeResult

        sat_steps = {"n": 0}
        orig_step = ExpertRunner.step_control

        try:
            res: EpisodeResult = super().run()
        except _ForceAbort as exc:
            tip, R = self.ctl.ee_pose()
            p = np.asarray(self.data.xpos[self.peg_id])
            depth = float(max(0.0, self.hole_top - (p[2] - PEG_HALF)))
            res = EpisodeResult(level=self.ecfg.level, variant=self.ecfg.variant,
                                seed=self.ecfg.seed, success=False, success_held=False,
                                depth_mm=round(1000 * depth, 3),
                                xy_mm=round(1000 * float(np.linalg.norm(p[:2] - self.hole_xy)), 3),
                                verticality=round(float(abs(np.asarray(self.data.xmat[self.peg_id]).reshape(3, 3)[2, 2])), 5),
                                peak_force_n=round(self.guard["peak"], 3), steps=len(self.records),
                                fail_reason=str(exc), phase_log=[], control={})
        # extra M2.2.2 diagnostics
        first, abort_t, peak = self.guard["first"], self.guard["abort"], self.guard["peak"]
        sat_total = int(sum(int(r.get("wrist_sat", 0) > 0) for r in self.records))
        res.control.update({
            "contact_guard": {
                "threshold_n": self.contact_thr, "abort_n": self.abort_n,
                "first_exceed_s": round(first, 4) if first else -1.0,
                "abort_s": round(abort_t, 4) if abort_t else -1.0,
                "abort_delay_s": round(abort_t - first, 4) if (first and abort_t) else -1.0,
                "peak_raw_n": round(peak, 3),
                "checked_every_physics_step": True,
                "physics_timestep_s": float(self.model.opt.timestep),
                "control_period_s": DT,
            },
            "wrist_saturation_steps": sat_total,
            "wrist_saturation_ratio_max": round(max([float(r.get("wrist_ratio_max", 0.0)) for r in self.records] or [0.0]), 4),
            "admittance": {"config": self.acfg,
                           "max_offset_mm": round(1000.0 * float(np.max(np.linalg.norm(
                               np.asarray([r.get("adm_offset_mm", [0, 0, 0]) for r in self.records]).reshape(-1, 3), axis=1))), 4)
                           if self.records else 0.0},
            "wrench_note": "tool-frame MuJoCo contact wrench (simulation), not a physical F/T sensor",
        })
        # peak per contact point over the episode
        res.control["peak_point_force_n"] = round(max([float(r.get("peak_point_force", 0.0)) for r in self.records] or [0.0]), 3)
        res.control["hole_force_peak_n"] = round(max([float(np.linalg.norm(r.get("hole_force_tool", [0, 0, 0]))) for r in self.records] or [0.0]), 3)
        res.control["weld_error_max"] = {
            "pos_mm": round(max([float(r.get("weld_pos_mm", 0.0)) for r in self.records] or [0.0]), 4),
            "rot_rad": round(max([float(r.get("weld_rot_rad", 0.0)) for r in self.records] or [0.0]), 6),
        }
        return res


class _ForceAbort(RuntimeError):
    pass