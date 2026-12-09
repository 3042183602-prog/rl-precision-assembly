#!/usr/bin/env python3
"""Six-axis Cartesian admittance controller for M2.2.2.

A virtual mass-damper-spring model turns the measured contact wrench (tool
frame, see m2_2_2_contact.py) into a tool-pose correction:

    M * ddx + B * dx + K * x = F_ext

The axial channel regulates the contact force to f_desired (input = F_x - F_des),
the lateral and rotational channels are compliant so the peg can yield and
self-align in the hole chamfer. The resulting pose is executed through the
existing numerical IK and the existing joint controller; no vendor actuator
limit is touched and no free-joint qpos is written.

Features required by M2.2.2:
  * low-pass filtering of the wrench
  * velocity, offset and wrench-input limits
  * integration anti-windup (offset clamping + leak)
  * joint-limit avoidance (IK solution rejected when any joint is near a limit)
  * wrist actuator saturation reporting (handled by the expert)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from build_peg_in_hole_scene import PROJECT_ROOT
from m2_2_1_control import rotvec_to_mat

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "m2_2_2" / "admittance.yaml"


def load_admittance_config(path: str | Path | None = None) -> dict:
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG
    return yaml.safe_load(p.read_text(encoding="utf-8"))


@dataclass
class AdmState:
    p_off: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_off: np.ndarray = field(default_factory=lambda: np.zeros(3))
    r_off: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w_off: np.ndarray = field(default_factory=lambda: np.zeros(3))
    f_filt: np.ndarray = field(default_factory=lambda: np.zeros(3))
    m_filt: np.ndarray = field(default_factory=lambda: np.zeros(3))
    f_nominal: float = 0.0
    clipped: bool = False
    saturated_axes: list = field(default_factory=list)


class AdmittanceController:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg if cfg is not None else load_admittance_config()
        t = self.cfg["translational"]
        r = self.cfg["rotational"]
        self.Mt = np.array([t[a]["mass"] for a in "xyz"], dtype=float)
        self.Bt = np.array([t[a]["damping"] for a in "xyz"], dtype=float)
        self.Kt = np.array([t[a]["stiffness"] for a in "xyz"], dtype=float)
        self.Mr = np.array([r[a]["mass"] for a in "xyz"], dtype=float)
        self.Br = np.array([r[a]["damping"] for a in "xyz"], dtype=float)
        self.Kr = np.array([r[a]["stiffness"] for a in "xyz"], dtype=float)
        self.state = AdmState()
        self.f_des = float(self.cfg["f_desired_n"])
        self.f_in_lim = np.asarray(self.cfg["force_input_limit_n"], dtype=float)
        self.m_in_lim = np.asarray(self.cfg["moment_input_limit_nm"], dtype=float)
        self.max_p = float(self.cfg["max_offset_m"])
        self.max_r = float(self.cfg["max_offset_rad"])
        self.max_v = float(self.cfg["max_offset_velocity_m_s"])
        self.max_w = float(self.cfg["max_offset_velocity_rad_s"])
        self.leak = float(self.cfg["offset_leak"])
        self.tau = float(self.cfg["wrench_lowpass_tau_s"])
        self.dt_int = float(self.cfg["integration_dt_s"])

    def reset(self) -> None:
        self.state = AdmState()

    # ---------------- core ----------------
    def update(self, force_tool, moment_tool, dt: float, axial_force: float | None = None) -> AdmState:
        """Integrate the admittance model for one control period."""
        s = self.state
        alpha = dt / (self.tau + dt)
        f_raw = np.asarray(force_tool, dtype=float).copy()
        m_raw = np.asarray(moment_tool, dtype=float).copy()
        s.f_filt = s.f_filt + alpha * (f_raw - s.f_filt)
        s.m_filt = s.m_filt + alpha * (m_raw - s.m_filt)

        # axial channel: force regulation error
        f_ax = float(s.f_filt[0]) if axial_force is None else float(axial_force)
        f_in = np.array([f_ax - self.f_des, s.f_filt[1], s.f_filt[2]], dtype=float)
        s.f_nominal = f_ax
        s.clipped = False
        s.saturated_axes = []
        for i in range(3):
            if abs(f_in[i]) > self.f_in_lim[i]:
                f_in[i] = math.copysign(self.f_in_lim[i], f_in[i])
                s.clipped = True
                s.saturated_axes.append("f" + "xyz"[i])
        m_in = np.clip(s.m_filt, -self.m_in_lim, self.m_in_lim)
        if np.any(np.abs(s.m_filt) > self.m_in_lim):
            s.clipped = True
            s.saturated_axes.append("m")

        n = max(1, int(round(dt / self.dt_int)))
        h = dt / n
        for _ in range(n):
            a_t = (f_in - self.Bt * s.v_off - self.Kt * s.p_off) / self.Mt
            s.v_off = s.v_off + a_t * h
            s.v_off = np.clip(s.v_off, -self.max_v, self.max_v)
            s.p_off = s.p_off + s.v_off * h
            s.p_off = s.p_off * (1.0 - self.leak * h)
            p_norm = float(np.linalg.norm(s.p_off))
            if p_norm > self.max_p:
                s.p_off = s.p_off * (self.max_p / p_norm)
                s.v_off = s.v_off * 0.5          # anti-windup
                s.clipped = True

            a_r = (m_in - self.Br * s.w_off - self.Kr * s.r_off) / self.Mr
            s.w_off = s.w_off + a_r * h
            s.w_off = np.clip(s.w_off, -self.max_w, self.max_w)
            s.r_off = s.r_off + s.w_off * h
            s.r_off = s.r_off * (1.0 - self.leak * h)
            r_norm = float(np.linalg.norm(s.r_off))
            if r_norm > self.max_r:
                s.r_off = s.r_off * (self.max_r / r_norm)
                s.w_off = s.w_off * 0.5
                s.clipped = True
        return s

    def apply(self, nominal_p, nominal_R) -> tuple[np.ndarray, np.ndarray]:
        """Compose the nominal tool pose with the admittance offset."""
        s = self.state
        R = np.asarray(nominal_R, dtype=float)
        p = np.asarray(nominal_p, dtype=float) + R @ s.p_off
        R_cmd = R @ rotvec_to_mat(s.r_off)
        return p, R_cmd

    def axial_offset_mm(self) -> float:
        return float(1000.0 * self.state.p_off[0])
