#!/usr/bin/env python3
"""Six-axis contact observation for M2.2.2 (simulation contact data only).

Everything here comes from MuJoCo's native contact solver. It is NOT a real
six-axis force/torque sensor and must never be reported as one.

Conventions (all documented and unit-checked):
  * MuJoCo mj_contactForce returns the 6D contact force in the *contact frame*
    (columns of data.contact[id].frame). The first 3 numbers are the force,
    which is rotated to the world frame and then into the tool frame.
  * The reported force is the force applied BY the environment ON the peg.
  * Total moment is taken about the tool tip origin O (the fingertip/pad centre
    frame used by the IK, TOOL_OFFSET along the wrist approach axis):
        m_O = sum_i (p_i - O) x f_i        [N*m]
  * Torque about each contact point is ignored (point contacts on a 5 mm
    cylinder; the solver reports ~0 torque per contact).
  * Tool-frame quantities use R_tool = data.xmat[wrist] (columns = tool axes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

WRENCH_KEYS = ("fx", "fy", "fz", "mx", "my", "mz")


@dataclass
class ContactWrench:
    force_tool: np.ndarray = field(default_factory=lambda: np.zeros(3))
    moment_tool: np.ndarray = field(default_factory=lambda: np.zeros(3))
    force_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    n_contacts: int = 0
    peak_point_force: float = 0.0
    peak_point_force_hole: float = 0.0
    force_norm: float = 0.0
    moment_norm: float = 0.0
    points: list = field(default_factory=list)
    hole_only_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    other_force: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def as_array(self) -> np.ndarray:
        return np.concatenate([self.force_tool, self.moment_tool,
                               [self.force_norm, self.moment_norm,
                                self.peak_point_force, float(self.n_contacts)]])


class ContactObserver:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 peg_body: str = "peg_root",
                 wrist_body: str = "item_1/right_wrist_pitch_link",
                 hole_body: str = "hole_root",
                 tool_offset: float = 0.134):
        self.model = model
        self.data = data
        self.peg_id = int(model.body(peg_body).id)
        self.wrist_id = int(model.body(wrist_body).id)
        self.hole_id = int(model.body(hole_body).id)
        self.tool_offset = tool_offset
        self.peg_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == self.peg_id}
        self.hole_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == self.hole_id}
        # wrist joints (indices 4,5,6 of the 7 right-arm DOFs) for saturation
        self.wrist_act = [a for a in range(model.nu)
                          if model.actuator(a).name in (
                              "item_1/right_wrist_roll_joint", "item_1/right_wrist_yaw_joint",
                              "item_1/right_wrist_pitch_joint")]
        self.wrist_dofs = [int(model.jnt_dofadr[int(model.actuator_trnid[a, 0])]) for a in self.wrist_act]
        self.wrist_limits = np.array([max(abs(x) for x in model.actuator_forcerange[a])
                                      for a in self.wrist_act])

    # ---------- frames ----------
    def tool_pose(self):
        R = np.asarray(self.data.xmat[self.wrist_id], dtype=float).reshape(3, 3)
        p = np.asarray(self.data.xpos[self.wrist_id], dtype=float)
        return p, R

    def tool_origin(self):
        p, R = self.tool_pose()
        return p + R @ np.array([self.tool_offset, 0.0, 0.0])

    def wrist_saturation(self):
        """(saturated flags, ratio per wrist joint, saturated count)."""
        f = np.abs(np.asarray(self.data.qfrc_actuator[self.wrist_dofs], dtype=float))
        ratio = f / np.maximum(1e-9, self.wrist_limits)
        sat = ratio >= 0.98
        return sat, ratio, int(np.sum(sat))

    # ---------- contact wrench ----------
    def wrench(self) -> ContactWrench:
        d = self.data
        _, R = self.tool_pose()
        O = self.tool_origin()
        out = ContactWrench()
        f_sum_w = np.zeros(3)
        m_sum_w = np.zeros(3)
        f_hole = np.zeros(3)
        f_other = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            is_peg = (c.geom1 in self.peg_geoms) or (c.geom2 in self.peg_geoms)
            if not is_peg:
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(self.model, d, i, f6)
            frame = np.asarray(c.frame, dtype=float).reshape(3, 3)
            f_world = frame @ f6[:3]
            # point of application: contact position is the midpoint of the pair
            p_w = np.asarray(c.pos, dtype=float)
            is_hole = (c.geom1 in self.hole_geoms) or (c.geom2 in self.hole_geoms)
            # force sign: mj_contactForce gives the force on geom1 from geom2;
            # we want the force ON the peg, so flip when the peg is geom2.
            if c.geom2 in self.peg_geoms:
                f_world = -f_world
            f_sum_w += f_world
            m_sum_w += np.cross(p_w - O, f_world)
            if is_hole:
                f_hole += f_world
                out.peak_point_force_hole = max(out.peak_point_force_hole, float(np.linalg.norm(f_world)))
            else:
                f_other += f_world
            out.points.append({
                "pos_world": p_w.tolist(),
                "force_world": f_world.tolist(),
                "force_tool": (R.T @ f_world).tolist(),
                "norm": float(np.linalg.norm(f_world)),
                "with_hole": bool(is_hole),
            })
            out.peak_point_force = max(out.peak_point_force, float(np.linalg.norm(f_world)))
        out.n_contacts = len(out.points)
        out.force_world = f_sum_w
        out.force_tool = R.T @ f_sum_w
        out.moment_tool = R.T @ m_sum_w
        out.force_norm = float(np.linalg.norm(f_sum_w))
        out.moment_norm = float(np.linalg.norm(m_sum_w))
        out.hole_only_force = R.T @ f_hole
        out.other_force = R.T @ f_other
        return out

    # ---------- weld + diagnostics ----------
    def weld_error(self, eq_id: int = 0) -> dict:
        d, m = self.data, self.model
        if not bool(d.eq_active[eq_id]):
            return {"pos_mm": float("nan"), "rot_rad": float("nan"), "active": False}
        Rp = np.asarray(d.xmat[self.peg_id], dtype=float).reshape(3, 3)
        pp = np.asarray(d.xpos[self.peg_id], dtype=float)
        pw, Rw = self.tool_pose()
        want_p = np.asarray(m.eq_data[eq_id, 3:6], dtype=float)
        want_q = np.asarray(m.eq_data[eq_id, 6:10], dtype=float)
        cur_p = Rw.T @ (pp - pw)
        cur_R = Rw.T @ Rp
        tr = float(np.trace(cur_R))
        ang = math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))
        return {"pos_mm": float(1000.0 * np.linalg.norm(cur_p - want_p)),
                "rot_rad": float(ang), "active": True,
                "want_q_norm": float(np.linalg.norm(want_q))}


def raw_contact_force(data, model, peg_id: int) -> float:
    """Sum of |normal force| over all peg contacts, at the current physics state.

    Cheap enough to call from a per-physics-step watchdog (no allocations other
    than the small 6-vector).
    """
    total = 0.0
    f6 = np.zeros(6)
    peg_geoms = None
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = model.geom_bodyid[c.geom1]
        g2 = model.geom_bodyid[c.geom2]
        if g1 != peg_id and g2 != peg_id:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        total += abs(float(f6[0]))
    return total
