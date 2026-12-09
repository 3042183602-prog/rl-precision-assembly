#!/usr/bin/env python3
"""M2.2.4 measurement: real peg tip, axial insertion depth, geometric validity."""
from __future__ import annotations

import math

import mujoco
import numpy as np


def peg_length_m(model) -> float:
    g = [g for g in range(model.ngeom) if model.geom(g).name and "peg_cylinder" in model.geom(g).name]
    if g:
        return 2.0 * float(model.geom_size[g[0]][1])
    return 0.05


def measure(model, data, peg_id, hole_body, peg_len=None, bore_d=None, peg_d=None):
    """All metrics needed to judge a real insertion (no qpos writes)."""
    L = peg_len if peg_len is not None else peg_length_m(model)
    pid = int(model.body(peg_id).id) if not isinstance(peg_id, int) else peg_id
    hid = int(model.body(hole_body).id) if not isinstance(hole_body, int) else hole_body
    p = np.asarray(data.xpos[pid], dtype=float).copy()
    R = np.asarray(data.xmat[pid], dtype=float).reshape(3, 3).copy()
    axis = R @ np.array([0.0, 0.0, 1.0])          # peg local +z = peg axis
    tip = p - axis * (L / 2.0)                    # the end that goes into the hole
    top = p + axis * (L / 2.0)
    hole_xy = np.asarray(model.body(hid).pos[:2], dtype=float)
    hole_top = float(model.body(hid).pos[2]) + 0.015   # caller can override
    # axial quantities, evaluated for the peg end that is lower in world z
    low = tip if tip[2] < top[2] else top
    high = top if tip[2] < top[2] else tip
    depth = float(hole_top - low[2])                    # >0 means the peg end is below the hole entry
    ang = float(math.degrees(math.acos(min(1.0, abs(axis[2])))))
    r_low = float(np.linalg.norm(low[:2] - hole_xy))
    r_high = float(np.linalg.norm(high[:2] - hole_xy))
    clearance = 0.5 * (bore_d - peg_d) if (bore_d and peg_d) else float("nan")
    # geometric test: the part of the peg below the entry must fit the bore
    inside_len = min(max(depth, 0.0), L)
    inside_ok = bool(np.isfinite(clearance) and inside_len > 0
                     and r_low <= clearance + 0.0005
                     and ang <= math.degrees(math.atan2(2.0 * clearance, max(1e-4, inside_len))) + 3.0)
    # penetration: deepest negative contact distance involving the peg
    pen = 0.0
    f6 = np.zeros(6)
    peg_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == pid}
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 in peg_geoms or c.geom2 in peg_geoms:
            pen = min(pen, float(c.dist))
    return {"peg_pos": p, "R": R, "axis": axis, "tip": tip, "depth_m": depth,
            "angle_deg": ang, "r_tip_mm": 1000.0 * r_low, "r_other_mm": 1000.0 * r_high,
            "clearance_mm": 1000.0 * clearance if np.isfinite(clearance) else float("nan"),
            "inside_len_mm": 1000.0 * inside_len, "inside_ok": inside_ok,
            "max_penetration_mm": 1000.0 * pen}


def judge(m, depth_min_m=0.012, stable_mm=0.5):
    ok = bool(m["depth_m"] >= depth_min_m and m["inside_ok"]
              and m["max_penetration_mm"] >= -0.5)
    return ok, ("depth %.2f mm, inside_ok=%s, angle %.2f deg, r_tip %.2f mm, pen %.3f mm"
                % (1000 * m["depth_m"], m["inside_ok"], m["angle_deg"], m["r_tip_mm"], m["max_penetration_mm"]))
