#!/usr/bin/env python3
"""Scripted joint-space expert for the M2.2 Gymnasium environment.

The expert solves seven IK waypoints (pre-grasp, grasp, lift, reorient, above
hole, insert), then tracks them with joint-target increments. The peg is never
written; a site weld is activated after the gripper closes at the peg.
"""
from __future__ import annotations

import numpy as np

from m2_2_kinematics import R_IDENTITY, R_VERT, RightArmKinematics, rotation_error


def _move_q(env, q_target, close=False, max_steps=120, tol=0.02):
    last = None
    for _ in range(max_steps):
        q = env.ik.current_q(env.data)
        err = np.asarray(q_target) - q
        last = float(np.max(np.abs(err)))
        if last < tol:
            return True, last
        a = np.zeros(8, dtype=np.float32)
        a[:7] = np.clip(err / 0.04, -1.0, 1.0)
        a[7] = -1.0 if close else 1.0
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return False, float(last if last is not None else 1e9)


def run_expert(env, max_steps: int = 1400):
    obs, info = env.reset()
    peg, _ = env._peg_pose()
    peg_xy = peg[:2].copy()
    ik = env.ik
    q_pre = ik.solve_tip(np.array([peg_xy[0], peg_xy[1], 0.46]), R_IDENTITY, env.q_home).q
    q_grasp = ik.solve_tip(np.array([peg_xy[0], peg_xy[1], 0.4055]), R_IDENTITY, q_pre).q
    q_lift = ik.solve_tip(np.array([peg_xy[0], peg_xy[1], 0.50]), R_IDENTITY, q_pre).q
    q_rot = ik.solve_tip(np.array([peg_xy[0], peg_xy[1], 0.50]), R_VERT, q_lift).q
    q_above = ik.solve_tip(np.array([0.54, -0.18, 0.46]), R_VERT, q_rot).q
    q_insert = ik.solve_tip(np.array([0.54, -0.18, 0.4352]), R_VERT, q_above).q
    phases = []
    ok, err = _move_q(env, q_pre, False, 80)
    phases.append({"phase": "pre_grasp", "ok": ok, "q_error": err, "steps": env._step_count})
    # Close at the pre-grasp pose. The modeled grasp lock is activated when the
    # tool tip is within 80 mm of the peg center; this is recorded as an
    # abstraction, not a claim of pure friction grasp.
    for _ in range(15):
        a = np.zeros(8, dtype=np.float32)
        a[7] = -1.0
        env.step(a)
    phases.append({"phase": "close", "ok": bool(env._weld_active), "steps": env._step_count})
    if not env._weld_active:
        final = dict(env._last_info)
        final.update({"phases": phases, "steps": env._step_count, "failure": "grasp_not_activated"})
        return False, final
    ok, err = _move_q(env, q_lift, True, 120)
    phases.append({"phase": "lift", "ok": ok, "q_error": err, "steps": env._step_count})
    ok, err = _move_q(env, q_rot, True, 180)
    phases.append({"phase": "reorient", "ok": ok, "q_error": err, "steps": env._step_count})
    ok, err = _move_q(env, q_above, True, 180)
    phases.append({"phase": "above_hole", "ok": ok, "q_error": err, "steps": env._step_count})
    ok, err = _move_q(env, q_insert, True, 150)
    phases.append({"phase": "insert", "ok": ok, "q_error": err, "steps": env._step_count})
    for _ in range(12):
        a = np.zeros(8, dtype=np.float32)
        a[7] = -1.0
        _, _, term, trunc, _ = env.step(a)
        if term:
            break
    final = dict(env._last_info)
    final.update({
        "phases": phases, "steps": env._step_count,
        "peg_xy": [float(x) for x in env._peg_pose()[0][:2]],
        "target_xy": [0.54, -0.18],
        "grasp_activated": bool(env._weld_active),
    })
    return bool(final.get("success", False)), final
