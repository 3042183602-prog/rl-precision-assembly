#!/usr/bin/env python3
"""STAGE 1 - attitude control precision diagnosis (ZERITH-H1 peg-in-hole).

L4 needs the peg axis within 0.573 deg of vertical (atan(0.25 mm / 25 mm)) while the
observed attitude wobble is about 1 deg. This script decomposes that wobble.

Decomposition used throughout:
    peg_axis_actual = R_wrist_actual @ c   (c = peg axis in the wrist frame, set by the weld)
    peg_axis_cmd    = R_wrist_cmd    @ c
    target error    = angle(peg_axis_cmd, z)      what the controller is ASKED for
    tracking error  = angle(peg_axis_actual, cmd) how far it actually gets

Four measurements:
  A. static hold in free space -> target error vs tracking error vs noise
  B. step response             -> is the tracking error a slow sag or an oscillation
  C. torso trace               -> body_pitch/body_yaw are ANCESTORS of the arm
  D. contact                   -> how much extra tilt appears once the peg touches
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from h1_assembly import spec  # noqa: E402
from env_factory import make_env  # noqa: E402

OUT = REPO / "results" / "attitude_diagnosis"


def ang_between(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


def rot_angle(R1, R2):
    dR = np.asarray(R1, float) @ np.asarray(R2, float).T
    tr = float(np.trace(dR))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))


def qa(m, d, name):
    j = int(m.joint(name).id)
    return float(d.qpos[int(m.jnt_qposadr[j])])


def stats(x):
    x = np.asarray(x, float)
    return {"mean": round(float(x.mean()), 4), "std": round(float(x.std()), 4),
            "min": round(float(x.min()), 4), "max": round(float(x.max()), 4)}


def measure(env, R_cmd, peg_axis_weld):
    m, d = env.model, env.data
    R_act = np.asarray(d.xmat[env.ik.body_id], float).reshape(3, 3).copy()
    peg_axis = env.perc.peg_axis()
    cmd_axis = np.asarray(R_cmd, float) @ peg_axis_weld
    return {
        "peg_tilt_deg": ang_between(peg_axis, [0.0, 0.0, 1.0]),
        "target_tilt_deg": ang_between(cmd_axis, [0.0, 0.0, 1.0]),
        "track_err_deg": rot_angle(R_act, R_cmd),
        "body_pitch_deg": float(np.degrees(qa(m, d, "item_1/body_pitch_joint"))),
        "body_yaw_deg": float(np.degrees(qa(m, d, "item_1/body_yaw_joint"))),
        "wrist_roll_deg": float(np.degrees(qa(m, d, "item_1/right_wrist_roll_joint"))),
        "wrist_yaw_deg": float(np.degrees(qa(m, d, "item_1/right_wrist_yaw_joint"))),
        "wrist_pitch_deg": float(np.degrees(qa(m, d, "item_1/right_wrist_pitch_joint"))),
        "force_n": float(env.perc.contact_force_norm()),
    }


def hold_test(env, steps=150):
    env.reset(seed=4)
    d = env.data
    R_act0 = np.asarray(d.xmat[env.ik.body_id], float).reshape(3, 3).copy()
    peg_axis_weld = R_act0.T @ env.perc.peg_axis()
    rows = []
    for _ in range(steps):
        env.step(np.zeros(6))
        rows.append(measure(env, env._cart_R_cmd, peg_axis_weld))
    return rows


def step_response(env, steps=40):
    env.reset(seed=5)
    d = env.data
    R_act0 = np.asarray(d.xmat[env.ik.body_id], float).reshape(3, 3).copy()
    peg_axis_weld = R_act0.T @ env.perc.peg_axis()
    rows = []
    for k in range(steps):
        a = np.zeros(6)
        if 10 <= k < 16:
            a[4] = 0.35
        env.step(a)
        rows.append(measure(env, env._cart_R_cmd, peg_axis_weld))
    return rows


def contact_test(env, steps=60):
    env.reset(seed=6, options={"dr_override": {"lateral_xy": np.array([0.009, 0.0])}})
    d = env.data
    R_act0 = np.asarray(d.xmat[env.ik.body_id], float).reshape(3, 3).copy()
    peg_axis_weld = R_act0.T @ env.perc.peg_axis()
    rows = []
    for _ in range(steps):
        a = np.array([0.0, 0.0, -0.9, 0.0, 0.0, 0.0])
        env.step(a)
        r = measure(env, env._cart_R_cmd, peg_axis_weld)
        rows.append(r)
        if r["force_n"] > 0.5:
            break
    return rows


KEYS = ["peg_tilt_deg", "target_tilt_deg", "track_err_deg", "body_pitch_deg",
        "body_yaw_deg", "wrist_roll_deg", "wrist_yaw_deg", "wrist_pitch_deg", "force_n"]


def show(name, rows):
    out = {k: stats([r[k] for r in rows]) for k in KEYS}
    print("  -- %s (n=%d) --" % (name, len(rows)))
    print("     %-16s %9s %9s %9s %9s" % ("quantity", "mean", "std", "min", "max"))
    for k in KEYS:
        s = out[k]
        print("     %-16s %9.4f %9.4f %9.4f %9.4f" % (k, s["mean"], s["std"], s["min"], s["max"]))
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = make_env(level="L0", max_steps=200, seed=0)
    result = {}

    print("=== A. static hold in free space (zero action, 150 steps) ===")
    hold = hold_test(env)
    result["A_hold"] = show("hold", hold)

    peg = np.array([r["peg_tilt_deg"] for r in hold])
    tgt = np.array([r["target_tilt_deg"] for r in hold])
    trk = np.array([r["track_err_deg"] for r in hold])
    bp = np.array([r["body_pitch_deg"] for r in hold])
    by = np.array([r["body_yaw_deg"] for r in hold])
    result["A_decomposition"] = {
        "peg_tilt_mean_deg": round(float(peg.mean()), 4),
        "peg_tilt_std_deg": round(float(peg.std()), 4),
        "target_tilt_mean_deg": round(float(tgt.mean()), 4),
        "target_tilt_std_deg": round(float(tgt.std()), 4),
        "track_err_mean_deg": round(float(trk.mean()), 4),
        "track_err_std_deg": round(float(trk.std()), 4),
        "body_pitch_drift_deg": round(float(bp[-1] - bp[0]), 4),
        "body_yaw_drift_deg": round(float(by[-1] - by[0]), 4),
        "corr_peg_tilt_vs_tracking": round(float(np.corrcoef(peg, trk)[0, 1]), 4),
        "corr_peg_tilt_vs_body_pitch": round(float(np.corrcoef(peg, bp)[0, 1]), 4),
    }
    print("  target err %.4f deg (std %.4f); tracking err %.4f deg (std %.4f); body_pitch drift %.4f deg"
          % (tgt.mean(), tgt.std(), trk.mean(), trk.std(), bp[-1] - bp[0]))

    print("")
    print("=== B. step response (command +pitch 0.35 for 6 steps, then hold) ===")
    step = step_response(env)
    result["B_step"] = show("step", step)
    settle = [r["track_err_deg"] for r in step[16:]]
    result["B_settling"] = {"peak_track_err_deg": round(max(r["track_err_deg"] for r in step), 4),
                            "post_command_mean_deg": round(float(np.mean(settle)), 4),
                            "post_command_std_deg": round(float(np.std(settle)), 4)}
    print("  peak tracking err %.4f deg; residual after command %.4f deg (std %.4f)"
          % (result["B_settling"]["peak_track_err_deg"],
             result["B_settling"]["post_command_mean_deg"],
             result["B_settling"]["post_command_std_deg"]))

    print("")
    print("=== C. contact (descend 9 mm off-centre until first touch) ===")
    cont = contact_test(env)
    result["C_contact"] = show("contact", cont)
    before = [r["peg_tilt_deg"] for r in cont if r["force_n"] < 0.1]
    after = [r["peg_tilt_deg"] for r in cont if r["force_n"] >= 0.1]
    result["C_contact_split"] = {
        "before_contact_mean_deg": round(float(np.mean(before)), 4) if before else None,
        "after_contact_mean_deg": round(float(np.mean(after)), 4) if after else None,
        "after_contact_std_deg": round(float(np.std(after)), 4) if after else None,
        "n_after": len(after)}
    print("  before contact %s deg; after contact %s deg (n=%d)"
          % (result["C_contact_split"]["before_contact_mean_deg"],
             result["C_contact_split"]["after_contact_mean_deg"], len(after)))

    env.close()
    l4 = float(np.degrees(np.arctan(0.00025 / spec.PEG_HALF_LENGTH_M)))
    result["l4_requirement_deg"] = round(l4, 4)
    (OUT / "attitude_diagnosis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("")
    print("L4 attitude budget = %.4f deg" % l4)
    print("wrote %s" % (OUT / "attitude_diagnosis.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
