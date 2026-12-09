#!/usr/bin/env python3
"""P1 - full six-axis action-interface acceptance test.

Round 1 only ever validated the -Z direction. This exercises every axis in both
signs and at several magnitudes, one axis at a time (so a failure can be attributed),
and checks: direction, monotonicity, cross-coupling, accumulated execution error, joint
limit clipping, Jacobian conditioning, the rotation frame, and the control period.

Exit code is non-zero if any assertion fails: the interface must pass before any new
training run is started.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import mujoco  # noqa: E402

from h1_assembly import spec  # noqa: E402
from env_factory import make_env  # noqa: E402

OUT = REPO / "results" / "action_axis_test"
NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw"]
MAGNITUDES = (0.25, 0.5, 1.0)


def rotvec_between(R0, R1):
    dR = np.asarray(R1) @ np.asarray(R0).T
    tr = float(np.trace(dR))
    ang = float(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    n = float(np.linalg.norm(ax))
    return (ax / n * ang) if n > 1e-9 else np.zeros(3)


def jacobian_metrics(env):
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, jacp, jacr, env.ik.body_id)
    J = np.vstack([jacp[:, env.ik.dofs], jacr[:, env.ik.dofs]])
    sv = np.linalg.svd(J, compute_uv=False)
    return {"sigma_min": float(sv.min()), "sigma_max": float(sv.max()),
            "condition": float(sv.max() / max(sv.min(), 1e-12))}


def run_axis(axis: int, sign: int, mag: float, steps: int):
    env = make_env(level="L0", max_steps=60, seed=0)
    env.reset(seed=0)
    tip0, R0 = env.ik.tip_pose(env.data)
    jac0 = jacobian_metrics(env)
    a = np.zeros(6)
    a[axis] = sign * mag
    clip_active = 0
    for _ in range(steps):
        env.step(a)
        q = env._arm_q()
        if np.any(np.abs(q - np.clip(q, env.ik.lo + 0.005, env.ik.hi - 0.005)) > 1e-9):
            clip_active += 1
    tip1, R1 = env.ik.tip_pose(env.data)
    jac1 = jacobian_metrics(env)
    sim_dt = float(env.data.time)
    env.close()
    dp = (tip1 - tip0) * 1000.0
    dr = rotvec_between(R0, R1) * 1000.0
    cmd_p = a[:3] * spec.ACTION_POS_SCALE_M * steps * 1000.0
    cmd_r = a[3:] * spec.ACTION_ROT_SCALE_RAD * steps * 1000.0
    return {"axis": NAMES[axis], "sign": sign, "mag": mag, "steps": steps,
            "commanded_pos_mm": [round(float(x), 4) for x in cmd_p],
            "commanded_rot_mrad": [round(float(x), 4) for x in cmd_r],
            "achieved_pos_mm": [round(float(x), 4) for x in dp],
            "achieved_rot_mrad": [round(float(x), 4) for x in dr],
            "clip_steps": int(clip_active), "sim_time_s": round(sim_dt, 4),
            "jacobian": jac0, "jacobian_after": jac1}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    rows = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(("PASS  " if ok else "FAIL  ") + name + "  -- " + str(detail))

    print("=== control period ===")
    env = make_env(level="L0", max_steps=10, seed=0)
    env.reset(seed=0)
    t0 = float(env.data.time)
    env.step(np.zeros(6))
    t1 = float(env.data.time)
    env.close()
    period = t1 - t0
    check("control period is 1/20 s", abs(period - 0.05) < 1e-6,
          "measured %.5f s (CONTROL_HZ=%d)" % (period, spec.CONTROL_HZ))

    print("")
    print("=== per-axis, per-sign, per-magnitude (1 step and 5 steps) ===")
    print("%-6s %5s %6s %5s %10s %10s %10s %10s %6s" % (
        "axis", "sign", "mag", "steps", "cmd_p_mm", "ach_p_mm", "cmd_r_mrad", "ach_r_mrad", "clip"))
    for axis in range(6):
        for sign in (1, -1):
            for mag in MAGNITUDES:
                for steps in (1, 5):
                    r = run_axis(axis, sign, mag, steps)
                    r["axis_index"] = axis
                    rows.append(r)
                    print("%-6s %5d %6.2f %5d %10.2f %10.2f %10.2f %10.2f %6d" % (
                        r["axis"], sign, mag, steps,
                        r["commanded_pos_mm"][axis] if axis < 3 else 0.0,
                        r["achieved_pos_mm"][axis] if axis < 3 else 0.0,
                        r["commanded_rot_mrad"][axis - 3] if axis >= 3 else 0.0,
                        r["achieved_rot_mrad"][axis - 3] if axis >= 3 else 0.0,
                        r["clip_steps"]))

    print("")
    print("=== assertions ===")
    # 1. translation axes: correct sign, and a meaningful fraction of the command
    for axis in range(3):
        for sign in (1, -1):
            sel = [r for r in rows if r["axis_index"] == axis and r["sign"] == sign
                   and r["mag"] == 1.0 and r["steps"] == 5]
            r = sel[0]
            ach = r["achieved_pos_mm"][axis]
            ratio = ach / r["commanded_pos_mm"][axis]
            ok = (np.sign(ach) == sign) and (0.25 <= ratio <= 1.1)
            check("translation %s sign=%+d direction and gain" % (NAMES[axis], sign), ok,
                  "achieved %+.2f mm, ratio %.2f (rate-limited servos, <1 is expected)" % (ach, ratio))

    # 2. rotation axes: correct sign of the corresponding world-axis rotation
    for axis in range(3, 6):
        for sign in (1, -1):
            sel = [r for r in rows if r["axis_index"] == axis and r["sign"] == sign
                   and r["mag"] == 1.0 and r["steps"] == 5]
            r = sel[0]
            comp = r["achieved_rot_mrad"][axis - 3]
            cmd = r["commanded_rot_mrad"][axis - 3]
            ratio = comp / cmd if abs(cmd) > 1e-9 else 0.0
            ok = (np.sign(comp) == sign) and (0.05 <= abs(ratio) <= 1.1)
            check("rotation %s sign=%+d direction" % (NAMES[axis], sign), ok,
                  "achieved %+.2f mrad about world %s, ratio %.2f" % (
                      comp, "xyz"[axis - 3], ratio))

    # 3. monotonicity in magnitude (1 step, |ach| must grow with |mag|)
    mono_fail = []
    for axis in range(6):
        for sign in (1, -1):
            vals = []
            for mag in MAGNITUDES:
                r = [x for x in rows if x["axis_index"] == axis and x["sign"] == sign
                     and x["mag"] == mag and x["steps"] == 1][0]
                v = (abs(r["achieved_pos_mm"][axis]) if axis < 3
                     else abs(r["achieved_rot_mrad"][axis - 3]))
                vals.append(v)
            if not all(b > a * 1.05 for a, b in zip(vals, vals[1:])):
                mono_fail.append((NAMES[axis], sign, [round(v, 3) for v in vals]))
    check("monotone response in action magnitude (all axes/signs)", not mono_fail,
          "non-monotone: %s" % (mono_fail if mono_fail else "none"))

    # 4. cross-coupling for translations
    worst = 0.0
    worst_name = ""
    for axis in range(3):
        for sign in (1, -1):
            r = [x for x in rows if x["axis_index"] == axis and x["sign"] == sign
                 and x["mag"] == 1.0 and x["steps"] == 5][0]
            dp = np.abs(r["achieved_pos_mm"])
            on = dp[axis]
            off = max(np.delete(dp, axis))
            c = off / max(on, 1e-9)
            if c > worst:
                worst, worst_name = c, "%s sign=%+d" % (NAMES[axis], sign)
    check("translation cross-coupling < 0.5", worst < 0.5,
          "worst %.2f at %s" % (worst, worst_name))

    # 5. accumulated execution error over 10 consecutive identical steps
    env = make_env(level="L0", max_steps=40, seed=0)
    env.reset(seed=0)
    tip0, _ = env.ik.tip_pose(env.data)
    a = np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    single = None
    prev = tip0.copy()
    per_step = []
    for k in range(10):
        env.step(a)
        now, _ = env.ik.tip_pose(env.data)
        per_step.append(float(np.linalg.norm(now - prev)) * 1000.0)
        prev = now.copy()
    env.close()
    total = float(np.linalg.norm(prev - tip0)) * 1000.0
    sum_steps = float(np.sum(per_step))
    rel = abs(total - sum_steps) / max(sum_steps, 1e-9)
    check("accumulated motion consistent over 10 steps", rel < 0.35,
          "total %.2f mm vs sum of per-step %.2f mm (rel diff %.3f); per-step %s" % (
              total, sum_steps, rel, [round(x, 2) for x in per_step]))

    # 6. joint limit clipping must not occur in nominal single-axis motion
    clip_total = int(sum(r["clip_steps"] for r in rows))
    check("no joint-limit clipping in nominal motion", clip_total == 0,
          "clipped steps over all %d trials: %d" % (len(rows), clip_total))

    # 7. Jacobian conditioning along the descent (singularity check)
    sig = [r["jacobian"]["sigma_min"] for r in rows]
    cond = [r["jacobian"]["condition"] for r in rows]
    check("Jacobian well conditioned at the operating point", min(sig) > 1e-3,
          "sigma_min >= %.4f, condition <= %.1f (at reset pose)" % (min(sig), max(cond)))

    payload = {"control_hz": spec.CONTROL_HZ,
               "action_pos_scale_m": spec.ACTION_POS_SCALE_M,
               "action_rot_scale_rad": spec.ACTION_ROT_SCALE_RAD,
               "rows": rows, "checks": checks,
               "all_pass": all(c["pass"] for c in checks)}
    (OUT / "action_axis_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    npass = sum(1 for c in checks if c["pass"])
    print("")
    print("%d/%d checks passed -> %s" % (npass, len(checks), OUT / "action_axis_test.json"))
    return 0 if npass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
