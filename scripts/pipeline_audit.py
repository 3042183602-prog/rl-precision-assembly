#!/usr/bin/env python3
"""Action / observation pipeline audit for the H1 assembly MDP.

Directly answers the round-1 failure signature: mean a_z = +0.57 (climbing) with depth
pinned at 0.00 mm. It characterises every action component, checks the sign and frame of
the action->motion map, measures IK / rate saturation, and inspects the observation
normalisation for the channels the policy actually uses.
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

OUT = REPO / "results" / "pipeline_audit"
NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw"]


def stats(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max())}


def sign_frame_check() -> list[dict]:
    """Apply +1 on each axis for 3 steps from reset; measure the tool displacement."""
    rows = []
    for axis in range(6):
        env = make_env(level="L0", max_steps=20, seed=0)
        env.reset(seed=0)
        tip0, R0 = env.ik.tip_pose(env.data)
        a = np.zeros(6)
        a[axis] = 1.0
        for _ in range(3):
            env.step(a)
        tip1, R1 = env.ik.tip_pose(env.data)
        dp = (tip1 - tip0) * 1000.0
        # rotation vector taking R0 to R1, world frame
        dR = R1 @ R0.T
        tr = float(np.trace(dR))
        ang = float(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        n = float(np.linalg.norm(ax))
        dr = (ax / n * ang) if n > 1e-9 else np.zeros(3)
        rows.append({"axis": NAMES[axis],
                     "tool_delta_mm": [round(float(x), 3) for x in dp],
                     "rot_delta_mrad": [round(float(x) * 1000, 3) for x in dr],
                     "expected": ("-z" if axis == 2 else "+z" if axis == 2 else
                                  ["+x", "+y", "-z", "rot about x", "rot about y",
                                   "rot about z"][axis])})
        env.close()
    return rows


def saturation(env) -> dict:
    """Ratio of achieved to commanded tool displacement, and its distribution."""
    ratios, cmd_mag, ach_mag = [], [], []
    tip_prev, _ = env.ik.tip_pose(env.data)
    for axis in range(3):
        for mag in (0.2, 0.5, 1.0):
            env.reset(seed=7)
            tip_prev, _ = env.ik.tip_pose(env.data)
            a = np.zeros(6)
            a[axis] = -mag
            env.step(a)
            tip_now, _ = env.ik.tip_pose(env.data)
            cmd = float(np.linalg.norm(a[:3] * spec.ACTION_POS_SCALE_M)) * 1000.0
            ach = float(np.linalg.norm(tip_now - tip_prev)) * 1000.0
            cmd_mag.append(cmd)
            ach_mag.append(ach)
            ratios.append(ach / cmd if cmd > 1e-9 else 0.0)
    return {"commanded_mm": [round(x, 3) for x in cmd_mag],
            "achieved_mm": [round(x, 3) for x in ach_mag],
            "ratio": [round(x, 3) for x in ratios],
            "monotone_in_magnitude": bool(np.all(np.diff(ach_mag[:3]) > 0)),
            "note": ("ratio < 1 is the servo rate limit, not saturation of the action: "
                     "what matters is that achieved grows monotonically with commanded")}


def rollout_stats(model_path: str | None) -> dict:
    """Per-component action and observation statistics over a full rollout."""
    env = make_env(level="L0", max_steps=100, seed=11)
    obs, info = env.reset(seed=11)
    model = None
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
    acts, obss = [], []
    done = False
    steps = 0
    while not done and steps < 100:
        if model is not None:
            a, _ = model.predict(obs, deterministic=True)
        else:
            a = np.zeros(6)
        obs, r, term, trunc, info = env.step(a)
        acts.append(np.asarray(a, dtype=float))
        obss.append(np.asarray(obs, dtype=float))
        steps += 1
        done = bool(term or trunc)
    env.close()
    acts = np.asarray(acts)
    obss = np.asarray(obss)
    return {"policy": model_path or "zero_action",
            "steps": steps, "success": bool(info["success"]),
            "term_reason": info["term_reason"],
            "action_components": {NAMES[i]: stats(acts[:, i]) for i in range(6)},
            "action_mean_vector": [round(float(x), 4) for x in acts.mean(axis=0)],
            "observation_components": {
                "q_pos": stats(obss[:, 0:7]), "q_vel": stats(obss[:, 7:14]),
                "pos_err": stats(obss[:, 14:17]), "rot_err": stats(obss[:, 17:20]),
                "wrench": stats(obss[:, 20:26]), "peg_vel": stats(obss[:, 26:29]),
                "scalars": stats(obss[:, 29:32])}}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model = sys.argv[1] if len(sys.argv) > 1 else None

    print("=== 1. action sign / frame check (a=+1 on one axis for 3 steps) ===")
    rows = sign_frame_check()
    for r in rows:
        print("  %-6s tool delta %-26s rot delta %-24s expected %s" % (
            r["axis"], r["tool_delta_mm"], r["rot_delta_mrad"], r["expected"]))

    print("")
    print("=== 2. rate saturation (commanded vs achieved tool displacement) ===")
    env = make_env(level="L0", max_steps=20, seed=0)
    sat = saturation(env)
    env.close()
    for c, a_, r_ in zip(sat["commanded_mm"], sat["achieved_mm"], sat["ratio"]):
        print("  commanded %6.2f mm -> achieved %6.2f mm (ratio %.2f)" % (c, a_, r_))
    print("  monotone in magnitude:", sat["monotone_in_magnitude"])

    print("")
    print("=== 3. rollout action / observation statistics ===")
    rs = rollout_stats(model)
    print("  policy=%s steps=%d success=%s reason=%s" % (
        rs["policy"], rs["steps"], rs["success"], rs["term_reason"]))
    print("  %-8s %9s %9s %9s %9s" % ("action", "mean", "std", "min", "max"))
    for k, v in rs["action_components"].items():
        print("  %-8s %9.4f %9.4f %9.4f %9.4f" % (k, v["mean"], v["std"], v["min"], v["max"]))
    print("  mean action vector:", rs["action_mean_vector"])
    print("  %-10s %9s %9s %9s %9s" % ("obs block", "mean", "std", "min", "max"))
    for k, v in rs["observation_components"].items():
        print("  %-10s %9.4f %9.4f %9.4f %9.4f" % (k, v["mean"], v["std"], v["min"], v["max"]))

    payload = {"spec": {"action_scale_m": spec.ACTION_POS_SCALE_M,
                        "rot_scale_rad": spec.ACTION_ROT_SCALE_RAD,
                        "control_hz": spec.CONTROL_HZ,
                        "obs_scale": spec.OBS_SCALE},
               "sign_frame": rows, "saturation": sat, "rollout": rs}
    (OUT / "pipeline_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("")
    print("wrote %s" % (OUT / "pipeline_audit.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
