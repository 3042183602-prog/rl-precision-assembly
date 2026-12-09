#!/usr/bin/env python3
"""Traditional-control Expert baseline for the H1 peg-in-hole task.

The controller drives the SAME 6-D action interface as the RL policies (same clipping,
same step budget), but it may read the measured peg/bore pose directly -- that is what
makes it a privileged baseline, and it is reported as such. Phases follow the task
book: search -> coarse align -> fine insert.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from h1_assembly import spec  # noqa: E402
from env_factory import make_env  # noqa: E402


class ExpertController:
    """Search -> coarse align -> fine insert, on the 6-D action interface."""

    def __init__(self, down_gain: float = 1.0):
        self.down_gain = float(down_gain)

    def act(self, env) -> tuple[np.ndarray, str]:
        p = env.perc
        tip = p.peg_tip()
        lat = p.lateral_m()
        clearance = p.radial_clearance_m()
        depth = p.depth_m()
        tilt = p.tilt_rad()
        a = np.zeros(spec.ACTION_DIM)

        # lateral error in world xy, normalised by one action unit of motion
        ex = p.hole_axis_xy[0] - tip[0]
        ey = p.hole_axis_xy[1] - tip[1]
        scale = spec.ACTION_POS_SCALE_M * 1.5   # bounded so one step never overshoots
        a[0] = np.clip(ex / scale, -1.0, 1.0)
        a[1] = np.clip(ey / scale, -1.0, 1.0)

        # tilt correction: rotation about the world x/y axes to null the peg tilt
        # A small world rotation w changes the peg axis as a -> a + w x a. To drive a
        # back onto z we need w = a x z: with a tilted toward +x, a x z = (0,-sin,0)
        # and rotating about -y reduces the tilt. z x a is the wrong sign and makes
        # the tilt grow ~0.7 deg per step (measured before this fix).
        axis = p.peg_axis()
        corr = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        a[3] = np.clip(corr[0] / 0.05, -0.15, 0.15)
        a[4] = np.clip(corr[1] / 0.05, -0.15, 0.15)

        # insertion target: comfortably past the success depth, well short of the floor
        target_depth = min(0.85 * p._usable_depth(),
                           spec.SUCCESS_DEPTH_M + 0.002)
        force = p.contact_force_norm()
        if lat > max(0.004, 4.0 * clearance):
            phase = "search"
            a[2] = 0.0
        elif lat > clearance + spec.SUCCESS_LATERAL_MARGIN_M:
            phase = "coarse"
            # only creep down once the peg is close enough to the bore that the
            # chamfer can capture it; descending at 4 mm error just grinds the block
            a[2] = -0.10 * self.down_gain if lat < max(0.003, 3.0 * clearance) else 0.0
            if force > 4.0:
                a[2] = 0.0
        else:
            phase = "fine"
            # proportional descent, so the last millimetre is slow
            err = target_depth - depth
            a[2] = float(np.clip(-err / (2.0 * spec.ACTION_POS_SCALE_M), -1.0, 0.0))
            # contact-force feedback: back off instead of ramming the bore floor
            if force > 6.0:
                a[2] = 0.0
            elif force > 3.0:
                a[2] *= 0.25
            if tilt > 0.02:
                # a tilted peg must not be pushed further: slow down, never add descent
                a[2] *= 0.3
        return a.astype(np.float32), phase


def run_episode(env, ctl: ExpertController, seed: int, level: str, variant: str):
    obs, info = env.reset(seed=seed)
    phases = []
    steps = 0
    max_force = 0.0
    max_pen = 0.0
    force_integral = 0.0
    while True:
        a, phase = ctl.act(env)
        phases.append(phase)
        obs, r, term, trunc, info = env.step(a)
        steps += 1
        max_force = max(max_force, info["force_norm_n"])
        max_pen = max(max_pen, info["max_penetration_mm"])
        force_integral += info["force_norm_n"] / spec.CONTROL_HZ
        if term or trunc:
            break
    return {
        "level": level, "variant": variant, "seed": seed,
        "success": bool(info["success"]), "reason": info["term_reason"],
        "steps": steps, "time_s": steps / spec.CONTROL_HZ,
        "max_force_n": round(max_force, 4), "force_integral_ns": round(force_integral, 4),
        "max_penetration_mm": round(max_pen, 4),
        "final_depth_mm": round(info["depth_m"] * 1000, 3),
        "final_lateral_mm": round(info["lateral_m"] * 1000, 3),
        "final_tilt_deg": round(info["tilt_deg"], 3),
        "phases_first": phases[0] if phases else "",
        "phases_last": phases[-1] if phases else "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L0,L1,L2,L3,L4")
    ap.add_argument("--variants", default="chamfer,flat")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--dr", default="none")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default="results/expert")
    ap.add_argument("--tag", default="expert")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for level in args.levels.split(","):
        for variant in args.variants.split(","):
            env = make_env(level=level, variant=variant, dr=args.dr,
                           max_steps=args.max_steps, seed=args.seed0)
            ctl = ExpertController()
            succ = 0
            for k in range(args.episodes):
                r = run_episode(env, ctl, args.seed0 + k, level, variant)
                rows.append(r)
                succ += int(r["success"])
                print("%-3s %-8s seed=%-5d %s %-16s steps=%-4d F=%-7.2f lat=%6.3fmm depth=%6.2fmm" % (
                    level, variant, r["seed"], "OK " if r["success"] else "FAIL",
                    r["reason"], r["steps"], r["max_force_n"], r["final_lateral_mm"],
                    r["final_depth_mm"]), flush=True)
            env.close()
            print("  -> %s/%s success %d/%d" % (level, variant, succ, args.episodes), flush=True)

    csv_path = out / ("%s_episodes.csv" % args.tag)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for r in rows:
        key = "%s_%s" % (r["level"], r["variant"])
        s = summary.setdefault(key, {"n": 0, "success": 0, "steps": [], "force": []})
        s["n"] += 1
        s["success"] += int(r["success"])
        s["steps"].append(r["steps"])
        s["force"].append(r["max_force_n"])
    for key, s in summary.items():
        s["success_rate"] = round(s["success"] / s["n"], 4)
        s["mean_steps"] = round(float(np.mean(s["steps"])), 2)
        s["max_force_n"] = round(float(np.max(s["force"])), 4)
        s.pop("steps"); s.pop("force")
    payload = {"tag": args.tag, "dr": args.dr, "episodes_per_cell": args.episodes,
               "levels": args.levels, "variants": args.variants,
               "wall_seconds": round(time.time() - t0, 1),
               "overall_success_rate": round(sum(1 for r in rows if r["success"]) / len(rows), 4),
               "by_cell": summary, "rows": rows}
    (out / ("%s_summary.json" % args.tag)).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("")
    for key, s in summary.items():
        print("%-16s success %d/%d  mean_steps %.1f  maxF %.2f N" % (
            key, s["success"], s["n"], s["mean_steps"], s["max_force_n"]))
    print("wrote %s" % csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
