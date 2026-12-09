#!/usr/bin/env python3
"""STAGE 1 verification: does the attitude error now satisfy the L4 geometry?

L4 allows the peg axis within atan(0.25 mm / 25 mm) = 0.573 deg of vertical.
This measures the attitude error DURING real episodes (approach, contact, insertion),
not just in a static hold, at both L0 and L4 geometry. It does not claim L4 assembly
success -- only that the control layer meets the attitude requirement.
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


def main() -> int:
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    model = None
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")

    budgets = {lv: float(np.degrees(np.arctan(spec.radial_clearance(lv) / spec.PEG_HALF_LENGTH_M)))
               for lv in spec.BORE_DIAMETERS_M}
    budget = budgets["L4"]
    print("per-level attitude budget atan(clearance / 25 mm):")
    for lv in sorted(budgets):
        print("   %-3s clearance %6.2f um -> %7.4f deg" % (
            lv, spec.radial_clearance(lv) * 1e6, budgets[lv]))
    print("")
    print("%-6s %-8s %-26s %10s %10s %10s" % (
        "level", "variant", "action source", "tilt@contact", "tilt@maxdepth", "episode max"))

    out = {"l4_budget_deg": round(budget, 4), "rows": []}
    levels = sys.argv[2].split(",") if len(sys.argv) > 2 else ["L0", "L4"]
    for level in levels:
        for variant in ("chamfer",):
            for kind in ("policy" if model else "blind", "expert"):
                tilts_contact, tilts_maxdepth, ep_max = [], [], []
                for seed in range(6):
                    env = make_env(level=level, variant=variant, max_steps=100, seed=700 + seed)
                    obs, info = env.reset(seed=700 + seed)
                    ctl = None
                    if kind == "expert":
                        from expert_baseline import ExpertController
                        ctl = ExpertController()
                    t_at_contact = None
                    best_depth = -1e9
                    t_at_max = None
                    mx = 0.0
                    for _ in range(100):
                        if kind == "policy":
                            a, _ = model.predict(obs, deterministic=True)
                        elif kind == "expert":
                            a, _ = ctl.act(env)
                        else:
                            a = np.array([0.0, 0.0, -0.9, 0.0, 0.0, 0.0])
                        obs, r, te, tr, info = env.step(a)
                        tilt = info["tilt_deg"]
                        mx = max(mx, tilt)
                        if t_at_contact is None and info["force_norm_n"] > 0.5:
                            t_at_contact = tilt
                        if info["depth_m"] > best_depth:
                            best_depth = info["depth_m"]
                            t_at_max = tilt
                        if te or tr:
                            break
                    env.close()
                    if t_at_contact is not None:
                        tilts_contact.append(t_at_contact)
                    if t_at_max is not None:
                        tilts_maxdepth.append(t_at_max)
                    ep_max.append(mx)
                tc = round(float(np.mean(tilts_contact)), 4) if tilts_contact else None
                tm = round(float(np.mean(tilts_maxdepth)), 4) if tilts_maxdepth else None
                em = round(float(np.max(ep_max)), 4)
                print("%-6s %-8s %-26s %10s %10s %10s" % (
                    level, variant, kind, tc, tm, em))
                out["rows"].append({"level": level, "variant": variant, "source": kind,
                                    "budget_deg": round(budgets[level], 4),
                                    "tilt_at_contact_mean_deg": tc,
                                    "tilt_at_max_depth_mean_deg": tm,
                                    "episode_max_deg": em,
                                    "meets_level_budget": bool(em <= budgets[level])})

    n_ok = sum(1 for r in out["rows"] if r["meets_level_budget"])
    out["n_rows_meeting_budget"] = n_ok
    out["n_rows"] = len(out["rows"])
    print("")
    for lv in levels:
        sel = [r for r in out["rows"] if r["level"] == lv]
        ok = sum(1 for r in sel if r["meets_level_budget"])
        print("   %-3s budget %7.4f deg : %d/%d configurations within budget" % (
            lv, budgets[lv], ok, len(sel)))
    print("%d/%d configurations within their own level budget" % (n_ok, len(out["rows"])))
    (OUT / "l4_attitude_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote %s" % (OUT / "l4_attitude_verification.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
