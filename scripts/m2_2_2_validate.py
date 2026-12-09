#!/usr/bin/env python3
"""M2.2.2 batch validation: N independent admittance assembly trials per level."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT
from m2_2_2_expert import M222Expert


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--variant", default="chamfer")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    rows = []
    for i in range(args.trials):
        e = M222Expert(args.level, args.variant, seed=i, record=args.record)
        r = e.run()
        g = r.control.get("contact_guard", {})
        row = {"trial": i, "success": r.success, "depth_mm": r.depth_mm, "xy_mm": r.xy_mm,
               "vert": r.verticality, "peak_raw_n": g.get("peak_raw_n"),
               "first_exceed_s": g.get("first_exceed_s"), "abort_s": g.get("abort_s"),
               "abort_delay_s": g.get("abort_delay_s"),
               "wrist_sat_steps": r.control.get("wrist_saturation_steps"),
               "wrist_ratio_max": r.control.get("wrist_saturation_ratio_max"),
               "peak_point_force_n": r.control.get("peak_point_force_n"),
               "hole_force_peak_n": r.control.get("hole_force_peak_n"),
               "weld_error_max": r.control.get("weld_error_max"),
               "task_time_s": round(float(e.data.time), 3),
               "fail_reason": r.fail_reason}
        rows.append(row)
        print(f"[{args.level}] {i+1:02d}/{args.trials}: ok={r.success} depth={r.depth_mm:.2f} "
              f"xy={r.xy_mm:.2f} vert={r.verticality:.3f} peak={row['peak_raw_n']}N "
              f"sat={row['wrist_sat_steps']} t={row['task_time_s']:.1f}s | {r.fail_reason}")
        del e
    ok = sum(1 for r in rows if r["success"])
    payload = {"level": args.level, "variant": args.variant, "trials": len(rows),
               "successes": ok, "success_rate": round(ok / max(1, len(rows)), 4),
               "fail_reasons": sorted({r["fail_reason"] for r in rows if not r["success"]}),
               "rows": rows}
    out = PROJECT_ROOT / (args.json_out or f"logs/m2_2_2/validation_{args.level}_{args.variant}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"== {args.level}/{args.variant}: {ok}/{len(rows)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
