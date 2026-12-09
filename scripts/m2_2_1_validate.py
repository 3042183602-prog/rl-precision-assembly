#!/usr/bin/env python3
"""M2.2.1 batch validation: N independent episodes per difficulty level.

Runs the expert policy headless, records every episode (observations + ground
truth + JPEG frames) and writes per-level logs. Failures are kept.

    .venv/bin/python scripts/m2_2_1_validate.py --level L0 --trials 20 --record
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT
from m2_2_1_expert import EpisodeConfig, ExpertRunner


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", default="L0")
    ap.add_argument("--variant", default="chamfer")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--image-every", type=int, default=6)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    results = []
    for i in range(args.trials):
        runner = ExpertRunner(EpisodeConfig(args.level, args.variant, seed=i,
                                            record=args.record,
                                            image_every=args.image_every))
        res = runner.run()
        results.append(res.__dict__)
        print(f"[{args.level}/{args.variant}] trial {i+1:02d}/{args.trials}: success={res.success} "
              f"depth={res.depth_mm:.2f}mm xy={res.xy_mm:.2f}mm vert={res.verticality:.3f} "
              f"peakF={res.peak_force_n:.2f}N steps={res.steps} | {res.fail_reason}")
        del runner

    ok = sum(1 for r in results if r["success"])
    depths = [r["depth_mm"] for r in results]
    xys = [r["xy_mm"] for r in results]
    forces = [r["peak_force_n"] for r in results]
    payload = {
        "level": args.level, "variant": args.variant, "trials": len(results),
        "successes": ok, "success_rate": round(ok / max(1, len(results)), 4),
        "depth_mm": {"min": min(depths), "max": max(depths), "mean": round(sum(depths) / len(depths), 3)},
        "xy_mm": {"min": min(xys), "max": max(xys), "mean": round(sum(xys) / len(xys), 3)},
        "peak_force_n": {"min": min(forces), "max": max(forces), "mean": round(sum(forces) / len(forces), 3)},
        "fail_reasons": sorted({r["fail_reason"] for r in results if not r["success"]}),
        "results": results,
    }
    out = PROJECT_ROOT / (args.json_out or f"logs/m2_2_1/validation_{args.level}_{args.variant}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"== {args.level}/{args.variant}: {ok}/{len(results)} = {payload['success_rate']*100:.0f}% -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
