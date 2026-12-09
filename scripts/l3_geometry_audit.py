#!/usr/bin/env python3
"""MILESTONE 4.3 P3 - L3 geometry audit, measured from the compiled model.

Reports, per level and variant: bore radius (ray-cast, not config), mouth plane,
usable depth, peg radius/length, effective contact length, and TWO attitude bounds:
 the straight-wall bound  atan(clearance / peg_half_length)   <- being retired
 the chamfer-funnel bound atan(((bore_r + chamfer) - peg_r) / peg_half_length)
The geometric bounds are labelled as estimates; the empirical success tilts come
from the transfer experiments, never from geometry.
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
import yaml  # noqa: E402

from h1_assembly import spec  # noqa: E402
from env_factory import make_env  # noqa: E402

OUT = REPO / "results" / "geometry_audit_m43"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for level in ("L0", "L1", "L2", "L3", "L4"):
        for variant in ("chamfer", "flat"):
            cfg_path = REPO / ("config/m2_2_1/%s_%s.yaml" % (level, variant))
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            env = make_env(level=level, variant=variant, max_steps=5, seed=0)
            p = env.perc
            m = env.model
            peg_g = sorted(p.peg_geom_ids)[0]
            row = {
                "level": level, "variant": variant,
                "config_bore_diameter_m": float(cfg["hole"]["hole_diameter_m"]),
                "config_hole_depth_m": float(cfg["hole"]["hole_depth_m"]),
                "config_chamfer_mm": float(cfg["hole"].get("chamfer_mm", 0.0)),
                "config_chamfer_angle_deg": float(cfg["hole"].get("chamfer_angle_deg", 0.0)),
                "measured_bore_radius_m": round(float(p.bore_radius_m), 6),
                "measured_peg_radius_m": round(float(p.peg_radius_m()), 6),
                "peg_length_m": float(spec.PEG_LENGTH_M),
                "peg_half_length_m": float(spec.PEG_HALF_LENGTH_M),
                "measured_mouth_z": round(float(p.hole_mouth_z), 6),
                "measured_usable_depth_m": round(float(p._usable_depth()), 6),
                "radial_clearance_um_measured": round(float(p.radial_clearance_m()) * 1e6, 2),
                "radial_clearance_um_config": round(float(cfg["m2_2_1"]["radial_clearance_mm"]) * 1000.0, 2),
                "n_peg_geoms": len(p.peg_geom_ids), "n_hole_geoms": len(p.hole_geom_ids),
            }
            c = row["radial_clearance_um_measured"] * 1e-6
            cham = row["config_chamfer_mm"] * 1e-3
            straight = float(np.degrees(np.arctan(c / spec.PEG_HALF_LENGTH_M)))
            funnel_tol = (row["measured_bore_radius_m"] + cham) - row["measured_peg_radius_m"]
            funnel = float(np.degrees(np.arctan(funnel_tol / spec.PEG_HALF_LENGTH_M)))
            row["bound_straight_wall_deg"] = round(straight, 4)
            row["bound_chamfer_funnel_deg"] = round(funnel, 4)
            row["chamfer_funnel_tolerance_mm"] = round(funnel_tol * 1000, 3)
            rows.append(row)
            env.close()

    (OUT / "geometry_audit.json").write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    print("%-3s %-8s %10s %10s %10s %12s %12s %12s" % (
        "lvl", "variant", "bore_r_mm", "peg_r_mm", "clear_um", "mouth_z", "bound_straight", "bound_funnel"))
    for r in rows:
        print("%-3s %-8s %10.3f %10.3f %10.1f %12.4f %12.3f %11.3f" % (
            r["level"], r["variant"], r["measured_bore_radius_m"] * 1000,
            r["measured_peg_radius_m"] * 1000, r["radial_clearance_um_measured"],
            r["measured_mouth_z"], r["bound_straight_wall_deg"], r["bound_chamfer_funnel_deg"]))
    print("")
    print("note: the straight-wall bound is the expression used in STAGE 1 and is now RETIRED;")
    print("      the chamfer-funnel bound is a geometric estimate, not a measured limit.")
    print("wrote %s" % (OUT / "geometry_audit.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
