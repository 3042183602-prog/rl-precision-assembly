#!/usr/bin/env python3
"""Generate the M2.2.1 graded assembly levels (5 difficulties x 2 hole variants).

The base scene is the M2.2 assembly scene (config/m2_2_assembly.yaml). Each level
gets its own object directory and scene file; the M2.1 scene
(assets/scenes/peg_in_hole.xml) is never touched.

Difficulty is controlled only by the hole bore diameter; the peg stays 10 mm:
    L0 20.0 mm   L1 16.0 mm   L2 12.0 mm   L3 11.0 mm   L4 10.5 mm
Each level is generated twice: with the 45 deg x 3 mm lead-in chamfer (training
default) and without it (chamfer ablation, results recorded separately).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT, build

BASE_CONFIG = PROJECT_ROOT / "config/m2_2_assembly.yaml"
LEVELS = [("L0", 0.0200), ("L1", 0.0160), ("L2", 0.0120), ("L3", 0.0110), ("L4", 0.0105)]
VARIANTS = {"chamfer": 3.0, "flat": 0.0}
# The hole block is raised to a 50 mm boss so the insertion target stays inside
# the arm's precise torque envelope (measured: precise tip height >= 0.462 m).
HOLE_OUTER_Z = 0.050


def make_config(base: dict, level: str, diameter: float, variant: str) -> dict:
    cfg = copy.deepcopy(base)
    cfg["project"] = {"name": f"ZERITH-H1-PRO M2.2.1 {level} ({variant})", "stage": "M2.2.1"}
    tag = f"{level}_{variant}"
    cfg["paths"]["object_dir"] = f"assets/objects/m2_2_1/{tag}"
    cfg["paths"]["scene_out"] = f"assets/scenes/m2_2_1_{tag}.xml"
    cfg["paths"]["screenshot_dir"] = f"docs/screenshots/m2_2_1/{tag}"
    cfg["hole"]["hole_diameter_m"] = float(diameter)
    cfg["hole"]["outer_z_m"] = HOLE_OUTER_Z
    cfg["hole"]["chamfer_mm"] = VARIANTS[variant]
    cfg["hole"]["chamfer_angle_deg"] = 45.0
    cfg["m2_2_1"] = {
        "level": level,
        "variant": variant,
        "peg_diameter_m": float(cfg["peg"]["diameter_m"]),
        "bore_diameter_m": float(diameter),
        "radial_clearance_mm": round(1000.0 * (diameter - float(cfg["peg"]["diameter_m"])) / 2.0, 3),
        "chamfer_mm": VARIANTS[variant],
        "grasp_model": "locking-grasp abstraction (weld), peg initialised in the gripper at reset",
        "peg_held_at_reset": True,
        "language_instruction": (
            f"Insert the peg into the hole. Difficulty {level}: bore {diameter*1000:.1f} mm, "
            f"radial clearance {1000.0*(diameter - float(cfg['peg']['diameter_m']))/2.0:.2f} mm."
        ),
    }
    return cfg


def main() -> int:
    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "config" / "m2_2_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for level, diameter in LEVELS:
        for variant in VARIANTS:
            cfg = make_config(base, level, diameter, variant)
            path = out_dir / f"{level}_{variant}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            info = build(path)
            made.append((level, variant, path, info["scene"]))
            print(f"{level:3s} {variant:8s} bore={diameter*1000:5.1f}mm -> {info['scene']}")
    print(f"generated {len(made)} level configs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
