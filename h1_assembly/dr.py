"""Domain randomisation for the H1 assembly task.

Every randomised quantity has an explicit range and is sampled from the env RNG, so
a run is reproducible from (seed, preset). Three presets exist for the ablation:
none / weak / strong. The TRAIN distribution and the EVAL (test) distribution are
separate objects on purpose: the generalisation test must not sample from the same
distribution it was trained on.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DRConfig:
    name: str = "none"
    enabled: bool = False
    lateral_offset_m: tuple[float, float] = (0.0, 0.0)
    tilt_deg: tuple[float, float] = (0.0, 0.0)
    yaw_deg: tuple[float, float] = (0.0, 0.0)
    peg_diameter_tol_frac: tuple[float, float] = (0.0, 0.0)
    friction: tuple[float, float] | None = None
    start_height_m: tuple[float, float] = (0.070, 0.070)

    def as_dict(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, (tuple, list)):
                d[k] = [float(x) for x in v]
        return d

    @staticmethod
    def from_dict(d: dict) -> "DRConfig":
        d = copy.deepcopy(d or {})
        kw: dict[str, Any] = {}
        for f in DRConfig.__dataclass_fields__:
            if f in d and d[f] is not None:
                kw[f] = d[f]
        for key in ("lateral_offset_m", "tilt_deg", "yaw_deg", "peg_diameter_tol_frac",
                    "start_height_m"):
            if key in kw:
                kw[key] = tuple(float(x) for x in kw[key])
        if "friction" in kw and kw["friction"] is not None:
            kw["friction"] = tuple(float(x) for x in kw["friction"])
        return DRConfig(**kw)

    @staticmethod
    def from_yaml(path: str | Path) -> "DRConfig":
        return DRConfig.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def preset(name: str) -> DRConfig:
    """The three ablation presets. Ranges are chosen against the measured task
    geometry: the L0 capture funnel is ~5 mm, the L4 radial clearance is 0.25 mm, and
    the arm itself drifts ~1-3 mm at rest, so "strong" is deliberately outside the
    reach of a blind descent."""
    name = str(name).lower()
    if name in ("none", "off", "0"):
        return DRConfig(name="none", enabled=False,
                        start_height_m=(0.070, 0.070))
    if name == "weak":
        return DRConfig(name="weak", enabled=True,
                        lateral_offset_m=(0.0, 0.003),
                        tilt_deg=(0.0, 0.5),
                        yaw_deg=(-2.0, 2.0),
                        peg_diameter_tol_frac=(0.0, 0.001),
                        friction=(0.30, 0.60),
                        start_height_m=(0.060, 0.080))
    if name == "strong":
        return DRConfig(name="strong", enabled=True,
                        lateral_offset_m=(0.0, 0.015),
                        tilt_deg=(0.0, 2.0),
                        yaw_deg=(-5.0, 5.0),
                        peg_diameter_tol_frac=(-0.003, 0.003),
                        friction=(0.20, 0.80),
                        start_height_m=(0.050, 0.100))
    raise ValueError("unknown DR preset %r (have none/weak/strong)" % name)


def eval_distribution(name: str = "held_out") -> DRConfig:
    """The TEST distribution: same magnitude as `strong` but shifted, so a policy
    tuned to the training ranges is evaluated on unseen parameter combinations."""
    if name == "held_out":
        return DRConfig(name="held_out", enabled=True,
                        lateral_offset_m=(0.0, 0.015),
                        tilt_deg=(0.0, 2.0),
                        yaw_deg=(-5.0, 5.0),
                        peg_diameter_tol_frac=(-0.003, 0.003),
                        friction=(0.25, 0.85),
                        start_height_m=(0.050, 0.100))
    return preset(name)
