#!/usr/bin/env python3
"""MILESTONE 4.3 P0 - freeze L0/L1/L2 assets. Read-only; writes a new directory."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "frozen_milestone4_3"

RUNS = {
    "L0": "ppo_L0_recovery_R5_v1",
    "L1": "m4_L1_seed101",
    "L2": "m4_L2_seed101",
}

CODE = ["h1_assembly/spec.py", "h1_assembly/env.py", "h1_assembly/rewards.py",
        "h1_assembly/perception.py", "h1_assembly/dr.py", "h1_assembly/curriculum.py",
        "scripts/env_factory.py", "scripts/train_rl.py", "scripts/eval_policy.py",
        "scripts/m2_2_kinematics.py"]

GEOM = ["config/m2_2_1/L0_chamfer.yaml", "config/m2_2_1/L1_chamfer.yaml",
        "config/m2_2_1/L2_chamfer.yaml", "config/m2_2_1/L3_chamfer.yaml",
        "config/m2_2_1/L4_chamfer.yaml",
        "assets/scenes/m2_2_1_L0_chamfer.xml", "assets/scenes/m2_2_1_L1_chamfer.xml",
        "assets/scenes/m2_2_1_L2_chamfer.xml", "assets/scenes/m2_2_1_L3_chamfer.xml",
        "assets/scenes/m2_2_1_L4_chamfer.xml"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "code_snapshot").mkdir(exist_ok=True)

    runs = {}
    for level, name in RUNS.items():
        d = ROOT / "results" / "runs" / name
        entry = {"level": level, "run": name, "checkpoints": {}}
        for p in sorted(d.glob("*.zip")):
            entry["checkpoints"][p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        for j in ("config.json", "train_manifest.json"):
            f = d / j
            if f.exists():
                entry[j] = json.loads(f.read_text(encoding="utf-8"))
                entry[j + "_sha256"] = sha(f)
        runs[level] = entry

    code = {rel: sha(ROOT / rel) for rel in CODE if (ROOT / rel).exists()}
    for rel in code:
        shutil.copy2(ROOT / rel, OUT / "code_snapshot" / rel.replace("/", "__"))
    geom = {rel: sha(ROOT / rel) for rel in GEOM if (ROOT / rel).exists()}

    logs = {}
    for name in ("m4_2_L2.log", "m4_L1.log"):
        p = Path(os.environ.get("H1_LOG_DIR", "logs")) / name
        if p.exists():
            logs[name] = {"sha256": sha(p), "bytes": p.stat().st_size}

    manifest = {
        "milestone": "4.3",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy_runs": runs, "code_sha256": code, "geometry_sha256": geom,
        "training_logs_sha256": logs,
        "reward_version_in_use": "R5",
        "controller": "Jacobian rate control + persistent joint target (_q_cmd) + "
                      "MAX_Q_LAG_RAD=0.15 anti-windup; IK with damped pseudo-inverse "
                      "(np.linalg.pinv removed after the SIGSEGV root cause)",
        "observation": "32-D; pos_err/rot_err/scalars/peg_vel are PRIVILEGED simulator "
                       "truth (see results/observation_provenance)",
    }
    (OUT / "FREEZE_MILESTONE4_3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = ["# MILESTONE 4.3 freeze (L0/L1/L2)", "",
             "| level | run | checkpoint | sha256 | steps |", "|---|---|---|---|---|"]
    for level, e in runs.items():
        tm = e.get("train_manifest.json") or {}
        for ck, meta in e["checkpoints"].items():
            lines.append("| %s | %s | %s | `%s` | %s |" % (
                level, e["run"], ck, meta["sha256"][:24], tm.get("total_timesteps", "-")))
    lines += ["", "## Geometry assets", "", "| file | sha256 |", "|---|---|"]
    for rel, h in geom.items():
        lines.append("| %s | `%s` |" % (rel, h[:24]))
    (OUT / "FREEZE_MILESTONE4_3.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    print("froze %d levels, %d code files, %d geometry assets, %d logs" % (
        len(runs), len(code), len(geom), len(logs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
