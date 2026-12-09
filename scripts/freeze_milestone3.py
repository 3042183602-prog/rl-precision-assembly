#!/usr/bin/env python3
"""Freeze M2 + M3 artefacts. Read-only: writes a new directory, touches nothing else."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "frozen_milestone3"

CODE = ["h1_assembly/spec.py", "h1_assembly/env.py", "h1_assembly/rewards.py",
        "h1_assembly/perception.py", "h1_assembly/dr.py", "h1_assembly/curriculum.py",
        "scripts/env_factory.py", "scripts/train_rl.py", "scripts/eval_policy.py",
        "scripts/m2_2_kinematics.py", "scripts/action_axis_test.py",
        "scripts/reward_tests.py", "scripts/observation_provenance.py",
        "scripts/friction_bands_p4.py"]

RUNS = ["ppo_L0_recovery_R5_v1", "ppo_L0_recovery_R5_seed202", "ppo_L0_R5_seed303",
        "ppo_L0_R5_seed404", "ppo_L0_R5_seed505", "friction_DR_02_10",
        "m3_R6_seed101", "m3_R6_seed202", "m3_R6_seed303"]

EVAL_GLOBS = ["r2_*", "m2_*", "p4_*"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "code_snapshot").mkdir(exist_ok=True)

    code = {}
    for rel in CODE:
        src = ROOT / rel
        if src.exists():
            code[rel] = sha(src)
            shutil.copy2(src, OUT / "code_snapshot" / rel.replace("/", "__"))

    runs = {}
    for name in RUNS:
        d = ROOT / "results" / "runs" / name
        if not d.is_dir():
            runs[name] = {"missing": True}
            continue
        entry = {"checkpoints": {}}
        for p in sorted(d.glob("*.zip")):
            entry["checkpoints"][p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        for j in ("config.json", "train_manifest.json", "periodic_eval.json"):
            f = d / j
            if f.exists():
                entry[j] = json.loads(f.read_text(encoding="utf-8"))
        runs[name] = entry

    evals = {}
    for pat in EVAL_GLOBS:
        for p in sorted((ROOT / "results" / "eval").glob(pat)):
            if p.is_file():
                evals[p.name] = sha(p)

    tests = {}
    for rel in ("results/reward_tests/reward_tests.json",
                "results/action_axis_test/action_axis_test.json",
                "results/observation_provenance/observation_provenance.json",
                "results/selftest/mdp_selftest.json"):
        f = ROOT / rel
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            tests[rel] = {"sha256": sha(f),
                          "all_pass": d.get("all_pass",
                                            all(c.get("pass", True) for c in d.get("checks", [])))}

    manifest = {"milestones": [2, 3],
                "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "official_reward_version": "R5",
                "reward_decision": ("R5 (gamma=1.0 shaping) is adopted: R6, the discount-consistent "
                                    "variant, scored 0/10 on three matched seeds while R5 scored 10/10."),
                "code_sha256": code, "runs": runs, "eval_sha256": evals, "tests": tests}
    (OUT / "FREEZE_MILESTONE3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = ["# MILESTONE 2 + 3 freeze", "",
             "Written by `scripts/freeze_milestone3.py`. Do not edit.", "",
             "| run | checkpoint | steps | sha256 |", "|---|---|---|---|"]
    for name, e in runs.items():
        if e.get("missing"):
            lines.append("| %s | (missing) | - | - |" % name)
            continue
        tm = e.get("train_manifest.json") or {}
        for ck, meta in e.get("checkpoints", {}).items():
            lines.append("| %s | %s | %s | `%s` |" % (
                name, ck, tm.get("total_timesteps", "-"), meta["sha256"][:16]))
    (OUT / "FREEZE_MILESTONE3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("froze %d runs, %d code files, %d eval files" % (len(runs), len(code), len(evals)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
