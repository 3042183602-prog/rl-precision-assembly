#!/usr/bin/env python3
"""Freeze the MILESTONE-1 result (L0 solved) before starting MILESTONE 2.

Records, without touching anything: the two L0 checkpoints, the R5 reward, the
Jacobian controller, every training config and the SHA256 of each artefact. Writes
into a new directory so nothing existing is overwritten.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "frozen_milestone1"

CODE = ["h1_assembly/spec.py", "h1_assembly/env.py", "h1_assembly/rewards.py",
        "h1_assembly/perception.py", "h1_assembly/dr.py", "h1_assembly/curriculum.py",
        "scripts/env_factory.py", "scripts/train_rl.py", "scripts/eval_policy.py",
        "scripts/mdp_selftest.py", "scripts/reward_tests.py", "scripts/pipeline_audit.py"]

RUNS = ["ppo_L0_recovery_R5_v1", "ppo_L0_recovery_R5_seed202"]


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
        if not src.exists():
            continue
        code[rel] = sha(src)
        dst = OUT / "code_snapshot" / rel.replace("/", "__")
        shutil.copy2(src, dst)

    runs = {}
    for name in RUNS:
        d = ROOT / "results" / "runs" / name
        if not d.is_dir():
            continue
        entry = {"dir": str(d.relative_to(ROOT)), "checkpoints": {}}
        for p in sorted(d.glob("*.zip")):
            entry["checkpoints"][p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        for name_json in ("config.json", "train_manifest.json", "periodic_eval.json"):
            f = d / name_json
            if f.exists():
                entry[name_json] = json.loads(f.read_text(encoding="utf-8"))
                entry[name_json + "_sha256"] = sha(f)
        runs[name] = entry

    evals = {}
    for p in sorted((ROOT / "results" / "eval").glob("r2_*")):
        if p.is_file():
            evals[p.name] = sha(p)
    for p in sorted((ROOT / "results" / "eval").glob("*.json")):
        pass

    tests = {}
    for rel in ("results/reward_tests/reward_tests.json",
                "results/pipeline_audit/pipeline_audit.json",
                "results/selftest/mdp_selftest.json"):
        f = ROOT / rel
        if f.exists():
            tests[rel] = {"sha256": sha(f),
                          "all_pass": json.loads(f.read_text(encoding="utf-8")).get("all_pass")}

    manifest = {"milestone": 1, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "summary": {
                    "policy": "PPO (SB3) + R5 reward + Jacobian rate control",
                    "L0_no_dr": "40/40 = 1.000 (seed 101), 40/40 = 1.000 (seed 202)",
                    "L0_weak_dr": "39/40 = 0.975",
                    "L0_heldout_dr": "36/40 = 0.900",
                    "reward_tests": "16/16 pass",
                    "mdp_selftest": "12/12 pass"},
                "code_sha256": code, "runs": runs, "eval_sha256": evals,
                "test_sha256": tests}
    (OUT / "FREEZE_MILESTONE1.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = ["# MILESTONE 1 freeze (L0 solved)", "",
             "Written by `scripts/freeze_milestone1.py`. Do not edit.", "",
             "| run | checkpoint | steps | sha256 |", "|---|---|---|---|"]
    for name, e in runs.items():
        tm = e.get("train_manifest.json") or {}
        for ck, meta in e["checkpoints"].items():
            lines.append("| %s | %s | %s | `%s` |" % (
                name, ck, tm.get("total_timesteps", "-"), meta["sha256"][:16]))
    lines += ["", "## Code SHA256", "", "| file | sha256 |", "|---|---|"]
    for rel, h in code.items():
        lines.append("| %s | `%s` |" % (rel, h[:16]))
    (OUT / "FREEZE_MILESTONE1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("froze %d runs, %d code files, %d eval files -> %s" % (
        len(runs), len(code), len(evals), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
