#!/usr/bin/env python3
"""Freeze round-1 artefacts before touching the reward or the training chain.

Copies nothing large: it writes an immutable manifest of every training run
(config + manifest + checkpoint hash), plus verbatim copies of the code that
implemented each historical reward version. Nothing is deleted or overwritten.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "frozen_round1"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "code_snapshot").mkdir(exist_ok=True)

    # 1. verbatim code that produced the round-1 numbers
    for rel in ("h1_assembly/spec.py", "h1_assembly/env.py", "h1_assembly/perception.py",
                "h1_assembly/dr.py", "h1_assembly/curriculum.py",
                "scripts/env_factory.py", "scripts/train_rl.py", "scripts/eval_policy.py"):
        src = ROOT / rel
        if src.exists():
            dst = OUT / "code_snapshot" / rel.replace("/", "__")
            shutil.copy2(src, dst)

    # 2. every training run: config, manifest, checkpoint hash
    runs = {}
    for d in sorted((ROOT / "results" / "runs").glob("*")):
        if not d.is_dir():
            continue
        entry = {"path": str(d.relative_to(ROOT))}
        for name in ("config.json", "train_manifest.json"):
            f = d / name
            if f.exists():
                entry[name] = json.loads(f.read_text(encoding="utf-8"))
                entry[name + "_sha256"] = sha(f)
        entry["checkpoints"] = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                                for p in sorted(d.glob("*.zip"))}
        runs[d.name] = entry

    # 3. evaluations + expert baseline
    evals = {p.name: sha(p) for p in sorted((ROOT / "results" / "eval").glob("*")) if p.is_file()}
    expert = {p.name: sha(p) for p in sorted((ROOT / "results" / "expert").glob("*")) if p.is_file()}

    manifest = {
        "note": ("Round-1 freeze. The three historical reward versions are preserved as "
                 "executable code in h1_assembly/rewards.py (R1/R2/R3) with their exact "
                 "constants; this file records the runs that used them."),
        "reward_version_by_run": {
            "R1_uncapped_depth_no_destructive": ["smoke_ppo", "ppo_curriculum_s0",
                                                 "ppo_strong_dr_s2", "ppo_flat_L0_s1"],
            "R2_depth_capped_destructive10_some": ["ppo_flat_L0_v5", "ppo_curriculum_v3"],
            "R3_destructive10_all_endings": ["ppo_flat_L0_v4", "ppo_curriculum_v4"],
            "R4_capped_plus_approach_destructive3": ["ppo_flat_L0_v7", "ppo_curriculum_v7",
                                                     "ppo_low_L0_v8"],
        },
        "runs": runs,
        "eval_files_sha256": evals,
        "expert_files_sha256": expert,
    }
    (OUT / "FREEZE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = ["# Round-1 freeze", "",
             "Written by `scripts/freeze_round1.py`. Do not edit.", "",
             "## Runs (checkpoint sha256)", "",
             "| run | steps | checkpoint | sha256 |", "|---|---|---|---|"]
    for name, e in manifest["runs"].items():
        tm = e.get("train_manifest.json") or {}
        ck = tm.get("final_model") or ""
        csha = (tm.get("final_model_sha256") or "")[:16]
        lines.append("| %s | %s | %s | `%s` |" % (name, tm.get("total_timesteps", "-"),
                                                   Path(ck).name if ck else "-", csha))
    lines += ["", "## Reward version used per run", ""]
    for ver, names in manifest["reward_version_by_run"].items():
        lines.append("- **%s**: %s" % (ver, ", ".join(names)))
    (OUT / "FREEZE_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("froze %d runs, %d eval files, %d expert files -> %s" % (
        len(runs), len(evals), len(expert), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
