#!/usr/bin/env python3
"""Produce the MILESTONE 4.2 deliverables from the official evaluation outputs.

Writes evaluation_40.json, evaluation_40.csv and evaluation_summary.json plus a
SHA256 manifest. It only reshapes what eval_policy.py measured; no metric is
recomputed or invented.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "results" / "eval"
OUT = ROOT / "results" / "milestone_4_2_L2"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "m4_2_L2_official"
    src_csv = EV / (tag + "_episodes.csv")
    src_sum = EV / (tag + "_summary.json")
    if not src_csv.exists() or not src_sum.exists():
        raise SystemExit("missing official evaluation outputs: %s / %s" % (src_csv, src_sum))

    summary = json.loads(src_sum.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(src_csv, encoding="utf-8")))

    shutil.copy2(src_csv, OUT / "evaluation_40.csv")
    (OUT / "evaluation_40.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (OUT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    files = ["evaluation_40.csv", "evaluation_40.json", "evaluation_summary.json"]
    for extra in ("config.json", "train_manifest.json", "periodic_eval.json"):
        p = ROOT / "results" / "runs" / "m4_L2_seed101" / extra
        if p.exists():
            shutil.copy2(p, OUT / ("train_" + extra))
            files.append("train_" + extra)
    for ck in sorted((ROOT / "results" / "runs" / "m4_L2_seed101").glob("*.zip")):
        files.append("checkpoint_" + ck.name)

    manifest = {}
    for name in files:
        p = OUT / name if (OUT / name).exists() else (ROOT / "results" / "runs" / "m4_L2_seed101" / name)
        if p.exists():
            manifest[name] = {"sha256": sha(p), "bytes": p.stat().st_size}
    for ck in sorted((ROOT / "results" / "runs" / "m4_L2_seed101").glob("*.zip")):
        manifest["checkpoint_" + ck.name] = {"sha256": sha(ck), "bytes": ck.stat().st_size,
                                            "source": str(ck.relative_to(ROOT))}
    for pat, label in ((EV / "m4_L1_formal_summary.json", "L1_reference_summary.json"),):
        if pat.exists():
            shutil.copy2(pat, OUT / label)
            manifest[label] = {"sha256": sha(pat), "bytes": pat.stat().st_size}

    (OUT / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = ["# MILESTONE 4.2 L2 artefacts", "", "| file | sha256 | bytes |", "|---|---|---|"]
    for k, v in manifest.items():
        lines.append("| %s | `%s` | %d |" % (k, v["sha256"][:32], v["bytes"]))
    (OUT / "SHA256SUMS.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    print("wrote %d artefacts to %s" % (len(manifest), OUT))
    for k in ("evaluation_40.csv", "evaluation_40.json", "evaluation_summary.json"):
        print("  %-28s %s" % (k, manifest[k]["sha256"][:32]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
