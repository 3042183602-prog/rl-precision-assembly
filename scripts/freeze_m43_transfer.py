"""Freeze the M4.3 cross-level-transfer evidence set (does not touch older freezes)."""
import hashlib, json, shutil
from pathlib import Path

ROOT = Path(".")
DEST = ROOT / "results" / "frozen_milestone4_3_transfer"
EVAL = ROOT / "results" / "eval"
SCRIPTS = ROOT / "scripts"
DOCS = ROOT / "docs"

TAGS = [
    "m43_A_L0ckpt_on_L2", "m43_B_L1ckpt_on_L2", "m43_C_L2ckpt_on_L3",
    "m43_B_replication_seed12000", "m43_C_replication_seed12000",
    "m43_ref_L0_on_L0", "m43_ref_L2_on_L2",
    "m43_A_L0ckpt_L2_lateralDR", "m43_B_L1ckpt_L2_lateralDR",
    "m43_CTRL_L2ckpt_L2_lateralDR", "m43_C_L3_lateralDR",
]
SINGLE = ["m43_independent_stats.json", "m43_independence_probe.json",
          "m43_lateral_dr_seed_probe.json"]
SCRIPT_NAMES = ["eval_lateral_dr.py", "m43_stats.py", "m43_independent_stats.py",
                "m43_independence_probe.py", "m43_lateral_dr_seed_probe.py",
                "l3_geometry_audit.py", "audit_l2_source.py", "eval_policy.py"]
DOC_NAMES = ["MILESTONE_4_3_CROSS_LEVEL_TRANSFER.md", "STAGE1_ATTITUDE_PRECISION.md",
             "MILESTONE_3_FRICTION_ROBUSTNESS.md"]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

DEST.mkdir(parents=True, exist_ok=True)
entries = []

def add(src, subdir):
    if not src.exists():
        print("MISSING", src)
        return
    d = DEST / subdir
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d / src.name)
    entries.append({"file": str(Path(subdir) / src.name), "sha256": sha(src),
                    "bytes": src.stat().st_size})

for t in TAGS:
    for suffix in ("_summary.json", "_episodes.csv"):
        add(EVAL / (t + suffix), "eval")
for s in SINGLE:
    add(EVAL / s, "eval")
for s in SCRIPT_NAMES:
    add(SCRIPTS / s, "code")
for d in DOC_NAMES:
    add(DOCS / d, "docs")
add(ROOT / "results" / "audit_l2_source" / "audit_l2_source.json", "audit")
add(ROOT / "results" / "geometry_audit_m43" / "geometry_audit.json", "audit")

manifest = {"milestone": "4.3",
            "title": "cross-level geometric zero-shot transfer audit",
            "training_started": False,
            "frozen_checkpoints": {
                "L0": "results/runs/ppo_L0_recovery_R5_v1/model_ppo_L0_recovery_R5_v1.zip",
                "L1": "results/runs/m4_L1_seed101/model_m4_L1_seed101.zip",
                "L2": "results/runs/m4_L2_seed101/model_m4_L2_seed101.zip"},
            "n_entries": len(entries), "entries": entries}
DEST.joinpath("FREEZE_M43_TRANSFER.json").write_text(json.dumps(manifest, indent=2))
print("frozen %d files -> %s" % (len(entries), DEST))