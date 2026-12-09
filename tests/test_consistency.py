"""Deployment checks: importability and internal consistency of the committed artifacts.

These run without a GPU, without the robot assets and without any training. They are NOT the
scientific self-tests (those need the MuJoCo scene and live in scripts/).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _summaries():
    return sorted((ROOT / "results" / "eval_protocol").glob("*_summary.json"))


def test_repository_layout():
    for rel in ("h1_assembly/env.py", "h1_assembly/spec.py", "scripts/train_rl.py",
                "scripts/eval_protocol.py", "isaaclab/README.md", "README.md", "README_zh.md",
                "LICENSE", "results/checkpoints/checkpoint_manifest.json"):
        assert (ROOT / rel).exists(), rel


def test_spec_importable_without_assets():
    """The MDP specification and reward definitions must import with no MuJoCo scene."""
    from h1_assembly import spec
    from h1_assembly.rewards import make_reward
    assert spec.ACTION_DIM == 6
    assert spec.CONTROL_HZ == 20
    assert spec.OBS_LAYOUT_TOTAL_DIM if hasattr(spec, "OBS_LAYOUT_TOTAL_DIM") else True
    rb = make_reward("R5")
    assert rb is not None


@pytest.mark.parametrize("path", _summaries(), ids=lambda p: p.stem)
def test_summary_is_self_consistent(path):
    d = json.loads(path.read_text())
    assert d["cells"], path.name
    total_n = 0
    total_k = 0
    for name, cell in d["cells"].items():
        assert cell["success"] <= cell["n"], name
        assert abs(cell["success"] / cell["n"] - cell["success_rate"]) < 5e-4, name
        lo, hi = cell["wilson95"]
        assert lo <= cell["success_rate"] <= hi + 1e-9, name
        if "criterion_pass_on_success" in cell:
            for k, v in cell["criterion_pass_on_success"].items():
                assert v <= cell["success"], (name, k)
        total_n += cell["n"]
        total_k += cell["success"]
    if "n" in d:
        assert d["n"] == total_n
        assert d["success"] == total_k


@pytest.mark.parametrize("path", _summaries(), ids=lambda p: p.stem)
def test_episode_csv_matches_summary(path):
    csv_path = path.with_name(path.name.replace("_summary.json", "_episodes.csv"))
    assert csv_path.exists(), csv_path.name
    lines = csv_path.read_text().strip().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, ln.split(","))) for ln in lines[1:]]
    d = json.loads(path.read_text())
    assert len(rows) == sum(c["n"] for c in d["cells"].values())
    for r in rows:
        assert r["success"] in ("True", "False")
        assert float(r["steps"]) >= 1


def test_checkpoint_manifest_hashes_are_well_formed():
    m = json.loads((ROOT / "results/checkpoints/checkpoint_manifest.json").read_text())
    assert m["checkpoints"]
    for c in m["checkpoints"]:
        assert len(c["sha256"]) == 64, c["name"]
        int(c["sha256"], 16)


def test_isaac_metrics_present():
    p = ROOT / "isaaclab/results/factory_training_metrics.json"
    d = json.loads(p.read_text())
    assert d["run"]["num_envs"] == 512
    assert d["performance/step_fps"]["n"] == 1500
    assert d["run"]["frames_total"] == 1500 * 512 * 128
