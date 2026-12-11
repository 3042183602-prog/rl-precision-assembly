"""Tests for scripts/z28_pipeline.py on a tiny 43-D peg environment.

The real MuJoCo scene and the real expert are deliberately not instantiated here.  A tiny
gymnasium environment supplies the 43-D observation / 7-D action contract, and a fake
PegExpertLabeler is injected through sys.modules["z28_expert"] so the pipeline's lazy import
path is exercised exactly as it is in production.  All artifacts go to pytest temporary
directories; the repository results/ tree is never written.
"""
from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import z28_pipeline as pipeline  # noqa: E402

pipeline.th.set_num_threads(1)


class TinyPegEnv(gym.Env):
    """Minimal 43-D peg environment with measurable stage flags and seed-parity success."""

    def __init__(self, domain_randomisation: bool = True) -> None:
        super().__init__()
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(43,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.domain_randomisation = bool(domain_randomisation)
        self.table_top_z = 0.360
        self.hole_xy = np.array([0.640, -0.180], dtype=float)
        self._seed = 0
        self._steps = 0
        self._success_episode = True
        self._done = False
        self.observed_actions: list[np.ndarray] = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._seed = int(0 if seed is None else seed)
        self._steps = 0
        self._success_episode = (self._seed % 2 == 0)
        self._done = False
        self.observed_actions = []
        return self._obs(), {"seed": self._seed}

    def _obs(self) -> np.ndarray:
        obs = np.zeros(43, dtype=np.float32)
        obs[0] = float(self._seed)
        obs[1] = float(self._steps)
        return obs

    def step(self, action):
        if self._done:
            raise RuntimeError("step() called after episode end")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        assert action.shape == (7,)
        self.observed_actions.append(action.copy())
        self._steps += 1
        in_gripper = 2 <= self._steps <= 3
        lifted = self._steps >= 3
        released = self._steps >= 4
        info = {
            "steps": self._steps,
            "in_gripper": in_gripper,
            "peg_pos": np.array([0.640, -0.180, 0.425 if lifted else 0.3655], dtype=float),
            "peg_xy_error": (0.010 if self._steps >= 3 else 0.200),
            "insert_depth_m": (0.015 if self._steps >= 4 else 0.0),
            "released": released,
            "opening_m": 0.040 if released else 0.0,
            "tilt_deg": 0.5,
            "success": bool(self._success_episode and self._steps >= 5),
        }
        success = bool(info["success"])
        terminated = success
        truncated = bool((not success) and self._steps >= 6)
        self._done = bool(terminated or truncated)
        return self._obs(), 0.0, terminated, truncated, info


class FakePegExpertLabeler:
    """Fake expert with the production API: PegExpertLabeler(env).label(env)."""

    phases = ("approach", "grasp", "lift", "align", "insert")

    def __init__(self, env) -> None:
        self.env = env

    def label(self, env):
        step = int(getattr(env, "_steps", 0))
        action = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        return action, {
            "phase": self.phases[min(step, len(self.phases) - 1)],
            "unrecoverable": bool(step == 3),
        }


def make_env(dr: bool = True) -> TinyPegEnv:
    return TinyPegEnv(domain_randomisation=dr)


@pytest.fixture(autouse=True)
def fake_expert_module(monkeypatch):
    module = types.ModuleType("z28_expert")
    module.PegExpertLabeler = FakePegExpertLabeler
    monkeypatch.setitem(sys.modules, "z28_expert", module)
    return module


@pytest.fixture
def workdirs(tmp_path, monkeypatch):
    out = tmp_path / "results" / "z28"
    data = out / "dataset"
    monkeypatch.setattr(pipeline, "OUT", out)
    monkeypatch.setattr(pipeline, "DATA", data)
    monkeypatch.setattr(pipeline, "make_env", make_env)
    return out, data


def collect(data: Path, episodes: int = 5, seed: int = 10) -> None:
    rc = pipeline.main(["dataset", "--episodes", str(episodes), "--seed-base", str(seed),
                        "--out", str(data), "--max-attempts", "40"])
    assert rc == 0


@pytest.fixture
def trained_student(workdirs):
    out, data = workdirs
    collect(data)
    rc = pipeline.main(["bc", "--dataset", str(data / "peg_dataset.npz"),
                        "--epochs", "2", "--eval-episodes", "2", "--eval-seed", "70000",
                        "--hidden", "32", "--batch", "16"])
    assert rc == 0
    return out, data, out / "bc" / "student_bc.pt"


def test_dataset_filters_successes_and_splits_by_episode(workdirs):
    out, data = workdirs
    collect(data, episodes=5, seed=10)
    with np.load(data / "peg_dataset.npz", allow_pickle=False) as blob:
        obs = blob["obs"]
        action = blob["action"]
        episode = blob["episode"]
        seed = blob["seed"]
        phase = blob["phase"]
        train_mask = blob["train_mask"]
        val_mask = blob["val_mask"]
        test_mask = blob["test_mask"]
    assert obs.shape[1] == 43
    assert action.shape[1] == 7
    assert len(np.unique(episode)) == 5
    assert np.array_equal(np.unique(seed), np.array([10, 12, 14, 16, 18]))
    assert set(np.unique(phase)).issubset(set(FakePegExpertLabeler.phases))
    assert not np.any(train_mask & val_mask)
    assert not np.any(train_mask & test_mask)
    assert not np.any(val_mask & test_mask)
    assert np.all(train_mask | val_mask | test_mask)
    for ep_id in np.unique(episode):
        memberships = int(train_mask[episode == ep_id].any()) + \
            int(val_mask[episode == ep_id].any()) + int(test_mask[episode == ep_id].any())
        assert memberships == 1
    with (data / "episodes.csv").open(newline="") as fh:
        ledger = list(csv.DictReader(fh))
    assert len(ledger) == 5
    assert {int(row["seed"]) for row in ledger} == {10, 12, 14, 16, 18}
    report = json.loads((data / "quality_report.json").read_text())
    assert report["episodes"] == 5
    assert report["attempted_episodes"] == 9
    assert report["failed_episodes_attempted"] == 4
    assert report["success_rate_of_collection"] == pytest.approx(5.0 / 9.0)
    assert report["obs_dim"] == 43
    assert sum(report["steps_by_split"].values()) == report["steps"]


def test_bc_trains_and_produces_callable_policy(trained_student):
    out, data, student_path = trained_student
    summary = json.loads((out / "bc" / "summary.json").read_text())
    assert np.isfinite(summary["val_rmse"])
    assert np.isfinite(summary["val_mae"])
    assert summary["val_rmse"] >= 0.0
    assert summary["closed_loop"]["episodes"] == 2
    for key in pipeline.CSV_FLAGS:
        assert key in summary["closed_loop"]
    assert student_path.exists()
    net = pipeline.load_student(student_path)
    policy = pipeline.make_policy(net)
    action = policy(np.zeros(43, dtype=np.float32))
    assert np.asarray(action).shape == (7,)
    assert np.all(np.isfinite(action))
    assert np.all((-1.0 <= action) & (action <= 1.0))
    with (out / "bc" / "train_log.csv").open(newline="") as fh:
        log = list(csv.DictReader(fh))
    assert len(log) == 2


def test_dagger_aggregation_grows_dataset(trained_student):
    out, data, student_path = trained_student
    before = len(np.load(data / "peg_dataset.npz", allow_pickle=False)["obs"])
    args_base = ["dagger", "--dataset", str(data / "peg_dataset.npz"),
                 "--epochs", "2", "--eval-episodes", "2", "--eval-seed", "70000",
                 "--hidden", "32", "--batch", "16", "--takeover", "0.5"]
    assert pipeline.main(args_base + ["--student", str(student_path), "--round", "1",
                                      "--episodes", "2", "--seed-base", "20"]) == 0
    with np.load(data / "aggregate.npz", allow_pickle=False) as blob:
        after_one = len(blob["obs"])
        first_episode_ids = set(int(v) for v in blob["episode"].tolist())
    assert after_one > before
    round1 = out / "dagger" / "round01"
    assert (round1 / "summary.json").exists()
    assert (round1 / "train_log.csv").exists()
    with (round1 / "episodes.csv").open(newline="") as fh:
        episodes = list(csv.DictReader(fh))
    assert len(episodes) == 2
    summary1 = json.loads((round1 / "summary.json").read_text())
    assert summary1["dataset_states_total"] == after_one
    assert summary1["labelled_states_added"] > 0
    student1 = round1 / "student_dagger_r1.pt"
    assert student1.exists()
    assert pipeline.main(args_base + ["--student", str(student1), "--round", "2",
                                      "--episodes", "2", "--seed-base", "22"]) == 0
    with np.load(data / "aggregate.npz", allow_pickle=False) as blob:
        after_two = len(blob["obs"])
        second_episode_ids = set(int(v) for v in blob["episode"].tolist())
    assert after_two > after_one
    assert first_episode_ids < second_episode_ids


def test_eval_writes_one_csv_row_per_episode(trained_student):
    out, data, student_path = trained_student
    assert pipeline.main(["eval", "--student", str(student_path), "--episodes", "3",
                          "--seed-base", "94000"]) == 0
    with (out / "eval" / "per_episode.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6
    for condition in ("nominal", "pose_dr"):
        subset = [row for row in rows if row["condition"] == condition]
        assert len(subset) == 3
        assert {int(row["seed"]) for row in subset} == {94000, 94001, 94002}
        assert all(row["success"] in ("True", "False") for row in subset)
    for key in pipeline.CSV_FLAGS:
        assert key in rows[0]
    summary = json.loads((out / "eval" / "summary.json").read_text())
    assert summary["nominal"]["episodes"] == 3
    assert summary["pose_dr"]["episodes"] == 3
    assert summary["nominal"]["successes"] == 2
    assert summary["pose_dr"]["successes"] == 2
    assert 0.0 <= summary["nominal"]["wilson_lower"] <= summary["nominal"]["success_rate"]
    assert summary["nominal"]["success_rate"] <= summary["nominal"]["wilson_upper"] <= 1.0
    assert summary["pose_dr"]["domain_randomisation"] is True


def test_dataset_reports_expert_not_ready(workdirs, monkeypatch):
    out, data = workdirs
    monkeypatch.setitem(sys.modules, "z28_expert", None)
    with pytest.raises(SystemExit, match="expert not ready"):
        pipeline.main(["dataset", "--episodes", "1", "--seed-base", "10",
                       "--out", str(data)])
    assert not (data / "peg_dataset.npz").exists()
