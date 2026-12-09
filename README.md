**English** | [中文](README_zh.md)

# Deep Reinforcement Learning for Robotic Precision Assembly

Training and evaluation code for peg-in-hole precision assembly on a humanoid robot,
with two simulation back-ends: a **MuJoCo digital twin** of the ZERITH-H1 arm (the main,
fully instrumented pipeline) and an **Isaac Lab Factory** baseline used for high-throughput
training. The repository ships the MDP definition, the 6-D Cartesian control interface, the
PPO/SAC training entry points, the curriculum and domain-randomisation experiments, and the
raw evaluation artifacts behind every number quoted below.

> **Scope.** This is the code and results of an undergraduate thesis project. It contains
> *reinforcement learning of a scripted-geometry assembly task in simulation*, not a vision
> or vision-language-action policy: the policy observes simulator ground truth (joint states,
> peg-to-bore error, contact wrench). See [Research Status](#research-status-and-limitations).

---

## Project Overview

**Question.** How far can a single reinforcement-learning policy pushed by curriculum learning
and domain randomisation go on a contact-rich peg-in-hole task, as the radial clearance shrinks
from 5 mm (easy) to 0.25 mm (production-like)?

**Method.** A MuJoCo twin of the robot holds the peg with a rigid weld, exposes a 20 Hz 6-D
end-effector increment command realised by a resolved-rate Jacobian controller, and returns a
32-D observation plus a 6-axis force/torque estimate computed from real contact forces. PPO
(Stable-Baselines3) is trained across five clearance levels; curriculum learning, friction
domain randomisation and initial-offset randomisation are the experimental axes. A separate
Isaac Lab Factory task is trained with 512 parallel environments to establish a high-throughput
PPO baseline with a frozen checkpoint.

**Status.** The environment, MDP, controllers, training and evaluation pipelines are complete and
self-tested. A policy trained at **1 mm clearance** solves **0.5 mm** and **0.25 mm** clearances
**zero-shot** (240/240 episodes over three levels), and the curriculum is shown to be necessary:
three direct-training seeds fail while three curriculum seeds succeed.

---

## Highlights

| # | Result | Evidence |
|---|---|---|
| 1 | **Zero-shot geometric transfer to 0.25 mm clearance.** A PPO policy trained at 1 mm clearance succeeds **40/40 + 40/40** episodes at 0.5 mm and **40/40 + 40/40** at 0.25 mm, with no retraining and the original success criterion. | `results/eval_protocol/m44_p2_L2ckpt_L234_summary.json` |
| 2 | **Curriculum learning is necessary at 1 mm.** Direct training at 1 mm clearance: **0/240** episodes across 3 seeds; L0→L1→L2 curriculum: **239/240** across 3 seeds (Fisher exact p = 2.6e-12 at episode level). | `results/eval_protocol/m44_arm_*`, `results/m44_summary.md` |
| 3 | **Friction domain randomisation over 4 friction bands** (160 episodes per arm, μ ∈ [0.2, 1.0]): baseline **126/160 (78.8%)** → weak DR **160/160 (100%)** → strong DR **151/160 (94.4%)**. | `results/mujoco/p4_*_friction40_summary.json` |
| 4 | **Isaac Lab Factory PPO baseline**: 512 parallel environments, 1500 epochs, **98.3 M** environment frames, simulator throughput median **2,107 FPS** (step+RL update median 1,720 FPS, peak 1,996 FPS); the frozen checkpoint scores **19/20 (95%)** on the official success counter. | `isaaclab/results/` |
| 5 | **Episode independence was audited and repaired.** Three cross-episode state leaks were found (servo integral, accepted IK branch, friction write-back); after the fix, 6/6 independence checks pass and the same seed reproduces a bit-identical trajectory. | `results/audits/independence_check.json` |

Contact quality is reported separately from success, because the two tell different stories —
see [Results](#experimental-results).

---

## System Architecture

### MuJoCo digital twin (main pipeline)

```mermaid
flowchart LR
  A["ZERITH-H1 MJCF<br/>26 actuated joints"] --> B["peg_in_hole scene<br/>L0..L4 clearance<br/>chamfer / flat variants"]
  B --> C["MuJoCo 3.3.7<br/>20 Hz control, 400 Hz physics"]
  C --> D["AssemblyPerception<br/>ray-cast bore radius<br/>6-axis wrench from contacts"]
  D --> E["32-D observation<br/>q, qdot, pos/rot error,<br/>wrench, peg velocity"]
  E --> F["PPO / SAC<br/>SB3 MlpPolicy [256,256]"]
  F --> G["6-D end-effector increment"]
  G --> H["Resolved-rate Jacobian<br/>dq = J^T (J J^T + lambda^2 I)^-1 dpose"]
  H --> C
  C --> I["Success criterion<br/>depth >= 15 mm, lateral <= c + 0.5 mm,<br/>tilt <= 5 deg, F <= 30 N, pen <= 0.5 mm"]
  I --> J["Unified evaluation protocol<br/>40 episodes/cell, lateral U(0,2) mm"]
```

### Isaac Lab Factory baseline

```mermaid
flowchart LR
  A["Isaac Lab 3.0.0<br/>IsaacContrib-Factory-PegInsert-Direct"] --> B["512 parallel environments<br/>128-step horizon"]
  B --> C["rl_games PPO<br/>a2c_continuous"]
  C --> D["1500 epochs<br/>98.3 M frames"]
  D --> E["Frozen checkpoint<br/>SHA256 6c0a3602..."]
  E --> F["Official player<br/>env-level success counter<br/>19/20 = 95%, 11/11"]
```

---

## Experimental Results

All numbers below are read from the JSON/CSV artifacts committed in `results/`. Every evaluation
uses the same protocol (`scripts/eval_protocol.py`): initial lateral offset ~ U(0, 2) mm, friction
fixed at the compiled baseline, deterministic policy, **40 episodes per (level, variant) cell**,
original success criterion, per-episode CSV output.

### 1. MDP / environment self-tests

| Test | Result |
|---|---|
| MDP self-test (`scripts/mdp_selftest.py`) | **12/12** checks pass, including a 6-axis force/torque interface response (0.00 → 41.35 N / N·m) |
| Reward-function tests (`scripts/reward_tests.py`) | **19/19** assertions pass across reward versions R1–R6 |
| Action-axis test (`scripts/action_axis_test.py`) | **18/18** checks pass (monotone axis response, no joint-limit clipping, Jacobian condition ≤ 14.2) |
| Episode independence (`scripts/t1_independence_check.py`) | **6/6** checks pass |

### 2. Curriculum learning and per-level evaluation (MuJoCo)

| Level | Radial clearance | Policy | Success | Wilson 95% CI | Steps (p50) | Peak force (p50 / max) |
|---|---|---|---|---|---|---|
| L0 | 5000 µm | trained at L0 | **40/40** | [0.912, 1.000] | 12 | 1.71 / 2.51 N |
| L1 | 3000 µm | trained at L1 | **40/40** | [0.912, 1.000] | 12 | 0.00 / 0.00 N (no contact) |
| L2 | 1000 µm | trained at L2 (official evaluation) | **40/40** | [0.912, 1.000] | 13 | 0.71 / 0.95 N |
| L3 | 500 µm | **frozen L2 policy, zero-shot** | **40/40** | [0.912, 1.000] | 13 | 1.46 / 1.93 N |
| L4 | 250 µm | **frozen L2 policy, zero-shot** | **40/40** | [0.912, 1.000] | 13 | 2.07 / 3.31 N |

Each row is 40 episodes of the chamfered variant; the flat (chamfer-less) variant is reported in
the artifacts and also 40/40 at every level.

### 3. Geometric transfer between curriculum stages

The same frozen checkpoints evaluated on the next level (40 episodes/cell):

| Checkpoint | Evaluated on | chamfer | flat | Interpretation |
|---|---|---|---|---|
| L0 policy | L2 | **5/40** | **0/40** | 5 mm-clearance skills do not transfer to 1 mm |
| L1 policy | L2 | **40/40** | **40/40** | 3 mm skills do transfer |
| L2 policy | L3 | **40/40** | **40/40** | transfer survives 2× tighter clearance |
| L2 policy | L4 | **40/40** | **40/40** | transfer survives 4× tighter clearance |

### 4. Contact quality (reported separately from success)

| Level | Peak force p50 (chamfer / flat) | Peak force max (chamfer / flat) | Force integral p50 (chamfer / flat) | Final lateral error p50 (chamfer / flat) |
|---|---|---|---|---|
| L2 | 0.71 / 0.68 N | 0.95 / 0.91 N | 0.065 / 0.063 N·s | 1.11 / 1.10 mm (tol 1.50) |
| L3 | 1.46 / 14.21 N | 1.93 / **29.39 N** | 0.119 / 0.881 N·s | 0.76 / 0.64 mm (tol 1.00) |
| L4 | 2.07 / 12.08 N | 3.31 / **29.56 N** | 0.166 / 0.821 N·s | 0.58 / 0.38 mm (tol 0.75) |

The chamfered bore is entered with very light contact; the flat bore (no chamfer to guide the peg)
is entered with contact forces that reach ~30 N, which is the instantaneous force limit used by the
success criterion. **Success rate alone therefore overstates the quality of the flat-bore solution.**

![Contact quality](results/figures/fig2_contact_quality.png)

![Success by level](results/figures/fig1_success_by_level.png)

![Force and depth traces](results/figures/fig3_force_depth_traces.png)

### 5. Curriculum vs. direct training (3 seeds each, 200k steps each)

| Arm | Training | Seeds | Success (80 episodes/seed) | Per seed |
|---|---|---|---|---|
| `curric` | L0 → L1 → L2 (80k / 60k / 60k steps) | 3 | **99.6%** | 1.000 / 1.000 / 0.988 |
| `direct` | L2 from scratch | 3 | **0.0%** | 0.000 / 0.000 / 0.000 |
| `direct + friction DR` | L2 from scratch, μ ~ U(0.2, 0.8) | 3 | **66.7%** | 1.000 / 1.000 / 0.000 |

![Training curves](results/figures/fig4_training_curves.png)

### 6. Friction domain randomisation (160 episodes per arm, 4 friction bands)

| Arm | Success | Rate |
|---|---|---|
| baseline (no DR) | **126/160** | 78.8% |
| weak DR | **160/160** | 100% |
| strong DR | **151/160** | 94.4% |

### 7. PPO vs SAC and the scripted expert

| Method | L2 | L3 | L4 | Notes |
|---|---|---|---|---|
| PPO (frozen L2 policy, 184k steps total) | 40/40 | 40/40 | 40/40 | lowest contact force on chamfered bores |
| SAC, 200k steps (3 seeds) | 0/240 | — | — | did not converge within the PPO budget |
| SAC, 600k steps (1 seed) | 40/40 | 40/40 | 40/40 | converges after ~240k steps; peak force max 9.82 N at L4 (flat) |
| Privileged scripted expert | 0/40 | 0/40 | 0/40 | works at 5 mm and 3 mm, times out at ≤1 mm |
| Zero-action control | 0/40 | — | — | no contact, no depth |

![PPO vs SAC](results/figures/fig6_ppo_vs_sac_levels.png)

### 8. Isaac Lab Factory baseline (512 parallel environments)

| Metric | Value | Source |
|---|---|---|
| Task | `IsaacContrib-Factory-PegInsert-Direct` (Isaac Lab 3.0.0) | `isaaclab/configs/env.yaml` |
| Parallel environments | **512** | `isaaclab/results/factory_training_metrics.json` |
| Training length | 1500 epochs × 512 envs × 128 steps = **98.3 M frames** | same |
| Simulator throughput | median **2,107 FPS**, mean 2,084 FPS (n = 1500 epochs) | TensorBoard scalars |
| PPO step + update throughput | median **1,720 FPS**, peak **1,996 FPS** | TensorBoard scalars |
| Mean episode reward | 37.5 → **376.8** | TensorBoard scalars |
| Frozen policy, official evaluation | **19/20 = 95%** (mean reward 368.59, 149 steps/episode) | `isaaclab/results/evaluation_20.json` |
| Frozen policy, second evaluation | **11/11 = 100%** | `isaaclab/results/m3_1_eval_formal_11.log` |

---

## Demo

Real MuJoCo episodes rendered offscreen from the frozen L2 policy (no hand-drawn frames, no
static renders). Both are 3 consecutive evaluation episodes, 5 fps playback, recorded at the end
of the episode batch.

**0.25 mm clearance, chamfered bore (zero-shot from the 1 mm policy):**

![Demo L4 chamfer](docs/assets/demo_L4_chamfer.gif)

**1 mm clearance, chamfered bore:**

![Demo L2 chamfer](docs/assets/demo_L2_chamfer.gif)

Regenerate with:

```bash
MUJOCO_GL=egl python scripts/make_demo_video.py \
    --model <checkpoint.zip> --levels L2,L3,L4 --variant chamfer --episodes 3 --fps 5
```

Isaac Lab Factory success episode (149 control steps, 256×256 tiled camera):
`isaaclab/results/ppo_success_ep000.mp4`.

---

## Installation and Quick Start

### Requirements

| Component | Version used |
|---|---|
| Python | 3.12.13 |
| MuJoCo | 3.3.7 |
| Gymnasium | 1.1.1 |
| Stable-Baselines3 | 2.9.2 |
| PyTorch | 2.11.0+cu128 (CPU-only evaluation also works) |
| NumPy | 1.26+ (2.x supported) |
| Isaac Lab (separate subsystem) | 3.0.0, Isaac Sim 4.x, `rl_games` 1.6.x |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Robot assets are not redistributed

The ZERITH-H1 MJCF model and meshes are vendor assets and are **not** part of this repository.
Several scripts therefore do not run out of the box. `assets/README.md` documents the expected
file layout and what to obtain; nothing in this repository is a substitute for the vendor model.

### Commands that are exercised by the committed tests

```bash
# environment / MDP self-tests (need the robot assets)
python scripts/mdp_selftest.py
python scripts/reward_tests.py
python scripts/action_axis_test.py
python scripts/t1_independence_check.py

# train a policy at one level (PPO, 3 in-process envs, 200k steps)
python scripts/train_rl.py --level L2 --lateral-min 0 --lateral-max 0.002 \
    --timesteps 200000 --seed 101 --out my_l2 --no-subproc

# geometric curriculum (L0 -> L1 -> L2)
python scripts/train_rl.py --level L0 --lateral-max 0.005 --timesteps 80000 --seed 101 --out c1 --no-subproc
python scripts/train_rl.py --level L1 --lateral-max 0.003 --timesteps 60000 --seed 101 \
    --resume results/runs/c1/model_c1.zip --out c2 --no-subproc
python scripts/train_rl.py --level L2 --lateral-max 0.002 --timesteps 60000 --seed 101 \
    --resume results/runs/c2/model_c2.zip --out c3 --no-subproc

# unified evaluation: 40 episodes per (level, variant) cell
python scripts/eval_protocol.py --model <checkpoint.zip> --levels L2,L3,L4 \
    --episodes 40 --tag my_eval

# figures and demo video from evaluation artifacts
python scripts/make_final_figures.py
MUJOCO_GL=egl python scripts/make_demo_video.py --model <checkpoint.zip> \
    --levels L2,L3,L4 --episodes 3 --fps 5
```

### Isaac Lab Factory baseline

See [`isaaclab/README.md`](isaaclab/README.md): it requires Isaac Sim/Isaac Lab, reproduces the
512-environment training with `rl_games`, and evaluates the frozen checkpoint with the official
player. It is a *separate* environment from the MuJoCo twin and its numbers are never mixed with
MuJoCo results.

---

## Repository Structure

```text
.
├── h1_assembly/            environment package: MDP, perception, rewards, domain randomisation
├── scripts/                train / evaluate / visualise / analyse entry points (flat, as used)
├── config/ configs/        MuJoCo scene and environment configuration
├── isaaclab/               Isaac Lab Factory baseline: configs, scripts, evaluation artifacts
├── experiments/            experiment matrix: what was run, with which seed and budget
├── results/                evaluation artifacts: per-episode CSV, summaries, figures, audits
├── docs/                   MDP specification, milestone reports, thesis report
├── tests/                  lightweight import and consistency checks
└── assets/                 asset policy (robot assets are not redistributed)
```

`scripts/` is intentionally flat: several modules are imported with `sys.path` tricks that mirror
the working research setup, and splitting them into sub-packages would break the committed
commands. `docs/MDP_SPEC.md` defines the state, action and reward contract.

---

## Research Status and Limitations

**What is demonstrated.** Contact-rich assembly at 0.25 mm clearance from a policy trained at
1 mm, with an explicit success criterion, a per-episode evaluation protocol, and negative results
that are reported rather than hidden (direct training fails; the privileged scripted expert fails
below 1 mm; SAC needs ~3× the budget).

**What is not.**

- **Simulator ground truth only.** The observation contains peg-to-bore error and contact wrench
  taken from MuJoCo. This is *privileged-state RL*, not a vision or VLA policy. The project also
  contains a rendered-RGB estimator whose measured lateral error is 4.72 mm, i.e. far larger than
  a 0.25 mm clearance; it was never used to close the loop.
- **Contact force at tight clearance.** On the chamfer-less bore at 0.5/0.25 mm the peak force
  reaches ~30 N, the instantaneous limit in the success criterion. A force-aware reward is
  required before this can be called gentle assembly.
- **Single training seed per curriculum stage** in the original curriculum (the 3-seed comparison
  is in a separate arm table above).
- **Two different simulators, two different tasks.** The MuJoCo results and the Isaac Lab Factory
  results come from different environments and are never combined into a single claim.
- **No hardware.** Everything is simulation; no real-robot experiments are reported here.

Detailed milestone reports, including the negative results, are in [`docs/`](docs/).

---

## Acknowledgements and License

This project builds on third-party software and assets that remain under their own licenses:

- **MuJoCo** (DeepMind) — Apache-2.0.
- **Gymnasium** (Farama Foundation) — MIT.
- **Stable-Baselines3** — MIT.
- **Isaac Lab / Isaac Sim** (NVIDIA) — BSD-3-Clause (Isaac Lab) with the Isaac Sim EULA for the
  simulator; the Factory task definition used here comes from Isaac Lab.
- **rl_games** — MIT.
- **ZERITH-H1 robot model** — vendor digital-twin asset, **not** redistributed here.

The code in this repository (the `h1_assembly/` package, the `scripts/` tooling, and the
documentation) is released under the MIT license — see [LICENSE](LICENSE). Third-party code and
assets keep their original licenses.

中文说明见 [`README_zh.md`](README_zh.md)。
