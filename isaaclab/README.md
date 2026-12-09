# Isaac Lab Factory baseline (512 parallel environments)

This directory documents the **high-throughput PPO baseline** that was trained on NVIDIA's
Isaac Lab Factory peg-insert task. It is a *different environment and a different task* from the
MuJoCo twin in the repository root: different simulator, different robot, different geometry,
different success definition. Numbers from the two subsystems are never combined into a single
claim.

## Task and configuration

| Item | Value |
|---|---|
| Task | `IsaacContrib-Factory-PegInsert-Direct` |
| Simulator | Isaac Lab 3.0.0 / Isaac Sim 4.x |
| RL library | `rl_games` (a2c_continuous, PPO) |
| Parallel environments | **512** (`configs/env.yaml`, `num_envs`) |
| Physics / control | `dt = 8.333e-3 s`, `decimation = 8`, episode length 10 s |
| Rollout horizon | 128 steps per epoch (`configs/agent.yaml`) |
| Training length | 1500 epochs |
| Total environment frames | 1500 × 512 × 128 = **98,304,000** |

`configs/agent.yaml` and `configs/env.yaml` are the *exact* parameter files written by the training
run (`logs/rl_games/Factory/2026-11-27_19-38-27/params/`), so they can be used to reproduce it.

## Measured throughput

Extracted from the run's TensorBoard event file (1500 scalar points, one per epoch), see
`results/factory_training_metrics.json` for the full extraction:

| Metric | mean | median | min | max | last-200 mean |
|---|---|---|---|---|---|
| `performance/step_fps` (sim + policy) | 2084.1 | **2107.2** | 737.9 | **2478.4** | 2094.7 |
| `performance/step_inference_rl_update_fps` (PPO step + update) | 1704.7 | **1719.6** | 636.7 | **1995.6** | 1711.8 |

So "≈1.9k FPS" refers to the *end-to-end PPO training rate* (peak 1,996 FPS, median 1,720 FPS),
while pure simulator stepping reaches a median of 2,107 FPS. Both numbers are reported here
instead of a single rounded figure.

Mean episode reward rose from **37.5** to **376.8** over the run; episode length was a constant
149 steps (the Factory task does not terminate early on success).

## Evaluation of the frozen checkpoint

| Evaluation | Episodes | Success | Mean reward | Artifact |
|---|---|---|---|---|
| Official player, 20-episode run | 20 | **19/20 = 95.0%** | 368.59 | `results/evaluation_20.json` (SHA256 `d0467520…`) |
| Second formal run | 11 | **11/11 = 100%** | 377.73 | `results/m3_1_eval_formal_11.log` (`SUMMARY` line) |

| Item | Value |
|---|---|
| Checkpoint | `logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth` (213 MB, not committed) |
| SHA-256 | `6c0a36020f2fd553cc709a1ab69312f786e0d377c34b13e9d3e6038add61b124` |
| Success counter | official `info["logs_rew_curr_success"]`, accumulated per episode at the env wrapper level; success criterion, player and episode length were **not** modified |

The single failure in the 20-episode run (episode 18) was not re-run: the evaluation did not save
its random seed or initial pose, and re-creating it would have meant changing the environment. It
is therefore reported as a failure rather than discarded.

`results/ppo_success_ep000.mp4` is one successful episode (149 control steps, 256×256 tiled camera,
30 fps) encoded from the real per-step RGB frames of that episode.

## Reproducing

```bash
# 1. Train (Isaac Lab install + rl_games required)
./scripts/train_ppo.sh          # template used for the 512-env run

# 2. Evaluate the frozen checkpoint with the official player
export OMNI_KIT_ACCEPT_EULA=YES
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
CUDA_VISIBLE_DEVICES=0 <isaaclab-python> -u scripts/eval_official_20ep.py \
    --episodes 20 --ckpt <Factory.pth> --out ./eval_out
```

`scripts/eval_official_20ep.py` is the wrapper that made the evaluation work: it registers
`IsaacRlgWrapper` with `rl_games` and drives the official `Runner.run({"train": False, "play": True})`
path, counting success only in the environment wrapper. Three earlier attempts failed (missing
`vecenv` registration → `KeyError('rlgpu')`; `weights_only=True` on a pickled checkpoint; manual
`player.get_action()` not satisfying the network input contract) and are documented in the thesis
report.
