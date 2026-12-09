# Experiment matrix

Every number in the README comes from one of the runs below. Each row states the simulator, the
training budget and the seed count, so results from different conditions are never conflated.

## MuJoCo digital twin

| Experiment | Training | Seeds | Evaluation | Artifact |
|---|---|---|---|---|
| L0 policy | PPO, L0 clearance, 5000 µm | 1 | 40 eps × 2 variants | `results/eval_protocol/m44_p2_L0ckpt_L02_summary.json` |
| L1 policy | PPO, resumed from L0 | 1 | 40 eps × 2 variants | `results/eval_protocol/m44_p2_L1ckpt_L12_summary.json` |
| L2 policy (official) | PPO, resumed from L1, 61,440 steps at L2 (184,320 total) | 1 | 40 eps × 2 variants | `results/mujoco/milestone_4_2_L2/`, `results/eval_protocol/m44_p2_L2ckpt_L234_summary.json` |
| Zero-shot L3 / L4 | none (frozen L2 policy) | — | 40 eps per level × 2 variants | same |
| Geometric transfer L0→L2 / L1→L2 | none (frozen checkpoints) | — | 40 eps × 2 variants | `results/eval_protocol/m44_p2_*` |
| Curriculum vs direct | L0→L1→L2 (80k/60k/60k) vs L2 from scratch (200k) | 3 | 40 eps × 2 variants per seed | `results/eval_protocol/m44_arm_curric_L2_s*`, `m44_arm_direct_L2_s*` |
| Friction DR | 4 friction bands × 40 eps per arm | 1–2 | 160 eps per arm | `results/mujoco/p4_*` |
| Friction DR under curriculum | as above | 3 | 160 eps per arm | `results/eval_protocol/m44_armshift_*` |
| SAC budget study | 200k (3 seeds) vs 600k (1 seed) | 1–3 | 40 eps × 2 variants | `results/eval_protocol/m44_arm_sac*` |
| Privileged scripted expert | none | — | 40 eps × 2 variants | `results/eval_protocol/m44_p2_expert_all_summary.json` |

Common settings unless stated otherwise: PPO (`n_steps` 1024, `batch_size` 256, γ 0.99, GAE 0.95,
lr 3e-4, clip 0.2, `ent_coef` 0.005, net [256, 256]), 3 in-process environments, reward version R5,
chamfer variant for training, initial lateral offset U(0, 2) mm.

## Isaac Lab Factory

| Experiment | Training | Seeds | Evaluation | Artifact |
|---|---|---|---|---|
| Factory PPO baseline | 512 envs, 1500 epochs, 98.3 M frames | 1 | 20 eps official player; 11 eps second run | `isaaclab/results/` |

## What was *not* run

- No L3 or L4 **training** in either simulator: the L3/L4 results are zero-shot evaluations of the
  L2 policy.
- No multiple-seed sweep of the original L0/L1/L2 curriculum (single seed per stage); the 3-seed
  comparison exists for the separate curriculum-vs-direct arms.
- No real-robot experiments.
- No behaviour curriculum (search → coarse align → fine insert) as a *training* schedule; the
  curriculum that is implemented and evaluated is a **geometric** one (clearance 5000 → 3000 → 1000 µm).
  The reasoning, including evidence that search is not the bottleneck in this task, is in
  `docs/MILESTONE_2_SEARCH_AND_CURRICULUM.md`.
