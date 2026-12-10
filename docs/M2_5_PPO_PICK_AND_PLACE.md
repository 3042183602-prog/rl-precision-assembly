# M2.5 - PPO pick-and-place: training, evaluation, and an honest negative on stage 4

**Bottom line.** A PPO policy trained with the four-stage curriculum solves the first three
stages at 100% in formal evaluation (30/30 each, Wilson 95% [88.6, 100]), and **does not solve
the full pick-and-place task**: the selected stage-4 checkpoint succeeds **0/30** (Wilson 95%
[0, 11.4]). The scripted expert remains the only policy that solves stage 4 (30/30, [88.6, 100]).
The stage-4 policy reaches the goal xy (14.1 mm error, inside the 30 mm tolerance) but carries the
object 322 mm above the goal and never releases it; all 30 episodes truncate at the 600-step
budget. This is a clean negative, not a hidden success.

The environment, reward, scripted expert, scene, IK and the M2.3/M2.4 files were not modified.
Only new training/evaluation scripts and result artifacts were added.

---

## 1. Deliverables and paths

| Item | Path |
|---|---|
| PPO + curriculum trainer | scripts/z1_train_ppo.py |
| Formal evaluator | scripts/z1_eval.py |
| Scripted-expert reference video helper (extra) | scripts/z1_render_scripted_video.py |
| Seed-0 curriculum run | results/z1_runs/ppo_curriculum_seed0/ |
| Seed-1 curriculum run | results/z1_runs/ppo_curriculum_seed1/ |
| Seed-2 curriculum run | results/z1_runs/ppo_curriculum_seed2/ |
| Best stage-4 checkpoint (deliverable) | results/z1_runs/ppo_curriculum_seed1/model_ppo_curriculum_seed1_stage4_best.zip |
| Deliverable alias | results/z1_runs/ppo_curriculum_seed1/model_ppo_curriculum_seed1.zip |
| Per-episode CSV | results/z1_eval/per_episode.csv |
| Summary with Wilson intervals | results/z1_eval/summary.json |
| Comparison table | results/z1_eval/comparison_table.md and .csv |
| Domain-randomisation table | results/z1_eval/domain_randomisation.md and .csv |
| Training curves | results/z1_eval/training_curves.png |
| Raw curve series | results/z1_eval/training_series.csv, eval_series.csv |
| Trained-policy video (failed attempt) | results/z1_eval/policy_demo.mp4 |
| Scripted-expert reference video (success) | results/z1_eval/scripted_expert_demo.mp4 |

Each run directory contains config.json, train_manifest.json, throughput_probe.json,
train_episodes.csv, eval_log.jsonl, per-stage best/final checkpoints and candidate checkpoints.

---

## 2. Throughput measurement and budget (measured before training)

A 2,000-step random-action probe on the stage-4 environment was run **before** choosing the
training budget, exactly as requested. The probe was repeated at the start of each seed:

| Seed | Stage-4 probe | Wall for 2,000 steps |
|---|---|---|
| 0 | 898.3 steps/s | 2.226 s |
| 1 | 832.4 steps/s | 2.402 s |
| 2 | 929.1 steps/s | 2.153 s |

The conservative measured throughput is about **832 steps/s** for the raw environment. PPO
end-to-end (rollout + update + held-out checkpoint evaluation) ran at **490-538 steps/s**
(281,600 steps / 574.5 s, 551.0 s and 523.1 s for seeds 0, 1 and 2; mean about 512 steps/s).

**Budget actually used:** 30,000 / 50,000 / 50,000 / 150,000 env steps for stages 1/2/3/4.
That is 280,000 requested steps per seed. Because PPO rolls out in blocks of 1,024 steps, each
run used **281,600 env steps**: 30,720 / 50,176 / 50,176 / 150,528. Three seeds used
**844,800 env steps** in total. The default budget is well inside the 90-minute cap; training
three seeds took 1,648.5 s (27.5 min), formal evaluation 287.1 s (4.8 min), and the reported
end-to-end run is therefore about **32 minutes**. Including the exploratory probes and the
failed stage-4 shaping experiments described in section 8, approximately **65-70 minutes** of
wall compute were used, still under the 90-minute target.

---

## 3. PPO and curriculum setup

The SB3 PPO configuration is the requested one:

| Setting | Value |
|---|---|
| Policy | MlpPolicy, net_arch [256, 256] |
| gamma | 0.99 |
| n_steps | 1024 |
| batch_size | 256 |
| learning_rate | 3e-4 |
| clip_range | 0.2 |
| ent_coef | 0.005 |
| n_epochs | 10 (SB3 default) |
| gae_lambda | 0.95 |
| vf_coef / max_grad_norm | 0.5 / 0.5 |
| Device | CPU |
| Seeds | 0, 1, 2 |

Training used the environment's existing domain randomisation (object xy +-8 mm, yaw +-0.4 rad),
reward version r1, and the existing success predicates. No success threshold was changed.

Curriculum: stage 1 reach+grasp, stage 2 grasp+lift 50 mm, stage 3 lift+transport, stage 4 full
pick-and-place with release. **Stage k was initialised from the best held-out checkpoint of stage
k-1**, with the same seed. Selection during training used deterministic evaluation on 8 held-out
episodes (eval seeds around 810,000-860,000), never the training return. Checkpoints were saved
under each run as model_<tag>_stage{k}_best.zip and model_<tag>_stage{k}_final.zip.

The final stage-4 checkpoint was selected across all three seeds by deterministic held-out
evaluation on 12 episodes (seeds at 910,000+), not by training reward. All three stage-4
candidates scored **0/12**; the tie-break selected seed 1 (mean return 72.07 vs 71.97 for seed 0
and 56.99 for seed 2). The per-stage comparison uses the best held-out checkpoint for each stage
independently (seed 0 for stages 1 and 3, seed 1 for stages 2 and 4); this matters because seed 1's
stage-3 training failed while seed 0's stage-3 training succeeded.

---

## 4. Training results (8 held-out deterministic episodes per candidate)

| Seed | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Training wall |
|---|---|---|---|---|---|
| 0 | 8/8 | 8/8 | 8/8 | 0/8 | 574.5 s |
| 1 | 8/8 | 8/8 | **0/8** | 0/8 | 551.0 s |
| 2 | 8/8 | 8/8 | 8/8 | 0/8 | 523.1 s |
| **Aggregate** | **24/24** | **24/24** | **16/24** | **0/24** | 1,648.5 s |

Stage 1 and stage 2 solve reliably from all three seeds. Stage 3 solves from 2 of 3 seeds; seed
1's stage-3 PPO run collapsed (0/8 at every checkpoint) despite initialising from a successful
stage-2 checkpoint. Stage 4 never succeeded in any seed under the pure curriculum.

The per-seed best stage-1/2 returns are 47-63; stage 3 is 66-68 when it succeeds; stage 4 is
65-72 **without a single success**. That last number is the central warning: the stage-4 return
is earned by carrying the object high, not by placing it.

---

## 5. Formal evaluation protocol

* N = **30 episodes per stage per policy**.
* Deterministic actions (PPO mean action; scripted policy's deterministic phase controller).
* Headline comparison on the **nominal reset** (domain_randomisation=False) so all four policies
  see exactly the same initial condition. Episode seeds: 5000 + 1000*stage + i.
* PPO uses the stage-k checkpoint on stage k, selected by held-out evaluation.
* Every success is the environment's own measured success flag; no threshold was relaxed.
* Intervals are Wilson score 95% intervals, not normal approximations.
* **Read the nominal column correctly:** with domain_randomisation=False the reset is
  deterministic, so the 30 nominal rows of any one policy are 30 copies of ONE rollout. Their
  Wilson interval is therefore reported for completeness but is not 30 independent trials
  (verified in M2.6b: `final_obj_x`, `final_obj_z`, `steps`, `lowering_mm`, `tilt_deg` each
  have exactly 1 unique value across the 30 nominal rows of every policy, while the pose-DR rows
  have 30). The multi-sample evidence in this document is the per-seed held-out table and the
  object-pose/mass DR tables, not the nominal Wilson interval.
* Per-episode CSV fields include success, steps, max/final object lift in mm, final goal error,
  peak contact force, per-pad force at first grasp and peak grasp force, knocked-over flag,
  object tilt, release, opening, termination reason and failure string.

The evaluator also records the stage-4 checkpoint on the existing object-pose randomisation ON
with different seeds, and on an additional reset-time mass wrapper (section 7).

---

## 6. Headline comparison table (nominal reset, N = 30)

The table is also in results/z1_eval/comparison_table.md. Cells show success rate [Wilson 95%]
(mean return, mean steps).

| Policy | Stage 1 reach+grasp | Stage 2 grasp+lift | Stage 3 lift+transport | Stage 4 full pick-place |
|---|---|---|---|---|
| Random actions | 0.0% [0.0, 11.4] (ret -4.3, 253 steps) | 0.0% [0.0, 11.4] (ret -5.5, 327 steps) | 0.0% [0.0, 11.4] (ret -5.6, 333 steps) | 0.0% [0.0, 11.4] (ret -7.6, 446 steps) |
| Stand still | 0.0% [0.0, 11.4] (ret 0.0, 300 steps) | 0.0% [0.0, 11.4] (ret 0.0, 400 steps) | 0.0% [0.0, 11.4] (ret 0.0, 500 steps) | 0.0% [0.0, 11.4] (ret 0.0, 600 steps) |
| Scripted expert | 100.0% [88.6, 100.0] (ret 47.2, 69 steps) | 100.0% [88.6, 100.0] (ret 63.4, 71 steps) | 100.0% [88.6, 100.0] (ret 67.7, 87 steps) | 100.0% [88.6, 100.0] (ret 84.2, 127 steps) |
| Trained PPO | **100.0% [88.6, 100.0]** (ret 62.7, 25 steps) | **100.0% [88.6, 100.0]** (ret 63.4, 26 steps) | **100.0% [88.6, 100.0]** (ret 68.0, 57 steps) | **0.0% [0.0, 11.4]** (ret 71.9, 600 steps) |

PPO is faster than the scripted expert on stages 1-3 (25/26/57 steps vs 69/71/87) and reaches
higher returns on stages 1-3. It does not solve stage 4. The random and stand-still baselines are
0% at every stage, so the stage-1-3 result is not an artifact of an easy success predicate.

### Stage-4 diagnostics (trained PPO, nominal, N=30)

| Quantity | Mean / value |
|---|---|
| Success | 0/30 (Wilson [0, 11.4]) |
| Termination | 30 truncated at 600 steps |
| Final object-goal xy error | 14.1 mm (inside the 30 mm xy tolerance) |
| Final object-goal z error | 322.7 mm |
| Final object lift above rest | 322.2 mm |
| Max lift reached | 365.0 mm |
| Released at end | 0/30 |
| Object tilt at end | 87.3 deg |
| Peak contact force | 7.50 N mean (max 7.50 N) |
| Per-pad force at first grasp | 2.67 N left / 4.58 N right |
| Per-pad peak force during grasp | 4.98 N left / 5.33 N right |
| Knocked off pedestal | 0/30 |

So the policy has learned grasp, lift and transport, and it reaches the goal xy, but it keeps the
object high and tilted and never opens the gripper at the goal. The failure is lower/release, not
approach or transport.

For comparison, the scripted expert on stage 4: 30/30, 127 steps, 84.2 return, 5.6 mm final goal
error, 3.62/3.62 N peak pad force, 0 knocked over.

---

## 7. Domain randomisation test

The environment already randomises object xy (+-8 mm) and yaw (+-0.4 rad) at reset. It does not
expose mass or friction randomisation. For the mass test I used a reset-time wrapper in the
evaluator that scales the object body mass and its inertia by U[0.8, 1.2]; the success predicate,
physics model, contacts and thresholds are unchanged. This is documented in z1_eval.py.

| Stage | Condition | Success | Wilson 95% | Mean return | Mean steps |
|---|---|---|---|---|---|
| 1 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 62.67 | 25.0 |
| 1 | object-pose DR ON | 30/30 (100.0%) | [88.6, 100.0] | 62.97 | 28.8 |
| 2 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 63.41 | 26.0 |
| 2 | object-pose DR ON | 30/30 (100.0%) | [88.6, 100.0] | 63.44 | 26.3 |
| 3 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 68.01 | 57.0 |
| 3 | object-pose DR ON | 29/30 (96.7%) | [83.3, 99.4] | 66.37 | 56.9 |
| 4 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 71.93 | 600.0 |
| 4 | object-pose DR ON | 0/30 (0.0%) | [0.0, 11.4] | 71.86 | 600.0 |
| 4 | object-pose + mass DR ON | 0/30 (0.0%) | [0.0, 11.4] | 57.93 | 436.8 |

Success-rate deltas (absolute percentage points): stage 1 **0.0**, stage 2 **0.0**, stage 3
**-3.3 pp** (one failure out of 30), stage 4 **0.0** (both zero). Pose randomisation therefore
does not hurt the solved stages materially. Mass+pose randomisation changes stage-4 behaviour
(return 57.9, mean steps 436.8) but still produces no success. MuJoCo printed two instability
warnings (QVEL/QACC at a DOF) during the mass-randomised stage-4 episodes; those episodes did not
crash and were counted as failures. The warning is reported rather than hidden.

---

## 8. What worked, what did not, and why

Environment audit: no bug in the MDP or success measurement was found, and no owned file
(scripts/z1_env.py, scripts/z1_reward.py, scripts/z1_grasp_scene.py, scripts/z1_ik.py,
scripts/z23_*.py) was edited. The stage-4 limitation is a reward-shaping / exploration issue, not
a changed success criterion. All success numbers come from the environment's measured success
flag.

### Worked

* The existing environment is a good RL environment: deterministic reset, bounded observation,
  potential-based reward, and a real contact-only grasp.
* Stage 1 learns very fast (8/8 by 20k steps in all seeds; final policy succeeds in 25 steps).
* Stage 2 is stable from every seed.
* Stage 3 works from 2/3 seeds. The successful policy transports to the goal xy in 57 steps,
  faster than the scripted expert's 87.
* Held-out checkpoint selection caught the seed-1 stage-3 collapse instead of hiding it.
* Object-pose domain randomisation costs little on stages 1-2 and only one episode on stage 3.
* The model-free policies keep contact forces low (stage 4 peak 7.5 N, far below the 40 N abort
  threshold) and do not knock the object off the pedestal.

### Did not work

* **Stage 4 never succeeded.** All 3 seeds, all stage-4 checkpoints, 0/8 during training and
  0/12 in global selection; the formal result is 0/30. The policy reaches the goal xy but does not
  lower or release.
* **Stage 3 is seed-sensitive.** Seed 1's stage-3 PPO run failed at every checkpoint (0/8),
  despite a successful stage-2 initialisation. Two of three seeds solve it, so the reported
  stage-3 result uses the best held-out checkpoint (seed 0).
* **The stage-4 return is misleading.** The selected stage-4 policy has the highest stage-4
  return of the three seeds (71.9) but zero successes. The return comes from grasp, lift and
  transport shaping; it is not evidence of pick-and-place. This is exactly why the deliverable
  selection used held-out success, not training return.
* **Auxiliary shaping did not rescue stage 4.** Outside the delivered scripts I tried
  training-only lowering/release potentials, downward-action rewards, and a scripted-action
  imitation reward, including a refinement starting from the stage-4 checkpoint. None produced a
  successful held-out rollout; those experiments are not part of the deliverable and their
  checkpoints were removed. They are recorded here so the negative result is not presented as
  untried.
* A behaviour-cloning probe of the scripted expert also failed at evaluation (0/30): low
  supervised MSE did not survive the distribution shift / phase ambiguity. It was not used.

### Why stage 4 is hard here

The stage-4 success predicate requires the object to be released, resting within 30 mm xy and
15 mm z of the goal, with speed <= 0.03 m/s, held for 8 consecutive steps. The reward has dense
potential shaping for approach, alignment, lift and transport, but no dense term for lowering the
object from carrying height to goal height or for opening at the right moment. The place term
pays only after the object is already released and resting at the goal, which the scripted expert
reaches but the learned policy does not. The result is a policy that optimises the shaping it can
see (carry high, reach the goal xy) and never discovers the release sequence. This is a reward
design limitation, not a relaxed success criterion: the scripted expert still passes 30/30 under
the same predicate.

---

## 9. Video

* results/z1_eval/policy_demo.mp4: the selected stage-4 PPO policy, deterministic, nominal reset,
  seed 12000, 640x480, 25 fps, **601 frames / 24.04 s**, success=False, truncated at 600 steps.
  It shows the learned grasp/lift/carry behaviour and the failure to place. It is not a success
  video.
* results/z1_eval/scripted_expert_demo.mp4: the existing scripted expert on the same camera,
  **128 frames / 5.12 s**, success=True, return 84.22. This is the reference for what a complete
  pick-and-place looks like; it is **not** the trained policy.
* Camera: peg_in_hole_assembly. Rendering uses MuJoCo EGL (MUJOCO_GL=egl), the same offscreen
  path as z23_side_grasp.py --video.

The trained-policy video is deliberately kept as the failed attempt rather than substituting the
scripted expert. A video of a policy that did not succeed would otherwise be misleading.

---

## 10. Curves

matplotlib was not installed in the original venv. I installed matplotlib 3.11.2 into the
existing .venv (Python package only; no repository file changed) and generated
results/z1_eval/training_curves.png. It has one panel per stage, training episode return
(scatter + rolling mean) and deterministic held-out eval success versus cumulative env steps.
The raw series are also exported to training_series.csv and eval_series.csv, so the curves can be
reproduced or replotted without matplotlib.

The plotted run is the selected stage-4 run (seed 1). Its stage-1/2 success jumps to 100%
within about 20k steps, its stage-3 panel is the seed-1 stage-3 collapse (0%), and stage-4 eval
success stays at 0% for the entire 150k-step stage-4 budget. The raw CSVs contain all three runs,
including the seed-0 stage-3 success used in the formal comparison table, so the cross-seed curves
can be replotted without rerunning training.

---

## 11. Reproduction

    cd /srv/drone/Desktop/零次方/zerith_h1_mujoco
    .venv/bin/python scripts/z1_train_ppo.py --seed 0 --tag ppo_curriculum_seed0
    .venv/bin/python scripts/z1_train_ppo.py --seed 1 --tag ppo_curriculum_seed1
    .venv/bin/python scripts/z1_train_ppo.py --seed 2 --tag ppo_curriculum_seed2
    MUJOCO_GL=egl .venv/bin/python scripts/z1_eval.py --episodes 30         --out-dir results/z1_eval
    MUJOCO_GL=egl .venv/bin/python scripts/z1_render_scripted_video.py         --out results/z1_eval/scripted_expert_demo.mp4

The trainer always runs the 2,000-step probe first, then uses the same seed and the previous
stage's held-out best checkpoint. The evaluator is deterministic and writes every episode row.

---

## 12. Final answer to the question

**Does a learned policy solve the task?**
It solves reach+grasp, grasp+lift and lift+transport: **30/30, 30/30 and 30/30** with Wilson
95% lower bounds of 88.6%. It does **not** solve full pick-and-place: **0/30**, Wilson 95%
[0, 11.4]. The best stage-4 checkpoint selected by held-out evaluation is also 0/12. The
scripted expert remains at 30/30 on stage 4.

**Measured throughput:** 832-929 env steps/s on the 2,000-step stage-4 probe; PPO end-to-end
about 512 steps/s including checkpoint evaluation.

**Compute:** 844,800 training env steps; 1,648.5 s training + 287.1 s formal evaluation =
about 32 minutes for the reported path; approximately 65-70 minutes including discarded probes
and superseded evaluation runs.

**Checkpoint:** results/z1_runs/ppo_curriculum_seed1/model_ppo_curriculum_seed1_stage4_best.zip
(alias results/z1_runs/ppo_curriculum_seed1/model_ppo_curriculum_seed1.zip).

**Video:** results/z1_eval/policy_demo.mp4 (trained policy, failed attempt) and
results/z1_eval/scripted_expert_demo.mp4 (scripted reference, success).
