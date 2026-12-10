# M2.6 - Stage 4b: down, release, settle

> **UPDATE (M2.6b):** this document is the pre-4b stopping record. Stage 4b was subsequently
> trained for seed 0 on the original-reset distribution (30,720 new env steps, warm start 4a
> seed-0 best) and evaluated N=30. It failed end-to-end: 0/30, no goal-pad contact, jaws never
> opened. See docs/M2_6B_STAGE4B_RESULT.md and results/z1_eval/stage4b/. The G3/G4 history
> below is retained unchanged as the reason the first round stopped.

Status: **STAGE 4B WAS NOT TRAINED. Gate G3 still fails, now for one seed only.**
The corrected stage-4a definition (measured carrying height, not 40-60 mm) worked on seed 0
(7/8) and did not work on seed 2 (0/8). Because G3 requires >=6/8 for EVERY seed, the plan says
STOP. This document reports the real measurements and keeps every failed variant.

## 1. Correction applied

The previous 4a definition (hold 50 mm above the pad top) required lowering and was therefore
really stage 4b. I measured the carrying height of the actual warm-start policy at the goal xy:

| Seed | Stage-3 carry object z (mean of 8 DR-on successes) | Height above pad top | Stage-3 goal xy error | 4a hold z used |
|---|---|---|---|---|
| 0 | 0.5472 m | 0.4922 m | 13.3 mm | 0.547 m |
| 2 | 0.3284 m | 0.2734 m | 7.6 mm | 0.328 m |

For reference, the old stage-4 seed-0 policy carried at 0.3711 m above the pad top (0.4261 m
object centre), and the earlier "322.7 mm z error" was measured against the goal RESTING centre
(0.185 m), not against the pad top. The coordinate convention was re-checked:

    object centre z = object bottom z + 0.130 m (half-height)
    goal pad top z  = 0.055 m
    goal resting centre z = 0.055 + 0.130 = 0.185 m
    stage-4b lowering span = 4a hold z - 0.185 m
      seed 0: 0.547 - 0.185 = 0.362 m
      seed 2: 0.328 - 0.185 = 0.143 m

The old "about 320 mm" figure is in the right range for seed 0 but is not universal; the two
valid seeds have very different carry heights. Using one fixed 50 mm goal was the mistake.

Corrected stage-4a success predicate (internal stage id 5):

* object xy within the existing 30 mm goal tolerance;
* object CENTRE z within +-20 mm of the MEASURED carry height (not 10 mm, not 50 mm clearance);
* still held by both pads and not released;
* held for 13 consecutive steps = 0.52 s.

The reward r1a uses the same measured hold pose. Stage-4b's z goal remains the resting centre
0.185 m, exactly as required.

## 2. G1 checkpoint / training-state audit

| Seed | Original stage-3 best | Stage-3 eval (8 DR-on episodes) | Use |
|---|---|---|---|
| 0 | results/z1_runs/ppo_curriculum_seed0/model_ppo_curriculum_seed0_stage3_best.zip | 8/8 | valid warm start |
| 1 | .../ppo_curriculum_seed1/...stage3_best.zip | 0/8 (known broken) | rejected |
| 2 | .../ppo_curriculum_seed2/...stage3_best.zip | 8/8 | valid warm start |

Seed 1 retry: load stage-2 best, rerun the ORIGINAL stage-3 config (lr 3e-4, n_steps 1024,
batch 256, n_epochs 10, ent_coef 0.005) for 50,176 new env steps. Result: **1/8**. Still invalid,
so the report carries two valid seeds (0 and 2), not three.

SB3 .zip contents: data, pytorch_variables.pth, policy.pth, **policy.optimizer.pth**,
_stable_baselines3_version, system_info.txt. Adam state is present. There is **no** VecNormalize
file and no running observation statistics because this environment uses raw 42-D observations.
SB3 does not store the RNG state, so warm starts are policy+optimizer resumes, not bit-exact RNG
continuations.

## 3. Reward changes

### 3.1 Before (R1)

    place = w_place * gate if (stage >= 4 and goal_ok) else 0

goal_ok only becomes true after release+rest. There is no lower/open gradient.

### 3.2 r2-stage4 (the requested two additions)

    # 1. vertical shaping, only while grasped, xy inside goal tolerance, not released
    if stage in (4, 5) and z_shape_gate and carry_gate(f, p) > 0:
        vertical_shaping = -w_z * min(|obj_z - z_goal_m| / z_scale_m, 1.0)
    # w_z = 1.0, z_scale_m = 0.10 m

    # 2. one-shot release payment, stage 4b only
    if stage == 4 and release_ok and pay_release_bonus:
        release = 20.0

z_goal_m is the resting centre 0.185 m for stage 4b, and the measured hold z for stage 4a.
Terms are logged separately: vertical_shaping and release_bonus. The release gate requires
measured opening >= diameter+10 mm, both pad forces < 50 mN, actual goal-pad contact, xy <= 30 mm,
z <= 15 mm, tilt <= 30 deg, linear speed <= 0.03 m/s, angular speed <= 0.50 rad/s, 15 consecutive
steps, and a latched "not opened from above rest+12 mm" condition. The high-drop veto is latched
at the first opening transition. The exploit tests cover high drop, pads still supporting, moving
pad touch, and passing through while held: all pay 0.

### 3.3 r1a (stage-4a curriculum helper)

* potential 3-D approach to the measured hold pose, w_hold = 20.0, scale 0.30 m, carry-gated;
* one-shot 20 when the measured hold pose is first reached;
* capped dwell payment 0.5/step up to 5.0 per episode;
* one-sided soft floor -2.0 below the resting centre (only when held over the goal);
* per-pad contact payment reduced from 0.05 to 0.01 to prevent high-carry idling from beating
  the 40 success terminal.

## 4. Training budgets

| Run | Stage | Requested | Actual new steps | Warm start | Wall |
|---|---|---|---|---|---|
| ppo_stage4a_seed0 (corrected, measured 0.492 m) | 5 (4a) | 20,000 | 20,480 | seed0 stage3_best | 84.3 s |
| ppo_stage4a_seed2 (corrected, measured 0.273 m, mixed) | 5 (4a) | 20,000 | 20,480 | seed2 stage3_best | 72.5 s |
| ppo_stage4a_seed2 (corrected, hold-ready only) | 5 (4a) | 20,000 | 20,480 | seed2 stage3_best | 80.4 s |
| ppo_stage4b_seed0/2 | 4 (4b) | 30,000 | NOT RUN | - | - |

PPO config: MlpPolicy [256,256], lr 2e-4, n_steps 1024, batch 256, n_epochs 10, gamma 0.99,
gae_lambda 0.95, clip 0.2, ent_coef 0.005, 4 CPU threads. Training episodes cap 300 steps.
Seed 0 used 50/50 mixed original/hold-ready resets; seed 2 was tried both with the same mixed
reset and with 100% hold-ready resets. Formal evaluation and video use the original reset only.

## 5. Four failed low-goal 4a variants (kept, not noise)

These are the pre-correction variants. They are the evidence that the 50 mm goal was the wrong
target, not just a reward-tuning problem.

| Variant | What changed | Why it failed | Best eval |
|---|---|---|---|
| ppo_stage4a_seed0_r2z_failed | low 50 mm goal; r2 absolute z penalty; R1 contact reward 0.05/pad | 0.1/step contact reward * 600 = 60 > 40 success; policy idled/carried high and avoided the xy goal region; 0/8 | 0/8 |
| ppo_stage4a_seed0_r1a_nocontact_failed | low 50 mm goal; 3-D hold potential; contact reward 0; lr 1e-4 | policy learned to lower but overshot to z about 0.136 m (below rest) and drifted; 0/8 | 0/8 |
| ppo_stage4a_seed0_r1a_noholdbonus_failed | low 50 mm; one-shot hold bonus 20; 300-step cap | hold signal existed, but 4a required lowering 0.3 m; policy released early / xy drift 90-200 mm; 0/8 | 0/8 |
| ppo_stage4a_seed0_v3_failed | low 50 mm; dwell + floor shaping | stopped the worst overshoot but final z still about 0.136 m, xy 90-120 mm; 0/8 | 0/8 |
| ppo_stage4a_seed0_v4_failed | low 50 mm; hold-ready reset | destroyed the stage-3 transport skill; 0/8 | 0/8 |
| ppo_stage4a_seed0_v5_failed | low 50 mm; strong 3-D potential | still drove through the pad; 0/8 | 0/8 |
| ppo_stage4a_seed0_v6_failed | low 50 mm; mixed reset, final low-goal config | 0/8 | 0/8 |
| ppo_stage4a_seed0 (corrected) | measured 0.492 m carry height, +-20 mm | **7/8** at update 1; then overtraining degraded later candidates, so the held-out best is kept | **7/8** |
| ppo_stage4a_seed2_highgoal_mixed_failed | measured 0.273 m carry height, mixed reset | 0 hold samples; inherited seed-2 policy only passes through the hold point transiently | 0/8 |
| ppo_stage4a_seed2 (corrected, hold-ready) | measured 0.273 m, hold-ready reset | still 0 hold samples; 0/8 | 0/8 |

The seed-0 corrected result is the direct test of the parent diagnosis: once the goal was moved
to the measured carrying height, 4a went from 0/8 to 7/8 with the same 20k budget.

## 6. Gate table

| Gate | Status | Evidence |
|---|---|---|
| G1 checkpoint audit | PASS | seed0 8/8, seed2 8/8; seed1 retry 1/8 rejected; optimizer present, no running stats |
| G2 stage-4a training executed | PASS | corrected 4a 20,480 steps per seed; logs/checkpoints/manifests/SHA256SUMS |
| G3 stage-4a hold | **FAIL** | seed0 **7/8** (xy 29.8 mm, hold error 1.7 mm mean / 5.2 mm max, release 0%), seed2 **0/8** (xy 159.3 mm, hold steps 0). Requirement >=6/8 per seed is not met. |
| G4 reward code + exploit tests | PASS | 28/28 pytest; all forbidden release states pay 0 |
| G5 stage-4b training | NOT RUN in this record | this round stopped at G3; the later M2.6b round ran it - **PASS** (30,720 steps, seed 0) |
| G6 lowering onto pad | NOT RUN in this record | later M2.6b round: **FAIL** (0 % goal-pad contact) |
| G7 gripper opens | NOT RUN in this record | later M2.6b round: **FAIL** (20.6 mm < 32 mm, a[6] = -1.00) |
| G8 stable rest | NOT RUN in this record | later M2.6b round: **FAIL** (no release, 0/30 at rest) |
| G9 formal 4b N=30 | NOT RUN in this record | later M2.6b round: **FAIL** 0/30 [0.0, 11.4] nominal and pose-DR |
| G10 multi-seed 4b + success video | NOT RUN | later M2.6b round: **BLOCKED** (one seed only), so no success video - labelled failure video instead |

## 7. Corrected G3 detail

Protocol: 8 deterministic held-out episodes per seed, DR on, stage 5, measured hold height.
Seeds 910000+100*seed+k. The seed-0 best checkpoint is the update-1 candidate (7/8); later
training candidates collapsed, so the held-out best is used.

| Seed | Success | xy error mean | hold-centre error mean/max | tilt mean | release rate | hold steps mean |
|---|---|---|---|---|---|---|
| 0 | 7/8 | 29.8 mm | 1.7 / 5.2 mm | 53.8 deg | 0% | 11.4 |
| 2 | 0/8 | 159.3 mm | n/a | 19.3 deg | 0% | 0.0 |

Seed 0 passes the per-seed threshold; seed 2 does not. G3 is therefore FAIL overall.

## 8. End-to-end from the ORIGINAL reset (N=30, fixed seeds, deterministic)

The corrected 4a policies are now evaluated on stage 4, from the original reset, with the frozen
stage-4 success predicate. The scripted expert is an environment-feasibility reference, not DRL.

### Nominal (DR off)

| Policy | Success | Wilson 95% | Final z error | Lowering | Release | Failure phases |
|---|---|---|---|---|---|---|
| stage3 seed0 | 0/30 | [0.0, 11.4] | 47.1 mm | 411.0 mm | 0% | lower 30 |
| stage3 seed2 | 0/30 | [0.0, 11.4] | 48.3 mm | 279.9 mm | 0% | lower 30 |
| stage4a seed0 (corrected) | 0/30 | [0.0, 11.4] | 50.2 mm | 420.8 mm | 0% | lower 30 |
| stage4a seed2 (corrected) | 0/30 | [0.0, 11.4] | 49.2 mm | 306.5 mm | 0% | lower 30 |
| stage4b seed0/2 | NOT RUN | - | - | - | - | G3 failed |
| scripted expert | 30/30 | [88.6, 100.0] | 0.4 mm | 103.4 mm | 100% | success 30 |

### Pose DR on

| Policy | Success | Wilson 95% | Final z error | Lowering | Release | Failure phases |
|---|---|---|---|---|---|---|
| stage3 seed0 | 0/30 | [0.0, 11.4] | 53.1 mm | 419.4 mm | 0% | lower 30 |
| stage3 seed2 | 0/30 | [0.0, 11.4] | 48.4 mm | 297.8 mm | 0% | lower 30 |
| stage4a seed0 (corrected) | 0/30 | [0.0, 11.4] | 48.1 mm | 416.5 mm | 0% | lower 30 |
| stage4a seed2 (corrected) | 0/30 | [0.0, 11.4] | 48.0 mm | 325.7 mm | 0% | lower 30 |
| stage4b seed0/2 | NOT RUN | - | - | - | - | G3 failed |
| scripted expert | 30/30 | [88.6, 100.0] | 0.2 mm | 103.7 mm | 100% | success 30 |

"Lowering" is max object-centre z minus final z. It is not a controlled placement. Final z is
about 45-52 mm BELOW the resting centre, final speed is 0.2-0.47 m/s, on_goal_pad is 0%, opening
is about 21 mm (below the 32 mm release threshold), and every trained-policy episode ends
object_knocked_off_pedestal. Release never happens in these end-to-end runs.

## 9. Why the corrected 4a still fails globally

Seed 0 proves that lowering is not required for 4a and that a measured carry-height hold is
learnable with the warm start: 7/8, hold error 1.7 mm mean, no release, same 20k budget. The
remaining failure is seed-specific:

* The seed-2 stage-3 policy passes through the hold pose at step 31 of a stage-5 rollout
  (object z 0.321 m, xy 7 mm, hold_ok true for one step), then lifts to 0.407 m, drifts to xy
  98-109 mm and knocks the object off by step 80.
* The seed-2 corrected 4a training produced **0 hold_ok samples in 280 training episodes**
  (mixed reset) and **0** in the hold-ready-only retry. The held-out best stayed 0/8.
* Seed 0 produced a positive hold sample and a 7/8 held-out candidate; seed 2 did not. This is
  not a goal-definition failure any more. It is an exploration/optimisation failure of the
  seed-2 warm start plus the frozen 42-D/7-D interface, not evidence that lowering is needed.
* The 20k budget is still a factor: the seed-0 candidate was good at update 1 and then degraded,
  showing the policy is near a local optimum and the budget is used fighting that, not climbing
  toward a hold. But the seed-2 curve has no positive sample at all, so "more budget" alone is
  not demonstrated to be sufficient.

## 10. Why stage 4b was not run

G3 is a hard gate. Seed 0 passing does not compensate for seed 2 failing; running 4b would
violate the stated protocol. No stage-4b checkpoint, no 4b formal evaluation and no 4b success
video exist. The r2-stage4 reward code and exploit tests are complete and pass, but they were not
exercised by a trained 4b policy.

## 11. Artifacts

Training:
* results/z1_runs/ppo_stage4a_seed0/ (corrected, best 7/8)
* results/z1_runs/ppo_stage4a_seed2/ (corrected hold-ready retry, 0/8)
* results/z1_runs/ppo_stage4a_seed2_highgoal_mixed_failed/ (0/8, kept)
* results/z1_runs/ppo_stage4a_seed0_lowgoal_failed/ and ppo_stage4a_seed2_lowgoal_failed/ (kept)
* results/z1_runs/ppo_stage4a_seed0_*_failed/ (all earlier reward variants, kept)
* results/z1_runs/ppo_curriculum_seed1_retry_stage3/ (1/8)

Evaluation:
* results/z1_eval/stage4_failed/per_episode.csv (300 episodes)
* results/z1_eval/stage4_failed/summary.json (Wilson intervals, failure phases)
* results/z1_eval/stage4_failed/comparison_table.md
* results/z1_eval/stage4_failed/carry_height_audit.json
* results/z1_eval/stage4_failed/g1_audit.json
* results/z1_eval/stage4_failed/g3_summary_highgoal.json
* results/z1_eval/stage4_failed/g3_stage4a_highgoal_eval.csv (8+8 held-out)
* results/z1_eval/stage4_failed/stage4a_training_curves.png
* results/z1_eval/stage4_failed/stage4a_failure.mp4 (failing 4a rollout from original reset)
* results/z1_eval/stage4_failed/scripted_expert_success.mp4 (feasibility reference, not DRL)
* results/z1_eval/summary_stage4_failed.json and comparison_table_stage4_failed.md

Code:
* scripts/z1_env.py
* scripts/z1_reward.py
* scripts/z1_train_stage4.py
* scripts/z1_eval_stage4.py
* scripts/z1_retry_stage3_seed1.py
* tests/test_z1_env.py

## 12. Caveats

* No stage-4b training. No complete PPO pick-and-place success.
* Two valid stage-3 seeds (0 and 2), not three. Seed 1 retry 1/8.
* Stage 4a seed 0 passes (7/8); seed 2 fails (0/8); G3 FAIL overall.
* The stage-0 best 4a checkpoint is update 1; later candidates collapsed. This is held-out
  selection, not cherry-picking a success seed: the same protocol selected both seeds' best.
* The end-to-end table evaluates 4a on stage 4 (no 4a success shortcut), from the original reset.
* Warm starts have policy+Adam state but no RNG state or running statistics.
* No frozen item changed: model, gripper collision geometry, cylinder physics, goal pad geometry,
  gravity, friction, timestep, noslip_iterations=5, 42-D obs layout, 7-D action layout and
  u=(1-a[6])/2, original stage-1..3 checkpoints, original stage-4 success predicate. No weld,
  mocap, object-qpos write in step(), or end-effector pose sync.
* The hold-ready reset writes object pose only inside reset(), as the original reset already does;
  it is a training curriculum, never used for formal evaluation or video.
* Total measured training wall: about 1,060 s (971.8 s across all 4a manifests, including the
  failed low-goal variants, plus 88.2 s for the seed-1 retry), plus roughly 4-5 minutes for the
  end-to-end evaluation and video rendering. This remains under the 45-minute compute cap.
