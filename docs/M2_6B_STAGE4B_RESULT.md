# M2.6b - Stage 4b: lower + release + settle

Status: **TRAINING EXECUTED. END-TO-END GATE FAILED.**
The requested 30,000-step stage-4b run was trained from the corrected 4a seed-0 warm start on
the ORIGINAL reset distribution. It did lower and it did become upright, but in formal
evaluation it never held the goal xy, never touched the goal pad, and never opened the jaws at
the goal. The end-to-end
success rate from the original reset is **0/30 (Wilson 95% [0.0, 11.4]) in both DR-off and
pose-DR-on**, so G6-G9 are FAIL. There is exactly one valid 4b seed (0); no 3-seed claim is
made.

This document reports measured values only. Every failed pilot is kept. No success criterion,
reward success condition, physics parameter, observation element or action dimension was
changed.

## 1. Measured geometry and the 4b goal

Measured from the compiled model at construction (Z1PickPlaceEnv.geometry()), not assumed:

| Quantity | Measured |
|---|---|
| goal pad top z | **0.0550 m** |
| object half height | **0.1300 m** |
| goal resting object-centre z = pad top + half height | **0.1850 m** |
| object diameter / initial jaw opening | 0.022 m / 0.0763 m |
| 4a seed-0 carrying centre z (from its config) | 0.5470 m |
| 4a seed-0 lowering span to rest | 0.3620 m |
| stage-4b success z tolerance (frozen) | +-0.015 m about 0.1850 m |

The stage-4b goal is therefore object centre z = 0.185 m at the existing goal xy, with the
existing 30 mm xy tolerance, the existing release definition (measured opening >= diameter +
10 mm = 32 mm) and the existing tilt/settle gates. All are unchanged.

## 2. Warm start and training state

Warm start:
results/z1_runs/ppo_stage4a_seed0/model_ppo_stage4a_seed0_best.zip
(sha256 bccadce37b2987695a5cad91c366740684307501b43e5f22ba25e4a99030b293).

The SB3 .zip contains the policy weights and policy.optimizer.pth; PPO.load restored the
policy and the Adam state. It does **not** contain VecNormalize running statistics (this
environment uses raw 42-D observations), replay data, or the RNG state. This is a
policy+optimizer warm start, **not a bit-exact resume**.

Checkpoints produced by the final run:

| Artifact | sha256 |
|---|---|
| best (held-out selected) | 7436a55a4bde4a7901e2515478c62f2a9df64849f44113585c336dd99b9a2ade |
| final (after 30,720 new steps) | 78692e8255ed1324b50cc2aad4e691dfb93715ba90c39f3e75f62fed40b47f64 |

## 3. Reward diff

The r2 core was not changed:

    vertical_shaping = -w_z * min(|z_obj - z_goal| / z_scale_m, 1)      # gated, held + xy + not released
    release_bonus    = 20.0                                             # one-shot, env-measured release_ok

r2b adds only stage-4 terms, each motivated by a measured 4a -> 4b failure and each covered by
a unit test:

| Added/changed term | Value | One-line rationale |
|---|---|---|
| release_approach = w * (release_phi - release_phi_prev) | w=20, scale=0.30 m | Potential-based 3-D approach to the release pose; gives lowering/centering progress without rewarding hovering or early failure. |
| tilt_approach = w * (tilt_phi - tilt_phi_prev) | w=2, scale=30 deg | The 4a policy carries at ~54 deg but the release gate needs <=30 deg; this pays becoming upright, not a per-step tilt penalty. |
| release_open_shaping = w_open * closure_open_command | w=1, gate xy<=30 mm and abs(z-rest)<=12 mm | The inherited policy never commanded the jaws open; this gives the sparse one-shot release payment a local action gradient. It pays a commanded action, never a success. |
| below_rest_floor | w=2, scale=50 mm | One-sided soft floor against the measured push-through-the-pad overshoot; exactly zero at and above rest. |
| w_grasp_per_pad | 0.05 -> **0.01** | The inherited 0.10/step contact payment is 45 over 450 steps and was a measured reason to keep holding; 4a used 0.01 for the same reason. |

Implementation is in scripts/z1_reward.py (R2Params, reward_v2_stage4); the env supplies
the new reward-only features from measured state in scripts/z1_env.py:

    release_phi, release_phi_prev, tilt_phi, tilt_phi_prev, opening_m, obj_diameter_m,
    tilt_deg, on_goal_pad

The 42-D observation layout and 7-D action layout are untouched. The success predicate is
untouched. The reward-only feature additions are not observations.

Rejected before the final run: absolute xy-hold, quadratic height and downward-speed penalties.
Those pilots are kept (*_pilot_brake12k, *_pilot_precise12k, *_pilot_xy12k,
*_pilot_contact12k). Their measured behavior was exactly the documented failure mode of
absolute penalties: the policy avoided the goal region and xy error grew to 100-200 mm. They
are not used in the final reward.

Tests: **31 passed, 0 failed** (.venv/bin/python tests/run_checks.py and
.venv/bin/python -m pytest tests/test_z1_env.py -q), including new tests for the release
potential, tilt potential, opening shaping, one-sided floor and the unchanged frozen success
predicate.

## 4. Budget, training log and the 15k sub-goal

| Item | Value |
|---|---|
| requested new environment steps | 30,000 |
| actual new environment steps | **30,720** (SB3 collects full 1,024-step rollouts) |
| training episodes | 429 |
| updates | 30 |
| wall time | **120.7 s** |
| training reset distribution | original reset, pose DR on |
| training episode cap | 450 steps (evaluation uses the documented 600) |
| eval during training | 8 deterministic DR-on episodes, original reset, every update |
| policy | MlpPolicy [256,256], lr 1e-4, n_steps 1024, batch 256, 10 epochs, gamma 0.99, ent_coef 0.003 |

The per-update CSV has policy loss, value loss, entropy loss, KL, clip fraction, explained
variance, training return/success/release/on-pad/lowering/xy/z/tilt/opening/settle, and the
same eval metrics. The per-episode CSV has the mandatory measured fields for all 429 episodes.

Sub-goal check at 15,000 new steps: **an episode had already released** (68/429 training
episodes released at some point), so the "stop if no release at 15k" condition was not
triggered. The release was not, however, a successful release. Measured crosstab over the 429
training episodes:

| Training-episode fact | Count |
|---|---|
| episodes with `released=True` at some step | **68 / 429** |
| episodes with real object-to-goal-pad contact at some step (`on_goal_pad_seen`) | **43 / 429** |
| ... of those 43, episodes that also released | 15 |
| episodes still in goal-pad contact at the terminal step | 18 / 429 |
| episodes with `hold_ok` at some step | **0 / 429** |
| episodes with `settle_time_steps > 0` | **0 / 429** |
| episodes with the one-shot release bonus paid | **0 / 429** |
| episodes with `success=True` | **0 / 429** |

The 43 pad-contact episodes are not placements: their terminal object-centre z is 0.066-0.140 m
(median 0.134 m), i.e. 45-119 mm below the 0.185 m resting centre, with terminal xy 30-187 mm
(median 108.8 mm). The object brushes or clips the pad on the way past while the episode is
already failing `object_knocked_off_pedestal`; it never sits on the pad.

## 5. Gate table

G1-G4 are inherited from the 4a round (docs/M2_6_STAGE4B_DOWN_RELEASE.md) and are repeated here
so the whole M2.6 gate chain is visible in one table. G5-G10 are this round.

| Gate | Status | Measured evidence |
|---|---|---|
| G1 checkpoint / training-state audit | PASS | stage-3 checkpoints load and re-score; seed1 stage-3 retry is 1/8 and was rejected; the SB3 zip holds policy + Adam state only (no running obs stats, no RNG state) - reported, not hidden |
| G2 stage-4a training executed | PASS | corrected 4a: 20,480 new env steps per seed, config + per-update/per-episode CSVs + manifests + SHA256SUMS |
| G3 stage-4a hold | **FAIL** | seed0 **7/8** (xy 29.8 mm, hold error 1.7 mm mean / 5.2 mm max), seed2 **0/8** (xy 159.3 mm, 0 hold steps). The >=6/8-per-seed requirement is not met. |
| G4 reward code + exploit tests | PASS | 31/31 pytest; every forbidden release state pays 0 (weld-free, no object qpos writes) |
| **G5 4b training executed** | **PASS** | 30,720 new env steps, warm-start sha256, checkpoint sha256, config, 30 update rows, 429 episode rows, SHA256SUMS. Optimizer present; no VecNormalize/RNG state. |
| **G6 object really lowered onto the pad** | **FAIL** | On-pad contact 0% in formal evaluation. Mean lowering 226.4 mm but final z = 0.1378 m, i.e. 47.2 mm BELOW the 0.185 m resting centre; the object fails at the pedestal edge, not on the pad. |
| **G7 gripper really opened** | **FAIL** | Final measured opening 20.6 mm, below the 32 mm release threshold. released 0/30, release_started false in the demo trace; commanded a[6] = -1.00 for the entire post-grasp roll-out. |
| **G8 object rests stably after release** | **FAIL** | No release at the goal, so there is no post-release rest to measure. came_to_rest 0/30. |
| **G9 end-to-end from original reset, N=30** | **FAIL** | 0/30 nominal, Wilson [0.0, 11.4]; 0/30 pose-DR-on, Wilson [0.0, 11.4]. |
| **G10 multi-seed statistics** | **BLOCKED** | Only seed 0 is valid in this round. No seed-1 or seed-2 4b claim is made; previous seed-2 4a was already invalid (0/8). The 4b success video is consequently NOT RUN: what exists is a labelled failure video of the 4b policy plus a scripted-expert feasibility reference (section 9). |

## 6. End-to-end evaluation from the ORIGINAL reset

Protocol: N=30 fixed seeds 13000..13029, deterministic, original reset (init=original),
stage 4, frozen success predicate, DR off and pose DR on reported separately. The scripted
expert is an environment-feasibility reference and is never counted as DRL.

### Nominal (DR off)

| Policy | Success | Wilson 95% | Released | On pad | Came to rest | Lowering | Final xy | Final z | Tilt | Opening | Steps | Peak contact force | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage-3 seed0 | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 411.0 mm | 137.9 mm | 0.1379 m | 45.2 deg | 20.8 mm | 116.0 | 5.07 N | lower 30 |
| 4a seed0 | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 420.8 mm | 164.5 mm | 0.1348 m | 106.1 deg | 20.6 mm | 144.0 | 5.01 N | lower 30 |
| **4b seed0 final** | **0/30** | **[0.0, 11.4]** | **0%** | **0%** | **0%** | **226.4 mm** | **115.8 mm** | **0.1378 m** | **1.8 deg** | **20.6 mm** | **63.0** | **2.18 N** | **transport 30** |
| 4b seed0 held-out best | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 299.0 mm | 135.7 mm | 0.1402 m | 26.2 deg | 21.4 mm | 81.0 | 3.03 N | transport 30 |
| scripted expert (reference) | 30/30 | [88.6, 100.0] | 100% | 100% | 100% | 103.4 mm | 5.6 mm | 0.1854 m | 5.0 deg | 76.3 mm | 127.0 | 5.19 N | success 30 |

### Pose DR on

| Policy | Success | Wilson 95% | Released | On pad | Came to rest | Lowering | Final xy | Final z | Tilt | Opening | Steps | Peak contact force | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage-3 seed0 | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 419.4 mm | 118.9 mm | 0.1319 m | 52.0 deg | 20.4 mm | 118.1 | 11.49 N | lower 30 |
| 4a seed0 | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 416.5 mm | 153.9 mm | 0.1369 m | 91.8 deg | 20.5 mm | 140.9 | 5.28 N | lower 30 |
| **4b seed0 final** | **0/30** | **[0.0, 11.4]** | **0%** | **0%** | **0%** | **232.7 mm** | **115.9 mm** | **0.1370 m** | **3.2 deg** | **20.7 mm** | **64.5** | **3.71 N** | **transport 30** |
| 4b seed0 held-out best | 0/30 | [0.0, 11.4] | 0% | 0% | 0% | 325.5 mm | 95.5 mm | 0.1151 m | 64.4 deg | 4.7 mm | 69.8 | 8.60 N | lower 2, transport 28 |
| scripted expert (reference) | 30/30 | [88.6, 100.0] | 100% | 100% | 93% | 103.7 mm | 8.1 mm | 0.1850 m | 2.1 deg | 76.3 mm | 139.9 | 5.43 N | success 30 |

"Lowering" is max object-centre z minus final z. It is not a controlled placement. All 4b
episodes fail object_knocked_off_pedestal (final z is below rest by ~47 mm) or are classified
transport because the closest xy approach never enters the 30 mm goal tolerance.

## 7. Exact mechanism of the failed 4b policy

Deterministic trace of the video seed 13000 (stage4b_demo.mp4), post-grasp:

| Step | object z | xy error | opening | commanded a[6] | on pad | both pads | tilt |
|---|---|---|---|---|---|---|---|
| 20 | 0.247 | 82.7 mm | 20.6 mm | -1.00 | false | true | 16.4 deg |
| 30 | 0.356 | 73.0 mm | 20.5 mm | -1.00 | false | true | 37.3 deg |
| 40 | 0.305 | 68.9 mm | 20.5 mm | -1.00 | false | true | 25.0 deg |
| 50 | 0.223 | 95.5 mm | 20.6 mm | -1.00 | false | true | 12.2 deg |
| 60 | 0.151 | 112.7 mm | 20.6 mm | -1.00 | false | true | 1.8 deg |
| 62 (fail) | 0.138 | 115.8 mm | 20.6 mm | -1.00 | false | true | 1.8 deg |

Measured facts:

* **It is not a jaw-command failure at the goal that can be rescued by a bonus**: a[6] stays
  at -1.00 for the whole post-grasp episode. The jaw is never commanded open.
* **It is not on-pad contact followed by a bounce**: on-pad is false at every step; the object
  is at x = 0.315, y = -0.206 while the goal is x = 0.400, y = -0.285. The closest xy approach
  is 56.6 mm at step 24 (z = 0.293 m), still outside the 30 mm tolerance.
* **The inherited transport skill was not preserved**: the 4a warm start reaches ~20-30 mm xy
  at 0.5 m height; the 4b update replaced that with an early descent. The 4b policy lowers
  226 mm but away from the pad, then falls off the pedestal edge at z = 0.138 m.
* **The upright term worked**: tilt fell from 106 deg (4a) to 1.8 deg (4b). Lowering also
  became smaller and slower (peak force 2.18 N vs 5.01 N). This is a real behavioural change,
  but not the requested one.
* Training did produce 68/429 episodes with released=True at some point and 43/429 episodes
  with real goal-pad contact at some step, but the two rarely coincide (15/429), no episode
  ever held the goal pose (`hold_ok` 0/429), no episode ever met the settle condition
  (`settle_time_steps` 0/429), and 0/429 reached xy <= 30 mm with abs(z - rest) <= 15 mm
  after release. The one-shot release bonus was never paid.

## 7b. Fixed-list diagnosis (measured)

`scripts/z1_diag_stage4b.py` re-plays the 4b final policy on the same 30 nominal seeds and
answers the pre-registered checklist from per-step traces
(`results/z1_eval/stage4b/failure_diagnosis.json`). Measurement only: no criterion, reward or
model changed.

| Fixed-list item | Measured | Verdict |
|---|---|---|
| no lowering | lowering >= 10 mm in **30/30**, mean **226.4 mm** | **refuted** - it does lower |
| wrong direction | **30/30** descend while xy is still outside tolerance; the descent starts at the carry peak | **confirmed** - the timing/direction is wrong, not the magnitude |
| xy drift | min goal distance 56.6 mm (best case, and reached at step 24), final 115.8 mm, drift 59.2 mm; **0/30** ever enter the 30 mm tolerance; **30/30** drift out by >= 20 mm | **confirmed** |
| attitude | final tilt **1.8 deg**, **30/30** within 10 deg | **refuted** - uprightness is solved |
| bounce | **0/30** episodes touch the goal pad at all, so pad contact followed by separation cannot occur | not applicable |
| jaw never opens | commanded a[6] after the grasp is **-1.00 for every step of every episode**; **0/30** command anything above -0.9; measured opening 20.6 mm vs the 32 mm release threshold | **confirmed** |
| tips after release | **0/30** release after the grasp | not applicable |
| settle unmet | **0/30** meet goal-xy + rest; **0/30** within +-15 mm of 0.185 m; mean final z error 47.2 mm | **confirmed** |

Attribution, in the order the failure occurs: the **state/action interface is intact** (it lowers,
it is upright, the jaws obey commands - the grasp phase is unaffected), the **reward signal did
not produce the required behaviour** (the potential terms are monotone in distance-to-goal, so a
descent is always better than holding height even 116 mm away), and the **optimisation had no
positive sample to reinforce** (0/429 training episodes paid the release bonus, 0/429 reached the
goal pose, so PPO never saw the state the bonus is attached to).

## 7c. Protocol caveat discovered while diagnosing: the nominal condition has one rollout

Every policy's "nominal" column is 30 *rows* but **one** independent rollout: with
`domain_randomisation=False` the env reset consumes the seed only for the randomisation, so
`reset(seed=13000..13029)` produces bit-identical initial states. Verified directly in
`per_episode.csv` - for the 4b final policy, `final_obj_x`, `final_obj_z`, `steps`,
`lowering_mm` and `tilt_deg` each have **1 unique value across the 30 nominal rows** of every
policy (stage-3, 4a, 4b, scripted), while the pose-DR rows have 30.

Consequences, stated plainly:

* The nominal 0/30 is the same measurement repeated; its Wilson interval [0.0, 11.4] is **not**
  30 independent trials. The informative interval for this policy is the pose-DR one
  (0/30 distinct rollouts, [0.0, 11.4]).
* The same applies to the earlier nominal numbers in `docs/M2_5_PPO_PICK_AND_PLACE.md`
  (stage 1-3 "100 %" in 25/26/57 steps): those are one deterministic rollout each, not 30.
  The per-seed held-out tables and the pose/mass DR tables are the multi-sample evidence.
* Nothing was re-tuned because of this; the evaluation protocol is reported as it actually
  behaved, and the scripted expert's 30/30 pose-DR result stands on 30 distinct rollouts.

## 8. Answer: can PPO learn lower + release from this holding warm start?

**Not within the fixed 30,000-step budget and the frozen interface.** The run is a real 4b
training run and it did learn two of the three missing behaviours: it stopped the 54-degree
carry and ended upright (1.8 deg) and it stopped the full-height overshoot (lowering 226 mm
instead of 421 mm, peak force 2.18 N). It did not learn the task: it abandoned the goal xy
during descent (115.8 mm final), never made goal-pad contact (0%), and never commanded the
jaws open (a[6] = -1.00, opening 20.6 mm < 32 mm). The earlier signature "dives through the
pad and never opens" is therefore replaced by "descends early, upright, away from the pad, and
never opens." PPO optimised the potential-based release approach as a descent reward before
the policy had secured the xy approach; the 4a transport skill was not retained by the
policy+Adam warm start. This is a negative result for the single-seed protocol, not evidence
that the task is infeasible: the scripted expert still succeeds 30/30 from the same reset.

## 9. Videos

All videos are continuous 25 fps renders from the ORIGINAL reset using the grasp_closeup
camera. stage4b_demo.mp4 is explicitly a **failure**, not a demonstration of success.

| File | Policy | Label |
|---|---|---|
| results/z1_eval/stage4b/stage4b_demo.mp4 | 4b final, seed 13000 | FAILURE - 63 frames, object knocked off pedestal |
| results/z1_eval/stage4b/stage4b_best_failing.mp4 | 4b final, selected failing seed | FAILURE - labelled in videos.json |
| results/z1_eval/stage4b/scripted_expert_success.mp4 | scripted expert | feasibility reference only, not DRL |

## 10. Caveats

1. **One seed only.** Seed 0 is the only valid 4b seed; G10 is BLOCKED. The 0/30 Wilson upper
   bound of 11.4% is the correct uncertainty for 30 episodes, not a claim of 0% capability.
2. The "best" checkpoint is selected on 8 deterministic DR-on episodes. It is also 0/30 on the
   formal N=30 evaluation; no checkpoint in this run succeeds.
3. The 4b final policy is not a resume of 4a: Adam state is restored but there is no
   VecNormalize state and SB3 does not save the RNG state. The first update already differs
   from a bit-exact continuation.
4. Reward engineering history is kept: nine 12k pilots with absolute xy/height/braking terms
   are in results/z1_runs/ppo_stage4b_seed0_pilot*. They are tuning evidence only; the final
   reward is the potential-based version documented above.
5. The scripted expert is a hand-written phase controller, not a learned policy. Its 30/30
   result is an environment-feasibility reference and is never counted as a DRL success.
6. No physics, observation, action, success predicate or release definition was changed. The
   only code changes are reward terms and reward-only measured features.
7. Compute used: final training 120.7 s, formal evaluation 72.0 s, tests 6.4 s, nine kept
   pilots 529.3 s, plus short diagnostics; total well under the 35-minute cap.
8. **The nominal column is one rollout repeated 30 times** (section 7c). The pose-DR column is
   the only 30-sample condition in this report; the nominal Wilson interval is quoted for
   completeness and must not be read as 30 independent trials.
9. The diagnosis in sections 7 and 7b is measurement of a already-trained checkpoint
   (`scripts/z1_diag_stage4b.py`, 1.9 s); it trains nothing and changes nothing.

## 11. Artifacts

Training:
* results/z1_runs/ppo_stage4b_seed0/config.json
* results/z1_runs/ppo_stage4b_seed0/train_manifest.json
* results/z1_runs/ppo_stage4b_seed0/train_updates.csv (30 updates)
* results/z1_runs/ppo_stage4b_seed0/train_episodes.csv (429 episodes, all measured fields)
* results/z1_runs/ppo_stage4b_seed0/model_ppo_stage4b_seed0_best.zip
* results/z1_runs/ppo_stage4b_seed0/model_ppo_stage4b_seed0_final.zip
* results/z1_runs/ppo_stage4b_seed0/candidates/ (12 held-out-selected candidates)
* results/z1_runs/ppo_stage4b_seed0/SHA256SUMS
* kept pilots: results/z1_runs/ppo_stage4b_seed0_pilot*/ (9 runs, 12,288 steps each)

Evaluation:
* results/z1_eval/stage4b/per_episode.csv (300 episodes: 5 policies x 2 conditions x 30)
* results/z1_eval/stage4b/summary.json (Wilson intervals, phases, final poses)
* results/z1_eval/stage4b/comparison_table.md and .csv
* results/z1_eval/stage4b/stage4b_training_curves.png
* results/z1_eval/stage4b/failure_diagnosis.json (fixed-list diagnosis, scripts/z1_diag_stage4b.py)
* results/z1_eval/stage4b/stage4b_demo.mp4 (labelled failure)
* results/z1_eval/stage4b/stage4b_best_failing.mp4 (labelled failure)
* results/z1_eval/stage4b/scripted_expert_success.mp4 (reference)
* results/z1_eval/stage4b/videos.json

Code:
* scripts/z1_reward.py (r2b potential-based terms)
* scripts/z1_env.py (reward-only measured features; unchanged observation/action)
* scripts/z1_train_stage4b.py (dedicated 4b trainer and diagnostics)
* scripts/z1_eval_stage4b.py (formal N=30 eval and video)
* tests/test_z1_env.py (31 tests, all passing)
* results/z1_runs/STAGE4_INDEX.md (updated row)

The requested top-level video path results/z1_eval/stage4b_demo.mp4 is also present; it is the same 63-frame labelled failure, not a success.
