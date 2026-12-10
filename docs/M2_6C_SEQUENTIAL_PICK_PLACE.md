# M2.6c - Sequential skill acquisition: phase-conditioned PPO for the full pick-and-place

Status: **IMPLEMENTED, TRAINED, FORMALLY EVALUATED. THE END-TO-END TASK IS STILL NOT SOLVED.**

What this round delivered, measured:

| Item | Result |
|---|---|
| Phase-conditioned observation (42 -> 46 D) | **works**, and the initial policy is end-to-end identical to the stage-3 checkpoint (same 30/30 rows, same metres) |
| Sequential curriculum resets (4 valid physical initial states) | **works**, all three grasped-state distributions verified by measured pad forces |
| XY alignment sub-skill | **learned**: 204/755 (27 %) curriculum episodes succeed, and the best checkpoint finishes the end-to-end task at **26.8 mm** goal XY (inside the frozen 30 mm tolerance) versus **137.9 mm** for the inherited stage-3 policy |
| Controlled lowering sub-skill | **not learned**: 4/1039 (run 1) and 0/277 (run 2) curriculum successes; every end-to-end episode ends with the object pushed below its resting height |
| Gripper opening | **partially learned**: the gripper action is no longer frozen closed (release measured in 1/30 end-to-end episodes in every sequential policy, versus 0/30 for stage 3), but the release sub-skill never completes |
| End-to-end pick-and-place from the ORIGINAL reset | **0/30, Wilson 95 % [0.0, 11.4]**, in both nominal and pose-DR conditions, for every trained checkpoint |
| Multi-seed replication | **BLOCKED**: one training seed only, budget exhausted |

No success criterion, physics parameter, observation element of the frozen 42-D block, action mapping,
gripper geometry, `noslip_iterations`, stage 1-3 checkpoint or the scripted expert's role was changed.
The scripted expert never acts during training or evaluation.

---

## 1. Why each mechanism exists (measured motivation, not design taste)

From docs/M2_6B_STAGE4B_RESULT.md, all measured in the previous round:

1. **Phase aliasing.** The state "object held ~100 mm from the goal at carry height" is nearly the same
   observation whether the learner should keep transporting, finish the XY alignment, or start
   lowering - and the reward is a different function of the state in each case. Stage 4b descended
   early (226 mm) while 116 mm away from the goal and never opened the jaws.
2. **The last action was never sampled.** The one-shot release payment was paid 0/429 times, so PPO
   never saw a positive sample of the state that payment is attached to.
3. **The gripper action mean sat at -3.0** (measured again in this round, section 6), i.e. far outside
   the [-1, 1] action bounds, with log_std -0.078 (std 0.93). A sample can only reach
   `a[6] > 0` with a 3.5 sigma draw: the probability is 0.0015. The gripper literally could not
   explore "open".
4. **A single monotone "distance to the goal pose" potential** makes descending better than holding
   height even when the XY is wrong, so the transport skill was traded away while the new behaviour
   was learned.

Everything below is a direct answer to one of those four measurements.

---

## 2. Phase-conditioned observation (42 -> 46 D) and the phase machine

`scripts/z1_seq.py` implements `PhaseManager`: a **pure function of measured state** that labels the
current sub-task. It never sees the action, the reward, or the future, and it never commands anything.

| Phase | Entered when (measured) | Leaves when |
|---|---|---|
| 0 transport | always the start | grasped + lifted >= 50 mm + goal distance <= **80 mm** |
| 1 align_xy | the above | goal distance > **130 mm** (back to 0, hysteresis) |
| 2 lower | XY inside the frozen 30 mm tolerance for **3 consecutive steps** | goal distance > **45 mm** (back to 1, hysteresis) |
| 3 release | real object-to-goal-pad contact + XY in tolerance + tilt <= 30 deg | terminal (the episode either pays or fails) |

The one-hot phase indicator is **appended** to the frozen 42-D block:

```
o' = [ o (42, unchanged) , one_hot(phase) (4) ]
```

so `observation_space = Box(46)` while `action_space` stays `Box(7)` with the unchanged mapping
`u_close = (1 - a[6]) / 2` (a[6] = -1 closed, +1 open). The 42-D block is **bit-identical** to the
unconditioned environment (tested with `np.array_equal`).

### Checkpoint-compatible initialisation

`scripts/z1_ppo_seq.py::expand_policy_obs` widens only the first linear layer of the policy and value
nets (256x42 -> 256x46), copies all 42 old columns bitwise, sets the 4 new columns to **exactly zero**,
and copies every other parameter unchanged (13 tensors, 155,663 scalars). Measured equivalence on 200
random observations: **max |mean difference| = 2.4e-7** (float32 round-off), **max |log_std difference|
= 0.0**, and the same observation with each of the four phase one-hots gives identical actions.

The end-to-end proof is stronger than the unit test: in the formal evaluation the **46-D initial
policy reproduces the 42-D stage-3 checkpoint exactly** - 0/30 in both conditions, final XY 137.9 mm
(nominal) / 118.9 mm (pose DR), 116/118 steps, peak force 4.18/7.69 N, and the same 30/30 failure
phases, row for row (results/z1_eval/seq/per_episode.csv).

---

## 3. Sequential curriculum: four valid physical initial states

Reset construction is the only place where the object pose is written, exactly as before
(`object_qpos_writes` is still the no-cheat counter and is still 0 inside `step()`; tested for every
curriculum kind). `_place_grasped_state()` places the object, solves IK for the grasp pose, commands
the fingers to full closure so the pads close **onto** the object over a settling window, and then
**verifies the grip from measured pad forces**. No weld, no mocap, no external force, no constraint.

Measured facts that shaped the implementation:

* the arm sags 15-27 mm when the fingers close on the 0.15 kg object, and the object then creeps down
  through the tapered pads at ~0.25 mm per physics step while the pads are static;
* lifting the object back up by servo **does not work**: a measured 150 mm attempt slid the object out
  of the jaws and dragged the arm with it (the same failure documented in M2.3);
* therefore the constructor lets the physics settle and **records the height it actually produced**
  (`info["curriculum_state"]`) instead of fighting it. The realised distributions are in
  results/z1_runs/ppo_seq_seed0/env_validation.json.

| Curriculum reset | Object state | Phase at reset | Episode cap | One-shot payment |
|---|---|---|---|---|
| `full` (original) | on the pedestal, arm parked | 0 | 600 | frozen success predicate |
| `grasp_xy` | grasped, carry height, **40-110 mm** from the goal | 1 | 150 | 15 at XY in tolerance + safe height |
| `grasp_lower` | grasped, XY at goal +-10 mm, 20-330 mm above the pad | 2 | 150 | 15 at real pad contact |
| `grasp_release` | grasped, **resting on the goal pad**, jaws still closed | 3 | 120 | 25 at measured release |

The 40-110 mm XY offsets are deliberately outside what the inherited skill solves (stage 3 measures
20-30 mm on its own seeds), which is why the alignment sub-skill has to be *learned* rather than
inherited.

---

## 4. Reward: r3-seq (scripts/z1_reward.py)

The reward follows the **measured phase** instead of a single distance potential. Every term is a
difference of measured quantities, so nothing pays for holding still and nothing can be farmed by
failing early.

| Phase | Terms |
|---|---|
| 0 transport | the **unchanged R1 shaping** (approach, alignment, grasp, lift, transport potentials and the force / penetration / action penalties). Verified identical to `reward_v1` term by term (71 phase-0 steps of a scripted episode, max difference **0.0**). |
| 1 align_xy | `r_xy = w_xy * clip(d_xy(t-1) - d_xy(t), +-20 mm)` with w_xy = 30, and `r_h = -w_h * |z - z_safe|` with w_h = 4 / m. Descending during alignment is a cost. |
| 2 lower | `r_z = w_z * clip(d_z(t-1) - d_z(t))` **only** while XY is inside the frozen tolerance; descending outside it pays nothing and is penalised (`r_invalid_descent`); `r_lower_floor` penalises pushing the object **below** the resting height; `r_rest_dwell` pays a capped amount for actually holding the object at the resting height with real pad support. |
| 3 release | `r_open_progress` pays the **measured jaw-opening increase** while the object really rests on the goal pad; `r_early_open` penalises opening without pad support. |
| all | keepers (the grasp must be kept, upright in phases 1-2), effort/smoothness/force/penetration penalties, and the environment-gated one-shots (frozen success terminal, release window, curriculum payment). |

The release window the *reward* asks for is 3 consecutive fully-settled steps
(`release_settle_steps = 3`). This is a **reward** parameter, not a success criterion: the frozen
stage-4 predicate is untouched. It was reduced from 15 because the measured facts show nobody ever
reached 15 (the scripted expert's best run reached 3), i.e. the old term could never be paid - the
same class of defect that made stage 4b pay its release bonus 0/429 times.

---

## 5. Skill preservation: KL anchor to the frozen stage-3 policy

`scripts/z1_ppo_seq.py::PPOSeq` is `stable_baselines3` 2.9.2 `PPO` with **one** added loss term:

```
loss = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss
       + kl_coef * mean_batch  sum_{k=1..7} KL( N(mu_theta, sd_theta) || N(mu_ref, sd_ref) )
```

* The reference bank is built from **real trajectories of the frozen stage-3 policy**
  (`collect_reference_bank`, original reset, pose DR on): 1,595 observations in the correction run.
* The protected set is exactly the states the inherited skill owns: **the approach/grasp phase**
  (object not yet held) **and the transport phase** (held, lifted, still outside the goal tolerance).
  The align/lower/release states are deliberately **not** protected, so the new sub-skills can move.
* With `kl_coef = 0` the loss is bitwise the stock PPO loss (regression-tested). The term is part of
  the same backward pass and the reference is detached.
* Measured during training: `kl_ref` = 2.37 -> 1.59 over the correction stage (logged per update in
  results/z1_runs/ppo_seq_seed0_correction/train_updates.csv). Post-hoc, the stage-4 final checkpoint's
  reference KL against the stage-3 bank is **0.0062** - the anchor held.

---

## 6. Gripper saturation: measured, then fixed structurally

Measured on the inherited policy (200 observations, 2,000 samples, `scripts/z1_gripper_probe.py`,
results/z1_runs/ppo_seq_seed0/gripper_exploration_probe.json):

| Scenario | mean a[6] | std a[6] | P(a[6] > 0) | P(a[6] > 0.5) |
|---|---|---|---|---|
| inherited mean / log_std | -2.9172 | 0.9251 | **0.0015** | 0.0000 |
| `set_gripper_exploration(2.5)` | -2.9172 | 2.5000 | **0.1160** | 0.0860 |
| exploration + phase bias [0,0,0,+3] | +0.0828 | 2.5000 | **0.4925** | 0.4080 |

Fix (both authorised by the task, neither hardcodes an action):

1. `PhaseGripperPolicy` (`scripts/z1_ppo_seq.py`): `ActorCriticPolicy` plus a **learned,
   phase-conditioned bias of 4 parameters** added to the gripper action mean only,
   `delta = (obs[:, -4:] * phase_bias).sum(-1)`, zero-initialised so the initial policy is bit-identical
   to the inherited one (measured max abs difference **0.0** across `forward`, `evaluate_actions`
   and `get_distribution`).
2. `set_gripper_exploration(2.5)`: widens **only** the gripper dimension of the exploration std; the
   other six dimensions stay bit-identical.

Effect measured in the training data: the mean measured jaw opening over a rollout rose from 22.9 mm to
28-30 mm, and the share of release-curriculum episodes in which the jaws really reached the 32 mm
release threshold rose from 6/53 (run 1, first stage) to 42/216 (correction run). The gripper is no
longer frozen; it is still not accurate.

---

## 7. Training: budget, schedule, compute

A single PPO policy throughout; the curriculum only decides **which initial state** an episode starts
from. The policy is never handed a phase by the script - it reads the phase the environment derives
from physics.

| Run | Stage | New env steps | Reset mixture (full / xy / lower / release) | lr | kl_coef |
|---|---|---|---|---|---|
| `ppo_seq_seed0` | S1 align | 20,480 | 0.20 / 0.35 / 0.25 / 0.20 | 2e-4 | 0.5 |
| | S2 lower | 25,600 | 0.30 / 0.20 / 0.35 / 0.15 | 2e-4 | 0.5 |
| | S3 release | 20,480 | 0.40 / 0.15 / 0.20 / 0.25 | 2e-4 | 0.5 |
| | S4 full task | 51,200 | 0.70 / 0.10 / 0.10 / 0.10 | 1e-4 | 1.0 |
| `ppo_seq_seed0_correction` | S5 correction | 30,720 | 0.45 / 0.10 / 0.25 / 0.20 | 2e-4 | 2.0 |
| **total** | | **148,480 / 150,000** | | | |

S5 is the "fixed-budget targeted correction" line of the plan, spent on the three measured defects of
run 1 (no lowering stop signal, frozen gripper, unprotected approach phase). It warm-starts from the
S4 final checkpoint; its policy class is `PhaseGripperPolicy`, so the shared weights are restored and
**the Adam state is not** (documented consequence: the correction stage starts with fresh optimiser
moments).

Compute: 319.8 s (run 1) + 92.7 s (correction) of training, ~170 s of formal evaluation, 9 s of tests.
Warm start chain: stage-3 seed-0 best -> `init_policy_46.zip` (sha256 57a54678...) -> S1..S4 ->
`model_ppo_seq_seed0_final.zip` -> S5 ->
`model_ppo_seq_seed0_correction_S5_correction_u030.zip`.

---

## 8. What the curriculum actually learned (per kind, measured)

| Run | Curriculum kind | Episodes | Sub-skill successes | Jaw opened >= 32 mm | Mean final z error |
|---|---|---|---|---|---|
| run 1 | `grasp_xy` | 755 | **204 (27 %)** | 33 | 87.2 mm |
| run 1 | `grasp_lower` | 1039 | 4 (0.4 %) | 56 | 56.8 mm |
| run 1 | `grasp_release` | 823 | 0 | 37 | 51.2 mm |
| run 1 | `full` | 1875 | 0 | - | 57.9 mm |
| correction | `grasp_xy` | 94 | 11 (12 %) | 38 | 79.1 mm |
| correction | `grasp_lower` | 277 | 0 | 132 | 56.8 mm |
| correction | `grasp_release` | 216 | 2 (1 %) | 42 | 51.2 mm |

The alignment sub-skill is real. The lowering sub-skill is not: the diagnosis from run 1's lowering
episodes is unambiguous - XY is excellent (median 7.3 mm), the grasp is held for 99 % of the episode
(`grip_frac` 0.99), and 950/1039 episodes end with `object_knocked_off_pedestal` at a median of
**50.5 mm below the resting height**: the policy lowers correctly and then keeps going, pushing the
object through/beside the pad. That is what `r_lower_floor` and `r_rest_dwell` were added for in S5,
and 30,720 steps were not enough for the stop behaviour to appear (0/277).

---

## 9. Formal end-to-end evaluation from the ORIGINAL reset (N = 30)

Protocol: 30 episodes per policy and condition, deterministic actions, every episode from
`init="original"` (object on the pedestal, arm parked, no curriculum state, no phase hint), frozen
stage-4 success predicate. Primary condition **pose DR on** (30 distinct initial states); the nominal
(DR off) column is the deterministic baseline and is reported separately because with DR off the reset
is deterministic and the 30 rows are one rollout (documented in M2.6b).

Seeds 13000..13029, no cherry-picking; results/z1_eval/seq/per_episode.csv has every row.

### Pose DR on (primary)

| Policy | Success | Wilson 95 % | Release | On pad | Grasp | Final XY | Min XY | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 100 % | 118.9 mm | 6.8 mm | 53.1 mm | 52.0 deg | 20.4 mm | 118 | lower 30 |
| seq_init_46d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 100 % | 118.9 mm | 6.8 mm | 53.1 mm | 52.0 deg | 20.4 mm | 118 | lower 30 |
| seq_best_46d | **0/30** | [0.0, 11.4] | 3 % | 17 % | 100 % | 46.2 mm | 39.0 mm | 50.4 mm | 9.6 deg | 21.1 mm | 48 | align 25, release_open 2, lower 2, place_height 1 |
| seq_final_46d | **0/30** | [0.0, 11.4] | 3 % | 20 % | 100 % | 64.9 mm | 37.9 mm | 51.1 mm | 16.8 deg | 20.8 mm | 54 | align 25, release_open 3, lower 1, place_height 1 |
| seq_correction_46d | **0/30** | [0.0, 11.4] | 3 % | 10 % | 100 % | 52.1 mm | 39.1 mm | 49.4 mm | 11.0 deg | 22.3 mm | 43 | align 25, lower 3, release_open 2 |

### Nominal (deterministic baseline)

| Policy | Success | Wilson 95 % | Release | On pad | Final XY | z error | Tilt | Peak force | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 137.9 mm | 47.1 mm | 45.2 deg | 4.18 N | 116 | lower 30 |
| seq_init_46d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 137.9 mm | 47.1 mm | 45.2 deg | 4.18 N | 116 | lower 30 |
| seq_best_46d | **0/30** | [0.0, 11.4] | 0 % | 0 % | **26.8 mm** | 49.0 mm | **7.4 deg** | **2.06 N** | 43 | lower 30 |
| seq_final_46d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 42.5 mm | 45.1 mm | 0.5 deg | 0.27 N | 46 | align 30 |
| seq_correction_46d | **0/30** | [0.0, 11.4] | 0 % | 0 % | 45.6 mm | 46.6 mm | 8.3 deg | 0.51 N | 41 | align 30 |

Reading the table honestly:

* The sequential policies move the object to **26.8 mm** (best checkpoint, nominal) and **39 mm**
  (best case, pose DR) of the goal - the frozen 30 mm tolerance is reached in the nominal condition -
  and they end **upright** (0.5-11 deg versus 45-52 deg for the inherited policy) with a **much lower
  contact force**. That is the alignment sub-skill working end to end.
* Every episode still fails, and every failure is the same one: the object ends ~46-53 mm **below** its
  resting height, i.e. it is pushed through or beside the pad instead of being lowered onto it.
* Release is measured in 1/30 episodes per sequential policy (3 %) and never ends in a stable rest.

### Did the phase machine actually fire on the real full task?

Yes - on the end-to-end rollouts (pose DR, 30 episodes), counted from the phase-visit column:

| Policy | Episodes that entered align_xy | ... lower | ... release |
|---|---|---|---|
| seq_best_46d | 6/30 | 2/30 | 1/30 |
| seq_final_46d | 14/30 | 2/30 | 1/30 |
| seq_correction_46d | 30/30 | 3/30 | 1/30 |

The transitions come from measured physics (grasp + lift + 80 mm, XY tolerance held 3 steps, real pad
contact), which is the property this round was supposed to establish.

---

## 10. Gates

| Gate | Status | Evidence |
|---|---|---|
| G1 stage-3 checkpoint correctly inherited | **PASS** | the 46-D initial policy reproduces the 42-D checkpoint exactly: mean diff 2.4e-7 on 200 observations, log_std identical, and end-to-end identical results (0/30, 137.9/118.9 mm, 116/118 steps, force 4.18/7.69 N, same 30/30 failure phases, row for row) |
| G2 single conditioned PPO implemented | **PASS** | one policy, one action space (7-D, unchanged mapping), 46-D observation, 4-D measured phase; `PhaseManager` issues no actions; every phase is trained from the same network |
| G3 XY alignment acquired | **PASS** | 204/755 curriculum successes (27 %); end-to-end final XY 26.8 mm (nominal), inside the frozen 30 mm tolerance, versus 137.9 mm inherited |
| G4 controlled lowering acquired | **FAIL** | 4/1039 then 0/277 curriculum successes; 30/30 end-to-end episodes end 46-53 mm below the resting height (`object_knocked_off_pedestal`) |
| G5 gripper opens autonomously | **FAIL** | it now opens in 1/30 end-to-end episodes and 42/216 release-curriculum episodes (baseline 0), but the sub-skill never completes; opening is neither reliable nor correctly timed |
| G6 object really released | **FAIL** | 3 % (1/30) release rate in pose DR, 0 % nominal; no episode releases onto a stable support |
| G7 object rests stably | **FAIL** | 0/30 came to rest at the goal in both conditions |
| G8 end-to-end from the original reset | **FAIL** | 0/30 [0.0, 11.4] in both conditions for every trained checkpoint |
| G9 independent seeds | **BLOCKED** | one training seed (0); the 150,000-step budget is spent (148,480 used), so no second seed exists and no 3-seed claim is made |
| G10 code, data, video, SHA256 | **PASS** | code + 64 passing tests, configs/manifests/SHA256SUMS, per-episode CSVs, Wilson intervals, three labelled failure videos recorded continuously from the reset; **no success video exists because no episode succeeded** |

---

## 11. What is still missing, and why (measured, not guessed)

1. **Lowering does not stop at the pad.** Diagnosed from 950/1039 lowering failures at a median 50.5 mm
   below the resting height with XY at 7.3 mm and the grasp held 99 % of the time: the descent is
   executed correctly and then continues. S5 added a one-sided floor and a capped dwell payment;
   30,720 steps did not produce the stop behaviour. The most consistent explanation with everything
   measured in M2.3-M2.6b: the object is only "on the pad" for a few steps before the pads press it
   sideways, so the state that the stop term pays for sits on the edge of a failure attractor. Breaking
   that probably needs a dedicated lowering-only curriculum (not in budget) or a finer contact-triggered
   reward shape around first touch.
2. **Release timing.** The gripper now explores "open" (P(a[6] > 0) 0.0015 -> 0.49 at phase 3), but the
   open command is not synchronised with real support: in the 1/30 released end-to-end episodes the
   object was already 45-90 mm away and 40-54 deg tilted when the jaws opened.
3. **The full task is a composition of three sub-skills, and two of them are missing.** With alignment
   solved and lowering/release unsolved, the end-to-end number is 0/30 by construction - and it is
   reported as 0/30.

Also stated plainly: **no multi-seed replication was run** (budget), the S5 correction run does not
restore the Adam state, and no episode of any trained policy ever succeeded, so this round has **no
success video** - only labelled failure videos plus the scripted reference from the previous round.

---

## 12. Reproduction

```bash
cd /srv/drone/Desktop/零次方/zerith_h1_mujoco
.venv/bin/python -m pytest tests -q                     # 64 passed
.venv/bin/python scripts/z1_seq_probe.py                # env/phase/reward validation (VALIDATION_PASS)
.venv/bin/python scripts/z1_ppo_seq.py --selftest       # 42->46 expansion equivalence
.venv/bin/python scripts/z1_gripper_probe.py            # gripper saturation measurements
.venv/bin/python scripts/z1_train_seq.py --tag ppo_seq_seed0 --seed 0 \
    --eval-episodes 8 --eval-every 4 --reference-episodes 24
.venv/bin/python scripts/z1_train_seq.py --tag ppo_seq_seed0_correction --correction \
    --correction-steps 30720 --policy-class phase_gripper --gripper-std 2.5 \
    --resume-from results/z1_runs/ppo_seq_seed0/model_ppo_seq_seed0_final.zip
.venv/bin/python scripts/z1_eval_seq.py --episodes 30 --out results/z1_eval/seq
```

---

## 13. Artifacts

Training:
* results/z1_runs/ppo_seq_seed0/ - `init_policy_46.zip` and its JSON report, `train_updates.csv`
  (115 updates with losses, KL, gripper mean/std, phase means), `train_episodes.csv` (4,492 episodes),
  `eval_during_training.csv`, `reference_bank.npz`, `env_validation.json`,
  `gripper_exploration_probe.json`, every stage checkpoint plus the selected best checkpoint,
  `train.log`
* results/z1_runs/ppo_seq_seed0_correction/ - the same for the 30,720-step correction stage (30 updates,
  1,021 episodes, `train.log`)
* results/z1_runs/SHA256SUMS_m26c.txt (67 files)

Evaluation:
* results/z1_eval/seq/per_episode.csv (5 policies x 2 conditions x 30 episodes)
* results/z1_eval/seq/summary.json, `comparison_table.md`, `videos.json`, `eval.log`
* results/z1_eval/seq/seq_best_46d_failure_seed13000.mp4,
  seq_final_46d_failure_seed13000.mp4, seq_correction_46d_failure_seed13000.mp4
  (640x480, 25 fps, continuous from the original reset, labelled FAILURE)

Code (this round):
* `scripts/z1_seq.py` - phase machine and curriculum specifications
* `scripts/z1_ppo_seq.py` - 42->46 expansion, PPOSeq with the reference KL, PhaseGripperPolicy,
  gripper diagnostics
* `scripts/z1_env.py` - 46-D observation, phase bookkeeping, curriculum resets, sub-skill outcomes,
  terminal conditions, r3-seq feature plumbing
* `scripts/z1_reward.py` - R3SeqParams and reward_v3_seq
* `scripts/z1_train_seq.py` - curriculum trainer (schedules, KL bank, logging, checkpoint selection)
* `scripts/z1_eval_seq.py` - formal evaluation
* `scripts/z1_seq_probe.py`, `scripts/z1_gripper_probe.py` - validation and measurement
* `tests/test_z1_seq.py`, `tests/test_z1_ppo_seq_cli.py`, `tests/test_z1_phase_gripper.py` - 64 tests

Frozen and untouched: robot model, gripper collision geometry, cylinder physics, pedestal and goal pad
geometry, gravity, timestep, friction model, `noslip_iterations = 5`, the 42-D observation block, the
7-D action mapping and its direction, the stage-4 success predicate, the stage 1-3 checkpoints.
