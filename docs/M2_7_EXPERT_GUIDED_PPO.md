# M2.7 - Expert-guided PPO: behaviour cloning + DAgger on a verified expert

Status: **the pipeline is implemented and run end to end. The DAgger student completes the full task
autonomously: 30/30 (100 %) on the nominal reset and 23/30 (76.7 %) under pose domain
randomisation, measured with the frozen stage-4 predicate. PPO fine-tuning was then run from that
student and DESTROYED the behaviour (0/30) - reported, not hidden.**

Branch `m2.7-expert-guided-ppo` from `6d73ee1` (M2.6F). No previous branch, checkpoint or experiment
was modified.

---

## 1. The expert: interface, verification, and why a second implementation

The existing scripted expert (`z1_env.py::ScriptedGraspPolicy`) is a phase machine with internal
counters; it works (30/30 in earlier rounds) but it can only act along its own trajectory, which is
useless for DAgger, where the expert must label ARBITRARY states the student reaches.

`scripts/z1_expert.py` adds `ExpertLabeler`: the same control law (measured-pose proportional servo,
gain 0.12, action = target error / 0.010 m clipped to [-1, 1]; finger = +1 open / -1 closed) but with
the sub-task derived from MEASURED state, and a monotone latch so it cannot chatter at a phase
boundary. `sync_to_state()` advances the latch to the furthest phase consistent with the current
physics, which is what lets it label student-visited states.

### Action interface (measured through env.step, not asserted)

| Property | Measured |
|---|---|
| action dimension / bounds | 7, [-1, 1] |
| position scale | 0.010 m of TCP per unit (`POS_STEP_M`) |
| direction | +x/+y/+z unit actions move the TCP +x/+y/+z (measured deltas 4.3 / 4.0 / 1.5 mm on the first step, limited by the servo's lead clamp) |
| rotation dims | 0.050 rad/unit; the expert emits 0 (side-grasp orientation held) |
| gripper | `u_close = (1 - a[6]) / 2`: a[6] = -1 closes, +1 opens. Measured opening after 12 steps: **76.28 mm open vs -3.7 mm closed** |
| control rate | 0.04 s per control step, no EMA in the env; the finger target is rate-limited inside the env |
| clipping | env clips the gripper closure and the commanded TCP (workspace box + 20 mm lead clamp); the policy's own action is not clipped |

So expert and student share ONE interface with no coordinate conversion, no re-scaling and no sign
flip. The only interface detail the expert relies on is the same 7-D action the student emits.

### Expert gate: 30/30 in the real environment

`scripts/z1_expert_check.py`, 30 episodes per condition from the original reset, frozen predicate:

| Condition | Success | Mean steps |
|---|---|---|
| nominal | **30/30** | 153.0 |
| pose DR on | **30/30** | 130.5 |

Two defects were found and fixed here, both measured: (a) a purely stateless threshold expert
oscillated at the lift/transport/lower boundaries (lift hovered at 0.075-0.09 m, phases flipping every
2-3 steps) - fixed with the monotone latch; (b) the jaws start OPEN, so `released` is true at reset -
the labeler now requires a real grasp before treating open jaws as a release.

---

## 2. Dataset (real env.step only)

`scripts/z1_m27_pipeline.py dataset`: 100 successful expert episodes, seeds 50000+, pose DR on.

* **12,118 aligned samples** (`(o_t, a_t, o_{t+1})` with no gaps), 46-D observation, 7-D expert action
* split **by episode** - 80 train / 10 validation / 10 test episodes (9,570 / 1,280 / 1,172 steps);
  never by time step, so consecutive frames cannot leak across the split
* every step recorded: observation, expert action, applied action, TCP, object pose, pad forces,
  opening, contact force, env phase, expert phase, seed, episode id
* phase coverage: approach 1,600, grasp 2,478, lift 1,317, transport 1,900, lower 1,079, release 300,
  hold 3,362 steps
* action ranges measured: dim0 [-0.94, 1.0], dim1 [-1.0, 0.016], dim2 [-1.0, 1.0], dims 3-5 exactly
  0, gripper {-1, +1} - i.e. the expert uses a **large negative a[1]** (world -y is the direction
  from the park pose towards the goal axis), exactly the direction the M2.6 PPO runs never found

Artifacts: `results/z1_m27/dataset/` (`expert_dataset.npz`, `expert_trace.csv`, `episodes.csv`,
`quality_report.json`).

---

## 3. Behaviour cloning, evaluated in CLOSED LOOP (not just loss)

`scripts/z1_m27_pipeline.py bc`: 46 -> 256 -> 256 -> 7 Tanh MLP, MSE, 60 epochs.

| Metric | Value |
|---|---|
| validation RMSE / MAE (single step) | 0.086 / 0.032 |
| closed loop, 8 fresh pose-DR episodes | **0/8 successes** |
| stages reached | approach 8, grasp 8, lift 7, transport 7, alignment 7, lowering 5, release 8, settle 3 |

So BC fits the expert well one step at a time and still fails closed loop: it reaches the goal region
but **opens the jaws before the object is supported** (release 8/8 while lowering only 5/8) - the
textbook distribution shift, and exactly what the previous round's BC also suffered from. The failure
is not loss, normalisation or observation mismatch (all three were checked: the student sees the same
46-D observation the expert's phases are derived from, the action ranges are identical, and the
dataset is time-aligned).

---

## 4. DAgger (3 rounds, cumulative aggregation)

`scripts/z1_m27_pipeline.py dagger`: the student drives, the expert labels the state it reached, the
labelled state is added, the student is retrained. Takeover 0.60 -> 0.35 -> 0.15, 12 student episodes
per round. Unrecoverable states (object lost after a grasp, not on the pad) are **flag-and-skip**,
never given a fabricated label.

| Round | Takeover | Student success while collecting | Labels added | Dataset total | Val RMSE | **Closed loop after round** |
|---|---|---|---|---|---|---|
| 1 | 0.60 | 0.75 | 1,496 | 13,614 | 0.113 | **1/8** |
| 2 | 0.35 | 0.42 | 1,237 | 13,355 -> 14,387 | 0.104 | 1/8 |
| 3 | 0.15 | 0.17 | 1,032 | 14,387 | **0.088** | **8/8** |

Note the mechanism: as the takeover drops, the student's own success rate in collection falls (0.75 ->
0.17) while the labels it collects move closer to its own failure states - and after round 3 the
policy closes the loop on 8/8 unseen seeds. This is DAgger doing what BC cannot.

---

## 5. Formal evaluation (N = 30, original reset, frozen predicate)

`scripts/z1_m27_pipeline.py eval`, seeds 91000-91029, deterministic, no expert in the loop.

| Policy | Condition | Success | Wilson 95 % | approach | grasp | lift | transport | alignment | lowering | release | settle | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DAgger r3 student | nominal | **30/30 (100 %)** | [88.6, 100] | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 182 |
| DAgger r3 student | **pose DR** | **23/30 (76.7 %)** | [59.1, 88.2] | 30 | 30 | 30 | 30 | 30 | 26 | 30 | 25 | 112 |
| PPO fine-tuned | nominal | **0/30** | [0, 11.4] | 30 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 18 |
| PPO fine-tuned | pose DR | **0/30** | [0, 11.4] | 30 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 17 |

The 7 pose-DR failures are all `object_knocked_off_pedestal` (lowering 26/30, settle 25/30): the
student releases a fraction early and the object tips off the 50 x 50 mm pad in the worst randomised
geometries.

**Target was >= 24/30 under pose DR; the result is 23/30** - one episode short. It is reported as
such, not rounded up.

### PPO fine-tuning: required, run, and it failed

`scripts/z1_m27_pipeline.py ppo`: actor initialised from the DAgger student (6 tensors copied:
policy_net 0/2 and action_net), critic re-initialised, 20,000 env steps, n_steps 256, lr 1e-4,
ent_coef 0.001, expert fully off. Closed loop before PPO: 8/8. **After 78 updates: 0/30 in both
conditions**, and the episodes end in 17-18 steps because the policy now keeps the jaws OPEN from the
first step (measured: grasp 0/30, release "achieved" 30/30 only because open jaws satisfy the
`released` flag). The measured cause is the same saturation pathology as M2.6F: a freshly built
DiagGaussian has log_std = 0 (std = 1.0), so the very first updates explore the gripper dimension with
+-1-sigma noise around the learned closed command and there is no behaviour-preserving constraint; the
learned timing is destroyed before any reward signal can protect it. A correct fix is not "more steps":
it is either (a) initialising the action standard deviation from the DAgger residuals per dimension,
or (b) a KL/BC anchor on the student's own actions during the first updates. Neither was in this
round's budget, and the PPO checkpoint is kept as a failed artifact.

---

## 6. Answers to the report questions

**Did BC really learn the expert behaviour?** It learned the expert's *actions* (val MAE 0.032) but not
its closed-loop behaviour: 0/8 - it opens the jaws before support. BC is the correct starting point and
the wrong finishing point.

**Did DAgger fix the state-distribution mismatch?** Yes, measurably: 0/8 -> 1/8 -> 1/8 -> **8/8** closed
loop over three rounds, with the cumulative dataset growing to 14,387 labelled states taken from the
student's own visit distribution.

**Did PPO complete the task without the expert?** No. PPO was run from the student with the expert
fully off and it regressed 8/8 -> 0/30 within 78 updates. The delivered policy is the DAgger student,
which contains no expert at execution time either (it is a 46->256->256->7 network).

**What is the full-task success rate?** DAgger student: **30/30 (100 %) nominal, 23/30 (76.7 %) pose-DR**.
PPO fine-tuned: 0/30. Expert (reference, not a learned policy): 30/30 both conditions.

**Is there a presentable success video?** Yes - `results/z1_m27/videos/student_success_seed91000.mp4` and
`..._seed91001.mp4`: 182 frames at 25 fps, recorded continuously from the original reset by the learned
student alone, with the frozen predicate satisfied at the end (no expert action, no splicing).

---

## 7. Budget and artifacts

| Stage | Cost |
|---|---|
| expert verification (60 episodes) | 60 episodes |
| dataset (100 episodes) | 12,118 steps |
| BC (60 epochs) | 0 env steps |
| DAgger (3 rounds x 12 student episodes + retraining) | ~4,000 steps |
| PPO fine-tuning | 20,000 steps |
| formal evaluation | 120 episodes |

Artifacts: `results/z1_m27/dataset/` (npz, trace CSV, episode CSV, quality report),
`results/z1_m27/bc/` (student_bc.pt, train_log.csv, summary.json),
`results/z1_m27/dagger/round0{1,2,3}/` (student + per-round summary + episode/train CSVs),
`results/z1_m27/ppo/` (failed fine-tune + closed-loop-before/after),
`results/z1_m27/eval/` (per-episode CSV + summary JSON),
`results/z1_m27/videos/` (continuous success videos), `results/z1_expert/expert_check.json`.

Code: `scripts/z1_expert.py`, `scripts/z1_expert_check.py`, `scripts/z1_m27_pipeline.py`,
`scripts/z1_m27_video.py`.

Nothing in the physics, the 42-D observation block, the 7-D action mapping, the success predicate, the
expert's own verified controller or any earlier checkpoint was changed.
