# M2.7C - contact-force and premature-release repair (PPO3)

Status: **the deterministic (nominal) failure is FIXED and the nominal baseline is 30/30 again. Pose-DR
did NOT improve: on the untouched final set (93000-93029) PPO3 scores 22/30 while the DAgger student
scores 25/30, and the paired difference is not significant (McNemar exact p = 0.55). The remaining
failures are still premature releases. Reported as measured.**

Branch `m2.7-expert-guided-ppo`. Nothing was retrained from scratch, no reward was redesigned, the
observation and action spaces are untouched, and no earlier checkpoint or result was modified.

---

## 1. What the nominal failure actually was (measured before fixing)

Trace of the PPO2 deterministic episode (seed 91000), `scripts/_dbg_nominal.py`:

| step | object z - rest | goal xy | opening | pad forces | on pad | a[6] | contact force |
|---|---|---|---|---|---|---|---|
| 84 | +63.7 mm | 21.0 mm | 20.1 mm | 3.0 / 3.0 N | false | -0.97 | 0.22 N |
| 86 | +43.6 mm | 19.2 mm | 20.3 mm | 1.9 / 2.1 N | false | **-0.70** | 0.31 N |
| 87 | +28.3 mm | 17.4 mm | **24.6 mm** | **0.0 / 0.0 N** | false | **-0.01** | 0.00 N |
| 88 | **-0.5 mm** | 15.6 mm | **39.3 mm** | 0.0 / 0.0 N | **true** | **+0.67** | **80.30 N** |

So the "contact-force" failure was not a pressing problem at all: the policy **opened the jaws 28 mm
above the pad**, the object free-fell the last 28 mm and the impact tripped the 40 N limit. It is the
same premature-release defect that causes the pose-DR failures, showing up in the nominal condition as
a force violation. That is why both defects were attacked with one mechanism.

## 2. M2.7C implementation (exactly the framework that was agreed)

`scripts/z1_m27_pipeline.py ppo3`:

| Element | Implementation |
|---|---|
| init | the PPO2 best checkpoint (`ppo2_best.zip`), then its own best chunk for the second round |
| global KL anchor | **PPO2 itself** over 2,000 dataset states (reference mean = PPO2's mean action, std = exp(log_std)), `kl_coef = 2.0` in every update |
| expert correction | labels collected **only** on contact / release states where the policy's gripper command disagrees with the expert; 31 states in round 1, 132 in round 2 |
| local BC auxiliary loss | MSE between the policy mean and the expert action on those states, added to the same PPO loss (`PPOSeq.set_bc_bank`), `bc_coef = 3.0 / 4.0` |
| unchanged | PPO objective, 7-D action space, 46-D observation, reward, physics, success predicate |
| per-chunk check | after **every** 2,048-step chunk: the deterministic nominal episode AND a 16-episode pose-DR evaluation; best chunk kept, PPO2 kept as the fallback |

Two rounds were run (8 chunks each, n_steps 256, lr 2e-5). Round 1 best = chunk 5 (nominal restored,
7/8 on its selection set); round 2 started from it, widened the disagreement threshold to 0.10 and
collected 132 correction states, best = chunk 1 with **16/16** on the selection set 92500-92515.

## 3. Final evaluation on the UNTOUCHED set 93000-93029

Selection used seeds 92500-92515 only; 93000-93029 was evaluated **once**, after the run.

| Policy | Condition | Success | Wilson 95 % | lowering | release | settle | steps | failures |
|---|---|---|---|---|---|---|---|---|
| **PPO3** | nominal | **30/30** | [88.6, 100] | 30 | 30 | 30 | 141 | none |
| PPO3 | pose DR | **22/30** | [58.0, 83.7] | 30 | 30 | 27 | 119 | 7 knocked off, 1 excess force |
| DAgger student (frozen) | nominal | **30/30** | [88.6, 100] | 30 | 30 | 30 | 182 | none |
| DAgger student (frozen) | pose DR | **25/30** | [69.9, 90.6] | 29 | 30 | 27 | 114 | 4 knocked off, 1 excess force |

Paired comparison over the 30 identical seeds (McNemar exact): student-only successes 4, PPO3-only 7,
**p = 0.549** - the difference is not statistically significant.

History sets kept as required: PPO2 27/30 on 92000-92029 and 23/30 on 91000-91029; student 24/30 and
23/30 on the same sets - none of those runs were re-used or overwritten.

## 4. Acceptance against M2.7C

| Criterion | Result |
|---|---|
| Nominal deterministic baseline must succeed | **PASS** - PPO3 30/30 (it was 0/30 in M2.7B) |
| Pose-DR >= 24/30 on the new independent set 93000 | **FAIL for PPO3 (22/30)**; **PASS for the DAgger student (25/30)** |
| 30 fresh independent seeds (93000) | PASS - evaluated exactly once |
| Expert intervention 0 | PASS - both policies run with no expert in the loop |
| No contact-force exceedance | **PARTIAL** - nominal clean (30/30); pose-DR still has 1/30 in both policies |
| No premature release | **FAIL** - 7/30 (PPO3) and 4/30 (student) still end `object_knocked_off_pedestal` |
| Success video retained | PASS - `results/z1_m27/videos/ppo3_nominal_success_seed91000.mp4` and `ppo3_pose_dr_success_seed93000.mp4` (141 and 97 frames, 25 fps, continuous from the reset, expert off) |

**The round is not a clean pass.** What it does establish:

* the deterministic regression is gone, and the mechanism is understood (premature release, not
  excessive pressing);
* the local-correction framework (PPO2 as KL anchor + expert labels only on contact/release +
  BC auxiliary loss + per-chunk full-task checks) is stable: it never degraded the policy to 0/30 and
  it fixed the nominal case without touching grasp or transport (lowering 30/30, release 30/30,
  approach/grasp/lift/transport 30/30 in both conditions);
* on the untouched set, **PPO does not yet beat the DAgger student**; the earlier 27/30 was a
  single-set result that did not replicate.

## 5. What the remaining failures are, and why this mechanism did not fix them

All remaining failures are premature releases in the worst randomised geometries (the carried object
drifts a few millimetres and the policy opens while it is still unsupported). Two measured reasons the
current fix is not enough:

1. **the correction bank is tiny and reactive** - 132 states, all taken from episodes the current policy
   was already failing; the KL anchor (coef 2.0) then pulls the policy back towards PPO2 between
   chunks, so the correction only survives as a local bias in a few states;
2. **the observation does not contain the quantity the decision needs at that instant**: the phase
   one-hot tells the policy it is in "release", but nothing tells it "the object is 28 mm above the
   support and unsupported". The reward already pays contact-hold, and the expert labels encode it, but
   the policy must infer it from obj_z and on-pad contact flags that are only implicit.

That points at the next mechanism change, in the same spirit as this round (small, measured): a
**support-contact gate on the release payment** (already partly present) plus an **explicit
support-distance feature** carried in the phase block, or a **release-hold action clamp** (do not allow
the commanded jaw opening to increase while the object is more than 10 mm above the rest height and not
in contact). Both keep the action space and physics untouched; the second is the one I would try first
because the failure is a 28 mm early opening, which a clamp addresses directly.

Artifacts: `results/z1_m27/ppo3/` (chunks, best, history.csv, train CSVs with `train/kl_ref` and
`train/bc_aux`, summary), `results/z1_m27/eval/` (per-episode CSV + summary for the 93000 set),
`results/z1_m27/videos/` (PPO3 nominal + pose-DR successes), `scripts/z1_m27_pipeline.py` (`ppo3`,
`collect_corrections`), `scripts/z1_ppo_seq.py` (`set_bc_bank` and the auxiliary-loss term).
