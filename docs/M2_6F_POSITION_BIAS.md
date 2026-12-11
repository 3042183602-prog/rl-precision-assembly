# M2.6F - position action bias: implementation, P1 training, and the boundary it hit

Status: **implemented and trained. P1's gate was NOT met (0/30 lowering successes, gate >= 10 %),
so P2-P4 were not started. The capability boundary is stated in section 6 with its measurement.**

Branch `m2.6f-position-bias` from `d722c88` (M2.6D/E).  Everything below is a real run: no
offline replay, no scripted expert in the loop, no criterion change.

---

## 1. What was implemented (the one core change)

`scripts/z1_ppo_seq.py::PhaseGripperPolicy` now also carries a **phase-conditioned POSITION bias**:

```
delta_a_pos = B^T phi_phase ,   B in R^(4 x 3)   (phase_dim x |position_action_dims|)
```

* `B` is a single `nn.Parameter` of shape (4, 3), zero-initialised, registered in the optimiser
  (`add_param_group`), so PPO really trains it.
* The bias is added to the **mean of the DiagGaussian** inside
  `_distribution_from_latent()`, which is the single place all three paths use:
  `forward()` (rollout + sampling), `evaluate_actions()` (PPO loss: ratio, entropy, KL) and
  `get_distribution()` (statistics + the reference KL). There is no path where an action is sampled
  from one distribution and optimised under another.
* `set_position_exploration(std)` writes `log_std[0:3] = log(std) = log(1.5) = 0.4055` and touches
  nothing else (the gripper keeps its own exploration).
* `clip_position_mean` (opt-in, default OFF) keeps the position mean inside [-1, 1]; see section 4
  for the measurement that made it necessary.
* `PPOSeq.load_compatible()` loads any older checkpoint into the extended class, accepting only the
  new tensors (`phase_bias`, `position_bias`) as missing - they stay zero-initialised.

### Verification required by the task - all nine properties, as tests

`tests/test_z1_position_bias.py` (9 tests, all passing):

| # | Property | Result |
|---|---|---|
| 1 | zero position bias reproduces the inherited deterministic mean | exactly (max diff 0.0 on 200 real states; the gripper bias of the checkpoint is included in the reference) |
| 2 | new parameters get a non-zero gradient from a PPO-style loss | yes, and the gradient changes with the sampled action |
| 3 | different phases carry different biases | for every phase, mean(B) - mean(0) equals B[phase] on dims 0-2, other dims untouched |
| 4 | the log-probability is the one of the acting distribution | `get_distribution`, `forward` and `evaluate_actions` agree to 1e-5, and the same seed gives the same sample on both paths |
| 4b | three PPO-style updates keep a finite, positive ratio | yes |
| 5 | position exploration is sigma = 1.5 | `log_std[0:3] = 0.4054651` exactly; the sampling noise (mean removed) has std 1.5; dims 3-6 unchanged |
| 6 | exploration alone cannot escape a saturated mean; the bias can | with the mean at +4, P(a[2] < 0) < 0.01; with a learned bias at -0.4, > 0.35 |
| 7 | gripper conditioning still works, save/load keeps both biases | gripper bias shifts dim 6 by exactly +3.0 in phase 3; reload reproduces predictions |
| 8 | clipping the mean repairs the measured gradient-sign inversion | unclipped: the negative-advantage gradient on the executed +1 corner is NEGATIVE (pushes the mean up); clipped: it is >= 0 |

---

## 2. P1 training (real, 25,000 env steps) and its diagnostics

```
ppo_seq_m26f_p1   25,000 steps, 100 % grasp_lower resets, n_steps 256 (97 updates),
                  lr 3e-4, sigma_pos 1.5, sigma_grip 1.2, KL 0, r4-seq, warm start M2.6E best
```

Per-update action diagnostics (the ten quantities the task asked for; full table in
`results/z1_runs/ppo_seq_m26f_p1/train_updates.csv`):

| step | mean a[1] | mean a[2] | a[2] saturated frac | pos bias (phase 2, dim z) | sigma_pos | goal xy | z error |
|---|---|---|---|---|---|---|---|
| 153,856 | -1.79 | +2.15 | 0.79 | +0.0004 | 1.50 | 135 mm | 169 mm |
| 163,072 | -2.30 | +2.93 | 0.91 | +0.0059 | 1.49 | 132 mm | 142 mm |
| 172,288 | -2.93 | +3.54 | 0.97 | +0.0144 | 1.48 | 136 mm | 134 mm |
| 178,432 | -2.96 | +3.56 | 0.96 | +0.0107 | 1.47 | 132 mm | 140 mm |

**The bias was trained, but in the wrong direction**: it increased the +z command while the
saturation fraction rose to 0.97. That is a diagnosable defect, not "not enough steps":

* with the inherited mean at a[2] ~ +2.1 and sigma = 1.5, **every sampled a[2] clips to +1** in the
  environment, so the executed action is the same corner regardless of the sample;
* PPO's mean gradient is `A * (a - mu) / sigma^2`. For the executed corner (+1) below the mean
  (+2.1) and a negative advantage, `(a - mu) < 0` and `A < 0`, so the gradient **increases** mu.
  Measured outcome: mu_a2 +2.1 -> +3.8, saturation 0.79 -> 0.98 (test 8 pins this down).

### The one targeted repair (14,848 steps, within the declared 15,000)

Two changes, each with its measured cause, nothing else touched:

1. **clip the position mean into [-1, 1]** (`--clip-position-mean`): the samples then keep both sign
   directions, which removes the gradient-sign inversion (verified in test 8). Measured effect: the
   saturated fraction fell from **0.97 to 0.59**, i.e. 41 % of executed position actions are now
   inside the box instead of pinned at the corner.
2. **scope `r_invalid_descent` to the full task only**: in a lowering curriculum the object starts
   *inside* the tolerance, so that penalty is only ever paid after the policy has already drifted out -
   and then it pays for NOT descending. Measured in the states the policy visits: descending while
   out of tolerance cost -0.5/step, so the reward preferred climbing.

---

## 3. P1 gate result: FAIL

30 independent reset seeds (31000-31029), fixed curriculum criterion, pose DR on:

| Checkpoint | Lowering successes | Wilson 95 % | Real pad contact | Final z (rel. rest) | Goal xy |
|---|---|---|---|---|---|
| M2.6E best (P1 baseline) | **0/30** | [0.0, 11.4] | 0 % | -51.0 mm | 173 mm |
| P1 after 25,000 steps | **0/30** | [0.0, 11.4] | 0 % | -51.4 mm | 183 mm |
| P1 + repair (39,848 steps) | **0/30** | [0.0, 11.4] | 0 % | -51.5 mm | 137 mm |

Episode-level measurements from the repair run (366 episodes): real pad contact in **1/366**,
"stopped after contact" in **1/366**, mean final height -51.5 mm, grip held for 98 % of the steps.
The object is held, it is carried away from the goal, and it never settles onto the pad.

Gate = 10 % (3/30). Result 0/30. **P2, P3 and P4 were therefore not started**, exactly as the
round's stopping rule requires.

---

## 4. Why the position bias did not fix it - the boundary

The bias mechanism itself works (tests 1-8): it is trained, phase-conditioned, in the mean, and it
repairs the gradient-sign inversion. What it did **not** do is produce a descending policy, and the
measurements say why, in an order that rules out the cheaper explanations:

1. **Not a reward defect any more.** On the lowering reset state, the corner action the policy
   executes returns -1.79 over 8 steps while a descending sequence returns **+16.43** and ends on the
   pad (-0.8 mm height, 12.3 mm xy). The reward prefers descending.
2. **Not exploration.** sigma_pos = 1.5 is real (test 5) and the executed actions now vary
   (saturation 0.59, not 0.97). The needed direction is in the distribution (test 6).
3. **Not the probability distribution.** Log-probability, ratio and entropy all come from one
   DiagGaussian (tests 4, 4b), and the bias enters its mean.
4. **What is left is the optimisation/credit-assignment scale.** The signal that descending is better
   exists **only while the object is inside the 30 mm tolerance**, which in the measured traces lasts
   about 4-6 steps before the carried object drifts out (mean goal xy over the training window:
   101-124 mm). After that the reward is flat: no z progress payment outside the tolerance, no
   invalid-descent penalty (correctly scoped away), and every action is equally bad. 97 + 58 = 155
   PPO updates spread over such a short credit window moved the bias by ~0.01-0.03, while the
   inherited head sits 1.5-3 units outside the action box.
5. **The inherited head is 1.5-3 units outside the box on the position dims** (measured a[1] ~ -2.9,
   a[2] ~ +3.6). The bias must travel that distance before any executed action changes; with the
   measured per-update movement (~0.0002/update) that is two orders of magnitude more updates than
   the remaining budget allows. A zero-initialised *additive* head is the wrong shape for this
   particular gap.

---

## 5. Budget accounting

| Stage | Env steps | Cumulative in M2.6F |
|---|---|---|
| P1 (position bias, 100 % lowering) | 24,832 | 24,832 |
| P1 repair (clipping + reward scoping) | 14,848 | 39,680 |
| P2, P3, P4 | **not run** (P1 gate failed) | - |
| **used / allowed** | **39,680 / 100,000** | |

The remaining 60,320 steps were not spent, because the round's stopping rule triggers on the P1
gate, and spending them on the same mechanism would repeat a measured failure. The evidence for that
decision is in sections 2-4.

---

## 6. Direct answers to the report questions

**Did the position bias solve the action saturation?** Partially, and the honest answer is no for the
position dims: it *is* trained, it *is* phase-conditioned, and the clipping repair reduced executed
action saturation from 0.97 to 0.59 - but the position means are still pinned at the box corners
(a[1] ~ -1.0, a[2] ~ +1.0) after 155 updates, so the *policy's* position output is still saturated.

**Did PPO learn to lower the object?** No. 0/30 on the fixed criterion, 1/366 training episodes with
any pad contact, 1/366 that stopped after contact.

**Did PPO learn to release?** Not attempted: the release stage (P2) is gated on P1, which failed.

**Were the grasp and transport skills preserved?** Yes. Grip is held for 98 % of the steps in the
lowering curriculum, and the M2.6E gate measurements (grip in 1611/2212 full-task episodes) are
unaffected by this round. The M2.6E best checkpoint is untouched on disk and in git.

**Did the full task succeed?** No. The formal full-task evaluation of this round's checkpoints was
not run, because the round stops at the failed P1 gate; the last formal full-task result remains
**0/30 [0, 11.4]** (M2.6E best).

**What is the remaining bottleneck?** Credit assignment over a 4-6 step window combined with an
inherited position head that sits 1.5-3 units outside the action box. Concretely:

* the useful reward signal exists only while the object is inside the 30 mm XY tolerance;
* the carried object leaves that tolerance in ~5 steps, after which the reward is flat;
* the position head's marginals start far outside the box, so a zero-initialised additive bias needs
  ~1e4 updates to cross it, while 155 were affordable.

The two interventions that follow from *this* measurement (not from another round of tuning) are:
(i) make the lowering curriculum hold the object **inside tolerance** while teaching the descent -
e.g. reset with the object already at the resting height *plus* a random offset that is inside the
tolerance, and anneal the offset rather than sampling it, so the credit window is not spent on
recovering XY; and (ii) replace the additive zero-init head by a **re-initialised position head**
(the last layer for dims 0-2 only, orthogonally initialised, warm-started behaviour preserved by a
behaviour-cloning term on the stage-3 approach/transport states). Both are mechanism changes with a
stated cause; neither is "more steps".

---

## 7. Artifacts

* Code: `scripts/z1_ppo_seq.py` (position bias, `clip_position_mean`, `load_compatible`),
  `scripts/z1_train_seq.py` (P1-P4 schedules, action-level diagnostics, per-episode contact
  ledger), `scripts/z1_reward.py` (scoped `r_invalid_descent`),
  `scripts/z1_eval_subskill.py` (fixed-criterion sub-skill evaluation with Wilson intervals)
* Tests: `tests/test_z1_position_bias.py` (9), full suite **79 passing**
* Training: `results/z1_runs/ppo_seq_m26f_p1/`, `..._p1fix/` - per-update CSV (losses, KL,
  entropy, per-dim mean/sampled/saturation, bias values, sigma), per-episode CSV (contact steps,
  first-contact height, post-contact descent, stop flag, depth, speed), train logs, checkpoints
* Evaluation: `results/z1_eval/m26f/` - P1 baseline / P1 / P1-repair sub-skill summaries + CSVs
* No success video exists: no episode of any checkpoint has ever succeeded.
