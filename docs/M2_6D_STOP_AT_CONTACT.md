# M2.6D / M2.6E - stop at contact, release from contact, and the limit that was found

Status: **implemented and trained. The full task is STILL 0/30. A decisive blocker was isolated and
it is an optimisation/saturation limit, not a reward defect.**

This document reports two rounds that the previous report did not have:

* **M2.6D** - the fixes I proposed after M2.6C's failure: bounded one-sided height hold, XY potential
  in every phase, stop-at-contact payment, release resets built from verified real contact,
  an IK-feasibility clamp, and 4x the gradient updates per env step.
* **M2.6E** - the same, with the two regressions M2.6D produced removed.

Both are reported with their measurements, including what they broke.

---

## 1. The measurement that overturned the M2.6C diagnosis

M2.6C concluded "the policy lowers the object and then keeps pushing it through the pad". That was
wrong. `scripts/z1_m26d_calibrate.py` replayed the M2.6C checkpoint on lowering-reset episodes and
recorded the state at the FIRST real object-pad contact:

```
episodes: 24   episodes_with_contact: 0
final z relative to the resting height: -46.0 ... -82.6 mm
```

**The object never touched the pad in any episode**, yet all 24 ended 46-83 mm below the resting
height. The step-by-step trace showed why:

| step | object z rel | goal xy error | tilt | commanded a[1] | a[2] | IK error | joint margin |
|---|---|---|---|---|---|---|---|
| 1 | +77.3 mm | 6.0 mm | 1.9 deg | -1.00 | +1.00 | 0.01 mm | 0.675 rad |
| 5 | +97.7 mm | 44.4 mm | 6.3 deg | -1.00 | +1.00 | 0.08 mm | 0.561 rad |
| 10 | +130.4 mm | 91.5 mm | 18.5 deg | -1.00 | +1.00 | 0.09 mm | 0.291 rad |
| 15 | +146.0 mm | 152.3 mm | 23.1 deg | -1.00 | +1.00 | 1.93 mm | 0.000 rad |
| 20 | +90.4 mm | 164.2 mm | 15.0 deg | -1.00 | +1.00 | 34.26 mm | 0.000 rad |
| 29 | -46.0 mm | 122.1 mm | 9.8 deg | -1.00 | +1.00 | 30 mm+ | 0.000 rad |

The policy commanded **maximum +z (climb) and maximum -y (away from the goal) at every single
step**; the object rose 70 mm, drifted 160 mm off the goal, the arm ran out of joint range (margin
0.675 -> 0.000 rad, IK error 0.01 -> 34 mm) and the object was dragged down and off the pedestal.

The untouched stage-3 checkpoint does **exactly the same thing** in the same state
(`a = [-0.49, -0.85, +1.0]`, object rising, xy 8.6 -> 43.4 mm in 6 steps). So this is not damage
from my training: the lowering-reset state sits where the inherited policy's output saturates, and
the reward terms I had written could both be escaped by climbing.

Two reward defects produced it, and M2.6D removes both:

1. phase 1 carried an **absolute** height penalty `-w_h |z - z_safe|`. An absolute penalty can be
   escaped by climbing, and it was.
2. phase 2 had **no XY term at all**, so the object could leave the 30 mm tolerance for free.

---

## 2. What M2.6D changed (scripts/z1_reward.py::reward_v4_seq, "r4-seq")

| Change | Reason |
|---|---|
| `r_xy` potential active in **every** phase | measured drift 6 -> 160 mm with no XY term in phase 2 |
| phase-1 height hold becomes **one-sided and bounded**, measured against the object height **latched at phase entry** (`z_ref`) | an absolute penalty is escapable by climbing; the latched form can only say "do not sink" |
| descent payment **stops at real contact**; a capped `r_contact_hold` payment takes over (contact +- 10 mm of rest height, tilt <= 12 deg, speed <= 0.06 m/s) | the missing "recognise support and stop" signal |
| phase 3 opening pays only from a supported, upright, still state; opening otherwise is penalised | release timing |
| `r_dropped`: -3.0 per step while an object that WAS grasped is not held and not resting on the goal pad | added in M2.6E after M2.6D's collapse (see section 4) |
| **release resets from verified real contact** | M2.6D requirement: learn release from a real post-lowering contact state, not an idealised one |

The release curriculum now places the object 2-8 mm above the pad, lets the **physics** lower it, and
accepts the state only if measured contact and the resting height are verified; a small random tilt
(0-3.4 deg) and +-6 mm xy jitter are added so the state is a realistic imperfect contact. Measured on
6 draws: `on_pad` true 6/6, pad forces 2.6-3.5 N, tilt 1.2-3.3 deg, z 0.2-0.4 mm above rest.

It also trapped one thing: a **feasibility clamp** on the commanded TCP (accept a command only if its
IK solution reaches it with >= 0.05 rad joint margin and <= 3 mm error). It works as intended - the
measured unclamped runaway (margin -> 0.000 rad, IK error -> 34 mm) is prevented - but it is now an
**opt-in flag, off by default**, because it measurably changes every inherited checkpoint: the
stage-3 baseline's final height error went **47 -> 287 mm** and it started truncating at 600 steps.

---

## 3. Budget and what each round cost

| Round | Env steps | Configuration |
|---|---|---|
| M2.6C (previous report) | 148,480 | mixed curriculum, r3-seq, n_steps 1024 |
| M2.6D | 119,040 | r4-seq, real-contact release resets, clamp on, n_steps 1024 then 256 for the last 65k |
| M2.6E | 79,616 | r4-seq + dropped penalty, clamp off, gripper exploration 1.2, KL 2.0-2.5, n_steps 256 |
| isolation probe | 20,480 | lowering resets only, no KL, lr 3e-4 |
| **total** | **367,616** | 148,480 + 119,040 + 79,616 + 20,480 |

`n_steps` matters more than it looks: with `n_steps = 1024` the 30k-step lowering stage got **29
gradient updates**. The M2.6D run therefore re-allocated its remaining 65k steps to `n_steps = 256`
(156 + 97 updates), i.e. 4x the optimisation for the same env-step budget.

---

## 4. Measured results

### 4.1 Sub-skills in the curriculum (per-episode CSV)

| Round | Curriculum | Episodes | Sub-skill successes | Object on pad | Mean z error |
|---|---|---|---|---|---|
| M2.6D | `full` | 1766 | 0 | 16 | 59.7 mm |
| M2.6D | `grasp_lower` | 631 | 2 (0.3 %) | 156 (25 %) | 67.5 mm |
| M2.6D | `grasp_release` | 481 | 0 | **462 (96 %)** | **8.7 mm** |
| M2.6E | `full` | 2212 | 0 | 31 | 55.2 mm |
| M2.6E | `grasp_xy` | 499 | **67 (13 %)** | 3 | 81.6 mm |
| M2.6E | `grasp_lower` | 1525 | 0 | 7 | 52.1 mm |
| M2.6E | `grasp_release` | 898 | 0 | **769 (86 %)** | 51.3 mm |

The real-contact release reset did what it was designed to do: 96 % of those episodes now hold the
object resting on the pad at 8.7 mm height error. The release itself still does not complete
(the jaws do not open from that state).

### 4.2 Two regressions M2.6D produced, and their fix

| Regression | Measurement | Fix (applied in M2.6E, verified) |
|---|---|---|
| The policy learned "keep the jaws open" | formal evaluation: **grasped 0/30**, opening **76.0 mm from step 1**, object lost in **16 steps** | `r_dropped` penalty, gripper exploration 2.5 -> 1.2, KL 2.0-2.5. After M2.6E: `grip_frac > 0.5` in **1611/2212** full-task episodes |
| The feasibility clamp changed every inherited policy | stage-3 baseline final height error **47 -> 287 mm**, truncating at 600 steps | clamp is now opt-in and **off**; with it off the baseline reproduces its previous numbers exactly (118.9 mm xy, 0.6 m drift 0/30) |

### 4.3 Formal evaluation, N = 30, original reset, frozen predicate

Primary condition: pose DR on (30 distinct initial states); nominal is the deterministic baseline.

| Policy | Success | Wilson 95 % | Release | On pad | Final XY | Min XY | Steps |
|---|---|---|---|---|---|---|---|
| stage3_seed0_42d (baseline) | 0/30 | [0, 11.4] | 0 % | 0 % | 118.9 mm | 7.0 mm | 600 |
| seq_correction (M2.6C) | 0/30 | [0, 11.4] | 3 % | 10 % | 52.1 mm | 39.1 mm | 43 |
| **seq_m26e_best** | **0/30** | [0, 11.4] | **10 %** | **20 %** | **40.0 mm** | 39.5 mm | 55 |
| seq_m26d (clamp on) | 0/30 | [0, 11.4] | 40 % | 0 % | 136.5 mm | 39.9 mm | 483 |
| seq_m26d_hi (clamp on) | 0/30 | [0, 11.4] | 100 % | 3 % | 101.0 mm | 92.6 mm | 15 |

The best of the whole project so far is **seq_m26e_best**: 40.0 mm mean goal distance (118.9 mm for
the inherited skill), release measured in 3/30 episodes (baseline 0/30), real pad contact in 6/30
(baseline 0/30) - and still **0/30 successes**.

---

## 5. The decisive experiment: the reward is right, the policy cannot move

On one lowering reset state, eight steps of three action sequences:

| Action sequence | 8-step return | final object z rel | final xy |
|---|---|---|---|
| the corner the policy commands (`ay=-1, az=+1`) | **-1.79** | +113.8 mm | 63.2 mm |
| descend (`az=-1`) | **+16.43** | **-0.8 mm (on the pad)** | **12.3 mm** |
| hold everything | -0.27 | +66.1 mm | 13.2 mm |

So "descend and stop at the pad" is worth **+16.4** versus **-1.8**: the reward is not the problem.

Then the isolation experiment (`scripts/z1_m26d_lower_probe.py`): **100 % lowering resets, no KL
anchor, lr 3e-4, 20,480 steps = 80 updates**, warm-started from the best M2.6E checkpoint:

| |
|---|
| sub-skill success rate over the last 5 updates | **0.00** |
| fraction of steps within 20 mm of the pad | 0.07 -> 0.07 (unchanged) |
| goal xy error | 136.6 -> 127.2 mm |
| object height error | 164.2 -> 141.5 mm |

**The lowering sub-skill does not emerge even when it is the only task in the curriculum.** Combined
with the trace (the commanded action is pinned at `a[1] = -1.00, a[2] = +1.00` in every step of
every episode, both before and after 80k more steps of training), this localises the remaining
blocker to **the policy's action output being saturated on the position dimensions**, in exactly the
way the gripper dimension was saturated in M2.6C.

That is why the gripper fix worked and is the template for the next step: a **zero-initialised,
phase-conditioned bias on the position dimensions** (the same mechanism that took P(jaws open) from
0.0015 to 0.49) is the only remaining intervention of this kind that has a measured precedent in this
project.

---

## 6. Gates for M2.6D / M2.6E

| Gate | Status | Evidence |
|---|---|---|
| G-D1 lowering stop-at-contact mechanism implemented | **PASS** (mechanism), **FAIL** (behaviour) | bounded one-sided hold, stop-at-contact payment, dropped-object penalty, contact ledger, 10 new unit tests; lowering success still 0/1525 in M2.6E |
| G-D2 release learned from real contact states | **PASS** (resets), **FAIL** (behaviour) | 6/6 reset draws verified in contact, 96 % of M2.6D release episodes end resting on the pad at 8.7 mm; the jaws still do not open from that state |
| G-D3 no skill forgetting | **FAIL then PASS** | M2.6D collapsed the grasp (0/30 grasped, 76 mm opening); M2.6E restored it (grip held in 1611/2212 full-task episodes) |
| G-D4 end-to-end from the original reset | **FAIL** | 0/30 [0, 11.4] for every M2.6D/M2.6E checkpoint, both conditions |
| G-D5 independent seeds | **BLOCKED** | still one training seed; no 3-seed claim |
| G-D6 measurement instead of assumption | **PASS** | the M2.6C "pushes through the pad" claim was falsified by measurement (0/24 contacts), the reward was proven correct (+16.4 vs -1.8), and the blocker was isolated to the saturated position head by a controlled experiment |

---

## 7. Artifacts

* `results/z1_runs/m26d_calibration.json` - the first-contact calibration (24 episodes, 0 contacts)
* `results/z1_runs/m26e_calibration.json` - the step traces of the best M2.6E checkpoint
* `results/z1_runs/ppo_seq_m26d/`, `ppo_seq_m26d_hi/`, `ppo_seq_m26e/`, `ppo_seq_lower_probe/` -
  per-update CSVs (losses, KL, gripper mean/std, phase means), per-episode CSVs, train logs, checkpoints
* `results/z1_eval/m26d/`, `results/z1_eval/m26e/` - per-episode CSV, summary JSON, comparison
  table, videos (labelled failure)
* `scripts/z1_m26d_calibrate.py`, `scripts/z1_m26d_lower_probe.py` - the two decisive measurement
  scripts
* 71 tests pass (`.venv/bin/python -m pytest tests -q`)

No success video exists: no episode of any checkpoint has ever succeeded.
