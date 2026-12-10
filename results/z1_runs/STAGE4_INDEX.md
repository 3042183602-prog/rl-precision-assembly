# Stage-4 run index (M2.6 round, corrected)

| Run | Role | New env steps | Best 8-episode eval | Status |
|---|---|---|---|---|
| ppo_stage4a_seed0 | corrected 4a, measured 0.492 m carry height | 20,480 | **7/8** | passes seed threshold |
| ppo_stage4a_seed2 | corrected 4a, measured 0.273 m, hold-ready retry | 20,480 | 0/8 | G3 FAIL overall |
| ppo_stage4a_seed2_highgoal_mixed_failed | corrected 4a, measured 0.273 m, mixed reset | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_lowgoal_failed | old 50 mm low goal, final low-goal config | 20,480 | 0/8 | kept |
| ppo_stage4a_seed2_lowgoal_failed | old 50 mm low goal | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_r2z_failed | low goal, r2 absolute z + R1 contact farm | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_r1a_nocontact_failed | low goal, 3-D potential, no contact reward | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_r1a_noholdbonus_failed | low goal, hold bonus + 300-step cap | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_v3_failed | low goal, dwell + floor | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_v4_failed | low goal, hold-ready reset | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_v5_failed | low goal, strong 3-D potential | 20,480 | 0/8 | kept |
| ppo_stage4a_seed0_v6_failed | low goal, mixed reset | 20,480 | 0/8 | kept |
| ppo_stage4b_seed0 | 4b final, 30,720 new steps, warm start 4a seed0 | 30,720 | 0/30 end-to-end (0/8 held-out) | G6-G9 FAIL; see M2_6B |
| ppo_stage4b_seed2 | 4b | 0 | NOT RUN | one seed only (G10 BLOCKED) |
| ppo_curriculum_seed1_retry_stage3 | G1 seed-1 retry | 50,176 | 1/8 at stage 3 | rejected |

The two corrected final runs are ppo_stage4a_seed0 and ppo_stage4a_seed2.  The documented budget is
20,000; SB3 collects full 1,024-step rollouts, so actual new steps are 20,480.  See
docs/M2_6_STAGE4B_DOWN_RELEASE.md for the gate table, measured carry heights, the failed-variant
table and the diagnosis.


## Stage 4b update (M2.6b)

The 4b run in this round is ppo_stage4b_seed0: 30,720 new env steps, warm start the corrected
4a seed-0 best, original reset. Training executed (G5 PASS) but end-to-end success is 0/30
(Wilson [0.0, 11.4]) in nominal and pose-DR conditions. The policy lowers 226 mm and ends
upright (1.8 deg) but abandons the goal xy (115.8 mm), never touches the pad (0%) and never
opens the jaws (20.6 mm < 32 mm). G6-G9 FAIL, G10 BLOCKED (one seed). See
docs/M2_6B_STAGE4B_RESULT.md and results/z1_eval/stage4b/.

Kept 12k tuning pilots: ppo_stage4b_seed0_pilot12k, _pilot_holdready12k, _pilot_brake12k,
_pilot_precise12k, _pilot_lr1e5_12k, _pilot_xy12k, _pilot_release12k, _pilot_contact12k,
_pilot_potential12k. They are tuning evidence only, not final results.
