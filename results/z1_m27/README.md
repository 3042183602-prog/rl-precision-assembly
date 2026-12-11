# M2.7 success videos - learned pick-and-place policies (Z1 humanoid, MuJoCo)

These clips are **one continuous episode each**, recorded from the ORIGINAL environment reset and played
back at 25 fps (640x480, h264/yuv420p). No expert controller acts in the loop, nothing is spliced, and
the frozen stage-4 success predicate is satisfied at the end of every clip that is labelled SUCCESS.

| File | Policy | Success (measured, frozen predicate) |
|---|---|---|
| `ppo2_best_success_seed92000.mp4` | PPO fine-tuned from the DAgger student (actor copied, exploration std from measured residuals, KL behaviour anchor) | 27/30 pose-DR (seeds 92000-92029), 103 frames |
| `ppo2_best_success_seed92001.mp4` | same policy | 106 frames |
| `ppo2_best_success_seed92002.mp4` | same policy | 122 frames |
| `ppo2_best_success_seed92003.mp4` | same policy | 130 frames |
| `student_success_seed91000.mp4` | DAgger student (behaviour cloning + 3 DAgger rounds on a verified expert) | 30/30 nominal, 23-24/30 pose-DR; 182 frames |
| `student_success_seed91001.mp4` | same policy | 182 frames |

## What the learned policy does in each clip

1. approach the cylinder on the pedestal, 2. close both fingers onto it (real contact, no weld/mocap),
3. lift clear, 4. transport to the goal pad, 5. align in XY, 6. lower until the object rests on the pad,
7. open the jaws, 8. leave the object standing still. The last step of every clip is the environment's
own success flag, not a scripted marker.

## Honest caveats

* The DAgger student still fails 6-7 of 30 randomised geometries (all of them premature releases in the
  lowering phase), and the PPO fine-tuned policy fails its single deterministic (DR-off) rollout while
  scoring better under randomisation. Both numbers are in `docs/M2_7B_POSE_DR_AND_PPO_FT.md` on the
  `m2.7-expert-guided-ppo` branch.
* These clips are a sample of the successful episodes, not a cherry-picked substitution for the
  statistics: the full per-episode CSV for 60 independent seeds is on the same branch under
  `results/z1_m27/eval/`.

Full reports: `docs/M2_7_EXPERT_GUIDED_PPO.md` and `docs/M2_7B_POSE_DR_AND_PPO_FT.md` (branch
`m2.7-expert-guided-ppo`).
