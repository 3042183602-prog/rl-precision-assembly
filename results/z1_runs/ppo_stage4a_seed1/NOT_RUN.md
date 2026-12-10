# Stage 4a seed 1 NOT RUN

Seed 1 had no valid stage-3 checkpoint (original 0/8).  The requested retry from stage 2 with
the original stage-3 config was run for 50,176 new env steps and still only reached 1/8, so it
was not accepted as a warm start.  Two valid seeds (0 and 2) were carried forward.

See results/z1_runs/ppo_curriculum_seed1_retry_stage3/ and docs/M2_6_STAGE4B_DOWN_RELEASE.md.
