# Z1 PPO comparison table (deterministic, nominal reset)

N = 30 episodes per stage per policy; success interval is a Wilson 95% interval.
Trained PPO uses the stage-k checkpoint on stage k; checkpoint selection is held-out.

| Policy | Stage 1 reach+grasp | Stage 2 grasp+lift | Stage 3 lift+transport | Stage 4 full pick-place |
|---|---|---|---|---|
| random | 0.0% [0.0, 11.4] (ret -4.3, 253 steps) | 0.0% [0.0, 11.4] (ret -5.5, 327 steps) | 0.0% [0.0, 11.4] (ret -5.6, 333 steps) | 0.0% [0.0, 11.4] (ret -7.6, 446 steps) |
| standstill | 0.0% [0.0, 11.4] (ret 0.0, 300 steps) | 0.0% [0.0, 11.4] (ret 0.0, 400 steps) | 0.0% [0.0, 11.4] (ret 0.0, 500 steps) | 0.0% [0.0, 11.4] (ret 0.0, 600 steps) |
| scripted | 100.0% [88.6, 100.0] (ret 47.2, 69 steps) | 100.0% [88.6, 100.0] (ret 63.4, 71 steps) | 100.0% [88.6, 100.0] (ret 67.7, 87 steps) | 100.0% [88.6, 100.0] (ret 84.2, 127 steps) |
| ppo | 100.0% [88.6, 100.0] (ret 62.7, 25 steps) | 100.0% [88.6, 100.0] (ret 63.4, 26 steps) | 100.0% [88.6, 100.0] (ret 68.0, 57 steps) | 0.0% [0.0, 11.4] (ret 71.9, 600 steps) |

Headline: see the Stage 4 column.  Random and stand-still are the honest baselines;
the scripted expert is the existing non-learned reference.
