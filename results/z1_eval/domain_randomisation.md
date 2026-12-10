# Domain randomisation test

The environment already supports object-pose randomisation at reset (+-8 mm xy, +-0.4 rad yaw).
It does not expose mass randomisation; the mass test uses a reset-time wrapper that scales the
object body mass and inertia by U[0.8, 1.2].  Success is always the environment's own predicate.

| Stage | Condition | Success | Wilson 95% | Mean return | Mean steps |
|---|---|---|---|---|---|
| 1 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 62.67 | 25.0 |
| 1 | pose_dr | 30/30 (100.0%) | [88.6, 100.0] | 62.97 | 28.8 |
| 2 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 63.41 | 26.0 |
| 2 | pose_dr | 30/30 (100.0%) | [88.6, 100.0] | 63.44 | 26.3 |
| 3 | nominal | 30/30 (100.0%) | [88.6, 100.0] | 68.01 | 57.0 |
| 3 | pose_dr | 29/30 (96.7%) | [83.3, 99.4] | 66.37 | 56.9 |
| 4 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 71.93 | 600.0 |
| 4 | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 71.86 | 600.0 |
| 4 | pose_plus_mass_dr | 0/30 (0.0%) | [0.0, 11.4] | 57.93 | 436.8 |

Delta is reported in summary.json as pose_dr.success_rate - nominal.success_rate and
pose_plus_mass_dr.success_rate - nominal.success_rate (absolute percentage points).
