# M2.6c formal evaluation (N=30, original reset)

## Condition: pose_dr

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 326.1 mm | 41.9 mm | 243.9 mm | 31.9 deg | 19.7 mm | 600.0 | lower 30 |
| seq_init_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 326.1 mm | 41.9 mm | 243.9 mm | 31.9 deg | 19.7 mm | 600.0 | lower 30 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 96.7 mm | 63.6 mm | 35.4 mm | 11.1 deg | 19.8 mm | 597.9 | align_xy 30 |
| seq_m26d_46d | 0/30 (0%) | [0.0, 11.4] | 40% | 0% | 215.7 mm | 136.5 mm | 120.3 mm | 24.5 deg | 42.0 mm | 482.7 | align_xy 18, lower 12 |
| seq_m26d_hi_46d | 0/30 (0%) | [0.0, 11.4] | 100% | 3% | 0.2 mm | 101.0 mm | 61.0 mm | 57.0 deg | 75.5 mm | 15.3 | approach_grasp 30 |

## Condition: nominal

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 363.4 mm | 36.9 mm | 287.0 mm | 34.3 deg | 19.4 mm | 600.0 | lower 30 |
| seq_init_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 363.4 mm | 36.9 mm | 287.0 mm | 34.3 deg | 19.4 mm | 600.0 | lower 30 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 90.9 mm | 62.6 mm | 40.6 mm | 11.6 deg | 19.8 mm | 600.0 | align_xy 30 |
| seq_m26d_46d | 0/30 (0%) | [0.0, 11.4] | 100% | 0% | 164.7 mm | 147.2 mm | 59.0 mm | 0.6 deg | 76.6 mm | 392.0 | align_xy 30 |
| seq_m26d_hi_46d | 0/30 (0%) | [0.0, 11.4] | 100% | 0% | -0.1 mm | 100.1 mm | 58.5 mm | 61.6 deg | 76.0 mm | 16.0 | approach_grasp 30 |

