# M2.6c formal evaluation (N=30, original reset)

## Condition: pose_dr

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 365.8 mm | 118.9 mm | 53.1 mm | 52.0 deg | 20.4 mm | 118.1 | lower 30 |
| seq_init_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 365.8 mm | 118.9 mm | 53.1 mm | 52.0 deg | 20.4 mm | 118.1 | lower 30 |
| seq_best_46d | 0/30 (0%) | [0.0, 11.4] | 3% | 17% | 85.8 mm | 46.2 mm | 50.4 mm | 9.6 deg | 21.1 mm | 47.7 | align_xy 25, lower 2, place_height 1, release_open 2 |
| seq_final_46d | 0/30 (0%) | [0.0, 11.4] | 3% | 20% | 108.3 mm | 64.9 mm | 51.1 mm | 16.8 deg | 20.8 mm | 53.7 | align_xy 25, lower 1, place_height 1, release_open 3 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 3% | 10% | 97.1 mm | 52.1 mm | 49.4 mm | 11.0 deg | 22.3 mm | 43.1 | align_xy 25, lower 3, release_open 2 |

## Condition: nominal

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 363.4 mm | 137.9 mm | 47.1 mm | 45.2 deg | 20.8 mm | 116.0 | lower 30 |
| seq_init_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 363.4 mm | 137.9 mm | 47.1 mm | 45.2 deg | 20.8 mm | 116.0 | lower 30 |
| seq_best_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 81.1 mm | 26.8 mm | 49.0 mm | 7.4 deg | 24.7 mm | 43.0 | lower 30 |
| seq_final_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 100.1 mm | 42.5 mm | 45.1 mm | 0.5 deg | 21.6 mm | 46.0 | align_xy 30 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 91.8 mm | 45.6 mm | 46.6 mm | 8.3 deg | 21.0 mm | 41.0 | align_xy 30 |

