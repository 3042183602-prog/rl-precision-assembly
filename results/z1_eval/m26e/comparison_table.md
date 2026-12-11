# M2.6c formal evaluation (N=30, original reset)

## Condition: pose_dr

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 365.8 mm | 118.9 mm | 53.1 mm | 52.0 deg | 20.4 mm | 118.1 | lower 30 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 3% | 10% | 97.1 mm | 52.1 mm | 49.4 mm | 11.0 deg | 22.3 mm | 43.1 | align_xy 25, lower 3, release_open 2 |
| seq_m26e_best_46d | 0/30 (0%) | [0.0, 11.4] | 10% | 20% | 83.1 mm | 40.0 mm | 49.2 mm | 21.5 deg | 25.7 mm | 41.2 | align_xy 14, lower 10, place_height 3, release_open 3 |
| seq_m26e_final_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 84.7 mm | 181.2 mm | 58.2 mm | 39.2 deg | 23.5 mm | 39.1 | align_xy 30 |

## Condition: nominal

| Policy | Success | Wilson 95% | Release | On pad | Lift | Final xy | z error | Tilt | Opening | Steps | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0_42d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 363.4 mm | 137.9 mm | 47.1 mm | 45.2 deg | 20.8 mm | 116.0 | lower 30 |
| seq_correction_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 91.8 mm | 45.6 mm | 46.6 mm | 8.3 deg | 21.0 mm | 41.0 | align_xy 30 |
| seq_m26e_best_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 80.7 mm | 30.9 mm | 52.8 mm | 13.0 deg | 22.5 mm | 38.0 | lower 30 |
| seq_m26e_final_46d | 0/30 (0%) | [0.0, 11.4] | 0% | 0% | 88.1 mm | 195.2 mm | 55.4 mm | 42.5 deg | 27.4 mm | 39.0 | align_xy 30 |

