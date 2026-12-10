# Stage-4b end-to-end evaluation from the ORIGINAL reset

N=30 fixed seeds (13000..13029), deterministic, DR off and on. The success predicate
is the frozen original stage-4 predicate. The scripted expert is an environment
feasibility reference and is never counted as DRL. The 4b row is the FINAL checkpoint
(30,720 new steps); the held-out-selected best checkpoint is also reported.

| Policy | Kind | Condition | Success | Wilson 95% | Released | On pad | Came to rest | Lowering (mm) | Final xy (mm) | Final z (mm) | Tilt (deg) | Opening (mm) | Steps | Peak force (N) | Failure phases |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage3_seed0 | stage3_original | nominal | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 411.0 | 137.9 | 47.1 | 45.2 | 20.8 | 116.0 | 5.07 | {"lower": 30} |
| stage3_seed0 | stage3_original | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 419.4 | 118.9 | 53.1 | 52.0 | 20.4 | 118.1 | 11.49 | {"lower": 30} |
| stage4a_seed0 | stage4a_warm_start | nominal | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 420.8 | 164.5 | 50.2 | 106.1 | 20.6 | 144.0 | 5.01 | {"lower": 30} |
| stage4a_seed0 | stage4a_warm_start | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 416.5 | 153.9 | 48.1 | 91.8 | 20.5 | 140.9 | 5.28 | {"lower": 30} |
| stage4b_seed0_final | stage4b_drl | nominal | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 226.4 | 115.8 | 47.2 | 1.8 | 20.6 | 63.0 | 2.18 | {"transport": 30} |
| stage4b_seed0_final | stage4b_drl | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 232.7 | 115.9 | 48.0 | 3.2 | 20.7 | 64.5 | 3.71 | {"transport": 30} |
| stage4b_seed0_best | stage4b_drl_selected | nominal | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 299.0 | 135.7 | 44.8 | 26.2 | 21.4 | 81.0 | 3.03 | {"transport": 30} |
| stage4b_seed0_best | stage4b_drl_selected | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 0% | 0% | 0% | 325.5 | 95.5 | 69.9 | 64.4 | 4.7 | 69.8 | 8.60 | {"lower": 2, "transport": 28} |
| scripted_expert | scripted_reference | nominal | 30/30 (100.0%) | [88.6, 100.0] | 100% | 100% | 100% | 103.4 | 5.6 | 0.4 | 5.0 | 76.3 | 127.0 | 5.19 | {"success": 30} |
| scripted_expert | scripted_reference | pose_dr | 30/30 (100.0%) | [88.6, 100.0] | 100% | 100% | 93% | 103.7 | 8.1 | 0.2 | 2.1 | 76.3 | 139.9 | 5.43 | {"success": 30} |

## Gate summary

| Gate | Status | Evidence |
|---|---|---|
| G5 4b training executed | PASS | 30,720 new env steps, warm start sha256 and checkpoint sha256 in the manifest |
| G6 object lowered onto pad | FAIL | see on-pad rate and final z |
| G7 gripper opened | FAIL | see released rate and measured opening |
| G8 stable rest after release | FAIL | see came-to-rest rate |
| G9 end-to-end N=30 | FAIL | this table |
| G10 multi-seed statistics | BLOCKED | one seed (0) only; no 3-seed claim |
