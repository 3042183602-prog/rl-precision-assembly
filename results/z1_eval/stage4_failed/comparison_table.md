# Stage-4 end-to-end evaluation from the ORIGINAL reset

N=30 fixed seeds per policy/condition; deterministic; original frozen success predicate.
The scripted expert is an environment-feasibility reference, not a DRL success.

| Policy | Condition | Success | Wilson 95% | Final z error (mm) | Lowering (mm) | Released | Failure phases |
|---|---|---|---|---|---|---|---|
| stage3_seed0 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 47.1 | 411.0 | 0% | {"lower": 30} |
| stage3_seed0 | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 53.1 | 419.4 | 0% | {"lower": 30} |
| stage4a_seed0 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 50.2 | 420.8 | 0% | {"lower": 30} |
| stage4a_seed0 | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 48.1 | 416.5 | 0% | {"lower": 30} |
| stage3_seed2 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 48.3 | 279.9 | 0% | {"lower": 30} |
| stage3_seed2 | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 48.4 | 297.8 | 0% | {"lower": 30} |
| stage4a_seed2 | nominal | 0/30 (0.0%) | [0.0, 11.4] | 49.2 | 306.5 | 0% | {"lower": 30} |
| stage4a_seed2 | pose_dr | 0/30 (0.0%) | [0.0, 11.4] | 48.0 | 325.7 | 0% | {"lower": 30} |
| stage4b_seed0 | - | NOT RUN | - | - | - | - | G3 failed |
| stage4b_seed2 | - | NOT RUN | - | - | - | - | G3 failed |
| scripted_expert | nominal | 30/30 (100.0%) | [88.6, 100.0] | 0.4 | 103.4 | 100% | {"success": 30} |
| scripted_expert | pose_dr | 30/30 (100.0%) | [88.6, 100.0] | 0.2 | 103.7 | 100% | {"success": 30} |
