# Lightweight checks

These are *deployment* checks: they verify that the repository is importable and internally
consistent without a GPU, without the robot assets and without running any training.

```bash
python -m pytest tests -q          # imports + artifact consistency
```

The scientific self-tests require the MuJoCo scene and are therefore not part of `tests/`:

| Test | Command | What it verifies |
|---|---|---|
| MDP self-test | `python scripts/mdp_selftest.py` | 12 checks: observation/action shapes, reward finiteness, 6-axis F/T interface response |
| Reward tests | `python scripts/reward_tests.py` | 19 assertions across reward versions R1–R6 |
| Action-axis test | `python scripts/action_axis_test.py` | 18 checks of the 6-D action semantics (monotone response, no joint-limit clipping, Jacobian conditioning) |
| Independence check | `python scripts/t1_independence_check.py` | 6 checks that episodes do not leak state across resets |
