"""Unit checks for the M2.4 Z1 pick-and-place MDP.

Run either way:
    .venv/bin/python -m pytest tests -q          (if pytest is installed)
    .venv/bin/python tests/run_checks.py         (no third-party dependency)

pytest is NOT installed in this venv (checked), so tests/run_checks.py is the supported
runner here; every check below is an ordinary plain-assert function so both runners work.

What is covered
---------------
observation layout / finiteness; action clipping; reset determinism (same seed -> bit
identical, different seeds -> different object pose); the no-cheat invariants (neq == 0,
nmocap == 0, the object qpos is never written in step(), the object does not drift when the
policy does nothing); no controller-state leak across resets; reward sanity (no reward for
moving the object without holding it, penetration gated off, stand-still far below a
scripted grasp); the gripper mapping; and curriculum stage switching.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import z1_env  # noqa: E402
from z1_env import (  # noqa: E402
    ACTION_DIM, OBS_DIM, OBS_LABELS, FINGER_MAX_RAD, POS_STEP_M, STAGE_GOALS, STAGE_NAMES,
    Z1PickPlaceEnv, _run_scripted_episode, _run_standstill_episode,
)
from z1_reward import (  # noqa: E402
    FEATURE_KEYS, R2, REWARD_VERSIONS, carry_gate, compute_reward, reward_v1,
    reward_v2_stage4,
)


# ------------------------------------------------------------------ helpers
def make_env(**kw) -> Z1PickPlaceEnv:
    kw.setdefault("stage", 4)
    return Z1PickPlaceEnv(**kw)


def base_features(**over) -> dict:
    """Synthetic feature dict with the object held between the pads; tests override keys."""
    f = {
        "tcp_pos": np.array([0.45, -0.18, 0.18]),
        "tcp_pos_prev": np.array([0.45, -0.18, 0.18]),
        "grasp_tcp_pos": np.array([0.45, -0.18, 0.18]),
        "rot_error_rad": 0.0,
        "rot_error_prev_rad": 0.0,
        "lateral_m": 0.0,
        "lateral_prev_m": 0.0,
        "pad_force_left_n": 3.0,
        "pad_force_right_n": 3.0,
        "force_total_n": 4.2,
        "in_gripper": True,
        "both_pads_contact": True,
        "penetration_m": 0.0,
        "lift_m": 0.0,
        "lift_phi": 0.0,
        "lift_phi_prev": 0.0,
        "goal_dist_m": 0.12,
        "transport_phi": 0.0,
        "transport_phi_prev": 0.0,
        "goal_ok": False,
        "obj_z": 0.285,
        "z_goal_m": 0.185,
        "z_shape_gate": True,
        "release_ok": False,
        "hold_phi": 0.0,
        "hold_phi_prev": 0.0,
        "pay_hold_bonus": False,
        "hold_ok": False,
        "hold_dwell_pay": 0.0,
        "below_rest_m": 0.0,
        "opening_m": 0.022,
        "obj_diameter_m": 0.022,
        "tilt_deg": 0.0,
        "on_goal_pad": False,
        "release_phi": -0.40,
        "release_phi_prev": -0.40,
        "tilt_phi": 0.0,
        "tilt_phi_prev": 0.0,
        "released": False,
        "action": np.zeros(ACTION_DIM),
        "stage": 4,
        "pay_grasp_bonus": False,
        "pay_lift_bonus": False,
        "pay_success_bonus": False,
        "pay_release_bonus": False,
        # ---- M2.6c sequential-reward features (r3-seq); r1/r2 ignore them
        "phase": 0,
        "xy_dist_prev_m": 0.12,
        "z_dist_m": 0.100,
        "z_dist_prev_m": 0.100,
        "z_safe_m": 0.335,
        "opening_prev_m": 0.022,
        "grasp_ok": True,
        "pad_clear": False,
        "action_prev": np.zeros(ACTION_DIM),
        "curriculum_kind_id": 0,
        "pay_curriculum_bonus": False,
        "curriculum_bonus": 0.0,
        "rest_dwell_paid": 0.0,
        # ---- M2.6D (r4-seq)
        "z_ref_m": 0.285,
        "contact_hold_paid": 0.0,
        "speed_mps": 0.0,
        "object_speed_mps": 0.0,
        "ever_grasped": False,
    }
    f.update(over)
    return f


# ------------------------------------------------------------------ observation
def test_observation_layout_and_finiteness():
    env = make_env(stage=4)
    obs, info = env.reset(seed=3)
    assert OBS_DIM == 42, OBS_DIM
    assert len(OBS_LABELS) == OBS_DIM
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.action_space.shape == (ACTION_DIM,)
    # documented sub-block layout: goal position lives at 29..31, in_gripper at 41
    assert np.allclose(obs[29:32], env.goal_pos, atol=1e-5)
    assert obs[41] in (0.0, 1.0)
    for _ in range(5):
        obs, reward, term, trunc, info = env.step(np.zeros(ACTION_DIM))
        assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs))
        assert math.isfinite(reward)


# ------------------------------------------------------------------ action
def test_action_clipping():
    """An out-of-range action must behave exactly like its clipped version."""
    a = make_env(stage=4, domain_randomisation=False)
    b = make_env(stage=4, domain_randomisation=False)
    a.reset(seed=11)
    b.reset(seed=11)
    big = np.array([9.0, -9.0, 4.0, 0.0, 0.0, 0.0, 9.0], dtype=np.float32)
    clipped = np.clip(big, -1.0, 1.0)
    oa, ra, ta, _, _ = a.step(big)
    ob, rb, tb, _, _ = b.step(clipped)
    assert np.array_equal(oa, ob), "clipping must be exact"
    assert abs(ra - rb) < 1e-9
    assert ta == tb
    assert np.allclose(a._tcp_cmd - b._tcp_cmd, 0.0)
    # an all-zero action must leave the TCP command untouched
    c = make_env(stage=4, domain_randomisation=False)
    c.reset(seed=0)
    cmd0 = c._tcp_cmd.copy()
    c.step(np.zeros(ACTION_DIM))
    assert np.allclose(c._tcp_cmd, cmd0)


# ------------------------------------------------------------------ determinism
def test_reset_determinism_same_seed():
    env = make_env(stage=4)
    o1, i1 = env.reset(seed=1234)
    o2, i2 = env.reset(seed=1234)
    assert np.array_equal(o1, o2), "same seed must give bit-identical observations"
    assert o1.tobytes() == o2.tobytes()
    assert i1["obj_start"] == i2["obj_start"]
    # and identical dynamics afterwards
    n1 = [env.step(np.full(ACTION_DIM, 0.3))[0].copy()]
    env.reset(seed=1234)
    n2 = [env.step(np.full(ACTION_DIM, 0.3))[0].copy()]
    assert np.array_equal(n1[0], n2[0])


def test_domain_randomisation_changes_object_pose():
    env = make_env(stage=4, domain_randomisation=True)
    _, i1 = env.reset(seed=0)
    _, i2 = env.reset(seed=1)
    p1 = np.asarray(i1["obj_start"])
    p2 = np.asarray(i2["obj_start"])
    assert np.linalg.norm(p1[:2] - p2[:2]) > 1e-4, "different seeds must randomise the object"
    assert abs(p1[2] - p2[2]) < 1e-9, "the object rest height must not be randomised"
    fixed = make_env(stage=4, domain_randomisation=False)
    _, f1 = fixed.reset(seed=0)
    _, f2 = fixed.reset(seed=1)
    assert f1["obj_start"] == f2["obj_start"], "randomisation off must be seed independent"


def test_repeated_identical_episode_gives_identical_return():
    """A second identical episode must score exactly the same (one-shot bonuses included).

    Regression: *_bonus_counted flags outlived reset() and silently suppressed the grasp / lift
    / success bonuses after the first episode.
    """
    env = make_env(stage=4)
    first = _run_scripted_episode(env, seed=0, stage=4)
    second = _run_scripted_episode(env, seed=0, stage=4)
    assert first["steps"] == second["steps"]
    assert abs(first["return"] - second["return"]) < 1e-6, (first["return"], second["return"])
    assert first["term_totals"]["success_bonus"] > 0.0
    assert second["term_totals"]["success_bonus"] == first["term_totals"]["success_bonus"]


def test_no_controller_state_leaks_across_resets():
    env = make_env(stage=4)
    o_ref, _ = env.reset(seed=5)
    rng = np.random.default_rng(0)
    for _ in range(25):
        env.step(rng.uniform(-1, 1, ACTION_DIM))
    o_again, _ = env.reset(seed=5)
    assert np.array_equal(o_ref, o_again), "reset must not inherit the previous episode's state"
    assert env._steps == 0
    assert np.allclose(env._finger_cmd, 0.0)
    assert not env._grasp_bonus_paid and not env._lift_bonus_paid and not env._success_bonus_paid
    assert not env._grasp_bonus_counted and not env._lift_bonus_counted
    assert not env._success_bonus_counted
    assert env._grasp_hold == 0 and env._success_hold == 0
    assert env._prev_lift_phi == 0.0 or env._prev_lift_phi == env._status()["lift_phi"]


# ------------------------------------------------------------------ no-cheat invariants
def test_scene_has_no_equality_and_no_mocap():
    env = make_env()
    assert env.model.neq == 0, "an equality constraint (weld) would fake the grasp"
    assert env.model.nmocap == 0, "a mocap body would fake the grasp"
    assert env.model.na == 0, "no actuator state to leak across resets"


def test_object_qpos_is_never_written_during_step():
    env = make_env(stage=4, domain_randomisation=False)
    env.reset(seed=2)
    writes_after_reset = env.object_qpos_writes
    assert writes_after_reset >= 1, "reset writes the object pose"
    rng = np.random.default_rng(3)
    for _ in range(40):
        env.step(rng.uniform(-1, 1, ACTION_DIM))
    assert env.object_qpos_writes == writes_after_reset
    assert env.object_qpos_writes_in_step == 0


def test_object_does_not_move_when_the_policy_does_nothing():
    """A zero action must not teleport or drag the object: it is only held by contact."""
    env = make_env(stage=4, domain_randomisation=False)
    env.reset(seed=4)
    p0 = env._obj_qpos()[:3].copy()
    for _ in range(60):
        env.step(np.zeros(ACTION_DIM))
    p1 = env._obj_qpos()[:3].copy()
    assert np.linalg.norm(p1[:2] - p0[:2]) < 1e-3, "object drifted %.4f m with no contact" % (
        np.linalg.norm(p1[:2] - p0[:2]))
    assert abs(p1[2] - p0[2]) < 2e-3
    # and the arm never teleports: the TCP moves at most POS_STEP_M per step
    tcp_prev = np.asarray(env.sik.tcp()[0])
    env.step(np.array([1.0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32))
    tcp_next = np.asarray(env.sik.tcp()[0])
    assert np.linalg.norm(tcp_next - tcp_prev) <= 4 * POS_STEP_M


def test_arm_is_driven_by_position_targets_not_teleports():
    env = make_env(stage=4, domain_randomisation=False)
    env.reset(seed=6)
    q_before = env.data.qpos[env.arm_qadr].copy()
    ctrl_before = env.data.ctrl[env.arm_ctrl].copy()
    env.step(np.zeros(ACTION_DIM))
    q_after = env.data.qpos[env.arm_qadr].copy()
    # a zero action keeps the joint targets where they were and the joints move a little
    assert np.allclose(env.data.ctrl[env.arm_ctrl], ctrl_before, atol=1e-6)
    assert np.max(np.abs(q_after - q_before)) < 0.05


# ------------------------------------------------------------------ gripper mapping
def test_gripper_action_mapping():
    """a[6]=+1 -> fingers at 0 (open), a[6]=-1 -> -0.040 / +0.040, linear in between."""
    for a6, u_expect in ((1.0, 0.0), (0.0, 0.5), (-1.0, 1.0)):
        env = make_env(stage=1, domain_randomisation=False)
        env.reset(seed=0)
        a = np.zeros(ACTION_DIM, dtype=np.float32)
        a[6] = a6
        for _ in range(12):            # let the rate limiter reach the target
            env.step(a)
        ql = float(env.data.qpos[env.finger_qadr[0]])
        qr = float(env.data.qpos[env.finger_qadr[1]])
        u = (1.0 - a6) / 2.0
        assert abs(env._finger_cmd[0] - (-FINGER_MAX_RAD * u)) < 1e-9
        assert abs(env._finger_cmd[1] - (FINGER_MAX_RAD * u)) < 1e-9
        # joint targets match the documented linear map
        assert abs(ql - (-FINGER_MAX_RAD * u)) < 2e-3
        assert abs(qr - (FINGER_MAX_RAD * u)) < 2e-3
    assert u_expect == 1.0


def test_jaw_opening_is_monotone_in_closure():
    env = make_env(stage=1, domain_randomisation=False)
    env.reset(seed=0)
    widths = []
    for a6 in (1.0, 0.5, 0.0, -0.5):
        a = np.zeros(ACTION_DIM, dtype=np.float32)
        a[6] = a6
        for _ in range(15):
            env.step(a)
        widths.append(env.jaw_opening())
    for w0, w1 in zip(widths, widths[1:]):
        assert w1 < w0, widths
    assert widths[0] > env.obj_diameter, "fully open must clear the object"
    assert abs(widths[0] - env.jaw_opening0) < 3e-3
    # KNOWN LIMIT, asserted so it cannot change silently: the vendor fingers travel 40 mm each
    # from a 76.2 mm opening, so with NOTHING between the pads full closure would overlap them
    # by ~3.8 mm.  In a real grasp the object stops them, which is why the measured opening of
    # a grasped object is ~its diameter, not this value.
    a = np.zeros(ACTION_DIM, dtype=np.float32)
    a[6] = -1.0
    for _ in range(20):
        env.step(a)
    assert -0.006 < env.jaw_opening() < 0.0, env.jaw_opening()


# ------------------------------------------------------------------ reward
def test_reward_no_moving_the_object_without_contact():
    """The explicit guard: object motion earns NOTHING unless it is held between both pads."""
    moved = base_features(lift_m=0.10, lift_phi=1.0, lift_phi_prev=0.0,
                          transport_phi=1.0, transport_phi_prev=0.0,
                          goal_dist_m=0.0, goal_ok=True,
                          in_gripper=False, both_pads_contact=False)
    total, terms = reward_v1(moved)
    for key in ("lift", "lift_bonus", "transport", "place", "grasp_bonus"):
        assert terms[key] == 0.0, "%s paid %.3f for object motion without a grasp" % (key, terms[key])
    assert terms["carry_gate"] == 0.0
    # one pad only is still no carry
    one_pad = base_features(lift_phi=1.0, lift_phi_prev=0.0, both_pads_contact=False,
                            pad_force_right_n=0.0)
    _, t1 = reward_v1(one_pad)
    assert t1["lift"] == 0.0
    # held for real: the same motion DOES pay
    held = base_features(lift_m=0.10, lift_phi=1.0, lift_phi_prev=0.0,
                         transport_phi=1.0, transport_phi_prev=0.0, goal_dist_m=0.0,
                         goal_ok=True)
    total_held, terms_held = reward_v1(held)
    assert terms_held["carry_gate"] == 1.0
    assert terms_held["lift"] > 0.0 and terms_held["transport"] > 0.0 and terms_held["place"] > 0.0
    assert total_held > total


def test_reward_penetration_is_penalised_and_gated():
    f = base_features(penetration_m=0.008, lift_phi=1.0, lift_phi_prev=0.0)
    total, terms = reward_v1(f)
    assert carry_gate(f) == 0.0
    assert terms["penetration_penalty"] < 0.0
    assert terms["lift"] == 0.0
    assert total < 0.0


def test_reward_is_bounded_and_monotone_in_lift():
    lo, _ = reward_v1(base_features(lift_phi=0.0, lift_phi_prev=0.0))
    hi, _ = reward_v1(base_features(lift_phi=1.0, lift_phi_prev=0.0))
    assert hi > lo
    # holding height earns nothing (potential-based shaping)
    hold, terms = reward_v1(base_features(lift_phi=1.0, lift_phi_prev=1.0))
    assert terms["lift"] == 0.0
    # every per-step term is bounded
    worst = base_features(tcp_pos=np.array([5.0, 5.0, 5.0]),
                          tcp_pos_prev=np.array([0.45, -0.18, 0.18]),
                          force_total_n=1e6, penetration_m=0.05,
                          action=np.full(ACTION_DIM, 5.0))
    total, terms = reward_v1(worst)
    assert -20.0 < total < 20.0, total


def test_approach_reward_is_progress_based_not_time_based():
    """Approaching pays; standing still pays nothing; stepping away pays negatively."""
    near, _ = reward_v1(base_features(tcp_pos=np.array([0.45, -0.18, 0.18]),
                                      tcp_pos_prev=np.array([0.47, -0.18, 0.18])))
    still, terms_still = reward_v1(base_features())
    away, _ = reward_v1(base_features(tcp_pos=np.array([0.50, -0.18, 0.18]),
                                      tcp_pos_prev=np.array([0.47, -0.18, 0.18])))
    assert terms_still["approach"] == 0.0
    assert near > still > away


def test_reward_versions_are_explicit():
    assert "r1" in REWARD_VERSIONS and "r2-stage4" in REWARD_VERSIONS
    f = base_features()
    a, _ = compute_reward(f, "r1")
    b, _ = compute_reward(f)
    assert a == b
    c, _ = compute_reward(f, "r2-stage4")
    d, _ = reward_v2_stage4(f)
    assert abs(c - d) < 1e-12
    try:
        compute_reward(f, "r99")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown reward version must raise")
    # every feature the reward reads is declared
    for key in FEATURE_KEYS:
        assert key in f, key


def test_standstill_scores_far_below_scripted_grasp():
    env = make_env(stage=4)
    standstill = _run_standstill_episode(env, seed=0, stage=4)
    scripted = _run_scripted_episode(env, seed=0, stage=4)
    gap = scripted["return"] - standstill["return"]
    max_lift = max(t["lift_mm"] for t in scripted["trace"])
    assert max_lift >= 50.0, "the scripted expert never lifted the object (%.1f mm)" % max_lift
    assert scripted["success"], "the scripted expert failed: %s" % (scripted["failure"],)
    # potentials make idling worth ~0, so the gap is the terminal bonuses (~60) - two orders of
    # magnitude above the per-step reward scale (0.1).
    assert gap > 40.0, "stand-still %.1f vs scripted %.1f (gap %.1f)" % (
        standstill["return"], scripted["return"], gap)
    assert abs(standstill["return"]) < 5.0, "doing nothing must score ~0, got %.1f" % standstill["return"]
    assert standstill["success"] is False


def test_random_policy_is_worse_than_scripted():
    env = make_env(stage=4)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    ret = 0.0
    for _ in range(120):
        _, r, term, trunc, info = env.step(rng.uniform(-1, 1, ACTION_DIM))
        ret += r
        if term or trunc:
            break
    scripted = _run_scripted_episode(env, seed=0, stage=4)
    assert scripted["return"] > ret, (scripted["return"], ret)


# ------------------------------------------------------------------ curriculum
def test_curriculum_stage_switch():
    env = make_env(stage=2)
    assert env.stage == 2
    assert env.max_episode_steps == z1_env.STAGE_MAX_STEPS[2]
    _, info = env.reset(seed=0, options={"stage": 3})
    assert env.stage == 3 and info["stage_name"] == STAGE_NAMES[3]
    assert env.max_episode_steps == z1_env.STAGE_MAX_STEPS[3]
    env.set_stage(1)
    assert env.stage == 1
    _, info = env.reset(seed=0)
    assert info["stage"] == 1
    assert set(STAGE_NAMES) == {1, 2, 3, 4, 5} == set(STAGE_GOALS)
    assert STAGE_NAMES[5] == "stage4a_hold_above_goal"
    try:
        env.set_stage(7)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid stage must raise")


def test_stage_dependent_success():
    """The same state must be a success in a lower stage and not in a higher one."""
    env = make_env(stage=1)
    env.reset(seed=0)
    st = {"in_gripper": True, "both_pads_contact": True, "lift": 0.0, "goal_dist": 0.2,
          "goal_ok": False, "released": False}
    env.stage = 1
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert env._is_success(st)
    env.stage = 2
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert not env._is_success(st), "stage 2 also requires a 50 mm lift"
    st_lift = dict(st, lift=0.06)
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert env._is_success(st_lift)
    env.stage = 3
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert not env._is_success(st_lift), "stage 3 also requires the goal"
    st_goal = dict(st_lift, goal_dist=0.01)
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert env._is_success(st_goal)
    env.stage = 4
    env._grasp_hold = z1_env.HOLD_STEPS - 1
    assert not env._is_success(st_goal), "stage 4 also requires release + rest at the goal"
    assert env._is_success(dict(st_goal, released=True, goal_ok=True))


# ------------------------------------------------------------------ stage 4a / 4b
def test_stage4a_hold_success_requires_13_steps_and_no_release():
    env = make_env(stage=5, domain_randomisation=False)
    env.reset(seed=0)
    st = {"in_gripper": True, "both_pads_contact": True, "lift": 0.1,
          "goal_dist": 0.01, "obj_pos": np.array([*env.goal_xy, env.hold_z]),
          "released": False}
    env.stage = 5
    for k in range(z1_env.STAGE_4A_HOLD_STEPS - 1):
        assert not env._is_success(st), k
    assert env._is_success(st), "the 13th consecutive hold step must succeed"
    env._hold_steps = 0
    assert not env._is_success(dict(st, released=True)), "opening must break the 4a hold"
    env._hold_steps = 0
    assert not env._is_success(dict(st, obj_pos=np.array([*env.goal_xy, env.hold_z + 0.02])))


def test_r2_vertical_shaping_is_gated_and_logged():
    high = base_features(obj_z=0.285, z_goal_m=0.185, z_shape_gate=True,
                         stage=4)
    total, terms = reward_v2_stage4(high)
    assert abs(terms["vertical_shaping"] + 1.0) < 1e-9, terms
    assert terms["total"] == total
    # outside the xy tolerance / not held / already released: exactly zero
    for over in ({"z_shape_gate": False},
                 {"in_gripper": False, "both_pads_contact": False},
                 {"stage": 3}):
        f = base_features(obj_z=0.285, z_goal_m=0.185, z_shape_gate=True, stage=4)
        f.update(over)
        _, t = reward_v2_stage4(f)
        assert t["vertical_shaping"] == 0.0, (over, t)
    # at the target height the penalty vanishes; waiting high is negative, never positive
    _, at = reward_v2_stage4(base_features(obj_z=0.185, z_goal_m=0.185, z_shape_gate=True))
    assert abs(at["vertical_shaping"]) < 1e-12
    assert terms["vertical_shaping"] < 0.0


def test_r2_release_bonus_is_one_shot_and_forbidden_states_are_zero():
    ok = base_features(release_ok=True, pay_release_bonus=True, stage=4)
    total, terms = reward_v2_stage4(ok)
    assert terms["release_bonus"] == R2.release_bonus
    for over in ({"pay_release_bonus": False}, {"release_ok": False},
                 {"stage": 5}, {"stage": 3}):
        f = base_features(release_ok=True, pay_release_bonus=True, stage=4)
        f.update(over)
        _, t = reward_v2_stage4(f)
        assert t["release_bonus"] == 0.0, (over, t)
    # the env pays the flag once: a second call with the counted flag clear would pay again,
    # so the environment, not the reward, owns the one-shot latch (tested below).


def test_r2b_below_rest_floor_is_one_sided_and_stage4_only():
    # Held over the goal but pushed 50 mm below the resting centre: saturates at -w_floor.
    low = base_features(obj_z=0.135, z_goal_m=0.185, z_shape_gate=True, stage=4, goal_dist_m=0.01)
    _, t = reward_v2_stage4(low)
    assert abs(t["below_rest_floor"] + R2.w_floor) < 1e-9, t
    # At or above the resting centre it is exactly zero (never pays for being high).
    _, at = reward_v2_stage4(base_features(obj_z=0.185, z_goal_m=0.185, stage=4, goal_dist_m=0.01))
    assert abs(at["below_rest_floor"]) < 1e-12
    _, high = reward_v2_stage4(base_features(obj_z=0.285, z_goal_m=0.185, stage=4, goal_dist_m=0.01))
    assert abs(high["below_rest_floor"]) < 1e-12
    # Not held / outside xy tolerance / stage 5 / released: zero.
    for over in ({"in_gripper": False, "both_pads_contact": False},
                 {"goal_dist_m": 0.050},
                 {"stage": 5},
                 {"released": True}):
        f = base_features(obj_z=0.135, z_goal_m=0.185, stage=4, goal_dist_m=0.01)
        f.update(over)
        _, tt = reward_v2_stage4(f)
        assert tt["below_rest_floor"] == 0.0, (over, tt)


def test_r2b_open_shaping_gives_a_local_opening_gradient_at_release_pose():
    closed = base_features(stage=4, goal_dist_m=0.01, obj_z=0.185, action=np.array([0, 0, 0, 0, 0, 0, -1.0]))
    opening = base_features(stage=4, goal_dist_m=0.01, obj_z=0.185, action=np.array([0, 0, 0, 0, 0, 0, 1.0]))
    _, tc = reward_v2_stage4(closed)
    _, to = reward_v2_stage4(opening)
    assert abs(tc["release_open_shaping"]) < 1e-12, tc
    assert abs(to["release_open_shaping"] - R2.w_open) < 1e-12, to
    # It is only paid while held at the release pose: high above it, released, or stage 5 -> 0.
    for over in ({"obj_z": 0.285},
                 {"released": True},
                 {"stage": 5},
                 {"in_gripper": False, "both_pads_contact": False},
                 {"goal_dist_m": 0.050}):
        f = base_features(stage=4, goal_dist_m=0.01, obj_z=0.185, action=np.array([0, 0, 0, 0, 0, 0, 1.0]))
        f.update(over)
        _, tt = reward_v2_stage4(f)
        assert tt["release_open_shaping"] == 0.0, (over, tt)


def test_r2b_release_approach_and_tilt_are_potential_based():
    # Progress toward the release pose pays; no progress pays exactly zero; moving away is
    # negative.  This is a potential, so hovering at the goal cannot farm it.
    near = base_features(stage=4, goal_dist_m=0.01, release_phi=-0.10,
                         release_phi_prev=-0.40)
    still = base_features(stage=4, goal_dist_m=0.01, release_phi=-0.40,
                          release_phi_prev=-0.40)
    away = base_features(stage=4, goal_dist_m=0.01, release_phi=-0.40,
                         release_phi_prev=-0.10)
    _, tn = reward_v2_stage4(near)
    _, ts = reward_v2_stage4(still)
    _, ta = reward_v2_stage4(away)
    assert tn["release_approach"] > 0.0 > ta["release_approach"]
    assert abs(ts["release_approach"]) < 1e-12
    # Upright progress over the goal pays; being tilted and staying tilted pays zero.
    _, up = reward_v2_stage4(base_features(stage=4, goal_dist_m=0.01,
                                           tilt_phi=-0.20, tilt_phi_prev=-0.80))
    assert abs(up["tilt_approach"] - R2.w_tilt_approach * 0.60) < 1e-9, up
    _, hold_tilt = reward_v2_stage4(base_features(stage=4, goal_dist_m=0.01,
                                                  tilt_phi=-0.80, tilt_phi_prev=-0.80))
    assert abs(hold_tilt["tilt_approach"]) < 1e-12
    for over in ({"stage": 5}, {"in_gripper": False, "both_pads_contact": False},
                 {"released": True}):
        f = base_features(stage=4, goal_dist_m=0.01, release_phi=-0.10,
                          release_phi_prev=-0.40, tilt_phi=-0.20, tilt_phi_prev=-0.80)
        f.update(over)
        _, tt = reward_v2_stage4(f)
        assert tt["release_approach"] == 0.0, (over, tt)


def _synthetic_release_state(env, z, released=True, pad_clear=True, on_pad=True,
                             speed=0.0, ang=0.0, tilt=0.0):
    return {
        "in_gripper": False, "both_pads_contact": False, "penetration": 0.0,
        "opening": env.obj_diameter + 0.020 if released else env.obj_diameter * 0.5,
        "released": bool(released), "pad_clear": bool(pad_clear),
        "on_goal_pad": bool(on_pad), "goal_dist": 0.0,
        "obj_pos": np.array([*env.goal_xy, float(z)]),
        "tilt_deg": float(tilt), "speed": float(speed), "ang_speed": float(ang),
    }


def test_release_gate_rejects_high_drop_held_object_and_moving_pad_touch():
    env = make_env(stage=4, domain_randomisation=False)
    env.reset(seed=0)
    env._ever_grasped = True
    # (a) opening from high: latch early, never pay even if it later settles
    high = _synthetic_release_state(env, env.hold_z, released=True)
    env._update_release_bookkeeping(high)
    assert env._release_early and env._release_start_z == env.hold_z
    low = _synthetic_release_state(env, env.goal_rest_z)
    for _ in range(30):
        env._update_release_bookkeeping(low)
    assert not env._release_bonus_paid, "a high drop must not earn the release bonus"
    # (b) gripper still bearing load (pads touching) while the object sits on the pad
    env2 = make_env(stage=4, domain_randomisation=False)
    env2.reset(seed=0)
    env2._ever_grasped = True
    supported = _synthetic_release_state(env2, env2.goal_rest_z, released=True,
                                         pad_clear=False)
    env2._update_release_bookkeeping(supported)
    for _ in range(30):
        env2._update_release_bookkeeping(supported)
    assert not env2._release_bonus_paid, "opening while the pads still support the object"
    # (c) object touches the pad but is still moving
    env3 = make_env(stage=4, domain_randomisation=False)
    env3.reset(seed=0)
    env3._ever_grasped = True
    moving = _synthetic_release_state(env3, env3.goal_rest_z, speed=0.20)
    for _ in range(30):
        env3._update_release_bookkeeping(moving)
    assert not env3._release_bonus_paid, "a moving object must not count as settled"
    # (d) object merely passes the goal region while still held
    env4 = make_env(stage=4, domain_randomisation=False)
    env4.reset(seed=0)
    env4._ever_grasped = True
    held = _synthetic_release_state(env4, env4.goal_rest_z, released=False,
                                    pad_clear=False)
    for _ in range(30):
        env4._update_release_bookkeeping(held)
    assert not env4._release_bonus_paid, "passing through while held must pay nothing"
    # (e) the genuine state DOES pay, once
    env5 = make_env(stage=4, domain_randomisation=False)
    env5.reset(seed=0)
    env5._ever_grasped = True
    good = _synthetic_release_state(env5, env5.goal_rest_z)
    for _ in range(z1_env.RELEASE_SETTLE_STEPS + 2):
        env5._update_release_bookkeeping(good)
    assert env5._release_bonus_paid
    assert env5._release_clear_steps >= z1_env.RELEASE_SETTLE_STEPS


def test_stage4_success_predicate_is_unchanged():
    env = make_env(stage=4)
    env.reset(seed=0)
    st = {"in_gripper": True, "both_pads_contact": True, "lift": 0.1,
          "goal_dist": 0.01, "goal_ok": True, "released": True,
          "obj_pos": np.array([*env.goal_xy, env.goal_rest_z])}
    assert env._is_success(st)
    assert not env._is_success(dict(st, released=False))
    assert not env._is_success(dict(st, goal_ok=False))
    assert not env._is_success(dict(st, goal_dist=0.031))


# ------------------------------------------------------------------ geometry / failure
def test_geometry_matches_the_scene():
    env = make_env()
    g = env.geometry()
    assert abs(g["object"]["diameter_m"] - 0.022) < 1e-6, g["object"]
    assert g["gripper"]["jaw_opening0_m"] > g["object"]["diameter_m"]
    assert env.goal_rest_z > env.pedestal_top_z
    assert env.pedestal_top_z > 0.0
    # pads measured in the TCP frame: object centre must sit inside the pad x extent
    assert env.pad_x_min < 0.0 < env.pad_x_max


def test_excessive_force_and_fall_terminate():
    env = make_env(stage=4)
    env.reset(seed=0)
    env.stage = 4
    st = {"force_total": z1_env.FORCE_FAIL_N + 1.0, "obj_pos": np.array([0.47, -0.18, 0.155]),
          "obj_vel": np.zeros(3)}
    env.obj_start = np.array([0.47, -0.18, 0.155])
    assert env._failure_reason(st) == "excessive_contact_force"
    st2 = dict(st, force_total=0.0, obj_pos=np.array([0.47, -0.18, env.obj_rest_z - 0.06]))
    assert env._failure_reason(st2) == "object_knocked_off_pedestal"
    st3 = dict(st, force_total=0.0, obj_pos=np.array([1.5, -0.18, env.obj_rest_z]))
    assert env._failure_reason(st3) == "object_escaped_workspace"
    st4 = dict(st, force_total=0.0, obj_pos=np.array([0.47, -0.18, env.obj_rest_z]))
    assert env._failure_reason(st4) is None
