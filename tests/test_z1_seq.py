"""Tests for the M2.6c sequential machinery: phase machine, curriculum resets, r3-seq reward.

Every assertion here is about a MEASURED quantity or a deliberately fabricated feature dict -
nothing in these tests trains anything.  The point of the file is to pin down the four properties
that M2.6b lacked: the phase is derived from physics, the reward cannot pay for the wrong phase,
the curriculum resets are real physical states, and the inherited transport shaping is untouched.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from z1_env import (  # noqa: E402
    ACTION_DIM, FINGER_MAX_RAD, GOAL_TOL_XY_M, OBS_DIM, OBS_DIM_SEQ, Z1PickPlaceEnv,
)
from z1_reward import (  # noqa: E402
    R3, R4, compute_reward, reward_v1, reward_v3_seq, reward_v4_seq,
)
from z1_seq import (  # noqa: E402
    CURRICULUM_NAMES, PHASE_ALIGN, PHASE_LOWER, PHASE_RELEASE, PHASE_TRANSPORT, PhaseConfig,
    PhaseManager, phase_one_hot,
)

from test_z1_env import base_features  # noqa: E402

_env_cache = {}


def seq_env(**kwargs):
    key = tuple(sorted(kwargs.items()))
    if key not in _env_cache:
        params = dict(stage=4, domain_randomisation=False, reward_version="r3-seq",
                      phase_conditioning=True)
        params.update(kwargs)
        _env_cache[key] = Z1PickPlaceEnv(**params)
    return _env_cache[key]


# ------------------------------------------------------------------ phase machine
def _st(**over):
    st = {
        "in_gripper": True, "both_pads_contact": True, "lift": 0.30,
        "goal_dist": 0.20, "obj_pos": np.array([0.40, -0.28, 0.50]),
        "tilt_deg": 2.0, "on_goal_pad": False, "released": False,
    }
    st.update(over)
    return st


def test_phase_machine_follows_measured_physics():
    mgr = PhaseManager(PhaseConfig())
    assert mgr.reset(PHASE_TRANSPORT) == PHASE_TRANSPORT
    # far away: stays in transport
    assert mgr.update(_st(goal_dist=0.30)) == PHASE_TRANSPORT
    # inside the 80 mm entry radius, grasped and lifted: alignment
    assert mgr.update(_st(goal_dist=0.075)) == PHASE_ALIGN
    # XY inside tolerance for three consecutive steps: lowering
    assert mgr.update(_st(goal_dist=0.020)) == PHASE_ALIGN
    assert mgr.update(_st(goal_dist=0.020)) == PHASE_ALIGN
    assert mgr.update(_st(goal_dist=0.020)) == PHASE_LOWER
    # real pad contact, XY in tolerance, upright: release
    assert mgr.update(_st(goal_dist=0.020, on_goal_pad=True, obj_pos=np.array([0.40, -0.28, 0.185]))
                      ) == PHASE_RELEASE


def test_phase_machine_hysteresis_and_rollback():
    mgr = PhaseManager(PhaseConfig())
    mgr.reset(PHASE_TRANSPORT)
    mgr.update(_st(goal_dist=0.070))
    assert mgr.phase == PHASE_ALIGN
    # 100 mm: still alignment (the abort radius is 130 mm, not the 80 mm entry radius)
    assert mgr.update(_st(goal_dist=0.100)) == PHASE_ALIGN
    # 140 mm: back to transport
    assert mgr.update(_st(goal_dist=0.140)) == PHASE_TRANSPORT
    assert mgr.rollbacks == 1
    # lowering rolls back to alignment when the XY leaves 45 mm, not the 30 mm tolerance
    mgr.reset(PHASE_TRANSPORT)
    # one step to enter alignment, then three consecutive inside-tolerance steps to enter lowering
    mgr.update(_st(goal_dist=0.070))
    for _ in range(3):
        mgr.update(_st(goal_dist=0.020))
    assert mgr.phase == PHASE_LOWER
    assert mgr.update(_st(goal_dist=0.040)) == PHASE_LOWER
    assert mgr.update(_st(goal_dist=0.050)) == PHASE_ALIGN


def test_phase_machine_requires_a_real_grasp_and_lift():
    mgr = PhaseManager(PhaseConfig())
    mgr.reset(PHASE_TRANSPORT)
    # inside the radius but not grasped: no promotion
    assert mgr.update(_st(goal_dist=0.050, both_pads_contact=False)) == PHASE_TRANSPORT
    # grasped but not lifted: no promotion
    assert mgr.update(_st(goal_dist=0.050, lift=0.010)) == PHASE_TRANSPORT
    # release never discharges the XY requirement
    mgr.reset(PHASE_LOWER)
    assert mgr.update(_st(goal_dist=0.020, released=True, on_goal_pad=False)) == PHASE_LOWER


def test_phase_one_hot_is_exclusive():
    for p in range(4):
        e = phase_one_hot(p)
        assert e.shape == (4,) and e.sum() == 1.0 and e[p] == 1.0
    with pytest.raises(ValueError):
        phase_one_hot(4)


# ------------------------------------------------------------------ reward
def test_r3_phase0_equals_r1_transport_shaping():
    f = base_features(phase=0, curriculum_kind_id=0)
    total_r1, terms_r1 = reward_v1(f)
    total_r3, terms_r3 = reward_v3_seq(f)
    for key in ("approach", "alignment", "grasp", "grasp_bonus", "lift", "lift_bonus",
                "transport", "place", "contact_force_penalty", "action_penalty",
                "penetration_penalty", "success_bonus"):
        assert abs(terms_r1[key] - terms_r3[key]) < 1e-12, key
    # the only extra term in phase 0 is the action-smoothness penalty
    assert abs(total_r3 - (total_r1 + terms_r3["r_smooth"])) < 1e-12
    assert terms_r3["r_xy_progress"] == 0.0 and terms_r3["r_z_lower"] == 0.0


def test_r3_phase1_pays_xy_progress_and_punishes_descending():
    far = base_features(phase=1, curriculum_kind_id=1, goal_dist_m=0.090, xy_dist_prev_m=0.100,
                        obj_z=0.485, z_safe_m=0.335, z_dist_m=0.300, z_dist_prev_m=0.300)
    total, terms = reward_v3_seq(far)
    assert terms["r_xy_progress"] > 0.0
    assert abs(terms["r_xy_progress"] - R3.w_xy * 0.010) < 1e-9
    assert terms["r_z_lower"] == 0.0, "phase 1 must never pay the lowering term"
    # descending during alignment: the height term becomes a cost and there is no z payment
    down = base_features(phase=1, curriculum_kind_id=1, goal_dist_m=0.090, xy_dist_prev_m=0.100,
                         obj_z=0.335, z_safe_m=0.335, z_dist_m=0.150, z_dist_prev_m=0.300)
    _, terms_down = reward_v3_seq(down)
    assert terms_down["r_z_lower"] == 0.0
    assert terms_down["r_height_hold"] == 0.0
    # 150 mm below the safe height the height term is a real penalty
    low = dict(down)
    low["obj_z"] = 0.335 - 0.150
    _, terms_low = reward_v3_seq(low)
    assert terms_low["r_height_hold"] < -0.5


def test_r3_phase2_gates_lowering_on_xy_tolerance():
    inside = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.020,
                           obj_z=0.300, z_dist_m=0.115, z_dist_prev_m=0.130)
    _, t_in = reward_v3_seq(inside)
    assert t_in["r_z_lower"] > 0.0
    assert abs(t_in["r_z_lower"] - R3.w_z_lower * 0.015) < 1e-9
    outside = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.080,
                            obj_z=0.300, z_dist_m=0.115, z_dist_prev_m=0.130)
    _, t_out = reward_v3_seq(outside)
    assert t_out["r_z_lower"] == 0.0, "lowering out of XY tolerance must pay nothing"
    assert t_out["r_invalid_descent"] < 0.0, "descending out of tolerance must be penalised"


def test_r3_phase2_stops_at_the_resting_height():
    # holding the object exactly at the resting height with real pad support pays the dwell term
    at_rest = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010, on_goal_pad=True,
                            obj_z=0.185, z_dist_m=0.0, z_dist_prev_m=0.0)
    _, t_rest = reward_v3_seq(at_rest)
    assert t_rest["r_rest_dwell"] > 0.0
    assert t_rest["r_lower_floor"] == 0.0
    # pushing the object BELOW the pad must be penalised (measured 950/1039 episodes ended with
    # the object 50 mm below the resting height, i.e. pushed through / off the pad)
    pushed = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010, on_goal_pad=True,
                           obj_z=0.135, z_dist_m=0.050, z_dist_prev_m=0.040)
    _, t_push = reward_v3_seq(pushed)
    assert t_push["r_lower_floor"] < 0.0
    assert t_push["r_rest_dwell"] == 0.0
    # the dwell payment is capped: once the episode has been paid out, nothing more is added
    paid_out = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010, on_goal_pad=True,
                             obj_z=0.185, z_dist_m=0.0, z_dist_prev_m=0.0,
                             rest_dwell_paid=R3.rest_dwell_cap)
    _, t_cap = reward_v3_seq(paid_out)
    assert t_cap["r_rest_dwell"] == 0.0


def test_r3_phase3_pays_measured_opening_only_on_support():
    supported = base_features(phase=3, curriculum_kind_id=3, on_goal_pad=True,
                              goal_dist_m=0.010, obj_z=0.185, opening_m=0.040,
                              opening_prev_m=0.030)
    _, t_sup = reward_v3_seq(supported)
    assert t_sup["r_open_progress"] > 0.0
    assert t_sup["r_early_open"] == 0.0
    unsupported = base_features(phase=3, curriculum_kind_id=3, on_goal_pad=False,
                                goal_dist_m=0.010, obj_z=0.300, opening_m=0.040,
                                opening_prev_m=0.030)
    _, t_uns = reward_v3_seq(unsupported)
    assert t_uns["r_open_progress"] == 0.0, "opening without pad support must pay nothing"
    assert t_uns["r_early_open"] < 0.0, "opening without pad support must be penalised"
    # commanding an opening that the fingers did not actually make pays nothing at all
    frozen = dict(supported)
    frozen["opening_m"] = 0.030
    frozen["opening_prev_m"] = 0.030
    _, t_frozen = reward_v3_seq(frozen)
    assert t_frozen["r_open_progress"] == 0.0


def test_r3_holding_still_and_losing_the_grasp():
    still = base_features(phase=1, curriculum_kind_id=1, goal_dist_m=0.060, xy_dist_prev_m=0.060,
                          obj_z=0.335, z_safe_m=0.335, action=np.zeros(ACTION_DIM),
                          action_prev=np.zeros(ACTION_DIM))
    total, terms = reward_v3_seq(still)
    # potentials pay exactly zero for holding a pose; only the tiny effort penalty remains
    assert terms["r_xy_progress"] == 0.0
    assert terms["r_height_hold"] == 0.0
    assert abs(total) < 0.05
    dropped = dict(still)
    dropped.update({"grasp_ok": False, "both_pads_contact": False})
    _, t_drop = reward_v3_seq(dropped)
    assert t_drop["r_grasp_keep"] < 0.0


def test_r3_terminal_payments_are_environment_gated():
    f = base_features(phase=3, curriculum_kind_id=0, pay_success_bonus=True, pay_release_bonus=False)
    _, terms = reward_v3_seq(f)
    assert terms["success_bonus"] > 0.0 and terms["release_bonus"] == 0.0
    # a release window that the env has NOT measured pays nothing even if the flag is set
    f2 = base_features(phase=3, curriculum_kind_id=0, pay_release_bonus=True, release_ok=False)
    _, terms2 = reward_v3_seq(f2)
    assert terms2["release_bonus"] == 0.0
    f3 = base_features(phase=3, curriculum_kind_id=0, pay_release_bonus=True, release_ok=True)
    _, terms3 = reward_v3_seq(f3)
    assert terms3["release_bonus"] > 0.0
    f4 = base_features(phase=1, curriculum_kind_id=3, pay_curriculum_bonus=True)
    _, terms4 = reward_v3_seq(f4)
    assert terms4["curriculum_bonus"] == pytest.approx(R3.curriculum_bonus)
    assert compute_reward(f4, "r3-seq")[0] == pytest.approx(reward_v3_seq(f4)[0])


# ------------------------------------------------------------------ r4-seq (M2.6D)
def test_r4_xy_potential_is_active_in_every_phase():
    """The measured defect: phase 2 had no XY term, so the object drifted for free."""
    for phase in (0, 1, 2, 3):
        f = base_features(phase=phase, curriculum_kind_id=2, goal_dist_m=0.080,
                          xy_dist_prev_m=0.100, obj_z=0.300, z_ref_m=0.300,
                          z_dist_m=0.115, z_dist_prev_m=0.115, on_goal_pad=False)
        _, closer = reward_v4_seq(f)
        f2 = dict(f)
        f2.update({"goal_dist_m": 0.120, "xy_dist_prev_m": 0.100})
        _, farther = reward_v4_seq(f2)
        assert closer["r_xy_progress"] > 0.0, phase
        assert farther["r_xy_progress"] < 0.0, phase
    # moving closer pays exactly w_xy_all times the distance closed
    assert closer["r_xy_progress"] == pytest.approx(R4.w_xy_all * 0.020)


def test_r4_height_hold_cannot_be_escaped_by_climbing():
    """The measured defect: an ABSOLUTE |z - z_safe| penalty paid the policy to climb."""
    base = dict(phase=1, curriculum_kind_id=1, goal_dist_m=0.050, xy_dist_prev_m=0.050,
                z_ref_m=0.300)
    at_ref = base_features(**base, obj_z=0.300, z_dist_m=0.115, z_dist_prev_m=0.115)
    _, t_ref = reward_v4_seq(at_ref)
    climbed = base_features(**base, obj_z=0.420, z_dist_m=0.235, z_dist_prev_m=0.235)
    _, t_up = reward_v4_seq(climbed)
    sunk = base_features(**base, obj_z=0.240, z_dist_m=0.055, z_dist_prev_m=0.055)
    _, t_down = reward_v4_seq(sunk)
    assert t_ref["r_height_hold"] == 0.0
    assert t_up["r_height_hold"] == 0.0, "climbing must earn nothing"
    assert t_down["r_height_hold"] < 0.0, "sinking must be a cost"
    # and climbing must not be worth more than holding, term by term
    assert t_up["total"] <= t_ref["total"] + 1e-9


def test_r4_descent_stops_at_contact():
    above = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010, on_goal_pad=False,
                          obj_z=0.230, z_dist_m=0.045, z_dist_prev_m=0.060,
                          z_ref_m=0.300)
    _, t_above = reward_v4_seq(above)
    assert t_above["r_z_lower"] > 0.0
    assert t_above["r_contact_hold"] == 0.0
    # the same descent, but the object is now resting on the pad: descent pays NOTHING and the
    # capped contact-hold payment takes over
    touching = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010, on_goal_pad=True,
                             obj_z=0.187, z_dist_m=0.002, z_dist_prev_m=0.017, speed_mps=0.01,
                             tilt_deg=2.0)
    _, t_touch = reward_v4_seq(touching)
    assert t_touch["r_z_lower"] == 0.0, "descent must stop paying at contact"
    assert t_touch["r_contact_hold"] > 0.0
    # tilted or still moving on the pad: no contact-hold payment
    for over in ({"tilt_deg": 25.0}, {"speed_mps": 0.30}):
        bad = dict(touching)
        bad.update(over)
        _, t_bad = reward_v4_seq(base_features(**bad))
        assert t_bad["r_contact_hold"] == 0.0, over
    # the payment is capped per episode
    capped = dict(touching)
    capped["contact_hold_paid"] = R4.contact_hold_cap
    _, t_cap = reward_v4_seq(base_features(**capped))
    assert t_cap["r_contact_hold"] == 0.0


def test_r4_release_requires_support_upright_and_still():
    good = base_features(phase=3, curriculum_kind_id=3, on_goal_pad=True, goal_dist_m=0.010,
                         obj_z=0.186, tilt_deg=3.0, speed_mps=0.01,
                         opening_m=0.040, opening_prev_m=0.030)
    _, t_good = reward_v4_seq(good)
    assert t_good["r_open_progress"] > 0.0 and t_good["r_early_open"] == 0.0
    for over in ({"on_goal_pad": False}, {"tilt_deg": 30.0}, {"speed_mps": 0.30}):
        bad = dict(over)
        _, t_bad = reward_v4_seq(base_features(**(dict(
            phase=3, curriculum_kind_id=3, on_goal_pad=True, goal_dist_m=0.010, obj_z=0.186,
            tilt_deg=3.0, speed_mps=0.01, opening_m=0.040, opening_prev_m=0.030) | bad)))
        assert t_bad["r_open_progress"] == 0.0, over
        assert t_bad["r_early_open"] < 0.0, over


def test_r4_is_registered_and_keeps_r3():
    from z1_reward import REWARD_VERSIONS
    assert "r4-seq" in REWARD_VERSIONS and "r3-seq" in REWARD_VERSIONS
    f = base_features(phase=2, curriculum_kind_id=2, goal_dist_m=0.010)
    a, _ = compute_reward(f, "r4-seq")
    b, _ = reward_v4_seq(f)
    assert a == pytest.approx(b)


def test_feasibility_clamp_prevents_the_measured_arm_runaway():
    """Measured defect: a saturated action dragged the arm out of range (margin -> 0.000 rad,
    IK error -> 34 mm) and the object 160 mm off the goal.  With the clamp the command is held."""
    # exactly the saturated corner the measured traces showed (see
    # results/z1_runs/m26d_calibration.json): away in -y, up in +z, and the wrist rotations that
    # actually drove the joints to their limits
    a = np.array([0.0, -1.0, 1.0, -0.7, -1.0, -0.85, -1.0], dtype=np.float32)

    def run(clamped: bool):
        # the clamp is OPT-IN (it measurably changes the behaviour of every inherited
        # checkpoint), so the two arms differ only in this flag
        env = Z1PickPlaceEnv(stage=4, domain_randomisation=True, reward_version="r4-seq",
                             phase_conditioning=True, ik_feasibility_clamp=bool(clamped))
        env.reset(seed=20000, options={"stage": 4, "init": "grasp_lower",
                                       "domain_randomisation": True})
        margins, xy, ikerr = [], [], []
        for _ in range(30):
            obs, rew, term, trunc, info = env.step(a)
            margins.append(float(info["ik_joint_margin_rad"]))
            xy.append(1000.0 * float(info["goal_dist_m"]))
            ikerr.append(1000.0 * float(info["ik_pos_error_m"]))
            if term or trunc:
                break
        out = {"margin_min": min(margins), "xy_max": max(xy), "ikerr_max": max(ikerr),
               "clamped_steps": int(info["ik_clamped_steps"])}
        env.close()
        return out

    off, on = run(False), run(True)
    assert off["margin_min"] < 0.02, "the unclamped run must reproduce the joint-limit runaway"
    assert off["ikerr_max"] > 5.0, "the unclamped run must show the measured IK error blow-up"
    assert on["margin_min"] >= 0.02, "the clamp must keep the arm inside its joint range"
    assert on["clamped_steps"] > 0, "the clamp must engage on this command"
    assert on["ikerr_max"] <= off["ikerr_max"], "the clamp must not make the IK error worse"
    assert on["xy_max"] <= off["xy_max"] + 1e-9, "the clamp must not increase the object's drift"


# ------------------------------------------------------------------ env / curriculum
def test_phase_conditioned_observation_is_the_42d_block_plus_one_hot():
    env46 = seq_env()
    env42 = Z1PickPlaceEnv(stage=4, domain_randomisation=False)
    obs42, _ = env42.reset(seed=3)
    obs46, info = env46.reset(seed=3, options={"stage": 4, "init": "original"})
    assert obs42.shape == (OBS_DIM,) and obs46.shape == (OBS_DIM_SEQ,)
    assert np.array_equal(obs46[:OBS_DIM], obs42), "the 42-D block must be unchanged"
    assert np.array_equal(obs46[OBS_DIM:], phase_one_hot(PHASE_TRANSPORT))
    assert info["phase"] == PHASE_TRANSPORT


def test_cmd_box_is_the_union_of_the_object_and_goal_boxes():
    env = seq_env()
    env.reset(seed=0, options={"stage": 4, "init": "original"})
    obj = np.asarray(env.obj_start, dtype=float)
    goal = np.asarray(env.goal_xy, dtype=float)
    # the box must contain both the object-centred box (the historical one) and the goal box,
    # otherwise the curriculum resets (which start at the goal) would be clipped
    assert np.all(env.cmd_lo <= np.array([obj[0] - 0.30, obj[1] - 0.26, 0.02]) + 1e-12)
    assert np.all(env.cmd_hi >= np.array([obj[0] + 0.22, obj[1] + 0.26, obj[2] + 0.34]) - 1e-12)
    assert np.all(env.cmd_lo <= np.array([goal[0] - 0.30, goal[1] - 0.26, 0.02]) + 1e-12)
    assert np.all(env.cmd_hi >= np.array([goal[0] + 0.22, goal[1] + 0.26,
                                          env.goal_rest_z + 0.34]) - 1e-12)


@pytest.mark.parametrize("kind", [n for n in CURRICULUM_NAMES if n != "full"])
def test_curriculum_resets_build_a_real_grasp(kind):
    env = seq_env()
    for seed in (0, 1, 2):
        obs, info = env.reset(seed=seed, options={"stage": 4, "init": kind})
        st = env._status()
        assert info["curriculum"] == kind
        assert obs.shape == (OBS_DIM_SEQ,)
        assert bool(st["both_pads_contact"]), "%s seed %d did not form a grip" % (kind, seed)
        assert min(st["pad_force"]) > 0.2, st["pad_force"]
        state = info["curriculum_state"]
        assert state["draw_z"] > 0.0
        # the jaw really holds the object: five closed-jaw stationary steps keep it
        hold = np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32)
        for _ in range(5):
            env.step(hold)
            assert bool(env._status()["both_pads_contact"])


def test_release_curriculum_starts_from_verified_real_contact():
    """M2.6D: release must be learned from a real post-lowering CONTACT state."""
    env = seq_env(reward_version="r4-seq")
    contacts = 0
    for seed in range(6):
        obs, info = env.reset(seed=seed, options={"stage": 4, "init": "grasp_release",
                                                   "domain_randomisation": True})
        st = env._status()
        assert info["phase"] == PHASE_RELEASE
        assert bool(st["both_pads_contact"]), "the object must still be gripped"
        assert min(st["pad_force"]) > 0.2
        if bool(st["on_goal_pad"]):
            contacts += 1
            assert abs(float(st["obj_pos"][2]) - env.goal_rest_z) <= 0.015
    assert contacts == 6, "every release reset must verify real pad contact (%d/6)" % contacts


def test_curriculum_reset_phases_and_heights():
    env = seq_env()
    for kind, phase in (("grasp_xy", PHASE_ALIGN), ("grasp_lower", PHASE_LOWER),
                        ("grasp_release", PHASE_RELEASE)):
        obs, info = env.reset(seed=5, options={"stage": 4, "init": kind})
        assert info["phase"] == phase, (kind, info["phase"])
        z_rel = info["curriculum_state"]["z_above_rest_m"]
        if kind == "grasp_release":
            assert abs(z_rel) < 0.02, z_rel          # resting on the pad
        elif kind == "grasp_xy":
            assert z_rel > 0.15, z_rel               # carried well above the pad
        else:
            assert 0.01 < z_rel < 0.34, z_rel        # drawn above the pad, sag included


def test_object_qpos_is_never_written_inside_the_episode():
    env = seq_env()
    for kind in ("full", "grasp_xy", "grasp_lower", "grasp_release"):
        env.reset(seed=11, options={"stage": 4, "init": kind})
        before = env.object_qpos_writes
        for _ in range(6):
            env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        assert env.object_qpos_writes == before, "step() wrote the object qpos in %s" % kind
        assert env.object_qpos_writes_in_step == 0


def test_terminal_conditions_each_break_independently():
    env = seq_env()
    env.reset(seed=0, options={"stage": 4, "init": "full"})
    env.step(np.zeros(ACTION_DIM, dtype=np.float32))
    st = dict(env._status())
    st.update({"released": True, "pad_clear": True, "on_goal_pad": True,
               "goal_dist": 0.010, "tilt_deg": 2.0, "speed": 0.001, "ang_speed": 0.01})
    st["obj_pos"] = np.array([st["obj_pos"][0], st["obj_pos"][1], env.goal_rest_z])
    env._release_clear_steps = env._release_settle_steps()
    env._release_early = False
    good = env._terminal_conditions(st)
    assert all(good.values()), good
    breakers = {
        "object_at_goal_xy": {"goal_dist": 10.0 * GOAL_TOL_XY_M},
        "object_height_ok": {"obj_pos": np.array([st["obj_pos"][0], st["obj_pos"][1],
                                                  env.goal_rest_z + 0.05])},
        "attitude_ok": {"tilt_deg": 89.0},
        "object_supported": {"on_goal_pad": False},
        "jaws_open": {"released": False},
        "load_released": {"pad_clear": False},
        "motion_settled": {"speed": 1.0},
    }
    for key, over in breakers.items():
        st2 = dict(st)
        st2.update(over)
        cond = env._terminal_conditions(st2)
        assert cond[key] is False, key
        assert not all(cond.values()), key
    env._release_clear_steps = 0
    assert env._terminal_conditions(st)["settle_window_complete"] is False


def test_finger_opening_calibration_round_trips():
    env = seq_env()
    for target in (0.010, 0.022, 0.040):
        q = env._finger_q_for_opening(target)
        env.data.qpos[env.finger_qadr[0]] = -q
        env.data.qpos[env.finger_qadr[1]] = +q
        assert env.jaw_opening() == pytest.approx(target, abs=1e-9)
    assert env._finger_q_for_opening(-1.0) == pytest.approx(FINGER_MAX_RAD)
