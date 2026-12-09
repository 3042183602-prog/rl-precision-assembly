"""Gymnasium environment for the ZERITH-H1 peg-in-hole precision-assembly MDP.

Design decisions that differ from the earlier M2.2 script (documented because they
are the substance of this thesis stage):

* 6-D Cartesian action (dx,dy,dz,droll,dpitch,dyaw) resolved by damped
  least-squares IK. The earlier M2.2 env used 8-D joint-target deltas; the task
  book requires an end-effector 6-DOF incremental action space.
* 6-D contact wrench observation (force + moment, tool frame) aggregated from
  the real contact solver, exposed as the six-axis F/T sensor interface.
* Geometric success criterion (bore mouth plane, measured bore radius, peg shaft
  radius and peg axis tilt), not a bare insertion-depth threshold.
* Peg is held at reset by the documented locking-grasp weld (peg_held_at_reset
  in every m2_2_1 config), so the task is search -> coarse align -> fine insert
  rather than pick-and-place plus insertion.
* Scene XML is generated once and then REUSED (build_if_missing=False by
  default), because regenerating it per env process would race under
  SubprocVecEnv and would rewrite scene files during a rollout.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import spec
from .perception import AssemblyPerception, RgbSegmentationVision
from .rewards import RState, make_reward

_PKG = Path(__file__).resolve().parent
_REPO = _PKG.parent
_SCRIPTS = _REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from build_peg_in_hole_scene import build, PROJECT_ROOT  # noqa: E402
from m2_2_grasp_scene import (deactivate_weld, load_grasp_model,  # noqa: E402
                              weld_relative_pose)
from m2_2_kinematics import R_TOP, TOOL_OFFSET, RightArmKinematics  # noqa: E402
from m2_2_servo import TipServo  # noqa: E402


# --------------------------------------------------------------------------- math helpers
def rotvec_to_mat(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=float)
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def activate_weld_compat(model, data, eq_id: int = 0) -> bool:
    """Version-safe locking-grasp weld activation.

    MuJoCo 3.x exposes 11 eq_data columns for a weld (anchor, relpose, torquescale)
    while 4.x adds a 12th flag. The upstream M2.2 helper writes column 11
    unconditionally, which raises IndexError on 3.x, so the layout is chosen from
    the actual array shape here. The relative pose is captured at call time, which
    is what makes the weld zero-error.
    """
    _, _, rel_pos, rel_quat = weld_relative_pose(model, data, eq_id=eq_id)
    model.eq_data[eq_id, 0:3] = 0.0
    model.eq_data[eq_id, 3:6] = rel_pos
    model.eq_data[eq_id, 6:10] = rel_quat
    model.eq_data[eq_id, 10] = 1.0
    if model.eq_data.shape[1] > 11:
        model.eq_data[eq_id, 11] = 0.0
    mujoco.mj_forward(model, data)
    data.eq_active[eq_id] = 1
    return True


def _rotation_error_rotvec(R_cur, R_target) -> np.ndarray:
    """Rotation vector (axis*angle, world frame) taking R_cur onto R_target."""
    dR = np.asarray(R_target, dtype=float) @ np.asarray(R_cur, dtype=float).T
    tr = float(np.trace(dR))
    ang = math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))
    if ang < 1e-9:
        return np.zeros(3)
    ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.zeros(3)
    return ax / n * ang


def level_config(level: str, variant: str = "chamfer") -> Path:
    return PROJECT_ROOT / "config" / "m2_2_1" / ("%s_%s.yaml" % (level, variant))


def level_scene(level: str, variant: str = "chamfer") -> Path:
    return PROJECT_ROOT / "assets" / "scenes" / ("m2_2_1_%s_%s.xml" % (level, variant))


def ensure_scene(level: str, variant: str = "chamfer", build_if_missing: bool = True) -> Path:
    """Return the scene path, generating it only when absent."""
    p = level_scene(level, variant)
    if p.exists():
        return p
    if not build_if_missing:
        raise FileNotFoundError("scene %s missing and build disabled" % p)
    cfg = level_config(level, variant)
    if not cfg.exists():
        raise FileNotFoundError("level config %s missing" % cfg)
    build(cfg)
    return p


# --------------------------------------------------------------------------- env config
@dataclass
class EnvConfig:
    level: str = "L0"
    variant: str = "chamfer"
    max_steps: int = 150
    obs_vision: bool = False
    vision_camera: str = "peg_in_hole_assembly"
    start_height_m: float = 0.070       # peg tip above the bore mouth at reset
    ik_iters: int = 60
    ik_pos_tol: float = 1.0e-3
    ik_rot_tol: float = 5.0e-3
    seed: int | None = None
    # domain randomisation (see dr.py); None = no randomisation
    dr: Any = None
    # curriculum: tighten the success requirement while the stage is early
    require_depth_m: float | None = None
    settle_steps: int = 0                # extra zero-action steps after reset
    render_mode: str | None = None
    reward_version: str = "R5"           # R1..R5, see h1_assembly/rewards.py
    collect_states: bool = False         # record every RState for offline reward replay
    obs_mask: tuple = ()                 # observation blocks to zero, for ablation


class H1AssemblyEnv(gym.Env):
    """6-DOF end-effector peg-in-hole env on the ZERITH-H1 digital twin."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": spec.CONTROL_HZ}

    def __init__(self, cfg: EnvConfig | None = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = EnvConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(cfg, k, v)
        self.cfg = cfg
        self.level = cfg.level
        self.variant = cfg.variant
        self.max_steps = int(cfg.max_steps)
        self.render_mode = cfg.render_mode

        scene = ensure_scene(self.level, self.variant)
        self.scene_path = str(scene)
        self.model = load_grasp_model(scene)
        self.data = mujoco.MjData(self.model)
        self.ik = RightArmKinematics(self.model)
        self.perc = AssemblyPerception(self.model, self.data, self.level)

        ts = float(self.model.opt.timestep)
        self.substeps = max(1, int(round((1.0 / spec.CONTROL_HZ) / ts)))

        # Arm home pose, taken from the project's own M2.2.1 expert: the tool is
        # vertical in the R_TOP sense (tool x points down). Using the identity
        # rotation instead drives the wrist against its joint limit and the tool
        # cannot descend while staying vertical.
        q0 = np.zeros(7)
        res = self.ik.solve_tip(np.array([0.52, 0.06, 0.545]), R_TOP, q0, max_iter=800)
        self.q_home = np.asarray(res.q, dtype=float).copy()
        self._reset_hold_orientation(self.q_home)

        # The M2.2 TipServo supplies (a) a joint-space integral hold on the torso /
        # neck / legs, without which the tool sags ~8 mm under arm load and the IK
        # cannot see it, and (b) multi-seed feasible IK that avoids the redundant
        # arm jumping solution branches between steps.
        self.servo = TipServo(self.model, self.data, self.ik,
                              gripper_open=(0.0, 0.0), gripper_closed=(-0.040, 0.040))

        self.vision = None
        if cfg.obs_vision:
            self.vision = RgbSegmentationVision(self.model, self.data, self.perc,
                                               camera=cfg.vision_camera)
        vdim = self.vision.dim if self.vision is not None else 0
        self._obs_dim = spec.ObsLayout(vision=vdim).total_dim
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self._obs_dim,),
                                            dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(spec.ACTION_DIM,), dtype=np.float32)

        self._step_count = 0
        self._prev_action = np.zeros(spec.ACTION_DIM)
        self._prev_potential = 0.0
        self._weld_active = False
        self._episode = {"success": False, "term_reason": "init"}
        self.reward_cfg = spec.RewardConfig()
        self.reward = make_reward(cfg.reward_version)
        self.reward_breakdown: dict = {}
        self.trajectory: list = []
        self._frozen_pose = None
        self._peg_radius_nominal = self.perc.peg_radius_m()
        # Snapshot the compiled contact friction so EVERY reset can restore it. An
        # episode with friction DR used to leave its last sampled mu on the geoms, so a
        # later "fixed friction" episode silently inherited it: another order-dependent
        # leak, caught by the M4.4 independence audit.
        self._friction_nominal = {
            int(g): float(self.model.geom_friction[g][0])
            for g in list(self.perc.peg_geom_ids) + list(self.perc.hole_geom_ids)}
        self._renderer = None
        self.ik_tool_offset = float(TOOL_OFFSET)
        self._last_step_motion = 0.0
        # Persistent joint target. Re-baselining on the measured position every step
        # (q_cmd = q_now + dq) makes the controller command "where you already are", so a
        # soft servo can ratchet downwards: measured on this arm, a zero-action hold
        # drifted the shoulder 4.8 deg in 7.5 s and the peg tilted 0.02 -> 6.33 deg while
        # actuator force stayed under 0.6% of its range. A persistent target lets the
        # position servo produce a restoring torque instead of chasing the sag.
        self._q_cmd = np.zeros(7)
        # Joint-space integral that removes the position servo's steady-state sag.
        # With a persistent target the drift dropped from 4.8 deg to 0.34 deg but a
        # residual sag remained (peg tilt 0.844 deg vs the 0.573 deg L4 budget), which
        # is exactly the torque/stiffness offset an integrator nulls.
        self._q_int = np.zeros(7)
        # Cartesian command state (the pose the policy believes it commands) and the
        # PI integral that removes the servo's steady-state error
        self._cart_cmd = np.zeros(3)
        self._cart_R_cmd = np.eye(3)
        self._cart_int = np.zeros(3)
        self._cart_int_rot = np.zeros(3)
        self._track_err = 0.0

    # ------------------------------------------------------------------ setup
    def _reset_hold_orientation(self, q=None):
        """Fix the reference tool pose used for every IK target.

        The peg is welded at q_home, so the orientation the IK is asked to hold
        must be the q_home orientation; and that orientation must be the R_TOP
        vertical grasp the validated M2.2.1 expert uses.
        """
        if q is not None:
            self.data.qpos[self.ik.qadr] = np.asarray(q, dtype=float)
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        tip, R = self.ik.tip_pose(self.data)
        # hold the *requested* vertical orientation, not whatever the FK reports
        self._R_hold = np.asarray(R_TOP, dtype=float).copy()
        self._tip_home = np.asarray(tip, dtype=float).copy()

    def _place_peg_in_gripper(self):
        """Write the peg free-joint state so it sits exactly where the weld expects.

        Needed after teleporting the arm: otherwise the weld starts 0.2 m violated
        and the constraint yanks the peg out of the grasp.
        """
        tip, R_tip = self.ik.tip_pose(self.data)
        qadr = int(self.model.jnt_qposadr[int(self.model.joint("peg_free").id)])
        self.data.qpos[qadr:qadr + 3] = tip - np.array([0.0, 0.0, spec.GRIP_ABOVE_CENTRE_M])
        self.data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _pose_arm(self, q, steps: int = 0):
        self.data.qpos[self.ik.qadr] = np.asarray(q, dtype=float)
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._apply_hold_ctrl()
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def _apply_hold_ctrl(self, q_cmd=None):
        if q_cmd is None:
            q_cmd = self.ik.current_q(self.data)
        self.servo.apply_q(np.asarray(q_cmd, dtype=float))

    def _set_qpos_from_q(self, q_cmd):
        self.servo.apply_q(np.asarray(q_cmd, dtype=float))

    def _arm_q(self) -> np.ndarray:
        return self.ik.current_q(self.data)

    def _arm_qd(self) -> np.ndarray:
        return np.asarray(self.data.qvel[self.ik.dofs], dtype=float).copy()

    # ------------------------------------------------------------------ domain randomisation
    def _sample_dr(self, rng) -> dict:
        """Sample one episode's randomised physical/initial conditions."""
        p = {"lateral_xy": np.zeros(2), "tilt_deg": 0.0, "yaw_deg": 0.0,
             "peg_radius_scale": 1.0, "friction": None, "start_height_m": self.cfg.start_height_m}
        dr = self.cfg.dr
        if dr is None:
            return p
        d = dr.as_dict() if hasattr(dr, "as_dict") else dict(dr)
        if not d.get("enabled", True):
            return p
        lo, hi = d.get("lateral_offset_m", [0.0, 0.0])
        r = float(rng.uniform(lo, hi))
        th = float(rng.uniform(0.0, 2.0 * math.pi))
        p["lateral_xy"] = np.array([r * math.cos(th), r * math.sin(th)])
        p["tilt_deg"] = float(rng.uniform(*d.get("tilt_deg", [0.0, 0.0])))
        p["yaw_deg"] = float(rng.uniform(*d.get("yaw_deg", [0.0, 0.0])))
        p["peg_radius_scale"] = 1.0 + float(rng.uniform(*d.get("peg_diameter_tol_frac", [0.0, 0.0])))
        fmu = d.get("friction")
        if fmu is not None:
            p["friction"] = float(rng.uniform(*fmu))
        p["start_height_m"] = float(rng.uniform(*d.get("start_height_m",
                                                   [self.cfg.start_height_m] * 2)))
        return p

    def _apply_dr_physics(self, p):
        """Apply part tolerance and friction to the compiled model for this episode."""
        g = next(iter(self.perc.peg_geom_ids))
        self.model.geom_size[g][0] = self._peg_radius_nominal * float(p["peg_radius_scale"])
        # Restore the compiled friction first, so an episode that does NOT randomise
        # friction truly runs at the baseline value regardless of what ran before it.
        for gg, mu0 in self._friction_nominal.items():
            self.model.geom_friction[gg][0] = mu0
        if p.get("friction") is not None:
            mu = float(p["friction"])
            for gg in list(self.perc.peg_geom_ids) + list(self.perc.hole_geom_ids):
                self.model.geom_friction[gg][0] = mu

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = dict(options or {})
        rng = self.np_random
        if seed is None and self.cfg.seed is not None and self._step_count == 0:
            pass

        p = self._sample_dr(rng)
        if "dr_override" in options:
            p.update(options["dr_override"])
        self._apply_dr_physics(p)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0
        self.data.eq_active[:] = False
        self.data.qfrc_applied[:] = 0.0
        # Clear the controller history BEFORE the start pose is built: the torso
        # hold integrator, the accepted IK branch and the finger hold are all
        # integrals of past episodes, and leaving them set makes this episode's
        # initial state a function of the episode ORDER (M4.4 independence audit).
        self.servo.reset_state()

        # 1) put the arm at the start pose ABOVE THE BORE first, then write the peg
        #    into the gripper there and weld it.
        #    Writing the peg at the peg-holder instead (like the M2.2 pick task) makes
        #    the welded peg collide with the holder block, and the resulting constraint
        #    fight drags the arm 35-77 mm off target -- measured, see the notes.
        mouth = self.perc.hole_mouth_z
        target_tip = np.array([self.perc.hole_axis_xy[0] + p["lateral_xy"][0],
                               self.perc.hole_axis_xy[1] + p["lateral_xy"][1],
                               mouth + p["start_height_m"] + spec.TIP_TO_PEG_BOTTOM_M])
        R_target = self._R_hold
        if p["yaw_deg"] or p["tilt_deg"]:
            R_target = rotvec_to_mat(np.radians([p["tilt_deg"], 0.0, p["yaw_deg"]])) @ self._R_hold
        self._pose_arm(self.q_home)
        self.servo.ik_q = np.asarray(self.q_home, dtype=float).copy()
        res = self.servo._solve_feasible(target_tip, R_target)
        self._pose_arm(res.q, steps=0)
        self._place_peg_in_gripper()
        mujoco.mj_forward(self.model, self.data)
        activate_weld_compat(self.model, self.data, 0)
        self._weld_active = True
        self._place_peg_in_gripper()
        self.servo.apply_q(res.q)
        # settle the weld and the posture reference, then NULL the static load error
        # with measured feedback: the position servos sag several mm under the
        # extended arm, so an open-loop IK command alone leaves the peg off-axis.
        self.servo.physics(0.10)
        start_err = self._feedforward_converge(target_tip, R_target, iters=5, settle=0.10)
        self._start_track_err = float(start_err)
        self._reset_cartesian_state()
        # seed the persistent joint target and the integral from the settled pose
        self._q_cmd = self._arm_q().copy()
        self._q_int = np.zeros(7)
        for _ in range(self.cfg.settle_steps):
            self._substep()

        self._step_count = 0
        self._prev_action = np.zeros(spec.ACTION_DIM)
        self.reward.reset(self.reward_state(np.zeros(spec.ACTION_DIM)))
        self.trajectory = []
        self._episode = {"success": False, "term_reason": "running", "dr": _jsonable(p)}
        obs = self._obs()
        return obs, {"dr": _jsonable(p), "level": self.level,
                     "bore_radius_m": self.perc.bore_radius_m,
                     "peg_radius_m": self.perc.peg_radius_m(),
                     "radial_clearance_m": self.perc.radial_clearance_m()}

    # ------------------------------------------------------------------ reward
    def reward_state(self, action, force_norm: float = 0.0, peak_force: float = 0.0,
                     penetration_m: float = 0.0, success: bool = False,
                     term_reason: str = "running", terminated: bool = False,
                     truncated: bool = False) -> RState:
        """Assemble the reward input from measured quantities only."""
        tip_z = float(self.perc.peg_tip()[2])
        mouth = self.perc.hole_mouth_z
        return RState(
            lateral_m=self.perc.lateral_m(),
            tilt_deg=self.perc.tilt_deg(),
            depth_m=float(max(0.0, mouth - tip_z)),
            raw_depth_m=self.perc.raw_depth_m(),
            height_m=float(max(0.0, tip_z - mouth)),
            in_bore=self.perc.in_bore(),
            usable_depth_m=self.perc._usable_depth(),
            force_n=float(force_norm),
            peak_force_n=float(peak_force),
            penetration_m=float(penetration_m),
            action=np.asarray(action, dtype=float),
            prev_action=np.asarray(self._prev_action, dtype=float),
            success=bool(success),
            terminated=bool(terminated),
            truncated=bool(truncated),
            term_reason=str(term_reason),
        )

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        p = self.perc
        q = self._arm_q()
        qd = self._arm_qd()
        pos_err = p.pos_error_hole_frame()
        rot_err = p.rot_error_rotvec()
        wr = p.wrench_tool()
        pv = p.peg_vel()
        scal = np.array([p.lateral_m(), p.tilt_rad(), p.depth_m()])
        blocks = {
            "q_pos": q * spec.OBS_SCALE["q_pos"],
            "q_vel": qd * spec.OBS_SCALE["q_vel"],
            "pos_err": pos_err * spec.OBS_SCALE["pos_err"],
            "rot_err": rot_err * spec.OBS_SCALE["rot_err"],
            "wrench": wr * spec.OBS_SCALE["wrench"],
            "peg_vel": pv * spec.OBS_SCALE["peg_vel"],
            "scalars": scal * spec.OBS_SCALE["scalars"],
        }
        # Ablation support: a masked block is zeroed, never removed, so the declared
        # observation dimension stays constant and a policy can still be evaluated.
        for name in getattr(self.cfg, "obs_mask", ()) or ():
            if name in blocks:
                blocks[name] = np.zeros_like(blocks[name])
        parts = [blocks[k] for k in ("q_pos", "q_vel", "pos_err", "rot_err", "wrench",
                                     "peg_vel", "scalars")]
        if self.vision is not None:
            vis = self.vision.observe() * spec.OBS_SCALE["vision"]
            if "vision" in (getattr(self.cfg, "obs_mask", ()) or ()):
                vis = np.zeros_like(vis)
            parts.append(vis)
        obs = np.concatenate(parts).astype(np.float32)
        if obs.shape[0] != self._obs_dim:
            raise RuntimeError("obs dim %d != declared %d" % (obs.shape[0], self._obs_dim))
        return obs

    # ------------------------------------------------------------------ step
    def _substep(self):
        """Advance one control period, holding non-arm actuators through the servo."""
        self.servo.physics(1.0 / spec.CONTROL_HZ)

    def _reset_cartesian_state(self):
        tip, R = self.ik.tip_pose(self.data)
        self._cart_cmd = np.asarray(tip, dtype=float).copy()
        self._cart_R_cmd = np.asarray(R, dtype=float).copy()
        self._cart_int = np.zeros(3)
        self._cart_int_rot = np.zeros(3)
        self._track_err = 0.0

    def _feedforward_converge(self, target_p, target_R, iters: int = 4, settle: float = 0.10,
                              tol: float = 4.0e-4):
        """Reach a Cartesian target by measuring and cancelling the STATIC offset.

        The H1 position servos have a repeatable load-dependent offset (several mm at
        full reach). A feedback loop around that offset oscillates: the servo lag is
        comparable to one control period, so kp >= 0.3 produces a limit cycle
        (measured). The offset is instead treated as a fixed feed-forward bias:
        aim at target+bias, settle, measure, update bias. Each iteration is a pure
        position command, so there is no feedback gain to destabilise.
        """
        bias = np.zeros(3)
        err = float("inf")
        for _ in range(max(1, int(iters))):
            res = self.ik.solve_tip(np.asarray(target_p, float) + bias,
                                    np.asarray(target_R, float),
                                    self._arm_q(), max_iter=800)
            self._pose_arm(res.q, steps=0)
            self._place_peg_in_gripper()
            self.servo.apply_q(np.asarray(res.q, float))
            self.servo.physics(settle)
            tip, _ = self.ik.tip_pose(self.data)
            err = float(np.linalg.norm(np.asarray(target_p, float) - tip))
            bias = bias + (np.asarray(target_p, float) - tip)
            # keep the grasp consistent with wherever the arm actually is
            self._place_peg_in_gripper()
            activate_weld_compat(self.model, self.data, 0)
            if err < tol:
                break
        return err

    def _jacobian_step(self, dpos, drot, period: float | None = None) -> float:
        """Resolved-rate (Jacobian) Cartesian step: the action->motion link.

        Why not numerical IK for the step: measured on this arm, `ik.solve_tip` can
        report a residual of 0.03 mm while the returned joint vector actually moves
        the tool -9.4 mm in z and +4.8 mm in x (a different IK branch). Applying that
        solution made a pure "descend" command drift 15 mm sideways, which is what the
        round-1 policy saw as an unlearnable action space.

        A resolved-rate step cannot jump branches: it linearises about the CURRENT pose
        and takes a damped least-squares step, so a small commanded motion produces a
        small joint change in the correct direction.

        Returns the achieved tool displacement magnitude [m].
        """
        period = 1.0 / spec.CONTROL_HZ if period is None else float(period)
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        tip_before, _ = self.ik.tip_pose(d)
        nv = m.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, self.ik.body_id)
        R = np.asarray(d.body(self.ik.body_id).xmat, dtype=float).reshape(3, 3)
        r_off = R @ np.array([self.ik_tool_offset, 0.0, 0.0])
        S = np.array([[0.0, -r_off[2], r_off[1]],
                      [r_off[2], 0.0, -r_off[0]],
                      [-r_off[1], r_off[0], 0.0]])
        cols = self.ik.dofs
        Jp = jacp[:, cols] - S @ jacr[:, cols]
        Jr = jacr[:, cols]
        J = np.vstack([Jp, Jr])                       # 6 x 7
        err = np.concatenate([np.asarray(dpos, dtype=float), np.asarray(drot, dtype=float)])
        # damped least squares: dq = J^T (J J^T + lam^2 I)^-1 err
        lam2 = spec.JAC_DAMPING ** 2
        A = J @ J.T + lam2 * np.eye(6)
        dq = J.T @ np.linalg.solve(A, err)
        # keep every joint inside its range with a margin, and bound the step
        lo = self.ik.lo + 0.005
        hi = self.ik.hi - 0.005
        q_now = self._arm_q()
        # Integrate onto the PERSISTENT target so the servo fights the drift instead of
        # chasing it. Anti-windup: if a joint has fallen further behind the target than
        # MAX_Q_LAG_RAD (blocked by contact, or sitting on a limit), re-baseline that
        # joint to the measured position so the command cannot run away.
        if self._q_cmd.shape != q_now.shape:
            self._q_cmd = q_now.copy()
        lag = q_now - self._q_cmd
        self._q_cmd = np.where(np.abs(lag) > spec.MAX_Q_LAG_RAD, q_now, self._q_cmd)
        q_cmd = np.clip(self._q_cmd + dq, lo, hi)
        q_cmd = np.clip(q_cmd, q_now - spec.MAX_JOINT_STEP_RAD, q_now + spec.MAX_JOINT_STEP_RAD)
        self._q_cmd = q_cmd.copy()
        # NOTE: a joint-space integral was tried here and made the drift WORSE
        # (2.75 deg vs 0.84 deg at 150 steps): servo.physics() already applies
        # qfrc_bias gravity compensation on the arm dofs, so an extra integrator fights
        # that compensation instead of cancelling the sag. Removed; the persistent
        # target alone is the minimal fix. Kept as a comment so the next round does not
        # re-derive it.
        q_servo = q_cmd
        self.servo.apply_q(q_servo)
        self.servo.physics(period)
        tip_after, _ = self.ik.tip_pose(d)
        self._last_step_motion = float(np.linalg.norm(tip_after - tip_before))
        return self._last_step_motion

    def _servo_to(self, goal_p, goal_R, max_iter: int = 1, period: float | None = None):
        """Drive the measured tool pose to a Cartesian goal with PI feedback.

        Each iteration: measure, bias the IK target by (kp*err + integral), solve,
        clamp to joint limits, apply, and advance one control period. Returns the
        final measured tracking error so callers can assert the action acted on the
        robot rather than only producing numbers.
        """
        period = 1.0 / spec.CONTROL_HZ if period is None else float(period)
        goal_p = np.asarray(goal_p, dtype=float)
        goal_R = np.asarray(goal_R, dtype=float)
        for _ in range(max(1, int(max_iter))):
            tip, R = self.ik.tip_pose(self.data)
            ep = goal_p - tip
            er = _rotation_error_rotvec(R, goal_R)
            self._cart_int = np.clip(self._cart_int + spec.CART_KI * ep,
                                     -spec.CART_INT_LIMIT_M, spec.CART_INT_LIMIT_M)
            rot_int = np.clip(self._cart_int_rot + spec.CART_KI * er,
                              -spec.CART_INT_LIMIT_RAD, spec.CART_INT_LIMIT_RAD)
            self._cart_int_rot = rot_int
            bias_p = np.clip(spec.CART_KP * ep, -spec.CART_AIM_CLIP_M, spec.CART_AIM_CLIP_M)
            bias_r = np.clip(spec.CART_KP * er + rot_int,
                             -spec.CART_AIM_CLIP_RAD, spec.CART_AIM_CLIP_RAD)
            aim_p = goal_p + bias_p + self._cart_int
            aim_R = rotvec_to_mat(bias_r) @ goal_R
            q_cur = self._arm_q()
            res = self.ik.solve_tip(aim_p, aim_R, q_cur, max_iter=self.cfg.ik_iters,
                                    pos_tol=self.cfg.ik_pos_tol, rot_tol=self.cfg.ik_rot_tol)
            if (not res.success) and res.position_error > 6.0e-3:
                # unreachable: hold the current joint target instead of jumping branches
                self.servo.apply_q(q_cur)
            else:
                q_cmd = np.clip(np.asarray(res.q, dtype=float),
                                self.ik.lo + 0.005, self.ik.hi - 0.005)
                self.servo.apply_q(q_cmd)
            self.servo.physics(period)
        tip, _ = self.ik.tip_pose(self.data)
        self._track_err = float(np.linalg.norm(goal_p - tip))
        return self._track_err

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).reshape(spec.ACTION_DIM), -1.0, 1.0)
        self._step_count += 1

        # The policy integrates a Cartesian COMMAND; the PI outer loop then makes the
        # measured tool pose follow it. The command state is what makes the action
        # semantics well defined on a servo that sags under load.
        dpos = a[:3] * spec.ACTION_POS_SCALE_M
        drot = a[3:] * spec.ACTION_ROT_SCALE_RAD
        # The action is an INCREMENT FROM THE MEASURED pose, not from a command
        # accumulator: accumulating would let the command run away from what the soft
        # servos can follow, and the policy would be rewarded for a virtual motion.
        tip_now, R_now = self.ik.tip_pose(self.data)
        self._cart_cmd = np.asarray(tip_now, dtype=float) + dpos
        self._cart_R_cmd = rotvec_to_mat(drot) @ np.asarray(R_now, dtype=float)
        # realised by a resolved-rate joint step (see _jacobian_step for why not IK)
        self._jacobian_step(dpos, drot)
        track_err = float(np.linalg.norm(np.asarray(tip_now) + dpos
                                         - self.ik.tip_pose(self.data)[0]))

        force_norm = self.perc.contact_force_norm()
        peak_force = self.perc.peak_point_force()
        max_pen = self.perc.max_penetration_m()

        success = self.perc.success()
        depth_raw = self.perc.raw_depth_m()
        tilt_deg = self.perc.tilt_deg()
        peg_tip = self.perc.peg_tip()
        tip_dev = float(np.linalg.norm(peg_tip - self.ik.tip_pose(self.data)[0]))

        # Termination is resolved BEFORE the reward is computed: the reward needs to
        # know whether this step succeeded, and which ending it was.
        terminated = False
        truncated = False
        reason = "running"
        if not np.isfinite(self.data.qpos).all():
            terminated, reason = True, "nonfinite"
        elif success:
            terminated, reason = True, "success"
        elif force_norm > spec.TERM_FORCE_LIMIT_N:
            terminated, reason = True, "unsafe_force"
        elif tilt_deg > spec.TERM_TILT_DEG:
            terminated, reason = True, "tilt_collapse"
        elif tip_dev > spec.TERM_PEG_DROP_DIST_M:
            terminated, reason = True, "peg_lost"
        elif depth_raw > self.perc._usable_depth() + spec.DEPTH_OVERSHOOT_LIMIT_M:
            terminated, reason = True, "depth_overshoot"
        elif max_pen > spec.TERM_PENETRATION_M:
            terminated, reason = True, "penetration"
        elif self._step_count >= self.max_steps:
            truncated, reason = True, "timeout"

        st = self.reward_state(a, force_norm, peak_force, max_pen, success, reason,
                               terminated, truncated)
        reward, breakdown = self.reward.step(st)
        self.reward_breakdown = dict(breakdown)
        if self.cfg.collect_states:
            self.trajectory.append(st)
        self._prev_action = a
        if terminated or truncated:
            self._episode = {"success": bool(success), "term_reason": reason}

        info = {
            "success": bool(success), "term_reason": reason,
            "depth_m": self.perc.depth_m(), "raw_depth_m": depth_raw,
            "lateral_m": self.perc.lateral_m(), "tilt_deg": tilt_deg,
            "radial_clearance_m": self.perc.radial_clearance_m(),
            "force_norm_n": force_norm, "peak_force_n": peak_force,
            "wrench_tool": self.perc.wrench_tool().tolist(),
            "n_peg_contacts": self.perc.n_peg_contacts(),
            "max_penetration_mm": max_pen * 1000.0,
            "in_bore": self.perc.in_bore(),
            "step": self._step_count, "level": self.level,
            "ik_pos_err": float(track_err),
            "ik_rot_err": 0.0,
            "ik_success": bool(track_err < 1.0e-3),
            "cmd_tip": self._cart_cmd.tolist(),
            "reward_breakdown": dict(self.reward_breakdown),
            "reward_version": self.cfg.reward_version,
        }
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ misc
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        cam.lookat = np.array([0.52, -0.10, 0.46])
        cam.distance = 0.75
        cam.azimuth = 140.0
        cam.elevation = -25.0
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def close(self):
        r = getattr(self, "_renderer", None)
        if r is not None:
            try:
                r.close()
            except Exception:
                pass
            self._renderer = None


_renderer = None


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v.ravel()]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = float(v)
        else:
            out[k] = v
    return out
