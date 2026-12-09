#!/usr/bin/env python3
"""Gymnasium environment for M2.2 right-arm Peg-in-Hole assembly.

The robot is controlled through a 7-D action: 3D end-effector translation
increment, 3D rotation increment, and one gripper command. Numerical IK maps
the resulting tool pose to the seven right-arm position actuators. The peg is
free in the scene; it is never written during a rollout. A site weld is
activated only after the gripper is commanded closed at the peg, representing
the M2.2 locking-grasp abstraction.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces
from PIL import Image

from build_peg_in_hole_scene import PROJECT_ROOT, build, resolve
from m2_2_grasp_scene import activate_weld, deactivate_weld, load_grasp_model
from m2_2_kinematics import TOOL_OFFSET, RightArmKinematics, R_IDENTITY, R_TOP, rotation_error
from m2_2_servo import TipServo

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "m2_2_assembly.yaml"


def rotvec_to_mat(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    axis = vec / angle
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


class PegInHoleEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, config: str | Path = DEFAULT_CONFIG, render_mode: str | None = None,
                 max_steps: int = 1000, randomize: bool = False):
        super().__init__()
        self.config_path = Path(config)
        cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.cfg = cfg
        self.scene_path = resolve(cfg, "scene_out")
        build(self.config_path)
        self.model = load_grasp_model(self.scene_path)
        self.data = mujoco.MjData(self.model)
        self.ik = RightArmKinematics(self.model)
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.randomize = bool(randomize)
        self._step_count = 0
        self._weld_active = False
        self._last_info: dict[str, Any] = {}
        self._viewer = None

        self.hole_id = int(self.model.body("hole_root").id)
        self.peg_id = int(self.model.body("peg_root").id)
        self.table_id = int(self.model.body("table_root").id)
        self.hole_center_z = float(self.model.body("hole_root").pos[2])
        h = cfg["hole"]
        self.hole_center = np.array([float(h["center_xy_m"][0]), float(h["center_xy_m"][1]),
                                     self.hole_center_z], dtype=float)
        self.hole_top = float(self.hole_center_z + float(h["outer_z_m"]) / 2.0)
        self.hole_bottom = float(self.hole_top - float(h["hole_depth_m"]))
        self.peg_length = float(cfg["peg"]["length_m"])
        self.peg_radius = float(cfg["peg"]["diameter_m"]) / 2.0
        self.action_step_pos = 0.006
        self.action_step_rot = 0.06
        self.control_hz = 50
        self.substeps = int(round((1.0 / self.control_hz) / float(self.model.opt.timestep)))
        self.gripper_open = np.array([-0.04, 0.04])
        self.gripper_closed = np.array([-0.040, 0.040])
        self.q_home = self.ik.solve_tip(np.array([0.52, 0.06, 0.57]), R_TOP, np.zeros(7), max_iter=800).q
        self.servo = TipServo(self.model, self.data, self.ik)
        self.eq_id = 0
        self._action_shape = (8,)
        self.joint_action_step = 0.04
        self.action_space = spaces.Box(-1.0, 1.0, shape=self._action_shape, dtype=np.float32)
        obs_dim = 3 + 4 + 3 + 4 + 3 + 3 + 2 + 2 + 1 + 1
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float64),
        })
        self._reset_data()

    def _reset_data(self, peg_xy: np.ndarray | None = None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.ik.qadr] = self.q_home
        for a in range(self.model.nu):
            self.data.ctrl[a] = self.data.qpos[int(self.model.actuator_trnid[a, 0])]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_left_finger_joint").id] = self.gripper_open[0]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_right_finger_joint").id] = self.gripper_open[1]
        if peg_xy is not None:
            qa = int(self.model.jnt_qposadr[self.model.joint("peg_free").id])
            self.data.qpos[qa] = float(peg_xy[0])
            self.data.qpos[qa + 1] = float(peg_xy[1])
        self.data.eq_active[:] = False
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._weld_active = False
        self._step_count = 0

    def _hold_ctrl(self):
        for a in range(self.model.nu):
            j = int(self.model.actuator_trnid[a, 0])
            self.data.ctrl[a] = self.data.qpos[j]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_left_finger_joint").id] = self.data.qpos[
            self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_left_finger_joint").id]]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_right_finger_joint").id] = self.data.qpos[
            self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_right_finger_joint").id]]

    def _tip_pose(self):
        return self.ik.tip_pose(self.data)

    def _peg_pose(self):
        R = np.asarray(self.data.xmat[self.peg_id]).reshape(3, 3)
        p = np.asarray(self.data.xpos[self.peg_id])
        return p, R

    def _gripper_close(self, action_value: float) -> bool:
        return float(action_value) < -0.5

    def _activate_grasp(self):
        """Engage the documented locking-grasp abstraction (zero-error weld)."""
        if self._weld_active:
            return
        tip, _ = self._tip_pose()
        pp, _ = self._peg_pose()
        if np.linalg.norm(tip - pp) > 0.080:
            return
        activate_weld(self.model, self.data, self.eq_id)
        self._weld_active = True

    def _deactivate_grasp(self):
        deactivate_weld(self.data, self.eq_id)
        self._weld_active = False

    def _obs(self) -> dict[str, np.ndarray]:
        tip, R = self._tip_pose()
        peg, Rpeg = self._peg_pose()
        rel = peg - self.hole_center
        max_force = 0.0
        for i in range(self.data.ncon):
            f = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, f)
            max_force = max(max_force, abs(float(f[0])))
        obs = np.concatenate([
            tip, mat_to_quat(R), peg, mat_to_quat(Rpeg), self.hole_center, rel,
            np.array([self.data.qpos[self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_left_finger_joint").id]],
                      self.data.qpos[self.model.jnt_qposadr[self.model.joint("item_1/right_jaw_right_finger_joint").id]]]),
            np.array([float(self.data.ncon) / 20.0, max_force / 100.0]),
            np.array([1.0 if self._weld_active else 0.0]),
            np.array([self._insertion_depth() / 0.02]),
        ]).astype(np.float32)
        return {"observation": obs, "achieved_goal": peg.astype(np.float64),
                "desired_goal": self.hole_center.astype(np.float64)}

    def _insertion_depth(self) -> float:
        p, R = self._peg_pose()
        if abs(float(R[2, 2])) < 0.8:
            return 0.0
        tip = float(p[2] - self.peg_length / 2.0)
        return float(max(0.0, self.hole_top - tip))

    def _verticality(self) -> float:
        _, R = self._peg_pose()
        return float(max(-1.0, min(1.0, abs(R[2, 2]))))

    def _success(self) -> bool:
        p, _ = self._peg_pose()
        xy = float(np.linalg.norm(p[:2] - self.hole_center[:2]))
        return bool(xy < 0.003 and self._insertion_depth() >= 0.015 and self._verticality() > 0.9)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        peg_xy = options.get("peg_xy")
        if peg_xy is None and self.randomize:
            rng = self.np_random
            peg_xy = np.array([0.54 + rng.uniform(-0.02, 0.02), 0.02 + rng.uniform(-0.02, 0.02)])
        self._reset_data(np.asarray(peg_xy, dtype=float) if peg_xy is not None else None)
        # settle the free peg and the arm briefly; no peg qpos writes.
        for _ in range(250):
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.ik.dofs] = self.data.qfrc_bias[self.ik.dofs]
            mujoco.mj_step(self.model, self.data)
        self._hold_ctrl()
        obs = self._obs()
        info = {"grasped": False, "success": False, "insertion_depth": self._insertion_depth()}
        return obs, info

    def step(self, action):
        """Joint-target-delta action: 7 normalized arm deltas + gripper.

        This baseline uses joint-space target increments because they are much
        more stable for the 7-DOF arm than direct Cartesian IK branches. The
        end-effector incremental controller is exposed separately as
        step_end_effector() and used by the M2.2 evaluation helper.
        """
        action = np.asarray(action, dtype=float).reshape(self._action_shape)
        action = np.clip(action, -1.0, 1.0)
        self._step_count += 1
        prev_depth = self._insertion_depth()
        q_current = self.ik.current_q(self.data)
        q_cmd = np.clip(q_current + action[:7] * self.joint_action_step,
                        self.ik.lo + 0.005, self.ik.hi - 0.005)
        close = self._gripper_close(action[7])
        self._hold_ctrl()
        for i, a in enumerate(self.ik.ctrl_ids):
            self.data.ctrl[a] = q_cmd[i]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_left_finger_joint").id] = self.gripper_closed[0] if close else self.gripper_open[0]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_right_finger_joint").id] = self.gripper_closed[1] if close else self.gripper_open[1]
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.ik.dofs] = self.data.qfrc_bias[self.ik.dofs]
            mujoco.mj_step(self.model, self.data)
        if close:
            self._activate_grasp()
        p, _ = self._peg_pose()
        depth = self._insertion_depth()
        xy_err = float(np.linalg.norm(p[:2] - self.hole_center[:2]))
        success = self._success()
        terminated = bool(success)
        truncated = bool(self._step_count >= self.max_steps)
        if not np.isfinite(self.data.qpos).all():
            terminated = True
        target_above = np.array([self.hole_center[0], self.hole_center[1], self.hole_top + 0.035])
        dist = float(np.linalg.norm(p - target_above))
        reward = -0.05 * dist + 20.0 * max(0.0, depth - prev_depth)
        reward += 0.15 * (0.02 - min(0.02, xy_err))
        if success:
            reward += 10.0
        max_force = 0.0
        for i in range(self.data.ncon):
            f = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, f)
            max_force = max(max_force, abs(float(f[0])))
        if max_force > 60.0:
            reward -= 0.2
        info = {
            "success": success, "grasped": self._weld_active, "insertion_depth": depth,
            "xy_error": xy_err, "verticality": self._verticality(),
            "ncon": int(self.data.ncon), "max_contact_force": max_force,
            "step": self._step_count, "action_mode": "joint_delta",
        }
        self._last_info = info
        return self._obs(), float(reward), terminated, truncated, info

    def step_end_effector(self, delta_pos, delta_rot, close: bool):
        """Explicit end-effector incremental control using numerical IK.

        Not the Gym action space; provided for M2.2 EE-control tests and for
        the future VLA controller. It uses a joint-space-damped IK result.
        """
        tip, R = self._tip_pose()
        target_R = rotvec_to_mat(np.asarray(delta_rot, dtype=float)) @ R
        target_tip = tip + np.asarray(delta_pos, dtype=float)
        q_current = self.ik.current_q(self.data)
        res = self.ik.solve_tip(target_tip, target_R, q_current, max_iter=120, pos_tol=8e-4, rot_tol=8e-3)
        q_cmd = q_current + 0.25 * (res.q - q_current)
        self._hold_ctrl()
        for i, a in enumerate(self.ik.ctrl_ids):
            self.data.ctrl[a] = q_cmd[i]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_left_finger_joint").id] = self.gripper_closed[0] if close else self.gripper_open[0]
        self.data.ctrl[self.model.actuator("item_1/right_jaw_right_finger_joint").id] = self.gripper_closed[1] if close else self.gripper_open[1]
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.ik.dofs] = self.data.qfrc_bias[self.ik.dofs]
            mujoco.mj_step(self.model, self.data)
        if close:
            self._activate_grasp()
        return self._obs(), res

    def render(self):
        from mujoco import Renderer
        cam_name = "peg_in_hole_assembly"
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = int(cid)
        renderer = Renderer(self.model, height=480, width=640)
        try:
            renderer.update_scene(self.data, camera=cam)
            frame = renderer.render().copy()
        finally:
            renderer.close()
        if self.render_mode == "human":
            Image.fromarray(frame).show()
        return frame

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
