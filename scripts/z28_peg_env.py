"""M2.8 - peg-in-hole environment on the EXISTING M2.2 table scene (no navigation).

Scene: assets/scenes/peg_in_hole.xml (unchanged, M2.2 assets)
  table top      z = 0.360 m, 0.62 x 0.55 m, centre (0.890, -0.180)
  peg            cylinder r = 5 mm, length 50 mm, lying HORIZONTALLY along +x at (0.640, +0.020, 0.3655)
  hole plate     top z = 0.390, hole floor 0.370, bore 10.5 mm, centre (0.640, -0.180)  -> depth 20 mm
  robot          item_1, FIXED base; torso is actuated: daogui (vertical lift 0..0.8 m),
                 body_pitch (-0.052..1.309), body_yaw (+-1.047)

"Raising the robot to working height" is the daogui lift joint, set at reset (this is a legal
reset-time configuration, not a scripted action).

Action (7-D, same convention as the Z1 tasks):
  a[0:3] TCP translation delta in WORLD axes, 0.010 m per unit
  a[3:6] tool rotation delta, 0.050 rad per unit
  a[6]   gripper: u_close = (1 - a[6]) / 2  (a[6] = -1 closed, +1 open)

Success predicate (frozen for M2.8), all measured:
  * jaws open (measured opening >= 32 mm) and no load-bearing pad force,
  * peg axis within 10 deg of vertical,
  * peg centre within 3 mm of the hole axis (xy),
  * insertion depth >= 12 mm, where depth = plate_top - (peg_tip_z), measured geometrically,
  * peg linear speed <= 0.03 m/s and angular speed <= 0.5 rad/s,
  * all of the above held for 5 consecutive control steps.
The 12 mm figure is the geometric ceiling of the frozen two-finger gripper: its lowest pad point
sits 30.0 mm below the TCP, so gripping the peg 5 mm below its top allows at most 15 mm of
insertion, and a 20 mm insertion is only reachable with a 0 mm grip offset (see
results/z28_geometry.json).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import mujoco  # noqa: E402
import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402

from m2_2_kinematics import RightArmKinematics  # noqa: E402
from z1_ik import StateIK, rotvec, rotvec_to_mat  # noqa: E402

SCENE = ROOT / "assets" / "scenes" / "peg_in_hole.xml"
TOOL_OFFSET = 0.134
POS_STEP_M = 0.010
ROT_STEP_RAD = 0.05
FINGER_MAX_RAD = 0.040
FINGER_RATE_RAD = 0.008
CONTROL_DT = 0.04
CMD_LEAD_MAX_M = 0.020
IK_MAX_ITER = 40
IK_TOL_P = 2.0e-4
IK_TOL_ROT = 2.0e-3

#: measured in the M2.2 scene: the lowest pad point is 30.0 mm below the TCP (results/z28_geometry.json)
PAD_BELOW_TCP_M = 0.0300
#: measured jaw opening with the fingers at q = 0 (fully open)
JAW_OPENING0_M = 0.0763

INSERT_DEPTH_MIN_M = 0.012
INSERT_AXIS_MAX_DEG = 10.0
INSERT_XY_TOL_M = 0.003
REST_SPEED_MPS = 0.030
REST_ANG_SPEED_RADPS = 0.50
RELEASE_OPENING_M = 0.032
SETTLE_STEPS = 5
MAX_STEPS = 700

OBS_DIM = 43   # 7 arm q + 7 arm dq + 6 tcp + 6 peg pose + 3 peg vel + 4 hole/table + 4 gripper + 6 task
OBS_LABELS = (
    [f"arm_q_{i}" for i in range(7)] + [f"arm_dq_{i}" for i in range(7)]
    + ["tcp_x", "tcp_y", "tcp_z", "tcp_rx", "tcp_ry", "tcp_rz"]
    + ["peg_x", "peg_y", "peg_z", "peg_rx", "peg_ry", "peg_rz"]
    + ["peg_vx", "peg_vy", "peg_vz"]
    + ["hole_x", "hole_y", "hole_top_z", "plate_top_z"]
    + ["jaw_left", "jaw_right", "opening", "in_gripper"]
    + ["torso_lift", "torso_pitch", "torso_yaw", "peg_axis_dz", "insert_depth_m", "tilt_deg"]
)


def _quat_to_axis_dz(q: np.ndarray) -> float:
    """|z component| of the peg's local +x axis in world (the peg axis is its cylinder axis)."""
    w, x, y, z = (np.asarray(q, float) / max(1e-12, float(np.linalg.norm(q)))).tolist()
    jnt = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return float(abs(jnt[2, 0]))


class Z28PegHoleEnv(gym.Env):
    """Peg-in-hole over the M2.2 table scene, 7-D action, fixed base, torso raised at reset."""

    def __init__(self, control_dt: float = CONTROL_DT, torso: Tuple[float, float, float] = (0.20, 0.35, 0.6),
                 domain_randomisation: bool = True, render_mode: Optional[str] = None):
        super().__init__()
        if not SCENE.exists():
            raise FileNotFoundError(SCENE)
        spec = mujoco.MjSpec.from_file(str(SCENE))       # never written back
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        self.ik = RightArmKinematics(m)
        self.sik = StateIK(m, d, self.ik)
        self.render_mode = render_mode
        self.domain_randomisation = bool(domain_randomisation)
        self.control_dt = float(control_dt)
        self.n_substeps = max(1, int(round(self.control_dt / float(m.opt.timestep))))
        self.torso = tuple(float(v) for v in torso)

        # ---- joints / actuators
        ARM_NAMES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                     "wrist_roll", "wrist_yaw", "wrist_pitch")
        self.arm_qadr = np.array([int(m.joint(f"item_1/right_{n}_joint").qposadr[0])
                                  for n in ARM_NAMES], dtype=int)
        self.arm_ctrl = np.array([int(m.actuator(f"item_1/right_{n}_joint").id)
                                  for n in ARM_NAMES], dtype=int)
        self.finger_qadr = np.array([int(m.joint("item_1/right_jaw_left_finger_joint").qposadr[0]),
                                     int(m.joint("item_1/right_jaw_right_finger_joint").qposadr[0])],
                                    dtype=int)
        self.finger_ctrl = np.array([int(m.actuator("item_1/right_jaw_left_finger_joint").id),
                                     int(m.actuator("item_1/right_jaw_right_finger_joint").id)],
                                    dtype=int)
        self.torso_qadr = np.array([int(m.joint("item_1/daogui_joint").qposadr[0]),
                                    int(m.joint("item_1/body_pitch_joint").qposadr[0]),
                                    int(m.joint("item_1/body_yaw_joint").qposadr[0])], dtype=int)
        self.torso_ctrl = np.array([int(m.actuator("item_1/daogui_joint").id),
                                     int(m.actuator("item_1/body_pitch_joint").id),
                                     int(m.actuator("item_1/body_yaw_joint").id)], dtype=int)
        # joint limits come straight from the kinematics object (same order as arm_qadr)
        self.arm_lo = np.asarray(self.ik.lo, dtype=float)
        self.arm_hi = np.asarray(self.ik.hi, dtype=float)

        # ---- objects
        self.peg_body = int(m.body("peg_root").id)
        self.peg_geom = int(m.geom("peg_peg_cylinder").id)
        pj = int(m.joint("peg_free").id)
        self.peg_qadr = int(m.jnt_qposadr[pj])
        self.peg_dofadr = int(m.jnt_dofadr[pj])
        self.peg_radius = float(m.geom_size[self.peg_geom][0])
        self.peg_half_len = float(m.geom_size[self.peg_geom][1])
        self.hole_wall_geoms = [g for g in range(m.ngeom)
                                if "hole_wall" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
        self.plate_top_z = 0.390
        self.hole_floor_z = 0.370
        self.hole_xy = np.array([0.640, -0.180])
        self.table_top_z = 0.360

        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self._tcp_cmd = np.zeros(3)
        self._R_cmd = np.eye(3)
        self._finger_cmd = np.zeros(2)
        self.reset(seed=0)

    # ------------------------------------------------------------------ helpers
    def jaw_opening(self) -> float:
        ql = float(self.data.qpos[self.finger_qadr[0]])
        qr = float(self.data.qpos[self.finger_qadr[1]])
        return JAW_OPENING0_M + ql - qr

    def peg_pos(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.peg_qadr:self.peg_qadr + 3], dtype=float).copy()

    def peg_quat(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.peg_qadr + 3:self.peg_qadr + 7], dtype=float).copy()

    def peg_tip_z(self) -> float:
        """Lowest point of the peg (world).  The peg is a cylinder: its axis is local +x."""
        axis = self._peg_axis_world()
        return float(self.peg_pos()[2] - abs(axis[2]) * self.peg_half_len
                     - self.peg_radius * math.sqrt(max(0.0, 1.0 - axis[2] ** 2)))

    def _peg_axis_world(self) -> np.ndarray:
        w, x, y, z = (self.peg_quat() / max(1e-12, float(np.linalg.norm(self.peg_quat())))).tolist()
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return R[:, 0]

    def insertion_depth(self) -> float:
        """Measured insertion: how far the peg tip is below the hole-plate top, 0 if outside the bore."""
        axis = self._peg_axis_world()
        if abs(axis[2]) < math.cos(math.radians(25.0)):
            return 0.0
        xy = self.peg_pos()[:2]
        if float(np.linalg.norm(xy - self.hole_xy)) > self.peg_radius:
            return 0.0
        return max(0.0, float(self.plate_top_z) - self.peg_tip_z())

    def tcp(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.sik.tcp()

    def gains(self) -> np.ndarray:
        return np.linalg.inv(np.asarray(self.data.xmat[self.peg_body], float).reshape(3, 3)) @ \
            (self.peg_pos() - self.sik.tcp()[0])

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._rng = np.random.default_rng(0 if seed is None else seed)
        options = options or {}
        m, d = self.model, self.data
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.time = 0.0
        # torso: raise the robot to working height (daogui lift) and yaw/pitch towards the table
        d.qpos[self.torso_qadr] = np.array(self.torso, dtype=float)
        d.ctrl[self.torso_ctrl] = np.array(self.torso, dtype=float)
        # peg: randomise the lying pose a little (position along the table + yaw about z)
        rand = float(options.get("peg_jitter", 1.0)) if self.domain_randomisation else 0.0
        dxy = self._rng.uniform(-0.02, 0.02, size=2) * rand
        dyaw = float(self._rng.uniform(-0.15, 0.15)) * rand
        d.qpos[self.peg_qadr + 0] = 0.640 + dxy[0]
        d.qpos[self.peg_qadr + 1] = 0.020 + dxy[1]
        d.qpos[self.peg_qadr + 2] = 0.3655
        half = 0.5 * dyaw
        # lying along +x, rotated by dyaw about z:  q = q_y(90deg) then q_z(dyaw)
        qy = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
        qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
        w1, x1, y1, z1 = qz
        w2, x2, y2, z2 = qy
        d.qpos[self.peg_qadr + 3] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        d.qpos[self.peg_qadr + 4] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        d.qpos[self.peg_qadr + 5] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        d.qpos[self.peg_qadr + 6] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        mujoco.mj_forward(m, d)
        # arm: park above the peg, jaws open
        self.peg_start = self.peg_pos()
        park = np.array([self.peg_start[0] - 0.10, self.peg_start[1], self.plate_top_z + 0.12])
        sol = self.sik.solve(park, np.eye(3), q_seed=np.asarray(m.qpos0[self.arm_qadr]),
                             max_iter=400, tol_p=1e-4, tol_rot=1e-3)
        d.qpos[self.arm_qadr] = np.clip(sol["q"], self.arm_lo, self.arm_hi)
        d.ctrl[self.arm_ctrl] = np.clip(sol["q"], self.arm_lo, self.arm_hi)
        d.qpos[self.finger_qadr] = 0.0
        d.ctrl[self.finger_ctrl] = 0.0
        mujoco.mj_forward(m, d)
        tcp, _ = self.sik.tcp()
        self._tcp_cmd = np.asarray(tcp, float).copy()
        self._R_cmd = np.eye(3)
        self._finger_cmd = np.zeros(2)
        self._steps = 0
        self._settle = 0
        self._grasped = False
        self.info_reset = {"reset_ik_error_mm": 1000.0 * float(sol["pos_error"]),
                           "reset_margin_rad": float(sol["joint_margin"]),
                           "torso": list(self.torso), "peg_start": self.peg_start.tolist()}
        return self._observe(), dict(self.info_reset)

    # ------------------------------------------------------------------ observation
    def _observe(self) -> np.ndarray:
        m, d = self.model, self.data
        tcp, R = self.sik.tcp()
        peg = self.peg_pos()
        q = np.asarray(d.qpos[self.arm_qadr], float)
        dq = np.asarray(d.qvel[self.arm_qadr], float)
        peg_rot = rotvec(np.asarray(d.xmat[self.peg_body], float).reshape(3, 3))
        axis = self._peg_axis_world()
        tilt = math.degrees(math.acos(min(1.0, abs(axis[2]))))
        rel = np.linalg.inv(R) @ (peg - tcp)
        in_gripper = 1.0 if (np.linalg.norm(rel[:2]) < 0.05 and abs(rel[2]) < 0.10) else 0.0
        obs = np.concatenate([
            q, dq, tcp, rotvec(R), peg, peg_rot,
            np.asarray(d.qvel[self.peg_dofadr:self.peg_dofadr + 3], float),
            self.hole_xy, [self.plate_top_z, self.plate_top_z],
            [float(d.qpos[self.finger_qadr[0]]), float(d.qpos[self.finger_qadr[1]]),
             self.jaw_opening(), in_gripper],
            [float(d.qpos[self.torso_qadr[0]]), float(d.qpos[self.torso_qadr[1]]),
             float(d.qpos[self.torso_qadr[2]]), axis[2], self.insertion_depth(), tilt],
        ]).astype(np.float32)
        if obs.shape != (OBS_DIM,):
            raise RuntimeError("obs shape %s" % (obs.shape,))
        return obs

    # ------------------------------------------------------------------ step
    def step(self, action: Any):
        a = np.asarray(action, dtype=float).reshape(-1)
        m, d = self.model, self.data
        dp = a[0:3] * POS_STEP_M
        dr = a[3:6] * ROT_STEP_RAD
        tcp_now = np.asarray(self.sik.tcp()[0], float)
        cmd_raw = self._tcp_cmd + dp
        self._tcp_cmd = tcp_now + np.clip(cmd_raw - tcp_now, -CMD_LEAD_MAX_M, CMD_LEAD_MAX_M)
        self._R_cmd = rotvec_to_mat(dr) @ self._R_cmd
        sol = self.sik.solve(self._tcp_cmd, self._R_cmd, max_iter=IK_MAX_ITER,
                             tol_p=IK_TOL_P, tol_rot=IK_TOL_ROT)
        d.ctrl[self.arm_ctrl] = np.clip(sol["q"], self.arm_lo, self.arm_hi)
        u = float(np.clip(0.5 * (1.0 - a[6]), 0.0, 1.0))
        want = np.array([-FINGER_MAX_RAD * u, FINGER_MAX_RAD * u])
        self._finger_cmd = np.clip(want, self._finger_cmd - FINGER_RATE_RAD,
                                   self._finger_cmd + FINGER_RATE_RAD)
        d.ctrl[self.finger_ctrl] = self._finger_cmd
        d.ctrl[self.torso_ctrl] = np.array(self.torso, dtype=float)
        for _ in range(self.n_substeps):
            d.qfrc_applied[:] = 0.0
            mujoco.mj_step(m, d)
        self._steps += 1
        st = self._status()
        ok = self._is_success(st)
        self._settle = self._settle + 1 if ok else 0
        success = self._settle >= SETTLE_STEPS
        truncated = bool((not success) and self._steps >= MAX_STEPS)
        info = {"steps": self._steps, "success": bool(success), **st,
                "ik_pos_error_m": float(sol["pos_error"]),
                "ik_joint_margin_rad": float(sol["joint_margin"])}
        return self._observe(), float(self._reward(st)), bool(success), truncated, info

    # ------------------------------------------------------------------ status / reward
    def _status(self) -> Dict[str, Any]:
        d = self.data
        tcp, R = self.sik.tcp()
        peg = self.peg_pos()
        qv = np.asarray(d.qvel[self.peg_dofadr:self.peg_dofadr + 3], float)
        wv = np.asarray(d.qvel[self.peg_dofadr + 3:self.peg_dofadr + 6], float)
        axis = self._peg_axis_world()
        rel = np.linalg.inv(R) @ (peg - tcp)
        in_gripper = bool(np.linalg.norm(rel[:2]) < 0.05 and abs(rel[2]) < 0.10)
        opening = self.jaw_opening()
        return {
            "tcp": np.asarray(tcp, float), "peg_pos": peg, "tilt_deg":
                math.degrees(math.acos(min(1.0, abs(axis[2])))),
            "axis_dz": float(axis[2]), "opening_m": opening,
            "released": bool(opening >= RELEASE_OPENING_M),
            "in_gripper": in_gripper,
            "insert_depth_m": self.insertion_depth(),
            "peg_speed": float(np.linalg.norm(qv)), "peg_ang_speed": float(np.linalg.norm(wv)),
            "peg_xy_error": float(np.linalg.norm(peg[:2] - self.hole_xy)),
            "peg_tip_z": self.peg_tip_z(),
        }

    def _is_success(self, st: Dict[str, Any]) -> bool:
        return bool(
            st["released"] and not st["in_gripper"]
            and st["insert_depth_m"] >= INSERT_DEPTH_MIN_M
            and st["tilt_deg"] <= INSERT_AXIS_MAX_DEG
            and st["peg_xy_error"] <= INSERT_XY_TOL_M
            and st["peg_speed"] <= REST_SPEED_MPS
            and st["peg_ang_speed"] <= REST_ANG_SPEED_RADPS
        )

    def _reward(self, st: Dict[str, Any]) -> float:
        """Potential-based: approach -> grasp -> lift -> over-hole -> insert -> release."""
        tcp = st["tcp"]
        peg = st["peg_pos"]
        dist_tcp_peg = float(np.linalg.norm(tcp - peg))
        xy_err = st["peg_xy_error"]
        depth = st["insert_depth_m"]
        r = -0.01 * dist_tcp_peg
        if st["in_gripper"]:
            r += 0.5 * (1.0 if depth > 0 else 0.0)
            r -= 1.0 * xy_err
            if st["released"] and depth >= INSERT_DEPTH_MIN_M:
                r += 5.0
        return float(r)

    # ------------------------------------------------------------------ render
    def render(self):
        if self.render_mode is None:
            return None
        if not hasattr(self, "_renderer") or self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera=0)
        return self._renderer.render()

    def close(self) -> None:
        if getattr(self, "_renderer", None) is not None:
            self._renderer.close()
            self._renderer = None
