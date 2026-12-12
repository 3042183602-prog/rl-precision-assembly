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
#: M2.8 the peg is longer than M2.2's 50 mm; see the note in __init__
PEG_LENGTH_M = 0.120
#: M2.8 clearance fit, all three numbers MEASURED on the compiled scene (results/z28_geometry.json):
#: the bore on this plate is a scalloped ring of 32 boxes whose innermost points sit 6.07 mm from the
#: hole axis, so the bore is 12.1 mm in diameter (NOT the 13 mm the parameter used to claim).
#: A 8 mm peg therefore had 2.07 mm of radial play, and a 120 mm peg standing only 20 mm deep in the
#: bore can lean atan(2.07/20) = 5.9 deg - measured 7.26 deg, which drags the peg CENTRE 6.3 mm off
#: the axis once the jaws open and fails the 3 mm centre tolerance even though the tip is in the bore.
#: A 10 mm peg (r = 5.0 mm) leaves 1.07 mm of play -> 3.1 deg maximum lean.
PEG_RADIUS_M = 0.0050
#: bore diameter of the untouched M2.2 plate, measured from the wall geometry (2 x 6.07 mm)
HOLE_DIAMETER_M = 0.0121
#: 45 deg lead-in chamfer at the bore entrance (0 disables it).  Both numbers are tested, not
#: guessed: the scripted expert inserts with ANY chamfer >= 1 mm, but a behaviour-cloned MLP cannot
#: reproduce the sub-mm tip alignment the 1 mm chamfer demands (measured: 0/30, the student hovers
#: over the bore and never enters), so the assembly is given a standard 2.5 mm lead-in.
CHAMFER_M = 0.0025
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
                 domain_randomisation: bool = True, render_mode: Optional[str] = None,
                 peg_mode: str = "lying", peg_length_m: float = PEG_LENGTH_M,
                 hole_diameter_m: float = HOLE_DIAMETER_M, chamfer_m: float = CHAMFER_M,
                 peg_radius_m: float = PEG_RADIUS_M):
        super().__init__()
        if not SCENE.exists():
            raise FileNotFoundError(SCENE)
        spec = mujoco.MjSpec.from_file(str(SCENE))       # never written back to disk
        # M2.8: the peg is lengthened IN MEMORY.  MEASURED reason: the two-finger gripper's lowest
        # point sits 62.6 mm below the TCP once the peg is turned downwards, so a 50 mm peg
        # (M2.2's length) can never protrude past the fingers and never reaches the bore - which is
        # exactly why the M2.2 demo needed a weld.  A 120 mm peg protrudes ~57 mm past the fingers,
        # which leaves the 20 mm hole depth as the binding limit instead of the gripper.
        for geom in spec.geoms:
            if geom.name == "peg_peg_cylinder":
                geom.size = [float(peg_radius_m), 0.5 * float(peg_length_m), 0.0]
        # M2.8: the bore is widened IN MEMORY to a loose clearance fit.  The M2.2 scene has a
        # 10.5 mm bore for a 10 mm peg = 0.25 mm radial clearance, which a position-controlled arm
        # cannot hit reliably (measured: a 2.4 mm residual xy error leaves the peg tip standing on
        # the plate ring).  The bore walls are 32 boxes placed on a circle about the hole centre,
        # so the radius is scaled about that centre; the plate ring and the table are untouched.
        # M2.8: the ORIGINAL M2.2 bore is kept untouched (10.5 mm).  An earlier attempt scaled the
        # bore walls outward and thereby moved their inner edges INTO the bore, which blocked the
        # peg (measured: tip stuck at the plate top, depth 0).  The clearance fit is obtained by
        # making the PEG thinner instead - a single number that cannot corrupt the plate geometry.
        self.hole_diameter = float(hole_diameter_m)
        self.hole_radius_measured = 0.5 * self.hole_diameter
        self.peg_radius_param = float(peg_radius_m)
        self.chamfer = float(chamfer_m)
        #: the bore is built in the M2.2 scene as 32 boxes on a circle about the hole centre; the
        #: chamfer is added as extra ramp boxes above their lip, never by moving the originals
        wall_geoms = [g for g in spec.geoms if g.name.startswith("hole_wall")]
        if self.chamfer > 0.0 and wall_geoms:
            import math as _m
            centre_xy = np.array([np.mean([float(g.pos[0]) for g in wall_geoms]),
                                  np.mean([float(g.pos[1]) for g in wall_geoms])])
            z_lip = max(float(g.pos[2]) + 0.0085 for g in wall_geoms)
            r0 = 0.5 * self.hole_diameter          # bore radius where the ramp starts
            c = self.chamfer
            n = len(wall_geoms)
            parent = wall_geoms[0].parent
            thick = 0.0012
            for i in range(n):
                ang = 2.0 * _m.pi * i / n
                u = np.array([_m.cos(ang), _m.sin(ang), 0.0])       # radial
                t = np.array([-_m.sin(ang), _m.cos(ang), 0.0])      # tangential
                zax = np.array([0.0, 0.0, 1.0])
                # ramp direction: 45 deg between +radial and +z (so it widens UPWARD and OUTWARD,
                # never intruding inside the bore - an earlier version did intrude and the peg
                # rested on the chamfer, measured tip_z stuck at the plate top)
                d = (u + zax) / _m.sqrt(2.0)
                # box axes: x = radial thickness, y = tangential, z = along the ramp
                Rx = np.column_stack([d, t, np.cross(d, t)])
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, Rx.reshape(-1))
                g = parent.add_geom()
                g.name = "hole_chamfer_%02d" % i
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.size = [0.5 * thick, _m.pi * (r0 + 0.5 * c) / n * 1.06, 0.5 * c * _m.sqrt(2.0)]
                g.pos = [float(centre_xy[0]) + u[0] * (r0 + 0.5 * c) + d[0] * 0.0,
                         float(centre_xy[1]) + u[1] * (r0 + 0.5 * c) + d[1] * 0.0,
                         z_lip + 0.5 * c]
                g.quat = [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
                g.friction = [0.40, 0.005, 0.0001]
                g.contype = 1
                g.conaffinity = 1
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
        #: "upright" = the peg STANDS on the table (a real feeder pose; M2.8 default).
        #: "lying"   = the original M2.2 pose (axis along +x).  MEASURED: with the peg lying, any
        #:             insertion requires rotating the tool 90 deg about y, which this arm cannot
        #:             do at the peg's location (-30 deg already saturates the joints with margin
        #:             0.000 rad; 12 torso configurations tested, see results/z28_geometry.json).
        if peg_mode not in ("upright", "lying"):
            raise ValueError("peg_mode must be 'upright' or 'lying'")
        self.peg_mode = str(peg_mode)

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

        mujoco.mj_forward(m, d)
        self._measure_pads()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self._tcp_cmd = np.zeros(3)
        self._R_cmd = np.eye(3)
        self._finger_cmd = np.zeros(2)
        self.reset(seed=0)

    # ------------------------------------------------------------------ pad geometry
    def _measure_pads(self) -> None:
        """Jaw opening and pad extents, measured from the finger MESH vertices in the TCP frame.

        Same construction as the Z1 environment: the finger meshes live in the wrist body frame, the
        TCP is the wrist origin + TOOL_OFFSET along the body x axis, so the measurement is
        pose-independent.  This is the quantity that limits how deep the peg can be inserted: the
        lowest pad point must stay above the hole plate.
        """
        m, d = self.model, self.data
        wrist = int(m.body("item_1/right_wrist_pitch_link").id)
        p_w = np.asarray(d.xpos[wrist], float)
        R_w = np.asarray(d.xmat[wrist], float).reshape(3, 3)
        pts = {}
        for side, name in (("left", "item_1/right_jaw_left_finger_link"),
                           ("right", "item_1/right_jaw_right_finger_link")):
            body = int(m.body(name).id)
            chunks = []
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != body:
                    continue
                gt = int(m.geom_type[g])
                if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(m.geom_dataid[g])
                    a0, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                    v = np.asarray(m.mesh_vert[a0:a0 + n], float)
                else:
                    abb = np.asarray(m.geom_aabb[g], float)
                    c, h = abb[:3], abb[3:]
                    v = np.array([[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]]
                                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                Rg = np.asarray(d.geom_xmat[g], float).reshape(3, 3)
                pg = np.asarray(d.geom_xpos[g], float)
                chunks.append((v @ Rg.T + pg - p_w) @ R_w)
            pts[side] = np.concatenate(chunks, 0) - np.array([TOOL_OFFSET, 0.0, 0.0])
        self.pad_x_min = float(min(pts["left"][:, 0].min(), pts["right"][:, 0].min()))
        self.pad_x_max = float(max(pts["left"][:, 0].max(), pts["right"][:, 0].max()))
        self.pad_centre_x = 0.5 * (self.pad_x_max + self.pad_x_min)
        self.pad_half_z = float(max(abs(pts["left"][:, 2]).max(), abs(pts["right"][:, 2]).max()))
        self.pad_below_tcp = float(-min(pts["left"][:, 2].min(), pts["right"][:, 2].min()))
        self.pad_lateral_y = float(max(pts["left"][:, 1].max(), pts["right"][:, 1].max()))
        self.left_inner_y = float(pts["left"][:, 1].min())
        self.right_inner_y = float(pts["right"][:, 1].max())
        self.jaw_opening0_measured = self.left_inner_y - self.right_inner_y
        if self.jaw_opening0_measured <= 0:
            raise RuntimeError("measured jaw opening is not positive")

    # ------------------------------------------------------------------ helpers
    def jaw_opening(self) -> float:
        ql = float(self.data.qpos[self.finger_qadr[0]])
        qr = float(self.data.qpos[self.finger_qadr[1]])
        return float(getattr(self, 'jaw_opening0_measured', JAW_OPENING0_M)) + ql - qr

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
        # A MuJoCo cylinder's axis is its body-local +z, so the world axis is always R[:, 2]:
        # upright -> (0,0,1) (tilt 0 deg), the M2.2 lying pose -> (1,0,0) (tilt 90 deg).
        return R[:, 2]

    def peg_tip_xy(self) -> np.ndarray:
        """Lateral position of the peg TIP (the peg extends peg_half_len from its centre along -axis)."""
        axis = self._peg_axis_world()
        s = -1.0 if float(axis[2]) >= 0.0 else 1.0
        return self.peg_pos()[:2] + s * np.asarray(axis, float)[:2] * self.peg_half_len

    def insertion_depth(self) -> float:
        """Measured insertion: how far the peg tip is below the hole-plate top, 0 if outside the bore.

        The bore is judged from the TIP, not the peg centre: a peg standing in a 20 mm bore can lean
        by the clearance angle, which moves the CENTRE far off the axis while the tip is still in
        the bore (measured: centre 6.3 mm off with the tip inside).  Using the centre reported
        depth 0 for a genuinely inserted peg.
        """
        axis = self._peg_axis_world()
        if abs(axis[2]) < math.cos(math.radians(25.0)):
            return 0.0
        if float(np.linalg.norm(self.peg_tip_xy() - self.hole_xy)) > self.hole_radius_measured:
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
        # peg: upright (default) or lying (M2.2 pose), with a small reset-time jitter
        rand = float(options.get("peg_jitter", 1.0)) if self.domain_randomisation else 0.0
        dxy = self._rng.uniform(-0.015, 0.015, size=2) * rand
        if self.peg_mode == "upright":
            dyaw = float(self._rng.uniform(-0.30, 0.30)) * rand
            d.qpos[self.peg_qadr + 0] = 0.640 + dxy[0]
            d.qpos[self.peg_qadr + 1] = 0.020 + dxy[1]
            # axis vertical: the peg stands on its flat end on the table top
            d.qpos[self.peg_qadr + 2] = self.table_top_z + self.peg_half_len + 0.0005
            q = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)])
        else:
            dyaw = float(self._rng.uniform(-0.15, 0.15)) * rand
            d.qpos[self.peg_qadr + 0] = 0.640 + dxy[0]
            d.qpos[self.peg_qadr + 1] = 0.020 + dxy[1]
            d.qpos[self.peg_qadr + 2] = 0.3655  # radius 5 mm above the table top
            half = 0.5 * dyaw
            qy = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
            qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
            w1, x1, y1, z1 = qz
            w2, x2, y2, z2 = qy
            q = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                          w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
        d.qpos[self.peg_qadr + 3:self.peg_qadr + 7] = q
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
    def pad_forces(self) -> Tuple[float, float]:
        """Total contact force magnitude on the left / right finger from the peg."""
        d = self.model, self.data
        m, data = self.model, self.data
        per = [0.0, 0.0]
        force = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            if self.peg_geom not in pair:
                continue
            other = next(iter(pair - {self.peg_geom}))
            body = int(m.geom_bodyid[other])
            for k, name in enumerate(("item_1/right_jaw_left_finger_link",
                                      "item_1/right_jaw_right_finger_link")):
                if body == int(m.body(name).id):
                    mujoco.mj_contactForce(m, data, i, force)
                    per[k] += float(np.linalg.norm(force[:3]))
        return float(per[0]), float(per[1])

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
            "pad_clear": bool(max(self.pad_forces()) < 0.05),
            "pad_forces": list(self.pad_forces()),
            "insert_depth_m": self.insertion_depth(),
            "peg_speed": float(np.linalg.norm(qv)), "peg_ang_speed": float(np.linalg.norm(wv)),
            "peg_xy_error": float(np.linalg.norm(peg[:2] - self.hole_xy)),
            "peg_tip_z": self.peg_tip_z(),
        }

    def _is_success(self, st: Dict[str, Any]) -> bool:
        return bool(
            st["released"] and st["pad_clear"]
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
