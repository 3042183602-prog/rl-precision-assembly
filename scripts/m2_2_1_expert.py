#!/usr/bin/env python3
"""M2.2.1 expert assembly policy + training-data recorder.

Research assumption (explicit): the peg is *already held* by the robot at reset.
The M2.2 locking-grasp abstraction (MuJoCo body weld) is activated in reset after
the peg free-joint is placed between the finger pads. Real grasping is therefore
not a precondition for the learning stage. During the rollout the peg qpos is
never written again, the peg/hole collision stays enabled and insertion is only
produced by the arm carrying the peg.

The expert may use simulation ground truth (true peg pose) and MuJoCo contact
forces. Insertion is a *Cartesian incremental contact-feedback* controller:
finite steps, force limit, stall detection, retract and a local spiral search.
It is not task-space impedance control and is never described as such.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT, resolve
from m2_2_grasp_scene import activate_weld, deactivate_weld, load_grasp_model
from m2_2_kinematics import R_TOP, rotation_error
from m2_2_1_control import ArmController, PoseMetrics, rotvec_to_mat

PEG_HALF = 0.025
GRIP_ABOVE_CENTRE = 0.020          # peg centre sits this far below the tool tip
TIP_TO_PEG_BOTTOM = PEG_HALF + GRIP_ABOVE_CENTRE   # 0.045 m
DT = 0.05                          # control period [s]
FORCE_LIMIT_N = 3.0                # contact force that triggers a retract
FORCE_ABORT_N = 8.0                # contact force that aborts an episode
STALL_STEPS = 8                    # steps without downward progress => jam
SUCCESS_DEPTH_MM = 12.0
SUCCESS_XY_MM = 1.5
SUCCESS_VERT = 0.90


@dataclass
class EpisodeConfig:
    level: str
    variant: str
    seed: int = 0
    record: bool = True
    out_dir: Path = PROJECT_ROOT / "logs" / "m2_2_1"
    image_every: int = 4
    image_size: int = 160


@dataclass
class EpisodeResult:
    level: str
    variant: str
    seed: int
    success: bool
    success_held: bool
    depth_mm: float
    xy_mm: float
    verticality: float
    peak_force_n: float
    steps: int
    fail_reason: str
    phase_log: list = field(default_factory=list)
    control: dict = field(default_factory=dict)
    episode_dir: str = ""


class ExpertRunner:
    def __init__(self, cfg: EpisodeConfig):
        self.ecfg = cfg
        cfg_path = PROJECT_ROOT / "config" / "m2_2_1" / f"{cfg.level}_{cfg.variant}.yaml"
        self.scene_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.model = load_grasp_model(resolve(self.scene_cfg, "scene_out"))
        self.data = mujoco.MjData(self.model)
        # torque feedback gains chosen by a stability sweep on the real dynamics
        # (900 was marginally unstable at dt = 2 ms and made the peg oscillate)
        self.ctl = ArmController(self.model, self.data, kp_extra=300.0, kd_extra=10.0)
        self.peg_id = int(self.model.body("peg_root").id)
        h = self.scene_cfg["hole"]
        self.hole_top = float(self.model.body("hole_root").pos[2] + float(h["outer_z_m"]) / 2.0)
        self.hole_xy = np.array([float(h["center_xy_m"][0]), float(h["center_xy_m"][1])])
        self.bore = float(h["hole_diameter_m"])
        self.depth_full = float(h["hole_depth_m"])
        self.radial_clearance = (self.bore - float(self.scene_cfg["peg"]["diameter_m"])) / 2.0
        self.instruction = str(self.scene_cfg["m2_2_1"]["language_instruction"])
        cams = [self.model.camera(i).name for i in range(self.model.ncam)]
        self.cam = next((c for c in cams if "d405" in c and c.startswith("item_1/right")), None)
        self.renderer = None
        self.records = []
        self.gt_records = []

    # ---------------- setup ----------------
    def reset(self) -> dict:
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0
        q_hold = self.ctl.ik.solve_tip(np.array([0.52, 0.06, 0.545]), R_TOP, np.zeros(7), max_iter=800).q
        d.qpos[self.ctl.ik.qadr] = q_hold
        self.ctl.q_cmd = q_hold.copy()
        for a in range(m.nu):
            d.ctrl[a] = d.qpos[int(m.actuator_trnid[a, 0])]
        self.ctl.set_gripper(False)
        mujoco.mj_forward(m, d)
        self.ctl.set_posture_reference()
        self.ctl.physics(0.4)
        self.ctl.hold_pose(np.array([0.52, 0.06, 0.545]), R_TOP, max_iter=12, settle=0.20)
        self.ctl.set_gripper(True)
        # ---- research assumption: the peg is already between the finger pads ----
        tip, _ = self.ctl.ee_pose()
        qadr = int(m.jnt_qposadr[m.joint("peg_free").id])
        d.qpos[qadr:qadr + 3] = tip - np.array([0.0, 0.0, GRIP_ABOVE_CENTRE])
        d.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(m, d)
        activate_weld(m, d)
        self.ctl.physics(0.4)
        peg = np.asarray(d.xpos[self.peg_id]).copy()
        self.reset_command()
        start = {
            "peg_qpos_written": "reset only",
            "weld_active": bool(d.eq_active[0]),
            "peg_bottom_mm_above_hole_top": round(1000.0 * ((peg[2] - PEG_HALF) - self.hole_top), 3),
            "weld_relpose_error": round(self.ctl.weld_relpose_error(), 6),
            "hold_tip": [round(float(x), 5) for x in self.ctl.ee_pose()[0]],
        }
        self.records = []
        self.gt_records = []
        return start

    # ---------------- perception (sim ground truth, expert only) ----------------
    def peg_state(self):
        p = np.asarray(self.data.xpos[self.peg_id], dtype=float).copy()
        R = np.asarray(self.data.xmat[self.peg_id], dtype=float).reshape(3, 3).copy()
        depth = float(max(0.0, self.hole_top - (p[2] - PEG_HALF)))
        xy = float(np.linalg.norm(p[:2] - self.hole_xy))
        vert = float(abs(R[2, 2]))
        return p, R, depth, xy, vert

    def contact_state(self):
        """Contact force summary. Returns (peg_force, total_force, ncon_peg)."""
        from m2_2_2_contact import raw_contact_force
        peg_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.peg_id}
        n_peg = 0
        f_all = 0.0
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            f_all += float(np.linalg.norm(f6[:3]))
            if c.geom1 in peg_geoms or c.geom2 in peg_geoms:
                n_peg += 1
        return raw_contact_force(self.data, self.model, self.peg_id), f_all, n_peg

    # ---------------- recording ----------------
    def _image(self):
        if not self.ecfg.record or not self.cam:
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.ecfg.image_size,
                                            width=self.ecfg.image_size)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = int(self.model.camera(self.cam).id)
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render().copy()

    def _log(self, action, reward, phase, progress, done, fail_reason):
        tip, R = self.ctl.ee_pose()
        peg, Rpeg, depth, xy, vert = self.peg_state()
        f_peg, f_all, n_peg = self.contact_state()
        q = np.asarray(self.data.qpos[self.ctl.ik.qadr], dtype=float)
        qd = np.asarray(self.data.qvel[self.ctl.ik.dofs], dtype=float)
        sat, limited = self.ctl.saturation()
        img = None
        if self.ecfg.record and (len(self.records) % self.ecfg.image_every == 0):
            img = self._image()
        self.records.append({
            "step": len(self.records),
            "image": img,
            "language": self.instruction,
            "q": q.astype(np.float32),
            "qd": qd.astype(np.float32),
            "ee_pos": tip.astype(np.float32),
            "ee_quat": self._quat(R).astype(np.float32),
            "ee_vel": np.asarray(self.data.qvel[self.ctl.ik.dofs], dtype=float).astype(np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "peg_contact_force": float(f_peg),
            "total_contact_force": float(f_all),
            "ncon_peg": int(n_peg),
            "progress": float(progress),
            "phase": phase,
            "reward": float(reward),
            "done": bool(done),
            "saturation": int(sat),
        })
        self.gt_records.append({
            "step": len(self.gt_records),
            "peg_pos": peg.tolist(),
            "peg_quat": self._quat(Rpeg).tolist(),
            "hole_xy": self.hole_xy.tolist(),
            "hole_top": self.hole_top,
            "depth_mm": round(1000.0 * depth, 4),
            "xy_mm": round(1000.0 * xy, 4),
            "verticality": round(vert, 5),
            "peg_contact_force": round(float(f_peg), 5),
            "ncon_peg": int(n_peg),
            "weld_relpose_error": round(self.ctl.weld_relpose_error(), 6),
            "fail_reason": fail_reason if done else "",
        })

    @staticmethod
    def _quat(R):
        tr = float(np.trace(R))
        if tr > 0:
            s = 2.0 * math.sqrt(tr + 1.0)
            q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
        return q / np.linalg.norm(q)

    # ---------------- one control step ----------------
    def reset_command(self):
        tip, R = self.ctl.ee_pose()
        self.cmd_p = np.asarray(tip, dtype=float).copy()
        self.cmd_R = np.asarray(R, dtype=float).copy()

    def step_control(self, target_p, target_R, gain: float = 0.6, step_clip: float = 0.0010,
                     rot_clip: float = 0.01):
        """One Cartesian incremental control step (integral action on the command).

        The commanded tool pose is the controller state: it integrates the
        measured pose error and is then converted to joint targets by the IK. The
        per-step increment is bounded, so the arm follows a smooth path and the
        static servo error is removed over a few steps.
        """
        tip, R = self.ctl.ee_pose()
        ep = np.asarray(target_p, float) - tip
        er = rotation_error(R, np.asarray(target_R, float))
        n = float(np.linalg.norm(ep))
        d_inc = gain * (ep if n <= step_clip else ep * (step_clip / n))
        rn = float(np.linalg.norm(er))
        d_rot = gain * (er if rn <= rot_clip else er * (rot_clip / rn))
        self.cmd_p = self.cmd_p + d_inc
        # Anti-windup: the command may never wander more than 1.5 mm laterally
        # and 4 mm vertically away from the requested pose. Without this the
        # integrator winds up whenever the arm saturates, which in M2.2.1 dragged
        # the peg 35 mm sideways into the hole block.
        off = self.cmd_p - np.asarray(target_p, dtype=float)
        off[:2] = np.clip(off[:2], -0.004, 0.004)
        # z clamp must stay wider than the phase gates below, otherwise the
        # position loop saturates before the gate threshold and the state machine
        # never leaves its phase (this was the M2.2.2 "no descent" root cause).
        off[2] = np.clip(off[2], -0.012, 0.012)
        self.cmd_p = np.asarray(target_p, dtype=float) + off
        # Orientation command tracks the measured orientation directly (no
        # integrator): an integrating rotation command winds up whenever the
        # wrist saturates and tilts the whole arm sideways.
        self.cmd_R = rotvec_to_mat(d_rot) @ R
        res = self.ctl.ik.solve_tip(self.cmd_p, self.cmd_R, np.asarray(self.ctl.q_cmd, dtype=float),
                                    max_iter=200)
        if res.position_error < 2e-3:
            self.ctl.q_cmd = np.asarray(res.q, dtype=float).copy()
        self.ctl.physics(DT)
        action = np.concatenate([d_inc, d_rot, [1.0]])
        return action, float(n)

    # ---------------- full expert episode ----------------
    def run(self) -> EpisodeResult:
        """Coarse approach -> fine align -> slow contact-feedback insertion.

        All lateral targets are absolute (hole centre + fixed pattern offset) so
        the peg can never wander away from the hole. The descent step shrinks as
        soon as contact is detected (compliant-increment behaviour), and a jam
        triggers a retract plus a 4-point local search. Force, displacement and
        step size are always bounded; the controller never keeps pushing.
        """
        cfg = self.ecfg
        start = self.reset()
        approach_z = self.hole_top + 0.050 + TIP_TO_PEG_BOTTOM
        insert_tip_z = self.hole_top - self.depth_full + TIP_TO_PEG_BOTTOM
        phases = []
        peak_force = 0.0
        fail_reason = ""
        phase, phase_steps = "approach", 0
        descend_z = approach_z
        target = np.array([self.hole_xy[0], self.hole_xy[1], approach_z])
        tip_hist = []
        jam = 0
        hold_left = 0
        search_round = 0
        search_idx = 0
        search_pattern = [(0.0, 0.0), (0.0007, 0.0), (0.0, 0.0007), (-0.0007, 0.0), (0.0, -0.0007)]
        consecutive_force = 0
        steps_taken = 0

        def note(name):
            xyz = np.asarray(self.data.xpos[self.peg_id])
            phases.append({"phase": name, "step": steps_taken,
                           "depth_mm": round(1000.0 * float(max(0.0, self.hole_top - (xyz[2] - PEG_HALF))), 3),
                           "xy_mm": round(1000.0 * float(np.linalg.norm(xyz[:2] - self.hole_xy)), 3),
                           "force_n": round(float(self.contact_state()[0]), 3)})

        for step in range(700):
            steps_taken = step
            phase_steps += 1
            _, _, depth, xy, vert = self.peg_state()
            f_peg, _, _ = self.contact_state()
            peak_force = max(peak_force, f_peg)
            tip = np.asarray(self.ctl.ee_pose()[0])
            action = np.zeros(7)
            err = 0.0

            if phase == "approach":
                action, err = self.step_control(target, R_TOP, gain=1.0, step_clip=0.0080)
                if err < 0.0080:
                    phase, phase_steps = "align", 0
                    note("approach_done")
            elif phase == "align":
                action, err = self.step_control(target, R_TOP, gain=0.8, step_clip=0.0012)
                if err < 0.0008 or phase_steps > 60:
                    phase, phase_steps = "descend", 0
                    descend_z = float(tip[2])
                    tip_hist = []
                    note("aligned")
            elif phase == "descend":
                # contact-adaptive step: smaller increments once touching
                step_z = 0.0008 if f_peg < 0.4 else 0.0002
                descend_z = max(insert_tip_z, descend_z - step_z)
                target = np.array([self.hole_xy[0], self.hole_xy[1], descend_z])
                action, err = self.step_control(target, R_TOP, gain=0.9, step_clip=0.0006)
                tip_hist.append(float(tip[2]))
                # no downward progress for STALL_STEPS *while in contact* is a jam
                stalled = (len(tip_hist) > 2 * STALL_STEPS
                           and (tip_hist[-1] - tip_hist[-1 - STALL_STEPS]) > -3e-5
                           and f_peg > 0.3)
                consecutive_force = consecutive_force + 1 if f_peg > FORCE_LIMIT_N else 0
                if stalled or consecutive_force >= 8:
                    note("jam")
                    phase, phase_steps = "retract", 0
                    consecutive_force = 0
                    jam += 1
                elif depth >= self.depth_full - 0.0010 and xy < 0.0020 and f_peg < FORCE_LIMIT_N:
                    phase, phase_steps = "verify", 0
                    hold_left = int(0.8 / DT)
                    note("target_depth")
            elif phase == "retract":
                target = np.array([self.hole_xy[0], self.hole_xy[1], float(tip[2]) + 0.003])
                action, err = self.step_control(target, R_TOP, gain=1.0, step_clip=0.0012)
                if err < 0.0006 or phase_steps > 20:
                    if jam > 2:
                        fail_reason = "jam: repeated insertion failures after local search"
                        break
                    phase, phase_steps = "search", 0
                    search_idx = 0
                    note("retracted")
            elif phase == "search":
                ox, oy = search_pattern[search_idx]
                search_z = approach_z - 0.008
                target = np.array([self.hole_xy[0] + ox, self.hole_xy[1] + oy, search_z])
                action, err = self.step_control(target, R_TOP, gain=1.0, step_clip=0.0015)
                if err < 0.0006 or phase_steps > 25:
                    search_idx += 1
                    phase_steps = 0
                    if search_idx >= len(search_pattern):
                        search_round += 1
                        phase, phase_steps = "descend", 0
                        descend_z = search_z
                        tip_hist = []
                        note("search_done")
            elif phase == "verify":
                target = np.array([self.hole_xy[0], self.hole_xy[1], insert_tip_z])
                action, err = self.step_control(target, R_TOP, gain=0.8, step_clip=0.0004)
                hold_left -= 1
                if hold_left <= 0:
                    break
            else:
                action, err = self.step_control(target, R_TOP)

            if f_peg > FORCE_ABORT_N:
                fail_reason = f"contact force {f_peg:.2f} N above {FORCE_ABORT_N} N"
                self._log(action, -1.0, phase, depth, True, fail_reason)
                break
            reward = 0.0
            if self.gt_records:
                d_prev = self.gt_records[-1]["depth_mm"] / 1000.0
                reward = 40.0 * max(0.0, depth - d_prev) - 0.05 * (1.0 if f_peg > FORCE_LIMIT_N else 0.0)
            self._log(action, reward, phase, depth, False, "")

        _, _, depth, xy, vert = self.peg_state()
        held_success = bool(depth >= SUCCESS_DEPTH_MM / 1000.0 and xy <= SUCCESS_XY_MM / 1000.0
                            and vert >= SUCCESS_VERT)
        depth_before = depth
        release_ok = False
        if depth > 0.005 and xy < 0.004:
            deactivate_weld(self.data)
            self.ctl.set_gripper(False)
            self.ctl.physics(0.3)
            for _ in range(30):
                action, _ = self.step_control(np.array([self.hole_xy[0], self.hole_xy[1],
                                                        insert_tip_z + 0.030]), R_TOP,
                                              gain=1.0, step_clip=0.0015)
                self._log(action, 0.0, "release_retract", depth, False, "")
            self.ctl.physics(0.5)
            _, _, depth_after, xy_after, vert_after = self.peg_state()
            release_ok = bool(depth_after >= SUCCESS_DEPTH_MM / 1000.0
                              and xy_after <= SUCCESS_XY_MM / 1000.0
                              and vert_after >= SUCCESS_VERT
                              and abs(depth_after - depth_before) < 0.003)
            depth, xy, vert = depth_after, xy_after, vert_after
        success = bool(release_ok and peak_force <= FORCE_ABORT_N)
        if not success and not fail_reason:
            if depth < SUCCESS_DEPTH_MM / 1000.0:
                fail_reason = f"insertion depth {1000*depth:.2f} mm < {SUCCESS_DEPTH_MM} mm"
            elif xy > SUCCESS_XY_MM / 1000.0:
                fail_reason = f"lateral error {1000*xy:.2f} mm > {SUCCESS_XY_MM} mm"
            elif vert < SUCCESS_VERT:
                fail_reason = f"verticality {vert:.3f} < {SUCCESS_VERT}"
            else:
                fail_reason = "peg not stable after release"
        note("episode_end")
        result = EpisodeResult(
            level=cfg.level, variant=cfg.variant, seed=cfg.seed, success=success,
            success_held=held_success, depth_mm=round(1000.0 * depth, 3),
            xy_mm=round(1000.0 * xy, 3), verticality=round(vert, 5),
            peak_force_n=round(peak_force, 3), steps=len(self.records),
            fail_reason=fail_reason, phase_log=phases,
            control={"reset": start, "peak_force_n": round(peak_force, 3),
                     "radial_clearance_mm": round(1000.0 * self.radial_clearance, 3),
                     "held_success": held_success, "jam_count": jam},
        )
        if cfg.record:
            result.episode_dir = str(self._save(start, result))
        return result

    def _spiral_offsets(self):
        out = []
        for r in (0.0008, 0.0016):
            for k in range(8):
                a = 2.0 * math.pi * k / 8.0
                out.append((r * math.cos(a), r * math.sin(a)))
        return out

    def _save(self, start, result: EpisodeResult) -> Path:
        cfg = self.ecfg
        tag = f"{cfg.level}_{cfg.variant}_s{cfg.seed:02d}"
        d = cfg.out_dir / "episodes" / tag
        fdir = d / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        frames = [r.pop("image") for r in self.records]
        arrays = {}
        for key in self.records[0].keys():
            vals = [r[key] for r in self.records]
            arrays[key] = np.asarray(vals, dtype=np.float32 if key != "language" and key != "phase" else object)
        np.savez_compressed(d / "observations.npz", **arrays)
        gt = {k: [x[k] for x in self.gt_records] for k in self.gt_records[0].keys()}
        (d / "ground_truth.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
        for i, im in enumerate(frames):
            if im is not None:
                Image.fromarray(im).save(fdir / f"f{i//cfg.image_every:04d}.jpg", quality=88)
        meta = {
            "level": cfg.level, "variant": cfg.variant, "seed": cfg.seed,
            "instruction": self.instruction, "camera": self.cam,
            "control_period_s": DT, "physics_timestep_s": float(self.model.opt.timestep),
            "action": "[dx, dy, dz, drx, dry, drz, gripper_close] tool-frame increments",
            "observation_keys": list(self.records[0].keys()) + ["next_observation via step+1"],
            "ground_truth_keys": list(gt.keys()),
            "grasp_assumption": "peg initialised in the gripper at reset (locking-grasp abstraction)",
            "hole": {"bore_mm": round(1000.0 * self.bore, 3), "depth_mm": round(1000.0 * self.depth_full, 3),
                     "top_m": self.hole_top, "xy": self.hole_xy.tolist(),
                     "radial_clearance_mm": round(1000.0 * self.radial_clearance, 3)},
            "start": start, "result": json.loads(json.dumps(result.__dict__, default=str)),
            "frames_every_n_steps": cfg.image_every,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return d