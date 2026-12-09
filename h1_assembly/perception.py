"""Perception for the H1 peg-in-hole task.

Three groups, each with an explicit provenance note so nothing is confused with
ground truth:

1. Geometry  - read from MuJoCo body/site poses. In a real twin these are the
               *simulator* state; they are used for the reward, the success
               criterion, and (for the non-visual observation) they are the
               proprioceptive channels a real arm would report. They are NOT
               labelled as vision.
2. Force     - a 6-D wrench computed from MuJoCo contact forces on the peg,
               reported in tool and world frames. This is the "six-axis F/T
               sensor interface": it aggregates the real contact solver output,
               exactly what a wrist F/T sensor would measure, and it is computed
               from contacts, NOT read from a sensor element (the upstream MJCF
               has nsensor=0).
3. Vision    - features derived ONLY from a rendered camera image (segmentation
               rendering), never from body poses. error_report() measures the
               estimator error against the true pose so its accuracy is
               documented rather than assumed.
"""
from __future__ import annotations

import numpy as np

import mujoco


class AssemblyPerception:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, level: str,
                 peg_body: str = "peg_root", hole_body: str = "hole_root",
                 tool_body: str = "item_1/right_wrist_pitch_link"):
        self.m = model
        self.d = data
        self.level = level
        self.peg_bid = int(model.body(peg_body).id)
        self.hole_bid = int(model.body(hole_body).id)
        self.tool_bid = int(model.body(tool_body).id)
        self.peg_geom_ids = {g for g in range(model.ngeom)
                             if model.geom_bodyid[g] == self.peg_bid}
        self.hole_geom_ids = {g for g in range(model.ngeom)
                              if model.geom_bodyid[g] == self.hole_bid}
        # The peg is held by a rigid weld, so it can be driven INTO its own gripper
        # pads. Those contacts are not the assembly task: measured on an aggressive
        # scripted controller, a peg-vs-finger contact reported 5.9 mm "penetration"
        # with 0 N of task force while the peg tip was still 16 mm above the bore
        # mouth. Every force / penetration metric below therefore ignores contacts
        # against the robot arm and counts only peg-vs-fixture contact.
        self.robot_geom_ids = {g for g in range(model.ngeom)
                               if model.body(int(model.geom_bodyid[g])).name.startswith("item_1/")}
        self.tip_sid = int(model.site("peg_tip").id)
        self.hole_origin = np.asarray(model.body(hole_body).pos, dtype=float).copy()
        self.hole_mouth_z = self._derive_mouth_z()
        self.hole_axis_xy = self.hole_origin[:2].copy()
        self.bore_radius_m = self._bore_radius_from_geoms()

    # ------------------------------------------------------------------ geometry
    def _derive_mouth_z(self) -> float:
        best = -np.inf
        for g in self.hole_geom_ids:
            if int(self.m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            zc = float(self.hole_origin[2]) + float(self.m.geom_pos[g][2])
            ztop = zc + float(self.m.geom_size[g][2])
            best = max(best, ztop)
        return float(best if np.isfinite(best) else self.hole_origin[2] + 0.025)

    def _bore_radius_from_geoms(self) -> float:
        """Measure the bore radius by ray-casting the real collision geometry.

        Rays leave the bore axis horizontally at mid-depth in 24 directions; the
        shortest hit (with the peg body excluded) is the wall distance. This
        measures the asset instead of trusting a config number and is immune to
        how the wall boxes happen to be oriented.
        """
        z = self.hole_mouth_z - 0.004
        best = np.inf
        geomid = np.zeros(1, dtype=np.int32)
        for k in range(24):
            th = 2.0 * np.pi * k / 24.0
            pnt = np.array([self.hole_axis_xy[0], self.hole_axis_xy[1], z])
            vec = np.array([np.cos(th), np.sin(th), 0.0])
            dist = mujoco.mj_ray(self.m, self.d, pnt, vec, None, 1, self.peg_bid, geomid)
            if dist >= 0 and np.isfinite(dist):
                best = min(best, float(dist))
        r_min = best
        if not np.isfinite(r_min):
            from .spec import bore_radius
            return bore_radius(self.level)
        return float(r_min)

    def peg_pos(self) -> np.ndarray:
        return np.asarray(self.d.body(self.peg_bid).xpos, dtype=float).copy()

    def peg_rot(self) -> np.ndarray:
        return np.asarray(self.d.body(self.peg_bid).xmat, dtype=float).reshape(3, 3).copy()

    def peg_axis(self) -> np.ndarray:
        """Peg long axis in world (the cylinder local z), unit length."""
        a = self.peg_rot()[:, 2]
        n = float(np.linalg.norm(a))
        return a / (n if n > 1e-12 else 1.0)

    def peg_tip(self) -> np.ndarray:
        return np.asarray(self.d.site_xpos[self.tip_sid], dtype=float).copy()

    def peg_vel(self) -> np.ndarray:
        j = int(self.m.body(self.peg_bid).jntadr[0])
        qa = int(self.m.jnt_dofadr[j])
        return np.asarray(self.d.qvel[qa:qa + 3], dtype=float).copy()

    def tool_rot(self) -> np.ndarray:
        return np.asarray(self.d.body(self.tool_bid).xmat, dtype=float).reshape(3, 3).copy()

    def lateral_m(self) -> float:
        tip = self.peg_tip()
        return float(np.linalg.norm(tip[:2] - self.hole_axis_xy))

    def depth_m(self) -> float:
        """Insertion depth of the peg tip below the bore mouth, clamped to >= 0."""
        return float(max(0.0, self.hole_mouth_z - self.peg_tip()[2]))

    def raw_depth_m(self) -> float:
        return float(self.hole_mouth_z - self.peg_tip()[2])

    def tilt_rad(self) -> float:
        a = self.peg_axis()
        return float(np.arccos(np.clip(abs(float(a[2])), -1.0, 1.0)))

    def tilt_deg(self) -> float:
        return float(np.degrees(self.tilt_rad()))

    def peg_radius_m(self) -> float:
        """Peg radius read from the compiled asset (so part-tolerance DR is respected)."""
        if not self.peg_geom_ids:
            from .spec import PEG_RADIUS_M
            return PEG_RADIUS_M
        g = sorted(self.peg_geom_ids)[0]
        return float(self.m.geom_size[g][0])

    def radial_clearance_m(self) -> float:
        return float(self.bore_radius_m - self.peg_radius_m())

    def in_bore(self) -> bool:
        from .spec import SUCCESS_LATERAL_MARGIN_M
        return bool(self.lateral_m() <= self.radial_clearance_m() + SUCCESS_LATERAL_MARGIN_M)

    def pos_error_hole_frame(self) -> np.ndarray:
        tip = self.peg_tip()
        return np.array([tip[0] - self.hole_axis_xy[0],
                         tip[1] - self.hole_axis_xy[1],
                         tip[2] - self.hole_mouth_z], dtype=float)

    def rot_error_rotvec(self) -> np.ndarray:
        """Small-angle rotation vector that would align the peg axis with world +z."""
        a = self.peg_axis()
        if a[2] < 0:
            a = -a
        up = np.array([0.0, 0.0, 1.0])
        axis = np.cross(a, up)
        s = float(np.linalg.norm(axis))
        c = float(np.dot(a, up))
        ang = float(np.arctan2(s, c))
        if s < 1e-9:
            return np.zeros(3)
        return axis / s * ang

    # ------------------------------------------------------------------ force
    def _is_task_contact(self, g1: int, g2: int) -> bool:
        """True when this contact is peg-vs-fixture, i.e. part of the assembly task."""
        peg = (g1 in self.peg_geom_ids) or (g2 in self.peg_geom_ids)
        if not peg:
            return False
        return not ((g1 in self.robot_geom_ids) or (g2 in self.robot_geom_ids))

    def wrench_world(self):
        """Sum of contact forces/torques acting ON the peg, world frame, about the peg tip."""
        f_sum = np.zeros(3)
        t_sum = np.zeros(3)
        tip = self.peg_tip()
        n = 0
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if not self._is_task_contact(g1, g2):
                continue
            peg_is_1 = g1 in self.peg_geom_ids
            peg_is_2 = g2 in self.peg_geom_ids
            f6 = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            frame = np.asarray(con.frame, dtype=float).reshape(3, 3)
            f_world = frame @ f6[:3]
            t_world = frame @ f6[3:]
            if peg_is_2 and not peg_is_1:
                f_world = -f_world
                t_world = -t_world
            f_sum = f_sum + f_world
            cp = np.asarray(con.pos, dtype=float)
            t_sum = t_sum + t_world + np.cross(cp - tip, f_world)
            n += 1
        return f_sum, t_sum, n

    def wrench_tool(self) -> np.ndarray:
        """6-D wrench on the peg in the tool frame: [fx,fy,fz,mx,my,mz]."""
        f_w, t_w, _ = self.wrench_world()
        R = self.tool_rot()
        return np.concatenate([R.T @ f_w, R.T @ t_w])

    def contact_force_norm(self) -> float:
        f_w, _, _ = self.wrench_world()
        return float(np.linalg.norm(f_w))

    def peak_point_force(self) -> float:
        """Largest single-contact force magnitude on the peg (impact detection)."""
        peak = 0.0
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            if not self._is_task_contact(int(con.geom1), int(con.geom2)):
                continue
            f6 = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            frame = np.asarray(con.frame, dtype=float).reshape(3, 3)
            peak = max(peak, float(np.linalg.norm(frame @ f6[:3])))
        return peak

    def max_penetration_m(self) -> float:
        """Deepest interpenetration among peg contacts (m, >= 0).

        A rigid grasp weld lets the arm force the peg into the fixture; without this
        measure an episode can 'succeed' by pushing the peg through the hole wall or
        the bore floor instead of inserting it. contact.dist is the signed distance
        between the colliding geoms, so a negative value is real penetration.
        """
        worst = 0.0
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            if not self._is_task_contact(int(con.geom1), int(con.geom2)):
                continue
            dist = float(con.dist)
            if dist < 0.0:
                worst = max(worst, -dist)
        return float(worst)

    def n_peg_contacts(self) -> int:
        n = 0
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            if self._is_task_contact(int(con.geom1), int(con.geom2)):
                n += 1
        return n

    def _usable_depth(self) -> float:
        floor = np.inf
        for g in self.hole_geom_ids:
            if str(self.m.geom(g).name) != "hole_bottom":
                continue
            zc = float(self.hole_origin[2]) + float(self.m.geom_pos[g][2])
            floor = min(floor, zc + float(self.m.geom_size[g][2]))
        if not np.isfinite(floor):
            return 0.020
        return float(self.hole_mouth_z - floor)

    # ------------------------------------------------------------------ success
    def success(self) -> bool:
        """Geometric success: real positions/radii, not a bare depth threshold."""
        from .spec import (SUCCESS_DEPTH_M, SUCCESS_TILT_DEG, SUCCESS_LATERAL_MARGIN_M,
                           SUCCESS_FORCE_LIMIT_N, DEPTH_OVERSHOOT_LIMIT_M,
                           SUCCESS_MAX_PENETRATION_M)
        depth = self.raw_depth_m()
        return bool(
            depth >= SUCCESS_DEPTH_M
            and depth <= self._usable_depth() + DEPTH_OVERSHOOT_LIMIT_M
            and self.lateral_m() <= self.radial_clearance_m() + SUCCESS_LATERAL_MARGIN_M
            and self.tilt_deg() <= SUCCESS_TILT_DEG
            and self.contact_force_norm() <= SUCCESS_FORCE_LIMIT_N
            and self.max_penetration_m() <= SUCCESS_MAX_PENETRATION_M
        )

class RgbSegmentationVision:
    """Vision features from a RENDERED RGB image (never from body poses).

    MuJoCo segmentation buffers proved unstable with the scene fixed camera
    (renderer raised IndexError on the segid lookup), so the estimator works on the
    RGB image instead: the peg material is bright grey-blue (0.72/0.75/0.80) while the
    hole block is dark (0.30/0.32/0.36), so a luminance window separates them. The
    image is a real camera render, so pixel quantisation, occlusion by the gripper and
    lighting all affect it. error_report() documents the measured accuracy against
    the true pose instead of assuming it.
    """

    def __init__(self, model, data, perception, camera: str = "peg_in_hole_assembly",
                 height: int = 96, width: int = 96):
        self.m = model
        self.d = data
        self.p = perception
        self.h = int(height)
        self.w = int(width)
        self.cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera))
        if self.cam_id < 0:
            raise RuntimeError("camera %r not found in model" % camera)
        self.renderer = mujoco.Renderer(model, height=self.h, width=self.w)
        self._cam = mujoco.MjvCamera()
        self._cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        self._cam.fixedcamid = self.cam_id
        self._last = {}
        # luminance windows calibrated once from the rendered materials
        self.peg_lum_min = 150.0
        self.block_lum = (55.0, 120.0)

    @property
    def dim(self) -> int:
        return 4

    def _render(self) -> np.ndarray:
        self.renderer.update_scene(self.d, camera=self._cam)
        return np.asarray(self.renderer.render(), dtype=np.float64)

    def observe(self) -> np.ndarray:
        img = self._render()
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        lum = img.mean(axis=2)
        peg_mask = lum > self.peg_lum_min
        block_mask = (lum > self.block_lum[0]) & (lum < self.block_lum[1])
        # ignore the top third (background / skybox) and thin out noise
        peg_mask[: self.h // 3, :] = False
        block_mask[: self.h // 3, :] = False
        if peg_mask.sum() < 8 or block_mask.sum() < 8:
            self._last = {"ok": False, "peg_px": int(peg_mask.sum()),
                          "block_px": int(block_mask.sum())}
            return np.zeros(self.dim, dtype=np.float32)
        pu, pv = np.nonzero(peg_mask)
        bu, bv = np.nonzero(block_mask)
        # the bore mouth is the dark block; its widest row gives the pixel scale
        widths = np.array([np.count_nonzero(block_mask[row]) for row in range(self.h)], float)
        block_w_px = float(widths.max())
        scale = (2.0 * self.p.bore_radius_m) / max(block_w_px, 1.0)
        # peg centroid minus block centroid, in metres using that scale
        du = (float(pu.mean()) - float(bu.mean())) * scale
        dv = (float(pv.mean()) - float(bv.mean())) * scale
        vis = float(peg_mask.sum()) / float(self.w * self.h)
        self._last = {"ok": True, "du_m": du, "dv_m": dv, "visibility": vis,
                      "scale_m_per_px": scale, "block_w_px": block_w_px,
                      "peg_px": int(peg_mask.sum()), "block_px": int(block_mask.sum())}
        norm = 0.02
        return np.array([np.clip(du / norm, -5, 5), np.clip(dv / norm, -5, 5),
                         np.clip(vis * 20.0, 0, 5),
                         np.clip(float(np.hypot(du, dv)) / norm, 0, 5)], dtype=np.float32)

    def error_report(self) -> dict:
        """Compare the rendered-image lateral estimate with the true lateral offset."""
        f = self.observe()
        true_lat = self.p.lateral_m()
        est = float(f[3]) * 0.02
        return {"true_lateral_m": true_lat, "vision_lateral_est_m": est,
                "abs_error_m": abs(est - true_lat), "raw": dict(self._last)}

