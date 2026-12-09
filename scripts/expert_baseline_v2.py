"""Privileged scripted Expert baseline, v2 (bounded revision of expert_baseline.py).

Why v2 exists: the original controller set the lateral gain to 1 / (1.5 * 10 mm),
which with the servo delay produces a limit cycle of 0.3-10 mm at L2 and tighter,
so it never holds an alignment good enough to insert. v2 damps the lateral loop,
descends only when the peg is inside ONE radial clearance (the geometric condition
under which the bore can capture the peg), and ramps the last millimetre.
Both versions read the TRUE peg/bore pose, so this is a privileged baseline.
"""
import numpy as np

from h1_assembly import spec


class ExpertControllerV2:
    def __init__(self, lat_gain_div=3.0, down=0.5, force_soft=4.0, force_hard=6.0,
                 tilt_limit_deg=3.0):
        self.lat_gain_div = float(lat_gain_div)
        self.down = float(down)
        self.force_soft = float(force_soft)
        self.force_hard = float(force_hard)
        self.tilt_limit = np.radians(float(tilt_limit_deg))

    def act(self, env):
        p = env.perc
        tip = p.peg_tip()
        lat = p.lateral_m()
        clearance = p.radial_clearance_m()
        depth = p.depth_m()
        a = np.zeros(spec.ACTION_DIM)
        ex = p.hole_axis_xy[0] - tip[0]
        ey = p.hole_axis_xy[1] - tip[1]
        scale = spec.ACTION_POS_SCALE_M * self.lat_gain_div
        a[0] = np.clip(ex / scale, -1.0, 1.0)
        a[1] = np.clip(ey / scale, -1.0, 1.0)
        axis = p.peg_axis()
        corr = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        a[3] = np.clip(corr[0] / 0.05, -0.15, 0.15)
        a[4] = np.clip(corr[1] / 0.05, -0.15, 0.15)
        target = min(0.80 * p._usable_depth(), spec.SUCCESS_DEPTH_M + 0.0015)
        force = p.contact_force_norm()
        tilt = p.tilt_rad()
        if lat > clearance:
            return a.astype(np.float32), "align"
        if force > self.force_hard or tilt > self.tilt_limit:
            return a.astype(np.float32), "backoff"
        err = target - depth
        if err <= 0.0:
            return a.astype(np.float32), "hold"
        a[2] = float(np.clip(-err / (3.0 * spec.ACTION_POS_SCALE_M), -self.down, 0.0))
        if force > self.force_soft:
            a[2] *= 0.25
        return a.astype(np.float32), "insert"