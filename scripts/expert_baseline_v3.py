"""Privileged scripted Expert, v3: PD lateral loop (the missing damping).

v1 diverged (lateral error grew to 40 mm) and v2 stalled (never held alignment):
both used a pure proportional lateral law against a servo with several steps of lag,
which is a classic limit cycle. v3 adds velocity damping from the measured peg
velocity, gates the descent on the SUCCESS lateral tolerance (not on one clearance,
which is unreachable), and keeps the force guard. Still a privileged baseline.
"""
import numpy as np

from h1_assembly import spec


class ExpertControllerV3:
    def __init__(self, kp_div=2.0, kd=0.20, down=0.6, force_soft=4.0, force_hard=8.0,
                 tilt_limit_deg=4.0):
        self.kp_div = float(kp_div)
        self.kd = float(kd)
        self.down = float(down)
        self.force_soft = float(force_soft)
        self.force_hard = float(force_hard)
        self.tilt_limit = np.radians(float(tilt_limit_deg))

    def act(self, env):
        p = env.perc
        tip = p.peg_tip()
        vel = p.peg_vel()
        lat = p.lateral_m()
        clearance = p.radial_clearance_m()
        depth = p.depth_m()
        a = np.zeros(spec.ACTION_DIM)
        scale = spec.ACTION_POS_SCALE_M * self.kp_div
        ex = p.hole_axis_xy[0] - tip[0] - self.kd * vel[0]
        ey = p.hole_axis_xy[1] - tip[1] - self.kd * vel[1]
        a[0] = np.clip(ex / scale, -1.0, 1.0)
        a[1] = np.clip(ey / scale, -1.0, 1.0)
        axis = p.peg_axis()
        corr = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        a[3] = np.clip(corr[0] / 0.05, -0.15, 0.15)
        a[4] = np.clip(corr[1] / 0.05, -0.15, 0.15)
        target = min(0.80 * p._usable_depth(), spec.SUCCESS_DEPTH_M + 0.0015)
        force = p.contact_force_norm()
        if force > self.force_hard or p.tilt_rad() > self.tilt_limit:
            return a.astype(np.float32), "backoff"
        # descend once the peg is inside the success lateral tolerance, which is the
        # condition the chamfer/bore actually provides
        if lat > clearance + spec.SUCCESS_LATERAL_MARGIN_M:
            return a.astype(np.float32), "align"
        err = target - depth
        if err <= 0.0:
            return a.astype(np.float32), "hold"
        a[2] = float(np.clip(-err / (2.5 * spec.ACTION_POS_SCALE_M), -self.down, 0.0))
        if force > self.force_soft:
            a[2] *= 0.25
        return a.astype(np.float32), "insert"