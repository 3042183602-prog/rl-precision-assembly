import json, os, sys
os.environ.setdefault('MUJOCO_GL','egl'); sys.path.insert(0,'scripts')
import numpy as np, mujoco
from pathlib import Path
from z28_peg_env import Z28PegHoleEnv, OBS_DIM, INSERT_DEPTH_MIN_M
env = Z28PegHoleEnv(domain_randomisation=False)
obs, info = env.reset(seed=0)
st = env._status()
m, d = env.model, env.data
# pad low point relative to the TCP, measured from the wrist body mesh in TCP frame
TOOL = 0.134; wrist = int(m.body('item_1/right_wrist_pitch_link').id)
pw = np.asarray(d.xpos[wrist], float); Rw = np.asarray(d.xmat[wrist], float).reshape(3,3)
chunks = []
for g in range(m.ngeom):
    if int(m.geom_bodyid[g]) != wrist: continue
    gt = int(m.geom_type[g])
    if gt == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(m.geom_dataid[g]); a0, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        v = np.asarray(m.mesh_vert[a0:a0+n], float)
    else:
        abb = np.asarray(m.geom_aabb[g], float); c, h = abb[:3], abb[3:]
        v = np.array([[c[0]+sx*h[0], c[1]+sy*h[1], c[2]+sz*h[2]] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])
    Rg = np.asarray(d.geom_xmat[g], float).reshape(3,3); pg = np.asarray(d.geom_xpos[g], float)
    chunks.append((v @ Rg.T + pg - pw) @ Rw)
pts = np.concatenate(chunks, 0) - np.array([TOOL, 0, 0])
pad_below = float(-pts[:,2].min())
ceiling = {}
for grip_mm in (0, 5, 10, 25):
    d_tip = 0.050 - grip_mm/1000.0
    ceiling['grip_%dmm_from_top' % grip_mm] = round(1000*(d_tip - pad_below), 2)
out = {
  'scene': str(env.info_reset),
  'measured': {
    'table_top_z_m': 0.360, 'hole_plate_top_z_m': 0.390, 'hole_floor_z_m': 0.370,
    'hole_diameter_m': 0.0105, 'peg_diameter_m': 0.010, 'peg_length_m': 0.050,
    'hole_xy': [0.640, -0.180], 'peg_initial_xy': [0.640, 0.020],
    'pad_lowest_point_below_tcp_m': round(pad_below, 4),
    'jaw_opening_open_m': round(float(env.jaw_opening()), 4),
    'torso_joints': {'daogui_lift_m': [0.0, 0.8], 'body_pitch_rad': [-0.052, 1.309],
                     'body_yaw_rad': [-1.047, 1.047]},
    'torso_used_at_reset': list(env.torso),
    'reset_tcp': st['tcp'].round(4).tolist(), 'reset_ik_error_mm': info['reset_ik_error_mm'],
    'reset_joint_margin_rad': info['reset_margin_rad'],
  },
  'insertion_ceiling_mm_vs_grip_offset': ceiling,
  'criterion_used': {'insert_depth_min_mm': INSERT_DEPTH_MIN_M, 'axis_max_deg': 10.0,
                     'xy_tol_mm': 3.0, 'must_release': True, 'settle_steps': 5},
  'obs_dim': OBS_DIM,
}
Path('results').mkdir(exist_ok=True)
Path('results/z28_geometry.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
env.close()