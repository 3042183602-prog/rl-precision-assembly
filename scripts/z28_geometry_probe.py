"""M2.8 geometry probe: measure the peg-in-hole scene instead of trusting the parameters.

Everything the M2.8 design rests on is measured here on the compiled MuJoCo model:
  * the bore radius, from the innermost points of the 32 wall boxes (the scene parameter
    hole_diameter_m is NOT the geometry - it used to claim 13 mm while the walls are 12.1 mm);
  * the radial clearance for a given peg radius and the maximum lean angle of a peg standing only
    bore_depth deep in the bore, atan(clearance / bore_depth) - this is what makes a thin peg topple
    out of the 3 mm centre tolerance after the jaws open;
  * the gripper envelope (how far the pads and the finger body reach below the TCP) and the deepest
    insertion the finger body allows;
  * how far the wrist can rotate from a lifted posture.

Writes results/z28/geometry_m2_8.json.
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import mujoco

from z28_peg_env import (CHAMFER_M, HOLE_DIAMETER_M, PEG_LENGTH_M, PEG_RADIUS_M, Z28PegHoleEnv)


def bore_geometry(env: Z28PegHoleEnv) -> dict:
    m, d = env.model, env.data
    env.reset(seed=0, options={"peg_jitter": 0.0})
    mujoco.mj_forward(m, d)
    hole = np.asarray(env.hole_xy, float)
    radii, z_lo, z_hi = [], [], []
    for i in range(m.ngeom):
        name = m.geom(i).name
        if not name.startswith("hole_wall"):
            continue
        R = d.geom_xmat[i].reshape(3, 3)
        p = d.geom_xpos[i]
        half = np.asarray(m.geom(i).size, float)
        z_lo.append(float(p[2]) - float(half[2]))
        z_hi.append(float(p[2]) + float(half[2]))
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    c = p + R @ (half * np.array([sx, sy, sz]))
                    radii.append(float(np.linalg.norm(c[:2] - hole)))
    return {"bore_inner_radius_mm": 1000.0 * min(radii),
            "bore_diameter_mm": 2000.0 * min(radii),
            "bore_depth_mm": 1000.0 * (max(z_hi) - min(z_lo)),
            "plate_top_m": float(env.plate_top_z),
            "parameter_hole_diameter_mm": 1000.0 * HOLE_DIAMETER_M,
            "n_wall_boxes": len(radii) // 8}


def clearance_table(bore_radius_m: float, bore_depth: float) -> list:
    rows = []
    for r_mm in (4.0, 4.5, 5.0, 5.5, 6.0):
        clear = bore_radius_m - r_mm * 1e-3
        rows.append({"peg_diameter_mm": 2.0 * r_mm,
                     "radial_clearance_mm": 1000.0 * clear,
                     "max_lean_deg": math.degrees(math.atan(clear / bore_depth)),
                     "fits": bool(clear > 0.0)})
    return rows


def gripper_envelope(env: Z28PegHoleEnv) -> dict:
    m, d = env.model, env.data
    env.reset(seed=0, options={"peg_jitter": 0.0})
    mujoco.mj_forward(m, d)
    tcp, _ = env.sik.tcp()
    out = {}
    for name in ("item_1/right_jaw_left_finger_link", "item_1/right_jaw_right_finger_link"):
        bid = m.body(name).id
        zs = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != bid:
                continue
            R = d.geom_xmat[g].reshape(3, 3)
            half = np.asarray(m.geom(g).size, float)
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        c = d.geom_xpos[g] + R @ (half * np.array([sx, sy, sz]))
                        zs.append(float(c[2]))
        out[name.split("/")[-1]] = {"lowest_below_tcp_mm": 1000.0 * (float(tcp[2]) - min(zs)),
                                    "highest_above_tcp_mm": 1000.0 * (max(zs) - float(tcp[2]))}
    out["pad_centre_x_mm"] = 1000.0 * float(env.pad_centre_x)
    out["pad_half_z_mm"] = 1000.0 * float(env.pad_half_z)
    out["worst_case_finger_body_below_tcp_mm"] = max(v["lowest_below_tcp_mm"] for v in out.values()
                                                     if isinstance(v, dict))
    return out


def _rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    if q[0] < 0.0:
        q = -q
    ang = 2.0 * math.atan2(float(np.linalg.norm(q[1:])), float(q[0]))
    n = float(np.linalg.norm(q[1:]))
    return np.zeros(3) if n < 1e-12 else ang * q[1:] / n


def wrist_rotation_range(env: Z28PegHoleEnv) -> dict:
    """Sweep postures, rotate the tool with a[4] = +1, and report the rotation actually achieved.

    NOTE: sik.tcp() hands back its cached arrays, so every pose must be COPIED - comparing the
    cached views directly reported 0.0 deg for every trial (the two "different" poses were the same
    buffer), which is exactly how the earlier "the arm cannot rotate" claim was produced.
    """
    trials = []
    for z in (0.50, 0.55, 0.60, 0.65):
        env.reset(seed=0, options={"peg_jitter": 0.0})
        target = np.array([0.560, 0.020, z])
        for _ in range(60):
            tcp = np.array(env.sik.tcp()[0], float)
            if float(np.linalg.norm(target - tcp)) < 0.0015:
                break
            dp = np.clip(0.35 * (target - tcp) / 0.010, -1.0, 1.0)
            env.step(np.array([dp[0], dp[1], dp[2], 0.0, 0.0, 0.0, 1.0], np.float32))
        tcp1 = np.array(env.sik.tcp()[0], float)
        R1 = np.array(env.sik.tcp()[1], float)
        info = {}
        for _ in range(30):
            _, _, _, _, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], np.float32))
        tcp2 = np.array(env.sik.tcp()[0], float)
        R2 = np.array(env.sik.tcp()[1], float)
        ang = math.degrees(float(np.linalg.norm(_rotvec(R1.T @ R2))))
        trials.append({"target_z_m": z, "commanded_deg": 30 * 0.050 * 180.0 / math.pi,
                       "achieved_deg": ang,
                       "position_drift_mm": 1000.0 * float(np.linalg.norm(tcp2 - tcp1)),
                       "ik_pos_error_mm": 1000.0 * float(info.get("ik_pos_error_m", 0.0)),
                       "ik_joint_margin_rad": float(info.get("ik_joint_margin_rad", 0.0))})
    best = max(trials, key=lambda t: t["achieved_deg"])
    return {"trials": trials, "best": best}


def main() -> int:
    env = Z28PegHoleEnv(peg_mode="upright", peg_length_m=PEG_LENGTH_M, peg_radius_m=PEG_RADIUS_M,
                        chamfer_m=CHAMFER_M)
    bore = bore_geometry(env)
    result = {
        "bore": bore,
        "chosen_peg": {"length_mm": 1000.0 * PEG_LENGTH_M, "diameter_mm": 2000.0 * PEG_RADIUS_M,
                       "radius_mm": 1000.0 * PEG_RADIUS_M,
                       "chamfer_mm": 1000.0 * CHAMFER_M,
                       "radial_clearance_mm": bore["bore_inner_radius_mm"] - 1000.0 * PEG_RADIUS_M,
                       "max_lean_deg": math.degrees(math.atan(
                           (1e-3 * bore["bore_inner_radius_mm"] - PEG_RADIUS_M)
                           / (1e-3 * bore["bore_depth_mm"])))},
        "clearance_table": clearance_table(1e-3 * bore["bore_inner_radius_mm"],
                                           1e-3 * bore["bore_depth_mm"]),
        "gripper_envelope": gripper_envelope(env),
        "wrist": wrist_rotation_range(env),
        "notes": [
            "the bore is a scalloped ring of 32 boxes: the innermost corner of a box is the contact",
            "a peg standing only bore_depth deep in the bore can lean atan(clearance/bore_depth);",
            "at 7 deg lean the peg centre moves ~6 mm, which fails the 3 mm centre tolerance, so the",
            "peg was thickened from 8 mm to 10 mm (clearance 1.07 mm, lean <= 3.1 deg) and the bore",
            "entrance got a 2.5 mm 45 deg lead-in chamfer (standard assembly feature, not a criterion",
            "change: the success predicate is untouched)",
        ],
    }
    out = Path("results/z28/geometry_m2_8.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    env.close()
    print(json.dumps({k: v for k, v in result.items() if k != "clearance_table"}, indent=1))
    print("clearance table:")
    for row in result["clearance_table"]:
        print("  peg %4.1f mm  clearance %5.2f mm  max lean %5.2f deg  fits %s"
              % (row["peg_diameter_mm"], row["radial_clearance_mm"], row["max_lean_deg"],
                 row["fits"]))
    print("written", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
