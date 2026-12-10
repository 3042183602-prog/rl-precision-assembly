"""Z1 grasp, contact-grasp verification (mode B): the TCP is driven to the grasp pose from the
model neutral pose with the verified servo, then the jaws close on REAL contact, the object is
lifted 80 mm, held 3 s and released. No weld, no mocap, no object-qpos writes.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from z1_grasp_demo import GraspDemo
from z1_grasp_scene import build_scene

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "z1_grasp_contact"
demo = GraspDemo(build_scene(), out)
ik, sik, d, m = demo.ik, demo.sik, demo.d, demo.m
demo.phase = "settle"
demo.hold(0.3, (0.0, 0.0))
obj = np.asarray(demo.cyl()["pos"], float)
rep = {"mode": "contact-grasp verification (arm starts from the neutral pose)",
       "object_at_rest": {"pos": [round(float(x), 5) for x in obj],
                          "z": round(float(obj[2]), 5),
                          "expected": round(demo.cyl_rest_z, 5)}}
grasp_tcp = np.array([obj[0] - 0.00475, obj[1], 0.200], dtype=float)
rep["waypoints"] = {}
rep["waypoints"]["grasp"] = demo.servo_to(grasp_tcp, (0.0, 0.0), tol_mm=2.0, max_iters=120,
                                          settle=0.05, step_mm=8.0)
rep["jaw_at_grasp"] = demo.jaw_gap()
rep["object_after_approach"] = [round(float(x), 5) for x in demo.cyl()["pos"]]
rep["contact_before_close"] = demo.finger_force()
demo.phase = "close"
close = demo.close_until_contact(force_target=2.0)
rep["close"] = {k: v for k, v in close.items() if k != "history"}
rep["close_history_tail"] = close["history"]
z0 = demo.cyl()["z"]
demo.phase = "lift"
p_g, _ = demo.tcp()
cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
for k in range(1, 6):
    demo.servo_to(p_g + np.array([0.0, 0.0, 0.016 * k]), cmd_f, tol_mm=3.0, max_iters=40,
                  settle=0.05, step_mm=10.0)
z1 = demo.cyl()["z"]
demo.phase = "hold"
drift = 0.0; fmin = 1e9
for _ in range(300):
    demo.step(cmd_f, 0.01); demo.log()
    drift = max(drift, abs(demo.cyl()["z"] - z1))
    fc = demo.finger_force(); fmin = min(fmin, min(fc["left"], fc["right"]))
demo.phase = "release"
for k in range(1, 13):
    s = k / 12.0
    demo.step((cmd_f[0] * (1 - s), cmd_f[1] * (1 - s)), 0.02); demo.log()
demo.hold(1.5, (0.0, 0.0))
c_end = demo.cyl()
rep["lift_hold"] = {"z_before": round(z0, 5), "z_after": round(z1, 5),
                    "lift_mm": round(1000 * (z1 - z0), 2),
                    "hold_seconds": 3.0, "hold_max_drift_mm": round(1000 * drift, 3),
                    "hold_min_pad_force_n": round(fmin, 3)}
rep["release"] = {"z_at_release": round(z1, 5), "z_final": round(c_end["z"], 5),
                  "fell_mm": round(1000 * (z1 - c_end["z"]), 2),
                  "landed_mm_from_rest": round(1000 * abs(c_end["z"] - demo.cyl_rest_z), 3),
                  "final_vel": round(c_end["vel"], 5)}
rep["checks"] = {
    "object_on_pedestal_at_start": bool(abs(obj[2] - demo.cyl_rest_z) < 2e-3),
    "tcp_reached_grasp_pose_<3mm": bool(rep["waypoints"]["grasp"]["error_mm"] < 3.0),
    "pads_straddle_object": bool(rep["jaw_at_grasp"].get("straddles", False)),
    "both_pads_in_contact": bool(min(close["force_left_n"], close["force_right_n"]) >= 0.5),
    "object_lifted_>=50mm": bool(rep["lift_hold"]["lift_mm"] >= 50.0),
    "held_3s_drift_<=3mm": bool(rep["lift_hold"]["hold_max_drift_mm"] <= 3.0),
    "release_fell_>=40mm": bool(rep["release"]["fell_mm"] >= 40.0),
    "no_equality": bool(m.neq == 0), "no_mocap": bool(m.nmocap == 0),
    "no_object_qpos_written": bool(demo.cyl_qpos_writes == 0),
}
rep["success"] = bool(all(rep["checks"].values()))
demo.write(rep)
print(json.dumps({k: rep[k] for k in ("waypoints", "jaw_at_grasp", "close", "lift_hold", "release")},
                 indent=1, default=str)[:1400])
for k, v in rep["checks"].items():
    print("  %-32s %s" % (k, "PASS" if v else "FAIL"))
print("  SUCCESS:", rep["success"])