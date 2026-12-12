"""M2.8 peg-in-hole videos: the scripted expert (both conditions) and the behaviour-cloned student.

One control step = control_dt 0.04 s = 25 Hz, so one rendered frame per control step gives a
continuous 25 fps video that starts at the original reset (no cuts, no replay of a stored state).
The student video is kept even when it fails: it is the honest record of what BC+DAgger reaches.
"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, json
import imageio.v2 as imageio
from pathlib import Path
from z28_pipeline import load_student, make_policy
from z28_peg_env import Z28PegHoleEnv
from z28_expert import PegExpertLabeler

OUT = Path("results/z28/videos"); OUT.mkdir(parents=True, exist_ok=True)
FPS = 25


def run(env, seed, dr, policy=None, expert=False):
    obs, info = env.reset(seed=seed, options={"peg_jitter": 1.0 if dr else 0.0})
    lab = PegExpertLabeler(env) if expert else None
    frames, phases = [], []
    steps = 0
    while True:
        if expert:
            action, meta = lab.label(env)
            phases.append(meta["phase"])
        else:
            action = policy(obs)
        obs, r, term, trunc, info = env.step(action)
        frames.append(env.render())
        steps += 1
        if term or trunc:
            break
    st = env._status()
    return {"frames": frames, "steps": steps, "success": bool(info["success"]), "status": st,
            "phases": phases}


made = {}
env = Z28PegHoleEnv(domain_randomisation=True, render_mode="rgb_array", peg_mode="upright",
                    peg_length_m=0.120)
jobs = [
    ("expert_nominal", 21000, False, None, True),
    ("expert_pose_dr", 21000, True, None, True),
]
for name, seed, dr, pol, expert in jobs:
    out = run(env, seed, dr, pol, expert)
    label = "SUCCESS" if out["success"] else "FAILURE"
    p = OUT / ("%s_%s_seed%d.mp4" % (name, label.lower(), seed))
    w = imageio.get_writer(str(p), fps=FPS, codec="libx264", quality=8, macro_block_size=None)
    for f in out["frames"]:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()
    made[p.name] = {"policy": "scripted expert (PegExpertLabeler)", "condition": name,
                    "seed": seed, "success": out["success"], "steps": out["steps"],
                    "depth_mm": 1000.0 * float(out["status"]["insert_depth_m"]),
                    "tilt_deg": float(out["status"]["tilt_deg"]),
                    "frames": len(out["frames"]), "fps": FPS, "label": label,
                    "note": "continuous from the original reset, expert on (reference solution)"}
    print("%-16s %-7s seed %d steps %3d frames %3d -> %s" % (name, label, seed, out["steps"],
                                                             len(out["frames"]), p.name))

net = load_student("results/z28/dagger/round03/student_dagger_r3.pt")
pol = make_policy(net)
for name, seed, dr in (("student_pose_dr", 94000, True), ("student_nominal", 94000, False)):
    out = run(env, seed, dr, pol, False)
    label = "SUCCESS" if out["success"] else "FAILURE"
    p = OUT / ("%s_%s_seed%d.mp4" % (name, label.lower(), seed))
    w = imageio.get_writer(str(p), fps=FPS, codec="libx264", quality=8, macro_block_size=None)
    for f in out["frames"]:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()
    made[p.name] = {"policy": "DAgger round03 student", "condition": name, "seed": seed,
                    "success": out["success"], "steps": out["steps"],
                    "depth_mm": 1000.0 * float(out["status"]["insert_depth_m"]),
                    "tilt_deg": float(out["status"]["tilt_deg"]),
                    "frames": len(out["frames"]), "fps": FPS, "label": label,
                    "note": "continuous from the original reset, student only (no expert in the loop)"}
    print("%-16s %-7s seed %d steps %3d frames %3d -> %s" % (name, label, seed, out["steps"],
                                                             len(out["frames"]), p.name))
env.close()
(OUT / "videos_z28.json").write_text(json.dumps(made, indent=1))
