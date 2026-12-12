"""M2.10 video: the hierarchical policy (frozen carry + frozen insert + learned decision), full task.

Continuous 25 fps from the real reset; the expert never acts.  A success and a failure are both kept.
"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, torch as th
th.set_num_threads(1)
import imageio.v2 as imageio
from pathlib import Path
from stable_baselines3 import PPO
from z210_hier_env import make_hier_env, OPTIONS

OUT = Path("results/z210/videos")
OUT.mkdir(parents=True, exist_ok=True)
FPS = 25
MODEL = sys.argv[1] if len(sys.argv) > 1 else "results/z210/hier/best.zip"

model = PPO.load(MODEL, device="cpu")


def run(seed, dr):
    env = make_hier_env("full", dr=dr)
    b = env.base
    b.render_mode = "rgb_array"
    obs, info = env.reset(seed=seed)
    frames, options, steps = [], [], 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        frames.append(b.render())
        obs, r, term, trunc, info = env.step(int(action))
        options.append(info.get("option", "?"))
        steps += 1
        if term or trunc:
            break
    st = b._status()
    env.close()
    return {"frames": frames, "steps": steps, "success": bool(info.get("success")),
            "depth_mm": 1000.0 * float(st["insert_depth_m"]), "tilt_deg": float(st["tilt_deg"]),
            "options": options}


made = {}
jobs = (("hier_nominal", 130000, False), ("hier_pose_dr", 130300, True),
        ("hier_pose_dr", 130303, True), ("hier_pose_dr", 130307, True))
for name, seed, dr in jobs:
    out = run(seed, dr)
    label = "SUCCESS" if out["success"] else "FAILURE"
    p = OUT / ("%s_%s_seed%d.mp4" % (name, label.lower(), seed))
    w = imageio.get_writer(str(p), fps=FPS, codec="libx264", quality=8, macro_block_size=None)
    for f in out["frames"]:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()
    counts = {o: out["options"].count(o) for o in OPTIONS}
    made[p.name] = {"policy": "hierarchical: frozen carry student + frozen insert skill + learned decision",
                    "condition": "nominal" if not dr else "pose_dr",
                    "seed": seed, "success": out["success"], "steps": out["steps"],
                    "depth_mm": out["depth_mm"], "tilt_deg": out["tilt_deg"], "options": counts,
                    "frames": len(out["frames"]), "fps": FPS, "label": label,
                    "note": "continuous from the original reset; expert never acts"}
    print("%-16s %-7s seed %d steps %3d depth %5.1f options %s -> %s" % (
        name, label, seed, out["steps"], out["depth_mm"], counts, p.name), flush=True)
(OUT / "videos_z210.json").write_text(json.dumps(made, indent=1))
