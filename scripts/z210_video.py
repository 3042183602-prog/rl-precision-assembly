"""M2.10 videos: hierarchical policy (frozen carry + frozen insert + learned decision) on the full task.

One frame per LOW-LEVEL control step (control_dt = 0.04 s) gives a true continuous 25 fps video from
the real reset.  The expert never acts.  Successes and a failure are all kept.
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
MODEL = sys.argv[1] if len(sys.argv) > 1 else "results/z210/hier4/best"

model = PPO.load(MODEL, device="cpu")


def run(seed, dr):
    env = make_hier_env("full", dr=dr)
    env.base.render_mode = "rgb_array"
    obs, info = env.reset(seed=seed)
    env.record_frames = True
    env.frames = []
    options, decisions = [], 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        options.append(info.get("option", "?"))
        decisions += 1
        if term or trunc:
            break
    frames = list(env.frames)
    st = env.base._status()
    env.close()
    return {"frames": frames, "decisions": decisions, "steps": len(frames),
            "success": bool(info.get("success")),
            "depth_mm": 1000.0 * float(st["insert_depth_m"]), "tilt_deg": float(st["tilt_deg"]),
            "options": options}


made = {}
jobs = (("hier_nominal", 156000, False), ("hier_pose_dr", 156300, True),
        ("hier_pose_dr", 156303, True), ("hier_pose_dr", 156305, True))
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
                    "condition": "nominal" if not dr else "pose_dr", "seed": seed,
                    "success": out["success"], "control_steps": out["steps"],
                    "decisions": out["decisions"], "depth_mm": out["depth_mm"],
                    "tilt_deg": out["tilt_deg"], "options": counts,
                    "frames": len(out["frames"]), "fps": FPS, "label": label,
                    "note": "continuous 25 fps from the original reset; expert never acts"}
    print("%-16s %-7s seed %d  %3d 控制步 / %2d 决策  %5.1f s  depth %5.1f mm  %s -> %s" % (
        name, label, seed, out["steps"], out["decisions"], len(out["frames"]) / FPS,
        out["depth_mm"], counts, p.name), flush=True)
(OUT / "videos_z210.json").write_text(json.dumps(made, indent=1))
