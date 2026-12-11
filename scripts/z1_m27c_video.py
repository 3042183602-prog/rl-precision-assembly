import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, json
import imageio.v2 as imageio
from pathlib import Path
from z1_m27_pipeline import make_env, run_episode, OUT
from z1_ppo_seq import PPOSeq

out_dir = OUT / "videos"; out_dir.mkdir(parents=True, exist_ok=True)
model = PPOSeq.load_compatible("results/z1_m27/ppo3/ppo3_chunk01.zip")
def policy(obs, _m=model):
    a, _ = _m.predict(obs, deterministic=True)
    return np.asarray(a, dtype=np.float32)
env = make_env(dr=True)
made = {}
for label, seed, dr in (("nominal", 91000, False), ("pose_dr", 93000, True)):
    out = run_episode(env, seed, dr=dr, policy=policy, labeler=None, render=True)
    frames = out["frames"]
    status = "SUCCESS" if out["agg"]["success"] else "FAILURE"
    p = out_dir / ("ppo3_%s_%s_seed%d.mp4" % (label, status.lower(), seed))
    w = imageio.get_writer(str(p), fps=25, codec="libx264", quality=8, macro_block_size=None)
    for f in frames:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()
    made[p.name] = {"policy": "ppo3_chunk01 (M2.7C)", "condition": label, "seed": seed,
                    "success": bool(out["agg"]["success"]), "steps": int(out["agg"]["steps"]),
                    "frames": len(frames), "fps": 25, "label": status,
                    "note": "continuous from the original reset, expert fully off"}
    print("%-7s %-4s seed %d  steps %3d  frames %3d -> %s" % (label, status, seed, out["agg"]["steps"], len(frames), p.name))
env.close()
p = out_dir / "videos_m27c.json"
p.write_text(json.dumps(made, indent=1))
