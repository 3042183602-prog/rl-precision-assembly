"""Render assembly demo videos with the official evaluation protocol policy."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import imageio.v2 as imageio
import mujoco
import numpy as np

from h1_assembly import spec
from h1_assembly.dr import DRConfig
from env_factory import make_env


def load_policy(path):
    from stable_baselines3 import PPO, SAC
    try:
        return PPO.load(path, device="cpu"), "PPO"
    except Exception:
        return SAC.load(path, device="cpu"), "SAC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="L2,L3,L4")
    ap.add_argument("--variant", default="chamfer")
    ap.add_argument("--out-dir", default="results/videos")
    ap.add_argument("--camera", default="peg_in_hole_assembly")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=int, default=10, help="playback fps (control runs at 20 Hz)")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=15000)
    ap.add_argument("--lateral-max-mm", type=float, default=2.0)
    args = ap.parse_args()

    policy, algo = load_policy(args.model)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dr = DRConfig(name="lat", enabled=True, lateral_offset_m=(0.0, args.lateral_max_mm / 1000.0),
                  tilt_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0), peg_diameter_tol_frac=(0.0, 0.0),
                  friction=None, start_height_m=(0.070, 0.070))
    made = []
    for level in [x.strip() for x in args.levels.split(",") if x.strip()]:
        env = make_env(level=level, variant=args.variant, dr=dr, max_steps=100, seed=args.seed0)
        renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
        cam = mujoco.MjvCamera()
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        frames_all = []
        for k in range(args.episodes):
            obs, _ = env.reset(seed=args.seed0 + k)
            frames = []
            while True:
                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render().copy())
                a, _ = policy.predict(obs, deterministic=True)
                obs, r, te, tr, info = env.step(a)
                if te or tr:
                    break
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
            path = out / ("demo_%s_%s_ep%d.mp4" % (level, args.variant, k))
            imageio.mimsave(str(path), frames, fps=args.fps, quality=8)
            frames_all.extend(frames)
            print("%s ep%d: %s steps=%d depth=%.1f mm peakF=%.2f N" % (
                level, k, info["term_reason"], len(frames) - 1,
                info["depth_m"] * 1000.0, info["force_norm_n"]))
            made.append(str(path))
        path = out / ("demo_%s_%s.mp4" % (level, args.variant))
        imageio.mimsave(str(path), frames_all, fps=args.fps, quality=8)
        made.append(str(path))
        env.close()
    print("videos:")
    for m in made:
        print("  " + m)


if __name__ == "__main__":
    main()