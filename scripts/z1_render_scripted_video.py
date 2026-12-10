#!/usr/bin/env python
"""Render the existing scripted expert doing the full stage-4 pick-and-place.

This is a reference video only.  It is NOT the trained PPO policy; it exists so the
deliverable has a visual of what a complete pick-and-place looks like, next to the
trained policy's failed attempt in policy_demo.mp4.  Rendering uses the same MuJoCo
offscreen path as z23_side_grasp.py --video (MUJOCO_GL=egl by default).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mujoco  # noqa: E402
from z1_env import ScriptedGraspPolicy, Z1PickPlaceEnv  # noqa: E402


def camera(env, name):
    cam = mujoco.MjvCamera()
    cid = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name))
    if cid >= 0:
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = cid
    else:
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        cam.lookat[:] = [0.45, -0.23, 0.22]
        cam.distance = 0.95
        cam.azimuth = 135.0
        cam.elevation = -18.0
    return cam


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "z1_eval" / "scripted_expert_demo.mp4"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera", default="peg_in_hole_assembly")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args(argv)
    env = Z1PickPlaceEnv(stage=4, domain_randomisation=False)
    obs, info = env.reset(seed=args.seed, options={"stage": 4, "domain_randomisation": False})
    policy = ScriptedGraspPolicy(env)
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    cam = camera(env, args.camera)
    frames = []
    def frame():
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
    frame()
    ret, steps = 0.0, 0
    while True:
        a = policy.act(env)
        obs, r, te, tr, info = env.step(a)
        ret += float(r)
        steps += 1
        frame()
        if te or tr:
            break
    renderer.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    imageio.mimsave(str(out), frames, fps=int(args.fps), quality=8)
    meta = {"path": str(out), "policy": "scripted expert (ScriptedGraspPolicy)",
            "stage": 4, "seed": int(args.seed), "camera": args.camera,
            "fps": int(args.fps), "frames": len(frames), "env_steps": int(steps),
            "duration_s": len(frames) / float(args.fps), "success": bool(info.get("success")),
            "return": float(ret), "termination": "success" if info.get("success") else info.get("failure")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0 if info.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
