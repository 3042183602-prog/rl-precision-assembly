#!/usr/bin/env python
"""Render one SUCCESSFUL closed-loop episode of the learned student, continuous from the reset.

Nothing is spliced: the same policy drives every step from the original reset to the frozen success
predicate, and the video is the raw 25 fps render (no expert takeover, no scripted assist).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import imageio.v2 as imageio  # noqa: E402

from z1_m27_pipeline import make_env, make_policy, load_student, OUT, run_episode  # noqa: E402


def main(argv=None) -> int:
    student = Path(argv[0]) if argv else OUT / "dagger" / "round03" / "student_dagger_r3.pt"
    seeds = [int(s) for s in (argv[1].split(",") if len(argv) > 1 else ["91000", "91001", "91002"])]
    out_dir = OUT / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    net = load_student(student)
    policy = make_policy(net)
    env = make_env(dr=True)
    made = {}
    for seed in seeds:
        out = run_episode(env, seed, dr=False, policy=policy, labeler=None, render=True)
        frames = out["frames"]
        status = "SUCCESS" if out["agg"]["success"] else "FAILURE"
        path = out_dir / ("student_%s_seed%d.mp4" % (status.lower(), seed))
        w = imageio.get_writer(str(path), fps=25, codec="libx264", quality=8,
                               macro_block_size=None)
        for f in frames:
            w.append_data(np.asarray(f, dtype=np.uint8))
        w.close()
        made[path.name] = {
            "policy": str(student), "seed": int(seed), "success": bool(out["agg"]["success"]),
            "failure": out["agg"]["failure"], "steps": int(out["agg"]["steps"]),
            "frames": len(frames), "fps": 25, "label": status,
            "stages": out["flags"],
            "note": "continuous from the original reset; no expert action in the loop",
        }
        print("%-10s seed %d  steps %3d  frames %3d  -> %s"
              % (status, seed, out["agg"]["steps"], len(frames), path.name))
    env.close()
    (out_dir / "videos.json").write_text(json.dumps(made, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
