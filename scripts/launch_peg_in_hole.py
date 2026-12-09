#!/usr/bin/env python3
"""Launch the M2.1 ZERITH-H1-PRO Peg-in-Hole MuJoCo scene.

The scene and object models are regenerated from config/peg_in_hole.yaml before
loading, so YAML and MJCF cannot drift. Use --headless on servers.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_peg_in_hole_scene import PROJECT_ROOT, build  # noqa: E402
from zerith_common import PROJECT_ROOT as COMMON_ROOT, render_camera, step_n  # noqa: E402

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "peg_in_hole.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--scene", default=None, help="override generated scene path")
    parser.add_argument("--no-build", action="store_true", help="do not regenerate XML from YAML")
    parser.add_argument("--headless", action="store_true", help="simulate/render without a window")
    parser.add_argument("--duration", type=float, default=0.0, help="auto-close after N seconds; 0 = until closed")
    parser.add_argument("--camera", default="peg_in_hole_global", help="fixed camera for headless screenshots")
    parser.add_argument("--screenshot", default=None, help="headless PNG output path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    if not args.no_build:
        info = build(Path(args.config))
        scene_path = Path(args.scene) if args.scene else Path(info["scene"])
        print(f"generated scene: {scene_path}")
        for obj in info["objects"]:
            print(f"generated object: {obj}")
    else:
        scene_path = Path(args.scene) if args.scene else PROJECT_ROOT / "assets/scenes/peg_in_hole.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    print(f"scene loaded: {scene_path}")
    print(f"nbody={model.nbody} njnt={model.njnt} nq={model.nq} nv={model.nv} nu={model.nu} ngeom={model.ngeom} ncam={model.ncam}")
    print("cameras:", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)])
    print(f"contact dynamics enabled: {not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)}")

    if args.headless:
        step_n(model, data, int(round(1.0 / model.opt.timestep)))
        if args.screenshot:
            out = render_camera(model, data, args.camera, args.screenshot, width=args.width, height=args.height)
            print(f"screenshot: {out}")
        print("headless load/simulate: OK")
        return 0

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("ERROR: no DISPLAY/WAYLAND_DISPLAY; use --headless", file=sys.stderr)
        return 2
    try:
        import mujoco.viewer as mj_viewer
    except Exception as exc:
        print(f"ERROR: cannot import mujoco.viewer: {exc}", file=sys.stderr)
        return 3

    start = time.monotonic()
    try:
        with mj_viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.45, -0.15, 0.50]
            viewer.cam.distance = 2.9
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -18.0
            print("interactive viewer: STARTED (mouse rotate/pan/zoom enabled)")
            print("close the window or press Ctrl-C to stop")
            while viewer.is_running():
                loop_start = time.monotonic()
                if args.duration > 0 and time.monotonic() - start >= args.duration:
                    print(f"duration reached ({args.duration} s); closing viewer")
                    break
                step_n(model, data, 1)
                viewer.sync()
                remaining = float(model.opt.timestep) - (time.monotonic() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("viewer interrupted")
    except Exception as exc:
        print(f"ERROR: viewer failed: {exc}", file=sys.stderr)
        return 4
    print("viewer closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
