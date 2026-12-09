#!/usr/bin/env python3
"""Launch the official MuJoCo interactive viewer for ZERITH-H1-PRO.

The viewer keeps MuJoCo's native mouse controls:
  left drag = rotate, right drag = pan, wheel = zoom.
Use --headless for a deterministic offscreen screenshot on this Wayland host.
The upstream MJCF is loaded directly and is never edited.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zerith_common import (  # noqa: E402
    PROJECT_ROOT,
    ensure_dirs,
    load_config,
    load_model,
    project_path,
    render_frame,
    step_n,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=None, help="optional alternate MJCF scene")
    parser.add_argument("--duration", type=float, default=0.0, help="seconds before auto-close; 0 = until window closes")
    parser.add_argument("--headless", action="store_true", help="do not open a window; just load/simulate/render")
    parser.add_argument("--screenshot", default=None, help="offscreen PNG path (headless mode)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    model, data, scene = load_model(cfg, args.scene)
    print(f"scene: {scene}")
    print(f"model: nbody={model.nbody} njnt={model.njnt} nu={model.nu} nq={model.nq} nv={model.nv}")
    print(f"contact dynamics enabled: {not bool(model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)}")

    if args.headless:
        step_n(model, data, int(round(1.0 / model.opt.timestep)))
        if args.screenshot:
            out = render_frame(model, data, args.screenshot, cfg)
            print(f"screenshot: {out}")
        print("headless load/simulate: OK")
        return 0

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("ERROR: no DISPLAY/WAYLAND_DISPLAY; use --headless --screenshot for offscreen rendering", file=sys.stderr)
        return 2

    try:
        import mujoco.viewer as mj_viewer
    except Exception as exc:
        print(f"ERROR: cannot import mujoco.viewer: {exc}", file=sys.stderr)
        return 3

    vcfg = cfg.get("viewer", {})
    start = time.monotonic()
    frame_budget = float(model.opt.timestep)
    try:
        with mj_viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = vcfg.get("lookat", [0, 0, 0.75])
            viewer.cam.distance = float(vcfg.get("distance", 3.4))
            viewer.cam.azimuth = float(vcfg.get("azimuth", 135.0))
            viewer.cam.elevation = float(vcfg.get("elevation", -18.0))
            print("interactive viewer: STARTED (mouse rotate/pan/zoom enabled)")
            print("close the window or press Ctrl-C to stop")
            while viewer.is_running():
                loop_start = time.monotonic()
                if args.duration > 0 and time.monotonic() - start >= args.duration:
                    print(f"duration reached ({args.duration} s); closing viewer")
                    break
                step_n(model, data, 1)
                viewer.sync()
                elapsed = time.monotonic() - loop_start
                if elapsed < frame_budget:
                    time.sleep(frame_budget - elapsed)
    except KeyboardInterrupt:
        print("\nviewer interrupted")
    except Exception as exc:
        print(f"ERROR: viewer failed: {exc}", file=sys.stderr)
        return 4
    print("viewer closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
