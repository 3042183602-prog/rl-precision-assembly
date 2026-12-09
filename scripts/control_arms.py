#!/usr/bin/env python3
"""Smooth, range-limited dual-arm control test for ZERITH-H1-PRO.

The script reads the actual MJCF actuator mapping, moves seven joints per arm
with a cosine trajectory, returns to the initial position, and supports a
signal-triggered emergency stop. The upstream model is loaded read-only.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zerith_common import (  # noqa: E402
    all_arm_joint_names,
    actuator_for_joint,
    actuator_kind,
    control_range,
    dump_json,
    ensure_dirs,
    hold_controls,
    joint_qpos,
    joint_range,
    load_config,
    load_model,
    step_n,
    smoothstep_fraction,
)


class EstopRequested(RuntimeError):
    pass


class ViewerClosed(RuntimeError):
    pass


_ESTOP = False


def _on_signal(signum, frame) -> None:
    global _ESTOP
    _ESTOP = True


def install_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)


def check_estop() -> None:
    if _ESTOP:
        raise EstopRequested("emergency stop requested")


def hold_state(model, data, seconds: float, viewer=None) -> None:
    """Command measured joint positions and step so motion stops smoothly."""
    data.ctrl[:] = hold_controls(model, data)
    steps = max(1, int(round(seconds / float(model.opt.timestep))))
    for _ in range(steps):
        step_n(model, data, 1)
        if viewer is not None:
            viewer.sync()


def hold_control_target(model, data, ctrl, seconds: float, viewer=None) -> None:
    """Hold a specified control target (used to settle back at home)."""
    data.ctrl[:] = ctrl
    steps = max(1, int(round(seconds / float(model.opt.timestep))))
    for _ in range(steps):
        step_n(model, data, 1)
        if viewer is not None:
            viewer.sync()


def run_segment(model, data, start_ctrl, target_ctrl, duration, cfg, viewer=None, estop_after=None, label=""):
    hz = float(cfg["control"]["control_hz"])
    substeps = int(cfg["control"]["physics_substeps"])
    n = max(1, int(round(duration * hz)))
    max_jump = 0.02
    seg_start = float(data.time)
    prev = np.array(data.ctrl, copy=True)
    for k in range(n + 1):
        check_estop()
        if estop_after is not None and data.time - seg_start >= estop_after:
            raise EstopRequested(f"scripted emergency stop at {data.time - seg_start:.2f} s")
        if viewer is not None and not viewer.is_running():
            raise ViewerClosed("viewer window closed")
        s = smoothstep_fraction(k, n)
        ctrl = start_ctrl + (target_ctrl - start_ctrl) * s
        jump = float(np.max(np.abs(ctrl - prev)))
        if jump > max_jump:
            raise RuntimeError(f"{label}: unsafe control jump {jump:.4f} rad > {max_jump:.4f}")
        data.ctrl[:] = ctrl
        prev = ctrl.copy()
        loop_start = time.monotonic()
        step_n(model, data, substeps)
        if viewer is not None:
            viewer.sync()
            # Keep the interactive viewer near real-time. Headless validation
            # intentionally runs as fast as possible.
            budget = float(substeps) * float(model.opt.timestep)
            remaining = budget - (time.monotonic() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
        if k == n:
            print(f"{label}: target reached at sim t={data.time:.3f}s")
    data.ctrl[:] = target_ctrl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--scene", default=None, help="optional alternate MJCF scene (default: config robot scene)")
    parser.add_argument("--arm", choices=["both", "left", "right"], default="both")
    parser.add_argument("--scale", type=float, default=1.0, help="scale the configured offsets (0.1..1.25)")
    parser.add_argument("--duration", type=float, default=None, help="move duration in seconds")
    parser.add_argument("--return-duration", type=float, default=None)
    parser.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer")
    parser.add_argument("--screenshot", default=None, help="save a PNG at the peak pose (headless only)")
    parser.add_argument("--estop-after", type=float, default=None, help="trigger a scripted emergency stop after N seconds of the first move")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if not (0.1 <= args.scale <= 1.25):
        print("ERROR: --scale must be in [0.1, 1.25]", file=sys.stderr)
        return 2
    if args.viewer and args.screenshot:
        print("ERROR: --screenshot is headless-only; run without --viewer", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    duration = float(args.duration if args.duration is not None else cfg["control"]["move_s"])
    return_duration = float(args.return_duration if args.return_duration is not None else cfg["control"]["return_s"])
    model, data, scene = load_model(cfg, args.scene)
    install_signal_handlers()

    print("=" * 100)
    print("ZERITH-H1-PRO dual-arm control test")
    print("=" * 100)
    print(f"scene      : {scene}")
    print(f"arm        : {args.arm}")
    print(f"mode       : {'interactive viewer' if args.viewer else 'headless'}")
    print(f"trajectory : cosine, {duration:.2f}s move / {return_duration:.2f}s return, {cfg['control']['control_hz']} Hz")
    print(f"safety     : joint + actuator range checks, max joint delta {cfg['control']['max_joint_delta_rad']} rad, Ctrl-C = E-stop")

    settle_s = float(cfg["control"]["settle_s"])
    hold_state(model, data, settle_s)
    home_qpos = np.array(data.qpos, copy=True)
    start_ctrl = np.array(data.ctrl, copy=True)
    print(f"home       : settled {settle_s:.2f}s; qpos0 max delta={np.max(np.abs(home_qpos - model.qpos0)):.6f} rad")

    # Build targets from the measured settled position, then clamp to both the
    # joint range and actuator ctrlrange. No unchecked command can be sent.
    target_ctrl = np.array(start_ctrl, copy=True)
    selected_sides = ["left", "right"] if args.arm == "both" else [args.arm]
    targets = []
    for side in selected_sides:
        offsets = cfg["control"][f"{side}_offsets"]
        for suffix, offset in offsets.items():
            jn = f"{cfg['model']['prefix']}{side}_{suffix}"
            j = int(model.joint(jn).id)
            a = actuator_for_joint(model, j)
            if a is None or actuator_kind(model, a) != "position":
                print(f"ERROR: {jn} has no position actuator; refusing to assume a control interface", file=sys.stderr)
                return 3
            qadr = int(model.jnt_qposadr[j])
            q0 = float(home_qpos[qadr])
            raw = q0 + float(offset) * args.scale
            jr = joint_range(model, j)
            cr = control_range(model, a)
            lo = max((jr[0] + cfg["control"]["joint_range_margin_rad"]) if jr else -np.inf,
                     (cr[0] + cfg["control"]["joint_range_margin_rad"]) if cr else -np.inf)
            hi = min((jr[1] - cfg["control"]["joint_range_margin_rad"]) if jr else np.inf,
                     (cr[1] - cfg["control"]["joint_range_margin_rad"]) if cr else np.inf)
            delta_cap = float(cfg["control"]["max_joint_delta_rad"])
            target = float(np.clip(raw, max(lo, q0 - delta_cap), min(hi, q0 + delta_cap)))
            target_ctrl[a] = target
            targets.append({
                "side": side, "joint": jn, "actuator": model.actuator(a).name,
                "home_qpos": q0, "raw_target": raw, "target": target,
                "joint_range": jr, "ctrl_range": cr,
            })

    print("\ntarget joints:")
    print(f"{'joint':42s} {'home':>9s} {'offset':>9s} {'target':>9s} {'ctrl range':>26s}")
    for t in targets:
        print(f"{t['joint']:42s} {t['home_qpos']:+9.4f} {t['target']-t['home_qpos']:+9.4f} {t['target']:+9.4f} {str(t['ctrl_range']):>26s}")

    viewer = None
    viewer_cm = None
    if args.viewer:
        try:
            import mujoco.viewer
            viewer_cm = mujoco.viewer.launch_passive(model, data)
            viewer = viewer_cm.__enter__()
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = cfg["viewer"]["lookat"]
            viewer.cam.distance = float(cfg["viewer"]["distance"])
            viewer.cam.azimuth = float(cfg["viewer"]["azimuth"])
            viewer.cam.elevation = float(cfg["viewer"]["elevation"])
            print("viewer     : STARTED")
        except Exception as exc:
            print(f"ERROR: viewer failed to start: {exc}", file=sys.stderr)
            return 4

    status = "ok"
    estop = False
    peak_qpos = None
    final_qpos = None
    screenshot = None
    try:
        if viewer is None:
            # Headless run: execute the same trajectory without a window.
            try:
                run_segment(model, data, start_ctrl, target_ctrl, duration, cfg, viewer=None,
                            estop_after=args.estop_after, label="move")
                peak_qpos = np.array(data.qpos, copy=True)
            except EstopRequested as exc:
                estop = True
                status = "estop"
                print(f"E-STOP: {exc}")
                hold_state(model, data, float(cfg["control"]["hold_s"]))
                peak_qpos = np.array(data.qpos, copy=True)
        else:
            try:
                run_segment(model, data, start_ctrl, target_ctrl, duration, cfg, viewer=viewer,
                            estop_after=args.estop_after, label="move")
                peak_qpos = np.array(data.qpos, copy=True)
            except EstopRequested as exc:
                estop = True
                status = "estop"
                print(f"E-STOP: {exc}")
                hold_state(model, data, float(cfg["control"]["hold_s"]), viewer=viewer)
                peak_qpos = np.array(data.qpos, copy=True)

        if peak_qpos is None:
            peak_qpos = np.array(data.qpos, copy=True)

        if args.screenshot:
            from zerith_common import render_frame
            shot = Path(args.screenshot)
            if estop:
                shot = shot.with_name(shot.stem + "_estop" + shot.suffix)
            screenshot = str(render_frame(model, data, shot, cfg))
            print(f"screenshot : {screenshot}")

        if not estop:
            print("\nreturning to initial position...")
            run_segment(model, data, target_ctrl, start_ctrl, return_duration, cfg, viewer=viewer, label="return")
            hold_control_target(model, data, start_ctrl, float(cfg["control"]["hold_s"]), viewer=viewer)
            final_qpos = np.array(data.qpos, copy=True)
        else:
            final_qpos = np.array(data.qpos, copy=True)

        # Metrics: every arm/gripper joint is compared against the settled home.
        all_arm_qadr = []
        for side in ("left", "right"):
            for jn in all_arm_joint_names(cfg, side):
                all_arm_qadr.append(int(model.jnt_qposadr[int(model.joint(jn).id)]))
        all_arm_qadr = np.asarray(all_arm_qadr)
        active_suffixes = [t["joint"] for t in targets]
        active_qadr = [int(model.jnt_qposadr[int(model.joint(jn).id)]) for jn in active_suffixes]
        nonactive_qadr = [int(q) for q in all_arm_qadr if int(q) not in set(active_qadr)]
        peak_delta = np.abs(peak_qpos - home_qpos)
        active_peak = float(np.max(peak_delta[active_qadr])) if active_qadr else 0.0
        nonactive_peak = float(np.max(peak_delta[nonactive_qadr])) if nonactive_qadr else 0.0
        final_error = float(np.max(np.abs(final_qpos - home_qpos))) if not estop else None

        print("\n-- result --")
        print(f"status                : {status}")
        print(f"peak active delta     : {active_peak:.4f} rad")
        print(f"peak non-target delta : {nonactive_peak:.4f} rad")
        if final_error is not None:
            print(f"return max home error : {final_error:.6f} rad")
        ok = (status == "ok" and active_peak > 0.02 and nonactive_peak < 0.03 and
              final_error is not None and final_error < 0.03)
        if status == "estop":
            ok = True  # a deliberate E-stop is a successful safety-path test
        print(f"checks                : {'PASS' if ok else 'FAIL'}")

        payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "scene": str(scene), "arm": args.arm, "status": status,
            "estop": estop, "duration_s": duration, "return_duration_s": return_duration,
            "targets": targets,
            "peak_active_delta_rad": active_peak,
            "peak_non_target_delta_rad": nonactive_peak,
            "return_max_home_error_rad": final_error,
            "screenshot": screenshot,
            "checks_passed": bool(ok),
            "home_qpos": home_qpos.tolist(),
            "final_qpos": final_qpos.tolist(),
        }
        out = args.json_out or f"logs/control_arms_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        print(f"report                : {dump_json(payload, out)}")
        return 0 if ok else 5
    except ViewerClosed:
        print("viewer closed by user; holding current state")
        hold_state(model, data, float(cfg["control"]["hold_s"]), viewer=None)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        try:
            hold_state(model, data, float(cfg["control"]["hold_s"]), viewer=None)
        except Exception:
            pass
        return 6
    finally:
        if viewer_cm is not None:
            try:
                viewer_cm.__exit__(None, None, None)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
