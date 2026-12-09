#!/usr/bin/env python3
"""Reward unit tests: 12 constructed states + real Expert trajectory replay.

Two layers:
  A. per-state breakdown  -- the 12 conditions required for the audit, scored by every
     reward version, so the physical meaning of each term is visible.
  B. trajectory replay    -- real recorded episodes (Expert success, hover, off-bore
     penetration) replayed through R1..R5; asserts that a completed assembly earns a
     strictly larger return than every exploit.

Nothing here re-simulates for the replay: the RState sequences come from
`EnvConfig.collect_states` on the live simulator, so the reward is evaluated on exactly
the states the agent would have seen.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from h1_assembly.rewards import RState, VERSIONS, make_reward  # noqa: E402
from env_factory import make_env  # noqa: E402

OUT = REPO / "results" / "reward_tests"
VERSION_ORDER = ["R1", "R2", "R3", "R4", "R5", "R6"]


# --------------------------------------------------------------------------- A
def constructed_states() -> list[tuple[str, RState]]:
    """The 12 audit conditions, each a single measured state in SI units."""
    z = np.zeros(6)
    return [
        ("1  far from mouth", RState(lateral_m=0.020, tilt_deg=0.0, depth_m=0.0,
                                     height_m=0.070, in_bore=False, action=z, prev_action=z)),
        ("2  correct approach", RState(lateral_m=0.001, tilt_deg=0.3, depth_m=0.0,
                                       height_m=0.020, in_bore=True, action=z, prev_action=z)),
        ("3  lateral aligned", RState(lateral_m=0.0002, tilt_deg=0.2, depth_m=0.001,
                                      height_m=0.004, in_bore=True, action=z, prev_action=z)),
        ("4  attitude aligned", RState(lateral_m=0.0003, tilt_deg=0.05, depth_m=0.002,
                                       height_m=0.000, in_bore=True, action=z, prev_action=z)),
        ("5  normal contact", RState(lateral_m=0.0004, tilt_deg=0.5, depth_m=0.003,
                                     in_bore=True, force_n=8.0, peak_force_n=9.0,
                                     action=z, prev_action=z)),
        ("6  normal insertion", RState(lateral_m=0.0005, tilt_deg=0.8, depth_m=0.010,
                                       in_bore=True, force_n=12.0, peak_force_n=13.0,
                                       action=z, prev_action=z)),
        ("7  assembly complete", RState(lateral_m=0.0005, tilt_deg=1.0, depth_m=0.016,
                                        in_bore=True, force_n=15.0, peak_force_n=16.0,
                                        success=True, terminated=True,
                                        term_reason="success", action=z, prev_action=z)),
        ("8  peg tipped over", RState(lateral_m=0.012, tilt_deg=40.0, depth_m=0.0,
                                      height_m=0.010, in_bore=False, terminated=True,
                                      term_reason="tilt_collapse", action=z, prev_action=z)),
        ("9  peg dropped", RState(lateral_m=0.030, tilt_deg=10.0, depth_m=0.0,
                                  height_m=0.050, terminated=True,
                                  term_reason="peg_lost", action=z, prev_action=z)),
        ("10 abnormal penetration", RState(lateral_m=0.009, tilt_deg=6.0, depth_m=0.003,
                                           raw_depth_m=0.003, in_bore=False, force_n=55.0,
                                           peak_force_n=60.0, penetration_m=0.0015,
                                           terminated=True, term_reason="penetration",
                                           action=z, prev_action=z)),
        ("11 excessive contact force", RState(lateral_m=0.002, tilt_deg=3.0, depth_m=0.004,
                                              in_bore=True, force_n=90.0, peak_force_n=95.0,
                                              terminated=True, term_reason="unsafe_force",
                                              action=z, prev_action=z)),
        ("12 hovering in the air", RState(lateral_m=0.0002, tilt_deg=0.0, depth_m=0.0,
                                          height_m=0.070, in_bore=True, action=z, prev_action=z)),
    ]


# --------------------------------------------------------------------------- B
def record(kind: str, level: str = "L0", max_steps: int = 150, seed: int = 0):
    """Record a real RState sequence for one behaviour."""
    env = make_env(level=level, max_steps=max_steps, seed=seed)
    env.cfg.collect_states = True
    obs, info = env.reset(seed=seed)
    if kind == "expert":
        from expert_baseline import ExpertController
        ctl = ExpertController()
    z = np.zeros(6)
    for _ in range(max_steps):
        if kind == "expert":
            a, _ = ctl.act(env)
        elif kind == "hover":
            a = z.copy()
        elif kind == "penetrate":
            a = z.copy()
            a[2] = -1.0
        else:
            raise ValueError(kind)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    traj = list(env.trajectory)
    summary = {"kind": kind, "level": level, "steps": len(traj),
               "success": bool(info["success"]), "reason": info["term_reason"]}
    env.close()
    return traj, summary


def replay(traj, version: str):
    """Return the total return of a recorded trajectory under one reward version."""
    rw = make_reward(version)
    rw.reset(traj[0] if traj else None)
    total = 0.0
    for st in traj:
        r, _ = rw.step(st)
        total += r
    return total


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"per_state": [], "replay": [], "assertions": []}

    # ---------------- A. per-state breakdown
    print("=== A. per-state reward breakdown (single step from the state itself) ===")
    hdr = "%-28s" % "state" + "".join("%10s" % v for v in VERSION_ORDER)
    print(hdr)
    rows = []
    for name, st in constructed_states():
        vals = {}
        for v in VERSION_ORDER:
            rw = make_reward(v)
            rw.reset(st)
            r, bd = rw.step(st)
            vals[v] = r
        rows.append({"state": name, "rewards": {k: round(float(x), 4) for k, x in vals.items()}})
        print("%-28s" % name + "".join("%10.3f" % vals[v] for v in VERSION_ORDER))
    results["per_state"] = rows

    # ---------------- B. trajectory replay
    print("")
    print("=== B. trajectory replay (real recorded states) ===")
    trajectories = {}
    for kind, level, seed in (("expert", "L0", 3), ("hover", "L0", 3), ("penetrate", "L4", 3)):
        traj, summ = record(kind, level=level, seed=seed)
        trajectories[kind] = traj
        print("  recorded %-10s level=%s steps=%3d success=%-5s reason=%s" % (
            kind, level, summ["steps"], summ["success"], summ["reason"]))
        results["replay"].append({"record": summ})

    print("")
    print("%-14s" % "trajectory" + "".join("%10s" % v for v in VERSION_ORDER))
    totals = {}
    for kind, traj in trajectories.items():
        totals[kind] = {v: replay(traj, v) for v in VERSION_ORDER}
        print("%-14s" % kind + "".join("%10.2f" % totals[kind][v] for v in VERSION_ORDER))
    for kind, tv in totals.items():
        results["replay"].append({"trajectory": kind,
                                  "returns": {k: round(float(x), 3) for k, x in tv.items()}})

    # ---------------- assertions
    print("")
    print("=== C. assertions (R5 must rank a real assembly above every exploit) ===")
    ok_all = True

    def assert_gt(a_name, b_name, versions=VERSION_ORDER, margin=1.0):
        nonlocal ok_all
        for v in versions:
            a, b = totals[a_name][v], totals[b_name][v]
            ok = a > b + margin
            ok_all = ok_all and ok
            results["assertions"].append({"version": v, "assert": "%s > %s + %.1f" % (
                a_name, b_name, margin), "a": round(a, 3), "b": round(b, 3), "pass": bool(ok)})
            print("  [%s] %-4s %-9s %8.2f  vs  %-9s %8.2f   %s" % (
                "PASS" if ok else "FAIL", v, a_name, a, b_name, b, ""))

    assert_gt("expert", "hover", margin=5.0)
    assert_gt("expert", "penetrate", margin=5.0)

    # hovering must not be profitable: its return should be strictly negative under R5
    for v in ("R5", "R6"):
        h = totals["hover"][v]
        ok = h < 0.0
        ok_all = ok_all and ok
        results["assertions"].append({"version": v, "assert": "hover return < 0",
                                      "value": round(h, 3), "pass": bool(ok)})
        print("  [%s] %-4s hover return %8.2f < 0" % ("PASS" if ok else "FAIL", v, h))

    # synthetic terminal states: a completed assembly must beat every failure ending.
    # R6 is excluded here on purpose: its terminal potential is defined at episode
    # level (Phi(terminal) = 0), so a state scored in isolation is not meaningful.
    # R6 is covered by the episode-level replay assertions above.
    for v in [x for x in VERSION_ORDER if x != "R6"]:
        rw = make_reward(v)
        states = dict(constructed_states())
        succ = rw.step(states["7  assembly complete"])[0]
        worst = max(rw.step(states[k])[0] for k in
                    ("8  peg tipped over", "9  peg dropped", "10 abnormal penetration",
                     "11 excessive contact force"))
        ok = succ > worst
        ok_all = ok_all and ok
        results["assertions"].append({"version": v,
                                      "assert": "assembly-complete step reward > worst failure step",
                                      "success_step": round(float(succ), 3),
                                      "worst_failure_step": round(float(worst), 3),
                                      "pass": bool(ok)})
        print("  [%s] %-4s complete-step %7.2f  >  worst-failure-step %7.2f" % (
            "PASS" if ok else "FAIL", v, succ, worst))

    results["all_pass"] = bool(ok_all)
    (OUT / "reward_tests.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("")
    print("%d/%d assertions passed -> %s" % (
        sum(1 for a in results["assertions"] if a["pass"]), len(results["assertions"]),
        OUT / "reward_tests.json"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
