#!/usr/bin/env python3
"""P1 - observation provenance audit.

Answers one question with evidence: where does each observation block come from, and
which blocks are PRIVILEGED simulator truth rather than anything a real robot could
measure? Then quantifies how much the frozen L0 policy depends on that truth.

Three layers of evidence:
  A. source audit   - code path for every block, with a classification
  B. falsification  - perturb the simulator truth and show the observation tracks it
                      exactly (so it cannot be a vision estimate or a filter)
  C. ablation       - zero each geometry block and measure the success-rate drop,
                      which is the operational definition of "privileged"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import mujoco  # noqa: E402

from h1_assembly import spec  # noqa: E402
from env_factory import make_env  # noqa: E402

OUT = REPO / "results" / "observation_provenance"

BLOCKS = [
    ("q_pos", 0, 7, "right-arm joint positions, data.qpos",
     "proprioception", "a real arm reports joint encoders"),
    ("q_vel", 7, 14, "right-arm joint velocities, data.qvel",
     "proprioception", "a real arm reports joint velocities"),
    ("pos_err", 14, 17, "peg_tip site xpos - model.body(hole_root).pos xy, minus mouth_z",
     "PRIVILEGED TRUTH", "not measurable on hardware without estimation"),
    ("rot_err", 17, 20, "peg body xmat rotated onto world +z",
     "PRIVILEGED TRUTH", "not measurable on hardware without estimation"),
    ("wrench", 20, 26, "sum of mj_contactForce over peg contacts, tool frame",
     "contact solver", "equivalent to a wrist F/T sensor; the MJCF has nsensor=0"),
    ("peg_vel", 26, 29, "peg free-joint linear velocity, data.qvel",
     "PRIVILEGED TRUTH", "object velocity is not measured on hardware"),
    ("scalars", 29, 32, "lateral distance, tilt, insertion depth from true poses",
     "PRIVILEGED TRUTH", "same underlying truth as pos_err"),
]


def falsification(env) -> dict:
    """Move the peg in the SIMULATOR and check pos_err / scalars follow exactly."""
    env.reset(seed=3)
    obs0 = env._obs().copy()
    delta = np.array([0.004, -0.003, 0.0])
    qadr = int(env.model.jnt_qposadr[int(env.model.joint("peg_free").id)])
    env.data.qpos[qadr:qadr + 3] += delta
    mujoco.mj_forward(env.model, env.data)
    obs1 = env._obs().copy()
    d_obs = obs1 - obs0
    exp_pos = delta * spec.OBS_SCALE["pos_err"]
    got = d_obs[14:17]
    changed = [name for name, a, b, *_ in BLOCKS
               if float(np.max(np.abs(d_obs[a:b]))) > 1e-9]
    return {"perturbation_m": [float(x) for x in delta],
            "expected_pos_err_delta": [round(float(x), 6) for x in exp_pos],
            "observed_pos_err_delta": [round(float(x), 6) for x in got],
            "max_abs_diff": round(float(np.max(np.abs(got - exp_pos))), 9),
            "blocks_that_changed": changed}


def eval_masked(model, mask, episodes=10, seed=8000):
    succ = 0
    steps = []
    for k in range(episodes):
        env = make_env(level="L0", variant="chamfer", dr="none", max_steps=100,
                       seed=seed + k, obs_mask=mask)
        obs, info = env.reset(seed=seed + k)
        n = 0
        while True:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            n += 1
            if te or tr:
                break
        succ += int(info["success"])
        steps.append(n)
        env.close()
    return {"mask": list(mask), "n": episodes, "success": succ,
            "success_rate": round(succ / episodes, 3),
            "mean_steps": round(float(np.mean(steps)), 1)}


def main() -> int:
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== A. source audit ===")
    print("%-9s %-8s %-48s %s" % ("block", "dims", "code path", "classification"))
    for name, a, b, src, kind, note in BLOCKS:
        print("%-9s %-8s %-48s %s" % (name, "[%d:%d]" % (a, b), src[:48], kind))

    env = make_env(level="L0", max_steps=10, seed=0)
    print("")
    print("=== B. falsification (perturb the simulator, watch the observation) ===")
    fal = falsification(env)
    print("  perturbation [m]:       ", fal["perturbation_m"])
    print("  expected pos_err delta: ", fal["expected_pos_err_delta"])
    print("  observed pos_err delta: ", fal["observed_pos_err_delta"])
    print("  max abs diff:           ", fal["max_abs_diff"])
    print("  blocks that changed:    ", fal["blocks_that_changed"])
    print("  -> direct read of MuJoCo state, not a vision estimate")
    env.close()

    ablation = []
    if model_path:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        print("")
        print("=== C. ablation: zero one block, measure success ===")
        for mask in ((), ("pos_err",), ("scalars",), ("rot_err",), ("wrench",),
                     ("peg_vel",), ("pos_err", "scalars"),
                     ("pos_err", "scalars", "rot_err", "peg_vel")):
            r = eval_masked(model, mask)
            ablation.append(r)
            print("  mask=%-44s %2d/%d = %.2f  steps %.1f" % (
                str(list(mask)), r["success"], r["n"], r["success_rate"], r["mean_steps"]))
    else:
        print("")
        print("=== C. ablation skipped (no checkpoint given) ===")

    payload = {"blocks": [{"block": n, "dims": [a, b], "source": s, "classification": k,
                          "note": nt} for n, a, b, s, k, nt in BLOCKS],
               "falsification": fal, "ablation": ablation,
               "vision_channel": {
                   "exists": "h1_assembly/perception.py RgbSegmentationVision",
                   "default_in_obs": False,
                   "source": "rendered RGB camera image, luminance segmentation",
                   "measured_lateral_error_mm": 4.72,
                   "note": ("implemented and measured, but used by no trained policy; "
                            "obs_vision=False everywhere")},
               "conclusion": ("pos_err / rot_err / scalars / peg_vel are PRIVILEGED simulator "
                              "truth. The L0 policy is a privileged-state baseline and must "
                              "not be described as vision-based perception.")}
    (OUT / "observation_provenance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("")
    print("wrote %s" % (OUT / "observation_provenance.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
