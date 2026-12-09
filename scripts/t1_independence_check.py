"""M4.4 Task 1: prove that episodes are independent.

Three properties are required and each is tested explicitly:
  R1 same seed + same config  -> identical initial state AND identical trajectory;
  R2 different seed with initial-state randomisation ON -> different initial state;
  R3 an episode's outcome does not depend on which episodes ran before it.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np

from h1_assembly.dr import DRConfig
from h1_assembly import spec
from env_factory import make_env

RES = Path("results/m44_task1_independence"); RES.mkdir(parents=True, exist_ok=True)

DR_NONE = DRConfig(name="none", enabled=False)
DR_LAT = DRConfig(name="lateral_only", enabled=True, lateral_offset_m=(0.0, 0.002),
                  tilt_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0), peg_diameter_tol_frac=(0.0, 0.0),
                  friction=None, start_height_m=(0.070, 0.070))


def fixed_actions(n, seed=1):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1.0, 1.0, spec.ACTION_DIM).astype(np.float32) for _ in range(n)]


def rollout(env, seed, actions):
    """One episode from a given seed with a FIXED action sequence."""
    obs, info = env.reset(seed=seed)
    lat0 = env.perc.lateral_m() * 1000.0
    traj = [obs.astype(np.float64).copy()]
    f = []
    for a in actions:
        obs, r, te, tr, info = env.step(a)
        traj.append(obs.astype(np.float64).copy())
        f.append(float(info["force_norm_n"]))
        if te or tr:
            break
    return {"lat0_mm": lat0, "traj": np.array(traj), "forces": f,
            "steps": len(f), "reason": info["term_reason"], "success": bool(info["success"])}


def same(a, b, tol=1e-12):
    if a["traj"].shape != b["traj"].shape:
        return False
    return (abs(a["lat0_mm"] - b["lat0_mm"]) <= tol
            and float(np.max(np.abs(a["traj"] - b["traj"]))) <= tol)


def main():
    report = {}
    acts = fixed_actions(12)

    # ---- R1: same seed, same config -> identical state and trajectory ----------
    env = make_env(level="L2", variant="chamfer", dr=DR_NONE, max_steps=100, seed=4242)
    a1 = rollout(env, 7000, acts)
    junk = rollout(env, 7999, fixed_actions(12, seed=99))   # deliberately different episode
    a2 = rollout(env, 7000, acts)
    env.close()
    env_b = make_env(level="L2", variant="chamfer", dr=DR_NONE, max_steps=100, seed=4242)
    a3 = rollout(env_b, 7000, acts)
    env_b.close()
    report["R1_same_process_after_other_episode"] = {
        "identical": same(a1, a2), "lat0_a_mm": a1["lat0_mm"], "lat0_b_mm": a2["lat0_mm"],
        "max_obs_diff": float(np.max(np.abs(a1["traj"] - a2["traj"])))
        if a1["traj"].shape == a2["traj"].shape else -1.0}
    report["R1_fresh_process"] = {"identical": same(a1, a3),
                                  "lat0_a_mm": a1["lat0_mm"], "lat0_b_mm": a3["lat0_mm"]}

    # ---- R1b: no-seed-order effect at dr=none: initial lateral is constant ------
    env = make_env(level="L2", variant="chamfer", dr=DR_NONE, max_steps=100, seed=4242)
    lats = []
    for k in range(8):
        env.reset(seed=7000 + k * 1000)
        lats.append(round(env.perc.lateral_m() * 1000.0, 9))
    env.close()
    report["R1b_reset_lateral_dr_none"] = {"values_mm": lats,
                                          "spread_mm": float(max(lats) - min(lats)),
                                          "order_independent": bool(max(lats) - min(lats) < 1e-9)}

    # ---- R2: seed drives the randomised initial state --------------------------
    env = make_env(level="L2", variant="chamfer", dr=DR_LAT, max_steps=100, seed=4242)
    l1 = []
    for k in range(8):
        env.reset(seed=15000 + k)
        l1.append(round(env.perc.lateral_m() * 1000.0, 6))
    l1b = []
    for k in range(8):
        env.reset(seed=15000 + k)
        l1b.append(round(env.perc.lateral_m() * 1000.0, 6))
    l2 = []
    for k in range(8):
        env.reset(seed=30000 + k)
        l2.append(round(env.perc.lateral_m() * 1000.0, 6))
    env.close()
    report["R2_seed_drives_initial_state"] = {
        "same_seeds_repeatable": l1 == l1b,
        "different_seeds_differ": l1 != l2,
        "seeds_15000": l1, "seeds_30000": l2}

    # ---- R3: episode order does not change an episode's result -----------------
    # Same seeds, two orders: forward, and forward again with unrelated episodes
    # interleaved in between (which previously dragged controller state along).
    def ordered(env, seeds, interleave):
        out = []
        for i, s in enumerate(seeds):
            r = rollout(env, s, acts)
            out.append({"seed": s, "lat0_mm": r["lat0_mm"], "steps": r["steps"],
                        "reason": r["reason"], "success": r["success"],
                        "force_max": float(max(r["forces"])) if r["forces"] else 0.0,
                        "obs_hash": float(np.sum(r["traj"]))})
            if interleave:
                rollout(env, 90000 + i, fixed_actions(12, seed=500 + i))
        return out
    seeds = [7100, 7200, 7300, 7400, 7500, 7600]
    env1 = make_env(level="L2", variant="chamfer", dr=DR_LAT, max_steps=100, seed=4242)
    pure = ordered(env1, seeds, interleave=False)
    env1.close()
    env2 = make_env(level="L2", variant="chamfer", dr=DR_LAT, max_steps=100, seed=4242)
    mixed = ordered(env2, seeds, interleave=True)
    env2.close()
    diffs = [abs(p["obs_hash"] - m["obs_hash"]) for p, m in zip(pure, mixed)]
    report["R3_order_independence"] = {
        "pure": pure, "with_interleaved_episodes": mixed,
        "max_obs_sum_diff": float(max(diffs)),
        "order_independent": bool(max(diffs) <= 1e-9)}

    # ---- R4: friction DR does not contaminate a later fixed-friction episode ---
    env = make_env(level="L2", variant="chamfer", dr=DR_NONE, max_steps=100, seed=4242)
    g = next(iter(env.perc.peg_geom_ids))
    nominal = float(env.model.geom_friction[g][0])
    env.reset(seed=1, options={"dr_override": {"friction": 0.95}})
    mu_after_dr = float(env.model.geom_friction[g][0])
    env.reset(seed=2)
    mu_restored = float(env.model.geom_friction[g][0])
    env.close()
    report["R4_friction_restoration"] = {
        "nominal": nominal, "after_friction_dr_episode": mu_after_dr,
        "after_next_fixed_episode": mu_restored,
        "restored": bool(abs(mu_restored - nominal) < 1e-12)}

    checks = {
        "R1 same seed reproduces state+trajectory (after another episode)":
            report["R1_same_process_after_other_episode"]["identical"],
        "R1 same seed reproduces state+trajectory (fresh env)":
            report["R1_fresh_process"]["identical"],
        "R1b dr=none initial state independent of episode order":
            report["R1b_reset_lateral_dr_none"]["order_independent"],
        "R2 seed drives randomised initial state":
            report["R2_seed_drives_initial_state"]["same_seeds_repeatable"]
            and report["R2_seed_drives_initial_state"]["different_seeds_differ"],
        "R3 episode result independent of preceding episodes":
            report["R3_order_independence"]["order_independent"],
        "R4 friction DR does not leak into later episodes":
            report["R4_friction_restoration"]["restored"],
    }
    report["checks"] = checks
    report["all_pass"] = bool(all(checks.values()))
    Path(RES / "independence_check.json").write_text(json.dumps(report, indent=2))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("ALL PASS:", report["all_pass"])
    print("dr=none lateral values (mm):", report["R1b_reset_lateral_dr_none"]["values_mm"])
    print("R3 max obs-sum diff:", report["R3_order_independence"]["max_obs_sum_diff"])


if __name__ == "__main__":
    main()