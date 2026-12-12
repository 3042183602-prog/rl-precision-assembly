"""M2.8 formal evaluation of the behaviour-cloning / DAgger students: 30 nominal + 30 pose-DR.

Nominal uses domain_randomisation=False, which makes the episode a single DETERMINISTIC rollout
repeated for every seed - it is reported as one trajectory, not as 30 independent trials.
"""
import json, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np
from z28_pipeline import make_env, load_student, make_policy, wilson_interval

STUDENTS = (("bc", "results/z28/bc/student_bc.pt"),
            ("dagger_r1", "results/z28/dagger/round01/student_dagger_r1.pt"),
            ("dagger_r2", "results/z28/dagger/round02/student_dagger_r2.pt"),
            ("dagger_r3", "results/z28/dagger/round03/student_dagger_r3.pt"),
            ("dagger_r4", "results/z28/dagger/round04/student_dagger_r4.pt"))


def evaluate(pol, episodes=30, seed_base=94000):
    out = {}
    for cond, dr, base in (("nominal", False, seed_base), ("pose_dr", True, seed_base + 3000)):
        env = make_env(dr=dr)
        rows = []
        for i in range(episodes):
            obs, info = env.reset(seed=base + i, options={"peg_jitter": 1.0 if dr else 0.0})
            steps, inserted, lifted = 0, False, False
            while True:
                obs, r, term, trunc, info = env.step(pol(obs))
                steps += 1
                st = env._status()
                if float(st["insert_depth_m"]) >= 0.012:
                    inserted = True
                if float(st["peg_pos"][2]) > env.plate_top_z + 0.010:
                    lifted = True
                if term or trunc:
                    break
            rows.append({"success": bool(info["success"]), "steps": steps,
                         "inserted": inserted, "lifted": lifted})
        env.close()
        ok = sum(r["success"] for r in rows)
        lo, hi = wilson_interval(ok, len(rows))
        out[cond] = {"success": ok, "episodes": len(rows),
                     "wilson": [round(float(lo), 3), round(float(hi), 3)],
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "inserted": int(sum(r["inserted"] for r in rows)),
                     "lifted": int(sum(r["lifted"] for r in rows))}
        print(cond, json.dumps(out[cond]), flush=True)
    return out


def main() -> int:
    res = {}
    for tag, path in STUDENTS:
        print("==", tag, flush=True)
        res[tag] = evaluate(make_policy(load_student(path)))
    out = "results/z28/student_eval_30.json"
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("written", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
