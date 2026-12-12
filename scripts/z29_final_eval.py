"""M2.9 official evaluation: carry student + learned insert skill, latched handoff, no guard.

Protocol (identical structure to M2.8):
  nominal  - domain_randomisation=False, seed 94000: a SINGLE deterministic rollout (reported as
             one trajectory, never as 30 independent trials)
  pose_dr  - domain_randomisation=True, seeds 97000..97029 (fresh, not used in any training loop)
"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, torch as th
th.set_num_threads(1)
from pathlib import Path
from z29_curriculum import stage_env
from z29_insert_dagger import InsertNet, policy_from, HANDOFF_XY_M
from z28_pipeline import load_student, make_policy, wilson_interval


def run(seed, dr, ins_pol, stu_pol):
    env = stage_env("full", dr=dr)
    base = env.base
    obs, info = env.reset(seed=seed)
    handoff, steps, depth_max = -1, 0, 0.0
    while True:
        st = base._status()
        tip = float(np.linalg.norm(base.peg_tip_xy() - base.hole_xy))
        ready = (bool(st["in_gripper"]) and tip <= HANDOFF_XY_M
                 and float(st["peg_pos"][2]) > base.plate_top_z)
        if ready and handoff < 0:
            handoff = steps
        action = ins_pol(obs) if handoff >= 0 else stu_pol(obs)
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        depth_max = max(depth_max, float(base._status()["insert_depth_m"]))
        if term or trunc:
            break
    st = base._status()
    env.close()
    return {"seed": seed, "success": bool(info["success"]), "steps": steps,
            "handoff_step": handoff, "depth_max_mm": 1000.0 * depth_max,
            "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
            "tilt_deg": float(st["tilt_deg"]), "xy_mm": 1000.0 * float(st["peg_xy_error"])}


def main() -> int:
    skill = sys.argv[1] if len(sys.argv) > 1 else "results/z29/insert_dagger2/final_insert_skill.pt"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/z29/final_eval")
    out.mkdir(parents=True, exist_ok=True)
    net = InsertNet()
    net.load_state_dict(th.load(skill, map_location="cpu")["state_dict"])
    ins_pol = policy_from(net)
    stu_pol = make_policy(load_student("results/z28/dagger/round03/student_dagger_r3.pt"))
    summary = {"skill": skill, "handoff_xy_mm": 1000.0 * HANDOFF_XY_M}
    rows_all = []
    nom = run(94000, False, ins_pol, stu_pol)
    summary["nominal"] = nom
    rows_all.append({**nom, "condition": "nominal"})
    print("[nominal] (single deterministic rollout) success %s steps %d depth %.1f mm" % (
          nom["success"], nom["steps"], nom["depth_final_mm"]), flush=True)
    rows = [run(97000 + i, True, ins_pol, stu_pol) for i in range(30)]
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    summary["pose_dr"] = {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
                          "wilson": [round(float(lo), 3), round(float(hi), 3)],
                          "steps_mean": float(np.mean([r["steps"] for r in rows])),
                          "depth_final_mm_mean": float(np.mean([r["depth_final_mm"] for r in rows])),
                          "handoffs": int(sum(1 for r in rows if r["handoff_step"] >= 0)),
                          "rows": rows}
    rows_all.extend({**r, "condition": "pose_dr"} for r in rows)
    print("[pose_dr] %d/%d  wilson [%.2f, %.2f]  depth_mean %.1f mm  handoffs %d" % (
          ok, len(rows), lo, hi, summary["pose_dr"]["depth_final_mm_mean"],
          summary["pose_dr"]["handoffs"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    import csv
    with open(out / "per_episode.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        for row in rows_all:
            w.writerow(row)
    print("written", out / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
