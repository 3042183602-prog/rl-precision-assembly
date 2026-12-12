"""M2.9 videos: the composed policy (carry student + learned insert skill) on the full task.

Rendered continuously at 25 fps (one frame per 0.04 s control step) from the real reset, with no
expert acting and no cuts.  Both a success and a failure are kept.
"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "scripts")
import numpy as np, torch as th
th.set_num_threads(1)
import imageio.v2 as imageio
from pathlib import Path
from z29_curriculum import stage_env
from z29_insert_dagger import InsertNet, policy_from, HANDOFF_XY_M
from z28_pipeline import load_student, make_policy

OUT = Path("results/z29/videos")
OUT.mkdir(parents=True, exist_ok=True)
FPS = 25

net = InsertNet()
net.load_state_dict(th.load("results/z29/insert_dagger2/final_insert_skill.pt")["state_dict"])
ins_pol = policy_from(net)
stu_pol = make_policy(load_student("results/z28/dagger/round03/student_dagger_r3.pt"))


def run(seed, dr):
    env = stage_env("full", dr=dr)
    base = env.base
    base.render_mode = "rgb_array"
    obs, info = env.reset(seed=seed)
    frames, handoff, steps = [], -1, 0
    while True:
        st = base._status()
        tip = float(np.linalg.norm(base.peg_tip_xy() - base.hole_xy))
        ready = bool(st["in_gripper"]) and tip <= HANDOFF_XY_M and float(st["peg_pos"][2]) > base.plate_top_z
        if ready and handoff < 0:
            handoff = steps
        action = ins_pol(obs) if handoff >= 0 else stu_pol(obs)
        obs, r, term, trunc, info = env.step(action)
        frames.append(base.render())
        steps += 1
        if term or trunc:
            break
    st = base._status()
    env.close()
    return {"frames": frames, "steps": steps, "success": bool(info["success"]), "handoff": handoff,
            "depth_mm": 1000.0 * float(st["insert_depth_m"]), "tilt_deg": float(st["tilt_deg"])}


made = {}
jobs = (("composite_nominal", 94000, False), ("composite_pose_dr", 97000, True),
        ("composite_pose_dr", 97003, True))
for name, seed, dr in jobs:
    out = run(seed, dr)
    label = "SUCCESS" if out["success"] else "FAILURE"
    p = OUT / ("%s_%s_seed%d.mp4" % (name, label.lower(), seed))
    w = imageio.get_writer(str(p), fps=FPS, codec="libx264", quality=8, macro_block_size=None)
    for f in out["frames"]:
        w.append_data(np.asarray(f, dtype=np.uint8))
    w.close()
    made[p.name] = {"policy": "carry student (DAgger r3) + learned insert skill (M2.9 DAgger)",
                    "condition": "nominal" if not dr else "pose_dr", "seed": seed,
                    "success": out["success"], "steps": out["steps"],
                    "handoff_step": out["handoff"], "depth_mm": out["depth_mm"],
                    "tilt_deg": out["tilt_deg"], "frames": len(out["frames"]), "fps": FPS,
                    "label": label,
                    "note": "continuous from the original reset; expert never acts (labels only in training)"}
    print("%-20s %-7s seed %d steps %3d handoff %3d depth %5.1f -> %s" % (
        name, label, seed, out["steps"], out["handoff"], out["depth_mm"], p.name), flush=True)
(OUT / "videos_z29.json").write_text(json.dumps(made, indent=1))
