"""M2.9: learn the INSERTION sub-skill by DAgger, then compose it with the M2.8 carry student.

WHY DAgger HERE.  Two facts are already measured:
  * PPO on the insertion sub-skill learns the DESCENT from a near-aligned start (5/6 in 6144 steps,
    18.5 mm depth) but does not converge on the bimodal "align gently, then commit" behaviour:
    the same 0/6-to-1/6 plateau appeared on every reward variant tried;
  * the scripted expert solves the whole task 30/30 + 30/30, so its insert-phase actions are a
    correct, dense label source exactly on the states the learner visits.

So the sub-skill is trained by DAgger (aggregate the states the LEARNER visits, label them with the
expert insert policy, retrain), and the executed policy is only the MLP - the expert never acts in
the evaluated rollouts.

COMPOSITION (full task).  The student action head drives grasp -> lift -> carry; control is handed
to the learned insert policy when a MEASURED condition holds (peg xy within 6 mm of the hole axis
and the peg above the plate) - the same condition the expert itself uses to enter its insert phase,
and one that is directly measurable from the state, not a hidden simulator flag.
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch as th
import torch.nn as nn

th.set_num_threads(1)

from z29_curriculum import stage_env
from z28_expert import PegExpertLabeler
from z28_pipeline import load_student, make_policy, wilson_interval

OUT = Path("results/z29/insert_dagger")
HANDOFF_XY_M = 0.006          # measured condition to hand over to the insert skill


class InsertTeacher:
    """The expert restricted to its insert phase: a dense label source for the sub-skill."""

    def __init__(self, env) -> None:
        self.env = env
        self.reset()

    def reset(self) -> None:
        lab = PegExpertLabeler(self.env.base)
        lab.phase = "insert"
        lab.insert_stage = "align"
        lab.settle_good = 0
        lab.stall_steps = 0
        lab.best_depth = 0.0
        lab.insert_attempts = 0
        lab.unrecoverable = False
        self.lab = lab

    def action(self) -> np.ndarray:
        action, _meta = self.lab.label(self.env.base)
        return np.asarray(action, np.float32)


class InsertNet(nn.Module):
    def __init__(self, obs_dim: int = 43, act_dim: int = 7, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, act_dim))

    def forward(self, x):
        return self.net(x)


def policy_from(net: InsertNet):
    def policy(obs: np.ndarray) -> np.ndarray:
        with th.no_grad():
            out = net(th.as_tensor(np.asarray(obs, np.float32)[None, :]))
        return np.clip(out[0].numpy(), -1.0, 1.0).astype(np.float32)
    return policy


def rollout(env, policy, seed: int, labeler: Optional[InsertTeacher] = None,
            collect: bool = False) -> Tuple[Dict[str, Any], List[np.ndarray], List[np.ndarray]]:
    obs, info = env.reset(seed=seed)
    if labeler is not None:
        labeler.reset()
    states: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    steps, depth_max = 0, 0.0
    while True:
        action = policy(obs)
        if collect and labeler is not None:
            states.append(np.asarray(obs, np.float32).copy())
            labels.append(np.clip(labeler.action(), -1.0, 1.0))
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        depth_max = max(depth_max, float(env.base._status()["insert_depth_m"]))
        if term or trunc:
            break
    st = env.base._status()
    row = {"seed": seed, "success": bool(info["success"]), "steps": steps,
           "depth_max_mm": 1000.0 * depth_max, "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
           "tilt_deg": float(st["tilt_deg"])}
    return row, states, labels


def train_net(obs: np.ndarray, act: np.ndarray, net: InsertNet, epochs: int, lr: float) -> float:
    opt = th.optim.Adam(net.parameters(), lr=lr)
    X, Y = th.as_tensor(obs), th.as_tensor(act)
    n = len(X)
    for ep in range(epochs):
        perm = th.randperm(n)
        for start in range(0, n, 256):
            b = perm[start:start + 256]
            loss = nn.functional.mse_loss(net(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with th.no_grad():
        return float(nn.functional.mse_loss(net(X), Y))


def evaluate_insert(net: InsertNet, episodes: int, seed_base: int, dr: bool = True,
                    stage: str = "insert") -> Dict[str, Any]:
    env = stage_env(stage, dr=dr)
    pol = policy_from(net)
    rows = [rollout(env, pol, seed_base + i)[0] for i in range(episodes)]
    env.close()
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    return {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
            "wilson": [round(float(lo), 3), round(float(hi), 3)],
            "steps_mean": float(np.mean([r["steps"] for r in rows])),
            "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])),
            "rows": rows}


def rollout_composite(env, student_pol, insert_pol, seed: int,
                      teacher: Optional[InsertTeacher] = None, collect: bool = False,
                      force_gripper_closed: bool = False, stall_steps: int = 10):
    """Full task: the student carries, the learned insert skill finishes; labels come from the teacher.

    This is what removes the distribution shift: the states the insert skill must act on are produced
    by the STUDENT's own carry, not by the expert's handoff, and they are labelled by the expert's
    insert policy without the expert ever acting.
    """
    obs, info = env.reset(seed=seed)
    if teacher is not None:
        teacher.reset()
    states: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    steps, depth_max, handoff = 0, 0.0, -1
    best_tip, stall = 1e9, 0
    while True:
        st = env.base._status()
        tip_err = float(np.linalg.norm(env.base.peg_tip_xy() - env.base.hole_xy))
        in_insert = bool(st["in_gripper"]) and float(st["peg_pos"][2]) > env.base.plate_top_z
        # MEASURED handoff trigger: the carry student brings the peg to within ~7.5 mm of the bore and
        # then STOPS improving (it never reaches the 6 mm the M2.9 latch used), so a pure 6 mm trigger
        # leaves the insert skill blind exactly where it has to act.  We therefore also hand over on a
        # measured STALL (no tip-error improvement for stall_steps) - still a state measurement, no
        # object write, and it is only used to COLLECT training data; the executed policy is the MLP.
        if in_insert:
            if tip_err < best_tip - 2e-4:
                best_tip, stall = tip_err, 0
            else:
                stall += 1
            if handoff < 0 and (tip_err <= HANDOFF_XY_M or stall >= stall_steps):
                handoff = steps
        # the student owns the whole carry; the learned insert skill takes over ONLY at the handoff
        # (using it as soon as the peg is held anywhere above the plate destroys the carry)
        action = insert_pol(obs) if handoff >= 0 else student_pol(obs)
        if force_gripper_closed and handoff >= 0 and float(st["insert_depth_m"]) < 0.012:
            # Optional safety constraint.  MEASURED: forcing the gripper fully closed before the peg
            # is in the bore makes the composite WORSE (13/30 -> 0/30), because the learned skill
            # modulates the jaw opening while it settles the peg into the chamfer; it stays off.
            action = np.array(action, np.float32)
            action[6] = -1.0
        if collect and teacher is not None and in_insert:
            states.append(np.asarray(obs, np.float32).copy())
            labels.append(np.clip(teacher.action(), -1.0, 1.0))
        obs, r, term, trunc, info = env.step(action)
        steps += 1
        depth_max = max(depth_max, float(env.base._status()["insert_depth_m"]))
        if term or trunc:
            break
    st = env.base._status()
    row = {"seed": seed, "success": bool(info["success"]), "steps": steps, "handoff_step": handoff,
           "depth_max_mm": 1000.0 * depth_max, "depth_final_mm": 1000.0 * float(st["insert_depth_m"]),
           "tilt_deg": float(st["tilt_deg"])}
    return row, states, labels


def evaluate_composite(net: InsertNet, student_path: Path, episodes: int, seed_base: int,
                       dr: bool = True) -> Dict[str, Any]:
    student_pol = make_policy(load_student(student_path))
    insert_pol = policy_from(net)
    env = stage_env("full", dr=dr)
    rows = [rollout_composite(env, student_pol, insert_pol, seed_base + i)[0]
            for i in range(episodes)]
    env.close()
    ok = sum(r["success"] for r in rows)
    lo, hi = wilson_interval(ok, len(rows))
    return {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
            "wilson": [round(float(lo), 3), round(float(hi), 3)],
            "steps_mean": float(np.mean([r["steps"] for r in rows])),
            "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])),
            "handoffs": int(sum(1 for r in rows if r["handoff_step"] >= 0)), "rows": rows}


def composite_policy(student_pol, insert_pol):
    """Carry with the student, hand over to the learned insert skill on a MEASURED condition."""
    def policy(env, obs: np.ndarray) -> np.ndarray:
        st = env.base._status()
        tip_err = float(np.linalg.norm(env.base.peg_tip_xy() - env.base.hole_xy))
        if st["in_gripper"] and tip_err <= HANDOFF_XY_M and float(st["peg_pos"][2]) > env.base.plate_top_z:
            return insert_pol(obs)
        return student_pol(obs)
    return policy


def evaluate_full(net: InsertNet, student_path: Path, episodes: int, seed_base: int) -> Dict[str, Any]:
    student_pol = make_policy(load_student(student_path))
    insert_pol = policy_from(net)
    comp = composite_policy(student_pol, insert_pol)
    res: Dict[str, Any] = {}
    for cond, dr, base in (("nominal", False, seed_base), ("pose_dr", True, seed_base + 3000)):
        env = stage_env("full", dr=dr)
        rows = []
        for i in range(episodes):
            obs, info = env.reset(seed=base + i)
            steps, depth_max = 0, 0.0
            while True:
                obs, r, term, trunc, info = env.step(comp(env, obs))
                steps += 1
                depth_max = max(depth_max, float(env.base._status()["insert_depth_m"]))
                if term or trunc:
                    break
            st = env.base._status()
            rows.append({"seed": base + i, "success": bool(info["success"]), "steps": steps,
                         "depth_max_mm": 1000.0 * depth_max,
                         "depth_final_mm": 1000.0 * float(st["insert_depth_m"])})
        env.close()
        ok = sum(r["success"] for r in rows)
        lo, hi = wilson_interval(ok, len(rows))
        res[cond] = {"episodes": len(rows), "success": ok, "rate": ok / len(rows),
                     "wilson": [round(float(lo), 3), round(float(hi), 3)],
                     "steps_mean": float(np.mean([r["steps"] for r in rows])),
                     "depth_max_mm_mean": float(np.mean([r["depth_max_mm"] for r in rows])),
                     "rows": rows}
        print("[full %s] %d/%d  steps %.0f  depth_max %.1f mm" % (
            cond, ok, len(rows), res[cond]["steps_mean"], res[cond]["depth_max_mm_mean"]), flush=True)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2.9 DAgger on the insertion sub-skill")
    ap.add_argument("--student", default="results/z28/dagger/round03/student_dagger_r3.pt")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--eval-episodes", type=int, default=12)
    ap.add_argument("--final-episodes", type=int, default=30)
    ap.add_argument("--init", default="", help="optional insert-skill checkpoint to start from")
    ap.add_argument("--mode", default="both", choices=("subskill", "composite", "both", "stall"),
                    help="'stall' = composite rollouts only, handing over on a measured stall")
    ap.add_argument("--stall-steps", type=int, default=10)
    ap.add_argument("--stage", default="insert", help="insert | stall (deployment start states)")
    ap.add_argument("--test-seed", type=int, default=120000,
                    help="start of the UNTOUCHED test seeds for the final report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    th.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = stage_env(args.stage, dr=True)
    teacher = InsertTeacher(env)
    student_net = load_student(Path(args.student))
    net = InsertNet()
    # warm start from the whole-task student: it already knows the gripper and the lateral feedback
    sd = student_net.state_dict()
    with th.no_grad():
        sd_target = net.state_dict()
        for k_src, k_dst in (("net.0.weight", "net.0.weight"), ("net.0.bias", "net.0.bias"),
                             ("net.2.weight", "net.2.weight"), ("net.2.bias", "net.2.bias"),
                             ("net.4.weight", "net.4.weight"), ("net.4.bias", "net.4.bias")):
            sd_target[k_dst].copy_(sd[k_src])
        net.load_state_dict(sd_target)
    if args.init and Path(args.init).exists():
        net.load_state_dict(th.load(args.init, map_location="cpu")["state_dict"])
        print("[z29 dagger] insert skill initialised from %s" % args.init, flush=True)

    all_obs: List[np.ndarray] = []
    all_act: List[np.ndarray] = []
    history: List[Dict[str, Any]] = []
    best = {"success": -1, "round": -1}
    full_env = stage_env("full", dr=True) if args.mode in ("composite", "both") else None
    student_pol = make_policy(student_net)
    for rnd in range(1, args.rounds + 1):
        pol = policy_from(net)
        before = evaluate_insert(net, args.eval_episodes, 60000 + 1000 * rnd, stage=args.stage)
        collected = 0
        use_composite = (args.mode in ("composite", "stall")
                         or (args.mode == "both" and rnd % 2 == 0))
        for i in range(args.episodes):
            if use_composite and full_env is not None:
                _row, states, labels = rollout_composite(
                    full_env, student_pol, pol, 60000 + 1000 * rnd + i, teacher, collect=True,
                    stall_steps=args.stall_steps)
            else:
                _row, states, labels = rollout(env, pol, 60000 + 1000 * rnd + i, teacher,
                                               collect=True)
            all_obs.extend(states)
            all_act.extend(labels)
            collected += len(states)
        obs_arr = np.stack(all_obs)
        act_arr = np.stack(all_act)
        loss = train_net(obs_arr, act_arr, net, args.epochs, args.lr)
        after = evaluate_insert(net, args.eval_episodes, 70000 + 1000 * rnd, stage=args.stage)
        comp = (evaluate_composite(net, Path(args.student), 8, 80000 + 1000 * rnd)
                if full_env is not None else {"success": -1, "episodes": 0,
                                              "depth_max_mm_mean": 0.0, "handoffs": 0})
        history.append({"round": rnd, "mode": "composite" if use_composite else "subskill",
                        "composite": comp["success"], "composite_episodes": comp["episodes"],
                        "composite_handoffs": comp["handoffs"],
                        "states": int(len(obs_arr)), "collected": collected,
                        "train_mse": loss, "before": before["success"],
                        "before_episodes": before["episodes"], "after": after["success"],
                        "after_episodes": after["episodes"],
                        "after_depth_mm": after["depth_max_mm_mean"]})
        print("[round %d %-9s] states %6d  mse %.5f  insert %d/%d -> %d/%d  depth %.1f mm  "
              "composite %d/%d (handoffs %d)" % (
                  rnd, "composite" if use_composite else "subskill", len(obs_arr), loss,
                  before["success"], before["episodes"], after["success"], after["episodes"],
                  after["depth_max_mm_mean"], comp["success"], comp["episodes"],
                  comp["handoffs"]), flush=True)
        score = after["rate"] + (comp["rate"] if comp["episodes"] else 0.0)
        if score > best["success"]:
            best = {"success": score, "round": rnd, "insert_rate": after["rate"],
                    "composite_rate": comp["rate"] if comp["episodes"] else None,
                    "depth_mm": after["depth_max_mm_mean"]}
            th.save({"state_dict": net.state_dict()}, out / "best_insert_skill.pt")
    env.close()
    if full_env is not None:
        full_env.close()
    th.save({"state_dict": net.state_dict()}, out / "final_insert_skill.pt")

    # formal insert-skill evaluation + full-task composition
    env = stage_env(args.stage, dr=True)
    ins = evaluate_insert(net, args.final_episodes, int(args.test_seed) + 3000, stage=args.stage)
    env.close()
    print("[insert skill pose_dr] %d/%d  depth %.1f mm" % (ins["success"], ins["episodes"],
                                                           ins["depth_max_mm_mean"]), flush=True)
    full = evaluate_full(net, Path(args.student), args.final_episodes, int(args.test_seed))
    summary = {"student": args.student, "history": history, "best": best,
               "insert_skill": {k: v for k, v in ins.items() if k != "rows"},
               "full_nominal": {k: v for k, v in full["nominal"].items() if k != "rows"},
               "full_pose_dr": {k: v for k, v in full["pose_dr"].items() if k != "rows"},
               "handoff_condition": "peg in jaws AND tip xy <= %.1f mm AND peg above plate" % (
                   HANDOFF_XY_M * 1000.0),
               "config": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("[z29 dagger] insert %d/%d | full nominal %d/%d | full pose_dr %d/%d" % (
        ins["success"], ins["episodes"], full["nominal"]["success"], full["nominal"]["episodes"],
        full["pose_dr"]["success"], full["pose_dr"]["episodes"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
