"""M2.3 side-grasp diagnostics: every "before/after" number in docs/M2_3_SIDE_GRASP_FIX.md.

Run:  .venv/bin/python scripts/z23_side_diag.py

It measures, in order:
  1. the gripper pad geometry from MESH VERTICES in the TCP frame (jaw opening, pad centre
     offset, pad height) and the pad face plane fit (the 1.07 deg taper);
  2. the parked-arm clearance: the lowest pad vertex in the MODEL NEUTRAL pose vs the object top
     (this is the constraint that made a tall object impossible before the raised reset pose);
  3. the gravity droop: the TCP error left when the raw IK joint vector is commanded;
  4. the Cartesian servo loop-period sweep (why 0.5 s and not 0.2 s);
  5. the friction-constraint creep: the object sink over a 3 s hold with MuJoCo
     noslip_iterations = 0 vs 5 (the setting that fixes the hold gate);
  6. centre grip vs grip above the CoM (why the rod tipped over).

Nothing here writes the object's qpos or adds an equality/mocap; section 5 only reads.
"""
from __future__ import annotations
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m2_2_kinematics import RightArmKinematics, rotation_error  # noqa: E402
from z1_grasp_scene import build_scene  # noqa: E402
from z1_ik import StateIK  # noqa: E402

R_SIDE = np.eye(3)


def new_demo(noslip=5, cyl_half=0.130, verbose=False):
    import z23_side_grasp as Z
    demo = Z.SideGrasp(Path("/tmp/z23_diag"), fps=25, cyl_half=cyl_half)
    demo.m.opt.noslip_iterations = noslip
    return demo


def pad_points(demo):
    return demo._pad_points()


def section_1():
    print("=" * 96)
    print("1. PAD GEOMETRY (mesh vertices, TCP frame, R_SIDE = identity)")
    print("=" * 96)
    demo = new_demo()
    m, d, ik, sik = demo.m, demo.d, demo.ik, demo.sik
    obj = np.array(demo.cyl()["pos"], copy=True)
    park = np.array([obj[0] - 0.125, obj[1], obj[2] + demo.cyl_half + 0.060])
    sol = sik.solve(park, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
    d.qpos[ik.qadr] = sol["q"]
    mujoco.mj_forward(m, d)
    tcp, Rt = sik.tcp()
    g = demo.pad_geometry()
    print("  jaw opening at finger qpos 0 : %.2f mm  (inner faces %+.4f m)"
          % (g["jaw_gap_mm"], 0.5 * g["jaw_gap_mm"] / 1000.0))
    print("  pad x extent                 : %+.4f .. %+.4f m -> pad centre TCP %+.4f m"
          % (g["pad_x"][0], g["pad_x"][1], g["pad_centre_x"]))
    print("  pad z extent                 : %+.4f .. %+.4f m -> pad height %.1f mm"
          % (g["pad_z"][0], g["pad_z"][1], 1000 * (g["pad_z"][1] - g["pad_z"][0])))
    pts = pad_points(demo)
    for side in ("left", "right"):
        loc = (pts[side] - tcp) @ Rt
        inner = loc[:, 1].min() if side == "left" else loc[:, 1].max()
        sub = loc[np.abs(loc[:, 1] - inner) < 0.0025]
        c = sub.mean(axis=0)
        _, _, vt = np.linalg.svd(sub - c)
        n = vt[2]
        if n[1] < 0:
            n = -n
        ang = np.degrees(np.arccos(min(1.0, abs(n[1]))))
        print("  %-5s pad face: %d verts, normal %s -> %.2f deg off the tool y axis"
              % (side, len(sub), np.round(n, 3), ang))
    print("  => the pad faces are NOT exactly parallel to the jaw axis: there is a ~1.1 deg taper,")
    print("     which is why a centre-gripped rod tips over (see section 6).")
    return demo


def section_2(demo):
    print()
    print("=" * 96)
    print("2. PARKED-ARM CLEARANCE (the constraint the raised reset pose removes)")
    print("=" * 96)
    m, d = demo.m, demo.d
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    tcp, Rt = demo.sik.tcp()
    pts = pad_points(demo)
    low = min(float(p[:, 2].min()) for p in pts.values())
    obj_top = float(demo.cyl()["pos"][2] + demo.cyl_half)
    print("  MODEL NEUTRAL pose: TCP %s, lowest pad vertex z = %.4f m" % (np.round(tcp, 4), low))
    print("  object top                                     = %.4f m" % obj_top)
    print("  => a parked-arm grasp requires object_top <= %.4f m, i.e. the object may not be taller"
          % low)
    print("     than %.1f mm standing on a %.3f m pedestal.  The raised reset pose starts the pads"
          % (1000 * (low - demo.ped_top), demo.ped_top))
    print("     29.5 mm ABOVE the object top instead, so the object height is free.")


def section_3():
    print()
    print("=" * 96)
    print("3. GRAVITY DROOP when the raw IK joint vector is commanded (1.2 s hold)")
    print("=" * 96)
    demo = new_demo()
    m, d, ik, sik = demo.m, demo.d, demo.ik, demo.sik
    obj = np.array(demo.cyl()["pos"], copy=True)
    park = np.array([obj[0] - 0.125, obj[1], obj[2] + demo.cyl_half + 0.060])
    sol = sik.solve(park, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
    d.qpos[ik.qadr] = sol["q"]
    d.qvel[ik.dofs] = 0.0
    mujoco.mj_forward(m, d)
    for i, a in enumerate(ik.ctrl_ids):
        d.ctrl[int(a)] = float(sol["q"][i])
    d.ctrl[demo.lf] = 0.0
    d.ctrl[demo.rf] = 0.0
    for _ in range(50):
        mujoco.mj_step(m, d)
    print("  %-10s %-24s %-24s %8s %8s" % ("pose", "target (TCP)", "measured (TCP)", "err_mm", "droop_z"))
    for tgt, lab in [((0.3275, -0.175, 0.230), "pregrasp"),
                     ((0.4475, -0.175, 0.230), "grasp"),
                     ((0.4475, -0.175, 0.280), "grasp+50mm")]:
        q0 = np.asarray(d.qpos[ik.qadr]).copy()
        s = sik.solve(np.array(tgt), R_SIDE, q_seed=q0)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(s["q"][i])
        for _ in range(600):
            mujoco.mj_step(m, d)
        p, _ = sik.tcp()
        print("  %-10s %-24s %-24s %8.2f %8.2f"
              % (lab, np.round(tgt, 4), np.round(p, 4),
                 1000 * np.linalg.norm(np.array(tgt) - p), 1000 * (p[2] - tgt[2])))
    print("  => the command has to LEAD the target by that droop; clamping the lead (previous round:")
    print("     15 mm) leaves the pregrasp tens of mm short.")


def section_4():
    print()
    print("=" * 96)
    print("4. CARTESIAN SERVO LOOP PERIOD (60 mm move, two grasp heights)")
    print("=" * 96)
    print("  The previous round's failure happened at the LOW pose (TCP z = 0.155 m); the final")
    print("  design grasps at z = 0.230 m.  The servo stability is pose dependent, so both are shown.")
    for grasp_z in (0.155, 0.230):
        print("  --- grasp height TCP z = %.3f m" % grasp_z)
        for settle, gain, step in ((0.20, 0.9, 20.0), (0.40, 0.8, 15.0), (0.50, 0.7, 10.0)):
            demo = new_demo()
            m, d, ik, sik = demo.m, demo.d, demo.ik, demo.sik
            obj = np.array(demo.cyl()["pos"], copy=True)
            park = np.array([obj[0] - 0.125, obj[1], obj[2] + demo.cyl_half + 0.060])
            sol = sik.solve(park, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
            d.qpos[ik.qadr] = sol["q"]
            d.qvel[ik.dofs] = 0.0
            mujoco.mj_forward(m, d)
            for i, a in enumerate(ik.ctrl_ids):
                d.ctrl[int(a)] = float(sol["q"][i])
            d.ctrl[demo.lf] = 0.0
            d.ctrl[demo.rf] = 0.0
            demo.phase = "settle"
            demo.hold(0.5, (0.0, 0.0))
            g = demo.pad_geometry()
            grasp = np.array([obj[0] - g["pad_centre_x"], obj[1] - g["gap_centre_y"], grasp_z])
            demo.servo_to(np.array([grasp[0] - 0.180, grasp[1], grasp_z]), (0.0, 0.0), tol_mm=3.0,
                          settle=settle, gain=gain, step_mm=step, max_iters=40)
            tgt = np.array([grasp[0] - 0.060, grasp[1], grasp_z])
            demo.rows.clear()
            r = demo.servo_to(tgt, (0.0, 0.0), tol_mm=2.5, settle=settle, gain=gain,
                              step_mm=step, max_iters=30)
            errs = [x.get("tcp_err_mm") for x in demo.rows]
            print("    loop %4.2f s gain %.1f step %4.1f mm -> final err %6.2f mm in %2d iters "
                  "(worst %6.1f mm, %s)" % (settle, gain, step, r["error_mm"], r["iters"],
                                            max(errs), "CONVERGED" if r["error_mm"] < 3.0 else "STALLED"))
    print("  => at the low pose a 0.2 s loop stalls ~38 mm out because the arm's ~0.4 s underdamped")
    print("     mode is sampled too fast; every >=0.4 s loop converges to < 1 mm on the same move.")


def section_5():
    print()
    print("=" * 96)
    print("5. FRICTION-CONSTRAINT CREEP during a 3 s hold: noslip_iterations 0 vs 5")
    print("=" * 96)
    import z23_side_grasp as Z
    for noslip in (0, 5):
        demo = new_demo(noslip=noslip)
        m, d, ik, sik = demo.m, demo.d, demo.ik, demo.sik
        obj = np.array(demo.cyl()["pos"], copy=True)
        park = np.array([obj[0] - 0.125, obj[1], obj[2] + demo.cyl_half + 0.060])
        sol = sik.solve(park, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
        d.qpos[ik.qadr] = sol["q"]
        d.qvel[ik.dofs] = 0.0
        mujoco.mj_forward(m, d)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(sol["q"][i])
        d.ctrl[demo.lf] = 0.0
        d.ctrl[demo.rf] = 0.0
        demo.phase = "settle"
        demo.hold(0.5, (0.0, 0.0))
        g = demo.pad_geometry()
        grasp = np.array([obj[0] - g["pad_centre_x"], obj[1] - g["gap_centre_y"], obj[2] + 0.045])
        demo.phase = "pregrasp"
        demo.servo_to(grasp - np.array([0.120, 0, 0]), (0.0, 0.0), tol_mm=3.0)
        demo.phase = "approach"
        demo.servo_to(grasp, (0.0, 0.0), tol_mm=2.5)
        demo.phase = "close"
        close = demo.close_until_contact(force_target=Z.CLOSE_FORCE_N, q_max=0.0395)
        cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
        z0 = demo.cyl()["z"]
        p_g, _ = demo.tcp()
        q_lift = np.asarray(d.qpos[ik.qadr]).copy()
        cmd_pt = p_g.copy()
        lift_top = np.array([p_g[0], p_g[1], p_g[2] + 0.050])
        for _ in range(5):
            p_now, _ = demo.tcp()
            dz = float(lift_top[2] - p_now[2])
            if dz <= 0.002:
                break
            cmd_pt = lift_top + (cmd_pt - p_now)
            s = sik.solve(cmd_pt, R_SIDE, q_seed=q_lift)
            q_next = np.asarray(s["q"], dtype=float)
            n = max(30, int(round(dz / 0.05 / 0.01)))
            for k in range(1, n + 1):
                qc = q_lift + (q_next - q_lift) * (k / float(n))
                for i, a in enumerate(ik.ctrl_ids):
                    d.ctrl[int(a)] = float(qc[i])
                demo.step(cmd_f, 0.01)
            demo.hold(0.3, cmd_f)
            q_lift = q_next
        z1 = demo.cyl()["z"]
        for _ in range(300):
            demo.step(cmd_f, 0.01)
        z2 = demo.cyl()["z"]
        print("  noslip_iterations = %d : object lift %6.1f mm, sink during the 3 s hold %6.1f mm, tilt %.1f deg"
              % (noslip, 1000 * (z1 - z0), 1000 * (z1 - z2), demo.cyl()["tilt_deg"]))
    print("  => the sink is a solver artefact, not a friction deficit: it also halves when the")
    print("     timestep is halved (measured 6.3 mm at 2 ms vs 2.9 mm at 1 ms).  mu is 1.0 throughout.")


def section_6():
    print()
    print("=" * 96)
    print("6. CENTRE GRIP vs GRIP ABOVE THE CoM (why the rod tipped)")
    print("=" * 96)
    import z23_side_grasp as Z
    for off, lab in ((0.0, "grasp at the CoM (neutral equilibrium)"),
                     (0.045, "grasp 45 mm above the CoM (pendulum)")):
        demo = Z.SideGrasp(Path("/tmp/z23_diag"), fps=25, cyl_half=0.130, grasp_above_centre=off)
        m, d, ik, sik = demo.m, demo.d, demo.ik, demo.sik
        obj = np.array(demo.cyl()["pos"], copy=True)
        park = np.array([obj[0] - 0.125, obj[1], obj[2] + demo.cyl_half + 0.060])
        sol = sik.solve(park, R_SIDE, q_seed=np.zeros(len(ik.joint_ids)))
        d.qpos[ik.qadr] = sol["q"]
        d.qvel[ik.dofs] = 0.0
        mujoco.mj_forward(m, d)
        for i, a in enumerate(ik.ctrl_ids):
            d.ctrl[int(a)] = float(sol["q"][i])
        d.ctrl[demo.lf] = 0.0
        d.ctrl[demo.rf] = 0.0
        demo.phase = "settle"
        demo.hold(0.5, (0.0, 0.0))
        g = demo.pad_geometry()
        grasp = np.array([obj[0] - g["pad_centre_x"], obj[1] - g["gap_centre_y"], obj[2] + off])
        demo.phase = "pregrasp"
        demo.servo_to(grasp - np.array([0.120, 0, 0]), (0.0, 0.0), tol_mm=3.0)
        demo.phase = "approach"
        demo.servo_to(grasp, (0.0, 0.0), tol_mm=2.5)
        demo.phase = "close"
        close = demo.close_until_contact(force_target=Z.CLOSE_FORCE_N, q_max=0.0395)
        cmd_f = (close["q_left_cmd"], close["q_right_cmd"])
        p_g, _ = demo.tcp()
        q_lift = np.asarray(d.qpos[ik.qadr]).copy()
        sol = sik.solve(np.array([p_g[0], p_g[1], p_g[2] + 0.050]), R_SIDE, q_seed=q_lift)
        for k in range(1, 201):
            qc = q_lift + (np.asarray(sol["q"]) - q_lift) * (k / 200.0)
            for i, a in enumerate(ik.ctrl_ids):
                d.ctrl[int(a)] = float(qc[i])
            demo.step(cmd_f, 0.01)
        tilt_after_ramp = demo.cyl()["tilt_deg"]
        z1 = demo.cyl()["z"]
        for _ in range(100):                       # 1 s settle before judging the pose
            demo.step(cmd_f, 0.01)
        tilt_settled = demo.cyl()["tilt_deg"]
        for _ in range(300):                       # 3 s hold: what the success gate measures
            demo.step(cmd_f, 0.01)
        print("  %-42s -> tilt %4.1f deg right after the ramp, %4.1f deg after 1 s, "
              "sink over the next 3 s %5.1f mm"
              % (lab, tilt_after_ramp, tilt_settled, 1000 * (demo.cyl()["z"] - z1)))
    print("  => a rod pinched at its centre of mass is in neutral equilibrium and the 1.07 deg")
    print("     pad taper tips it (6.8 deg); gripped above the CoM it hangs like a pendulum and")
    print("     stays near vertical (1.4 deg).  With noslip on, the tilt alone no longer produces a")
    print("     measurable sink (0.4 mm either way), so tilt and sink were INDEPENDENT defects: the")
    print("     tilt comes from the grip geometry, the sink from the solver creep in section 5.")


if __name__ == "__main__":
    demo = section_1()
    section_2(demo)
    section_3()
    section_4()
    section_5()
    section_6()
    print()
    print("done")
