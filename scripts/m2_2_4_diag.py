#!/usr/bin/env python3
"""M2.2.4 Gate B: independent Peg-Hole physics diagnostics (no robot, no qpos writes)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_peg_in_hole_scene import PROJECT_ROOT, build, resolve
from m2_2_4_measure import judge, measure
from m2_2_2_contact import raw_contact_force

BASE = PROJECT_ROOT / "config" / "m2_2_1" / "L0_chamfer.yaml"
OUT = PROJECT_ROOT / "logs" / "m2_2_4"


def make_scene(level_cfg: Path, tag: str, drive: bool, remove_holder: bool):
    cfg = copy.deepcopy(yaml.safe_load(level_cfg.read_text()))
    h = cfg["hole"]
    cfg["paths"]["object_dir"] = f"assets/objects/m2_2_4/{tag}"
    cfg["paths"]["scene_out"] = f"assets/scenes/m2_2_4_{tag}.xml"
    cfg["peg"]["initial_xy_m"] = list(h["center_xy_m"])      # peg axis == hole axis
    cfg["peg"]["initial_axis"] = "z"                          # vertical peg, axis == hole axis
    if remove_holder:
        cfg.pop("peg_holder", None)
    p = PROJECT_ROOT / "config" / "m2_2_4" / f"{tag}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    info = build(p)
    if drive:
        peg_xml = Path(cfg["paths"]["object_dir"]) / "peg.xml"
        s = peg_xml.read_text()
        s = s.replace('<freejoint name="free"/>',
                      '<joint name="drive" type="slide" axis="0 0 1" range="-0.08 0.03" damping="0.1"/>')
        peg_xml.write_text(s)
        scene = Path(info["scene"])
        sc = scene.read_text().replace("</mujoco>", '''  <actuator>
    <position name="drive" joint="peg_drive" kp="500" kv="25" ctrlrange="-0.08 0.03" forcerange="-30 30"/>
  </actuator>
</mujoco>''')
        scene.write_text(sc)
    return cfg, Path(info["scene"])


def run_case(cfg, scene, drive_amount=None, tilt_deg=0.0, offset_mm=0.0, force_n=None, steps=1400):
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m); d.qpos[:] = m.qpos0
    h = cfg["hole"]
    peg = m.body("peg_root").id
    L = 2.0 * float(m.geom([g for g in range(m.ngeom) if "peg_cylinder" in (m.geom(g).name or "")][0]).size[1])
    top = float(m.body([i for i in range(m.nbody) if "hole_root" in m.body(i).name][0]).pos[2]) + float(h["outer_z_m"]) / 2.0
    if tilt_deg or offset_mm:
        qa = int(m.jnt_qposadr[m.joint("peg_free").id]) if m.njnt and any(m.joint(i).name == "peg_free" for i in range(m.njnt)) else None
        if qa is not None:   # reset-time placement only (diagnostic setup)
            half = np.radians(tilt_deg) / 2.0
            axis = np.array([1.0, 0.0, 0.0])
            d.qpos[qa] += offset_mm / 1000.0
            d.qpos[qa + 3:qa + 7] = np.array([np.cos(half), axis[0] * np.sin(half), 0.0, 0.0])
    mujoco.mj_forward(m, d)
    # peg initial height: 8 mm above the entry, axis aligned
    if any(m.joint(i).name == "peg_free" for i in range(m.njnt)):
        qa = int(m.jnt_qposadr[m.joint("peg_free").id])
        d.qpos[qa + 2] = top + 0.008 + L / 2.0
        mujoco.mj_forward(m, d)
    for _ in range(150):          # settle, gravity only
        mujoco.mj_step(m, d)
    start = measure(m, d, peg, m.body("hole_root").name, L, h["hole_diameter_m"], cfg["peg"]["diameter_m"])
    use_drive = force_n is None and drive_amount is not None
    if use_drive:
        act = m.actuator("drive").id
        d.ctrl[act] = float(d.qpos[int(m.jnt_qposadr[m.joint("peg_drive").id])]) - drive_amount
        for _ in range(steps):
            mujoco.mj_step(m, d)
    elif force_n is not None:
        fdof = int(m.jnt_dofadr[m.joint("peg_free").id])
        for _ in range(steps):
            d.xfrc_applied[peg, :3] = np.array([0.0, 0.0, -force_n])
            d.xfrc_applied[peg, 3:] = 0.0
            mujoco.mj_step(m, d)
        d.xfrc_applied[peg, :] = 0.0
        for _ in range(200):
            mujoco.mj_step(m, d)
    else:
        for _ in range(steps):
            mujoco.mj_step(m, d)
    end = measure(m, d, peg, m.body("hole_root").name, L, h["hole_diameter_m"], cfg["peg"]["diameter_m"])
    f = raw_contact_force(d, m, peg)
    ok, why = judge(end)
    return {"start_depth_mm": round(1000 * start["depth_m"], 2),
            "end_depth_mm": round(1000 * end["depth_m"], 2),
            "angle_deg": round(end["angle_deg"], 2), "r_tip_mm": round(end["r_tip_mm"], 2),
            "inside_ok": end["inside_ok"], "pen_mm": round(end["max_penetration_mm"], 3),
            "force_n": round(f, 3), "ncon": d.ncon, "judge_ok": ok, "why": why}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    cfg, scene = make_scene(BASE, "diag_drive", drive=True, remove_holder=True)
    for dz in (0.0, 0.005, 0.010, 0.015, 0.020, 0.025):
        results[f"drive_{int(dz*1000)}mm"] = run_case(cfg, scene, drive_amount=dz)
        print(f"drive {dz*1000:4.0f}mm -> {results[f'drive_{int(dz*1000)}mm']}")
    # free peg (compliant, force driven) - real contact dynamics
    cfg2, scene2 = make_scene(BASE, "diag_free", drive=False, remove_holder=True)
    for fn in (0.5, 1.0, 2.0, 4.0):
        results[f"free_force_{fn}n"] = run_case(cfg2, scene2, force_n=fn)
        print(f"free force {fn}N -> {results[f'free_force_{fn}n']}")
    (OUT / "gate_b_diag.json").write_text(json.dumps(results, indent=1))
    print("saved", OUT / "gate_b_diag.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())