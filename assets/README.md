# Robot assets are not redistributed

The ZERITH-H1 digital-twin model (MJCF scene files, meshes, STL/OBJ geometry and the vendor
`zerith_public_sdk` camera client) is **not** part of this repository. It is a vendor asset and
is redistributed only under the vendor's terms, so the following files are intentionally absent:

```text
assets/objects/*.xml          # peg, hole block, fixture geoms
assets/scenes/*.xml           # peg_in_hole assembly scene (per clearance level)
assets/upstream/              # H1 robot description (26 actuated joints, right arm 7-DoF)
assets/**/*.stl | *.obj       # meshes
```

## What the code expects

The environment package loads the scene with `mujoco.MjModel.from_xml_path(...)`, using the scene
file produced by `scripts/build_peg_in_hole_scene.py`. That script writes a scene XML that
references:

| Reference | Purpose |
|---|---|
| H1 robot description (`item_1/...` bodies, 26 actuators) | the arm, torso, gripper and legs used by the task |
| A 6-axis force/torque estimate | computed from MuJoCo contacts, no sensor model required |
| `peg_root` body with a single cylinder geom (`peg_peg_cylinder`, r = 5 mm, l = 50 mm) | the peg |
| `hole_root` body with the fixture geoms | the bore block, generated per clearance level |

Named entities the code resolves at runtime:

```text
bodies   : item_1/right_wrist_pitch_link, peg_root, hole_root
sites    : peg_tip, peg_top
joints   : item_1/right_jaw_left_finger_joint, item_1/right_jaw_right_finger_joint
materials: any; friction is written at runtime by the domain-randomisation module
```

## How to obtain a compatible model

1. Obtain the ZERITH-H1 digital-twin description from the robot vendor (or from the lab that
   provided the robot) under its own license.
2. Place the robot description under `assets/upstream/` and the object geoms under `assets/objects/`.
3. Run `python scripts/build_peg_in_hole_scene.py --level L2 --variant chamfer` to generate the scene.
4. Run `python scripts/mdp_selftest.py` — it prints the resolved body/site/joint names and fails
   loudly if any of them is missing.

## What *is* in the repository

Everything that does not contain vendor geometry: the environment code, the perception layer that
measures bore radius by ray casting, the reward definitions, the control interface, the training and
evaluation scripts, and all evaluation artifacts (per-episode CSV + JSON). The clearance levels in
those artifacts (5000 / 3000 / 1000 / 500 / 250 µm) were measured by ray casting on the real scene,
not copied from a config file.
