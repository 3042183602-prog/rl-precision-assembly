"""M2.3 stage 4 diagnosis: contact normal direction and friction budget while gripping."""
import sys
from pathlib import Path
import numpy as np, mujoco
ROOT = Path("/srv/drone/Desktop/零次方/zerith_h1_mujoco")
sys.path.insert(0, str(ROOT / "scripts"))
from z23_side_grasp import SideGrasp
demo = SideGrasp(Path("/tmp/z23normal"))
d = demo.d; m = demo.m
demo.hold(0.3, (0.0, 0.0))
obj = np.asarray(demo.cyl()["pos"], float)
grasp = np.array([obj[0] - 0.0185, obj[1], obj[2] + 0.030])
demo.servo_to(grasp - np.array([0.12, 0, 0]), (0.0, 0.0), tol_mm=3.0)
p0, _ = demo.tcp()
for k in range(1, 5):
    demo.servo_to(p0 + (grasp - p0) * (k / 4.0), (0.0, 0.0), tol_mm=2.0, max_iters=40, settle=0.06)
demo.servo_to(grasp, (0.0, 0.0), tol_mm=1.2, max_iters=60, settle=0.05, rate_limit=False)
close = demo.close_until_contact(force_target=1.5)
demo.hold(0.3, (close["q_left_cmd"], close["q_right_cmd"]))
print("pad forces", demo.finger_force())
print()
print("contacts involving the cylinder:")
for i in range(d.ncon):
    g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
    if demo.cyl_geom not in (g1, g2):
        continue
    f6 = np.zeros(6)
    mujoco.mj_contactForce(m, d, i, f6)
    frame = np.asarray(d.contact[i].frame, dtype=float).reshape(3, 3)
    fw = frame @ f6[:3]
    other = g2 if g1 == demo.cyl_geom else g1
    print("  vs geom %d (%s): normal=%s |f|=%6.2f N  f_world=%s"
          % (other, m.body(int(m.geom_bodyid[other])).name.split("/")[-1],
             np.round(frame[:, 0], 3), float(np.linalg.norm(f6[:3])), np.round(fw, 2)))
print()
print("=> a horizontal normal means the pads squeeze the cylinder sideways (friction lifts it);")
print("   a normal with a large z component means the pads wedge it vertically.")
# friction budget
f = demo.finger_force()
obj_mass = float(m.body_mass[demo.cyl_id])
print()
print("weight = %.2f N ; friction budget = 2 * mu * N = %.2f N (mu=1.0) ; measured pad forces %.2f / %.2f N"
      % (obj_mass * 9.81, 2 * 1.0 * min(f["left"], f["right"]), f["left"], f["right"]))