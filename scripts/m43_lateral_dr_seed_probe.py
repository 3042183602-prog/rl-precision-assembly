import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from h1_assembly.dr import DRConfig
from env_factory import make_env
dr = DRConfig(name="lateral_only", enabled=True, lateral_offset_m=(0.0, 0.002),
              tilt_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0), peg_diameter_tol_frac=(0.0, 0.0),
              friction=None, start_height_m=(0.070, 0.070))
def probe(seed_base, n=8):
    env = make_env(level="L2", variant="chamfer", dr=dr, max_steps=100, seed=seed_base)
    out = []
    for k in range(n):
        env.reset(seed=seed_base + k)
        out.append(round(env.perc.lateral_m() * 1000.0, 6))
    env.close()
    return out
a = probe(15000); b = probe(15000); c = probe(30000)
print("same seed_base, repeated run identical:", a == b)
print("different seed_base differs          :", a != c)
print("15000:", a)
print("30000:", c)
json.dump({"same_base_repeat_identical": a == b, "different_base_differs": a != c,
           "base_15000": a, "base_30000": c},
          open("results/eval/m43_lateral_dr_seed_probe.json", "w"), indent=2)