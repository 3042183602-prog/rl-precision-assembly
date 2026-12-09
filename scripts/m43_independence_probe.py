import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from h1_assembly.dr import DRConfig
from env_factory import make_env

def probe(label, seed_base, n=8):
    env = make_env(level="L2", variant="chamfer", dr=DRConfig(name="none", enabled=False),
                  max_steps=100, seed=seed_base)
    lats = []
    for k in range(n):
        env.reset(seed=seed_base + k)
        lats.append(round(env.perc.lateral_m() * 1000.0, 6))
    env.close()
    print("%s seed_base=%d -> %s" % (label, seed_base, lats))
    return lats

s1 = probe("A", 9000)
s2 = probe("B", 20000)
print("identical despite different seeds:", s1 == s2)
print("spread_mm: min %.4f max %.4f" % (min(s1 + s2), max(s1 + s2)))

# Does sequence POSITION (not seed) determine the value? Reset once extra, then
# replay the same seeds; if the values shift, state is carried across episodes.
env = make_env(level="L2", variant="chamfer", dr=DRConfig(name="none", enabled=False),
              max_steps=100, seed=9000)
env.reset(seed=9999)          # extra reset inserted at the front
lats3 = []
for k in range(6):
    env.reset(seed=9000 + k)
    lats3.append(round(env.perc.lateral_m() * 1000.0, 6))
env.close()
print("C seed_base=9000 after one extra reset -> %s" % (lats3,))
print("same seeds as A but values differ:", lats3 != s1[:6])
json.dump({"A_9000": s1, "B_20000": s2, "C_9000_shifted": lats3,
           "seed_invariant": s1 == s2, "position_dependent": lats3 != s1[:6]},
          open("results/eval/m43_independence_probe.json", "w"), indent=2)