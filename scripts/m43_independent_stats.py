import json,csv
from pathlib import Path
import numpy as np
def rd(t):
    return list(csv.DictReader(open(Path("results/eval")/(t+"_episodes.csv"))))
def stats(xs):
    if not xs: return None
    v=sorted(xs); n=len(v)
    return {"n":n,"min":round(v[0],4),"p50":round(v[n//2],4),
            "p90":round(v[min(n-1,int(round(0.9*(n-1))))],4),"max":round(v[-1],4),
            "mean":round(float(np.mean(v)),4)}
groups={"A_L0ckpt_L2":"m43_A_L0ckpt_L2_lateralDR","B_L1ckpt_L2":"m43_B_L1ckpt_L2_lateralDR",
        "CTRL_L2ckpt_L2":"m43_CTRL_L2ckpt_L2_lateralDR","C_L2ckpt_L3":"m43_C_L3_lateralDR"}
out={}
for name,tag in groups.items():
    rows=rd(tag); s=[r for r in rows if r["success"]=="True"]; f=[r for r in rows if r["success"]!="True"]
    allf=[float(r["max_force_n"]) for r in rows]
    out[name]={"n":len(rows),"success":len(s),
        "peak_force_all":stats(allf),
        "peak_force_success":stats([float(r["max_force_n"]) for r in s]),
        "peak_force_fail":stats([float(r["max_force_n"]) for r in f]),
        "force_integral_success":stats([float(r["force_integral_ns"]) for r in s]),
        "steps_success":stats([float(r["steps"]) for r in s]),
        "tilt_episode_max_success":stats([float(r["tilt_episode_max_deg"]) for r in s]),
        "initial_lateral":stats([float(r["initial_lateral_mm"]) for r in rows]),
        "reasons":{x:sum(1 for r in rows if r["reason"]==x) for x in sorted({r["reason"] for r in rows})}}
Path("results/eval/m43_independent_stats.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=1))