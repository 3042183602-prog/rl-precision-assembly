"""Aggregate every M4.4 protocol evaluation into one table for the report."""
import glob, json
from pathlib import Path
import numpy as np

EV = Path("results/eval_protocol")
OUT = Path("results")


def load(pattern):
    out = {}
    for p in sorted(glob.glob(str(EV / pattern))):
        d = json.loads(Path(p).read_text())
        out[d["tag"]] = d
    return out


def arm_means(pattern):
    groups = {}
    for tag, d in load(pattern).items():
        seed = tag.rsplit("_s", 1)[-1]
        arm = (tag.rsplit("_s", 1)[0].replace("m44_arm_", "")
               .replace("m44_armshift_", ""))
        cells = list(d["cells"].values())
        rec = {"seed": seed,
               "rate_mean": float(np.mean([c["success_rate"] for c in cells])),
               "steps": float(np.mean([c["steps"]["p50"] for c in cells if c["steps"]])),
               "peak_p50": float(np.mean([c["peak_force_n"]["p50"] for c in cells])),
               "peak_max": float(np.max([c["peak_force_n"]["max"] for c in cells])),
               "fint": float(np.mean([c["force_integral_ns"]["p50"] for c in cells]))}
        groups.setdefault(arm, []).append(rec)
    out = {}
    for arm, recs in groups.items():
        out[arm] = {"seeds": [r["seed"] for r in recs],
                    "n_seeds": len(recs),
                    "success_rate_mean": round(float(np.mean([r["rate_mean"] for r in recs])), 4),
                    "success_rate_per_seed": [round(r["rate_mean"], 4) for r in recs],
                    "steps_mean": round(float(np.mean([r["steps"] for r in recs])), 2),
                    "peak_force_p50_mean": round(float(np.mean([r["peak_p50"] for r in recs])), 3),
                    "peak_force_max": round(float(np.max([r["peak_max"] for r in recs])), 3),
                    "force_integral_mean": round(float(np.mean([r["fint"] for r in recs])), 4)}
    return out


def main():
    frozen = {}
    for tag in ("m44_p2_L2ckpt_L234", "m44_p2_L1ckpt_L12", "m44_p2_L0ckpt_L02",
                "m44_p2_expert_all", "m44_p1_zero_action_L2"):
        p = EV / (tag + "_summary.json")
        if p.exists():
            frozen[tag] = json.loads(p.read_text())
    summary = {"frozen_and_expert": {t: d["cells"] for t, d in frozen.items()},
               "arms": arm_means("m44_arm_*_summary.json"),
               "friction_shift": arm_means("m44_armshift_*_summary.json")}
    (OUT / "m44_summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["# M4.4 aggregate", "", "## Frozen policies / Expert (protocol evaluation)", "",
             "| evaluation | cell | success | rate | steps p50 | peakF p50 | peakF max | Fint p50 |",
             "|---|---|---|---|---|---|---|---|"]
    for t, d in frozen.items():
        for c, cell in d["cells"].items():
            lines.append("| %s | %s | %d/%d | %.3f | %s | %s | %s | %s |" % (
                t, c, cell["success"], cell["n"], cell["success_rate"],
                cell["steps"]["p50"] if cell["steps"] else "-",
                cell["peak_force_n"]["p50"] if cell["peak_force_n"] else "-",
                cell["peak_force_n"]["max"] if cell["peak_force_n"] else "-",
                cell["force_integral_ns"]["p50"] if cell["force_integral_ns"] else "-"))
    for name, key in (("Trained arms (L2, 3 seeds each)", "arms"),
                      ("Friction shift 0.2-0.8", "friction_shift")):
        lines += ["", "## " + name, "",
                  "| arm | seeds | success mean | per seed | steps | peakF p50 | peakF max | Fint |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm, r in summary[key].items():
            lines.append("| %s | %d | %.3f | %s | %.1f | %.2f | %.2f | %.4f |" % (
                arm, r["n_seeds"], r["success_rate_mean"], r["success_rate_per_seed"],
                r["steps_mean"], r["peak_force_p50_mean"], r["peak_force_max"],
                r["force_integral_mean"]))
    (OUT / "m44_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()