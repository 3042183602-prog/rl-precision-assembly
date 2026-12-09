"""Build every graduation-report figure from recorded artifacts only.

Inputs (all produced by real runs):
  results/eval_protocol/*_summary.json  - protocol evaluations
  results/traces/force_depth_traces.csv - per-step contact traces
  results/m44_train_*.log               - training logs (parsed for eval history)
Nothing here invents a number: every value is read from a file.
"""
import argparse, csv, json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(".")
EV = ROOT / "results" / "eval_protocol"
FIG = ROOT / "results" / "figures"
COLORS = {"chamfer": "#2b6cb0", "flat": "#c05621"}


def load_summary(tag):
    p = EV / (tag + "_summary.json")
    return json.loads(p.read_text()) if p.exists() else None


def wilson_err(c):
    lo, hi = c["wilson95"]
    return [c["success_rate"] - lo, hi - c["success_rate"]]


def fig_success_by_level():
    s = load_summary("m44_p1_L2ckpt_L234")
    z = load_summary("m44_p1_zero_action_L2")
    e01 = load_summary("m44z_expert_L01_drNone")
    if not s:
        print("skip fig1: missing summary")
        return
    levels = ["L2", "L3", "L4"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    width = 0.36
    for i, v in enumerate(("chamfer", "flat")):
        rates = [s["cells"]["%s_%s" % (l, v)]["success_rate"] for l in levels]
        errs = np.array([wilson_err(s["cells"]["%s_%s" % (l, v)]) for l in levels]).T
        xs = np.arange(len(levels)) + (i - 0.5) * width
        ax.bar(xs, rates, width, label=v, color=COLORS[v],
               yerr=errs, capsize=3, error_kw={"lw": 1.0})
        for x, r in zip(xs, rates):
            ax.text(x, r + 0.02, "%.0f%%" % (100 * r), ha="center", fontsize=8)
    if z:
        ax.axhline(z["cells"]["L2_chamfer"]["success_rate"], color="grey", ls=":",
                   label="zero-action control")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(["L2\n(1000 um)", "L3\n(500 um)", "L4\n(250 um)"])
    ax.set_ylabel("success rate (40 episodes / cell)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Frozen L2 PPO policy evaluated zero-shot on tighter clearances\n"
                 "(independent initial states, lateral 0-2 mm, friction fixed)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_success_by_level.png")
    plt.close(fig)
    print("fig1 ok")


def _episodes(tag):
    p = EV / (tag + "_episodes.csv")
    if not p.exists():
        return []
    return list(csv.DictReader(open(p)))


def fig_force_box():
    tag = "m44_p1_L2ckpt_L234"
    rows = _episodes(tag)
    if not rows:
        print("skip fig2: missing episodes")
        return
    levels = ["L2", "L3", "L4"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=160)
    for ax, key, title, scale in ((axes[0], "peak_force_n", "peak contact force (whole episode)", 1.0),
                                  (axes[1], "force_integral_ns", "contact-force integral", 1.0)):
        data, labels, colors = [], [], []
        for v in ("chamfer", "flat"):
            for l in levels:
                sel = [float(r[key]) for r in rows if r["level"] == l and r["variant"] == v]
                if sel:
                    data.append(sel); labels.append("%s\n%s" % (l, v[0].upper()))
                    colors.append(COLORS[v])
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        medianprops={"color": "black", "lw": 1.2})
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(labelsize=7)
    axes[0].axhline(30.0, color="red", ls="--", lw=1.0)
    axes[0].text(0.6, 30.8, "30 N instantaneous success limit", color="red", fontsize=7)
    fig.suptitle("Contact quality of the frozen L2 policy at each clearance (40 episodes/cell)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_contact_quality.png")
    plt.close(fig)
    print("fig2 ok")


def fig_traces():
    p = ROOT / "results" / "traces" / "force_depth_traces.csv"
    if not p.exists():
        print("skip fig3: missing traces")
        return
    rows = list(csv.DictReader(open(p)))
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.2), dpi=160, sharex=True)
    for j, level in enumerate(("L2", "L3", "L4")):
        for i, (key, ylab) in enumerate((("force_n", "contact force [N]"),
                                         ("depth_mm", "insertion depth [mm]"))):
            ax = axes[i][j]
            for v in ("chamfer", "flat"):
                sel = [r for r in rows if r["level"] == level and r["variant"] == v
                       and int(r["episode"]) == 0]
                if not sel:
                    continue
                xs = [float(r["t_s"]) for r in sel]
                ys = [float(r[key]) for r in sel]
                ax.plot(xs, ys, marker="o", ms=2.5, lw=1.2, color=COLORS[v], label=v)
            ax.set_ylabel(ylab, fontsize=8)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("time [s]", fontsize=8)
            if i == 0:
                ax.set_title(level, fontsize=9)
            if i == 0 and j == 2:
                ax.legend(fontsize=7)
    fig.suptitle("Contact force and insertion depth, frozen L2 policy (seed 15000)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_force_depth_traces.png")
    plt.close(fig)
    print("fig3 ok")


EVAL_RE = re.compile(r"\[eval @ (\d+)\] success (\d+)/(\d+)")


def parse_log(path):
    if not Path(path).exists():
        return None
    pts = []
    for line in open(path, errors="ignore"):
        m = EVAL_RE.search(line)
        if m:
            pts.append((int(m.group(1)), int(m.group(2)) / int(m.group(3))))
    return pts or None


def fig_training_curves():
    arms = {
        "direct at L2": ["results/m44_train_direct_s101.log",
                        "results/m44_train_direct_s202.log",
                        "results/m44_train_direct_s303.log"],
        "geometric curriculum": ["results/m44_train_curric_s101.log",
                                 "results/m44_train_curric_s202.log",
                                 "results/m44_train_curric_s303.log"],
        "friction DR (0.2-0.8)": ["results/m44_train_dr_s101.log",
                                  "results/m44_train_dr_s202.log",
                                  "results/m44_train_dr_s303.log"],
        "SAC (same env)": ["results/m44_train_sac_s101.log",
                           "results/m44_train_sac_s202.log",
                           "results/m44_train_sac_s303.log"],
        "SAC + curriculum": ["results/m44_train_saccurric_s101.log",
                             "results/m44_train_saccurric_s202.log",
                             "results/m44_train_saccurric_s303.log"],
        "SAC, 3x budget (600k)": ["results/m44_train_saclong_s101.log"],
    }
    colors = {"direct at L2": "#c53030", "geometric curriculum": "#2f855a",
              "friction DR (0.2-0.8)": "#2b6cb0", "SAC (same env)": "#6b46c1",
              "SAC + curriculum": "#d69e2e", "SAC, 3x budget (600k)": "#1a202c"}
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
    plotted = False
    for name, paths in arms.items():
        for k, path in enumerate(paths):
            pts = parse_log(path)
            if not pts:
                continue
            xs = [p[0] / 1000.0 for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", ms=2.5, lw=1.1, color=colors[name],
                    alpha=0.45 if k else 1.0,
                    label=name if k == 0 else None)
            plotted = True
    if not plotted:
        print("skip fig4: no training logs")
        plt.close(fig)
        return
    ax.set_xlabel("environment steps [k]")
    ax.set_ylabel("held-out success rate during training")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Training curves (3 seeds per arm; thin lines = seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_training_curves.png")
    plt.close(fig)
    print("fig4 ok")


def fig_arm_bars():
    """Success / steps / force for the trained arms, from protocol evaluations."""
    arms = [("Direct at L2 (PPO)", "direct_L2"),
            ("Curriculum (PPO)", "curric_L2"),
            ("Direct + friction DR", "fricDR_L2"),
            ("SAC (direct)", "sac_L2"),
            ("SAC + curriculum", "saccurric_L2")]
    got = []
    for name, key in arms:
        trials = []
        for p in sorted(EV.glob("m44_arm_%s_s*_summary.json" % key)):
            trials.append(json.loads(p.read_text()))
        if not trials:
            continue
        merged = {"cells": {}, "n_seeds": len(trials)}
        cell_names = set()
        for t in trials:
            cell_names |= set(t["cells"].keys())
        for c in sorted(cell_names):
            if not c.startswith("L2_"):
                continue  # fig5 compares arms at the SAME level only
            cells = [t["cells"][c] for t in trials if c in t["cells"]]
            if not cells:
                continue
            merged["cells"][c] = {
                "success_rate": float(np.mean([x["success_rate"] for x in cells])),
                "wilson95": [float(np.mean([x["wilson95"][0] for x in cells])),
                             float(np.mean([x["wilson95"][1] for x in cells]))],
                "steps": {"p50": float(np.mean([x["steps"]["p50"] for x in cells]))},
                "peak_force_n": {k: float(np.mean([x["peak_force_n"][k] for x in cells]))
                                 for k in ("p50", "max")}}
        got.append((name, merged))
    if not got:
        print("skip fig5: no arm evaluations yet")
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=160)
    names = [n for n, _ in got]
    xs = np.arange(len(got))
    for ax, key, title in ((axes[0], "success_rate", "success rate"),
                           (axes[1], "steps", "steps to insert (p50)"),
                           (axes[2], "peak_force_n", "peak force (p50) [N]")):
        vals, errs = [], []
        for _, s in got:
            cells = list(s["cells"].values())
            if key == "success_rate":
                vals.append(float(np.mean([c["success_rate"] for c in cells])))
                e = np.mean([wilson_err(c) for c in cells], axis=0)
                errs.append(e)
            else:
                v = [c[key]["p50"] for c in cells if c.get(key)]
                vals.append(float(np.mean(v)) if v else 0.0)
                errs.append([0.0, 0.0])
        if key == "success_rate":
            ax.bar(xs, vals, 0.6, color="#3182ce", yerr=np.array(errs).T, capsize=3)
            ax.set_ylim(0, 1.1)
        else:
            ax.bar(xs, vals, 0.6, color="#dd6b20")
        ax.set_xticks(xs)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Trained arms under the identical evaluation protocol (L2, 40 episodes/cell)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_arm_comparison.png")
    plt.close(fig)
    print("fig5 ok")




def fig_ppo_vs_sac():
    """PPO (frozen L2 policy) vs SAC (600k) at L2/L3/L4 under the same protocol."""
    ppo = load_summary("m44_p2_L2ckpt_L234")
    sac = load_summary("m44_arm_saclong_final_L234_s101")
    if not ppo or not sac:
        print("skip fig6: missing ppo/sac summaries")
        return
    levels = ["L2", "L3", "L4"]
    variants = ["chamfer", "flat"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), dpi=160)
    width = 0.2
    metrics = (("success_rate", "success rate", 1.0),
               ("peak_force_n", "peak contact force (p50) [N]", None),
               ("force_integral_ns", "force integral (p50) [N s]", None))
    for ax, (key, title, _) in zip(axes, metrics):
        x = np.arange(len(levels))
        for k, (name, src) in enumerate((("PPO (184k)", ppo), ("SAC (600k)", sac))):
            vals = []
            for lv in levels:
                cs = [src["cells"]["%s_%s" % (lv, v)] for v in variants
                      if "%s_%s" % (lv, v) in src["cells"]]
                if key == "success_rate":
                    vals.append(float(np.mean([c["success_rate"] for c in cs])))
                else:
                    vals.append(float(np.mean([c[key]["p50"] for c in cs])))
            ax.bar(x + (k - 0.5) * width * 1.2, vals, width,
                   label=name, color="#2b6cb0" if k == 0 else "#c05621")
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        if key == "success_rate":
            ax.set_ylim(0, 1.1)
        ax.legend(fontsize=7)
    fig.suptitle("PPO vs SAC under the identical protocol (mean over chamfer+flat, 40 episodes each)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_ppo_vs_sac_levels.png")
    plt.close(fig)
    print("fig6 ok")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_success_by_level()
    fig_force_box()
    fig_traces()
    fig_training_curves()
    fig_arm_bars()
    fig_ppo_vs_sac()
    print("figures in", FIG)


if __name__ == "__main__":
    main()