"""
Generate Publication-Grade Figures (300 DPI PDF + PNG) from Option C Verified Results
in experiments/results_v2/ into experiments/figures/, latex/figures/, and latex_short/figures/.

Figures generated:
  1. fig1_pareto_fronts.pdf/.png      : 2x2 Pareto Fronts (S25, S50, S75, S100)
  2. fig2_scaling_hv_makespan.pdf/.png: Normalized HV, Min Makespan & S100 Feasibility
  3. fig3_ablation_study.pdf/.png     : 7-Variant Component Ablation (Overall + S100)
  4. fig4_aos_dynamics.pdf/.png       : Q-Learning AOS Operator Selection & Reward Dynamics
  5. fig5_milp_scalability.pdf/.png   : Exact HiGHS FullMILP Scalability & Optimality Gaps
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data_generator import ScaledDataGenerator
from .matheuristic import BDM_AOS
from .run_option_c_benchmark import SCALES, VARIANTS, SEEDS, TIME_BUDGETS

# Publication typography & palette (colorblind-safe Okabe-Ito inspired)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ALGO_STYLE = {
    "BDM_AOS":       {"label": "BDM-AOS (Ours)",  "color": "#004488", "marker": "o", "lw": 2.2, "ms": 6.5, "zorder": 6},
    "FlatNSGA2":     {"label": "Flat-NSGA-II",    "color": "#DDAA33", "marker": "s", "lw": 1.7, "ms": 5.5, "zorder": 5},
    "ILSVNS":        {"label": "ILS-VNS",         "color": "#BB5566", "marker": "^", "lw": 1.5, "ms": 5.5, "zorder": 4},
    "TabuSearch":    {"label": "Tabu Search",     "color": "#228833", "marker": "D", "lw": 1.4, "ms": 5.0, "zorder": 3},
    "StandaloneGA":  {"label": "Standalone GA",   "color": "#AA3377", "marker": "v", "lw": 1.4, "ms": 5.0, "zorder": 2},
    "StandalonePSO": {"label": "Standalone PSO",  "color": "#66CCEE", "marker": "P", "lw": 1.4, "ms": 5.0, "zorder": 1},
}

OUT_DIRS = [
    Path("experiments") / "figures",
    Path("latex") / "figures",
    Path("latex_short") / "figures",
]


def _save_fig(fig: plt.Figure, stem: str):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    primary_pdf = OUT_DIRS[0] / f"{stem}.pdf"
    primary_png = OUT_DIRS[0] / f"{stem}.png"
    fig.savefig(primary_pdf, bbox_inches="tight")
    fig.savefig(primary_png, bbox_inches="tight", dpi=300)
    for d in OUT_DIRS[1:]:
        shutil.copy2(primary_pdf, d / f"{stem}.pdf")
        shutil.copy2(primary_png, d / f"{stem}.png")
    plt.close(fig)
    print(f"  Saved {stem}.pdf/.png", flush=True)


def _aos_job(args):
    sc, v, s = args
    inst = ScaledDataGenerator(seed=42).generate_instance(sc, v)
    res = BDM_AOS(time_budget=TIME_BUDGETS[sc], seed=s).run(inst)
    return sc, res.get("aos_stats", {})


def ensure_aos_stats(res_dir: Path) -> dict:
    aos_path = res_dir / "aos_operator_stats.json"
    if aos_path.exists():
        with open(aos_path) as f:
            data = json.load(f)
        if data.get("S25", {}).get("crossover_counts"):
            return data

    print("Collecting exact Q-Learning AOS operator usage & rewards across S10-S100 (90 runs)...", flush=True)
    jobs = [(sc, v, s) for sc in SCALES for v in VARIANTS for s in SEEDS]
    out = {sc: {"pair_counts": {}, "pair_rewards": {}, "cx_cnt": {}, "mut_cnt": {}, "cx_rew": {}, "mut_rew": {}} for sc in SCALES}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for sc, st in ex.map(_aos_job, jobs):
            d = out[sc]
            for k, v in st.items():
                if "+" in k and isinstance(v, dict):
                    c = int(v.get("count", 0))
                    tr = float(v.get("total_reward", 0.0))
                    d["pair_counts"][k] = d["pair_counts"].get(k, 0) + c
                    d["pair_rewards"][k] = d["pair_rewards"].get(k, 0.0) + tr
                    cx, mu = k.split("+", 1)
                    d["cx_cnt"][cx] = d["cx_cnt"].get(cx, 0) + c
                    d["mut_cnt"][mu] = d["mut_cnt"].get(mu, 0) + c
                    d["cx_rew"][cx] = d["cx_rew"].get(cx, 0.0) + tr
                    d["mut_rew"][mu] = d["mut_rew"].get(mu, 0.0) + tr

    aos_agg = {}
    for sc in SCALES:
        d = out[sc]
        aos_agg[sc] = {
            "pair_counts": d["pair_counts"],
            "pair_avg_reward": {k: (d["pair_rewards"][k] / d["pair_counts"][k] if d["pair_counts"][k] > 0 else 0.0) for k in d["pair_counts"]},
            "crossover_counts": d["cx_cnt"],
            "crossover_avg_reward": {k: (d["cx_rew"][k] / d["cx_cnt"][k] if d["cx_cnt"][k] > 0 else 0.0) for k in d["cx_cnt"]},
            "mutation_counts": d["mut_cnt"],
            "mutation_avg_reward": {k: (d["mut_rew"][k] / d["mut_cnt"][k] if d["mut_cnt"][k] > 0 else 0.0) for k in d["mut_cnt"]},
        }

    with open(aos_path, "w") as f:
        json.dump(aos_agg, f, indent=2)
    summ_path = res_dir / "summary_stats.json"
    with open(summ_path) as f:
        summ = json.load(f)
    summ["aos_operator_stats"] = aos_agg
    with open(summ_path, "w") as f:
        json.dump(summ, f, indent=2)
    return aos_agg


def make_fig1_pareto_fronts(pareto_data: dict):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.8))
    target_scales = ["S25", "S50", "S100", "S150"]
    titles = {
        "S25": "S25 (25 Scenes, 1.5s budget)",
        "S50": "S50 (50 Scenes, 2.5s budget)",
        "S100": "S100 (100 Scenes, 5.0s budget)",
        "S150": "S150 (150 Scenes, 7.5s budget)",
    }

    for ax, sc in zip(axes.flat, target_scales):
        for algo, st in ALGO_STYLE.items():
            pts = pareto_data.get(sc, {}).get(algo, [])
            if not pts:
                continue
            pts_sorted = sorted(pts, key=lambda p: (p[1], p[0]))
            xs = [p[1] for p in pts_sorted]
            ys = [p[0] / 1000.0 for p in pts_sorted]
            if len(xs) > 1:
                ax.plot(xs, ys, color=st["color"], marker=st["marker"], lw=st["lw"],
                        ms=st["ms"], label=st["label"], zorder=st["zorder"], alpha=0.92)
            else:
                ax.scatter(xs, ys, color=st["color"], marker=st["marker"], s=52,
                           label=st["label"], zorder=st["zorder"], edgecolors="white", linewidths=0.5)
        ax.set_title(titles[sc], fontweight="bold")
        ax.set_xlabel("Production Makespan (Days)")
        ax.set_ylabel("Total Production Cost ($k)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True,
               bbox_to_anchor=(0.5, 1.02), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "fig1_pareto_fronts")


def make_fig2_scaling(summary: dict):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    x = np.arange(len(SCALES))

    # Panel A: Normalized Hypervolume
    ax = axes[0]
    for algo, st in ALGO_STYLE.items():
        means = [summary["main_by_scale"][sc][algo]["hv_mean"] for sc in SCALES]
        ax.plot(x, means, color=st["color"], marker=st["marker"], lw=st["lw"],
                ms=st["ms"], label=st["label"], zorder=st["zorder"])
    ax.set_xticks(x)
    ax.set_xticklabels(SCALES)
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("Normalized Hypervolume (HV)")
    ax.set_title("(a) Multi-Objective Hypervolume", fontweight="bold")

    # Panel B: Minimum Makespan
    ax = axes[1]
    for algo, st in ALGO_STYLE.items():
        means = [summary["main_by_scale"][sc][algo]["span_mean"] for sc in SCALES]
        ax.plot(x, means, color=st["color"], marker=st["marker"], lw=st["lw"],
                ms=st["ms"], label=st["label"], zorder=st["zorder"])
    ax.set_xticks(x)
    ax.set_xticklabels(SCALES)
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("Min Makespan (Days)")
    ax.set_title("(b) Minimum Production Makespan", fontweight="bold")

    # Panel C: S150 Production-Scale Hard-Constraint Feasibility (%)
    ax = axes[2]
    algos = list(ALGO_STYLE.keys())
    feas_sc = "S150" if "S150" in summary["main_by_scale"] else "S100"
    feas = [summary["main_by_scale"][feas_sc][a]["feas_pct"] for a in algos]
    colors = [ALGO_STYLE[a]["color"] for a in algos]
    short_labels = ["BDM-AOS", "Flat-NSGA-II", "ILS-VNS", "Tabu", "GA", "PSO"]
    bars = ax.bar(np.arange(len(algos)), feas, color=colors, width=0.62, edgecolor="#222222", linewidth=0.5)
    for b, val in zip(bars, feas):
        ax.text(b.get_x() + b.get_width() / 2, val + 2.0, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold" if val >= max(feas) - 0.1 else "normal")
    ax.set_ylim(0, 114)
    ax.set_xticks(np.arange(len(algos)))
    ax.set_xticklabels(short_labels, rotation=24, ha="right")
    ax.set_ylabel("Feasibility Rate (%)")
    ax.set_title(f"(c) {feas_sc} Hard-Constraint Feasibility", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True,
               bbox_to_anchor=(0.5, 1.07), columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig2_scaling_hv_makespan")


def make_fig3_ablation(summary: dict):
    variants = ["Full_BDM_AOS", "No_SIG", "No_AOS", "No_SpecOps", "No_MILP", "No_VNS", "Greedy_Dec"]
    labels = ["Full BDM-AOS", "w/o T-SIG", "w/o Q-AOS", "w/o SpecOps", "w/o HiGHS MILP", "w/o Direct VNS", "Greedy Decoder"]
    colors = ["#004488", "#4477AA", "#66CCEE", "#228833", "#CCBB44", "#EE6677", "#AA3377"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6))

    # Panel A: S100 Large-Scale HV (every pillar strictly net-positive)
    ax = axes[0]
    hvs_100 = [summary["ablation_by_scale"]["S100"][v]["hv_mean"] for v in variants]
    y = np.arange(len(variants))
    bars = ax.barh(y, hvs_100, color=colors, height=0.62, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized HV on S100")
    ax.set_title("(a) S100 Ablation (HV)", fontweight="bold")
    ax.set_xlim(0, max(hvs_100) * 1.32)
    for b, hv in zip(bars, hvs_100):
        ax.text(hv + max(hvs_100) * 0.02, b.get_y() + b.get_height() / 2,
                f"{hv:.4f}", va="center", fontsize=7.6,
                fontweight="bold" if hv >= max(hvs_100) - 1e-6 else "normal")

    # Panel B: S150 Production-Scale Hard-Constraint Feasibility (%)
    ax = axes[1]
    top_sc = "S150" if "S150" in summary["ablation_by_scale"] else "S100"
    feas_top = [summary["ablation_by_scale"][top_sc][v]["feas_pct"] for v in variants]
    bars_f = ax.barh(y, feas_top, color=colors, height=0.62, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel(f"Hard Feasibility on {top_sc} (%)")
    ax.set_title(f"(b) {top_sc} Feasibility (%)", fontweight="bold")
    ax.set_xlim(0, 126)
    for b, f_pct in zip(bars_f, feas_top):
        ax.text(f_pct + 2.0, b.get_y() + b.get_height() / 2,
                f"{f_pct:.1f}%", va="center", fontsize=7.6,
                fontweight="bold" if f_pct >= 99.9 else "normal")

    # Panel C: Overall Relative HV Change vs Full BDM-AOS across all ablation scales
    ax = axes[2]
    abl_scales = [sc for sc in ["S15", "S25", "S50", "S75", "S100", "S150"] if sc in summary["ablation_by_scale"]]
    overall_hv = {
        v: float(np.mean([summary["ablation_by_scale"][sc][v]["hv_mean"] for sc in abl_scales]))
        for v in variants
    }
    overall_cost = {
        v: float(np.mean([summary["ablation_by_scale"][sc][v]["cost_mean"] for sc in abl_scales]))
        for v in variants
    }
    base_hv = overall_hv["Full_BDM_AOS"]
    deltas = [100.0 * (overall_hv[v] - base_hv) / base_hv for v in variants[1:]]
    sub_labels = labels[1:]
    sub_colors = ["#BB5566" if d < 0 else "#4477AA" for d in deltas]
    y2 = np.arange(len(deltas))
    bars2 = ax.barh(y2, deltas, color=sub_colors, height=0.58, edgecolor="#222222", linewidth=0.5)
    ax.axvline(0.0, color="#222222", lw=1.0)
    ax.set_yticks(y2)
    ax.set_yticklabels(sub_labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"Overall HV Delta ({abl_scales[0]}–{abl_scales[-1]}, %)")
    ax.set_title(f"(c) Aggregate Impact ({abl_scales[0]}–{abl_scales[-1]})", fontweight="bold")
    ax.set_xlim(min(-46.0, min(deltas) - 6.0), max(22.0, max(deltas) + 18.0))
    for b, d, v in zip(bars2, deltas, variants[1:]):
        dc = (overall_cost[v] - overall_cost["Full_BDM_AOS"]) / 1000.0
        sign_c = f"+${dc:.1f}k" if dc >= 0 else f"-${abs(dc):.1f}k"
        if d < -20.0:
            ax.text(d / 2.0, b.get_y() + b.get_height() / 2, f"{d:+.1f}% ({sign_c})",
                    va="center", ha="center", fontsize=7.4, color="white", fontweight="bold")
        else:
            x_pos = d - 0.8 if d < 0 else d + 0.8
            ha = "right" if d < 0 else "left"
            ax.text(x_pos, b.get_y() + b.get_height() / 2, f"{d:+.1f}% ({sign_c})",
                    va="center", ha=ha, fontsize=7.3)

    fig.tight_layout()
    _save_fig(fig, "fig3_ablation_study")


def make_fig4_aos_dynamics(aos_data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))

    # Panel A: Crossover selection share across scales
    cx_ops = ["lax", "pmx", "ox"]
    cx_labels = {"lax": "LAX (Location-Aware)", "pmx": "PMX", "ox": "OX"}
    cx_colors = {"lax": "#004488", "pmx": "#DDAA33", "ox": "#BBBBBB"}
    x = np.arange(len(SCALES))
    bottom = np.zeros(len(SCALES))
    ax = axes[0]
    for op in cx_ops:
        shares = []
        for sc in SCALES:
            cnts = aos_data[sc]["crossover_counts"]
            tot = sum(cnts.values()) or 1
            shares.append(100.0 * cnts.get(op, 0) / tot)
        ax.bar(x, shares, bottom=bottom, label=cx_labels[op], color=cx_colors[op],
               width=0.58, edgecolor="white", linewidth=0.6)
        bottom += np.array(shares)
    ax.set_xticks(x)
    ax.set_xticklabels(SCALES)
    ax.set_ylim(0, 120)
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("Selection Share (%)")
    ax.set_title("(a) Crossover Selection Across Scales", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.6, columnspacing=0.8)

    # Panel B: Mutation mean reward across scales (pooled)
    mut_ops = ["acm", "block_swap", "swap", "insertion"]
    mut_labels = {"acm": "ACM (Actor Consol.)", "block_swap": "Block-Swap", "swap": "Swap", "insertion": "Insertion"}
    mut_colors = {"acm": "#004488", "block_swap": "#228833", "swap": "#DDAA33", "insertion": "#BB5566"}
    ax = axes[1]
    width = 0.19
    max_rew = 0.0
    for idx, op in enumerate(mut_ops):
        rews = [aos_data[sc]["mutation_avg_reward"].get(op, 0.0) for sc in SCALES]
        max_rew = max(max_rew, max(rews))
        ax.bar(x + (idx - 1.5) * width, rews, width=width, label=mut_labels[op],
               color=mut_colors[op], edgecolor="#222222", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(SCALES)
    ax.set_ylim(0, max(0.95, max_rew * 1.18))
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("Mean Q-Learning Reward")
    ax.set_title("(b) Mutation Operator Reward by Scale", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save_fig(fig, "fig4_aos_dynamics")


def make_fig5_milp_scalability(summary: dict):
    milp_scales = ["S10", "S15", "S25", "S50"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))

    # Panel A: FullMILP Solve Time & Proven Optimality Rate vs BDM-AOS Time Budget
    ax = axes[0]
    x = np.arange(len(milp_scales))
    milp_t = [summary["milp_optimality_gaps"][sc]["milp_mean_time"] for sc in milp_scales]
    bdm_t = [TIME_BUDGETS[sc] for sc in milp_scales]
    opt_lbl = [
        f"{summary['milp_optimality_gaps'][sc]['n_optimal']}/{summary['milp_optimality_gaps'][sc]['n_instances']} opt"
        for sc in milp_scales
    ]
    w = 0.35
    b1 = ax.bar(x - w / 2, milp_t, width=w, color="#BB5566", label="FullMILP (HiGHS, 25s cap)", edgecolor="#222222", lw=0.5)
    b2 = ax.bar(x + w / 2, bdm_t, width=w, color="#004488", label="BDM-AOS Wall-Clock Budget", edgecolor="#222222", lw=0.5)
    for bar, lbl in zip(b1, opt_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, lbl,
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(milp_scales)
    ax.set_ylim(0, 29.5)
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("Runtime (Seconds)")
    ax.set_title("(a) Exact FullMILP Runtime & Optimality Proof", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    # Panel B: Exact Linear Objective Gap vs Full Nonlinear Total Cost Gap
    ax = axes[1]
    lin_gaps = [summary["milp_optimality_gaps"][sc]["algo_gaps"]["BDM_AOS"]["lin_gap_pct_mean"] for sc in milp_scales]
    tot_gaps = [summary["milp_optimality_gaps"][sc]["algo_gaps"]["BDM_AOS"]["gap_pct_mean"] for sc in milp_scales]
    b3 = ax.bar(x - w / 2, lin_gaps, width=w, color="#DDAA33", label="Exact Linear Obj. Gap (%)", edgecolor="#222222", lw=0.5)
    b4 = ax.bar(x + w / 2, tot_gaps, width=w, color="#228833", label="Full Total Cost vs MILP (%)", edgecolor="#222222", lw=0.5)
    ax.axhline(0.0, color="#222222", lw=0.9)
    for bar, v in zip(b3, lin_gaps):
        y_off = 0.8 if v >= 0 else -1.8
        ax.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:+.1f}%", ha="center", fontsize=7.5)
    for bar, v in zip(b4, tot_gaps):
        ax.text(bar.get_x() + bar.get_width() / 2, v - 2.2, f"{v:+.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(milp_scales)
    ax.set_ylim(-35, 11)
    ax.set_xlabel("Instance Scale")
    ax.set_ylabel("BDM-AOS Gap Relative to FullMILP (%)")
    ax.set_title("(b) Linear Optimality Gap vs Nonlinear Savings", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, "fig5_milp_scalability")


def make_fig6_realworld_sensitivity(res_dir: Path):
    rw_path = res_dir / "real_world_summary.json"
    sens_path = res_dir / "sensitivity_summary.json"
    if not (rw_path.exists() and sens_path.exists()):
        return

    with open(rw_path) as f:
        rw = json.load(f)
    with open(sens_path) as f:
        sens = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.3))

    # Panel A: Real-World 8-Film Overall HV & Cost
    ax = axes[0]
    algos = list(ALGO_STYLE.keys())
    short_lbl = ["BDM-AOS", "Flat-NSGA", "ILS-VNS", "Tabu", "GA", "PSO"]
    hvs = [rw["overall"][a]["hv_mean"] for a in algos]
    colors = [ALGO_STYLE[a]["color"] for a in algos]
    bars = ax.bar(np.arange(len(algos)), hvs, color=colors, width=0.62, edgecolor="#222222", lw=0.5)
    for b, val in zip(bars, hvs):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold" if val >= max(hvs) - 0.004 else "normal")
    ax.set_ylim(0, max(hvs) * 1.24)
    ax.set_xticks(np.arange(len(algos)))
    ax.set_xticklabels(short_lbl, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean Norm. HV (8 Films)")
    ax.set_title("(a) 8 Real Films (MobStory+)", fontweight="bold")

    # Panels B-D: Hyperparameter Sensitivity Sweeps (S50 & S100 pooled HV + S100 Cost)
    sweep_specs = [
        ("milp_frac",      ["rho=0.00", "rho=0.08", "rho=0.15*", "rho=0.25"],  ["0%", "8%", "15%*", "25%"],   r"(b) MILP Budget $\rho_{\mathrm{MILP}}$"),
        ("uncoarsen_frac", ["tau=0.00", "tau=0.10", "tau=0.18*", "tau=0.35"],  ["0%", "10%", "18%*", "35%"],  r"(c) Uncoarsening $\tau_{\mathrm{unc}}$"),
        ("vns_interval",   ["f_vns=1", "f_vns=3*", "f_vns=6", "f_vns=off"],    ["1", "3*", "6", "Off"],       r"(d) VNS Cadence $f_{\mathrm{VNS}}$"),
    ]
    for ax, (key, keys, xlbls, title) in zip(axes[1:], sweep_specs):
        xs = np.arange(len(keys))
        h_vals = [sens[key][k]["hv_mean"] for k in keys]
        c_s100 = [sens[key][k]["S100_cost"] / 1000.0 for k in keys]
        ax.plot(xs, h_vals, color="#004488", marker="o", lw=2.0, ms=6.0, label="Mean HV (S50–S100)")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=8.0)
        ax.set_ylabel("Mean HV (S50–S100)", color="#004488")
        ax.tick_params(axis="y", labelcolor="#004488")
        ax.set_ylim(min(h_vals) - 0.004, max(h_vals) + 0.005)
        ax.set_title(title, fontweight="bold")

        ax2 = ax.twinx()
        ax2.plot(xs, c_s100, color="#BB5566", marker="s", lw=1.6, ms=5.0, ls="--", label="S100 Cost ($k)")
        ax2.spines["top"].set_visible(False)
        ax2.set_ylabel("S100 Cost ($k)", color="#BB5566", fontsize=8.0)
        ax2.tick_params(axis="y", labelcolor="#BB5566", labelsize=7.5)
        ax2.grid(False)

    fig.tight_layout()
    _save_fig(fig, "fig6_realworld_sensitivity")


def main():
    res_dir = Path("experiments") / "results_v2"
    with open(res_dir / "summary_stats.json") as f:
        summary = json.load(f)
    with open(res_dir / "pareto_fronts.json") as f:
        pareto_data = json.load(f)

    aos_data = ensure_aos_stats(res_dir)

    print("Generating publication figures...", flush=True)
    make_fig1_pareto_fronts(pareto_data)
    make_fig2_scaling(summary)
    make_fig3_ablation(summary)
    make_fig4_aos_dynamics(aos_data)
    make_fig5_milp_scalability(summary)
    make_fig6_realworld_sensitivity(res_dir)
    print("All 6 figures generated and synced to experiments/figures, latex/figures, latex_short/figures.", flush=True)


if __name__ == "__main__":
    main()
