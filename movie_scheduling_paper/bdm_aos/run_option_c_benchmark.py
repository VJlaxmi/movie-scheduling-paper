"""
Option C: Publication-Grade Multi-Instance Equal-Wall-Clock Benchmark Suite
for BDM-AOS v2.2 vs 6 Competing Architectures + 7-Variant Component Ablation
+ Exact HiGHS FullMILP Optimality Gap Analysis.

Outputs written to experiments/results_v2/:
  - main_runs.csv          : 6 scales x 5 instances x 3 seeds x 6 metaheuristics (540 runs)
  - milp_exact_runs.csv    : Exact HiGHS MILP on S10, S15, S25 (v0..v4) + S50 (v0..v2)
  - ablation_runs.csv      : 5 scales x 5 instances x 3 seeds x 7 ablation variants (525 runs)
  - pareto_fronts.json     : Representative Pareto fronts per scale & algorithm for plotting
  - aos_operator_stats.json: Aggregated Q-Learning AOS operator usage & rewards per scale
  - summary_stats.json     : Complete aggregated metrics, Friedman, Wilcoxon+Holm, A12, Cohen's d
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import time
import math
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

from .data_generator import ScaledDataGenerator
from .evaluator import evaluate_schedule
from .matheuristic import BDM_AOS
from .baselines import (
    StandaloneGA,
    StandalonePSO,
    TabuSearch,
    ILSVNS,
    FlatNSGA2,
    FullMILP,
)
from .nsga2 import Solution, compute_hypervolume, compute_igd


# ---------------------------------------------------------------------------
# Benchmark Configuration
# ---------------------------------------------------------------------------
SCALES = ["S10", "S15", "S25", "S50", "S75", "S100", "S150"]
ABLATION_SCALES = ["S15", "S25", "S50", "S75", "S100", "S150"]
VARIANTS = [0, 1, 2, 3, 4]
SEEDS = [0, 1, 2, 3, 4, 5]          # 5 variants x 6 seeds = 30 paired runs/scale (N=30 gold standard)
ABLATION_SEEDS = [0, 1, 2]          # 5 variants x 3 seeds = 15 paired runs/scale (630 paired ablation records)

TIME_BUDGETS = {
    "S10": 0.6,
    "S15": 1.0,
    "S25": 1.5,
    "S50": 2.5,
    "S75": 3.5,
    "S100": 5.0,
    "S150": 7.5,
}

MAIN_ALGORITHMS = [
    "BDM_AOS",
    "FlatNSGA2",
    "ILSVNS",
    "TabuSearch",
    "StandaloneGA",
    "StandalonePSO",
]

ABLATION_VARIANTS = [
    "Full_BDM_AOS",
    "No_MILP",
    "No_VNS",
    "No_AOS",
    "No_SIG",
    "No_SpecOps",
    "Greedy_Dec",
]


def _set_single_thread_env():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_main_job(args: Tuple[str, int, int]) -> List[Dict]:
    """Run all 6 metaheuristics sequentially on one (scale, variant, seed) under equal budget."""
    _set_single_thread_env()
    scale, variant, seed = args
    tb = TIME_BUDGETS[scale]
    gen = ScaledDataGenerator(seed=42)
    inst = gen.generate_instance(scale, variant)

    runners = [
        ("BDM_AOS",       lambda: BDM_AOS(time_budget=tb, seed=seed).run(inst)),
        ("FlatNSGA2",     lambda: FlatNSGA2(time_budget=tb, seed=seed).run(inst)),
        ("ILSVNS",        lambda: ILSVNS(time_budget=tb, seed=seed).run(inst)),
        ("TabuSearch",    lambda: TabuSearch(time_budget=tb, seed=seed).run(inst)),
        ("StandaloneGA",  lambda: StandaloneGA(time_budget=tb, seed=seed).run(inst)),
        ("StandalonePSO", lambda: StandalonePSO(time_budget=tb, seed=seed).run(inst)),
    ]

    rows = []
    for algo_name, fn in runners:
        res = fn()
        pf = [(float(c), float(m)) for c, m in res.get("pareto_front", [])]
        if not pf:
            pf = [(float(res["best_cost"]), float(res["best_makespan"]))]
        bd = res.get("breakdown", {})
        if not bd and res.get("best_schedule"):
            bd = evaluate_schedule(res["best_schedule"], inst).get("breakdown", {})
        rows.append({
            "scale": scale,
            "num_scenes": inst.num_scenes,
            "variant": variant,
            "seed": seed,
            "time_budget": tb,
            "algorithm": algo_name,
            "best_cost": float(res["best_cost"]),
            "best_base_cost": float(res.get("best_base_cost", res["best_cost"])),
            "best_makespan": float(res["best_makespan"]),
            "min_makespan": float(res.get("min_makespan", res["best_makespan"])),
            "feasible": bool(res.get("feasible", False)),
            "total_violations": int(res.get("total_violations", 0)),
            "pareto_size": int(len(pf)),
            "runtime": float(res["runtime"]),
            "total_evals": int(res.get("total_evals", 0)),
            "num_blocks": int(res.get("num_blocks", inst.num_scenes)),
            "vns_improvements": int(res.get("vns_improvements", 0)),
            "milp_calls": int(res.get("milp_calls", 0)),
            "milp_improvements": int(res.get("milp_improvements", 0)),
            "milp_cost_saved": float(res.get("milp_cost_saved", 0.0)),
            "milp_time": float(res.get("milp_time", 0.0)),
            "actor_wages": float(bd.get("wages", 0.0)),
            "transfer_cost": float(bd.get("transfers", 0.0)),
            "holding_cost": float(bd.get("holding_fees", 0.0)),
            "deadline_penalty": float(bd.get("deadlines", 0.0)),
            "linear_cost": float(res["best_cost"]) - float(bd.get("transfers", 0.0)),
            "pareto_front": pf,
            "aos_stats": res.get("aos_stats", {}),
        })
    return rows


def _run_ablation_job(args: Tuple[str, int, int]) -> List[Dict]:
    """Run all 6 ablated BDM-AOS variants on one (scale, variant, seed) under equal budget.
    (Full_BDM_AOS is copied from main_runs for exact pairing, or run directly if standalone.)
    """
    _set_single_thread_env()
    scale, variant, seed = args
    tb = TIME_BUDGETS[scale]
    gen = ScaledDataGenerator(seed=42)
    inst = gen.generate_instance(scale, variant)

    runners = [
        ("No_MILP",    lambda: BDM_AOS(time_budget=tb, use_milp_polish=False, seed=seed).run(inst)),
        ("No_VNS",     lambda: BDM_AOS(time_budget=tb, use_vns=False, seed=seed).run(inst)),
        ("No_AOS",     lambda: BDM_AOS(time_budget=tb, use_aos=False, seed=seed).run(inst)),
        ("No_SIG",     lambda: BDM_AOS(time_budget=tb, flat_mode=True, seed=seed).run(inst)),
        ("No_SpecOps", lambda: BDM_AOS(time_budget=tb, use_spec_ops=False, seed=seed).run(inst)),
        ("Greedy_Dec", lambda: BDM_AOS(time_budget=tb, decoder_mode="greedy", seed=seed).run(inst)),
    ]

    rows = []
    for var_name, fn in runners:
        res = fn()
        pf = [(float(c), float(m)) for c, m in res.get("pareto_front", [])]
        if not pf:
            pf = [(float(res["best_cost"]), float(res["best_makespan"]))]
        rows.append({
            "scale": scale,
            "num_scenes": inst.num_scenes,
            "variant": variant,
            "seed": seed,
            "time_budget": tb,
            "variant_name": var_name,
            "best_cost": float(res["best_cost"]),
            "best_base_cost": float(res.get("best_base_cost", res["best_cost"])),
            "best_makespan": float(res["best_makespan"]),
            "min_makespan": float(res.get("min_makespan", res["best_makespan"])),
            "feasible": bool(res.get("feasible", False)),
            "total_violations": int(res.get("total_violations", 0)),
            "pareto_size": int(len(pf)),
            "runtime": float(res["runtime"]),
            "total_evals": int(res.get("total_evals", 0)),
            "milp_calls": int(res.get("milp_calls", 0)),
            "milp_cost_saved": float(res.get("milp_cost_saved", 0.0)),
            "pareto_front": pf,
        })
    return rows


def _run_milp_job(args: Tuple[str, int, float]) -> Dict:
    """Run exact HiGHS FullMILP on one (scale, variant) instance."""
    _set_single_thread_env()
    scale, variant, tlim = args
    gen = ScaledDataGenerator(seed=42)
    inst = gen.generate_instance(scale, variant)
    res = FullMILP(time_limit=tlim, seed=42).run(inst)
    bd = res.get("breakdown", {})
    bc = float(res["best_cost"]) if math.isfinite(res["best_cost"]) else None
    tr = float(bd.get("transfers", 0.0)) if bc is not None else None
    return {
        "scale": scale,
        "num_scenes": inst.num_scenes,
        "variant": variant,
        "time_limit": tlim,
        "status": str(res.get("solver_status", "unknown")),
        "best_cost": bc,
        "best_base_cost": float(res["best_base_cost"]) if math.isfinite(res["best_base_cost"]) else None,
        "linear_cost": (bc - tr) if (bc is not None and tr is not None) else None,
        "transfer_cost": tr,
        "best_makespan": float(res["best_makespan"]),
        "feasible": bool(res["feasible"]),
        "total_violations": int(res["total_violations"]),
        "runtime": float(res["runtime"]),
    }


# ---------------------------------------------------------------------------
# Pareto Metrics (Shared Reference Front & Point per Instance)
# ---------------------------------------------------------------------------
def _extract_nondominated(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not points:
        return []
    pts = sorted(set(points), key=lambda p: (p[0], p[1]))
    nd = []
    min_y = float("inf")
    for x, y in pts:
        if y < min_y - 1e-9:
            nd.append((x, y))
            min_y = y
    return nd


def attach_pareto_metrics(records: List[Dict], group_keys=("scale", "variant")) -> None:
    """
    Compute exact normalized 2D Hypervolume and min-max normalized IGD per record
    using the pooled true non-dominated reference front P* and nadir-scaled
    reference point r = (1.15*max_C + 100, 1.15*max_M + 1) for each instance.
    """
    buckets: Dict[Tuple, List[Dict]] = {}
    for rec in records:
        key = tuple(rec[k] for k in group_keys)
        buckets.setdefault(key, []).append(rec)

    for key, recs in buckets.items():
        all_pts = []
        for r in recs:
            all_pts.extend(r["pareto_front"])
        ref_front = _extract_nondominated(all_pts)
        max_c = max(p[0] for p in all_pts)
        max_m = max(p[1] for p in all_pts)
        ref_pt = (max_c * 1.15 + 100.0, max_m * 1.15 + 1.0)
        denom = ref_pt[0] * ref_pt[1]

        for r in recs:
            sols = [Solution([], pt) for pt in r["pareto_front"]]
            hv_raw = compute_hypervolume(sols, ref_pt)
            r["hv_raw"] = float(hv_raw)
            r["hv_norm"] = float(hv_raw / denom) if denom > 0 else 0.0
            r["igd"] = float(compute_igd(sols, ref_front, normalize=True))


# ---------------------------------------------------------------------------
# Non-Parametric Statistical Analysis (Friedman + Wilcoxon + Holm + A12)
# ---------------------------------------------------------------------------
def vargha_delaney_a12(x: np.ndarray, y: np.ndarray, higher_is_better: bool = True) -> float:
    """
    Non-parametric stochastic superiority probability A12 in [0, 1].
    A12 > 0.5 means x outperforms y (0.56 small, 0.64 medium, 0.71 large).
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.5
    wins = 0.0
    ties = 0.0
    for xi in x:
        if higher_is_better:
            wins += float(np.sum(xi > y + 1e-12))
            ties += float(np.sum(np.abs(xi - y) <= 1e-12))
        else:
            wins += float(np.sum(xi < y - 1e-12))
            ties += float(np.sum(np.abs(xi - y) <= 1e-12))
    return float((wins + 0.5 * ties) / (nx * ny))


def cohens_d_paired(x: np.ndarray, y: np.ndarray, higher_is_better: bool = True) -> float:
    diff = (x - y) if higher_is_better else (y - x)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(v) for v in adj]


def compute_stat_block(
    df: pd.DataFrame,
    group_col: str,
    ref_name: str,
    comp_names: List[str],
    metric: str,
    higher_is_better: bool,
) -> Dict:
    """Run Friedman + paired Wilcoxon signed-rank + Holm + A12 + Cohen's d."""
    piv = df.pivot_table(
        index=["scale", "variant", "seed"],
        columns=group_col,
        values=metric,
        aggfunc="mean",
    ).dropna()

    all_cols = [ref_name] + [c for c in comp_names if c != ref_name and c in piv.columns]
    mat = piv[all_cols].to_numpy()
    n_blocks = mat.shape[0]

    # Friedman test & average ranks (rank 1 = best)
    if higher_is_better:
        ranks = np.array([stats.rankdata(-row) for row in mat])
    else:
        ranks = np.array([stats.rankdata(row) for row in mat])
    avg_ranks = {col: float(np.mean(ranks[:, i])) for i, col in enumerate(all_cols)}

    try:
        f_stat, f_p = stats.friedmanchisquare(*[mat[:, i] for i in range(len(all_cols))])
    except Exception:
        f_stat, f_p = 0.0, 1.0

    # Pairwise Wilcoxon vs ref_name
    ref_vals = piv[ref_name].to_numpy()
    raw_ps = []
    pair_rows = []
    for comp in all_cols[1:]:
        comp_vals = piv[comp].to_numpy()
        diff = ref_vals - comp_vals
        if np.all(np.abs(diff) < 1e-12):
            w_stat, p_val = 0.0, 1.0
        else:
            try:
                w_stat, p_val = stats.wilcoxon(ref_vals, comp_vals, zero_method="wilcox")
            except Exception:
                w_stat, p_val = 0.0, 1.0
        a12 = vargha_delaney_a12(ref_vals, comp_vals, higher_is_better=higher_is_better)
        d_val = cohens_d_paired(ref_vals, comp_vals, higher_is_better=higher_is_better)
        if higher_is_better:
            wins = int(np.sum(ref_vals > comp_vals + 1e-9))
            losses = int(np.sum(comp_vals > ref_vals + 1e-9))
        else:
            wins = int(np.sum(ref_vals < comp_vals - 1e-9))
            losses = int(np.sum(comp_vals < ref_vals - 1e-9))
        ties = int(n_blocks - wins - losses)
        raw_ps.append(float(p_val))
        pair_rows.append({
            "competitor": comp,
            "ref_mean": float(np.mean(ref_vals)),
            "comp_mean": float(np.mean(comp_vals)),
            "wilcoxon_stat": float(w_stat),
            "p_raw": float(p_val),
            "a12": float(a12),
            "cohens_d": float(d_val),
            "wins": wins,
            "ties": ties,
            "losses": losses,
        })

    adj_ps = holm_bonferroni(raw_ps)
    for row, ap in zip(pair_rows, adj_ps):
        row["p_holm"] = float(ap)
        row["significant_05"] = bool(ap < 0.05)

    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "n_paired_runs": int(n_blocks),
        "friedman_chi2": float(f_stat),
        "friedman_p": float(f_p),
        "avg_ranks": avg_ranks,
        "pairwise_vs_ref": pair_rows,
    }


def main():
    t_all = time.perf_counter()
    out_dir = Path("experiments") / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 8

    print("=" * 82, flush=True)
    print("OPTION C BENCHMARK SUITE — BDM-AOS v2.4 (N=30/SCALE) vs 6 ARCHITECTURES + ABLATION + MILP", flush=True)
    print(f"Scales: {SCALES} | Variants: {VARIANTS} | Main Seeds: {SEEDS} | Abl Seeds: {ABLATION_SEEDS} | Workers: {workers}", flush=True)
    print(f"Equal Wall-Clock Time Budgets (s): {TIME_BUDGETS}", flush=True)
    print("=" * 82, flush=True)

    # ------------------------------------------------------------------
    # 1. Main Architecture Comparison (90 paired jobs x 6 algos = 540 runs)
    # ------------------------------------------------------------------
    main_jobs = [(sc, v, s) for sc in SCALES for v in VARIANTS for s in SEEDS]
    main_records: List[Dict] = []
    t0 = time.perf_counter()
    print(f"\n[Phase 1/3] Running Main Comparison ({len(main_jobs)} jobs x 6 algos = {len(main_jobs)*6} runs)...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_main_job, job) for job in main_jobs]
        for fut in as_completed(futs):
            main_records.extend(fut.result())
            done += 1
            if done % 15 == 0 or done == len(main_jobs):
                print(f"  Main progress: {done}/{len(main_jobs)} jobs ({time.perf_counter() - t0:.1f}s)", flush=True)

    attach_pareto_metrics(main_records, group_keys=("scale", "variant"))
    print(f"  Phase 1 complete in {time.perf_counter() - t0:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # 2. Exact HiGHS FullMILP Benchmark (S10, S15, S25 x 5 + S50 x 3)
    # ------------------------------------------------------------------
    milp_jobs = (
        [(sc, v, 25.0) for sc in ["S10", "S15", "S25", "S50"] for v in VARIANTS]
    )
    milp_records: List[Dict] = []
    t1 = time.perf_counter()
    print(f"\n[Phase 2/3] Running Exact HiGHS FullMILP ({len(milp_jobs)} instances, 25s cap)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_milp_job, job) for job in milp_jobs]
        for fut in as_completed(futs):
            milp_records.append(fut.result())
    print(f"  Phase 2 complete in {time.perf_counter() - t1:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # 3. 7-Variant Component Ablation Study (90 jobs x 6 ablated + Full)
    # ------------------------------------------------------------------
    abl_jobs = [(sc, v, s) for sc in ABLATION_SCALES for v in VARIANTS for s in ABLATION_SEEDS]
    abl_records: List[Dict] = []
    # Include Full_BDM_AOS directly from main_records (exact same runs!)
    for r in main_records:
        if r["algorithm"] == "BDM_AOS" and r["scale"] in ABLATION_SCALES and r["seed"] in ABLATION_SEEDS:
            abl_records.append({
                "scale": r["scale"],
                "num_scenes": r["num_scenes"],
                "variant": r["variant"],
                "seed": r["seed"],
                "time_budget": r["time_budget"],
                "variant_name": "Full_BDM_AOS",
                "best_cost": r["best_cost"],
                "best_base_cost": r["best_base_cost"],
                "best_makespan": r["best_makespan"],
                "min_makespan": r["min_makespan"],
                "feasible": r["feasible"],
                "total_violations": r["total_violations"],
                "pareto_size": r["pareto_size"],
                "runtime": r["runtime"],
                "total_evals": r["total_evals"],
                "milp_calls": r["milp_calls"],
                "milp_cost_saved": r["milp_cost_saved"],
                "pareto_front": r["pareto_front"],
            })

    t2 = time.perf_counter()
    print(f"\n[Phase 3/3] Running Ablation Study ({len(abl_jobs)} jobs x 6 variants = {len(abl_jobs)*6} runs)...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_ablation_job, job) for job in abl_jobs]
        for fut in as_completed(futs):
            abl_records.extend(fut.result())
            done += 1
            if done % 15 == 0 or done == len(abl_jobs):
                print(f"  Ablation progress: {done}/{len(abl_jobs)} jobs ({time.perf_counter() - t2:.1f}s)", flush=True)

    attach_pareto_metrics(abl_records, group_keys=("scale", "variant"))
    print(f"  Phase 3 complete in {time.perf_counter() - t2:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Save Raw CSVs & Pareto / AOS JSONs
    # ------------------------------------------------------------------
    # Save representative Pareto fronts (variant=0, seed=0) & pooled best per scale
    pareto_dump = {}
    for sc in SCALES:
        pareto_dump[sc] = {}
        for algo in MAIN_ALGORITHMS:
            sub = [r for r in main_records if r["scale"] == sc and r["variant"] == 0 and r["algorithm"] == algo]
            # Pooled nondominated front over seeds on variant 0
            pts = []
            for r in sub:
                pts.extend(r["pareto_front"])
            pareto_dump[sc][algo] = _extract_nondominated(pts)

    with open(out_dir / "pareto_fronts.json", "w") as f:
        json.dump(pareto_dump, f, indent=2)

    # Aggregate AOS operator statistics per scale
    aos_agg = {}
    for sc in SCALES:
        sub = [r for r in main_records if r["scale"] == sc and r["algorithm"] == "BDM_AOS"]
        pair_cnt, pair_rew = {}, {}
        cx_cnt, mut_cnt, cx_rew, mut_rew = {}, {}, {}, {}
        for r in sub:
            st = r.get("aos_stats", {})
            for k, v in st.items():
                if "+" in k and isinstance(v, dict):
                    c = int(v.get("count", 0))
                    tr = float(v.get("total_reward", 0.0))
                    pair_cnt[k] = pair_cnt.get(k, 0) + c
                    pair_rew[k] = pair_rew.get(k, 0.0) + tr
                    cx_name, mut_name = k.split("+", 1)
                    cx_cnt[cx_name] = cx_cnt.get(cx_name, 0) + c
                    mut_cnt[mut_name] = mut_cnt.get(mut_name, 0) + c
                    cx_rew[cx_name] = cx_rew.get(cx_name, 0.0) + tr
                    mut_rew[mut_name] = mut_rew.get(mut_name, 0.0) + tr
        aos_agg[sc] = {
            "pair_counts": pair_cnt,
            "pair_avg_reward": {k: (pair_rew[k] / pair_cnt[k] if pair_cnt[k] > 0 else 0.0) for k in pair_cnt},
            "crossover_counts": cx_cnt,
            "crossover_avg_reward": {k: (cx_rew[k] / cx_cnt[k] if cx_cnt[k] > 0 else 0.0) for k in cx_cnt},
            "mutation_counts": mut_cnt,
            "mutation_avg_reward": {k: (mut_rew[k] / mut_cnt[k] if mut_cnt[k] > 0 else 0.0) for k in mut_cnt},
        }

    with open(out_dir / "aos_operator_stats.json", "w") as f:
        json.dump(aos_agg, f, indent=2)

    main_df = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("pareto_front", "aos_stats")}
        for r in main_records
    ])
    abl_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != "pareto_front"}
        for r in abl_records
    ])
    milp_df = pd.DataFrame(milp_records).sort_values(["num_scenes", "variant"])

    main_df.to_csv(out_dir / "main_runs.csv", index=False)
    abl_df.to_csv(out_dir / "ablation_runs.csv", index=False)
    milp_df.to_csv(out_dir / "milp_exact_runs.csv", index=False)

    # ------------------------------------------------------------------
    # Compute Summary Tables & Statistical Tests
    # ------------------------------------------------------------------
    summary = {
        "config": {
            "scales": SCALES,
            "variants": VARIANTS,
            "seeds": SEEDS,
            "ablation_seeds": ABLATION_SEEDS,
            "time_budgets": TIME_BUDGETS,
            "total_wall_clock_sec": round(time.perf_counter() - t_all, 1),
        },
        "main_by_scale": {},
        "main_stats": {
            "hv_norm": compute_stat_block(main_df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "hv_norm", True),
            "igd": compute_stat_block(main_df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "igd", False),
            "best_cost": compute_stat_block(main_df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "best_cost", False),
            "min_makespan": compute_stat_block(main_df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "min_makespan", False),
        },
        "large_scale_stats": {
            "hv_norm": compute_stat_block(
                main_df[main_df["scale"].isin(["S50", "S75", "S100", "S150"])],
                "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "hv_norm", True,
            ),
            "igd": compute_stat_block(
                main_df[main_df["scale"].isin(["S50", "S75", "S100", "S150"])],
                "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "igd", False,
            ),
            "best_cost": compute_stat_block(
                main_df[main_df["scale"].isin(["S50", "S75", "S100", "S150"])],
                "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "best_cost", False,
            ),
            "min_makespan": compute_stat_block(
                main_df[main_df["scale"].isin(["S50", "S75", "S100", "S150"])],
                "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "min_makespan", False,
            ),
        },
        "ablation_by_scale": {},
        "ablation_stats": {
            "hv_norm": compute_stat_block(abl_df, "variant_name", "Full_BDM_AOS", ABLATION_VARIANTS, "hv_norm", True),
            "igd": compute_stat_block(abl_df, "variant_name", "Full_BDM_AOS", ABLATION_VARIANTS, "igd", False),
            "best_cost": compute_stat_block(abl_df, "variant_name", "Full_BDM_AOS", ABLATION_VARIANTS, "best_cost", False),
        },
        "milp_optimality_gaps": {},
        "aos_operator_stats": aos_agg,
    }

    for sc in SCALES:
        summary["main_by_scale"][sc] = {}
        sub_sc = main_df[main_df["scale"] == sc]
        for algo in MAIN_ALGORITHMS:
            sub = sub_sc[sub_sc["algorithm"] == algo]
            summary["main_by_scale"][sc][algo] = {
                "cost_mean": float(sub["best_cost"].mean()),
                "cost_std": float(sub["best_cost"].std()),
                "span_mean": float(sub["min_makespan"].mean()),
                "span_std": float(sub["min_makespan"].std()),
                "hv_mean": float(sub["hv_norm"].mean()),
                "hv_std": float(sub["hv_norm"].std()),
                "igd_mean": float(sub["igd"].mean()),
                "igd_std": float(sub["igd"].std()),
                "pf_size_mean": float(sub["pareto_size"].mean()),
                "feas_pct": float(100.0 * sub["feasible"].mean()),
                "viol_mean": float(sub["total_violations"].mean()),
                "runtime_mean": float(sub["runtime"].mean()),
                "evals_mean": float(sub["total_evals"].mean()),
                "evals_std": float(sub["total_evals"].std()),
                "milp_calls_mean": float(sub["milp_calls"].mean()),
                "milp_saved_mean": float(sub["milp_cost_saved"].mean()),
                "holding_mean": float(sub["holding_cost"].mean()),
                "transfer_mean": float(sub["transfer_cost"].mean()),
                "wages_mean": float(sub["actor_wages"].mean()),
            }

    for sc in ABLATION_SCALES:
        summary["ablation_by_scale"][sc] = {}
        sub_sc = abl_df[abl_df["scale"] == sc]
        for vname in ABLATION_VARIANTS:
            sub = sub_sc[sub_sc["variant_name"] == vname]
            summary["ablation_by_scale"][sc][vname] = {
                "cost_mean": float(sub["best_cost"].mean()),
                "cost_std": float(sub["best_cost"].std()),
                "span_mean": float(sub["min_makespan"].mean()),
                "hv_mean": float(sub["hv_norm"].mean()),
                "hv_std": float(sub["hv_norm"].std()),
                "igd_mean": float(sub["igd"].mean()),
                "feas_pct": float(100.0 * sub["feasible"].mean()),
                "viol_mean": float(sub["total_violations"].mean()),
            }

    # Exact optimality gaps vs FullMILP on S10, S15, S25, S50
    for sc in ["S10", "S15", "S25", "S50"]:
        m_sub = milp_df[milp_df["scale"] == sc]
        opt_cnt = int((m_sub["status"] == "optimal").sum())
        feas_cnt = int(m_sub["feasible"].sum())
        milp_map = {
            int(row["variant"]): (float(row["best_cost"]), float(row["linear_cost"]))
            for _, row in m_sub.iterrows()
            if row["feasible"] and pd.notna(row["best_cost"]) and row["best_cost"] > 0
        }
        algo_gaps = {}
        for algo in MAIN_ALGORITHMS:
            tot_gaps = []
            lin_gaps = []
            for v, (m_cost, m_lin) in milp_map.items():
                a_sub = main_df[(main_df["scale"] == sc) & (main_df["variant"] == v) & (main_df["algorithm"] == algo)]
                if len(a_sub) > 0:
                    tot_gaps.append(100.0 * (float(a_sub["best_cost"].mean()) - m_cost) / m_cost)
                    if m_lin > 0:
                        lin_gaps.append(100.0 * (float(a_sub["linear_cost"].mean()) - m_lin) / m_lin)
            algo_gaps[algo] = {
                "gap_pct_mean": float(np.mean(tot_gaps)) if tot_gaps else None,
                "gap_pct_std": float(np.std(tot_gaps)) if tot_gaps else None,
                "lin_gap_pct_mean": float(np.mean(lin_gaps)) if lin_gaps else None,
                "lin_gap_pct_std": float(np.std(lin_gaps)) if lin_gaps else None,
            }
        summary["milp_optimality_gaps"][sc] = {
            "n_instances": int(len(m_sub)),
            "n_optimal": opt_cnt,
            "n_feasible": feas_cnt,
            "milp_mean_cost": float(m_sub[m_sub["feasible"]]["best_cost"].mean()) if feas_cnt > 0 else None,
            "milp_mean_linear_cost": float(m_sub[m_sub["feasible"]]["linear_cost"].mean()) if feas_cnt > 0 else None,
            "milp_mean_transfer_cost": float(m_sub[m_sub["feasible"]]["transfer_cost"].mean()) if feas_cnt > 0 else None,
            "milp_mean_time": float(m_sub["runtime"].mean()),
            "algo_gaps": algo_gaps,
        }

    with open(out_dir / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Pretty-Print Key Tables to Console
    # ------------------------------------------------------------------
    print("\n" + "=" * 82)
    print("MAIN COMPARISON SUMMARY (Mean across 5 instances x 3 seeds = 15 runs/scale)")
    print("=" * 82)
    for sc in SCALES:
        print(f"\n--- {sc} (budget={TIME_BUDGETS[sc]}s) ---")
        print(f"  {'Algorithm':14s} | {'Cost':>10s} | {'Span':>5s} | {'HV':>6s} | {'IGD':>5s} | {'|PF|':>4s} | {'Feas%':>5s} | {'MILP_sav':>8s}")
        for algo in MAIN_ALGORITHMS:
            d = summary["main_by_scale"][sc][algo]
            print(f"  {algo:14s} | {d['cost_mean']:10.1f} | {d['span_mean']:5.1f} | "
                  f"{d['hv_mean']:6.4f} | {d['igd_mean']:5.3f} | {d['pf_size_mean']:4.1f} | "
                  f"{d['feas_pct']:5.1f} | {d['milp_saved_mean']:8.0f}")

    print("\n" + "=" * 82)
    print("EXACT HiGHS FullMILP OPTIMALITY GAPS (25s cap)")
    print("=" * 82)
    for sc in ["S10", "S15", "S25", "S50"]:
        mg = summary["milp_optimality_gaps"][sc]
        mc = f"{mg['milp_mean_cost']:.1f}" if mg["milp_mean_cost"] is not None else "N/A"
        bdm_g = mg["algo_gaps"]["BDM_AOS"]["gap_pct_mean"]
        fns_g = mg["algo_gaps"]["FlatNSGA2"]["gap_pct_mean"]
        ga_g = mg["algo_gaps"]["StandaloneGA"]["gap_pct_mean"]
        print(f"  {sc}: opt={mg['n_optimal']}/{mg['n_instances']}, feas={mg['n_feasible']}/{mg['n_instances']}, "
              f"MILP_cost={mc}, MILP_t={mg['milp_mean_time']:.2f}s | "
              f"Gap%: BDM={bdm_g if bdm_g is not None else -1:.2f}%, "
              f"FlatNSGA2={fns_g if fns_g is not None else -1:.2f}%, "
              f"GA={ga_g if ga_g is not None else -1:.2f}%")

    print("\n" + "=" * 82)
    print("FRIEDMAN & HOLM-WILCOXON TESTS (90 paired runs across S10-S100)")
    print("=" * 82)
    for m_key in ["hv_norm", "igd", "best_cost", "min_makespan"]:
        sb = summary["main_stats"][m_key]
        print(f"\nMetric: {m_key} | Friedman chi2={sb['friedman_chi2']:.2f}, p={sb['friedman_p']:.3e}")
        print("  Avg Ranks:", {k: round(v, 2) for k, v in sb["avg_ranks"].items()})
        for pr in sb["pairwise_vs_ref"]:
            sig = "*" if pr["significant_05"] else " "
            print(f"    vs {pr['competitor']:14s}: p_holm={pr['p_holm']:.3e}{sig} | A12={pr['a12']:.3f} | "
                  f"W/T/L={pr['wins']}/{pr['ties']}/{pr['losses']}")

    print("\n" + "=" * 82)
    print("ABLATION SUMMARY (Mean across S15-S100: 75 paired runs)")
    print("=" * 82)
    for m_key in ["hv_norm", "igd", "best_cost"]:
        sb = summary["ablation_stats"][m_key]
        print(f"\nAblation {m_key} | Friedman chi2={sb['friedman_chi2']:.2f}, p={sb['friedman_p']:.3e}")
        print("  Avg Ranks:", {k: round(v, 2) for k, v in sb["avg_ranks"].items()})
        for pr in sb["pairwise_vs_ref"]:
            sig = "*" if pr["significant_05"] else " "
            print(f"    vs {pr['competitor']:14s}: ref={pr['ref_mean']:.4f} vs comp={pr['comp_mean']:.4f} | "
                  f"p_holm={pr['p_holm']:.3e}{sig} | A12={pr['a12']:.3f} | W/T/L={pr['wins']}/{pr['ties']}/{pr['losses']}")

    print(f"\nAll results saved to {out_dir.resolve()} in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
