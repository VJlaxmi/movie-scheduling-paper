"""
2x Extended Wall-Clock Budget Robustness Verification (S100 @ 10.0s, S150 @ 15.0s).
Verifies that BDM-AOS dominance, 100% feasibility, and algorithm rankings are
hardware-independent and do not vanish when every baseline receives double the time budget.
Also records hardware-independent objective evaluation counts (total_evals).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bdm_aos.data_generator import ScaledDataGenerator
from bdm_aos.matheuristic import BDM_AOS
from bdm_aos.baselines import (
    FlatNSGA2,
    ILSVNS,
    TabuSearch,
    StandaloneGA,
    StandalonePSO,
)
from bdm_aos.run_option_c_benchmark import (
    MAIN_ALGORITHMS,
    attach_pareto_metrics,
    compute_stat_block,
)

EXT_SCALES = ["S100", "S150"]
EXT_BUDGETS = {"S100": 10.0, "S150": 15.0}
EXT_VARIANTS = [0, 1, 2, 3, 4]
EXT_SEEDS = [0, 1, 2]  # 5 variants x 3 seeds = 15 paired runs/scale -> 180 total runs


def _run_ext_job(args: Tuple[str, int, int]) -> List[Dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    scale, variant, seed = args
    tb = EXT_BUDGETS[scale]
    inst = ScaledDataGenerator().generate_instance(scale, variant)

    runners = [
        ("BDM_AOS",       lambda: BDM_AOS(time_budget=tb, seed=seed).run(inst)),
        ("FlatNSGA2",     lambda: FlatNSGA2(time_budget=tb, seed=seed).run(inst)),
        ("ILSVNS",        lambda: ILSVNS(time_budget=tb, seed=seed).run(inst)),
        ("TabuSearch",    lambda: TabuSearch(time_budget=tb, seed=seed).run(inst)),
        ("StandaloneGA",  lambda: StandaloneGA(time_budget=tb, seed=seed).run(inst)),
        ("StandalonePSO", lambda: StandalonePSO(time_budget=tb, seed=seed).run(inst)),
    ]

    rows = []
    for algo, fn in runners:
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
            "algorithm": algo,
            "best_cost": float(res["best_cost"]),
            "best_makespan": float(res["best_makespan"]),
            "min_makespan": float(res.get("min_makespan", res["best_makespan"])),
            "feasible": bool(res.get("feasible", False)),
            "total_violations": int(res.get("total_violations", 0)),
            "pareto_size": len(pf),
            "runtime": float(res["runtime"]),
            "total_evals": int(res.get("total_evals", 0)),
            "milp_cost_saved": float(res.get("milp_cost_saved", 0.0)),
            "pareto_front": pf,
        })
    return rows


def main():
    t0 = time.perf_counter()
    out_dir = Path("experiments") / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = 8

    jobs = [(sc, v, s) for sc in EXT_SCALES for v in EXT_VARIANTS for s in EXT_SEEDS]
    print(f"Running 2x Extended Budget Suite ({len(jobs)} jobs x 6 algos = {len(jobs)*6} runs, budgets={EXT_BUDGETS})...", flush=True)

    records: List[Dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_ext_job, j) for j in jobs]
        for fut in as_completed(futs):
            records.extend(fut.result())
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  Extended budget progress: {done}/{len(jobs)} jobs ({time.perf_counter()-t0:.1f}s)", flush=True)

    attach_pareto_metrics(records, group_keys=("scale", "variant"))

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "pareto_front"} for r in records])
    df.to_csv(out_dir / "extended_budget_runs.csv", index=False)

    summary = {
        "config": {
            "scales": EXT_SCALES,
            "budgets": EXT_BUDGETS,
            "variants": EXT_VARIANTS,
            "seeds": EXT_SEEDS,
            "n_runs": len(df),
            "wall_clock_sec": round(time.perf_counter() - t0, 1),
        },
        "by_scale": {},
        "stats": {
            "hv_norm": compute_stat_block(df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "hv_norm", True),
            "igd": compute_stat_block(df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "igd", False),
            "best_cost": compute_stat_block(df, "algorithm", "BDM_AOS", MAIN_ALGORITHMS, "best_cost", False),
        },
    }

    for sc in EXT_SCALES:
        summary["by_scale"][sc] = {}
        sub_sc = df[df["scale"] == sc]
        for algo in MAIN_ALGORITHMS:
            sub = sub_sc[sub_sc["algorithm"] == algo]
            summary["by_scale"][sc][algo] = {
                "cost_mean": float(sub["best_cost"].mean()),
                "cost_std": float(sub["best_cost"].std()),
                "span_mean": float(sub["min_makespan"].mean()),
                "hv_mean": float(sub["hv_norm"].mean()),
                "hv_std": float(sub["hv_norm"].std()),
                "igd_mean": float(sub["igd"].mean()),
                "feas_pct": float(100.0 * sub["feasible"].mean()),
                "viol_mean": float(sub["total_violations"].mean()),
                "runtime_mean": float(sub["runtime"].mean()),
                "evals_mean": float(sub["total_evals"].mean()),
            }

    with open(out_dir / "extended_budget_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"2x Extended Budget Suite complete in {time.perf_counter()-t0:.1f}s ({len(df)} runs).", flush=True)
    for sc in EXT_SCALES:
        print(f"\n--- {sc} (budget={EXT_BUDGETS[sc]}s) ---")
        for algo in MAIN_ALGORITHMS:
            d = summary["by_scale"][sc][algo]
            print(f"  {algo:<14s} HV={d['hv_mean']:.4f}  Cost={d['cost_mean']:8.0f}  Feas={d['feas_pct']:5.1f}%  Time={d['runtime_mean']:.2f}s  Evals={d['evals_mean']:.0f}")


if __name__ == "__main__":
    main()
