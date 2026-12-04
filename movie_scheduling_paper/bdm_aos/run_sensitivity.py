"""
Empirical Hyperparameter Sensitivity Analysis for BDM-AOS v2.4.

Sweeps the three core matheuristic control parameters on S50 and S100 (5 variants x 3 seeds = 15 runs/setting):
  1. MILP wall-clock budget share:     rho_milp       in {0.00, 0.08, 0.15, 0.25}
  2. Stage-1 T-SIG uncoarsen fraction: tau_uncoarsen  in {0.00, 0.10, 0.18, 0.35}
  3. Direct Schedule VNS cadence:      f_vns          in {1, 3, 6, 999 (off)}

Saves:
  - experiments/results_v2/sensitivity_runs.csv
  - experiments/results_v2/sensitivity_summary.json
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .data_generator import ScaledDataGenerator
from .matheuristic import BDM_AOS
from .nsga2 import Solution, compute_hypervolume


SWEEP_CONFIGS = [
    # (param_group, label, kwargs)
    ("milp_frac",      "rho=0.00", {"milp_frac": 0.00, "use_milp_polish": False}),
    ("milp_frac",      "rho=0.08", {"milp_frac": 0.08, "use_milp_polish": True}),
    ("milp_frac",      "rho=0.15*", {"milp_frac": 0.15, "use_milp_polish": True}),
    ("milp_frac",      "rho=0.25", {"milp_frac": 0.25, "use_milp_polish": True}),

    ("uncoarsen_frac", "tau=0.00", {"uncoarsen_frac": 0.00, "flat_mode": True}),
    ("uncoarsen_frac", "tau=0.10", {"uncoarsen_frac": 0.10}),
    ("uncoarsen_frac", "tau=0.18*", {"uncoarsen_frac": 0.18}),
    ("uncoarsen_frac", "tau=0.35", {"uncoarsen_frac": 0.35}),

    ("vns_interval",   "f_vns=1",   {"vns_interval": 1, "use_vns": True}),
    ("vns_interval",   "f_vns=3*",  {"vns_interval": 3, "use_vns": True}),
    ("vns_interval",   "f_vns=6",   {"vns_interval": 6, "use_vns": True}),
    ("vns_interval",   "f_vns=off", {"vns_interval": 999, "use_vns": False}),
]

SENS_SCALES = [("S50", 2.5), ("S100", 5.0)]
SENS_VARIANTS = [0, 1, 2, 3, 4]
SENS_SEEDS = [0, 1, 2]


def _run_sens_job(args: Tuple[str, float, int, int]) -> List[Dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    scale, tb, variant, seed = args
    gen = ScaledDataGenerator(seed=42)
    inst = gen.generate_instance(scale, variant)
    rows = []
    for pgroup, label, kw in SWEEP_CONFIGS:
        res = BDM_AOS(time_budget=tb, seed=seed, **kw).run(inst)
        pf = [(float(c), float(m)) for c, m in res.get("pareto_front", [])]
        if not pf:
            pf = [(float(res["best_cost"]), float(res["best_makespan"]))]
        rows.append({
            "scale": scale,
            "variant": variant,
            "seed": seed,
            "param_group": pgroup,
            "setting": label,
            "best_cost": float(res["best_cost"]),
            "min_makespan": float(res.get("min_makespan", res["best_makespan"])),
            "feasible": bool(res.get("feasible", False)),
            "runtime": float(res["runtime"]),
            "milp_cost_saved": float(res.get("milp_cost_saved", 0.0)),
            "vns_improvements": int(res.get("vns_improvements", 0)),
            "pareto_front": pf,
        })
    return rows


def run_sensitivity_study(out_dir: Path, max_workers: int = 8) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(sc, tb, v, sd) for sc, tb in SENS_SCALES for v in SENS_VARIANTS for sd in SENS_SEEDS]

    records: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_sens_job, j) for j in jobs]
        for fut in as_completed(futs):
            records.extend(fut.result())

    # Shared reference point per (scale, variant)
    buckets: Dict[Tuple[str, int], List[Dict]] = {}
    for r in records:
        buckets.setdefault((r["scale"], r["variant"]), []).append(r)

    for key, recs in buckets.items():
        all_pts = [p for r in recs for p in r["pareto_front"]]
        ref_pt = (max(p[0] for p in all_pts) * 1.15 + 100.0, max(p[1] for p in all_pts) * 1.15 + 1.0)
        denom = ref_pt[0] * ref_pt[1]
        for r in recs:
            sols = [Solution([], p) for p in r["pareto_front"]]
            r["hv_norm"] = compute_hypervolume(sols, ref_pt) / denom if denom > 0 else 0.0

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "pareto_front"} for r in records])
    df.to_csv(out_dir / "sensitivity_runs.csv", index=False)

    summary = {}
    for (pg, setting), grp in df.groupby(["param_group", "setting"], sort=False):
        summary.setdefault(pg, {})[setting] = {
            "hv_mean": float(grp["hv_norm"].mean()),
            "hv_std": float(grp["hv_norm"].std()),
            "cost_mean": float(grp["best_cost"].mean()),
            "min_span_mean": float(grp["min_makespan"].mean()),
            "feasible_rate": float(grp["feasible"].mean()),
            "S50_hv": float(grp[grp["scale"] == "S50"]["hv_norm"].mean()),
            "S100_hv": float(grp[grp["scale"] == "S100"]["hv_norm"].mean()),
            "S50_cost": float(grp[grp["scale"] == "S50"]["best_cost"].mean()),
            "S100_cost": float(grp[grp["scale"] == "S100"]["best_cost"].mean()),
        }

    with open(out_dir / "sensitivity_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Sensitivity study finished in {time.perf_counter() - t0:.1f}s ({len(df)} runs).")
    return summary


if __name__ == "__main__":
    run_sensitivity_study(Path("experiments/results_v2"))
