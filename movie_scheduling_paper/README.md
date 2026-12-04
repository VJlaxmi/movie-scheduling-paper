# BDM-AOS: Bi-Level Decomposition Matheuristic with Adaptive Operator Selection for Movie Scene Scheduling

A three-stage multilevel matheuristic for the bi-objective **Movie Scene Scheduling Problem (MSSP)** under a **19-constraint-family**, three-tier geographic hierarchy (`city -> town -> location`).

## Architecture Overview (BDM-AOS v2.4)

1. **Temporal-Aware Scene Interaction Graph (T-SIG)** (`bdm_aos/scene_graph.py`) — captures cast sharing, location compatibility, hierarchical transfer proximity, feasible time-window overlap, mandatory C16 co-scheduling cliques, and C17 separation attenuation; Louvain community detection partitions scenes into shooting blocks.
2. **Stage 1 → Stage 2 Multilevel Uncoarsening + Deb's Constrained Dominance** (`bdm_aos/matheuristic.py`, `bdm_aos/nsga2.py`) — warm-starts NSGA-II in compressed $K$-block space ($\tau_{\text{unc}}=18\%$ of evolutionary budget), then uncoarsens elites into full $n$-scene permutations while strictly protecting zero-violation Pareto archives via Deb's constrained dominance.
3. **$\lambda$-Weighted Cost-Aware Multi-Objective Decoder** (`bdm_aos/matheuristic.py`, `bdm_aos/evaluator.py`) — uses $O(\log T)$ binary-indexed active-day lookups to trade off marginal actor wages, holding-fee recovery, hierarchical transfer costs, deadline penalties, criticality, and makespan compression while enforcing C1–C19.
4. **Compact 27-State Q-Learning AOS + Domain Operators** (`bdm_aos/q_learning_aos.py`, `bdm_aos/operators.py`) — dynamically selects among 12 `(crossover, mutation)` pairs (`{PMX, OX, LAX} × {Swap, Block-Swap, ACM, Insertion}`) using Hypervolume improvement rewards.
5. **Exact Transfer-Delta Direct Schedule-Level VNS + Stage 3 HiGHS Displacement Repair & Fix-and-Optimize LNS** (`bdm_aos/matheuristic.py`, `bdm_aos/milp_highs.py`) — evaluates exact both-sided neighbor-day transfer deltas in $O(1)$ amortized time during Direct VNS, followed by two-phase **Isolation-Guided Displacement MILP Repair** (achieving 100.0% feasibility through S100 and 76.7–93.3% on S150 vs. 16.7–46.7% for baselines) and exact HiGHS Fix-and-Optimize LNS exploiting continuous-implied integrality reductions ($\approx 70\%$ fewer integer variables).

## Project Structure

```
├── bdm_aos/
│   ├── data_generator.py           # Verified-feasible multi-instance generator (S10–S150, C1–C19)
│   ├── real_world_benchmark.py     # Dual-mode 8-film real-world benchmark (976 runs: pure + lifted)
│   ├── run_extended_budget.py      # 2x extended wall-clock budget check (180 runs: S100@10s, S150@15s)
│   ├── evaluator.py                # Canonical C1–C19 evaluator (O(log T) bisect transfers)
│   ├── scene_graph.py              # Temporal-Aware SIG (T-SIG) + Louvain decomposition
│   ├── matheuristic.py             # 3-stage BDM-AOS + Cost-Aware Decoder + Transfer-Delta VNS
│   ├── milp_highs.py               # Exact HiGHS FullMILP, 2-Phase Displacement Repair & LNS
│   ├── nsga2.py                    # Deb's Constrained-Dominance NSGA-II & crowding distance
│   ├── operators.py                # PMX, OX, LAX, Swap, Block-Swap, ACM, Insertion
│   ├── q_learning_aos.py           # Compact 27-state Q-learning AOS controller
│   ├── baselines.py                # FlatNSGA2, ILSVNS, TabuSearch, GA, PSO, FullMILP
│   ├── run_option_c_benchmark.py   # 1,820-run S10–S150 main (N=30/scale) + FullMILP + ablation runner
│   ├── run_sensitivity.py          # 360-run hyperparameter sensitivity sweep (S50 & S100)
│   └── generate_figures_v2.py      # 300-DPI publication figures (fig1–fig6)
├── experiments/
│   ├── results_v2/                 # All 3,336 raw CSV/JSON records + stats
│   └── figures/                    # Publication figures (PDF + PNG)
├── latex/                          # Full NeurIPS-format manuscript (main.pdf)
├── latex_short/                    # Compact conference manuscript (main.pdf)
└── requirements.txt
```

## Reproducing All 3,336 Experiments & Figures

```bash
# Install dependencies (Python >= 3.10)
pip install -r requirements.txt

# 1) Main S10–S150 (N=30/scale) + Exact HiGHS FullMILP + 7-variant ablation (1,820 runs)
python -m bdm_aos.run_option_c_benchmark

# 2) Dual-mode authentic 8-film real-world benchmark (976 runs: 100% pure unlifted + lifted C1–C19)
python -m bdm_aos.real_world_benchmark

# 3) 2x extended wall-clock budget check on S100 (10s) & S150 (15s) (180 runs)
python -m bdm_aos.run_extended_budget

# 4) Empirical hyperparameter sensitivity study (360 runs on S50 & S100)
python -m bdm_aos.run_sensitivity

# 5) Regenerate all 6 publication figures (synced to experiments/, latex/, latex_short/)
python -m bdm_aos.generate_figures_v2
```

## Verified Equal-Wall-Clock Results (`experiments/results_v2/`)

Across **3,336 controlled runs** (Intel Core i9-13900K, 64 GB RAM, 8 single-threaded workers: 1,260 main synthetic S10–S150 at $N=30$/scale + 20 exact HiGHS FullMILP + 540 ablation + 976 dual-mode authentic real-world 8-film + 180 $2\times$ extended budget + 360 sensitivity):

| Scale (Budget) | BDM-AOS HV / Cost / Feas / Evals | Flat-NSGA-II HV / Cost / Feas / Evals | Best Single-Obj HV / Cost / Feas | FullMILP $\Delta_{\text{lin}}$ / $\Delta_{\text{tot}}$ |
|---|---|---|---|---|
| **S10** (0.6s) | 0.1688 / **$13.9k** / **100%** / **480** | **0.2011** / $14.0k / 100% / 706 | 0.1250 / **$13.9k** / 100% (ILS) | **+2.34%** / **-10.87%** |
| **S15** (1.0s) | **0.0880** / $24.5k / **100%** / **567** | 0.0842 / $24.7k / 100% / 756 | 0.0593 / **$24.4k** / 100% (Tabu/ILS) | **+3.10%** / **-10.96%** |
| **S25** (1.5s) | **0.1911** / **$71.0k** / **100%** / **391** | 0.1762 / $72.8k / 100% / 472 | 0.1090 / $73.0k / 100% (GA/ILS) | **+2.79%** / **-33.85%** |
| **S50** (2.5s) | **0.1390** / **$204.1k** / **100%** / **193** | 0.1300 / $212.2k / 90% / 247 | 0.0766 / $207.7k / 83% (GA) | **+0.84%** / **-26.22%** |
| **S75** (3.5s) | **0.1288** / **$387.1k** / **100%** / **126** | 0.1240 / $404.7k / 100% / 164 | 0.0688 / $399.7k / 87% (ILS/GA) | — (intractable) |
| **S100** (5.0s) | **0.1056** / **$677.7k** / **100%** / **119** | 0.0948 / $710.1k / 73% / 157 | 0.0621 / $699.8k / 57% (GA/ILS) | — (intractable) |
| **S150** (7.5s) | **0.0911** / **$1103.9k** / **77%** / **89** | 0.0849 / $1153.8k / 40% / 126 | 0.0589 / $1140.2k / 37% (Tabu/PSO) | — (intractable) |

- **Nonparametric Statistics ($N=30$/scale, 210 paired runs S10–S150):** BDM-AOS ranks **#1 in HV** ($\chi^2 = 669.70, p = 1.74 \times 10^{-142}$, $p_{\text{Holm}} = 2.21 \times 10^{-5}$ vs. Flat-NSGA-II), **#1 in IGD** ($\chi^2 = 544.13, p_{\text{Holm}} = 1.10 \times 10^{-3}$), and **#1 in Best Cost** ($\chi^2 = 159.47, p_{\text{Holm}} \le 4.45 \times 10^{-12}$ vs. all four single-objective specialists; $2.77 \times 10^{-25}$ vs. Flat-NSGA-II) using **17–32% fewer objective evaluations**. On **S50–S150 (120 runs)**, BDM-AOS beats Flat-NSGA-II on HV ($p_{\text{Holm}} = 8.21 \times 10^{-9}$), IGD ($5.47 \times 10^{-9}$), and Cost ($1.42 \times 10^{-18}$).
- **$2\times$ Extended Wall-Clock Budget Check (180 runs, S100@10s & S150@15s):** BDM-AOS retains #1 HV, #1 IGD, and #1 Cost ($p_{\text{Holm}} \le 4.18 \times 10^{-4}$ across all 15 tests), achieving **100.0% / 93.3%** feasibility on S100 / S150 (vs. 20.0–46.7% for baselines on S150) using 23–47% fewer evaluations.
- **Dual-Mode Authentic 8-Film Real-World Suite (976 runs, 10 seeds/film):**
  - *100% Pure Unlifted (zero synthetic C10–C19):* **#1 HV (0.0737)**, **#1 IGD (0.438, $2.3\times$–$4.6\times$ better)**, **#1 Cost ($6,456)**, beating all 5 baselines ($p \le 1.46 \times 10^{-6}$, $\hat{A}_{12} \in [0.67, 0.90]$) and landing within **+0.5%** of 30s exact HiGHS FullMILP on `MobStory` ($6,407 vs. $6,374; **-23.1%** vs. Flat-NSGA-II $8,329).
  - *Full 19-Constraint Lifted:* 100.0% feasibility, **#1 IGD (0.369)**, lower cost vs. Flat-NSGA-II ($p = 2.65 \times 10^{-5}$), 80/80 HV wins vs. single-objective baselines ($p = 7.85 \times 10^{-15}$), and **-40.5%** total cost vs. FullMILP (**-42.2%** on `MobStory`).
- **7-Variant Ablation (630 paired records, S15–S150):** Full BDM-AOS achieves highest aggregate HV (0.1134); removing Cost-Aware Decoding drops HV by **39.8%** ($p_{\text{Holm}} = 1.28 \times 10^{-15}$, S150 feasibility 20%), removing Direct VNS drops HV by **11.0%** (+$47.8k S150 cost, $p_{\text{Holm}} = 4.49 \times 10^{-9}$), and removing Stage 3 HiGHS MILP significantly degrades Cost ($p_{\text{Holm}} = 0.038$) and drops S150 feasibility to 60.0%.
- **Hyperparameter Sensitivity (360 runs on S50 & S100):** **100.0% feasibility** across all 12 configurations; HV rises monotonically with $\rho_{\text{MILP}}$, peaks cleanly at $\tau_{\text{unc}} = 0.18$, and stays flat across $f_{\text{VNS}} \in \{1, 3, 6\}$.

## Citation

```bibtex
@article{lendale2025bdmaos,
  title={A Bi-Level Decomposition Matheuristic with Adaptive Operator Selection for the Multi-Objective Movie Scene Scheduling Problem},
  author={Lendale, Vijaylaxmi and Sailesh},
  year={2025}
}
```

## License

This project is for academic research purposes.
