"""
Competing Reference Architectures & Baselines for Fair MSSP Benchmarking.

All metaheuristics use the exact same canonical 19-constraint Cost-Aware Decoder
and exact evaluator (`bdm_aos.evaluator`), and support exact equal wall-clock
`time_budget` for apples-to-apples comparison:

  1. StandaloneGA   : Single-objective scene-permutation GA (OX + swap + elitism)
  2. StandalonePSO  : Discrete PSO (following Tekin 2023)
  3. TabuSearch     : Tabu Search with swap+insertion neighborhoods & aspiration
                      (mimicking Liu et al. 2019 TSBM)
  4. ILSVNS         : Iterated Local Search + Variable Neighborhood Search
                      (mimicking Ranjbar & Kazemi 2018; Hoa & Nguyen 2022)
  5. FlatNSGA2      : Flat scene-level multi-objective NSGA-II with (perm, lam)
                      using the identical Bi-Objective Cost-Aware Decoder
  6. FullMILP       : Exact HiGHS MILP solver (scipy.optimize.milp)
"""

import random
import time
from typing import Dict, List, Tuple, Optional

import numpy as np

from .data_generator import MSSPInstance
from .evaluator import decode_schedule, evaluate_schedule
from .milp_highs import solve_full_milp_highs
from .nsga2 import (
    Solution, fast_non_dominated_sort, crowding_distance,
    nsga2_select, binary_tournament,
)
from .operators import ox_crossover, swap_mutation, recombine_lambda


def evaluate_permutation(
    perm: List[int],
    inst: MSSPInstance,
    lam: float = 0.0,
    decoder_mode: str = "cost_aware",
) -> Tuple[float, float, Dict]:
    """Canonical permutation evaluation shared across all baselines."""
    cost, makespan, schedule, _ = decode_schedule(perm, inst, lam=lam, mode=decoder_mode)
    return cost, makespan, schedule


# ===================================================================
#  1. Standalone GA
# ===================================================================

class StandaloneGA:
    """Standard single-objective permutation GA (OX + swap + elitism)."""

    def __init__(
        self,
        population_size: int = 36,
        generations: int = 100,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.20,
        elite_size: int = 4,
        time_budget: Optional[float] = None,
        decoder_mode: str = "cost_aware",
        seed: int = 42,
    ):
        self.pop_size = population_size
        self.generations = generations
        self.cx_rate = crossover_rate
        self.mut_rate = mutation_rate
        self.elite_size = elite_size
        self.time_budget = time_budget
        self.decoder_mode = decoder_mode
        self.seed = seed

    def run(self, inst: MSSPInstance) -> Dict:
        rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        t0 = time.perf_counter()
        deadline = (t0 + self.time_budget) if self.time_budget is not None else None

        scenes = list(inst.scenes)
        n = len(scenes)
        evals = 0

        population = []
        fitness = []
        best_cost = float("inf")
        best_makespan = float(inst.num_days)
        best_schedule = None
        best_ev = None

        for _ in range(self.pop_size):
            if deadline and time.perf_counter() >= deadline and population:
                break
            p = scenes[:]
            rng.shuffle(p)
            c, m, sc, ev = decode_schedule(p, inst, lam=0.0, mode=self.decoder_mode)
            evals += 1
            population.append(p)
            fitness.append(c)
            if c < best_cost:
                best_cost, best_makespan, best_schedule, best_ev = c, m, sc, ev

        cost_history = [best_cost]
        max_gens = self.generations if deadline is None else 10000

        for _ in range(max_gens):
            if deadline and time.perf_counter() >= deadline:
                break
            order_idx = np.argsort(fitness)
            new_pop = [population[i][:] for i in order_idx[:min(self.elite_size, len(population))]]
            new_fit = [fitness[i] for i in order_idx[:min(self.elite_size, len(population))]]

            while len(new_pop) < len(population):
                if deadline and time.perf_counter() >= deadline:
                    break
                t1 = rng.sample(range(len(population)), min(3, len(population)))
                p1 = population[min(t1, key=lambda i: fitness[i])]
                t2 = rng.sample(range(len(population)), min(3, len(population)))
                p2 = population[min(t2, key=lambda i: fitness[i])]

                if rng.random() < self.cx_rate and n >= 3:
                    a, b = sorted(rng.sample(range(n), 2))
                    c1 = [None] * n
                    c1[a:b] = p1[a:b]
                    used = set(c1[a:b])
                    idx = b
                    for i in range(n):
                        pos = (b + i) % n
                        if p2[pos] not in used:
                            c1[idx % n] = p2[pos]
                            used.add(p2[pos])
                            idx += 1
                else:
                    c1 = p1[:]

                if rng.random() < self.mut_rate and n >= 2:
                    i, j = rng.sample(range(n), 2)
                    c1[i], c1[j] = c1[j], c1[i]

                c, m, sc, ev = decode_schedule(c1, inst, lam=0.0, mode=self.decoder_mode)
                evals += 1
                new_pop.append(c1)
                new_fit.append(c)
                if c < best_cost:
                    best_cost, best_makespan, best_schedule, best_ev = c, m, sc, ev

            population, fitness = new_pop, new_fit
            cost_history.append(best_cost)

        runtime = time.perf_counter() - t0
        return {
            "best_cost": best_cost,
            "best_base_cost": best_ev["base_cost"] if best_ev else best_cost,
            "best_makespan": best_makespan,
            "min_makespan": best_makespan,
            "feasible": best_ev["feasible"] if best_ev else False,
            "total_violations": best_ev["total_violations"] if best_ev else -1,
            "best_schedule": best_schedule,
            "pareto_front": [(best_cost, best_makespan)],
            "pareto_size": 1,
            "cost_history": cost_history,
            "runtime": runtime,
            "total_evals": evals,
            "algorithm": "StandaloneGA",
            "seed": self.seed,
        }


# ===================================================================
#  2. Standalone PSO (Tekin 2023 style)
# ===================================================================

class StandalonePSO:
    """Discrete PSO for MSSP (following Tekin 2023)."""

    def __init__(
        self,
        swarm_size: int = 28,
        iterations: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        time_budget: Optional[float] = None,
        decoder_mode: str = "cost_aware",
        seed: int = 42,
    ):
        self.swarm_size = swarm_size
        self.iterations = iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.time_budget = time_budget
        self.decoder_mode = decoder_mode
        self.seed = seed

    def run(self, inst: MSSPInstance) -> Dict:
        rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        t0 = time.perf_counter()
        deadline = (t0 + self.time_budget) if self.time_budget is not None else None

        scenes = list(inst.scenes)
        n = len(scenes)
        evals = 0

        particles, pbest, pbest_cost = [], [], []
        gbest, gbest_cost = None, float("inf")
        gbest_span, gbest_sched, gbest_ev = float(inst.num_days), None, None

        for _ in range(self.swarm_size):
            if deadline and time.perf_counter() >= deadline and particles:
                break
            p = scenes[:]
            rng.shuffle(p)
            c, m, sc, ev = decode_schedule(p, inst, lam=0.0, mode=self.decoder_mode)
            evals += 1
            particles.append(p)
            pbest.append(p[:])
            pbest_cost.append(c)
            if c < gbest_cost:
                gbest, gbest_cost, gbest_span, gbest_sched, gbest_ev = p[:], c, m, sc, ev

        cost_history = [gbest_cost]
        max_it = self.iterations if deadline is None else 10000

        for _ in range(max_it):
            if deadline and time.perf_counter() >= deadline:
                break
            for i in range(len(particles)):
                if deadline and time.perf_counter() >= deadline:
                    break
                cur = particles[i][:]
                if rng.random() < self.c1 / 3.0:
                    for j in range(n):
                        if cur[j] != pbest[i][j] and rng.random() < 0.25:
                            idx = cur.index(pbest[i][j])
                            cur[j], cur[idx] = cur[idx], cur[j]
                if rng.random() < self.c2 / 3.0:
                    for j in range(n):
                        if cur[j] != gbest[j] and rng.random() < 0.20:
                            idx = cur.index(gbest[j])
                            cur[j], cur[idx] = cur[idx], cur[j]
                if rng.random() < self.w and n >= 2:
                    i1, i2 = rng.sample(range(n), 2)
                    cur[i1], cur[i2] = cur[i2], cur[i1]

                c, m, sc, ev = decode_schedule(cur, inst, lam=0.0, mode=self.decoder_mode)
                evals += 1
                particles[i] = cur
                if c < pbest_cost[i]:
                    pbest[i] = cur[:]
                    pbest_cost[i] = c
                    if c < gbest_cost:
                        gbest, gbest_cost, gbest_span, gbest_sched, gbest_ev = cur[:], c, m, sc, ev
            cost_history.append(gbest_cost)

        runtime = time.perf_counter() - t0
        return {
            "best_cost": gbest_cost,
            "best_base_cost": gbest_ev["base_cost"] if gbest_ev else gbest_cost,
            "best_makespan": gbest_span,
            "min_makespan": gbest_span,
            "feasible": gbest_ev["feasible"] if gbest_ev else False,
            "total_violations": gbest_ev["total_violations"] if gbest_ev else -1,
            "best_schedule": gbest_sched,
            "pareto_front": [(gbest_cost, gbest_span)],
            "pareto_size": 1,
            "cost_history": cost_history,
            "runtime": runtime,
            "total_evals": evals,
            "algorithm": "StandalonePSO",
            "seed": self.seed,
        }


# ===================================================================
#  3. Tabu Search (mimicking Liu et al. 2019 TSBM)
# ===================================================================

class TabuSearch:
    """
    Tabu Search trajectory metaheuristic for MSSP (inspired by Liu et al. 2019 TSBM).
    Explores sampled swap and insertion neighborhoods with dynamic tabu tenure
    and aspiration criterion.
    """

    def __init__(
        self,
        max_iterations: int = 250,
        neighbor_sample: int = 16,
        tabu_tenure: int = 12,
        time_budget: Optional[float] = None,
        decoder_mode: str = "cost_aware",
        seed: int = 42,
    ):
        self.max_iterations = max_iterations
        self.neighbor_sample = neighbor_sample
        self.tabu_tenure = tabu_tenure
        self.time_budget = time_budget
        self.decoder_mode = decoder_mode
        self.seed = seed

    def run(self, inst: MSSPInstance) -> Dict:
        rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        t0 = time.perf_counter()
        deadline = (t0 + self.time_budget) if self.time_budget is not None else None

        scenes = list(inst.scenes)
        n = len(scenes)
        cur = scenes[:]
        rng.shuffle(cur)
        cur_c, cur_m, cur_sc, cur_ev = decode_schedule(cur, inst, lam=0.0, mode=self.decoder_mode)
        evals = 1

        best, best_c, best_m, best_sc, best_ev = cur[:], cur_c, cur_m, cur_sc, cur_ev
        tabu: Dict[Tuple[int, int], int] = {}
        cost_history = [best_c]
        max_it = self.max_iterations if deadline is None else 20000

        for it in range(max_it):
            if deadline and time.perf_counter() >= deadline:
                break
            best_nb = None
            best_nb_c = float("inf")
            best_nb_meta = None
            best_move = None

            for _ in range(self.neighbor_sample):
                if deadline and time.perf_counter() >= deadline:
                    break
                cand = cur[:]
                if rng.random() < 0.5 and n >= 2:
                    i, j = rng.sample(range(n), 2)
                    cand[i], cand[j] = cand[j], cand[i]
                    move_key = (min(cand[i], cand[j]), max(cand[i], cand[j]))
                else:
                    i, j = rng.sample(range(n), 2)
                    s_mv = cand.pop(i)
                    cand.insert(j, s_mv)
                    move_key = (s_mv, j)

                c, m, sc, ev = decode_schedule(cand, inst, lam=0.0, mode=self.decoder_mode)
                evals += 1
                is_tabu = tabu.get(move_key, -1) > it
                # Aspiration: accept tabu move if strictly better than global best
                if (not is_tabu or c < best_c - 1e-3) and c < best_nb_c:
                    best_nb, best_nb_c, best_nb_meta, best_move = cand, c, (m, sc, ev), move_key

            if best_nb is not None:
                cur, cur_c = best_nb, best_nb_c
                tabu[best_move] = it + self.tabu_tenure + rng.randint(0, 4)
                if cur_c < best_c:
                    best = cur[:]
                    best_c = cur_c
                    best_m, best_sc, best_ev = best_nb_meta
            cost_history.append(best_c)

        runtime = time.perf_counter() - t0
        return {
            "best_cost": best_c,
            "best_base_cost": best_ev["base_cost"],
            "best_makespan": best_m,
            "min_makespan": best_m,
            "feasible": best_ev["feasible"],
            "total_violations": best_ev["total_violations"],
            "best_schedule": best_sc,
            "pareto_front": [(best_c, best_m)],
            "pareto_size": 1,
            "cost_history": cost_history,
            "runtime": runtime,
            "total_evals": evals,
            "algorithm": "TabuSearch",
            "seed": self.seed,
        }


# ===================================================================
#  4. ILS-VNS (mimicking Ranjbar & Kazemi 2018; Hoa & Nguyen 2022)
# ===================================================================

class ILSVNS:
    """
    Iterated Local Search + Variable Neighborhood Search (ILS-VNS).
    Combines VND over 3 neighborhoods (N1: insertion, N2: swap, N3: 2-opt segment
    reversal) with adaptive perturbation to escape local optima.
    """

    def __init__(
        self,
        max_restarts: int = 120,
        time_budget: Optional[float] = None,
        decoder_mode: str = "cost_aware",
        seed: int = 42,
    ):
        self.max_restarts = max_restarts
        self.time_budget = time_budget
        self.decoder_mode = decoder_mode
        self.seed = seed

    def run(self, inst: MSSPInstance) -> Dict:
        rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        t0 = time.perf_counter()
        deadline = (t0 + self.time_budget) if self.time_budget is not None else None

        scenes = list(inst.scenes)
        n = len(scenes)
        cur = scenes[:]
        rng.shuffle(cur)
        cur_c, cur_m, cur_sc, cur_ev = decode_schedule(cur, inst, lam=0.0, mode=self.decoder_mode)
        evals = 1

        best, best_c, best_m, best_sc, best_ev = cur[:], cur_c, cur_m, cur_sc, cur_ev
        cost_history = [best_c]
        max_it = self.max_restarts if deadline is None else 20000

        for _ in range(max_it):
            if deadline and time.perf_counter() >= deadline:
                break
            # VNS cycle over 3 neighborhoods
            k_nb = 1
            while k_nb <= 3:
                if deadline and time.perf_counter() >= deadline:
                    break
                improved = False
                trials = min(10, max(5, n // 3))
                for _ in range(trials):
                    if deadline and time.perf_counter() >= deadline:
                        break
                    cand = cur[:]
                    if k_nb == 1 and n >= 2:
                        # Insertion
                        i, j = rng.sample(range(n), 2)
                        s_mv = cand.pop(i)
                        cand.insert(j, s_mv)
                    elif k_nb == 2 and n >= 2:
                        # Swap
                        i, j = rng.sample(range(n), 2)
                        cand[i], cand[j] = cand[j], cand[i]
                    elif n >= 4:
                        # 2-opt segment reverse
                        a, b = sorted(rng.sample(range(n), 2))
                        if b - a >= 2:
                            cand[a:b] = reversed(cand[a:b])
                    c, m, sc, ev = decode_schedule(cand, inst, lam=0.0, mode=self.decoder_mode)
                    evals += 1
                    if c < cur_c - 1e-3:
                        cur, cur_c, cur_m, cur_sc, cur_ev = cand, c, m, sc, ev
                        improved = True
                        if cur_c < best_c:
                            best, best_c, best_m, best_sc, best_ev = cur[:], cur_c, cur_m, cur_sc, cur_ev
                        break
                k_nb = 1 if improved else (k_nb + 1)

            cost_history.append(best_c)
            # Perturbation from best known (3-4 random moves)
            cur = best[:]
            cur_c = best_c
            for _ in range(min(4, max(2, n // 12))):
                i, j = rng.sample(range(n), 2)
                cur[i], cur[j] = cur[j], cur[i]
            cur_c, cur_m, cur_sc, cur_ev = decode_schedule(cur, inst, lam=0.0, mode=self.decoder_mode)
            evals += 1

        runtime = time.perf_counter() - t0
        return {
            "best_cost": best_c,
            "best_base_cost": best_ev["base_cost"],
            "best_makespan": best_m,
            "min_makespan": best_m,
            "feasible": best_ev["feasible"],
            "total_violations": best_ev["total_violations"],
            "best_schedule": best_sc,
            "pareto_front": [(best_c, best_m)],
            "pareto_size": 1,
            "cost_history": cost_history,
            "runtime": runtime,
            "total_evals": evals,
            "algorithm": "ILSVNS",
            "seed": self.seed,
        }


# ===================================================================
#  5. Flat NSGA-II (Fair Bi-Objective MOEA Baseline)
# ===================================================================

class FlatNSGA2:
    """
    Standard flat scene-level multi-objective NSGA-II with (scene_perm, lam)
    using the exact same Cost-Aware Bi-Objective Decoder as BDM-AOS, without
    SIG decomposition, domain operators, Q-learning AOS, VNS, or MILP polishing.
    """

    def __init__(
        self,
        population_size: int = 30,
        generations: int = 80,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.25,
        time_budget: Optional[float] = None,
        decoder_mode: str = "cost_aware",
        seed: int = 42,
    ):
        self.pop_size = population_size
        self.generations = generations
        self.cx_rate = crossover_rate
        self.mut_rate = mutation_rate
        self.time_budget = time_budget
        self.decoder_mode = decoder_mode
        self.seed = seed

    def _update_archive(self, archive: List[Solution], cand: Solution) -> List[Solution]:
        c_new, m_new = cand.cost, cand.makespan
        for item in archive:
            if item.cost <= c_new + 1e-3 and item.makespan <= m_new + 1e-6:
                return archive
        kept = [
            item for item in archive
            if not (c_new <= item.cost + 1e-3 and m_new <= item.makespan + 1e-6
                    and (c_new < item.cost - 1e-3 or m_new < item.makespan - 1e-6))
        ]
        kept.append(cand)
        kept.sort(key=lambda s: (s.cost, s.makespan))
        return kept

    def run(self, inst: MSSPInstance) -> Dict:
        rng = random.Random(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        t0 = time.perf_counter()
        deadline = (t0 + self.time_budget) if self.time_budget is not None else None

        scenes = list(inst.scenes)
        lam_grid = [0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
        evals = 0

        population: List[Solution] = []
        archive: List[Solution] = []

        for idx in range(self.pop_size):
            if deadline and time.perf_counter() >= deadline and population:
                break
            p = scenes[:]
            rng.shuffle(p)
            lv = lam_grid[idx % len(lam_grid)]
            c, m, sc, ev = decode_schedule(p, inst, lam=lv, mode=self.decoder_mode)
            evals += 1
            sol = Solution(p, (c, float(m)))
            sol.schedule = sc
            sol.stats = ev
            sol.lam = lv
            population.append(sol)
            archive = self._update_archive(archive, sol)

        cost_history = [archive[0].cost]
        max_gens = self.generations if deadline is None else 10000

        for _ in range(max_gens):
            if deadline and time.perf_counter() >= deadline:
                break
            fronts = fast_non_dominated_sort(population)
            for f in fronts:
                crowding_distance(population, f)

            offspring: List[Solution] = []
            while len(offspring) < self.pop_size:
                if deadline and time.perf_counter() >= deadline:
                    break
                p1 = binary_tournament(population)
                p2 = binary_tournament(population)
                if random.random() < self.cx_rate and len(scenes) >= 3:
                    c1, c2 = ox_crossover(p1.chromosome, p2.chromosome)
                    l1, l2 = recombine_lambda(getattr(p1, "lam", 0.0), getattr(p2, "lam", 0.0))
                else:
                    c1, c2 = p1.chromosome[:], p2.chromosome[:]
                    l1, l2 = getattr(p1, "lam", 0.0), getattr(p2, "lam", 0.0)
                c1 = swap_mutation(c1, self.mut_rate)
                c2 = swap_mutation(c2, self.mut_rate)

                for ch, lv in ((c1, l1), (c2, l2)):
                    if len(offspring) >= self.pop_size:
                        break
                    if deadline and time.perf_counter() >= deadline:
                        break
                    c, m, sc, ev = decode_schedule(ch, inst, lam=lv, mode=self.decoder_mode)
                    evals += 1
                    sol = Solution(ch, (c, float(m)))
                    sol.schedule = sc
                    sol.stats = ev
                    sol.lam = lv
                    offspring.append(sol)
                    archive = self._update_archive(archive, sol)

            if offspring:
                population = nsga2_select(population + offspring, self.pop_size)
            cost_history.append(archive[0].cost)

        runtime = time.perf_counter() - t0
        archive.sort(key=lambda s: (s.cost, s.makespan))
        best = archive[0]
        best_m = min(archive, key=lambda s: (s.makespan, s.cost))
        pareto_front = [(s.cost, s.makespan) for s in archive]

        return {
            "best_cost": best.cost,
            "best_base_cost": best.stats.get("base_cost", best.cost),
            "best_makespan": best.makespan,
            "min_makespan": best_m.makespan,
            "feasible": best.stats.get("feasible", False),
            "total_violations": best.stats.get("total_violations", -1),
            "best_schedule": best.schedule,
            "pareto_front": pareto_front,
            "pareto_size": len(pareto_front),
            "cost_history": cost_history,
            "runtime": runtime,
            "total_evals": evals,
            "algorithm": "FlatNSGA2",
            "seed": self.seed,
        }


# ===================================================================
#  6. Full MILP Baseline (Exact HiGHS Solver)
# ===================================================================

class FullMILP:
    """Exact full-instance MILP solver using HiGHS (scipy.optimize.milp)."""

    def __init__(self, time_limit: float = 60.0, seed: int = 42):
        self.time_limit = time_limit
        self.seed = seed

    def run(self, inst: MSSPInstance) -> Dict:
        res = solve_full_milp_highs(inst, time_limit=self.time_limit)
        return {
            "best_cost": res["cost"],
            "best_base_cost": res.get("base_cost", res["cost"]),
            "best_makespan": res["makespan"],
            "min_makespan": res["makespan"],
            "feasible": res["feasible"],
            "total_violations": res["total_violations"],
            "best_schedule": res["schedule"],
            "breakdown": res.get("breakdown", {}),
            "pareto_front": [(res["cost"], res["makespan"])] if res["feasible"] else [],
            "pareto_size": 1 if res["feasible"] else 0,
            "cost_history": [res["cost"]],
            "runtime": res["time"],
            "solver_status": res["status"],
            "algorithm": "FullMILP",
            "seed": self.seed,
        }
