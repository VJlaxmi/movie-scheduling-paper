"""
BDM-AOS v2: Bi-Level Decomposition Memetic Matheuristic with Adaptive Operator Selection

Combines five synergistic algorithmic components:
  1. Scene Interaction Graph (SIG) + Louvain Decomposition (wage-weighted cast,
     town/location hierarchy, transfer proximity, and mandatory C16 bundling).
  2. Bi-Objective Cost-Aware Decoder parameterized by trade-off gene lam in [0, 1]
     (eliminates Pareto front collapse and yields genuine cost-vs-makespan fronts).
  3. NSGA-II with Compact-State Q-Learning + UCB Adaptive Operator Selection over
     12 operator pairs (PMX, OX, TLAX x swap, block_swap, W-ACM, guided insertion).
  4. Memetic Variable Neighborhood Search (VNS: block insertion, block swap, and
     intra-block scene refinement).
  5. Exact HiGHS MILP Fix-and-Optimize Polishing (Large Neighborhood Search on
     high-impact / violating scenes of elite Pareto solutions).
"""

import math
import random
import time
from collections import defaultdict
from collections import Counter
from typing import Dict, List, Tuple, Set, Optional

import numpy as np
import networkx as nx

from .data_generator import MSSPInstance
from .scene_graph import SceneInteractionGraph
from .nsga2 import (
    Solution, fast_non_dominated_sort, crowding_distance,
    nsga2_select, binary_tournament, compute_hypervolume,
)
from .q_learning_aos import QLearningAOS
from .operators import apply_crossover, apply_mutation, recombine_lambda
from .evaluator import decode_schedule, evaluate_schedule, get_instance_cache
from .milp_highs import (
    polish_schedule_milp,
    repair_schedule_milp,
    select_high_impact_scenes,
    _find_violated_scenes,
)


class BDM_AOS:
    """
    Bi-Level Decomposition Memetic Matheuristic with Adaptive Operator Selection.

    Supports equal wall-clock time_budget mode as well as fixed-generation mode,
    and full component ablations:
      - use_aos: Q-learning+UCB AOS vs. uniform random operator selection
      - use_sig: SIG+Louvain blocks vs. random blocks
      - use_spec_ops: domain operators (TLAX, W-ACM, guided insertion) vs. generic only
      - use_vns: Memetic VNS (block + intra-block local search) on/off
      - use_milp_polish: Exact HiGHS MILP Fix-and-Optimize polishing on/off
      - decoder_mode: "cost_aware" (bi-objective) vs. "greedy_earliest" (legacy 1D)
      - flat_mode: scene-level (1 scene per block) vs. decomposed blocks
    """

    def __init__(
        self,
        population_size: int = 30,
        generations: int = 80,
        crossover_rate: float = 0.88,
        mutation_rate: float = 0.28,
        sig_alpha: float = 0.5,
        sig_beta: float = 0.3,
        sig_gamma: float = 0.2,
        louvain_resolution: float = 1.2,
        milp_time_limit: float = 0.35,
        milp_frac: float = 0.15,
        uncoarsen_frac: float = 0.18,
        vns_interval: int = 3,
        time_budget: Optional[float] = None,
        use_aos: bool = True,
        use_sig: bool = True,
        use_spec_ops: bool = True,
        use_vns: bool = True,
        use_milp_polish: bool = True,
        decoder_mode: str = "cost_aware",
        flat_mode: bool = False,
        seed: int = 42,
        verbose: bool = False,
    ):
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.sig_alpha = sig_alpha
        self.sig_beta = sig_beta
        self.sig_gamma = sig_gamma
        self.louvain_resolution = louvain_resolution
        self.milp_time_limit = milp_time_limit
        self.milp_frac = milp_frac
        self.uncoarsen_frac = uncoarsen_frac
        self.vns_interval = vns_interval
        self.time_budget = time_budget
        self.use_aos = use_aos
        self.use_sig = use_sig
        self.use_spec_ops = use_spec_ops
        self.use_vns = use_vns
        self.use_milp_polish = use_milp_polish
        self.decoder_mode = decoder_mode
        self.flat_mode = flat_mode
        self.seed = seed
        self.verbose = verbose

        self.rng = random.Random(seed)
        self.sig = SceneInteractionGraph(sig_alpha, sig_beta, sig_gamma)
        self.aos = QLearningAOS() if use_aos else None

        self.inst: Optional[MSSPInstance] = None
        self.blocks: List[List[int]] = []
        self.block_default_order: Dict[int, List[int]] = {}
        self.block_actors: Dict[int, Set[int]] = {}
        self.block_locations: Dict[int, int] = {}
        self.block_towns: Dict[int, int] = {}
        self.graph: Optional[nx.Graph] = None

        self._eval_cache: Dict[tuple, Solution] = {}
        self.total_evals = 0
        self.vns_improvements = 0
        self.milp_calls = 0
        self.milp_improvements = 0
        self.milp_cost_saved = 0.0
        self.milp_time = 0.0

    def _setup_blocks(self, inst: MSSPInstance):
        """Partition scenes into shooting blocks and precompute metadata."""
        self.inst = inst
        n = inst.num_scenes

        if self.flat_mode:
            self.blocks = [[s] for s in inst.scenes]
            self.graph = nx.Graph()
            self.graph.add_nodes_from(inst.scenes)
        elif not self.use_sig:
            rng = random.Random(self.seed + 999)
            scenes_shuffled = list(inst.scenes)
            rng.shuffle(scenes_shuffled)
            n_blocks = max(4, math.ceil(n / 4))
            b_size = max(2, math.ceil(n / n_blocks))
            self.blocks = [
                sorted(scenes_shuffled[i:i + b_size])
                for i in range(0, n, b_size)
            ]
            self.graph = nx.Graph()
            self.graph.add_nodes_from(inst.scenes)
        else:
            min_blocks = max(4, math.ceil(n / 4))
            max_block_size = max(3, min(6, n // 3 + 1))
            self.blocks, self.graph = self.sig.decompose(
                inst,
                resolution=self.louvain_resolution,
                min_blocks=min_blocks,
                max_block_size=max_block_size,
            )

        self.block_actors = {}
        self.block_locations = {}
        self.block_towns = {}
        self.block_default_order = {}

        for idx, block in enumerate(self.blocks):
            actors = set()
            locs = []
            towns = []
            for s in block:
                actors.update(inst.scene_actors.get(s, []))
                slocs = inst.scene_locations.get(s, [])
                locs.extend(slocs)
                for l in slocs:
                    if l in inst.location_town:
                        towns.append(inst.location_town[l])
            self.block_actors[idx] = actors
            self.block_locations[idx] = Counter(locs).most_common(1)[0][0] if locs else 0
            self.block_towns[idx] = Counter(towns).most_common(1)[0][0] if towns else 0

            # Smart intra-block ordering: primary town first, then tight time window, then wage
            primary_town = self.block_towns[idx]

            def _intra_key(s: int):
                slocs = inst.scene_locations.get(s, [])
                st = inst.location_town.get(slocs[0], 0) if slocs else 0
                tw = inst.time_windows.get(s, (1, inst.num_days))
                wage_sum = sum(inst.actor_wage.get(a, 0.0) for a in inst.scene_actors.get(s, ()))
                return (0 if st == primary_town else 1, st, tw[0], tw[1] - tw[0], -wage_sum)

            self.block_default_order[idx] = sorted(block, key=_intra_key)

    def _expand_to_scenes(self, perm: List[int], intra: Optional[Dict[int, List[int]]] = None) -> List[int]:
        scenes: List[int] = []
        for b_id in perm:
            if intra and b_id in intra:
                scenes.extend(intra[b_id])
            else:
                scenes.extend(self.block_default_order[b_id])
        return scenes

    def _evaluate(
        self,
        chromosome: List[int],
        lam: float = 0.0,
        intra: Optional[Dict[int, List[int]]] = None,
    ) -> Solution:
        lam_q = round(max(0.0, min(1.0, lam)), 2) if self.decoder_mode == "cost_aware" else 0.0
        intra_key = tuple((k, tuple(v)) for k, v in sorted(intra.items())) if intra else ()
        cache_key = (tuple(chromosome), lam_q, intra_key)
        if cache_key in self._eval_cache:
            cached = self._eval_cache[cache_key]
            sol = Solution(chromosome[:], cached.objectives)
            sol.schedule = cached.schedule
            sol.stats = dict(cached.stats)
            sol.lam = lam_q
            sol.intra = {k: v[:] for k, v in intra.items()} if intra else {}
            return sol

        scene_order = self._expand_to_scenes(chromosome, intra)
        cost, makespan, schedule, ev = decode_schedule(
            scene_order, self.inst, lam=lam_q, mode=self.decoder_mode
        )
        self.total_evals += 1

        sol = Solution(chromosome[:], (cost, float(makespan)))
        sol.schedule = schedule
        sol.stats = {
            "num_blocks": len(self.blocks),
            "base_cost": ev["base_cost"],
            "feasible": ev["feasible"],
            "total_violations": ev["total_violations"],
            "violations": ev["violations"],
            "breakdown": ev["breakdown"],
        }
        sol.lam = lam_q
        sol.intra = {k: v[:] for k, v in intra.items()} if intra else {}

        if len(self._eval_cache) < 25000:
            self._eval_cache[cache_key] = sol
        return sol

    def _build_heuristic_seeds(self) -> List[List[int]]:
        """Domain-structured initial block orderings (town-clustered, TW, cast+town chain)."""
        k = len(self.blocks)
        all_ids = list(range(k))
        seeds: List[List[int]] = []

        def _tw_earliest(b_id: int) -> int:
            tws = [self.inst.time_windows[s][0] for s in self.blocks[b_id] if s in self.inst.time_windows]
            return min(tws) if tws else self.inst.num_days // 2

        # 1. Town-clustered ordering
        seeds.append(sorted(all_ids, key=lambda b: (self.block_towns[b], self.block_locations[b], _tw_earliest(b))))
        # 2. Earliest time-window ordering
        seeds.append(sorted(all_ids, key=lambda b: (_tw_earliest(b), self.block_towns[b])))
        # 3. Greedy cast + town affinity chain
        remaining = set(all_ids)
        cur = min(remaining, key=_tw_earliest)
        chain = [cur]
        remaining.remove(cur)
        while remaining:
            c_act = self.block_actors[cur]
            c_town = self.block_towns[cur]
            c_loc = self.block_locations[cur]

            def _aff(b: int) -> float:
                shared = c_act & self.block_actors[b]
                sc = sum(self.inst.actor_wage.get(a, 100.0) for a in shared)
                if self.block_locations[b] == c_loc:
                    sc += 1400.0
                elif self.block_towns[b] == c_town:
                    sc += 750.0
                return sc

            nxt = max(remaining, key=_aff)
            chain.append(nxt)
            remaining.remove(nxt)
            cur = nxt
        seeds.append(chain)
        # 4. Reverse town order
        rev_towns = {t: i for i, t in enumerate(sorted(set(self.block_towns.values()), reverse=True))}
        seeds.append(sorted(all_ids, key=lambda b: (rev_towns[self.block_towns[b]], _tw_earliest(b))))
        return seeds

    def _update_archive(self, archive: List[Solution], cand: Solution) -> List[Solution]:
        """Maintain deduplicated non-dominated archive using Deb's Constrained Dominance."""
        v_new = cand.stats.get("total_violations", 0)
        c_new, m_new = cand.cost, cand.makespan
        for item in archive:
            v_it = item.stats.get("total_violations", 0)
            # Item strictly better on feasibility -> cand is dominated
            if v_it < v_new:
                return archive
            # Same feasibility tier -> standard Pareto dominance (and deduplication)
            if v_it == v_new and item.cost <= c_new + 1e-3 and item.makespan <= m_new + 1e-6:
                return archive
        kept = []
        for item in archive:
            v_it = item.stats.get("total_violations", 0)
            # Cand strictly better on feasibility -> drop worse-feasibility item
            if v_new < v_it:
                continue
            # Same feasibility tier -> drop items dominated by cand
            if (
                v_new == v_it
                and c_new <= item.cost + 1e-3
                and m_new <= item.makespan + 1e-6
                and (c_new < item.cost - 1e-3 or m_new < item.makespan - 1e-6)
            ):
                continue
            kept.append(item)
        kept.append(cand)
        kept.sort(key=lambda s: (s.stats.get("total_violations", 0), s.cost, s.makespan))
        return kept

    def _evaluate_scene_order(self, scene_order: List[int], lam: float) -> Solution:
        """Evaluate an unpacked scene-level permutation directly (used by micro-memetic VNS)."""
        key = ("S", tuple(scene_order), round(lam, 2))
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached

        cost, makespan, schedule, ev = decode_schedule(
            scene_order, self.inst, lam=lam, mode=self.decoder_mode
        )
        self.total_evals += 1

        sol = Solution([], (cost, float(makespan)))
        sol.schedule = schedule
        sol.stats = {
            "num_blocks": len(self.blocks),
            "base_cost": ev["base_cost"],
            "feasible": ev["feasible"],
            "total_violations": ev["total_violations"],
            "violations": ev["violations"],
            "breakdown": ev["breakdown"],
        }
        sol.lam = lam
        sol.scene_order = scene_order[:]
        sol.intra = {}

        if len(self._eval_cache) < 25000:
            self._eval_cache[key] = sol
        return sol

    def _unpack_scene_order(self, sol: Solution) -> List[int]:
        """Extract scene-level permutation from a Solution (either direct or block-unpacked)."""
        so = getattr(sol, "scene_order", None)
        if so and len(so) == self.inst.num_scenes:
            return so[:]
        if sol.chromosome:
            return self._expand_to_scenes(sol.chromosome, getattr(sol, "intra", None))
        # Fallback: chronological order from schedule
        if sol.schedule:
            return [s for s, _ in sorted(sol.schedule.items(), key=lambda kv: (kv[1]["day"], kv[0]))]
        return list(self.inst.scenes)

    def _run_scene_vns(
        self,
        sol: Solution,
        focus: str = "cost",
        deadline: Optional[float] = None,
        max_steps: int = 10,
    ) -> Solution:
        """
        Domain-Specific Micro-Level Cross-Block Memetic VNS:
        Unpacks an elite solution into its scene-level permutation and applies
        problem-specific bottleneck moves that break rigid block lock-in:
          - focus == "cost" (N_cost): targets solo-day scenes and scenes of
            the highest-wage fragmented actors, relocating them adjacent to
            same-actor/same-town mates to eliminate idle wages & transfers.
          - focus == "makespan" (N_span): targets scenes on the makespan-defining
            tail days (d >= max_day - 2) and pulls them forward to compress span.
          - focus == "knee": balanced guided relocation / swap.
        """
        inst = self.inst
        order = self._unpack_scene_order(sol)
        n = len(order)
        if n < 3:
            return sol

        lam = 0.0 if focus == "cost" else (1.0 if focus == "makespan" else getattr(sol, "lam", 0.35))
        best = sol

        s_town = {}
        s_actors = {}
        for s in inst.scenes:
            locs = inst.scene_locations.get(s, [])
            s_town[s] = inst.location_town.get(locs[0], 0) if locs else 0
            s_actors[s] = set(inst.scene_actors.get(s, ()))

        def _accept(cand: Solution) -> bool:
            v_new = cand.stats.get("total_violations", 0)
            v_old = best.stats.get("total_violations", 0)
            if v_new < v_old:
                return True
            if v_new > v_old:
                return False
            if focus == "cost":
                return cand.cost < best.cost - 1e-3
            if focus == "makespan":
                return (cand.makespan < best.makespan) or (
                    cand.makespan == best.makespan and cand.cost < best.cost - 1e-3
                )
            return (cand.cost <= best.cost + 1e-3 and cand.makespan <= best.makespan
                    and (cand.cost < best.cost - 1e-3 or cand.makespan < best.makespan))

        # Identify bottleneck scenes from current schedule
        sched = best.schedule or {}
        day_cnt: Dict[int, int] = defaultdict(int)
        actor_days: Dict[int, Set[int]] = defaultdict(set)
        max_d = 1
        for s, info in sched.items():
            d = info["day"]
            day_cnt[d] += 1
            if d > max_d:
                max_d = d
            for a in inst.scene_actors.get(s, ()):
                actor_days[a].add(d)

        pos_map = {s: idx for idx, s in enumerate(order)}
        if focus == "makespan":
            tail_scenes = [s for s, info in sched.items() if info["day"] >= max_d - 2]
            if not tail_scenes:
                tail_scenes = order[-(max(2, n // 5)):]
            bottleneck_pool = tail_scenes
        else:
            # Solo-day scenes + scenes of top-3 highest total-wage actors
            top_actors = sorted(
                actor_days.keys(),
                key=lambda a: inst.actor_wage.get(a, 0.0) * len(actor_days[a]),
                reverse=True,
            )[:max(2, len(actor_days) // 4)]
            top_actor_set = set(top_actors)
            bottleneck_pool = [
                s for s, info in sched.items()
                if day_cnt[info["day"]] == 1 or (s_actors[s] & top_actor_set)
            ]
            if not bottleneck_pool:
                bottleneck_pool = order[:]

        for step in range(max_steps):
            if deadline and time.perf_counter() >= deadline:
                break
            cand_order = order[:]
            if focus == "makespan" and step % 3 != 2:
                # Pull a tail-day scene forward in the permutation
                sc = random.choice(bottleneck_pool)
                src = cand_order.index(sc)
                if src <= 0:
                    continue
                cand_order.pop(src)
                dst = random.randrange(0, src)
                cand_order.insert(dst, sc)
            elif step % 3 == 0:
                # Bottleneck affinity-guided relocation
                sc = random.choice(bottleneck_pool)
                src = cand_order.index(sc)
                cand_order.pop(src)
                mates = [
                    idx for idx, os_ in enumerate(cand_order)
                    if (s_actors[os_] & s_actors[sc]) or s_town[os_] == s_town[sc]
                ]
                dst = random.choice(mates) if mates else random.randrange(n)
                cand_order.insert(dst, sc)
            elif step % 3 == 1:
                # Targeted swap involving a bottleneck scene
                sc = random.choice(bottleneck_pool)
                i = cand_order.index(sc)
                j = random.randrange(n)
                if i == j:
                    continue
                cand_order[i], cand_order[j] = cand_order[j], cand_order[i]
            else:
                # 2-3 scene contiguous sub-segment move
                seg_len = random.randint(2, min(3, n - 1))
                src = random.randrange(n - seg_len + 1)
                seg = cand_order[src:src + seg_len]
                del cand_order[src:src + seg_len]
                dst = random.randrange(len(cand_order) + 1)
                cand_order[dst:dst] = seg

            if cand_order == order:
                continue
            cand = self._evaluate_scene_order(cand_order, lam)
            if _accept(cand):
                best = cand
                order = cand_order
                self.vns_improvements += 1

        return best

    def _run_schedule_vns(
        self,
        sol: Solution,
        focus: str = "cost",
        deadline: Optional[float] = None,
        max_sweeps: int = 2,
        preserve_makespan: bool = False,
    ) -> Solution:
        """
        Direct Schedule-Level Memetic VNS (O(1) incremental feasibility & cost delta):
        Operates directly on the decoded schedule without full O(N*D) re-decoding (~200x faster).
          - N1 (focus='cost'): Relocates scenes/C16-bundles directly to days where their actors
            already work, locations already exist, or booking windows save C15 holding fees,
            eliminating solo-actor days and excess transfers.
          - N2 (focus='makespan'): Iteratively pulls all scenes off max_day and pushes scenes
            off min_day into feasible interior days to directly compress schedule makespan.
          - N3 (repair): On infeasible schedules, relocates scenes directly to feasible days.
        All accepted schedules are verified via canonical evaluate_schedule() for 100% exactness.
        """
        if not sol.schedule:
            return sol
        inst = self.inst
        cache = get_instance_cache(inst)

        # Mutable working copy of the schedule + incremental O(1) resource tables
        sched: Dict[int, Dict] = {s: dict(info) for s, info in sol.schedule.items()}
        day_hours: Dict[int, float] = defaultdict(float)
        day_scenes: Dict[int, Set[int]] = defaultdict(set)
        actor_day_cnt: Dict[int, Counter] = defaultdict(Counter)
        day_town_cnt: Dict[int, Counter] = defaultdict(Counter)
        day_equip: Dict[Tuple[int, int], int] = defaultdict(int)
        day_loc_cnt: Dict[Tuple[int, int], int] = defaultdict(int)

        for s, info in sched.items():
            d = info["day"]
            loc = info["location"]
            dur = inst.scene_duration.get(s, 2.0)
            day_hours[d] += dur
            day_scenes[d].add(s)
            for a in inst.scene_actors.get(s, ()):
                actor_day_cnt[a][d] += 1
            if loc is not None:
                day_loc_cnt[(loc, d)] += 1
                t = inst.location_town.get(loc)
                if t is not None:
                    day_town_cnt[d][t] += 1
            for e in cache.scene_equip.get(s, ()):
                day_equip[(e, d)] += 1

        # Group scenes into atomic movable units (singletons or C16 co-schedule groups)
        units: List[List[int]] = []
        seen_u: Set[int] = set()
        for s in inst.scenes:
            if s in seen_u:
                continue
            grp = cache.scene_to_group.get(s)
            if grp:
                u = sorted(grp)
                seen_u.update(u)
                units.append(u)
            else:
                seen_u.add(s)
                units.append([s])

        def _remove_unit(unit: List[int]):
            for s in unit:
                d = sched[s]["day"]
                loc = sched[s]["location"]
                day_hours[d] -= inst.scene_duration.get(s, 2.0)
                day_scenes[d].discard(s)
                for a in inst.scene_actors.get(s, ()):
                    actor_day_cnt[a][d] -= 1
                    if actor_day_cnt[a][d] <= 0:
                        del actor_day_cnt[a][d]
                if loc is not None:
                    day_loc_cnt[(loc, d)] -= 1
                    t = inst.location_town.get(loc)
                    if t is not None:
                        day_town_cnt[d][t] -= 1
                        if day_town_cnt[d][t] <= 0:
                            del day_town_cnt[d][t]
                for e in cache.scene_equip.get(s, ()):
                    day_equip[(e, d)] -= 1

        def _add_unit(unit: List[int], d: int, locs: List[int]):
            for s, loc in zip(unit, locs):
                sched[s] = {
                    "day": d,
                    "location": loc,
                    "actors": inst.scene_actors.get(s, []),
                    "duration": inst.scene_duration.get(s, 2.0),
                }
                day_hours[d] += inst.scene_duration.get(s, 2.0)
                day_scenes[d].add(s)
                for a in inst.scene_actors.get(s, ()):
                    actor_day_cnt[a][d] += 1
                if loc is not None:
                    day_loc_cnt[(loc, d)] += 1
                    t = inst.location_town.get(loc)
                    if t is not None:
                        day_town_cnt[d][t] += 1
                for e in cache.scene_equip.get(s, ()):
                    day_equip[(e, d)] += 1

        def _unit_bounds(unit: List[int]) -> Tuple[int, int]:
            u_set = set(unit)
            lo, hi = 1, inst.num_days
            for s in unit:
                tw = inst.time_windows.get(s)
                if tw:
                    lo = max(lo, tw[0])
                    hi = min(hi, tw[1])
                for pre in cache.preds.get(s, ()):
                    if pre not in u_set:
                        lo = max(lo, sched[pre]["day"] + 1)
                for post in cache.succs.get(s, ()):
                    if post not in u_set:
                        hi = min(hi, sched[post]["day"] - 1)
                for si, delta in cache.sep_preds.get(s, ()):
                    if si not in u_set:
                        lo = max(lo, sched[si]["day"] + delta)
                for sj, delta in cache.sep_succs.get(s, ()):
                    if sj not in u_set:
                        hi = min(hi, sched[sj]["day"] - delta)
            return lo, hi

        def _consec_rest_ok(actor: int, d: int) -> bool:
            worked = actor_day_cnt[actor]
            if d in worked:
                return True
            max_c = inst.actor_max_consecutive.get(actor, 99)
            consec = 1
            cd = d - 1
            while cd in worked:
                consec += 1
                cd -= 1
            cd = d + 1
            while cd in worked:
                consec += 1
                cd += 1
            if consec > max_c:
                return False
            if actor in cache.lead_set:
                r_a = cache.rest_period.get(actor, 1)
                win = max_c + r_a
                for sw in range(d - win + 1, d + 1):
                    cnt = 1
                    for dd in range(sw, sw + win):
                        if dd != d and dd in worked:
                            cnt += 1
                    if cnt > max_c:
                        return False
            return True

        def _town_ok(d: int, town: Optional[int]) -> bool:
            if town is None:
                return True
            cur_t = day_town_cnt.get(d)
            if cur_t and (len(cur_t) > 1 or town not in cur_t):
                return False
            prev_t = day_town_cnt.get(d - 1)
            if prev_t and (len(prev_t) > 1 or town not in prev_t):
                return False
            next_t = day_town_cnt.get(d + 1)
            if next_t and (len(next_t) > 1 or town not in next_t):
                return False
            return True

        def _neighbor_active_locs(d: int) -> Tuple[Optional[int], Optional[int]]:
            """Find representative locations of nearest active days strictly before/after d."""
            prev_l = None
            next_l = None
            for dd in range(d - 1, 0, -1):
                scs = day_scenes.get(dd)
                if scs:
                    for s0 in scs:
                        l0 = sched[s0].get("location")
                        if l0 is not None:
                            prev_l = l0
                            break
                    if prev_l is not None:
                        break
            for dd in range(d + 1, inst.num_days + 1):
                scs = day_scenes.get(dd)
                if scs:
                    for s0 in scs:
                        l0 = sched[s0].get("location")
                        if l0 is not None:
                            next_l = l0
                            break
                    if next_l is not None:
                        break
            return prev_l, next_l

        def _exact_transfer_delta(d: int, loc: int) -> float:
            """Exact real transfer-cost delta of placing a scene at `loc` on day `d`."""
            if day_scenes.get(d):
                # Day d is already active: compare intra-day transfer against existing location on day d
                if day_loc_cnt[(loc, d)] > 0:
                    return 0.0
                for s0 in day_scenes[d]:
                    l0 = sched[s0].get("location")
                    if l0 is not None:
                        return inst.transfer_cost.get((l0, loc), 0.0)
                return 0.0
            # Day d is currently empty -> inserting a new active day between prev_d and next_d
            prev_l, next_l = _neighbor_active_locs(d)
            if prev_l is not None and next_l is not None:
                return (
                    inst.transfer_cost.get((prev_l, loc), 0.0)
                    + inst.transfer_cost.get((loc, next_l), 0.0)
                    - inst.transfer_cost.get((prev_l, next_l), 0.0)
                )
            if prev_l is not None:
                return inst.transfer_cost.get((prev_l, loc), 0.0)
            if next_l is not None:
                return inst.transfer_cost.get((loc, next_l), 0.0)
            return 0.0

        def _best_locs_on_day(unit: List[int], d: int) -> Optional[Tuple[List[int], float]]:
            # Check capacity & choose feasible same-town locations minimizing exact criticality + transfer delta
            if len(unit) == 1:
                s = unit[0]
                avail_locs = cache.scene_day_locs.get((s, d), ())
                best_l = None
                best_lc = float("inf")
                for loc in avail_locs:
                    if day_loc_cnt[(loc, d)] + 1 > cache.loc_cap.get(loc, 999):
                        continue
                    town = inst.location_town.get(loc)
                    if not _town_ok(d, town):
                        continue
                    kl = inst.location_criticality.get(loc, 1.0)
                    tr_pen = _exact_transfer_delta(d, loc)
                    lc = (1.0 / kl if kl > 0 else 0.0) + tr_pen
                    if lc < best_lc:
                        best_lc = lc
                        best_l = loc
                return ([best_l], best_lc) if best_l is not None else None
            else:
                # Co-schedule bundle: all must share one town on day d
                towns_common = None
                for s in unit:
                    s_ts = {
                        inst.location_town.get(loc)
                        for loc in cache.scene_day_locs.get((s, d), ())
                        if day_loc_cnt[(loc, d)] + 1 <= cache.loc_cap.get(loc, 999)
                    }
                    towns_common = s_ts if towns_common is None else (towns_common & s_ts)
                if not towns_common:
                    return None
                best_locs = None
                best_lc = float("inf")
                for t in towns_common:
                    if not _town_ok(d, t):
                        continue
                    chosen = []
                    used_tmp = Counter()
                    tot_lc = 0.0
                    ok = True
                    for idx_s, s in enumerate(unit):
                        bl = None
                        blc = float("inf")
                        for loc in cache.scene_day_locs.get((s, d), ()):
                            if inst.location_town.get(loc) != t:
                                continue
                            if day_loc_cnt[(loc, d)] + used_tmp[loc] + 1 > cache.loc_cap.get(loc, 999):
                                continue
                            kl = inst.location_criticality.get(loc, 1.0)
                            if idx_s == 0:
                                tr_p = _exact_transfer_delta(d, loc)
                            else:
                                tr_p = 0.0 if used_tmp[loc] > 0 else inst.transfer_cost.get((chosen[-1], loc), 0.0)
                            lc = (1.0 / kl if kl > 0 else 0.0) + tr_p
                            if lc < blc:
                                blc = lc
                                bl = loc
                        if bl is None:
                            ok = False
                            break
                        chosen.append(bl)
                        used_tmp[bl] += 1
                        tot_lc += blc
                    if ok and tot_lc < best_lc:
                        best_lc = tot_lc
                        best_locs = chosen
                return (best_locs, best_lc) if best_locs is not None else None

        def _day_incremental_cost(unit: List[int], d: int, loc_cost: float) -> float:
            u_actors = {a for s in unit for a in inst.scene_actors.get(s, ())}
            c = loc_cost
            for a in u_actors:
                if d not in actor_day_cnt[a]:
                    c += inst.actor_wage.get(a, 0.0)
                    bw = cache.booking_win.get(a)
                    if bw and bw[0] <= d <= bw[1]:
                        c -= cache.holding_fee.get(a, 0.0)
            for s in unit:
                if s in inst.scene_deadline and d > inst.scene_deadline[s]:
                    c += inst.deadline_penalty.get(s, 100.0) * (d - inst.scene_deadline[s])
            return c

        def _try_relocate_unit(unit: List[int], day_lo_cap: int, day_hi_cap: int, must_change_day: bool = False) -> bool:
            old_d = sched[unit[0]]["day"]
            old_locs = [sched[s]["location"] for s in unit]
            u_dur = sum(inst.scene_duration.get(s, 2.0) for s in unit)
            u_actors = sorted({a for s in unit for a in inst.scene_actors.get(s, ())})
            u_equip = Counter()
            for s in unit:
                for e in cache.scene_equip.get(s, ()):
                    u_equip[e] += 1

            lo, hi = _unit_bounds(unit)
            lo = max(lo, day_lo_cap)
            hi = min(hi, day_hi_cap)
            if lo > hi:
                return False

            # Valid days for all scenes in unit
            valid_d = set(cache.scene_valid_days[unit[0]])
            for s in unit[1:]:
                valid_d &= set(cache.scene_valid_days[s])
            cand_days = [d for d in sorted(valid_d) if lo <= d <= hi]
            if not cand_days:
                return False

            _remove_unit(unit)
            # Compute baseline cost of keeping unit at old_d (if feasible)
            old_res = _best_locs_on_day(unit, old_d) if (lo <= old_d <= hi and old_d in valid_d) else None
            if must_change_day or old_res is None:
                best_c = float("inf")
            else:
                best_c = _day_incremental_cost(unit, old_d, old_res[1])
            best_choice = None

            for d in cand_days:
                if must_change_day and d == old_d:
                    continue
                if day_hours[d] + u_dur > 8.0 + 1e-6:
                    continue
                if any(day_equip[(e, d)] + cnt > cache.equip_supply.get(e, 999) for e, cnt in u_equip.items()):
                    continue
                if not all(_consec_rest_ok(a, d) for a in u_actors):
                    continue
                loc_res = _best_locs_on_day(unit, d)
                if loc_res is None:
                    continue
                locs, lcost = loc_res
                cand_c = _day_incremental_cost(unit, d, lcost)
                if cand_c < best_c - 1e-3:
                    best_c = cand_c
                    best_choice = (d, locs)

            if best_choice is not None:
                _add_unit(unit, best_choice[0], best_choice[1])
                return True
            else:
                _add_unit(unit, old_d, old_locs)
                return False

        moved_any = False

        if focus == "makespan":
            # N2: Iteratively peel scenes off max_day and min_day into feasible interior days
            for _ in range(min(30, inst.num_days)):
                if deadline and time.perf_counter() >= deadline:
                    break
                active = [d for d, scs in day_scenes.items() if scs]
                if len(active) <= 1:
                    break
                cur_min, cur_max = min(active), max(active)
                progress = False

                # Try peeling all units on cur_max into [cur_min, cur_max - 1]
                max_units = [u for u in units if sched[u[0]]["day"] == cur_max]
                if max_units:
                    snap = {s: dict(sched[s]) for u in max_units for s in u}
                    all_ok = True
                    for u in max_units:
                        if not _try_relocate_unit(u, cur_min, cur_max - 1, must_change_day=True):
                            all_ok = False
                            break
                    if all_ok:
                        progress = True
                        moved_any = True
                    else:
                        # Roll back partial peel of cur_max
                        for u in max_units:
                            if sched[u[0]]["day"] != cur_max:
                                _remove_unit(u)
                                _add_unit(u, cur_max, [snap[s]["location"] for s in u])

                # Try peeling all units on cur_min into [cur_min + 1, cur_max]
                active = [d for d, scs in day_scenes.items() if scs]
                cur_min, cur_max = min(active), max(active)
                min_units = [u for u in units if sched[u[0]]["day"] == cur_min]
                if min_units and cur_min < cur_max:
                    snap = {s: dict(sched[s]) for u in min_units for s in u}
                    all_ok = True
                    for u in min_units:
                        if not _try_relocate_unit(u, cur_min + 1, cur_max, must_change_day=True):
                            all_ok = False
                            break
                    if all_ok:
                        progress = True
                        moved_any = True
                    else:
                        for u in min_units:
                            if sched[u[0]]["day"] != cur_min:
                                _remove_unit(u)
                                _add_unit(u, cur_min, [snap[s]["location"] for s in u])

                if not progress:
                    break
        else:
            # N1 + N3: Steepest-descent transfer-aware actor-day consolidation & repair sweep
            active = [d for d, scs in day_scenes.items() if scs]
            orig_min = min(active) if active else 1
            orig_max = max(active) if active else inst.num_days
            has_viols = sol.stats.get("total_violations", 0) > 0
            day_lo_cap = orig_min if (preserve_makespan and not has_viols) else 1
            day_hi_cap = orig_max if (preserve_makespan and not has_viols) else (
                inst.num_days if has_viols else min(inst.num_days, orig_max + 3)
            )
            violated_set = _find_violated_scenes(sched, inst) if has_viols else set()

            for _ in range(max_sweeps):
                if deadline and time.perf_counter() >= deadline:
                    break
                sweep_moved = False
                # Prioritize violated units first, then transfer-jump / solo-day / high-wage units
                def _unit_priority(u: List[int]) -> float:
                    viol_bonus = 500000.0 if any(s in violated_set for s in u) else 0.0
                    d0 = sched[u[0]]["day"]
                    solo_bonus = 50000.0 if len(day_scenes[d0]) <= len(u) else 0.0
                    loc0 = sched[u[0]].get("location")
                    tr_bonus = 0.0
                    if loc0 is not None and len(day_scenes[d0]) <= len(u):
                        pl, nl = _neighbor_active_locs(d0)
                        if pl is not None:
                            tr_bonus += inst.transfer_cost.get((pl, loc0), 0.0)
                        if nl is not None:
                            tr_bonus += inst.transfer_cost.get((loc0, nl), 0.0)
                    wage_sum = sum(inst.actor_wage.get(a, 0.0) for s in u for a in inst.scene_actors.get(s, ()))
                    return viol_bonus + solo_bonus + tr_bonus + wage_sum

                ordered_units = sorted(units, key=_unit_priority, reverse=True)
                for u in ordered_units:
                    if deadline and time.perf_counter() >= deadline:
                        break
                    if _try_relocate_unit(u, day_lo_cap, day_hi_cap, must_change_day=False):
                        sweep_moved = True
                        moved_any = True
                if not sweep_moved:
                    break

        if not moved_any:
            return sol

        ev = evaluate_schedule(sched, inst)
        v_new = ev["total_violations"]
        v_old = sol.stats.get("total_violations", 0)
        accept = False
        if v_new < v_old:
            accept = True
        elif v_new == v_old:
            if focus == "makespan":
                accept = (ev["makespan"] < sol.makespan) or (
                    ev["makespan"] == sol.makespan and ev["cost"] < sol.cost - 1e-3
                )
            else:
                accept = (ev["cost"] < sol.cost - 1e-3) or (
                    ev["cost"] <= sol.cost + 1e-3 and ev["makespan"] < sol.makespan
                )

        if not accept:
            return sol

        self.vns_improvements += 1
        chron_order = [s for s, _ in sorted(sched.items(), key=lambda kv: (kv[1]["day"], kv[0]))]
        new_sol = Solution(sol.chromosome[:], (ev["cost"], float(ev["makespan"])))
        new_sol.schedule = sched
        new_sol.scene_order = chron_order
        new_sol.stats = {
            "num_blocks": len(self.blocks),
            "base_cost": ev["base_cost"],
            "feasible": ev["feasible"],
            "total_violations": ev["total_violations"],
            "violations": ev["violations"],
            "breakdown": ev["breakdown"],
        }
        new_sol.lam = getattr(sol, "lam", 0.0)
        new_sol.intra = getattr(sol, "intra", {})
        return new_sol

    def _run_vns(self, sol: Solution, deadline: Optional[float] = None) -> Solution:
        """
        Memetic Variable Neighborhood Search (N1 block insert, N2 block swap, N3 intra-block swap).
        """
        best = sol
        perm = best.chromosome[:]
        lam = getattr(best, "lam", 0.0)
        intra = {k: v[:] for k, v in getattr(best, "intra", {}).items()}
        k = len(perm)
        if k < 2:
            return best

        def _accept(cand: Solution) -> bool:
            v_new = cand.stats.get("total_violations", 0)
            v_old = best.stats.get("total_violations", 0)
            if v_new < v_old:
                return True
            if v_new > v_old:
                return False
            if lam <= 0.5:
                return (cand.cost < best.cost - 1e-3 and cand.makespan <= best.makespan + 2)
            return (cand.makespan < best.makespan and cand.cost <= best.cost * 1.03) or (
                cand.makespan == best.makespan and cand.cost < best.cost - 1e-3
            )

        # N1: Guided block insertion
        for _ in range(min(5, k)):
            if deadline and time.perf_counter() >= deadline:
                break
            src = random.randrange(k)
            cand_perm = perm[:]
            blk = cand_perm.pop(src)
            same_idxs = [
                i for i, ob in enumerate(cand_perm)
                if self.block_towns[ob] == self.block_towns[blk]
                or (self.block_actors[ob] & self.block_actors[blk])
            ]
            dst = random.choice(same_idxs) if same_idxs else random.randrange(k)
            cand_perm.insert(dst, blk)
            if cand_perm == perm:
                continue
            cand = self._evaluate(cand_perm, lam, intra)
            if _accept(cand):
                best = cand
                perm = cand_perm
                self.vns_improvements += 1

        # N2: Block swap
        for _ in range(min(4, k)):
            if deadline and time.perf_counter() >= deadline:
                break
            i, j = random.sample(range(k), 2)
            cand_perm = perm[:]
            cand_perm[i], cand_perm[j] = cand_perm[j], cand_perm[i]
            cand = self._evaluate(cand_perm, lam, intra)
            if _accept(cand):
                best = cand
                perm = cand_perm
                self.vns_improvements += 1

        # N3: Intra-block scene swap
        multi_blocks = [b_id for b_id in perm if len(self.blocks[b_id]) >= 2]
        if multi_blocks:
            for _ in range(min(4, len(multi_blocks))):
                if deadline and time.perf_counter() >= deadline:
                    break
                b_id = random.choice(multi_blocks)
                seq = intra.get(b_id, self.block_default_order[b_id])[:]
                i, j = random.sample(range(len(seq)), 2)
                seq[i], seq[j] = seq[j], seq[i]
                cand_intra = dict(intra)
                cand_intra[b_id] = seq
                cand = self._evaluate(perm, lam, cand_intra)
                if _accept(cand):
                    best = cand
                    intra = cand_intra
                    self.vns_improvements += 1

        return best

    def _compute_diversity(self, population: List[Solution]) -> float:
        if len(population) <= 1:
            return 1.0
        unique_chroms = len({tuple(s.chromosome) for s in population})
        return unique_chroms / len(population)

    def run(self, inst: MSSPInstance) -> Dict:
        """Execute BDM-AOS v2 on MSSPInstance and return full multi-objective metrics."""
        t_start = time.perf_counter()
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.rng = random.Random(self.seed)
        self._eval_cache.clear()
        self.total_evals = 0
        self.vns_improvements = 0
        self.milp_calls = 0
        self.milp_improvements = 0
        self.milp_cost_saved = 0.0
        self.milp_time = 0.0
        if self.use_aos:
            self.aos = QLearningAOS()

        # Step 1: SIG + Louvain decomposition
        self._setup_blocks(inst)
        num_blocks = len(self.blocks)
        block_stats = self.sig.get_block_stats(self.blocks, inst)

        # Effective population size: adapt cleanly for larger instances under wall-clock budgets
        eff_pop = self.population_size
        if self.time_budget is not None and inst.num_scenes >= 35:
            eff_pop = min(self.population_size, 24)

        # Scale-adaptive wall-clock split: Multilevel Evolution + Direct VNS, then Exact HiGHS MILP LNS
        hard_deadline = (t_start + self.time_budget) if self.time_budget is not None else None
        evo_deadline = None
        if self.time_budget is not None:
            if self.use_milp_polish and self.milp_frac > 0.0:
                if inst.num_scenes <= 25:
                    eff_milp_frac = min(0.10, self.milp_frac)
                elif inst.num_scenes >= 120:
                    eff_milp_frac = max(self.milp_frac, 0.22)
                else:
                    eff_milp_frac = self.milp_frac
                milp_reserve = self.time_budget * eff_milp_frac
            else:
                milp_reserve = 0.0
            evo_deadline = t_start + (self.time_budget - milp_reserve)

        # Step 2: Stratified bi-objective initialization
        lam_grid = [0.0, 0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0]
        heuristic_seeds = self._build_heuristic_seeds()

        population: List[Solution] = []
        archive: List[Solution] = []

        # Earliest-window scene-level makespan anchor (ensures tight makespan corner at gen 0)
        if self.decoder_mode == "cost_aware":
            tw_scene_order = sorted(
                inst.scenes,
                key=lambda s: (
                    inst.time_windows.get(s, (1, inst.num_days))[0],
                    inst.time_windows.get(s, (1, inst.num_days))[1],
                    inst.scene_deadline.get(s, inst.num_days),
                ),
            )
            archive = self._update_archive(archive, self._evaluate_scene_order(tw_scene_order, lam=1.0))

        for idx, h_perm in enumerate(heuristic_seeds):
            lams = (0.0, 0.35, 1.0) if idx < 2 else (0.0, 0.5)
            for lv in lams:
                if len(population) >= eff_pop:
                    break
                sol = self._evaluate(h_perm, lam=lv)
                population.append(sol)
                archive = self._update_archive(archive, sol)

        base_perm = list(range(num_blocks))
        while len(population) < eff_pop:
            if evo_deadline and time.perf_counter() >= evo_deadline:
                break
            lv = lam_grid[len(population) % len(lam_grid)]
            if len(population) % 3 == 0 and heuristic_seeds and num_blocks >= 2:
                p = heuristic_seeds[len(population) % len(heuristic_seeds)][:]
                for _ in range(min(2, max(1, num_blocks // 3))):
                    i, j = random.sample(range(num_blocks), 2)
                    p[i], p[j] = p[j], p[i]
            else:
                p = base_perm[:]
                random.shuffle(p)
            sol = self._evaluate(p, lam=lv)
            population.append(sol)
            archive = self._update_archive(archive, sol)

        # Reference point for internal hypervolume tracking
        max_c = max(s.cost for s in population) * 1.25 + 1000.0
        max_m = max(float(inst.num_days), max(s.makespan for s in population) * 1.25)
        ref_point = (max_c, max_m)

        hv_history: List[float] = []
        cost_history: List[float] = []
        makespan_history: List[float] = []

        prev_hv = compute_hypervolume(archive, ref_point)
        prev_best_cost = min(s.cost for s in archive)
        stagnation = 0
        max_gens = self.generations if self.time_budget is None else 10000
        actual_gens = 0

        # Operator pools (for use_spec_ops ablation)
        std_cx = ["pmx", "ox"]
        std_mut = ["swap", "block_swap"]

        # Multilevel Coarse-to-Fine state: Stage 1 = Coarse T-SIG blocks, Stage 2 = Uncoarsened Scenes
        uncoarsened = bool(self.flat_mode)
        scene_sorted = sorted(inst.scenes)
        scene_locs_map = {
            s: (inst.scene_locations[s][0] if inst.scene_locations.get(s) else 0)
            for s in inst.scenes
        }
        scene_actors_map = {s: set(inst.scene_actors.get(s, [])) for s in inst.scenes}
        if uncoarsened:
            cur_locs = scene_locs_map
            cur_actors = scene_actors_map
            cur_base_perm = scene_sorted
            for s_obj in population:
                so = self._unpack_scene_order(s_obj)
                s_obj.chromosome = so[:]
                s_obj.scene_order = so[:]
        else:
            cur_locs = self.block_locations
            cur_actors = self.block_actors
            cur_base_perm = base_perm

        def _eval_current(ch: List[int], lv: float, p_intra: Optional[Dict] = None) -> Solution:
            if uncoarsened:
                s_obj = self._evaluate_scene_order(ch, lv)
                s_obj.chromosome = ch[:]
                return s_obj
            return self._evaluate(ch, lam=lv, intra=p_intra)

        # Step 3: Multilevel NSGA-II + Compact Q-Learning AOS + Bottleneck Memetic VNS
        for gen in range(max_gens):
            if evo_deadline and time.perf_counter() >= evo_deadline:
                break
            actual_gens = gen + 1

            # Progress tracking for compact state & Coarse->Fine transition
            if self.time_budget is not None and evo_deadline:
                frac = min(1.0, (time.perf_counter() - t_start) / max(1e-6, evo_deadline - t_start))
                p_gen, p_max = int(frac * 100), 100
            else:
                frac = gen / max(1, max_gens)
                p_gen, p_max = gen, self.generations

            # Stage 1 -> Stage 2 Uncoarsening (after configurable coarse T-SIG warm-start)
            if (not uncoarsened) and (frac >= self.uncoarsen_frac or stagnation >= 3):
                uncoarsened = True
                cur_locs = scene_locs_map
                cur_actors = scene_actors_map
                cur_base_perm = scene_sorted
                # Project converged T-SIG block population + Pareto elites into scene permutations
                proj_pop: List[Solution] = []
                seen_proj = set()
                # Prioritize Pareto archive elites first
                for elite in archive + population:
                    so = self._unpack_scene_order(elite)
                    lv = getattr(elite, "lam", 0.0)
                    key = (tuple(so), round(lv, 2))
                    if key in seen_proj:
                        continue
                    seen_proj.add(key)
                    s_copy = Solution(so[:], elite.objectives)
                    s_copy.schedule = elite.schedule
                    s_copy.stats = dict(elite.stats)
                    s_copy.lam = lv
                    s_copy.scene_order = so[:]
                    s_copy.intra = {}
                    proj_pop.append(s_copy)
                    if len(proj_pop) >= eff_pop:
                        break
                population = proj_pop if len(proj_pop) >= 2 else population
                stagnation = 0

            fronts = fast_non_dominated_sort(population)
            for front in fronts:
                crowding_distance(population, front)

            cur_hv = compute_hypervolume(archive, ref_point)
            cur_best_c = min(s.cost for s in archive)
            cur_best_m = min(s.makespan for s in archive)
            hv_history.append(cur_hv)
            cost_history.append(cur_best_c)
            makespan_history.append(cur_best_m)

            diversity = self._compute_diversity(population)
            imp_rate = 0.0 if stagnation >= 3 else (0.05 if stagnation == 0 else 0.005)
            state_info = (p_gen, p_max, diversity, imp_rate, 0.1)

            # Select operator pair
            if self.use_aos and self.aos is not None and self.use_spec_ops:
                cx_op, mut_op, action_idx = self.aos.select_action(*state_info)
            elif not self.use_spec_ops:
                cx_op = random.choice(std_cx)
                mut_op = random.choice(std_mut)
                action_idx = 0
            else:
                cx_op = random.choice(QLearningAOS.CROSSOVER_OPS)
                mut_op = random.choice(QLearningAOS.MUTATION_OPS)
                action_idx = 0

            # Generate offspring
            offspring: List[Solution] = []
            improved_cnt = 0
            cur_len = len(cur_base_perm)

            while len(offspring) < eff_pop:
                if evo_deadline and time.perf_counter() >= evo_deadline:
                    break
                p1 = binary_tournament(population)
                p2 = binary_tournament(population)

                if random.random() < self.crossover_rate and cur_len >= 3:
                    c1_ch, c2_ch = apply_crossover(
                        cx_op, p1.chromosome, p2.chromosome,
                        cur_locs, inst,
                    )
                    c1_lam, c2_lam = recombine_lambda(
                        getattr(p1, "lam", 0.0), getattr(p2, "lam", 0.0)
                    )
                else:
                    c1_ch, c2_ch = p1.chromosome[:], p2.chromosome[:]
                    c1_lam = getattr(p1, "lam", 0.0)
                    c2_lam = getattr(p2, "lam", 0.0)

                c1_ch = apply_mutation(
                    mut_op, c1_ch, cur_actors, inst,
                    self.mutation_rate, cur_locs,
                )
                c2_ch = apply_mutation(
                    mut_op, c2_ch, cur_actors, inst,
                    self.mutation_rate, cur_locs,
                )

                for ch, lv, p_intra in ((c1_ch, c1_lam, getattr(p1, "intra", {})),
                                        (c2_ch, c2_lam, getattr(p2, "intra", {}))):
                    if len(offspring) >= eff_pop:
                        break
                    if evo_deadline and time.perf_counter() >= evo_deadline:
                        break
                    if len(ch) == cur_len and sorted(ch) == cur_base_perm:
                        child = _eval_current(ch, lv, p_intra)
                        if child.cost < prev_best_cost - 1e-3:
                            improved_cnt += 1
                        offspring.append(child)
                        archive = self._update_archive(archive, child)

            # Periodic Direct Schedule-Level Memetic VNS (~3ms transfer-aware steepest-descent N1 + N2!)
            vns_cadence = max(1, int(self.vns_interval))
            if self.use_vns and (gen % vns_cadence == 0 or stagnation >= 2) and archive:
                if not (evo_deadline and time.perf_counter() >= evo_deadline):
                    archive.sort(key=lambda s: (s.cost, s.makespan))
                    # N1: Steepest-descent actor-day & solo-day cost consolidation on best-cost elite
                    imp_c = self._run_schedule_vns(
                        archive[0], focus="cost", deadline=evo_deadline, max_sweeps=2
                    )
                    if imp_c is not archive[0]:
                        if uncoarsened and getattr(imp_c, "scene_order", None):
                            imp_c.chromosome = imp_c.scene_order[:]
                            offspring.append(imp_c)
                        archive = self._update_archive(archive, imp_c)
                    # N2: Tail/head-day makespan compression on best-makespan elite
                    if not (evo_deadline and time.perf_counter() >= evo_deadline):
                        span_elite = min(archive, key=lambda s: (s.makespan, s.cost))
                        imp_m = self._run_schedule_vns(
                            span_elite, focus="makespan", deadline=evo_deadline
                        )
                        if imp_m is not span_elite:
                            # Also cost-polish the compressed schedule while preserving its new makespan!
                            imp_m = self._run_schedule_vns(
                                imp_m, focus="cost", deadline=evo_deadline,
                                max_sweeps=1, preserve_makespan=True,
                            )
                            if uncoarsened and getattr(imp_m, "scene_order", None):
                                imp_m.chromosome = imp_m.scene_order[:]
                                offspring.append(imp_m)
                            archive = self._update_archive(archive, imp_m)
                    # Knee-point cost polish preserving makespan (densifies interior Pareto front!)
                    if len(archive) >= 3 and not (evo_deadline and time.perf_counter() >= evo_deadline):
                        knee_sol = archive[len(archive) // 2]
                        imp_k = self._run_schedule_vns(
                            knee_sol, focus="cost", deadline=evo_deadline,
                            max_sweeps=1, preserve_makespan=True,
                        )
                        if imp_k is not knee_sol:
                            archive = self._update_archive(archive, imp_k)

            # NSGA-II environmental selection
            if offspring:
                population = nsga2_select(population + offspring, eff_pop)

            # Multi-objective Q-learning reward & update
            new_hv = compute_hypervolume(archive, ref_point)
            new_best_c = min(s.cost for s in archive)
            cost_gain = max(0.0, (prev_best_cost - new_best_c) / max(1.0, prev_best_cost))
            hv_gain = max(0.0, (new_hv - prev_hv) / max(1.0, prev_hv)) if prev_hv > 0 else 0.0

            if cost_gain > 1e-4 or hv_gain > 1e-4:
                stagnation = 0
            else:
                stagnation += 1

            reward = 10.0 * hv_gain + 25.0 * cost_gain + 0.25 * min(4, improved_cnt)
            if self.use_aos and self.aos is not None and self.use_spec_ops:
                next_state = (p_gen, p_max, self._compute_diversity(population), cost_gain + hv_gain, 0.1)
                self.aos.update(state_info, action_idx, reward, next_state)

            prev_hv = new_hv
            prev_best_cost = new_best_c

        # Step 4: Feasibility-First Exact HiGHS MILP Repair + Multi-Point LNS Polishing
        if self.use_milp_polish and archive:
            rng_p = random.Random(self.seed + 1337)
            sub_size = min(16, max(10, inst.num_scenes // 5))

            # Round 0: Feasibility-First Exact HiGHS MILP Repair if best-cost or best-span is infeasible
            archive.sort(key=lambda s: (s.cost, s.makespan))
            for rep_cand in [archive[0], min(archive, key=lambda s: (s.makespan, s.cost))]:
                if rep_cand.stats.get("total_violations", 0) <= 0:
                    continue
                if hard_deadline is not None:
                    rem = hard_deadline - time.perf_counter()
                    if rem < 0.08:
                        break
                    rep_lim = min(max(self.milp_time_limit * 3.2, 1.5), rem * 0.88)
                else:
                    rep_lim = max(self.milp_time_limit * 3.2, 1.5)
                tm0 = time.perf_counter()
                rep_sched, rep_ev, rep_imp = repair_schedule_milp(
                    rep_cand.schedule, inst, time_limit=rep_lim, max_scenes=20
                )
                self.milp_time += time.perf_counter() - tm0
                self.milp_calls += 1
                if rep_imp:
                    self.milp_improvements += 1
                    self.milp_cost_saved += max(0.0, rep_cand.cost - rep_ev["cost"])
                    chron_order = [
                        s for s, _ in sorted(rep_sched.items(), key=lambda kv: (kv[1]["day"], kv[0]))
                    ]
                    rep_sol = Solution(rep_cand.chromosome[:], (rep_ev["cost"], float(rep_ev["makespan"])))
                    rep_sol.schedule = rep_sched
                    rep_sol.scene_order = chron_order
                    rep_sol.stats = {
                        "num_blocks": num_blocks,
                        "base_cost": rep_ev["base_cost"],
                        "feasible": rep_ev["feasible"],
                        "total_violations": rep_ev["total_violations"],
                        "violations": rep_ev["violations"],
                        "breakdown": rep_ev["breakdown"],
                    }
                    rep_sol.lam = getattr(rep_cand, "lam", 0.0)
                    rep_sol.intra = getattr(rep_cand, "intra", {})
                    archive = self._update_archive(archive, rep_sol)
                    if self.use_vns and (hard_deadline is None or hard_deadline - time.perf_counter() > 0.08):
                        v_sol = self._run_schedule_vns(
                            rep_sol, focus="cost", deadline=hard_deadline, max_sweeps=2, preserve_makespan=False
                        )
                        archive = self._update_archive(archive, v_sol)

            # Cycle through diverse LNS destroy strategies & Pareto targets until time budget expires
            round_plan = [
                ("best_cost", "transfer_jump", "cost", False),
                ("best_cost", "actor_span",    "cost", False),
                ("best_span", "boundary",      "makespan", True),
                ("best_cost", "mixed",         "cost", False),
                ("best_cost", "temporal",      "cost", False),
                ("knee",      "transfer_jump", "cost", True),
                ("best_cost", "actor_span",    "cost", True),
                ("best_span", "mixed",         "makespan", True),
            ]
            max_rounds = len(round_plan) if hard_deadline is None else 24

            for r_idx in range(max_rounds):
                if hard_deadline is not None:
                    rem = hard_deadline - time.perf_counter()
                    if rem < 0.08:
                        break
                    step_lim = min(self.milp_time_limit, max(0.06, rem * 0.45))
                else:
                    step_lim = self.milp_time_limit

                target_role, strat, pol_mode, keep_span = round_plan[r_idx % len(round_plan)]
                archive.sort(key=lambda s: (s.cost, s.makespan))
                if target_role == "best_cost":
                    base_sol = archive[0]
                elif target_role == "best_span":
                    base_sol = min(archive, key=lambda s: (s.makespan, s.cost))
                else:
                    base_sol = archive[len(archive) // 2]

                t_scenes = select_high_impact_scenes(
                    base_sol.schedule, inst, max_scenes=sub_size, rng=rng_p, strategy=strat
                )
                tm0 = time.perf_counter()
                pol_sched, pol_ev, imp = polish_schedule_milp(
                    base_sol.schedule, inst, t_scenes,
                    time_limit=step_lim, preserve_makespan=keep_span, mode=pol_mode,
                )
                self.milp_time += time.perf_counter() - tm0
                self.milp_calls += 1

                if imp:
                    self.milp_improvements += 1
                    self.milp_cost_saved += max(0.0, base_sol.cost - pol_ev["cost"])
                    # Lamarckian scene order extracted from MILP-polished schedule
                    chron_order = [
                        s for s, _ in sorted(pol_sched.items(), key=lambda kv: (kv[1]["day"], kv[0]))
                    ]
                    new_sol = Solution(base_sol.chromosome[:], (pol_ev["cost"], float(pol_ev["makespan"])))
                    new_sol.schedule = pol_sched
                    new_sol.scene_order = chron_order
                    new_sol.stats = {
                        "num_blocks": num_blocks,
                        "base_cost": pol_ev["base_cost"],
                        "feasible": pol_ev["feasible"],
                        "total_violations": pol_ev["total_violations"],
                        "violations": pol_ev["violations"],
                        "breakdown": pol_ev["breakdown"],
                    }
                    new_sol.lam = getattr(base_sol, "lam", 0.0)
                    new_sol.intra = getattr(base_sol, "intra", {})
                    archive = self._update_archive(archive, new_sol)

                    # Quick Lamarckian direct schedule-level VNS ripple on MILP-improved schedule
                    if self.use_vns and (hard_deadline is None or hard_deadline - time.perf_counter() > 0.08):
                        v_focus = "makespan" if pol_mode == "makespan" else "cost"
                        v_sol = self._run_schedule_vns(
                            new_sol, focus=v_focus, deadline=hard_deadline,
                            max_sweeps=1, preserve_makespan=keep_span,
                        )
                        archive = self._update_archive(archive, v_sol)

        runtime = time.perf_counter() - t_start
        archive.sort(key=lambda s: (s.cost, s.makespan))
        best_cost_sol = archive[0]
        best_makespan_sol = min(archive, key=lambda s: (s.makespan, s.cost))
        pareto_front = [(s.cost, s.makespan) for s in archive]

        return {
            "pareto_front": pareto_front,
            "pareto_size": len(pareto_front),
            "best_cost_solution": best_cost_sol,
            "best_makespan_solution": best_makespan_sol,
            "best_cost": best_cost_sol.cost,
            "best_base_cost": best_cost_sol.stats.get("base_cost", best_cost_sol.cost),
            "best_makespan": best_cost_sol.makespan,
            "min_makespan": best_makespan_sol.makespan,
            "feasible": best_cost_sol.stats.get("feasible", False),
            "total_violations": best_cost_sol.stats.get("total_violations", 0),
            "violations": best_cost_sol.stats.get("violations", {}),
            "breakdown": best_cost_sol.stats.get("breakdown", {}),
            "best_schedule": best_cost_sol.schedule,
            "hv_history": hv_history,
            "cost_history": cost_history,
            "makespan_history": makespan_history,
            "block_stats": block_stats,
            "num_blocks": num_blocks,
            "runtime": runtime,
            "generations": actual_gens,
            "population_size": self.population_size,
            "total_evals": self.total_evals,
            "vns_improvements": self.vns_improvements,
            "milp_calls": self.milp_calls,
            "milp_improvements": self.milp_improvements,
            "milp_cost_saved": self.milp_cost_saved,
            "milp_time": self.milp_time,
            "aos_stats": self.aos.get_stats() if self.use_aos and self.aos else {},
            "algorithm": "BDM_AOS",
            "seed": self.seed,
        }
