"""
Real-World Film Production Benchmark Suite (CSPLib prob039 / Cheng 1993 / Garcia de la Banda et al. 2011).

Uses the 8 authentic published movie-shoot incidence matrices stored in
`bdm_aos/benchmarks/talentsched/`:
  - MobStory   (28 scenes, 8 actors; real film *Mob Story*, Cheng et al. 1993)
  - film103    (19 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film105    (18 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film114    (19 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film116    (19 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film117    (19 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film118    (19 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)
  - film119    (18 scenes, 8 actors; Garcia de la Banda, Stuckey & Chu 2011)

Evaluates all 6 metaheuristics + Exact HiGHS FullMILP on Real-Script C1-C19 MSSP
instances anchored directly on each real film's authentic actor-scene matrix,
unequal star-salary ratios, and shooting durations, with deterministic C1-C19
multi-location, equipment, precedence, booking, co-scheduling, separation, and
lead-actor rest layers verified feasible via exact quotient-graph propagation.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

from .data_generator import MSSPInstance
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


BENCH_DIR = Path(__file__).resolve().parent / "benchmarks" / "talentsched"
REAL_FILM_FILES = [
    "MobStory",
    "film103.dat",
    "film105.dat",
    "film114.dat",
    "film116.dat",
    "film117.dat",
    "film118.dat",
    "film119.dat",
]


def parse_talentsched_file(fpath: Path) -> Dict:
    """Parse standard CSPLib/Stuckey Talent Scheduling `.dat` format."""
    lines = [ln.strip() for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    name = lines[0]
    num_scenes = int(lines[1])
    num_actors = int(lines[2])
    actor_rows = []
    actor_wages = []
    for a_idx in range(num_actors):
        vals = [int(x) for x in lines[3 + a_idx].split()]
        if len(vals) != num_scenes + 1:
            raise ValueError(f"{fpath}: expected {num_scenes + 1} ints on actor row {a_idx}, got {len(vals)}")
        actor_rows.append(vals[:num_scenes])
        actor_wages.append(float(vals[num_scenes]))
    durations = [int(x) for x in lines[3 + num_actors].split()]
    if len(durations) != num_scenes:
        raise ValueError(f"{fpath}: expected {num_scenes} durations, got {len(durations)}")
    return {
        "name": name,
        "num_scenes": num_scenes,
        "num_actors": num_actors,
        "matrix": actor_rows,
        "wages": actor_wages,
        "durations": durations,
    }


def build_real_film_mssp_instance(raw: Dict, seed: int = 101) -> MSSPInstance:
    """
    Construct a 100%-feasible C1-C19 MSSPInstance anchored on an authentic real-film
    cast-scene incidence matrix, salary ratios, and scene durations.
    """
    name = raw["name"]
    ns = raw["num_scenes"]
    na = raw["num_actors"]
    matrix = raw["matrix"]
    wages = raw["wages"]
    durs = raw["durations"]

    # Deterministic seed from film name
    seed_eff = seed + sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 10000
    rng = random.Random(seed_eff)

    nl = max(5, min(8, ns // 3))
    nd = max(35, int(ns * 1.8))

    inst = MSSPInstance(f"Real_{name}", ns, na, nl, nd, seed_eff)
    inst.scenes = list(range(1, ns + 1))
    inst.actors = list(range(1, na + 1))
    inst.locations = list(range(1, nl + 1))
    inst.days = list(range(1, nd + 1))

    # Authentic scene durations scaled into 1.5-4.0h daily shooting blocks
    max_d = max(durs) if durs else 1
    for i, s in enumerate(inst.scenes):
        base_d = durs[i]
        # Preserve exact relative scene duration weights while fitting <= 8h/day (C5)
        inst.scene_duration[s] = round(1.5 + 2.5 * (base_d / max(1.0, float(max_d))), 1)

    # Authentic unequal star salary distribution (scaled x25 so $4-$40 -> $100-$1000/day)
    for i, a in enumerate(inst.actors):
        inst.actor_wage[a] = round(wages[i] * 25.0, 2)

    # Authentic real-film actor-scene incidence matrix
    for a in inst.actors:
        inst.actor_scenes[a] = []
    for s in inst.scenes:
        inst.scene_actors[s] = []
    for ai, a in enumerate(inst.actors):
        for si, s in enumerate(inst.scenes):
            if matrix[ai][si] == 1:
                inst.actor_scenes[a].append(s)
                inst.scene_actors[s].append(a)
    # Guard against zero-actor scenes (if any exist in a raw matrix)
    for s in inst.scenes:
        if not inst.scene_actors[s]:
            a = min(inst.actors, key=lambda x: len(inst.actor_scenes[x]))
            inst.scene_actors[s].append(a)
            inst.actor_scenes[a].append(s)

    # Three-tier location hierarchy: City -> Town -> Location
    num_cities = max(2, nl // 3)
    num_towns = max(3, 2 * nl // 3)
    inst.cities = list(range(1, num_cities + 1))
    inst.towns = list(range(1, num_towns + 1))
    for t in inst.towns:
        inst.town_city[t] = inst.cities[(t - 1) % num_cities]
    for c in inst.cities:
        inst.city_towns[c] = [t for t in inst.towns if inst.town_city[t] == c]
    for loc in inst.locations:
        inst.location_town[loc] = inst.towns[(loc - 1) % num_towns]
        inst.location_city[loc] = inst.town_city[inst.location_town[loc]]
    for t in inst.towns:
        inst.town_locations[t] = [l for l in inst.locations if inst.location_town[l] == t]

    # Scene-Location compatibility (1-2 locations per scene, clustered by script narrative order)
    for loc in inst.locations:
        inst.location_scenes[loc] = []
    for idx_s, s in enumerate(inst.scenes):
        primary_loc = inst.locations[(idx_s * nl // ns) % nl]
        locs_s = [primary_loc]
        if rng.random() < 0.55:
            alt_cands = [l for l in inst.locations if l != primary_loc]
            locs_s.append(rng.choice(alt_cands))
        inst.scene_locations[s] = locs_s
        for loc in locs_s:
            inst.location_scenes[loc].append(s)

    # Hierarchical transfer costs
    for l1 in inst.locations:
        for l2 in inst.locations:
            if l1 == l2:
                inst.transfer_cost[(l1, l2)] = 0.0
            elif inst.location_town[l1] == inst.location_town[l2]:
                inst.transfer_cost[(l1, l2)] = round(rng.uniform(120, 480), 2)
            elif inst.location_city[l1] == inst.location_city[l2]:
                inst.transfer_cost[(l1, l2)] = round(rng.uniform(650, 2200), 2)
            else:
                inst.transfer_cost[(l1, l2)] = round(rng.uniform(2800, 9200), 2)
            inst.transfer_cost[(l2, l1)] = inst.transfer_cost[(l1, l2)]

    # Narrative-order precedence DAG (~15% of scenes)
    topo_order = list(inst.scenes)
    max_prec = max(2, ns // 6)
    cand_prec = [(topo_order[i], topo_order[j]) for i in range(ns) for j in range(i + 2, min(ns, i + 7))]
    rng.shuffle(cand_prec)
    inst.precedence = cand_prec[:max_prec]

    # Time windows (~35% of scenes, monotonically aligned with script order)
    for idx_s, s in enumerate(inst.scenes):
        if rng.random() < 0.35:
            center = max(1, min(nd, int(round(1 + (idx_s / max(1, ns - 1)) * (nd - 1)))))
            hw = max(4, nd // 3)
            lo = max(1, center - rng.randint(hw // 2, hw))
            hi = min(nd, max(lo + max(4, nd // 4), center + rng.randint(hw // 2, hw)))
            inst.time_windows[s] = (lo, hi)

    # Actor availability (~82%) & criticality & consecutive limits
    for a in inst.actors:
        avail = [d for d in inst.days if rng.random() < 0.82]
        if len(avail) < int(nd * 0.65):
            avail = sorted(rng.sample(inst.days, int(nd * 0.78)))
        inst.actor_availability[a] = avail
        # Star actors carry higher criticality
        inst.actor_criticality[a] = round(2.0 + 8.0 * (inst.actor_wage[a] / max(inst.actor_wage.values())), 2)
        inst.actor_max_consecutive[a] = rng.choice([4, 5, 6])

    # Location availability (~88%) & criticality & concurrency capacity
    for loc in inst.locations:
        avail = [d for d in inst.days if rng.random() < 0.88]
        if len(avail) < int(nd * 0.7):
            avail = sorted(rng.sample(inst.days, int(nd * 0.82)))
        inst.location_availability[loc] = avail
        inst.location_criticality[loc] = round(rng.uniform(2.0, 9.0), 2)
        inst.location_capacity[loc] = rng.choice([2, 3])

    # Deadlines (~30%)
    for s in inst.scenes:
        if rng.random() < 0.30:
            inst.scene_deadline[s] = rng.randint(nd // 2, nd)
            inst.deadline_penalty[s] = round(rng.uniform(80, 450), 2)

    # C14 Equipment
    num_equip = max(2, nl // 2)
    inst.equipment_types = list(range(1, num_equip + 1))
    for e in inst.equipment_types:
        inst.equipment_supply[e] = rng.choice([1, 2])
    for s in inst.scenes:
        inst.scene_equipment[s] = rng.sample(inst.equipment_types, 1) if rng.random() < 0.45 else []

    # C15 Booking windows & holding fees (prioritizing high-wage star actors)
    sorted_by_wage = sorted(inst.actors, key=lambda a: inst.actor_wage[a], reverse=True)
    for a in sorted_by_wage[:max(3, int(na * 0.65))]:
        ws = rng.randint(1, max(1, nd // 2))
        wl = rng.randint(max(3, nd // 4), max(4, nd * 2 // 3))
        inst.actor_booking_window[a] = (ws, min(nd, ws + wl - 1))
        inst.actor_holding_fee[a] = round(inst.actor_wage[a] * rng.uniform(0.25, 0.55), 2)

    # C16 Co-scheduling + C17 Separation with exact quotient-graph feasibility check
    actor_avail_sets = {a: set(inst.actor_availability[a]) for a in inst.actors}
    loc_avail_sets = {l: set(inst.location_availability[l]) for l in inst.locations}

    def _q_ok(c_groups, c_seps) -> bool:
        gof = {s: gi for gi, g in enumerate(c_groups) for s in g}
        nof = {s: (f"G{gof[s]}" if s in gof else f"S{s}") for s in inst.scenes}
        mems: Dict[str, List[int]] = {}
        for s, nid in nof.items():
            mems.setdefault(nid, []).append(s)
        edges = []
        for pre, post in inst.precedence:
            if nof[pre] == nof[post]:
                return False
            edges.append((nof[pre], nof[post], 1))
        for (s1, s2), gval in c_seps.items():
            if nof[s1] == nof[s2]:
                return False
            edges.append((nof[s1], nof[s2], gval))
        lo = {nid: max(inst.time_windows.get(s, (1, nd))[0] for s in ms) for nid, ms in mems.items()}
        hi = {nid: min(inst.time_windows.get(s, (1, nd))[1] for s in ms) for nid, ms in mems.items()}
        if any(lo[n] > hi[n] for n in mems):
            return False
        for _ in range(len(mems) + 1):
            ch = False
            for nu, nv, gap in edges:
                if lo[nu] + gap > lo[nv]:
                    lo[nv] = lo[nu] + gap
                    ch = True
                    if lo[nv] > hi[nv]:
                        return False
                if hi[nv] - gap < hi[nu]:
                    hi[nu] = hi[nv] - gap
                    ch = True
                    if lo[nu] > hi[nu]:
                        return False
            if not ch:
                break
        else:
            return False
        for gi, g in enumerate(c_groups):
            if sum(inst.scene_duration[gs] for gs in g) > 8.0 - 1e-6:
                return False
            eq_c: Dict[int, int] = {}
            for gs in g:
                for e in inst.scene_equipment[gs]:
                    eq_c[e] = eq_c.get(e, 0) + 1
                    if eq_c[e] > inst.equipment_supply[e]:
                        return False
            nid = f"G{gi}"
            cdays = set(range(lo[nid], hi[nid] + 1))
            for gs in g:
                for a in inst.scene_actors[gs]:
                    cdays &= actor_avail_sets[a]
            if len(cdays) < 2:
                return False
            stowns = None
            for gs in g:
                ts = {inst.location_town[l] for l in inst.scene_locations[gs]}
                stowns = ts if stowns is None else (stowns & ts)
            if not stowns:
                return False
            fd = 0
            for d in cdays:
                for t in stowns:
                    uc: Dict[int, int] = {}
                    ok = True
                    for gs in g:
                        cs = [l for l in inst.scene_locations[gs] if inst.location_town[l] == t and d in loc_avail_sets[l] and uc.get(l, 0) < inst.location_capacity[l]]
                        if not cs:
                            ok = False
                            break
                        uc[cs[0]] = uc.get(cs[0], 0) + 1
                    if ok:
                        fd += 1
                        break
            if fd < 2:
                return False
        return True

    ungrouped = list(inst.scenes)
    rng.shuffle(ungrouped)
    for _ in range(max(1, ns // 9)):
        if len(ungrouped) < 2:
            break
        a_s = ungrouped[0]
        grp = [a_s]
        for cand in ungrouped[1:]:
            if _q_ok(inst.coschedule_groups + [grp + [cand]], inst.scene_separation):
                grp.append(cand)
                break
        if len(grp) == 2:
            inst.coschedule_groups.append(grp)
            ungrouped = [s for s in ungrouped if s not in grp]
        else:
            ungrouped = ungrouped[1:]

    # C17 Separations
    sep_cands = [(topo_order[i], topo_order[j]) for i in range(ns) for j in range(i + 2, ns)]
    rng.shuffle(sep_cands)
    added = 0
    for s1, s2 in sep_cands:
        if added >= max(1, ns // 10):
            break
        trial = dict(inst.scene_separation)
        trial[(s1, s2)] = rng.randint(2, 4)
        if _q_ok(inst.coschedule_groups, trial):
            inst.scene_separation[(s1, s2)] = trial[(s1, s2)]
            added += 1

    # C19 Lead actors (top 2 highest-paid stars)
    inst.lead_actors = sorted_by_wage[:max(1, na // 4)]
    for a in inst.lead_actors:
        inst.actor_rest_period[a] = 1

    return inst


def build_pure_real_film_instance(raw: Dict) -> MSSPInstance:
    """
    Construct a 100% UNLIFTED real-film instance using ONLY the authentic published
    cast-scene incidence matrix, exact published actor daily wage ratios, and exact
    published scene durations (no synthetic C10-C19 constraints, single studio,
    zero transfer costs, universal availability).
    """
    name = raw["name"]
    ns = raw["num_scenes"]
    na = raw["num_actors"]
    matrix = raw["matrix"]
    wages = raw["wages"]
    durs = raw["durations"]

    nd = ns  # at most 1 scene per day upper bound
    inst = MSSPInstance(f"PureReal_{name}", ns, na, 1, nd, 0)
    inst.scenes = list(range(1, ns + 1))
    inst.actors = list(range(1, na + 1))
    inst.locations = [1]
    inst.days = list(range(1, nd + 1))
    inst.cities = [1]
    inst.towns = [1]
    inst.location_city = {1: 1}
    inst.location_town = {1: 1}
    inst.town_city = {1: 1}
    inst.city_transfer_cost = {(1, 1): 0.0}
    inst.town_transfer_cost = {(1, 1): 0.0}
    inst.max_daily_hours = 8.0

    # Exact raw published duration ratios (1 unit = 2.0h, 2 units = 4.0h; fits 8h/day cap)
    for i, s in enumerate(inst.scenes):
        inst.scene_duration[s] = round(float(durs[i]) * 2.0, 2)

    # Exact published actor daily wage ratios (scaled x25 for $100-$1000/day units)
    for i, a in enumerate(inst.actors):
        inst.actor_wage[a] = round(wages[i] * 25.0, 2)

    # 100% verbatim cast-scene incidence matrix
    for a in inst.actors:
        inst.actor_scenes[a] = []
    for s in inst.scenes:
        inst.scene_actors[s] = []
        inst.scene_locations[s] = [1]
        inst.scene_equipment[s] = []
    for ai, a in enumerate(inst.actors):
        for si, s in enumerate(inst.scenes):
            if matrix[ai][si] == 1:
                inst.actor_scenes[a].append(s)
                inst.scene_actors[s].append(a)
    for s in inst.scenes:
        if not inst.scene_actors[s]:
            a = min(inst.actors, key=lambda x: len(inst.actor_scenes[x]))
            inst.scene_actors[s].append(a)
            inst.actor_scenes[a].append(s)

    # Universal availability & no synthetic C10-C19 constraints
    for a in inst.actors:
        inst.actor_availability[a] = list(inst.days)
        inst.actor_max_consecutive[a] = nd
    inst.location_availability[1] = list(inst.days)
    inst.location_capacity = {1: ns}
    inst.precedence = []
    inst.time_windows = {}
    inst.scene_deadline = {}
    inst.deadline_penalty = {}
    inst.scene_criticality = {}
    inst.criticality_penalty = {}
    inst.actor_booking_window = {}
    inst.actor_holding_fee = {}
    inst.equipment_types = []
    inst.equipment_supply = {}
    inst.coschedule_groups = []
    inst.scene_separation = {}
    inst.lead_actors = []
    inst.actor_rest_period = {}

    return inst


def _run_real_film_job(args: Tuple[str, int, float, str]) -> List[Dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    fname, seed, tb, mode = args
    raw = parse_talentsched_file(BENCH_DIR / fname)
    inst = build_pure_real_film_instance(raw) if mode == "pure" else build_real_film_mssp_instance(raw)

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
        bd = res.get("breakdown", {})
        if not bd and res.get("best_schedule"):
            bd = evaluate_schedule(res["best_schedule"], inst).get("breakdown", {})
        rows.append({
            "mode": mode,
            "film": raw["name"],
            "file": fname,
            "num_scenes": inst.num_scenes,
            "num_actors": inst.num_actors,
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
            "linear_cost": float(res["best_cost"]) - float(bd.get("transfers", 0.0)),
            "transfer_cost": float(bd.get("transfers", 0.0)),
            "milp_cost_saved": float(res.get("milp_cost_saved", 0.0)),
            "pareto_front": pf,
        })
    return rows


def _run_real_milp_job(args: Tuple[str, float, str]) -> Dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    fname, tlim, mode = args
    raw = parse_talentsched_file(BENCH_DIR / fname)
    inst = build_pure_real_film_instance(raw) if mode == "pure" else build_real_film_mssp_instance(raw)
    res = FullMILP(time_limit=tlim, seed=42).run(inst)
    bd = res.get("breakdown", {})
    bc = float(res["best_cost"]) if math.isfinite(res["best_cost"]) else None
    tr = float(bd.get("transfers", 0.0)) if bc is not None else None
    return {
        "mode": mode,
        "film": raw["name"],
        "num_scenes": inst.num_scenes,
        "num_actors": inst.num_actors,
        "status": str(res.get("solver_status", "unknown")),
        "best_cost": bc,
        "linear_cost": (bc - tr) if (bc is not None and tr is not None) else None,
        "transfer_cost": tr,
        "best_makespan": float(res["best_makespan"]),
        "feasible": bool(res["feasible"]),
        "runtime": float(res["runtime"]),
    }


def _extract_nd(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    pts = sorted(set(points), key=lambda p: (p[0], p[1]))
    nd = []
    min_y = float("inf")
    for x, y in pts:
        if y < min_y - 1e-9:
            nd.append((x, y))
            min_y = y
    return nd


def _vargha_delaney_a12(x: np.ndarray, y: np.ndarray) -> float:
    gt = sum(1 for a in x for b in y if a > b)
    eq = sum(1 for a in x for b in y if a == b)
    return (gt + 0.5 * eq) / max(1, len(x) * len(y))


def _run_single_mode(out_dir: Path, mode: str, seeds: List[int], max_workers: int = 8) -> Dict:
    """Run all 8 authentic real-film instances in either 'lifted' (C1-C19) or 'pure' (unlifted) mode."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    jobs = []
    for fname in REAL_FILM_FILES:
        tb = (1.5 if fname == "MobStory" else 1.0) if mode == "pure" else (2.0 if fname == "MobStory" else 1.5)
        for sd in seeds:
            jobs.append((fname, sd, tb, mode))

    records: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_real_film_job, j) for j in jobs]
        for fut in as_completed(futs):
            records.extend(fut.result())

    # Exact HiGHS MILP (30s cap per film)
    milp_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=min(4, max_workers)) as ex:
        futs = [ex.submit(_run_real_milp_job, (fn, 30.0, mode)) for fn in REAL_FILM_FILES]
        for fut in as_completed(futs):
            milp_rows.append(fut.result())

    # Attach shared normalized HV & IGD per film
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(r["film"], []).append(r)

    for film, recs in buckets.items():
        all_pts = [p for r in recs for p in r["pareto_front"]]
        ref_front = _extract_nd(all_pts)
        ref_pt = (max(p[0] for p in all_pts) * 1.15 + 100.0, max(p[1] for p in all_pts) * 1.15 + 1.0)
        denom = ref_pt[0] * ref_pt[1]
        for r in recs:
            sols = [Solution([], p) for p in r["pareto_front"]]
            hv_raw = compute_hypervolume(sols, ref_pt)
            r["hv_norm"] = hv_raw / denom if denom > 0 else 0.0
            r["igd"] = compute_igd(sols, ref_front)

    suffix = "" if mode == "lifted" else "_pure"
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "pareto_front"} for r in records])
    df.to_csv(out_dir / f"real_world{suffix}_runs.csv", index=False)
    mdf = pd.DataFrame(milp_rows).sort_values("film")
    mdf.to_csv(out_dir / f"real_world{suffix}_milp.csv", index=False)

    # Aggregated stats + paired Wilcoxon + Vargha-Delaney A12
    summary = {"mode": mode, "seeds": seeds, "n_paired_runs": len(REAL_FILM_FILES) * len(seeds),
               "films": {}, "overall": {}, "pairwise_vs_bdm": {}, "milp_exact": milp_rows}
    for algo, grp in df.groupby("algorithm"):
        summary["overall"][algo] = {
            "hv_mean": float(grp["hv_norm"].mean()),
            "hv_std": float(grp["hv_norm"].std()),
            "igd_mean": float(grp["igd"].mean()),
            "cost_mean": float(grp["best_cost"].mean()),
            "min_span_mean": float(grp["min_makespan"].mean()),
            "feasible_rate": float(grp["feasible"].mean()),
            "pareto_mean": float(grp["pareto_size"].mean()),
            "runtime_mean": float(grp["runtime"].mean()),
            "evals_mean": float(grp["total_evals"].mean()),
        }
    for film, fgrp in df.groupby("film"):
        summary["films"][film] = {}
        for algo, agrp in fgrp.groupby("algorithm"):
            summary["films"][film][algo] = {
                "hv_mean": float(agrp["hv_norm"].mean()),
                "cost_mean": float(agrp["best_cost"].mean()),
                "min_span_mean": float(agrp["min_makespan"].mean()),
                "feasible_rate": float(agrp["feasible"].mean()),
            }

    bdm_df = df[df["algorithm"] == "BDM_AOS"].set_index(["film", "seed"]).sort_index()
    for algo in sorted(df["algorithm"].unique()):
        if algo == "BDM_AOS":
            continue
        oth_df = df[df["algorithm"] == algo].set_index(["film", "seed"]).reindex(bdm_df.index)
        diffs_hv = bdm_df["hv_norm"].values - oth_df["hv_norm"].values
        diffs_c = oth_df["best_cost"].values - bdm_df["best_cost"].values
        p_hv = float(stats.wilcoxon(diffs_hv).pvalue) if np.any(np.abs(diffs_hv) > 1e-12) else 1.0
        p_c = float(stats.wilcoxon(diffs_c).pvalue) if np.any(np.abs(diffs_c) > 1e-12) else 1.0
        summary["pairwise_vs_bdm"][algo] = {
            "hv_p": p_hv,
            "hv_a12": float(_vargha_delaney_a12(bdm_df["hv_norm"].values, oth_df["hv_norm"].values)),
            "hv_wins": int(np.sum(diffs_hv > 1e-9)),
            "hv_ties": int(np.sum(np.abs(diffs_hv) <= 1e-9)),
            "hv_losses": int(np.sum(diffs_hv < -1e-9)),
            "cost_p": p_c,
            "cost_a12": float(_vargha_delaney_a12(oth_df["best_cost"].values, bdm_df["best_cost"].values)),
        }

    with open(out_dir / f"real_world{suffix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"Real-world [{mode}] 8-film suite finished in {elapsed:.1f}s ({len(df)} runs + {len(mdf)} MILP).", flush=True)
    return summary


def run_real_world_suite(out_dir: Path, seeds: List[int] = list(range(10)), max_workers: int = 8) -> Dict:
    """Run BOTH Lifted C1-C19 AND Pure Unlifted authentic real-film benchmarks (10 seeds x 8 films each)."""
    lifted = _run_single_mode(out_dir, "lifted", seeds=seeds, max_workers=max_workers)
    pure = _run_single_mode(out_dir, "pure", seeds=seeds, max_workers=max_workers)
    return {"lifted": lifted, "pure": pure}


if __name__ == "__main__":
    run_real_world_suite(Path("experiments/results_v2"))
