"""
Canonical 19-Constraint MSSP Evaluator & Bi-Objective Cost-Aware Decoder.

Provides:
  1. evaluate_schedule(schedule, inst): exact mathematical evaluation of
     Eq. (1)-(2) (cost f1, makespan f2) and explicit feasibility verification
     across all 19 constraint families (C1-C19). Shared by ALL algorithms
     (exact MILP, metaheuristics, and matheuristics) for 100% fair comparison.
  2. repair_scene_order(order, inst): lightweight topological & co-scheduling
     order repair preserving relative preference order.
  3. decode_schedule(scene_order, inst, lam=0.0, mode="cost_aware"):
     - mode="cost_aware": Bi-objective cost-vs-makespan decoder parameterized by
       lam in [0, 1] (lam=0 minimizes marginal cost including actor reuse,
       holding-fee savings, transfer cost, deadlines, and criticality; lam=1
       minimizes makespan). Produces genuine 2D Pareto fronts.
     - mode="greedy_earliest": Legacy earliest-feasible-day greedy decoder
       (retained for ablation BDM-GreedyDec).
"""

import bisect
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict, deque
from .data_generator import MSSPInstance


PENALTY_PER_VIOLATION = 10000.0


def evaluate_schedule(schedule: Dict[int, Dict], inst: MSSPInstance) -> Dict:
    """
    Exact, chronological evaluation of a schedule against Eq. (1)-(2) and C1-C19.

    Args:
        schedule: {scene_id: {"day": int, "location": int, ...}}
        inst: MSSPInstance

    Returns:
        dict with:
            cost: total penalized cost (base_cost + 10000 * total_violations)
            base_cost: true objective f1 without violation penalty
            makespan: f2 = max_day - min_day + 1
            violations: dict of constraint_id -> count
            total_violations: int
            feasible: bool (total_violations == 0)
            breakdown: dict of cost components
    """
    violations: Dict[str, int] = defaultdict(int)

    # C1: every scene scheduled exactly once within planning horizon
    for s in inst.scenes:
        if s not in schedule:
            violations["C1_missing_scene"] += 1
        else:
            d = schedule[s]["day"]
            if d < 1 or d > inst.num_days:
                violations["C1_invalid_day"] += 1

    day_scenes: Dict[int, List[int]] = defaultdict(list)
    day_hours: Dict[int, float] = defaultdict(float)
    actor_days: Dict[int, Set[int]] = defaultdict(set)
    day_towns: Dict[int, Set[int]] = defaultdict(set)
    day_equip: Dict[Tuple[int, int], int] = defaultdict(int)
    day_loc_count: Dict[Tuple[int, int], int] = defaultdict(int)

    deadline_cost = 0.0
    crit_cost = 0.0

    for s, info in schedule.items():
        d = info["day"]
        loc = info.get("location")
        dur = inst.scene_duration.get(s, 2.0)
        actors = inst.scene_actors.get(s, [])
        compat_locs = inst.scene_locations.get(s, [])

        day_scenes[d].append(s)
        day_hours[d] += dur

        # C2: location compatibility
        if compat_locs and loc not in compat_locs:
            violations["C2_location_compat"] += 1

        # C4: time window
        tw = inst.time_windows.get(s)
        if tw and not (tw[0] <= d <= tw[1]):
            violations["C4_time_window"] += 1

        # C6: actor availability
        for a in actors:
            avail = inst.actor_availability.get(a, inst.days)
            if d not in avail:
                violations["C6_actor_avail"] += 1
            actor_days[a].add(d)

        # C7: location availability
        if loc is not None:
            loc_avail = inst.location_availability.get(loc, inst.days)
            if d not in loc_avail:
                violations["C7_loc_avail"] += 1
            town = inst.location_town.get(loc)
            if town is not None:
                day_towns[d].add(town)
            day_loc_count[(loc, d)] += 1

        # C14: equipment usage
        for e in getattr(inst, "scene_equipment", {}).get(s, []):
            day_equip[(e, d)] += 1

        # Deadline penalty (objective term iii)
        if s in inst.scene_deadline:
            dl = inst.scene_deadline[s]
            if d > dl:
                deadline_cost += inst.deadline_penalty.get(s, 100.0) * (d - dl)

        # Criticality-weighted utilization (objective term iv)
        if loc is not None:
            kl = inst.location_criticality.get(loc, 1.0)
            if kl > 0:
                crit_cost += 1.0 / kl
        for a in actors:
            ka = inst.actor_criticality.get(a, 1.0)
            if ka > 0:
                crit_cost += 1.0 / ka

    # C3: precedence
    for pre, post in inst.precedence:
        if pre in schedule and post in schedule:
            if schedule[pre]["day"] >= schedule[post]["day"]:
                violations["C3_precedence"] += 1

    # C5: daily shooting capacity (<= 8.0 hours)
    for d, hrs in day_hours.items():
        if hrs > 8.0 + 1e-6:
            violations["C5_daily_capacity"] += 1

    # C11: town uniqueness per day
    active_day_town: Dict[int, int] = {}
    for d, towns in day_towns.items():
        if len(towns) > 1:
            violations["C11_town_unique"] += len(towns) - 1
        if towns:
            active_day_town[d] = next(iter(towns))

    # C12: town continuity across consecutive active days (d and d+1)
    for d, town in active_day_town.items():
        if (d + 1) in active_day_town and active_day_town[d + 1] != town:
            violations["C12_town_continuity"] += 1

    # C13: actor consecutive working days
    for a, days_set in actor_days.items():
        max_c = inst.actor_max_consecutive.get(a, 99)
        sorted_d = sorted(days_set)
        run = 1
        for i in range(1, len(sorted_d)):
            if sorted_d[i] == sorted_d[i - 1] + 1:
                run += 1
                if run > max_c:
                    violations["C13_actor_consec"] += 1
            else:
                run = 1

    # C14: equipment capacity
    equip_supply = getattr(inst, "equipment_supply", {})
    for (e, d), cnt in day_equip.items():
        sup = equip_supply.get(e, 999)
        if cnt > sup:
            violations["C14_equipment"] += cnt - sup

    # C16: mandatory co-scheduling groups
    for grp in getattr(inst, "coschedule_groups", []):
        grp_days = {schedule[s]["day"] for s in grp if s in schedule}
        if len(grp_days) > 1:
            violations["C16_coschedule"] += len(grp_days) - 1

    # C17: minimum scene separation
    for (si, sj), delta in getattr(inst, "scene_separation", {}).items():
        if si in schedule and sj in schedule:
            if schedule[sj]["day"] - schedule[si]["day"] < delta:
                violations["C17_separation"] += 1

    # C18: location concurrency capacity
    loc_cap = getattr(inst, "location_capacity", {})
    for (loc, d), cnt in day_loc_count.items():
        cap = loc_cap.get(loc, 999)
        if cnt > cap:
            violations["C18_loc_concurrency"] += cnt - cap

    # C19: lead actor rest periods
    lead_actors = getattr(inst, "lead_actors", [])
    rest_periods = getattr(inst, "actor_rest_period", {})
    for a in lead_actors:
        days_set = actor_days.get(a, set())
        if not days_set:
            continue
        max_c = inst.actor_max_consecutive.get(a, 5)
        r_a = rest_periods.get(a, 1)
        win = max_c + r_a
        min_d, max_d = min(days_set), max(days_set)
        for d_start in range(min_d, max_d + 1):
            worked = sum(1 for dd in range(d_start, d_start + win) if dd in days_set)
            if worked > max_c:
                violations["C19_lead_rest"] += 1
                break  # count once per lead actor window violation

    # Objective term (i): actor daily wages
    wage_cost = 0.0
    for a, days_set in actor_days.items():
        wage_cost += inst.actor_wage.get(a, 0.0) * len(days_set)

    # Objective term (ii): chronological hierarchical location transfer cost
    transfer_cost = 0.0
    sorted_active_days = sorted(day_scenes.keys())
    prev_loc = None
    for d in sorted_active_days:
        # Order scenes within day deterministically by scene id
        for s in sorted(day_scenes[d]):
            loc = schedule[s].get("location")
            if prev_loc is not None and loc is not None and prev_loc != loc:
                transfer_cost += inst.transfer_cost.get((prev_loc, loc), 0.0)
            if loc is not None:
                prev_loc = loc

    # Objective term (v): C15 holding fees for booked actors idle in window
    holding_cost = 0.0
    booking_windows = getattr(inst, "actor_booking_window", {})
    holding_fees = getattr(inst, "actor_holding_fee", {})
    for a, (bw_start, bw_end) in booking_windows.items():
        h_a = holding_fees.get(a, 0.0)
        if h_a > 0:
            worked = actor_days.get(a, set())
            idle_days = sum(1 for d in range(bw_start, bw_end + 1) if d not in worked)
            holding_cost += h_a * idle_days

    base_cost = wage_cost + transfer_cost + deadline_cost + crit_cost + holding_cost
    total_violations = sum(violations.values())
    total_cost = base_cost + PENALTY_PER_VIOLATION * total_violations

    if schedule:
        days_used = [v["day"] for v in schedule.values()]
        makespan = float(max(days_used) - min(days_used) + 1)
    else:
        makespan = float(inst.num_days)

    return {
        "cost": total_cost,
        "base_cost": base_cost,
        "makespan": makespan,
        "violations": dict(violations),
        "total_violations": total_violations,
        "feasible": total_violations == 0,
        "breakdown": {
            "wages": wage_cost,
            "transfers": transfer_cost,
            "deadlines": deadline_cost,
            "criticality": crit_cost,
            "holding_fees": holding_cost,
            "penalty": PENALTY_PER_VIOLATION * total_violations,
        },
    }


class InstanceCache:
    """Precomputed fast lookup structures for an MSSPInstance to accelerate decoding."""

    def __init__(self, inst: MSSPInstance):
        self.inst = inst
        self.all_days = set(inst.days)
        self.actor_avail_set = {
            a: set(inst.actor_availability.get(a, inst.days))
            for a in inst.actors
        }
        self.loc_avail_set = {
            l: set(inst.location_availability.get(l, inst.days))
            for l in inst.locations
        }
        self.lead_set = set(getattr(inst, "lead_actors", []))
        self.rest_period = getattr(inst, "actor_rest_period", {})
        self.equip_supply = getattr(inst, "equipment_supply", {})
        self.scene_equip = getattr(inst, "scene_equipment", {})
        self.loc_cap = getattr(inst, "location_capacity", {})
        self.booking_win = getattr(inst, "actor_booking_window", {})
        self.holding_fee = getattr(inst, "actor_holding_fee", {})

        # Precompute precedence maps
        self.preds: Dict[int, List[int]] = defaultdict(list)
        self.succs: Dict[int, List[int]] = defaultdict(list)
        for pre, post in inst.precedence:
            self.preds[post].append(pre)
            self.succs[pre].append(post)

        # Precompute separation maps (si before sj by >= delta)
        self.sep_preds: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.sep_succs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (si, sj), delta in getattr(inst, "scene_separation", {}).items():
            self.sep_preds[sj].append((si, delta))
            self.sep_succs[si].append((sj, delta))

        # Precompute co-scheduling groups: scene -> group list, and shared towns
        self.scene_to_group: Dict[int, List[int]] = {}
        self.group_allowed_towns: Dict[int, Optional[Set[int]]] = {}
        for grp in getattr(inst, "coschedule_groups", []):
            towns = None
            for gs in grp:
                gt = {inst.location_town.get(l) for l in inst.scene_locations.get(gs, [])
                      if l in inst.location_town}
                towns = gt if towns is None else (towns & gt)
            allowed = towns if towns else None
            for gs in grp:
                self.scene_to_group[gs] = list(grp)
                self.group_allowed_towns[gs] = allowed

        # Precompute static valid days per scene (actor avail + time window + some loc avail)
        self.scene_valid_days: Dict[int, List[int]] = {}
        self.scene_day_locs: Dict[Tuple[int, int], List[int]] = {}
        for s in inst.scenes:
            actors = inst.scene_actors.get(s, [])
            locs = inst.scene_locations.get(s, [])
            tw = inst.time_windows.get(s)
            lo = tw[0] if tw else 1
            hi = tw[1] if tw else inst.num_days
            vdays = []
            for d in range(lo, hi + 1):
                if all(d in self.actor_avail_set[a] for a in actors):
                    avail_locs = [l for l in locs if d in self.loc_avail_set[l]]
                    if avail_locs:
                        vdays.append(d)
                        self.scene_day_locs[(s, d)] = avail_locs
            self.scene_valid_days[s] = vdays

        # Average daily cost scale for normalizing makespan weight in bi-objective scoring
        avg_wage = sum(inst.actor_wage.values()) / max(1, len(inst.actor_wage))
        self.span_scale = max(500.0, avg_wage * 2.5)


_INSTANCE_CACHES: Dict[int, InstanceCache] = {}


def get_instance_cache(inst: MSSPInstance) -> InstanceCache:
    key = id(inst)
    if key not in _INSTANCE_CACHES:
        _INSTANCE_CACHES[key] = InstanceCache(inst)
    return _INSTANCE_CACHES[key]


def repair_scene_order(scene_order: List[int], cache: InstanceCache) -> List[int]:
    """
    Lightweight priority-preserving topological sort on the C16 co-scheduling
    quotient DAG (precedence + separation) so every predecessor and separation
    source is scheduled before its successor and co-scheduled bundle.
    """
    import heapq
    pos = {s: i for i, s in enumerate(scene_order)}

    # Group scenes into co-scheduled super-nodes (each non-grouped scene is its own unit)
    unit_of: Dict[int, int] = {}
    unit_members: Dict[int, List[int]] = {}
    uid = 0
    visited: Set[int] = set()
    for s in scene_order:
        if s in visited:
            continue
        grp = cache.scene_to_group.get(s)
        members = sorted((m for m in grp if m in pos), key=lambda m: pos[m]) if grp else [s]
        unit_members[uid] = members
        for m in members:
            unit_of[m] = uid
            visited.add(m)
        uid += 1

    unit_pos = {u: min(pos[m] for m in ms) for u, ms in unit_members.items()}
    in_deg = {u: 0 for u in unit_members}
    adj: Dict[int, List[int]] = defaultdict(list)

    seen_edges = set()
    for pre, post in cache.inst.precedence:
        if pre in unit_of and post in unit_of:
            u, v = unit_of[pre], unit_of[post]
            if u != v and (u, v) not in seen_edges:
                seen_edges.add((u, v))
                adj[u].append(v)
                in_deg[v] += 1

    for (si, sj) in getattr(cache.inst, "scene_separation", {}).keys():
        if si in unit_of and sj in unit_of:
            u, v = unit_of[si], unit_of[sj]
            if u != v and (u, v) not in seen_edges:
                seen_edges.add((u, v))
                adj[u].append(v)
                in_deg[v] += 1

    heap = [(unit_pos[u], u) for u in unit_members if in_deg[u] == 0]
    heapq.heapify(heap)
    ordered: List[int] = []
    placed_units: Set[int] = set()
    while heap:
        _, u = heapq.heappop(heap)
        placed_units.add(u)
        ordered.extend(unit_members[u])
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, (unit_pos[v], v))

    if len(placed_units) < len(unit_members):
        for u in sorted(unit_members.keys(), key=lambda x: unit_pos[x]):
            if u not in placed_units:
                ordered.extend(unit_members[u])
    return ordered


def decode_schedule(
    scene_order: List[int],
    inst: MSSPInstance,
    lam: float = 0.0,
    mode: str = "cost_aware",
) -> Tuple[float, float, Dict[int, Dict], Dict]:
    """
    Decode a scene permutation into a complete schedule and evaluate via canonical
    evaluate_schedule().

    Args:
        scene_order: ordered list of all scenes
        inst: MSSPInstance
        lam: trade-off weight in [0, 1] (0 = minimize cost, 1 = minimize makespan)
        mode: "cost_aware" (bi-objective scoring + co-schedule bundling + topo repair)
              or "greedy_earliest" (original earliest-feasible-day decoder)

    Returns:
        (total_cost, makespan, schedule, eval_info)
    """
    cache = get_instance_cache(inst)

    if mode in ("greedy", "greedy_earliest"):
        return _decode_greedy_earliest(scene_order, inst, cache)

    # Cost-aware bi-objective decoding
    ordered = repair_scene_order(scene_order, cache)

    schedule: Dict[int, Dict] = {}
    day_hours: Dict[int, float] = defaultdict(float)
    actor_days: Dict[int, Set[int]] = defaultdict(set)
    day_town: Dict[int, int] = {}
    day_equip: Dict[Tuple[int, int], int] = defaultdict(int)
    day_loc_count: Dict[Tuple[int, int], int] = defaultdict(int)
    day_last_loc: Dict[int, int] = {}
    active_days_sorted: List[int] = []  # keep track of max/min day
    cur_min_day = inst.num_days + 1
    cur_max_day = 0

    def _town_cont_ok(d: int, town: Optional[int]) -> bool:
        if town is None:
            return True
        t_prev = day_town.get(d - 1)
        if t_prev is not None and t_prev != town:
            return False
        t_next = day_town.get(d + 1)
        if t_next is not None and t_next != town:
            return False
        return True

    def _consec_and_rest_ok(actor: int, d: int) -> bool:
        worked = actor_days[actor]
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
            # Check all windows of length win that include day d
            for start_w in range(d - win + 1, d + 1):
                cnt = 1  # day d itself
                for dd in range(start_w, start_w + win):
                    if dd != d and dd in worked:
                        cnt += 1
                if cnt > max_c:
                    return False
        return True

    def _neighbor_loc(d: int) -> Tuple[Optional[int], Optional[int]]:
        """Find nearest active day <= d and nearest active day > d via O(log D) bisect."""
        if d in day_last_loc:
            return day_last_loc[d], None
        if not active_days_sorted:
            return None, None
        pos = bisect.bisect_left(active_days_sorted, d)
        prev_loc = day_last_loc[active_days_sorted[pos - 1]] if pos > 0 else None
        next_loc = day_last_loc[active_days_sorted[pos]] if pos < len(active_days_sorted) else None
        return prev_loc, next_loc

    def _place_scene(s: int, d: int, loc: int):
        nonlocal cur_min_day, cur_max_day
        dur = inst.scene_duration.get(s, 2.0)
        actors = inst.scene_actors.get(s, [])
        schedule[s] = {"day": d, "location": loc, "actors": actors, "duration": dur}
        day_hours[d] += dur
        for a in actors:
            actor_days[a].add(d)
        if loc is not None:
            town = inst.location_town.get(loc)
            if town is not None and d not in day_town:
                day_town[d] = town
            day_loc_count[(loc, d)] += 1
            day_last_loc[d] = loc
        for e in cache.scene_equip.get(s, []):
            day_equip[(e, d)] += 1
        pos = bisect.bisect_left(active_days_sorted, d)
        if pos >= len(active_days_sorted) or active_days_sorted[pos] != d:
            active_days_sorted.insert(pos, d)
        if d < cur_min_day:
            cur_min_day = d
        if d > cur_max_day:
            cur_max_day = d

    def _scene_bounds(s: int) -> Tuple[int, int]:
        lo, hi = 1, inst.num_days
        tw = inst.time_windows.get(s)
        if tw:
            lo = max(lo, tw[0])
            hi = min(hi, tw[1])
        for pre in cache.preds.get(s, ()):
            if pre in schedule:
                lo = max(lo, schedule[pre]["day"] + 1)
        for post in cache.succs.get(s, ()):
            if post in schedule:
                hi = min(hi, schedule[post]["day"] - 1)
        for si, delta in cache.sep_preds.get(s, ()):
            if si in schedule:
                lo = max(lo, schedule[si]["day"] + delta)
        for sj, delta in cache.sep_succs.get(s, ()):
            if sj in schedule:
                hi = min(hi, schedule[sj]["day"] - delta)
        return lo, hi

    lam_clamped = max(0.0, min(1.0, lam))
    cost_w = 1.0 - lam_clamped
    span_w = lam_clamped * cache.span_scale
    # Even at lam=0, add tiny tie-breaker preferring earlier days slightly
    tie_w = 1.5 if lam_clamped < 0.05 else 0.0

    scheduled_set: Set[int] = set()

    for scene in ordered:
        if scene in scheduled_set:
            continue

        # Bundle co-scheduling group together when first member is encountered (C16)
        grp = cache.scene_to_group.get(scene)
        bundle = [gs for gs in grp if gs not in scheduled_set] if grp else [scene]

        # If a co-scheduling member was already scheduled, pin to that day
        pinned_day = None
        if grp:
            for gs in grp:
                if gs in schedule:
                    pinned_day = schedule[gs]["day"]
                    break

        if len(bundle) == 1:
            s = bundle[0]
            dur = inst.scene_duration.get(s, 2.0)
            actors = inst.scene_actors.get(s, [])
            lo, hi = _scene_bounds(s)
            allowed_towns = cache.group_allowed_towns.get(s)
            cand_days = [pinned_day] if pinned_day is not None else [
                d for d in cache.scene_valid_days[s] if lo <= d <= hi
            ]

            best_day = None
            best_loc = None
            best_score = float("inf")

            for d in cand_days:
                if d is None or d < lo or d > hi:
                    continue
                if day_hours[d] + dur > 8.0 + 1e-6:
                    continue
                # Equipment check (C14)
                equip_ok = True
                for e in cache.scene_equip.get(s, ()):
                    if day_equip[(e, d)] >= cache.equip_supply.get(e, 999):
                        equip_ok = False
                        break
                if not equip_ok:
                    continue
                # Actor consecutive & lead rest check (C13, C19)
                if not all(_consec_and_rest_ok(a, d) for a in actors):
                    continue

                # Choose best feasible location on day d
                avail_locs = cache.scene_day_locs.get((s, d), ())
                if not avail_locs:
                    continue
                prev_loc, next_loc = _neighbor_loc(d)
                d_town = day_town.get(d)

                chosen_loc = None
                best_loc_cost = float("inf")
                for loc in avail_locs:
                    if day_loc_count[(loc, d)] >= cache.loc_cap.get(loc, 999):
                        continue
                    town = inst.location_town.get(loc)
                    if allowed_towns is not None and town not in allowed_towns:
                        continue
                    if d_town is not None and d_town != town:
                        continue
                    if d_town is None and not _town_cont_ok(d, town):
                        continue
                    # Marginal transfer cost
                    tc = 0.0
                    if prev_loc is not None:
                        tc += inst.transfer_cost.get((prev_loc, loc), 0.0)
                    if next_loc is not None:
                        tc += inst.transfer_cost.get((loc, next_loc), 0.0)
                        if prev_loc is not None:
                            tc -= inst.transfer_cost.get((prev_loc, next_loc), 0.0)
                    # C12 town-contiguity guidance: strongly prefer packing into
                    # existing same-town days or extending contiguous same-town runs
                    # rather than fragmenting the calendar into isolated town islands.
                    frag_pen = 0.0
                    if d_town is None:
                        adj_same = (day_town.get(d - 1) == town) or (day_town.get(d + 1) == town)
                        frag_pen = 120.0 if adj_same else 450.0
                    kl = inst.location_criticality.get(loc, 1.0)
                    lcost = tc + frag_pen + (1.0 / kl if kl > 0 else 0.0)
                    if lcost < best_loc_cost:
                        best_loc_cost = lcost
                        chosen_loc = loc

                if chosen_loc is None:
                    continue

                # Marginal wage + holding-fee savings (C15)
                delta_wage_hold = 0.0
                for a in actors:
                    if d not in actor_days[a]:
                        delta_wage_hold += inst.actor_wage.get(a, 0.0)
                        bw = cache.booking_win.get(a)
                        if bw and bw[0] <= d <= bw[1]:
                            # Scheduling booked actor on day d SAVES holding fee h_a!
                            delta_wage_hold -= cache.holding_fee.get(a, 0.0)

                # Deadline penalty
                dl_pen = 0.0
                if s in inst.scene_deadline and d > inst.scene_deadline[s]:
                    dl_pen = inst.deadline_penalty.get(s, 100.0) * (d - inst.scene_deadline[s])

                delta_cost = delta_wage_hold + best_loc_cost + dl_pen

                # Makespan expansion delta
                if cur_max_day == 0:
                    delta_span = float(d)
                else:
                    new_min = min(cur_min_day, d)
                    new_max = max(cur_max_day, d)
                    delta_span = float((new_max - new_min) - (cur_max_day - cur_min_day)) + 0.08 * d

                score = cost_w * delta_cost + span_w * delta_span + tie_w * d
                if score < best_score:
                    best_score = score
                    best_day = d
                    best_loc = chosen_loc

            if best_day is not None:
                _place_scene(s, best_day, best_loc)
            else:
                # Fallback placement minimizing violations
                _force_place_scene(s, inst, cache, schedule, day_hours, actor_days,
                                   day_town, day_equip, day_loc_count, _place_scene, pinned_day)
            scheduled_set.add(s)

        else:
            # Jointly place an entire co-scheduling bundle on one feasible day (C16!)
            total_dur = sum(inst.scene_duration.get(gs, 2.0) for gs in bundle)
            bundle_actors = sorted({a for gs in bundle for a in inst.scene_actors.get(gs, [])})
            bundle_equip: Dict[int, int] = defaultdict(int)
            for gs in bundle:
                for e in cache.scene_equip.get(gs, ()):
                    bundle_equip[e] += 1

            lo = max(_scene_bounds(gs)[0] for gs in bundle)
            hi = min(_scene_bounds(gs)[1] for gs in bundle)
            if pinned_day is not None:
                cand_days = [pinned_day]
            else:
                common_days = set(cache.scene_valid_days[bundle[0]])
                for gs in bundle[1:]:
                    common_days &= set(cache.scene_valid_days[gs])
                cand_days = sorted(d for d in common_days if lo <= d <= hi)

            allowed_towns = cache.group_allowed_towns.get(bundle[0])
            best_day = None
            best_locs = None
            best_score = float("inf")

            for d in cand_days:
                if day_hours[d] + total_dur > 8.0 + 1e-6:
                    continue
                if any(day_equip[(e, d)] + cnt > cache.equip_supply.get(e, 999)
                       for e, cnt in bundle_equip.items()):
                    continue
                if not all(_consec_and_rest_ok(a, d) for a in bundle_actors):
                    continue

                # Find a town where every bundle scene has an available compatible location
                d_town = day_town.get(d)
                candidate_towns = [d_town] if d_town is not None else (
                    sorted(allowed_towns) if allowed_towns else list(inst.towns)
                )
                prev_loc, next_loc = _neighbor_loc(d)

                chosen_locs = None
                best_bundle_lcost = float("inf")

                for town in candidate_towns:
                    if town is None:
                        continue
                    if d_town is None and not _town_cont_ok(d, town):
                        continue
                    temp_loc_cnt = defaultdict(int)
                    locs_assign = []
                    lcost = 0.0
                    ok = True
                    cur_prev = prev_loc
                    for gs in bundle:
                        avail_locs = [
                            lc for lc in cache.scene_day_locs.get((gs, d), ())
                            if inst.location_town.get(lc) == town
                            and (day_loc_count[(lc, d)] + temp_loc_cnt[lc]) < cache.loc_cap.get(lc, 999)
                        ]
                        if not avail_locs:
                            ok = False
                            break
                        lc_best = min(
                            avail_locs,
                            key=lambda lc: (inst.transfer_cost.get((cur_prev, lc), 0.0) if cur_prev else 0.0)
                        )
                        if cur_prev is not None:
                            lcost += inst.transfer_cost.get((cur_prev, lc_best), 0.0)
                        cur_prev = lc_best
                        temp_loc_cnt[lc_best] += 1
                        locs_assign.append(lc_best)
                    if ok:
                        if next_loc is not None and cur_prev is not None:
                            lcost += inst.transfer_cost.get((cur_prev, next_loc), 0.0)
                            if prev_loc is not None:
                                lcost -= inst.transfer_cost.get((prev_loc, next_loc), 0.0)
                        if lcost < best_bundle_lcost:
                            best_bundle_lcost = lcost
                            chosen_locs = locs_assign

                if chosen_locs is None:
                    continue

                delta_wage_hold = 0.0
                for a in bundle_actors:
                    if d not in actor_days[a]:
                        delta_wage_hold += inst.actor_wage.get(a, 0.0)
                        bw = cache.booking_win.get(a)
                        if bw and bw[0] <= d <= bw[1]:
                            delta_wage_hold -= cache.holding_fee.get(a, 0.0)

                dl_pen = 0.0
                for gs in bundle:
                    if gs in inst.scene_deadline and d > inst.scene_deadline[gs]:
                        dl_pen += inst.deadline_penalty.get(gs, 100.0) * (d - inst.scene_deadline[gs])

                delta_cost = delta_wage_hold + best_bundle_lcost + dl_pen
                if cur_max_day == 0:
                    delta_span = float(d)
                else:
                    new_min = min(cur_min_day, d)
                    new_max = max(cur_max_day, d)
                    delta_span = float((new_max - new_min) - (cur_max_day - cur_min_day)) + 0.08 * d

                score = cost_w * delta_cost + span_w * delta_span + tie_w * d
                if score < best_score:
                    best_score = score
                    best_day = d
                    best_locs = chosen_locs

            if best_day is not None:
                for gs, lc in zip(bundle, best_locs):
                    _place_scene(gs, best_day, lc)
                    scheduled_set.add(gs)
            else:
                # Fallback: place each bundle member sequentially on best available day
                fallback_day = pinned_day
                for gs in bundle:
                    _force_place_scene(gs, inst, cache, schedule, day_hours, actor_days,
                                       day_town, day_equip, day_loc_count, _place_scene, fallback_day)
                    if fallback_day is None:
                        fallback_day = schedule[gs]["day"]
                    scheduled_set.add(gs)

    ev = evaluate_schedule(schedule, inst)
    return ev["cost"], ev["makespan"], schedule, ev


def _force_place_scene(s, inst, cache, schedule, day_hours, actor_days,
                       day_town, day_equip, day_loc_count, place_fn, pinned_day=None):
    """Best-effort fallback placement when no strictly feasible day exists."""
    locs = inst.scene_locations.get(s, [])
    allowed_towns = cache.group_allowed_towns.get(s)

    if pinned_day is not None:
        d = pinned_day
    else:
        tw = inst.time_windows.get(s)
        cand_days = list(range(tw[0], tw[1] + 1)) if tw else list(inst.days)
        if not cand_days:
            cand_days = list(inst.days)

        def _pen_key(day):
            pen = 0
            if day_hours[day] + inst.scene_duration.get(s, 2.0) > 8.0 + 1e-6:
                pen += 2
            t_cur = day_town.get(day)
            if t_cur is not None and not any(inst.location_town.get(lc) == t_cur for lc in locs):
                pen += 2
            for a in inst.scene_actors.get(s, ()):
                if day not in cache.actor_avail_set[a]:
                    pen += 1
            for pre in cache.preds.get(s, ()):
                if pre in schedule and day <= schedule[pre]["day"]:
                    pen += 3
            return (pen, day_hours[day], day)

        d = min(cand_days, key=_pen_key)

    loc = locs[0] if locs else None
    t_cur = day_town.get(d)
    if t_cur is not None:
        for lc in locs:
            if inst.location_town.get(lc) == t_cur:
                loc = lc
                break
    elif allowed_towns:
        for lc in locs:
            if inst.location_town.get(lc) in allowed_towns:
                loc = lc
                break
    place_fn(s, d, loc)


def _decode_greedy_earliest(
    scene_order: List[int],
    inst: MSSPInstance,
    cache: InstanceCache,
) -> Tuple[float, float, Dict[int, Dict], Dict]:
    """Legacy earliest-feasible-day greedy decoder (for BDM-GreedyDec ablation)."""
    schedule: Dict[int, Dict] = {}
    day_hours: Dict[int, float] = defaultdict(float)
    actor_days: Dict[int, Set[int]] = defaultdict(set)
    day_town: Dict[int, int] = {}
    day_equip: Dict[Tuple[int, int], int] = defaultdict(int)
    day_loc_count: Dict[Tuple[int, int], int] = defaultdict(int)

    def _town_cont_ok(d, town):
        if town is None:
            return True
        if (d - 1) in day_town and day_town[d - 1] != town:
            return False
        if (d + 1) in day_town and day_town[d + 1] != town:
            return False
        return True

    def _consec_ok(actor, d):
        worked = actor_days[actor]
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
                cnt = 1 + sum(1 for dd in range(sw, sw + win) if dd != d and dd in worked)
                if cnt > max_c:
                    return False
        return True

    def _place(s, d, loc):
        dur = inst.scene_duration.get(s, 2.0)
        actors = inst.scene_actors.get(s, [])
        schedule[s] = {"day": d, "location": loc, "actors": actors, "duration": dur}
        day_hours[d] += dur
        for a in actors:
            actor_days[a].add(d)
        if loc is not None:
            town = inst.location_town.get(loc)
            if town is not None and d not in day_town:
                day_town[d] = town
            day_loc_count[(loc, d)] += 1
        for e in cache.scene_equip.get(s, ()):
            day_equip[(e, d)] += 1

    for scene in scene_order:
        dur = inst.scene_duration.get(scene, 2.0)
        actors = inst.scene_actors.get(scene, [])
        allowed_towns = cache.group_allowed_towns.get(scene)
        placed = False

        # Co-schedule pin
        grp = cache.scene_to_group.get(scene)
        pinned = None
        if grp:
            for gs in grp:
                if gs in schedule:
                    pinned = schedule[gs]["day"]
                    break

        cand_days = [pinned] if pinned is not None else cache.scene_valid_days[scene]
        for d in cand_days:
            if day_hours[d] + dur > 8.0 + 1e-6:
                continue
            if not all(_consec_ok(a, d) for a in actors):
                continue
            if any(day_equip[(e, d)] >= cache.equip_supply.get(e, 999)
                   for e in cache.scene_equip.get(scene, ())):
                continue
            if any(pre in schedule and d <= schedule[pre]["day"] for pre in cache.preds.get(scene, ())):
                continue
            if any(post in schedule and schedule[post]["day"] <= d for post in cache.succs.get(scene, ())):
                continue
            if any(si in schedule and d - schedule[si]["day"] < delta
                   for si, delta in cache.sep_preds.get(scene, ())):
                continue
            if any(sj in schedule and schedule[sj]["day"] - d < delta
                   for sj, delta in cache.sep_succs.get(scene, ())):
                continue

            avail_locs = cache.scene_day_locs.get((scene, d), ())
            d_town = day_town.get(d)
            chosen_loc = None
            for lc in avail_locs:
                if day_loc_count[(lc, d)] >= cache.loc_cap.get(lc, 999):
                    continue
                town = inst.location_town.get(lc)
                if allowed_towns is not None and town not in allowed_towns:
                    continue
                if d_town is not None and d_town != town:
                    continue
                if d_town is None and not _town_cont_ok(d, town):
                    continue
                chosen_loc = lc
                break

            if chosen_loc is not None:
                _place(scene, d, chosen_loc)
                placed = True
                break

        if not placed:
            _force_place_scene(scene, inst, cache, schedule, day_hours, actor_days,
                               day_town, day_equip, day_loc_count, _place, pinned)

    ev = evaluate_schedule(schedule, inst)
    return ev["cost"], ev["makespan"], schedule, ev
