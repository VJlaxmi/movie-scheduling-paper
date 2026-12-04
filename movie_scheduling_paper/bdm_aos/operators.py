"""
Novel Problem-Specific Genetic Operators for MSSP

Includes standard operators (PMX, OX, swap) and two novel operators:
1. Location-Aware Crossover (LAX)
2. Actor-Continuity Mutation (ACM)
"""

import random
from typing import List, Tuple, Dict, Set
from .data_generator import MSSPInstance


# ===================================================================
#  Standard Operators (for baseline GA and ablation)
# ===================================================================

def pmx_crossover(p1: List[int], p2: List[int]) -> Tuple[List[int], List[int]]:
    """Partially Mapped Crossover."""
    size = len(p1)
    if size < 3:
        return p1[:], p2[:]
    start, end = sorted(random.sample(range(size), 2))
    c1 = [-1] * size
    c2 = [-1] * size
    c1[start:end] = p1[start:end]
    c2[start:end] = p2[start:end]
    mapping1 = dict(zip(p1[start:end], p2[start:end]))
    mapping2 = dict(zip(p2[start:end], p1[start:end]))
    for i in range(size):
        if c1[i] == -1:
            val = p2[i]
            while val in mapping1:
                val = mapping1[val]
            c1[i] = val
        if c2[i] == -1:
            val = p1[i]
            while val in mapping2:
                val = mapping2[val]
            c2[i] = val
    return c1, c2


def ox_crossover(p1: List[int], p2: List[int]) -> Tuple[List[int], List[int]]:
    """Order Crossover."""
    size = len(p1)
    if size < 3:
        return p1[:], p2[:]
    start, end = sorted(random.sample(range(size), 2))
    c1 = [None] * size
    c2 = [None] * size
    c1[start:end] = p1[start:end]
    c2[start:end] = p2[start:end]
    used1 = set(c1[start:end])
    used2 = set(c2[start:end])
    idx1, idx2 = end, end
    for i in range(size):
        pos = (end + i) % size
        if p2[pos] not in used1:
            c1[idx1 % size] = p2[pos]
            used1.add(p2[pos])
            idx1 += 1
        if p1[pos] not in used2:
            c2[idx2 % size] = p1[pos]
            used2.add(p1[pos])
            idx2 += 1
    return c1, c2


def swap_mutation(individual: List[int], prob: float = 0.15) -> List[int]:
    """Swap two random positions."""
    result = individual[:]
    if random.random() < prob and len(result) >= 2:
        i, j = random.sample(range(len(result)), 2)
        result[i], result[j] = result[j], result[i]
    return result


def block_swap_mutation(individual: List[int], prob: float = 0.15) -> List[int]:
    """Swap two contiguous sub-blocks."""
    result = individual[:]
    if random.random() < prob and len(result) >= 4:
        size = len(result)
        # Pick block1
        b1_start = random.randint(0, size - 2)
        b1_len = random.randint(1, min(3, size - b1_start))
        # Pick block2 (non-overlapping)
        remaining = [i for i in range(size) if i < b1_start or i >= b1_start + b1_len]
        if remaining:
            b2_start = random.choice(remaining)
            b2_len = min(b1_len, size - b2_start)
            # Extract blocks
            block1 = result[b1_start:b1_start + b1_len]
            block2 = result[b2_start:b2_start + b2_len]
            # Swap (simple: just swap the two positions for now)
            if b1_start < b2_start:
                new = (result[:b1_start] + block2 +
                       result[b1_start + b1_len:b2_start] + block1 +
                       result[b2_start + b2_len:])
            else:
                new = (result[:b2_start] + block1 +
                       result[b2_start + b2_len:b1_start] + block2 +
                       result[b1_start + b1_len:])
            # Validate it's still a valid permutation
            if sorted(new) == sorted(result) and len(new) == len(result):
                result = new
    return result


# ===================================================================
#  Novel Operators
# ===================================================================

def location_aware_crossover(p1: List[int], p2: List[int],
                              block_locations: Dict[int, int],
                              inst: MSSPInstance) -> Tuple[List[int], List[int]]:
    """
    Town- & Location-Aware Crossover (TLAX / LAX) — Enhanced Domain Operator.

    Preserves sub-sequences where consecutive blocks share the same primary
    town (C11/C12 continuity) or primary location, minimizing inter-town and
    inter-city transfer costs.
    """
    size = len(p1)
    if size < 3:
        return p1[:], p2[:]

    def _block_town(b: int) -> int:
        loc = block_locations.get(b, -1)
        if loc in inst.location_town:
            return inst.location_town[loc]
        return loc

    def get_town_runs(perm: List[int]) -> List[Tuple[int, int]]:
        runs = []
        start = 0
        for i in range(1, len(perm)):
            if _block_town(perm[i - 1]) != _block_town(perm[i]):
                if i - start >= 2:
                    runs.append((start, i))
                start = i
        if len(perm) - start >= 2:
            runs.append((start, len(perm)))
        return runs

    def _build_child(pa: List[int], pb: List[int]) -> List[int]:
        runs = get_town_runs(pa)
        if not runs:
            return ox_crossover(pa, pb)[0]
        # Prefer longest same-town run (stochastic among top-2 to prevent premature convergence)
        runs.sort(key=lambda r: r[1] - r[0], reverse=True)
        chosen_run = runs[0] if len(runs) == 1 or random.random() < 0.7 else runs[1]
        preserved = pa[chosen_run[0]:chosen_run[1]]
        preserved_set = set(preserved)
        remaining = [b for b in pb if b not in preserved_set]
        c = remaining[:chosen_run[0]] + preserved + remaining[chosen_run[0]:]
        if len(c) != size or sorted(c) != sorted(pa):
            return ox_crossover(pa, pb)[0]
        return c

    return _build_child(p1, p2), _build_child(p2, p1)


def actor_continuity_mutation(individual: List[int],
                               block_actors: Dict[int, Set[int]],
                               inst: MSSPInstance,
                               prob: float = 0.15) -> List[int]:
    """
    Cost-Weighted Actor-Continuity Mutation (W-ACM) — Enhanced Domain Operator.

    Identifies high-cost actors (weighted by daily wage + 0.5 * holding fee)
    with large idle gaps across blocks and moves blocks together stochastically
    among the top-3 highest-cost gaps to reduce idle wages & holding fees.
    """
    result = individual[:]
    if random.random() >= prob or len(result) < 3:
        return result

    actor_positions: Dict[int, List[int]] = {}
    for pos, block_id in enumerate(result):
        for actor in block_actors.get(block_id, set()):
            actor_positions.setdefault(actor, []).append(pos)

    holding_fees = getattr(inst, "actor_holding_fee", {})
    candidates = []
    for actor, positions in actor_positions.items():
        if len(positions) < 2:
            continue
        positions.sort()
        cost_w = inst.actor_wage.get(actor, 100.0) + 0.5 * holding_fees.get(actor, 0.0)
        for i in range(len(positions) - 1):
            gap = positions[i + 1] - positions[i]
            if gap > 1:
                candidates.append((cost_w * gap, positions[i + 1], positions[i] + 1))

    if not candidates:
        return result

    candidates.sort(key=lambda x: x[0], reverse=True)
    top_k = candidates[:min(3, len(candidates))]
    _, move_from, move_to = random.choice(top_k)

    if move_from != move_to and 0 <= move_from < len(result):
        block = result.pop(move_from)
        insert_pos = min(move_to, len(result))
        result.insert(insert_pos, block)

    return result


def guided_insertion_mutation(individual: List[int],
                              block_actors: Dict[int, Set[int]] = None,
                              block_locations: Dict[int, int] = None,
                              inst: MSSPInstance = None,
                              prob: float = 0.15) -> List[int]:
    """
    Guided Block Insertion (Or-Opt-1) Mutation.

    Removes a randomly chosen block and re-inserts it adjacent to the block
    sharing the highest cast/town affinity (or random position with 30% prob
    for exploration).
    """
    result = individual[:]
    n = len(result)
    if random.random() >= prob or n < 3:
        return result

    idx = random.randrange(n)
    blk = result.pop(idx)

    if block_actors is not None and inst is not None and random.random() < 0.7:
        b_actors = block_actors.get(blk, set())
        b_loc = block_locations.get(blk, -1) if block_locations else -1
        b_town = inst.location_town.get(b_loc, -1) if b_loc in inst.location_town else -1

        best_pos = random.randrange(n)
        best_aff = -1.0
        for pos, other in enumerate(result):
            shared_a = b_actors & block_actors.get(other, set())
            aff = sum(inst.actor_wage.get(a, 100.0) for a in shared_a)
            o_loc = block_locations.get(other, -1) if block_locations else -1
            o_town = inst.location_town.get(o_loc, -1) if o_loc in inst.location_town else -1
            if o_loc == b_loc and b_loc != -1:
                aff += 1200.0
            elif o_town == b_town and b_town != -1:
                aff += 600.0
            if aff > best_aff:
                best_aff = aff
                best_pos = pos + (1 if random.random() < 0.5 else 0)
        result.insert(min(best_pos, len(result)), blk)
    else:
        insert_pos = random.randrange(len(result) + 1)
        result.insert(insert_pos, blk)

    return result


def recombine_lambda(lam1: float, lam2: float, mut_prob: float = 0.25) -> Tuple[float, float]:
    """SBX-style blend crossover + Gaussian mutation for trade-off gene lam in [0, 1]."""
    alpha = random.uniform(-0.15, 1.15)
    c1 = alpha * lam1 + (1.0 - alpha) * lam2
    c2 = alpha * lam2 + (1.0 - alpha) * lam1
    if random.random() < mut_prob:
        c1 += random.gauss(0.0, 0.14)
    if random.random() < mut_prob:
        c2 += random.gauss(0.0, 0.14)
    return max(0.0, min(1.0, c1)), max(0.0, min(1.0, c2))


# ===================================================================
#  Operator dispatcher
# ===================================================================

def apply_crossover(method: str, p1: List[int], p2: List[int],
                    block_locations: Dict[int, int] = None,
                    inst: MSSPInstance = None) -> Tuple[List[int], List[int]]:
    """Dispatch to the appropriate crossover operator."""
    if method == "pmx":
        return pmx_crossover(p1, p2)
    elif method == "ox":
        return ox_crossover(p1, p2)
    elif method == "lax":
        if block_locations and inst:
            return location_aware_crossover(p1, p2, block_locations, inst)
        return ox_crossover(p1, p2)
    else:
        return ox_crossover(p1, p2)


def apply_mutation(method: str, individual: List[int],
                   block_actors: Dict[int, Set[int]] = None,
                   inst: MSSPInstance = None,
                   prob: float = 0.15,
                   block_locations: Dict[int, int] = None) -> List[int]:
    """Dispatch to the appropriate mutation operator."""
    if method == "swap":
        return swap_mutation(individual, prob)
    elif method == "block_swap":
        return block_swap_mutation(individual, prob)
    elif method == "acm":
        if block_actors and inst:
            return actor_continuity_mutation(individual, block_actors, inst, prob)
        return swap_mutation(individual, prob)
    elif method == "insertion":
        return guided_insertion_mutation(individual, block_actors, block_locations, inst, prob)
    else:
        return swap_mutation(individual, prob)
