"""Deterministic, bounded ordering heuristics on the compiled interaction supports."""

import math
import time
from collections import deque

import numpy as np


def validate_order(order, sites):
    if not isinstance(order, (list, tuple)) or any(type(i) is not int for i in order):
        raise ValueError("MPS order must list each original site label once, separated by commas.")
    if sorted(order) != list(range(1, sites + 1)):
        raise ValueError(f"MPS order must be a permutation of site labels 1 to {sites}.")
    return list(order)


def interaction_supports(compiled):
    """Weights use coefficients times normalized local Frobenius norms."""
    norms = {
        op["name"]: float(np.linalg.norm(np.array(op["real"]) + 1j * np.array(op["imag"])))
        / math.sqrt(op["dimension"])
        for op in compiled["operators"]
    }
    supports = {}
    for term in compiled["terms"]:
        sites = tuple(sorted(op["site"] for op in term["operators"]))
        if len(sites) < 2:
            continue
        weight = abs(term["coefficient"]) * math.prod(norms[op["name"]] for op in term["operators"])
        supports[sites] = supports.get(sites, 0) + weight
    return [(sites, weight) for sites, weight in supports.items()]


def ordering_metrics(order, supports):
    positions = {site: position for position, site in enumerate(order)}
    span, cuts = 0.0, [0.0] * (len(order) - 1)
    for sites, weight in supports:
        a, b = min(positions[i] for i in sites), max(positions[i] for i in sites)
        span += weight * (b - a)
        for cut in range(a, b):
            cuts[cut] += weight
    return {"weighted_span": span, "maximum_cut_weight": max(cuts, default=0), "cut_weights": cuts}


def optimize_order(compiled, current=None, seconds=1.0):
    """Keep the best of BFS/DFS starts and local swaps; never worsen the objective."""
    size = len(compiled["graph"]["site_spins"])
    return optimize_support_order(size, interaction_supports(compiled), current, seconds)


def optimize_support_order(size, supports, current=None, seconds=1.0):
    """Shared search for physical interaction supports, including Hubbard models."""
    current = validate_order(current if current is not None else list(range(1, size + 1)), size)
    adjacency = {i: {} for i in current}
    for sites, weight in supports:
        for index, a in enumerate(sites):
            for b in sites[index + 1 :]:
                adjacency[a][b] = adjacency[a].get(b, 0) + weight
                adjacency[b][a] = adjacency[b].get(a, 0) + weight
    degree = lambda i: (len(adjacency[i]), i)
    roots = sorted(current, key=degree)[:8]
    candidates = [current]
    for root in roots:
        for depth_first in (False, True):
            seen, order = set(), []
            for start in [root] + sorted(current, key=degree):
                if start in seen:
                    continue
                queue = deque([start])
                seen.add(start)
                while queue:
                    site = queue.pop() if depth_first else queue.popleft()
                    order.append(site)
                    neighbors = sorted(
                        adjacency[site], key=lambda j: (len(adjacency[j]), -adjacency[site][j], j)
                    )
                    for neighbor in neighbors:
                        if neighbor not in seen:
                            queue.append(neighbor)
                            seen.add(neighbor)
            candidates.append(order)

    def objective(order):
        positions = {site: index for index, site in enumerate(order)}
        return sum(
            weight * (max(positions[i] for i in sites) - min(positions[i] for i in sites))
            for sites, weight in supports
        )

    best = min(candidates, key=objective)
    best_cost = objective(best)
    deadline = time.monotonic() + max(0, min(seconds, 5))
    # Prefer short swaps; bounded search keeps the UI responsive.
    improved = True
    while improved and time.monotonic() < deadline:
        improved = False
        for distance in range(1, min(size, 16)):
            for a in range(size - distance):
                if time.monotonic() >= deadline:
                    break
                trial = list(best)
                b = a + distance
                trial[a], trial[b] = trial[b], trial[a]
                cost = objective(trial)
                if cost < best_cost - 1e-12 * max(1, best_cost):
                    best, best_cost, improved = trial, cost, True
    return {
        "order": list(best),
        "before": ordering_metrics(current, supports),
        "after": ordering_metrics(best, supports),
        "method": "multi-start BFS/DFS and bounded local swaps",
    }
