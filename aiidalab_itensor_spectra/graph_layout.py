"""Bounded drawing layout using connectivity only; never reorder physical sites."""

from copy import deepcopy
from math import ceil, pi

import numpy as np


def _edges(graph):
    count = len(graph.get("site_spins", []))
    return sorted(
        {
            tuple(sorted((edge["i"] - 1, edge["j"] - 1)))
            for edge in graph.get("exchange_edges", [])
            if isinstance(edge, dict)
            and type(edge.get("i")) is int
            and type(edge.get("j")) is int
            and 1 <= edge["i"] <= count
            and 1 <= edge["j"] <= count
            and edge["i"] != edge["j"]
        }
    )


def _clear_nodes(points):
    """Separate the circles plus their site-label rectangles, allowing taller drawings."""
    points = points.copy()
    for _ in range(100):
        moved = False
        for i in range(len(points)):
            for j in range(i):
                delta = points[i] - points[j]
                if abs(delta[0]) >= 90 or abs(delta[1]) >= 100:
                    continue
                axis = 0 if 90 - abs(delta[0]) < 100 - abs(delta[1]) else 1
                amount = (91 if axis == 0 else 101) - abs(delta[axis])
                sign = 1 if delta[axis] >= 0 else -1
                points[i, axis] += sign * amount / 2
                points[j, axis] -= sign * amount / 2
                moved = True
        if not moved:
            break
    return points


def layout_quality(points, edges):
    """Drawing penalties, not a claim about MPS entanglement or solver cost."""
    points = np.asarray(points, dtype=float)
    overlaps = sum(
        abs(points[i, 0] - points[j, 0]) < 89 and abs(points[i, 1] - points[j, 1]) < 99
        for i in range(len(points))
        for j in range(i)
    )
    through = 0
    for i, j in edges:
        segment = points[j] - points[i]
        length2 = float(segment @ segment)
        if not length2:
            continue
        fractions = ((points - points[i]) @ segment) / length2
        distances = np.linalg.norm(points - points[i] - fractions[:, None] * segment, axis=1)
        through += sum(
            k not in (i, j) and 0 < fractions[k] < 1 and distances[k] < 43
            for k in range(len(points))
        )
    crossings = 0
    sampled = edges[:: max(1, ceil(len(edges) / 120))]

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    for index, (i, j) in enumerate(sampled):
        a, b = points[i], points[j]
        for k, l in sampled[:index]:
            if len({i, j, k, l}) != 4:
                continue
            c, d = points[k], points[l]
            crossings += (
                cross(b - a, c - a) * cross(b - a, d - a) < -1e-6
                and cross(d - c, a - c) * cross(d - c, b - c) < -1e-6
            )
    lengths = sum(np.linalg.norm(points[i] - points[j]) for i, j in edges)
    return {
        "overlaps": int(overlaps),
        "through_sites": int(through),
        "crossings": int(crossings),
        "score": float(overlaps * 100000 + through * 10000 + crossings * 1000 + lengths / 100),
    }


def _component_layout(size, edges):
    if size == 1:
        return np.zeros((1, 2))
    adjacency = [set() for _ in range(size)]
    for i, j in edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    if len(edges) == size - 1 and max(map(len, adjacency)) <= 2:
        order, previous, current = (
            [],
            None,
            next(i for i, neighbours in enumerate(adjacency) if len(neighbours) == 1),
        )
        while current is not None:
            order.append(current)
            following = next((j for j in sorted(adjacency[current]) if j != previous), None)
            previous, current = current, following
        points, columns = np.zeros((size, 2)), min(8, size)
        for index, label in enumerate(order):
            row, column = divmod(index, columns)
            points[label] = [(columns - 1 - column if row % 2 else column) * 95, row * 115]
        return points
    width, height = 640, max(240, ceil(size / 6) * 110)
    left, right = np.asarray(edges, dtype=int).T
    # Sampling limits the node/edge collision work for dense graphs.
    sampled = edges[:: max(1, ceil(len(edges) / 160))]
    best, best_score = None, float("inf")
    for seed in range(4 if size <= 16 else 1):
        rng = np.random.default_rng(seed)
        angles = np.arange(size) * 2 * pi / size
        points = np.column_stack((np.cos(angles) * width / 3, np.sin(angles) * height / 3))
        points += rng.normal(0, 25, points.shape)
        for iteration in range(220):
            delta = points[:, None, :] - points[None, :, :]
            distances = np.maximum(np.linalg.norm(delta, axis=2), 1)
            np.fill_diagonal(distances, np.inf)
            force = np.sum(delta * (130**2 / distances**2)[..., None], axis=1)
            displacement = points[right] - points[left]
            attraction = displacement * (np.linalg.norm(displacement, axis=1) / 155)[:, None]
            np.add.at(force, left, attraction)
            np.add.at(force, right, -attraction)
            for i, j in sampled:
                segment = points[j] - points[i]
                fractions = np.clip(
                    ((points - points[i]) @ segment) / max(1, segment @ segment), 0, 1
                )
                away = points - points[i] - fractions[:, None] * segment
                distance = np.linalg.norm(away, axis=1)
                active = (fractions > 0.02) & (fractions < 0.98) & (distance < 65)
                active[[i, j]] = False
                repulsion = (
                    away * (np.maximum(0, 65 - distance) * 3 / np.maximum(distance, 1))[:, None]
                )
                repulsion[~active] = 0
                force += repulsion
                force[[i, j]] -= np.sum(repulsion, axis=0) / 2
            norm = np.maximum(np.linalg.norm(force, axis=1), 1)
            temperature = 12 * (1 - iteration / 220) + 0.15
            points += force * (np.minimum(norm, temperature) / norm)[:, None]
            points[:, 0] = np.clip(points[:, 0], -width / 2, width / 2)
            points[:, 1] = np.clip(points[:, 1], -height / 2, height / 2)
        points = _clear_nodes(points)
        quality = layout_quality(points, edges)
        if quality["score"] < best_score:
            best, best_score = points, quality["score"]
    return best


def arrange_graph(graph):
    """Return a copy with drawing positions only changed; handle disconnected graphs."""
    size = len(graph.get("site_spins", []))
    if not 1 <= size <= 128:
        raise ValueError("Drawing arrangement supports 1–128 sites.")
    edges = _edges(graph)
    adjacency = [set() for _ in range(size)]
    for i, j in edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    remaining, components = set(range(size)), []
    while remaining:
        stack, component = [min(remaining)], []
        while stack:
            i = stack.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            component.append(i)
            stack.extend(sorted(adjacency[i] & remaining, reverse=True))
        components.append(sorted(component))
    positions, x, y, row_height = np.zeros((size, 2)), 0, 0, 0
    for labels in components:
        indices = {label: index for index, label in enumerate(labels)}
        local_edges = [(indices[i], indices[j]) for i, j in edges if i in indices and j in indices]
        local = _component_layout(len(labels), local_edges)
        local -= local.min(axis=0)
        extent = local.max(axis=0)
        if x and x + extent[0] + 90 > 750:
            x, y, row_height = 0, y + row_height + 120, 0
        positions[labels] = local + [60 + x, 55 + y]
        x += extent[0] + 120
        row_height = max(row_height, extent[1])
    result = deepcopy(graph)
    result["site_positions"] = positions.round(3).tolist()
    return result
