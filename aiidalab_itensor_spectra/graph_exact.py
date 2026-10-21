"""Bounded exact, zero-temperature spin-graph preview; no AiiDA or scheduler calls."""

from __future__ import annotations

from contextlib import nullcontext
from math import prod

import numpy as np
from aiida_itensor_spin.graphs import normalize_spin_graph

MAX_DIMENSION = 256


def spin_matrices(spin):
    m = spin - np.arange(round(2 * spin) + 1)
    raising = np.zeros((len(m), len(m)), complex)
    for col in range(1, len(m)):
        raising[col - 1, col] = np.sqrt(spin * (spin + 1) - m[col] * (m[col] + 1))
    return np.diag(m).astype(complex), raising, raising.conj().T


def solve_graph(graph):
    """Average over the complete degenerate ground manifold, without choosing Sz."""
    graph = normalize_spin_graph(graph)
    spins = graph["site_spins"]
    dims = [round(2 * s) + 1 for s in spins]
    dimension = prod(dims)
    if dimension > MAX_DIMENSION:
        raise ValueError(
            f"Exact preview is limited to {MAX_DIMENSION} basis states; this graph needs {dimension}. Use the validated ITensor workflow for larger models."
        )
    try:
        from threadpoolctl import threadpool_limits

        pool = threadpool_limits(limits=1)
    except ImportError:
        pool = nullcontext()
    with pool:
        local = []
        for site, spin in enumerate(spins):
            embedded = []
            for op in spin_matrices(spin):
                matrix = np.ones((1, 1), complex)
                for j, dim in enumerate(dims):
                    matrix = np.kron(matrix, op if site == j else np.eye(dim))
                embedded.append(matrix)
            local.append(embedded)
        hamiltonian = np.zeros((dimension, dimension), complex)
        for e in graph["exchange_edges"]:
            a, b = local[e["i"] - 1], local[e["j"] - 1]
            hamiltonian += e["J_meV"] * (a[0] @ b[0] + (a[1] @ b[2] + a[2] @ b[1]) / 2)
        if not np.allclose(hamiltonian, hamiltonian.conj().T, atol=1e-13):
            raise ValueError("Hamiltonian is not Hermitian")
        energies, vectors = np.linalg.eigh(hamiltonian)
        tolerance = 1e-10 * max(1.0, np.ptp(energies))
        ground = np.flatnonzero(energies - energies[0] <= tolerance)
        transitions = {}
        for i, ops in enumerate(local, 1):
            weights = np.zeros(dimension)
            for op, factor in zip(ops, [1, 0.5, 0.5]):
                amplitudes = vectors.conj().T @ op @ vectors[:, ground]
                weights += factor * np.sum(np.abs(amplitudes) ** 2, axis=1) / len(ground)
            transitions[i] = (np.maximum(energies - energies[0], 0), weights)
        correlations = {}
        for e in graph["exchange_edges"]:
            i, j = e["i"], e["j"]
            a, b = local[i - 1], local[j - 1]
            operator = a[0] @ b[0] + (a[1] @ b[2] + a[2] @ b[1]) / 2
            correlations[(i, j)] = float(
                np.trace(vectors[:, ground].conj().T @ operator @ vectors[:, ground]).real
                / len(ground)
            )
        return {
            "graph": graph,
            "dimension": dimension,
            "energies_meV": energies,
            "ground_degeneracy": len(ground),
            "transitions": transitions,
            "correlations": correlations,
        }
