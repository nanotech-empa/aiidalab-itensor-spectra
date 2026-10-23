"""Independent occupation-bit ED for fixed N_up/N_down fermionic sectors."""

import itertools
import math

import numpy as np

from .hubbard import ED_LIMIT, normalize_model, sector_dimension


def basis_states(count, up, down):
    def masks(number):
        return [
            sum(1 << i for i in occupied)
            for occupied in itertools.combinations(range(count), number)
        ]

    return [a | (b << count) for a in masks(up) for b in masks(down)]


def apply_operators(state, operators):
    """Apply an operator word, supplied in mathematical left-to-right order."""
    sign = 1
    for creation, mode in reversed(operators):
        occupied = (state >> mode) & 1
        if occupied == creation:
            return None, 0
        if (state & ((1 << mode) - 1)).bit_count() % 2:
            sign = -sign
        state ^= 1 << mode
    return state, sign


def hamiltonian(model):
    model = normalize_model(model)
    dimension = sector_dimension(model)
    if dimension > ED_LIMIT:
        raise ValueError(
            f"Sector size {dimension:,} exceeds the Hubbard ED limit ({ED_LIMIT:,}). Select DMRG."
        )
    count, electrons, two_sz = len(model["sites"]), model["electrons"], model["two_sz"]
    states = basis_states(count, (electrons + two_sz) // 2, (electrons - two_sz) // 2)
    indices = {state: index for index, state in enumerate(states)}
    occupations = np.array(
        [[(state >> i & 1) + (state >> (count + i) & 1) for i in range(count)] for state in states],
        dtype=float,
    )
    matrix = np.zeros((dimension, dimension))
    for column, state in enumerate(states):
        diagonal = sum(
            site["U_eV"] * (state >> i & 1) * (state >> (count + i) & 1)
            + site["epsilon_eV"] * occupations[column, i]
            for i, site in enumerate(model["sites"])
        )
        diagonal += sum(
            edge["V_eV"] * occupations[column, edge["i"] - 1] * occupations[column, edge["j"] - 1]
            for edge in model["interactions"]
        )
        matrix[column, column] = diagonal
        for edge in model["hoppings"]:
            for spin in (0, count):
                i, j = edge["i"] - 1 + spin, edge["j"] - 1 + spin
                for a, b in ((i, j), (j, i)):
                    target, sign = apply_operators(state, [(True, a), (False, b)])
                    if target is not None:
                        matrix[indices[target], column] -= edge["t_eV"] * sign
    return matrix, states


def solve(model):
    model = normalize_model(model)
    matrix, states = hamiltonian(model)
    energies, vectors = np.linalg.eigh(matrix)
    mask = abs(energies - energies[0]) <= 1e-9
    vectors = vectors[:, mask]
    indices = {state: index for index, state in enumerate(states)}
    probabilities = np.mean(abs(vectors) ** 2, axis=1)
    count = len(model["sites"])

    def expectation(operators):
        result = 0.0
        for column, state in enumerate(states):
            target, sign = apply_operators(state, operators)
            if target in indices:
                result += sign * float(np.mean(vectors[indices[target]] * vectors[column]))
        return result

    up = np.array([[(state >> i) & 1 for i in range(count)] for state in states])
    down = np.array([[(state >> (count + i)) & 1 for i in range(count)] for state in states])
    density, sz = up + down, (up - down) / 2
    spin, charge, rdm = np.zeros((count, count)), np.zeros((count, count)), np.zeros((count, count))
    for i in range(count):
        for j in range(count):
            charge[i, j] = probabilities @ (density[:, i] * density[:, j])
            rdm[i, j] = sum(
                expectation([(True, i + offset), (False, j + offset)]) for offset in (0, count)
            )
            if i == j:
                spin[i, j] = probabilities @ (0.75 * (density[:, i] - 2 * up[:, i] * down[:, i]))
            else:
                flip = expectation([(True, i), (False, count + i), (True, count + j), (False, j)])
                reverse = expectation(
                    [(True, count + i), (False, i), (True, j), (False, count + j)]
                )
                spin[i, j] = probabilities @ (sz[:, i] * sz[:, j]) + 0.5 * (flip + reverse)
    ground_energy = float(energies[0])
    residual = float(
        np.linalg.norm(matrix @ vectors - ground_energy * vectors) / math.sqrt(vectors.shape[1])
    )
    return {
        "solver": "ED",
        "model": model,
        "energy_eV": ground_energy,
        "dimension": len(states),
        "ground_degeneracy_in_sector": int(sum(mask)),
        "ground_state_convention": "Equal mixture of all degenerate ground states in the selected N/Sz sector.",
        "energies_eV": energies.tolist(),
        "S2": float(spin.sum()),
        "density": (probabilities @ density).tolist(),
        "double_occupancy": (probabilities @ (up * down)).tolist(),
        "magnetization_Sz": (probabilities @ sz).tolist(),
        "spin_correlations": spin.tolist(),
        "charge_correlations": charge.tolist(),
        "one_particle_density_matrix": rdm.tolist(),
        "natural_occupations": np.linalg.eigvalsh(rdm)[::-1].tolist(),
        "residual_eV": residual,
        "diagnostics_passed": residual < 1e-9,
    }
