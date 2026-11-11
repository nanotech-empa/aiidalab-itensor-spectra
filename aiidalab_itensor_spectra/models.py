"""Hamiltonian model registry and UI metadata."""

import math
from dataclasses import dataclass
from typing import Any

from aiida_itensor_spin.contracts import (
    GROUND_STATE_DEFAULTS,
    MIXED_MODEL_IDENTIFIER,
    MODEL_IDENTIFIER,
)

from .graph_schema import GRAPH_MODEL_IDENTIFIER


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    default: Any
    kind: str
    help: str
    unit: str = ""
    minimum: float | int | None = None
    maximum: float | int | None = None
    step: float | int | None = None
    choices: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Model:
    identifier: str
    label: str
    description: str
    basic: tuple[Parameter, ...]
    advanced: tuple[Parameter, ...]


def p(
    key,
    label,
    *,
    default=None,
    kind="float",
    help,
    unit="",
    minimum=None,
    maximum=None,
    step=None,
    choices=(),
):
    if default is None and key in GROUND_STATE_DEFAULTS:
        default = GROUND_STATE_DEFAULTS[key]
    return Parameter(key, label, default, kind, help, unit, minimum, maximum, step, choices)


SPECTRAL_BASIC = (
    p(
        "excited_states",
        "Excited states",
        kind="int",
        minimum=0,
        maximum=20,
        help="Number of low-energy excited states computed with the ground state.",
    ),
    p(
        "omega_max_meV",
        "Maximum frequency",
        unit="meV",
        minimum=1e-6,
        help="Upper frequency of the spectral window.",
    ),
    p(
        "omega_smearing_meV",
        "Frequency smearing",
        unit="meV",
        minimum=1e-6,
        help="Broadening used to reconstruct the spectrum.",
    ),
    p(
        "spectral_cutoff",
        "Chebyshev cutoff",
        minimum=1e-14,
        help="MPS truncation cutoff during the Chebyshev recurrence; 1e-6 is the fast "
        "setting tested with L23, not a bound on the error of the final spectrum.",
    ),
)

COMMON_ADVANCED = (
    p(
        "max_bond_dimension",
        "Max spectral bond dim.",
        default=0,
        kind="int",
        minimum=0,
        maximum=1000000,
        help="Hard cap on spectral MPS bond dimension; 0 means unlimited. The requested "
        "cutoff remains active, but the cap may force larger discarded weights, which "
        "are reported per task. This does not cap DMRG or guarantee a RAM limit.",
    ),
    p(
        "temperature_K",
        "Temperature",
        unit="K",
        minimum=0.0,
        help="Determines which nearly degenerate low-energy states contribute.",
    ),
    p(
        "initial_linkdim",
        "Initial bond dimension",
        kind="int",
        minimum=1,
        maximum=100000,
        help="Initial MPS bond dimension.",
    ),
    p(
        "dmrg_cutoff",
        "DMRG cutoff",
        minimum=1e-16,
        help="Tensor truncation threshold during DMRG.",
    ),
    p(
        "energy_precision_meV",
        "Energy precision",
        unit="meV",
        minimum=1e-14,
        help="Convergence tolerance for low-energy states.",
    ),
    p(
        "highest_energy_precision_meV",
        "Highest-energy precision",
        unit="meV",
        minimum=1e-14,
        help="Convergence tolerance for the rescaling state.",
    ),
    p(
        "excited_state_penalty_meV",
        "Orthogonality penalty",
        unit="meV",
        minimum=1e-12,
        help="Penalty keeping optimized excited states orthogonal.",
    ),
    p(
        "symmetry_tolerance",
        "Symmetry tolerance",
        minimum=1e-14,
        help="Tolerance for identifying the ground-state manifold.",
    ),
    p(
        "try_doubleN",
        "Try doubled expansion",
        kind="bool",
        help="Use the doubled-moment identity when the two operators are adjoints. "
        "It obtains 2N-1 moments from N vectors, but can amplify truncation errors.",
    ),
    p(
        "seed",
        "Random seed",
        default=20260724,
        kind="int",
        minimum=0,
        maximum=2**31 - 1,
        help="Seed for reproducible MPS initialization.",
    ),
    p(
        "threading_mode",
        "ITensor threading",
        default="blocksparse",
        kind="choice",
        choices=(
            ("Block-sparse contractions", "blocksparse"),
            ("Outer contractions", "outer"),
        ),
        help="ITensor contraction layer receiving Julia threads.",
    ),
)

SPIN1_IMPURITY = Model(
    MODEL_IDENTIFIER,
    "Spin-1 chain with a spin-½ impurity",
    "Open antiferromagnetic spin-1 Heisenberg chain containing one spin-½ impurity. "
    "J couples ordinary chain sites; JL and JR couple the impurity to its neighbours.",
    (
        p(
            "length",
            "Chain length L",
            default=11,
            kind="int",
            minimum=3,
            maximum=1001,
            step=2,
            help="Total number of lattice sites, including the impurity.",
        ),
        p(
            "impurity_site",
            "Impurity site",
            default=6,
            kind="int",
            minimum=1,
            maximum=1001,
            help="One-based position of the spin-½ impurity.",
        ),
        p("J_meV", "J", unit="meV", help="Coupling between ordinary spin-1 neighbours."),
        p("JL_meV", "JL", unit="meV", help="Coupling left of the impurity."),
        p("JR_meV", "JR", unit="meV", help="Coupling right of the impurity."),
        *SPECTRAL_BASIC,
    ),
    COMMON_ADVANCED,
)

MIXED_SPIN_CHAIN = Model(
    MIXED_MODEL_IDENTIFIER,
    "General nearest-neighbour mixed-spin chain",
    "Open isotropic Heisenberg chain with an integer or half-integer spin on every "
    "site and one exchange coupling for every nearest-neighbour bond.",
    (
        p(
            "site_spins",
            "Site spins",
            default=[0.5, 1.0, 2.0, 1.0, 0.5],
            kind="float_list",
            help="Comma-separated spin quantum numbers, for example 0.5, 1, 2, 1, 0.5.",
        ),
        p(
            "couplings_meV",
            "Bond couplings",
            default=[10.0, 10.0, 10.0, 10.0],
            kind="float_list",
            unit="meV",
            help="Comma-separated J values, one for every neighbouring pair.",
        ),
        *SPECTRAL_BASIC,
    ),
    COMMON_ADVANCED,
)

SPIN_GRAPH = Model(
    GRAPH_MODEL_IDENTIFIER,
    "General spin graph — Heisenberg",
    "Finite isotropic Heisenberg graph with explicit exchange connections. Drawing positions do not determine J. Positive J is antiferromagnetic.",
    (p("spin_graph", "Spin graph", kind="graph", default={
        "site_spins": [0.5, 0.5, 0.5, 0.5],
        "exchange_edges": [{"i": 1, "j": 2, "J_meV": 1.0}, {"i": 2, "j": 3, "J_meV": 0.7},
                           {"i": 2, "j": 4, "J_meV": 0.8}, {"i": 1, "j": 3, "J_meV": 0.2}],
        "site_positions": [[140, 230], [380, 160], [620, 230], [380, 55]]},
        help="Draw spins and connections, or import a CDXML/JSON graph. Review all S and J values."),
     *SPECTRAL_BASIC),
    COMMON_ADVANCED,
)

MODEL_REGISTRY = {
    SPIN1_IMPURITY.identifier: SPIN1_IMPURITY,
    MIXED_SPIN_CHAIN.identifier: MIXED_SPIN_CHAIN,
    SPIN_GRAPH.identifier: SPIN_GRAPH,
}


def supports_graph_submission():
    """App-local models do not imply that the installed workflow accepts graphs."""
    from aiida_itensor_spin.contracts import REGISTERED_MODELS

    return GRAPH_MODEL_IDENTIFIER in REGISTERED_MODELS


def parse_float_list(value: Any, *, label: str) -> list[float]:
    """Parse a finite comma-separated numerical list used by chain inputs."""
    raw = value.split(",") if isinstance(value, str) else value
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{label} must be a comma-separated numerical list")
    try:
        result = [float(item.strip()) if isinstance(item, str) else float(item) for item in raw]
    except (TypeError, ValueError) as exception:
        raise ValueError(f"{label} must contain only numbers") from exception
    if not result or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} must contain finite numbers")
    return result


def allowed_twice_sz_sectors(site_spins: Any) -> list[int]:
    """Return all physically allowed 2Sz labels for a supplied chain."""
    spins = parse_float_list(site_spins, label="Site spins")
    twice_spins = []
    for index, spin in enumerate(spins, start=1):
        twice_spin = round(2 * spin)
        if spin <= 0 or not math.isclose(2 * spin, twice_spin, abs_tol=1e-12):
            raise ValueError(f"Site spin {index} must be a positive integer or half-integer")
        twice_spins.append(twice_spin)
    total = sum(twice_spins)
    return list(range(-total, total + 1, 2))


def collect_parameters(identifier: str, values: dict[str, Any]) -> dict[str, Any]:
    model = MODEL_REGISTRY[identifier]
    definitions = model.basic + model.advanced
    missing = [item.key for item in definitions if item.key not in values]
    if missing:
        raise ValueError("Missing model parameters: " + ", ".join(missing))
    collected = {}
    for item in definitions:
        value = values[item.key]
        if item.kind == "float_list":
            value = parse_float_list(value, label=item.label)
        collected[item.key] = value
    if identifier == GRAPH_MODEL_IDENTIFIER:
        from .graph_schema import normalize_spin_graph
        graph = normalize_spin_graph(collected.pop("spin_graph"))
        collected.update(graph)
        collected["length"] = len(graph["site_spins"])
    if identifier == MIXED_MODEL_IDENTIFIER:
        site_spins = collected["site_spins"]
        couplings = collected["couplings_meV"]
        if len(site_spins) < 3:
            raise ValueError("The chain must contain at least three sites")
        if len(couplings) != len(site_spins) - 1:
            raise ValueError("Provide exactly one bond coupling for every neighbouring pair")
        allowed_twice_sz_sectors(site_spins)
        collected["length"] = len(site_spins)
    return {"model": identifier, **collected}
