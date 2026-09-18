"""Hamiltonian model registry and UI metadata."""

from dataclasses import dataclass
from typing import Any

from aiida_itensor_spin.contracts import GROUND_STATE_DEFAULTS, MODEL_IDENTIFIER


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


def p(key, label, *, default=None, kind="float", help, unit="", minimum=None,
      maximum=None, step=None, choices=()):
    if default is None and key in GROUND_STATE_DEFAULTS:
        default = GROUND_STATE_DEFAULTS[key]
    return Parameter(key, label, default, kind, help, unit, minimum, maximum, step, choices)


SPIN1_IMPURITY = Model(
    MODEL_IDENTIFIER,
    "Spin-1 chain with a spin-½ impurity",
    "Open antiferromagnetic spin-1 Heisenberg chain containing one spin-½ impurity. "
    "J couples ordinary chain sites; JL and JR couple the impurity to its neighbours.",
    (
        p("length", "Chain length L", default=11, kind="int", minimum=3, maximum=1001,
          step=2, help="Total number of lattice sites, including the impurity."),
        p("impurity_site", "Impurity site", default=6, kind="int", minimum=1, maximum=1001,
          help="One-based position of the spin-½ impurity."),
        p("J_meV", "J", unit="meV", help="Coupling between ordinary spin-1 neighbours."),
        p("JL_meV", "JL", unit="meV", help="Coupling left of the impurity."),
        p("JR_meV", "JR", unit="meV", help="Coupling right of the impurity."),
        p("excited_states", "Excited states", kind="int", minimum=0, maximum=20,
          help="Number of low-energy excited states computed with the ground state."),
        p("omega_max_meV", "Maximum frequency", unit="meV", minimum=1e-6,
          help="Upper frequency of the spectral window."),
        p("omega_smearing_meV", "Frequency smearing", unit="meV", minimum=1e-6,
          help="Broadening used to reconstruct the spectrum."),
        p("spectral_cutoff", "Chebyshev cutoff", minimum=1e-14,
          help="Expansion convergence threshold; 1e-6 is the validated fast setting."),
    ),
    (
        p("temperature_K", "Temperature", unit="K", minimum=0.0,
          help="Determines which nearly degenerate low-energy states contribute."),
        p("initial_linkdim", "Initial bond dimension", kind="int", minimum=1,
          maximum=100000, help="Initial MPS bond dimension."),
        p("dmrg_cutoff", "DMRG cutoff", minimum=1e-16,
          help="Tensor truncation threshold during DMRG."),
        p("energy_precision_meV", "Energy precision", unit="meV", minimum=1e-14,
          help="Convergence tolerance for low-energy states."),
        p("highest_energy_precision_meV", "Highest-energy precision", unit="meV",
          minimum=1e-14, help="Convergence tolerance for the rescaling state."),
        p("excited_state_penalty_meV", "Orthogonality penalty", unit="meV",
          minimum=1e-12, help="Penalty keeping optimized excited states orthogonal."),
        p("symmetry_tolerance", "Symmetry tolerance", minimum=1e-14,
          help="Tolerance for identifying the ground-state manifold."),
        p("try_doubleN", "Try doubled expansion", kind="bool",
          help="Retry with twice as many Chebyshev vectors if needed."),
        p("seed", "Random seed", default=20260724, kind="int", minimum=0,
          maximum=2**31 - 1, help="Seed for reproducible MPS initialization."),
        p("threading_mode", "ITensor threading", default="blocksparse", kind="choice",
          choices=(("Block-sparse contractions", "blocksparse"),
                   ("Outer contractions", "outer")),
          help="ITensor contraction layer receiving Julia threads."),
    ),
)

MODEL_REGISTRY = {SPIN1_IMPURITY.identifier: SPIN1_IMPURITY}


def collect_parameters(identifier: str, values: dict[str, Any]) -> dict[str, Any]:
    model = MODEL_REGISTRY[identifier]
    definitions = model.basic + model.advanced
    missing = [item.key for item in definitions if item.key not in values]
    if missing:
        raise ValueError("Missing model parameters: " + ", ".join(missing))
    return {"model": identifier, **{item.key: values[item.key] for item in definitions}}
