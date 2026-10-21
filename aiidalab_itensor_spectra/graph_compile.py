"""Compile the same operator AST to local products, without a full Hilbert matrix."""

from functools import lru_cache
from itertools import groupby

import numpy as np
from aiida_itensor_spin.graphs import normalize_spin_graph

from .graph_language import DEFAULT_EXPRESSION, OperatorExpression

MAX_TERMS = 20000


class Polynomial:
    """Sparse, ordered local-operator words; different sites commute."""

    def __init__(self, terms):
        self.terms = {key: value for key, value in terms.items() if value != 0}
        if len(self.terms) > MAX_TERMS:
            raise ValueError(
                f"Hamiltonian expands beyond {MAX_TERMS} operator terms. Simplify the expression."
            )

    @staticmethod
    def convert(value):
        return value if isinstance(value, Polynomial) else Polynomial({(): value})

    def __add__(self, other):
        terms = dict(self.terms)
        for key, value in self.convert(other).terms.items():
            terms[key] = terms.get(key, 0) + value
        return Polynomial(terms)

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({key: -value for key, value in self.terms.items()})

    def __sub__(self, other):
        return self + -self.convert(other)

    def __mul__(self, other):
        other = self.convert(other)
        if len(self.terms) * len(other.terms) > MAX_TERMS * 4:
            raise ValueError(
                "Hamiltonian product is too large to expand. Prefer sums of local terms."
            )
        terms = {}
        for left, a in self.terms.items():
            for right, b in other.terms.items():
                # Stable sorting groups sites while preserving same-site operator order.
                key = tuple(sorted(left + right, key=lambda item: item[0]))
                terms[key] = terms.get(key, 0) + a * b
        return Polynomial(terms)

    __rmul__ = __mul__
    __matmul__ = __mul__

    def __truediv__(self, scalar):
        return self * (1 / scalar)

    def __pow__(self, power):
        result = Polynomial({(): 1})
        for _ in range(power):
            result = result * self
        return result


@lru_cache(maxsize=32)
def hermitian_basis(dimension):
    """Orthogonal Hermitian basis: identity, traceless diagonals, and off-diagonals."""
    basis = [np.eye(dimension, dtype=complex)]
    for k in range(1, dimension):
        diagonal = np.zeros(dimension)
        diagonal[:k], diagonal[k] = 1, -k
        basis.append(np.diag(diagonal).astype(complex))
    for a in range(dimension):
        for b in range(a + 1, dimension):
            symmetric = np.zeros((dimension, dimension), complex)
            symmetric[a, b] = symmetric[b, a] = 1
            antisymmetric = np.zeros_like(symmetric)
            antisymmetric[a, b], antisymmetric[b, a] = -1j, 1j
            basis.extend([symmetric, antisymmetric])
    return basis


class ProductExpression(OperatorExpression):
    def polynomial(self, graph):
        self.graph = graph
        self.local = [
            [Polynomial({((site, name),): 1}) for name in ("Sz", "Sp", "Sm")]
            for site in range(1, len(graph["site_spins"]) + 1)
        ]
        self.identity = Polynomial({(): 1})
        self.steps, self.max_steps = 0, 200000
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return Polynomial.convert(self._evaluate(self.tree, {}, 0))
        except (FloatingPointError, OverflowError, ZeroDivisionError) as error:
            raise ValueError(
                "Expression overflow or division by zero. Check the coefficients."
            ) from error


def compile_graph(graph, expression=DEFAULT_EXPRESSION, parameters=None):
    """Canonical Hermitian tensor-product basis also catches on-site identities.

    Only single-site matrices are formed. Canonical products are linearly
    independent, so Hermiticity can be checked without constructing the full H.
    """
    from .graph_exact import spin_matrices

    graph = normalize_spin_graph(graph)
    dims = [round(2 * s) + 1 for s in graph["site_spins"]]
    if max(dims) > 33:
        raise ValueError(
            "This local DMRG preview supports single-site dimensions up to 33 (S ≤ 16)."
        )
    compiler = ProductExpression(expression, parameters if parameters is not None else {})
    words = compiler.polynomial(graph)
    canonical = Polynomial({})
    cache = {}
    for word, coefficient in words.terms.items():
        product = Polynomial({(): coefficient})
        for site, operations in groupby(word, key=lambda item: item[0]):
            names = tuple(name for _, name in operations)
            dimension = dims[site - 1]
            key = (dimension, names)
            if key not in cache:
                z, p, m = spin_matrices(graph["site_spins"][site - 1])
                matrices = {"Sz": z, "Sp": p, "Sm": m}
                matrix = np.eye(dimension, dtype=complex)
                for name in names:
                    matrix = matrix @ matrices[name]
                cache[key] = [
                    (index, np.vdot(basis, matrix) / np.vdot(basis, basis).real)
                    for index, basis in enumerate(hermitian_basis(dimension))
                    if np.vdot(basis, matrix) != 0
                ]
            factor = Polynomial(
                {
                    (() if index == 0 else ((site, f"B{index}d{dimension}"),)): value
                    for index, value in cache[key]
                }
            )
            product = product * factor
        canonical = canonical + product
    coefficients = list(canonical.terms.values())
    try:
        finite = all(np.isfinite(complex(value)) for value in coefficients)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("Hamiltonian contains non-finite numbers.")
    scale = max(1.0, max((abs(value) for value in coefficients), default=0))
    if any(abs(complex(value).imag) > 1e-12 * scale for value in coefficients):
        raise ValueError(
            "Hamiltonian is not Hermitian. Pair raising/lowering terms and check operator order."
        )
    operators, terms, offset = {}, [], 0.0
    for word, value in canonical.terms.items():
        coefficient = float(complex(value).real)
        if coefficient == 0:
            continue
        if not word:
            offset += coefficient
            continue
        for site, name in word:
            if name not in operators:
                index = int(name.split("d")[0][1:])
                matrix = hermitian_basis(dims[site - 1])[index]
                operators[name] = {
                    "name": name,
                    "dimension": dims[site - 1],
                    "real": matrix.real.tolist(),
                    "imag": matrix.imag.tolist(),
                }
        terms.append(
            {
                "coefficient": coefficient,
                "operators": [{"site": site, "name": name} for site, name in word],
            }
        )
    return {
        "graph": graph,
        "expression": compiler.expression,
        "parameters": compiler.parameters,
        "operators": list(operators.values()),
        "terms": terms,
        "offset_meV": offset,
        "hermiticity_tolerance": 1e-12,
    }
