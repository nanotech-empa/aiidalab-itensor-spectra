"""Small operator language for the local exact preview; never executes Python."""

import ast
import re
from collections.abc import Mapping

import numpy as np

DEFAULT_EXPRESSION = "sum_edges(J * dot(i,j))"
FUNCTIONS = {"sum_edges", "sum_sites", "dot", "Sx", "Sy", "Sz", "Sp", "Sm"}
RESERVED = FUNCTIONS | {"i", "j", "J", "I"}


def validate_parameters(parameters):
    if not isinstance(parameters, Mapping):
        raise TypeError("Parameters must be a mapping of names to real numbers.")
    result = {}
    for name, value in parameters.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(
                "Parameter names must start with a letter and contain letters, digits or underscores."
            )
        if name in RESERVED:
            raise ValueError(f"'{name}' is reserved by the operator language.")
        try:
            finite = type(value) in (int, float) and np.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"Parameter {name} must be a finite real number.")
        result[name] = float(value)
    if len(result) > 32:
        raise ValueError("Use at most 32 parameters.")
    return result


def parse_parameters(text):
    """Parse one name = number per line, including fractions and # comments."""
    if len(text) > 4000:
        raise ValueError("Keep coefficient definitions under 4000 characters.")
    parameters = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.count("=") != 1:
            raise ValueError(f"Parameter line {number}: use name = number, for example K = 0.2.")
        name, value = (part.strip() for part in line.split("="))
        if name in parameters:
            raise ValueError(f"Parameter {name} is defined twice.")
        try:
            parts = value.split("/")
            if len(parts) > 2:
                raise ValueError("Too many fraction parts")
            parameters[name] = float(parts[0]) / (float(parts[1]) if len(parts) == 2 else 1)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(
                f"Parameter line {number}: enter a number or fraction, for example 0.2 or 1/2."
            ) from error
    return validate_parameters(parameters)


class OperatorExpression:
    """Evaluate a bounded AST using scalar and ordered matrix arithmetic only."""

    def __init__(self, expression, parameters):
        if not isinstance(expression, str) or not 0 < len(expression.strip()) <= 2000:
            raise ValueError("Enter a Hamiltonian expression of at most 2000 characters.")
        self.expression = expression.strip()
        self.parameters = validate_parameters(parameters)
        try:
            self.tree = ast.parse(self.expression, mode="eval").body
        except (SyntaxError, RecursionError) as error:
            raise ValueError(
                "Invalid expression syntax. Use explicit * for multiplication and ** for powers."
            ) from error
        if len(list(ast.walk(self.tree))) > 256:
            raise ValueError("Expression is too long; use sums to keep it compact.")

    def matrix(self, graph, local):
        self.graph, self.local = graph, local
        self.identity = np.eye(local[0][0].shape[0], dtype=complex)
        self.steps = 0
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                value = self._evaluate(self.tree, {}, 0)
                matrix = value if isinstance(value, np.ndarray) else value * self.identity
        except (FloatingPointError, OverflowError, ZeroDivisionError) as error:
            raise ValueError(
                "Expression overflow or division by zero. Check the coefficients."
            ) from error
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Hamiltonian contains non-finite numbers.")
        scale = max(1.0, float(np.max(np.abs(matrix))))
        if np.max(np.abs(matrix - matrix.conj().T)) > 1e-12 * scale:
            raise ValueError(
                "Hamiltonian is not Hermitian. For example, pair Sp(i) with Sm(i), and check the order of products."
            )
        return matrix

    def _add(self, left, right):
        if isinstance(left, np.ndarray) != isinstance(right, np.ndarray):
            if not isinstance(left, np.ndarray):
                left = left * self.identity
            else:
                right = right * self.identity
        return left + right

    def _site(self, node, scope, depth):
        value = self._evaluate(node, scope, depth + 1)
        if not np.isscalar(value) or not np.isreal(value) or int(np.real(value)) != value:
            raise ValueError("Site indices must be integers starting at 1.")
        site = int(np.real(value))
        if not 1 <= site <= len(self.local):
            raise ValueError(f"Site {site} does not exist; use 1 to {len(self.local)}.")
        return self.local[site - 1]

    def _evaluate(self, node, scope, depth):
        self.steps += 1
        if depth > 24 or self.steps > getattr(self, "max_steps", 8192):
            raise ValueError("Expression is too complex for this small-system preview.")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, complex):
            if not np.isfinite(complex(node.value)):
                raise ValueError("Use finite numeric constants.")
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "I":
                return self.identity
            if node.id in scope:
                return scope[node.id]
            if node.id in self.parameters:
                return self.parameters[node.id]
            raise ValueError(
                f"Unknown name '{node.id}'. Define a parameter below; i, j and J are provided only inside their sums."
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand, scope, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left = self._evaluate(node.left, scope, depth + 1)
            if isinstance(node.op, ast.Pow):
                if (
                    not isinstance(node.right, ast.Constant)
                    or type(node.right.value) is not int
                    or not 0 <= node.right.value <= 4
                ):
                    raise ValueError(
                        "Powers must be literal integers from 0 to 4, for example dot(i,j)**2."
                    )
                return (
                    np.linalg.matrix_power(left, node.right.value)
                    if isinstance(left, np.ndarray)
                    else left**node.right.value
                )
            right = self._evaluate(node.right, scope, depth + 1)
            if isinstance(node.op, ast.Add):
                return self._add(left, right)
            if isinstance(node.op, ast.Sub):
                return self._add(left, -right)
            if isinstance(node.op, ast.Mult):
                return (
                    left @ right
                    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                    else left * right
                )
            if isinstance(node.op, ast.Div):
                if not np.isscalar(right) or right == 0:
                    raise ValueError("Divide only by a nonzero scalar, such as 2.")
                return left / right
            raise ValueError("Use +, -, *, / and **. A power is **2, not ^2.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            arity = 2 if name == "dot" else 1
            if name not in FUNCTIONS or node.keywords or len(node.args) != arity:
                raise ValueError(
                    "Use only the documented operator functions with their listed arguments."
                )
            if name in {"sum_edges", "sum_sites"}:
                if scope:
                    raise ValueError("Nested sums are not supported. Add separate sums instead.")
                scopes = (
                    [
                        {"i": e["i"], "j": e["j"], "J": e["J_meV"]}
                        for e in self.graph["exchange_edges"]
                    ]
                    if name == "sum_edges"
                    else [{"i": i} for i in range(1, len(self.local) + 1)]
                )
                result = 0
                for context in scopes:
                    result = self._add(result, self._evaluate(node.args[0], context, depth + 1))
                return result
            a = self._site(node.args[0], scope, depth)
            if name == "dot":
                b = self._site(node.args[1], scope, depth)
                return a[0] @ b[0] + (a[1] @ b[2] + a[2] @ b[1]) / 2
            return {
                "Sz": lambda: a[0],
                "Sp": lambda: a[1],
                "Sm": lambda: a[2],
                "Sx": lambda: (a[1] + a[2]) / 2,
                "Sy": lambda: (a[1] - a[2]) / (2j),
            }[name]()
        raise ValueError(
            "Unsupported syntax. Use numbers, parameters, documented operators and sums; Python code, indexing and attributes are not supported."
        )
