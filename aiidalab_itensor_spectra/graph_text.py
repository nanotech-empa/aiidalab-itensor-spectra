"""Small, non-executable language for spin graph construction and round trips."""

import math
import re
from collections import Counter
from fractions import Fraction

from aiida_itensor_spin.graphs import normalize_spin_graph

MAX_TEXT = 65536
MAX_SITES = 128
_DECIMAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUMBER = re.compile(rf"{_DECIMAL}(?:/{_DECIMAL})?\Z")

CHAIN_EXAMPLE = """# Illustrative input, not the running production L50 model.
# Exchanges J are in meV. Site labels start at 1.
chain 50 S=1/2 J=1
site 25 S=1
bond 24 25 J=0.4
bond 25 26 J=0.4
"""


def drawing_positions(count):
    """A folded chain layout; coordinates carry no physical information."""
    columns = min(count, 10)
    return [
        [
            60
            + (i % columns if i // columns % 2 == 0 else columns - 1 - i % columns)
            * (680 / max(1, columns - 1)),
            55 + (i // columns) * 110,
        ]
        for i in range(count)
    ]


def _number(token):
    if len(token) > 64 or not _NUMBER.fullmatch(token):
        raise ValueError(f"Expected a number or fraction, got {token!r}.")
    try:
        parts = token.split("/")
        value = Fraction(parts[0])
        if len(parts) == 2:
            value /= Fraction(parts[1])
        result = float(value)
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"Invalid finite number {token!r}.") from error
    if not math.isfinite(result):
        raise ValueError("Numbers must be finite.")
    return result


def _spin(token):
    value = _number(token)
    if value <= 0 or not math.isfinite(2 * value) or abs(2 * value - round(2 * value)) > 1e-12:
        raise ValueError("S must be a positive integer or half-integer.")
    return value


def _index(token, count):
    if not token.isascii() or not token.isdecimal() or not 1 <= int(token) <= count:
        raise ValueError(f"Site must be an integer from 1 to {count}.")
    return int(token)


def _options(tokens, required, optional=()):
    values = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"Expected name=value, got {token!r}.")
        key, value = token.split("=", 1)
        if key in values or key not in (*required, *optional):
            raise ValueError(f"Unknown or repeated parameter {key!r}.")
        values[key] = value
    missing = set(required) - values.keys()
    if missing:
        raise ValueError("Missing parameter(s): " + ", ".join(sorted(missing)) + ".")
    return values


def parse_graph_text(source):
    """Build a new validated graph atomically; never execute user text.

    One chain/sites declaration is followed by site, bond and remove commands.
    Later bond commands replace an existing J or add an explicit new connection.
    """
    if not isinstance(source, str) or len(source) > MAX_TEXT:
        raise ValueError("Graph text must be at most 65,536 characters.")
    spins, edges = None, {}
    for line_number, raw in enumerate(source.splitlines(), 1):
        tokens = raw.split("#", 1)[0].split()
        if not tokens:
            continue
        try:
            command, *args = tokens
            if command in ("chain", "sites"):
                if spins is not None:
                    raise ValueError("Use exactly one initial chain or sites declaration.")
                if not args:
                    raise ValueError("Specify the number of sites.")
                count = _index(args[0], MAX_SITES)
                if count < 2:
                    raise ValueError("Provide at least two sites.")
                options = _options(
                    args[1:],
                    ("S", "J") if command == "chain" else ("S",),
                    ("boundary",) if command == "chain" else (),
                )
                spins = [_spin(options["S"])] * count
                if command == "chain":
                    exchange = _number(options["J"])
                    boundary = options.get("boundary", "open")
                    if boundary not in ("open", "periodic"):
                        raise ValueError("boundary must be open or periodic.")
                    edges = {(i, i + 1): exchange for i in range(1, count)}
                    if boundary == "periodic":
                        if count < 3:
                            raise ValueError("A periodic chain needs at least three sites.")
                        edges[(1, count)] = exchange
            elif command in ("site", "bond", "remove"):
                if spins is None:
                    raise ValueError("Start with chain N S=... J=... or sites N S=....")
                count = len(spins)
                endpoints = 1 if command == "site" else 2
                if len(args) < endpoints:
                    raise ValueError(f"{command} needs {endpoints} site number(s).")
                sites = [_index(arg, count) for arg in args[:endpoints]]
                required = {"site": ("S",), "bond": ("J",), "remove": ()}[command]
                options = _options(args[endpoints:], required)
                if command == "site":
                    spins[sites[0] - 1] = _spin(options["S"])
                else:
                    i, j = sorted(sites)
                    if i == j:
                        raise ValueError("A connection must join two different sites.")
                    if command == "bond":
                        edges[(i, j)] = _number(options["J"])
                    elif (i, j) not in edges:
                        raise ValueError(f"Connection {i}–{j} does not exist.")
                    else:
                        del edges[(i, j)]
            else:
                raise ValueError(
                    f"Unknown command {command!r}; use chain, sites, site, bond or remove."
                )
        except ValueError as error:
            raise ValueError(f"Line {line_number}: {error}") from error
    if spins is None:
        raise ValueError("Start with chain N S=... J=... or sites N S=....")
    return normalize_spin_graph(
        {
            "site_spins": spins,
            "exchange_edges": [
                {"i": i, "j": j, "J_meV": value} for (i, j), value in sorted(edges.items())
            ],
            "site_positions": drawing_positions(len(spins)),
        }
    )


def _format(value):
    return "?" if value is None else repr(float(value))


def format_graph_text(graph):
    """Compact topology text, preserving explicit zeros and unreviewed values.

    Positions belong to the drawing/complete JSON, not this topology language.
    A '?' is a visible placeholder that must be filled before text can be applied.
    """
    spins = graph.get("site_spins", [])
    if not spins:
        return "# Start with: chain 4 S=1/2 J=1\n"
    count = len(spins)
    common_spin = Counter(spins).most_common(1)[0][0]
    edges = {
        tuple(sorted((edge["i"], edge["j"]))): edge["J_meV"]
        for edge in graph.get("exchange_edges", [])
    }
    backbone = {(i, i + 1) for i in range(1, count)}
    is_chain = bool(backbone) and backbone <= edges.keys()
    lines = ["# Spins S; exchanges J in meV. Site labels start at 1."]
    base_edges = set()
    common_j = None
    if is_chain:
        common_j = Counter(edges[pair] for pair in sorted(backbone)).most_common(1)[0][0]
        periodic = count > 2 and (1, count) in edges
        base_edges = backbone | ({(1, count)} if periodic else set())
        lines.append(
            f"chain {count} S={_format(common_spin)} J={_format(common_j)}"
            + (" boundary=periodic" if periodic else "")
        )
    else:
        lines.append(f"sites {count} S={_format(common_spin)}")
    lines += [
        f"site {i} S={_format(spin)}" for i, spin in enumerate(spins, 1) if spin != common_spin
    ]
    lines += [
        f"bond {i} {j} J={_format(value)}"
        for (i, j), value in sorted(edges.items())
        if (i, j) not in base_edges or value != common_j
    ]
    return "\n".join(lines) + "\n"
