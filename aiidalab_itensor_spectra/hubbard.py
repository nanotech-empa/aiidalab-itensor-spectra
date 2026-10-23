"""Real, spin-independent extended Hubbard models on labeled orbital graphs.

H = -sum_{i<j,sigma} t_ij (c†_i c_j + c†_j c_i)
    + sum_i (U_i n_up n_down + epsilon_i n_i) + sum_{i<j} V_ij n_i n_j.
Each pair is counted once. Density interactions are unshifted, with no background.
"""

import math
from copy import deepcopy

from .graph_text import MAX_SITES, MAX_TEXT, _index, _number, _options, drawing_positions

MODEL_IDENTIFIER = "hubbard_graph_v1"
ED_LIMIT = 1024


def normalize_model(model):
    if not isinstance(model, dict):
        raise ValueError("A Hubbard model must be an object.")  # noqa: TRY004 -- public validation error
    allowed = {
        "sites",
        "hoppings",
        "interactions",
        "electrons",
        "two_sz",
        "site_positions",
        "reference",
    }
    if set(model) - allowed:
        raise ValueError(
            "Unknown Hubbard model field(s): " + ", ".join(sorted(set(model) - allowed))
        )
    sites = model.get("sites", [])
    if not isinstance(sites, list) or not 2 <= len(sites) <= MAX_SITES:
        raise ValueError(f"Provide 2–{MAX_SITES} orbitals.")

    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Hubbard parameters must be finite real numbers in eV.")
        return float(value)

    result = {"sites": []}
    for site in sites:
        if not isinstance(site, dict) or set(site) - {"U_eV", "epsilon_eV"} or "U_eV" not in site:
            raise ValueError("Each orbital needs U_eV and optionally epsilon_eV.")
        result["sites"].append(
            {"U_eV": number(site["U_eV"]), "epsilon_eV": number(site.get("epsilon_eV", 0))}
        )
    count = len(sites)
    for name, quantity in (("hoppings", "t_eV"), ("interactions", "V_eV")):
        entries = model.get(name, [])
        if not isinstance(entries, list) or len(entries) > count * (count - 1) // 2:
            raise ValueError(f"Invalid {name} list.")
        seen, rows = set(), []
        for edge in entries:
            if not isinstance(edge, dict) or set(edge) != {"i", "j", quantity}:
                raise ValueError(f"Each {name} entry needs i, j and {quantity}.")
            i, j = edge["i"], edge["j"]
            if (
                type(i) is not int
                or type(j) is not int
                or not 1 <= i <= count
                or not 1 <= j <= count
                or i == j
            ):
                raise ValueError("Each connection needs two different existing orbital labels.")
            pair = tuple(sorted((i, j)))
            if pair in seen:
                raise ValueError(f"Repeated {name} pair {pair}; count each pair once.")
            seen.add(pair)
            rows.append({"i": pair[0], "j": pair[1], quantity: number(edge[quantity])})
        result[name] = sorted(rows, key=lambda edge: (edge["i"], edge["j"]))
    electrons, two_sz = model.get("electrons", count), model.get("two_sz", count % 2)
    if type(electrons) is not int or type(two_sz) is not int or not 0 <= electrons <= 2 * count:
        raise ValueError("Electron number and 2Sz must be integers, with 0 ≤ electrons ≤ 2L.")
    if (
        (electrons + two_sz) % 2
        or not 0 <= (electrons + two_sz) // 2 <= count
        or not 0 <= (electrons - two_sz) // 2 <= count
    ):
        raise ValueError("Electron number and Sz do not define an allowed occupation sector.")
    result.update(electrons=electrons, two_sz=two_sz)
    positions = model.get("site_positions", drawing_positions(count))
    if (
        not isinstance(positions, list)
        or len(positions) != count
        or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in positions)
    ):
        raise ValueError("Provide one two-dimensional drawing position per orbital.")
    result["site_positions"] = [[number(x), number(y)] for x, y in positions]
    if "reference" in model:
        # Reference metadata never changes the Hamiltonian or sector.
        if not isinstance(model["reference"], dict):
            raise ValueError("Reference metadata must be an object.")
        result["reference"] = deepcopy(model["reference"])
    return result


def sector_dimension(model):
    count, electrons, two_sz = len(model["sites"]), model["electrons"], model["two_sz"]
    return math.comb(count, (electrons + two_sz) // 2) * math.comb(count, (electrons - two_sz) // 2)


def parse_text(source):
    if not isinstance(source, str) or len(source) > MAX_TEXT:
        raise ValueError("Hubbard text must be at most 65,536 characters.")
    model, hoppings, interactions = None, {}, {}
    for line, raw in enumerate(source.splitlines(), 1):
        tokens = raw.split("#", 1)[0].split()
        if not tokens:
            continue
        command, *args = tokens
        try:
            if command in {"sites", "chain"}:
                if model is not None:
                    raise ValueError("Use one initial sites or chain declaration.")
                if not args:
                    raise ValueError("Specify the number of orbitals.")
                count = _index(args[0], MAX_SITES)
                if count < 2:
                    raise ValueError("Provide at least two orbitals.")
                options = _options(
                    args[1:],
                    ("U", "t") if command == "chain" else ("U",),
                    ("V", "epsilon", "boundary") if command == "chain" else ("epsilon",),
                )
                model = {
                    "sites": [
                        {
                            "U_eV": _number(options["U"]),
                            "epsilon_eV": _number(options.get("epsilon", "0")),
                        }
                        for _ in range(count)
                    ],
                    "electrons": count,
                    "two_sz": count % 2,
                }
                if command == "chain":
                    boundary = options.get("boundary", "open")
                    if boundary not in {"open", "periodic"} or boundary == "periodic" and count < 3:
                        raise ValueError(
                            "Use boundary=open, or periodic with at least three orbitals."
                        )
                    pairs = [(i, i + 1) for i in range(1, count)]
                    if boundary == "periodic":
                        pairs.append((1, count))
                    hoppings = {pair: _number(options["t"]) for pair in pairs}
                    interactions = (
                        {pair: _number(options["V"]) for pair in pairs} if "V" in options else {}
                    )
            elif model is None:
                raise ValueError("Start with sites L U=... or chain L t=... U=... V=....")
            elif command in {"electrons", "Sz"}:
                if len(args) != 1:
                    raise ValueError(f"Use {command} followed by one value.")
                value = _number(args[0]) * (2 if command == "Sz" else 1)
                if value != round(value):
                    raise ValueError("Electrons must be an integer; Sz an integer or half-integer.")
                model["electrons" if command == "electrons" else "two_sz"] = int(value)
            elif command == "site":
                if not args:
                    raise ValueError("Specify an orbital label.")
                index = _index(args[0], len(model["sites"]))
                options = _options(args[1:], (), ("U", "epsilon"))
                if not options:
                    raise ValueError("Specify U and/or epsilon.")
                model["sites"][index - 1].update(
                    {
                        ("U_eV" if key == "U" else "epsilon_eV"): _number(value)
                        for key, value in options.items()
                    }
                )
            elif command in {"bond", "remove"}:
                if len(args) < 2:
                    raise ValueError("Specify two orbital labels.")
                pair = tuple(sorted(_index(arg, len(model["sites"])) for arg in args[:2]))
                if pair[0] == pair[1]:
                    raise ValueError("A connection must join different orbitals.")
                if command == "remove":
                    if len(args) != 3 or args[2] not in {"t", "V", "all"}:
                        raise ValueError("Use remove i j t, V or all.")
                    if args[2] in {"t", "all"}:
                        hoppings.pop(pair, None)
                    if args[2] in {"V", "all"}:
                        interactions.pop(pair, None)
                else:
                    options = _options(args[2:], (), ("t", "V"))
                    if not options:
                        raise ValueError("Specify t and/or V.")
                    if "t" in options:
                        hoppings[pair] = _number(options["t"])
                    if "V" in options:
                        interactions[pair] = _number(options["V"])
            else:
                raise ValueError(f"Unknown command {command!r}.")
        except ValueError as error:
            raise ValueError(f"Line {line}: {error}") from error
    if model is None:
        raise ValueError("Start with sites L U=... or chain L t=... U=... V=....")
    model["hoppings"] = [{"i": i, "j": j, "t_eV": value} for (i, j), value in hoppings.items()]
    model["interactions"] = [
        {"i": i, "j": j, "V_eV": value} for (i, j), value in interactions.items()
    ]
    return normalize_model(model)


def format_text(model):
    model = normalize_model(model)
    lines = [
        "# Hubbard parameters in eV; H hopping = -t(c†i cj + c†j ci).",
        "# V multiplies ni*nj; each pair counted once, without a neutral background.",
        f"sites {len(model['sites'])} U={model['sites'][0]['U_eV']!r}",
        f"electrons {model['electrons']}",
        f"Sz {model['two_sz'] / 2:g}",
    ]
    for index, site in enumerate(model["sites"], 1):
        if site != {"U_eV": model["sites"][0]["U_eV"], "epsilon_eV": 0.0}:
            lines.append(f"site {index} U={site['U_eV']!r} epsilon={site['epsilon_eV']!r}")
    edges = {}
    for group, key in (("hoppings", "t_eV"), ("interactions", "V_eV")):
        for edge in model[group]:
            edges.setdefault((edge["i"], edge["j"]), []).append(
                f"{key.split('_')[0]}={edge[key]!r}"
            )
    lines += [f"bond {i} {j} " + " ".join(values) for (i, j), values in sorted(edges.items())]
    return "\n".join(lines) + "\n"


def interaction_supports(model):
    """Normalized nonlocal weights; fermion strings do not add physical edges."""
    # Four hopping words each contribute |t|/2 in the dimension-four local basis.
    # The nonlocal part of n_i*n_j is (n_i-I)*(n_j-I), with normalized norm 1/2.
    # This centers only the heuristic's weight; the Hamiltonian stays unshifted.
    weights = {}
    for group, key, factor in (("hoppings", "t_eV", 2.0), ("interactions", "V_eV", 0.5)):
        for edge in model[group]:
            pair = edge["i"], edge["j"]
            weights[pair] = weights.get(pair, 0) + factor * abs(edge[key])
    return [(pair, weight) for pair, weight in weights.items() if weight]


def drawing_graph(model):
    pairs = {
        tuple(sorted((e["i"], e["j"]))) for key in ("hoppings", "interactions") for e in model[key]
    }
    return {
        "site_spins": [0.5] * len(model["sites"]),
        "exchange_edges": [{"i": i, "j": j, "J_meV": 0} for i, j in sorted(pairs)],
        "site_positions": deepcopy(model["site_positions"]),
    }


def phenalenyl(theta=0):
    """Figure S4(a), with the original site labels/order from Figure S10.

    UI t is minus the paper's signed hopping matrix element (SI S1, S10-S18).
    Nearest-neighbor V is entered once per undirected carbon-carbon bond.
    """
    if type(theta) not in (int, float) or not math.isfinite(theta) or not 0 <= theta <= 90:
        raise ValueError("Use an angle from 0 to 90 degrees.")
    points = [
        (0, 1),
        (0, 3),
        (1, 0),
        (1, 2),
        (1, 4),
        (3, 0),
        (3, 2),
        (3, 4),
        (4, 1),
        (4, 3),
        (7, 2),
        (6, 1),
        (6, 3),
        (9, 2),
        (10, 1),
        (10, 3),
        (12, 1),
        (12, 3),
        (13, 0),
        (13, 2),
        (13, 4),
        (15, 0),
        (15, 2),
        (15, 4),
        (16, 1),
        (16, 3),
    ]
    points = [[x / 2, y * math.sqrt(3) / 2] for x, y in points]
    nearest = [
        (i + 1, j + 1)
        for i, a in enumerate(points)
        for j, b in enumerate(points)
        if j > i and abs(math.dist(a, b) - 1) < 1e-10
    ]
    assert len(nearest) == 31
    angle, t1, q, sigma = math.radians(theta), 2.7, 1.646, 7.28
    cosine, sine2 = math.cos(angle), math.sin(angle) ** 2
    ra, rb = math.sqrt((11 - 3 * cosine) / 2), math.sqrt((11 + 3 * cosine) / 2)

    def hopping(distance, mixing):
        return math.exp(q * (1 - distance)) * (mixing * sigma - (cosine - mixing) * t1)

    ta = hopping(ra, 3 * sine2 / (22 - 6 * cosine))
    tb = hopping(rb, -3 * sine2 / (22 + 6 * cosine))
    model = {
        "sites": [{"U_eV": 7.29} for _ in points],
        "hoppings": [
            {"i": i, "j": j, "t_eV": t1 * cosine if (i, j) == (11, 14) else t1} for i, j in nearest
        ],
        "interactions": [{"i": i, "j": j, "V_eV": 2.916} for i, j in nearest],
        "electrons": 26,
        "two_sz": 0,
        "site_positions": [[60 + x * 80, 55 + y * 80] for x, y in points],
        "reference": {
            "doi": "10.1021/acs.nanolett.4c03518",
            "theta_degrees": theta,
            "site_labels": "SI Figure S10",
            "paper_order": list(range(1, 27)),
            "target_J_meV": {0: 47, 19: 33, 32: 17}.get(theta),
            "status": "Paper reference preset; reproduction requires independently converged sector calculations.",
        },
    }
    model["hoppings"] += [
        {"i": i, "j": j, "t_eV": -value}
        for i, j, value in [(12, 15, ta), (13, 16, ta), (12, 16, tb), (13, 15, tb)]
    ]
    return normalize_model(model)
