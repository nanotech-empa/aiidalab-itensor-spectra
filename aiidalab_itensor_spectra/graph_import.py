"""Constrained CDXML topology import; unknown S/J stay unset for explicit review."""

import math
import re
from fractions import Fraction
from xml.etree import ElementTree as ET


def _name(element):
    return element.tag.rsplit("}", 1)[-1]


def _label(element):
    return "".join(element.itertext()).strip()


def _quantity(text, symbol):
    match = re.fullmatch(rf"\s*{symbol}\s*=\s*([-+]?\d+(?:\.\d+)?(?:/\d+)?)\s*(?:meV)?\s*", text)
    if not match:
        return None
    value = float(Fraction(match.group(1)))
    if not math.isfinite(value):
        raise ValueError("Imported values must be finite")
    return value


def import_cdxml(content):
    """Import one fragment of n/b nodes, not arbitrary graphical line objects.

    CDXML chemical elements and bond orders never determine S or J. An explicit
    Spin/J_meV attribute or exact S=.../J=... attached label is recognized.
    """
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")
    if len(content) > 2_000_000 or "<!ENTITY" in content.upper():
        raise ValueError("Use a CDXML file smaller than 2 MB without entity declarations")
    # Ordinary ChemDraw exports name an external CDXML DTD. Remove that declaration;
    # never resolve/fetch it, and reject internal subsets or other DTD syntax.
    content = re.sub(
        r"<!DOCTYPE\s+CDXML\s+SYSTEM\s+[\"'][^\"']*[\"']\s*>", "", content, flags=re.IGNORECASE
    )
    if "<!DOCTYPE" in content.upper():
        raise ValueError("Internal or unsupported CDXML DTDs are not accepted")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as error:
        raise ValueError("Invalid CDXML XML") from error
    fragments = [
        e for e in root.iter() if _name(e) == "fragment" and any(_name(c) == "n" for c in e)
    ]
    if len(fragments) != 1:
        raise ValueError("Import requires exactly one CDXML fragment containing nodes")
    fragment = fragments[0]
    if any(_name(e) in {"fragment", "bracketedgroup", "crossingbond"} for e in list(fragment)):
        raise ValueError("Nested fragments and repeat groups require expansion before import")
    nodes = [e for e in fragment if _name(e) == "n"]
    mapping, spins, positions = {}, [], []
    for index, node in enumerate(nodes, 1):
        identity = node.get("id")
        if not identity or identity in mapping:
            raise ValueError("Every imported node needs a unique id")
        mapping[identity] = index
        spin = (
            float(Fraction(node.get("Spin"))) if node.get("Spin") else _quantity(_label(node), "S")
        )
        spins.append(spin)
        coordinate = node.get("p", "").split()
        if len(coordinate) != 2:
            raise ValueError('Every node requires a CDXML p="x y" drawing coordinate')
        point = [float(x) for x in coordinate]
        if not all(math.isfinite(x) for x in point):
            raise ValueError("Drawing coordinates must be finite")
        positions.append(point)
    edges = []
    for bond in [e for e in fragment if _name(e) == "b"]:
        if bond.get("B") not in mapping or bond.get("E") not in mapping:
            raise ValueError("A bond references an unknown node")
        raw = bond.get("J_meV")
        coupling = float(raw) if raw else _quantity(_label(bond), "J")
        i, j = sorted((mapping[bond.get("B")], mapping[bond.get("E")]))
        edges.append({"i": i, "j": j, "J_meV": coupling})
    if not edges:
        raise ValueError(
            "No CDXML bonds were found; graphical strokes are not interpreted as exchange connections"
        )
    # Fit the imported geometry in the editor; coordinates never set exchanges.
    xs, ys = zip(*positions)
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    scale = min(620 / max(span_x, 1), 200 / max(span_y, 1))
    positions = [
        [400 + (x - (min(xs) + max(xs)) / 2) * scale, 160 + (y - (min(ys) + max(ys)) / 2) * scale]
        for x, y in positions
    ]
    return {"site_spins": spins, "exchange_edges": edges, "site_positions": positions}
