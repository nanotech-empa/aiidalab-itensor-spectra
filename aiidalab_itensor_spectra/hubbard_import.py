"""Carbon CDXML import with explicit, user-selected Hubbard defaults."""

from xml.etree import ElementTree as ET

from .graph_import import import_cdxml
from .hubbard import normalize_model


def import_carbon_cdxml(content, u, t, v):
    drawing = import_cdxml(content)
    root = ET.fromstring(content)
    nodes = [
        e
        for fragment in root.iter()
        if fragment.tag.rsplit("}", 1)[-1] == "fragment"
        for e in fragment
        if e.tag.rsplit("}", 1)[-1] == "n"
    ]
    if any(
        node.get("Element", "6") != "6" or node.get("NodeType", "Element") != "Element"
        for node in nodes
    ):
        raise ValueError(
            "Hubbard CDXML import currently accepts carbon nodes only. Remove explicit hydrogens, heteroatoms and abbreviations before importing the π-orbital graph."
        )
    count = len(drawing["site_spins"])
    return normalize_model(
        {
            "sites": [{"U_eV": u} for _ in range(count)],
            "hoppings": [{"i": e["i"], "j": e["j"], "t_eV": t} for e in drawing["exchange_edges"]],
            "interactions": [
                {"i": e["i"], "j": e["j"], "V_eV": v} for e in drawing["exchange_edges"]
            ],
            "electrons": count,
            "two_sz": count % 2,
            "site_positions": drawing["site_positions"],
        }
    )
