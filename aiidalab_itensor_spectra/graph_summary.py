"""Stored graph inputs rendered without interpreting them as a chain."""

import html
import json


def graph_summary_html(parameters, metadata, spectral_parameters):
    values = {**metadata, **parameters}
    sites = "".join(
        f"<tr><td>{i}</td><td>{html.escape(str(spin))}</td></tr>"
        for i, spin in enumerate(values.get("site_spins", []), 1)
    )
    edges = "".join(
        f"<tr><td>{e['i']}–{e['j']}</td><td>{html.escape(str(e['J_meV']))}</td></tr>"
        for e in values.get("exchange_edges", [])
    )
    exact = html.escape(
        json.dumps(
            {"ground_state_inputs": parameters, "spectral_inputs": spectral_parameters}, indent=2
        )
    )
    return (
        "<h3>General spin graph — Heisenberg</h3><p>H = Σ Jᵢⱼ Sᵢ·Sⱼ. Positive J is antiferromagnetic; exchanges are in meV. Site order is recorded independently of drawing positions.</p>"
        '<table class="its-table"><tr><th>Site</th><th>Spin S</th></tr>' + sites + "</table>"
        '<table class="its-table"><tr><th>Explicit connection</th><th>J (meV)</th></tr>'
        + edges
        + "</table>"
        "<details><summary>Exact stored inputs</summary><pre>" + exact + "</pre></details>"
    )
