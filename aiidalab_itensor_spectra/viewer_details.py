"""Small, read-only HTML summaries from serialized scientific inputs/results."""

import html
import json
from fractions import Fraction
from itertools import groupby

from aiida_itensor_spin.contracts import MODEL_IDENTIFIER

from .graph_schema import GRAPH_MODEL_IDENTIFIER
from .models import MODEL_REGISTRY


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.10g}" if isinstance(value, float) else str(value)


def _spin(value):
    return "—" if value is None else str(Fraction(float(value)).limit_denominator(2))


def chain_rows(parameters, metadata):
    """Expand stored general or impurity-model inputs into site/bond rows."""
    values = {**metadata, **parameters}
    length = int(values.get("length", 0))
    spins = values.get("site_spins")
    bonds = values.get("couplings_meV")
    if values.get("model") == MODEL_IDENTIFIER:
        impurity = values.get("impurity_site")
        if impurity is not None and 1 <= int(impurity) <= length:
            spins = [0.5 if site == int(impurity) else 1.0 for site in range(1, length + 1)]
            bonds = [values.get("J_meV") for _ in range(max(0, length - 1))]
            if int(impurity) > 1:
                bonds[int(impurity) - 2] = values.get("JL_meV")
            if int(impurity) < length:
                bonds[int(impurity) - 1] = values.get("JR_meV")
    spins = spins if isinstance(spins, (list, tuple)) else []
    bonds = bonds if isinstance(bonds, (list, tuple)) else []
    return [
        (site, spins[site - 1] if site <= len(spins) else None,
         bonds[site - 1] if site <= len(bonds) else None)
        for site in range(1, length + 1)
    ]


def _series_summary(values, *, bonds=False):
    groups = [(value, list(items)) for value, items in groupby(enumerate(values, 1), key=lambda item: item[1])]
    if len(groups) > 8:
        return f"{len(values)} individually specified values; see the full site/bond table below."
    pieces = []
    for value, items in groups:
        first, last = items[0][0], items[-1][0]
        if bonds:
            position = f"{first}–{first + 1}" if first == last else f"{first}–{first + 1} … {last}–{last + 1}"
            pieces.append(f"bond{'s' if first != last else ''} {position}: {_number(value)} meV")
        else:
            position = str(first) if first == last else f"{first}–{last}"
            pieces.append(f"site{'s' if first != last else ''} {position}: S={_spin(value)}")
    return "; ".join(pieces) or "Not recorded."


def input_summary_html(parameters, metadata, spectral_parameters):
    """Show exact stored S/J and effective numerical controls without UI defaults."""
    model_identifier = parameters.get("model", metadata.get("model", "unknown"))
    model = MODEL_REGISTRY.get(model_identifier)
    model_name = model.label if model else str(model_identifier)
    if model_identifier == GRAPH_MODEL_IDENTIFIER:
        from .graph_summary import graph_summary_html
        return graph_summary_html(parameters, metadata, spectral_parameters)
    rows = chain_rows(parameters, metadata)
    spins = [row[1] for row in rows]
    bonds = [row[2] for row in rows[:-1]]
    table_rows = "".join(
        f"<tr><td>{site}</td><td>{_spin(spin)}</td><td>{_number(bond)}</td></tr>"
        for site, spin, bond in rows
    )
    effective = {**parameters, **spectral_parameters}
    # A sector ensemble's parent parameters need not name the selected sector.
    if "target_twice_sz" in metadata:
        effective["target_twice_sz"] = metadata["target_twice_sz"]
    definitions = {item.key: item for item in (*model.basic, *model.advanced)} if model else {}
    excluded = {"site_spins", "couplings_meV"}
    numerical_rows = []
    for key, value in effective.items():
        if key in excluded:
            continue
        definition = definitions.get(key)
        label = definition.label if definition else key.replace("_", " ")
        unit = f" ({definition.unit})" if definition and definition.unit else ""
        if key == "max_bond_dimension":
            label = "Maximum spectral bond dimension"
            rendered = "unlimited (0)" if value == 0 else str(value)
        else:
            rendered = _number(value)
        numerical_rows.append(
            f"<tr><td>{html.escape(label + unit)}</td><td>{html.escape(rendered)}</td></tr>"
        )
    snapshots = json.dumps({"ground_state_inputs": parameters, "spectral_inputs": spectral_parameters}, indent=2)
    return (
        "<h3>Input parameters</h3>"
        f"<div><b>Model:</b> {html.escape(model_name)}</div>"
        f"<div><b>Spins:</b> {html.escape(_series_summary(spins))}</div>"
        f"<div><b>Exchange J:</b> {html.escape(_series_summary(bonds, bonds=True))}</div>"
        "<details style='margin:8px 0'><summary>Every site and nearest-neighbour bond</summary>"
        "<div style='max-height:340px;overflow:auto'><table class='its-table'><thead><tr>"
        "<th>Site i</th><th>Spin Sᵢ</th><th>Jᵢ,ᵢ₊₁ (meV)</th></tr></thead><tbody>"
        + table_rows + "</tbody></table></div></details>"
        "<details style='margin:8px 0'><summary>Numerical and other input parameters</summary>"
        "<table class='its-table'><thead><tr><th>Parameter</th><th>Value</th></tr></thead><tbody>"
        + "".join(numerical_rows) + "</tbody></table>"
        "<div class='its-help'>The spectral cutoff is an MPS truncation threshold, not "
        "a guaranteed error bound on the final spectrum. Values come from stored inputs.</div>"
        "</details><details><summary>Exact stored input values (JSON)</summary>"
        f"<pre style='max-height:300px;overflow:auto'>{html.escape(snapshots)}</pre></details>"
    )


def task_details_html(rows):
    """One row per task; distinguish observed dimensions from requested limits."""
    cells = []
    for row in sorted(rows, key=lambda item: item["task"]):
        peak = row.get("max_observed_bond_dimension")
        cap = row.get("max_bond_dimension")
        cap_text = "—" if cap is None else ("unlimited" if cap == 0 else str(cap))
        measured = peak is not None
        discarded = _number(row.get("max_discarded_weight")) if measured else "—"
        reached = row.get("cap_reached_bonds")
        exceeded = row.get("cutoff_exceeded_bonds")
        cap_status = "—" if reached is None else ("yes" if reached > 0 else "no")
        values = [row["task"], row["state"], row["site"], row["channel"],
                  f"{row['seconds']:.2f}", "not recorded" if peak is None else peak,
                  cap_text, cap_status, discarded, "—" if exceeded is None else exceeded]
        cells.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in values) + "</tr>")
    return (
        "<div class='its-help'>Peak bond dimension is the maximum measured over MPS "
        "compressions in that task, not the requested cap. Missing legacy measurements "
        "are shown as not recorded. Discarded weight is not a final-spectrum error bound.</div>"
        "<div style='max-height:360px;overflow:auto'><table class='its-table'><thead><tr>"
        "<th>Task</th><th>State</th><th>Site</th><th>Channel</th><th>Time (s)</th>"
        "<th>Peak bond dim.</th><th>Bond cap</th><th>Cap hit?</th><th>Max discarded weight</th>"
        "<th>Cutoff violations</th></tr></thead><tbody>" + "".join(cells) + "</tbody></table></div>"
    )
