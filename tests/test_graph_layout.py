"""Drawing layout must improve geometry without changing a physical model."""

import asyncio
import json
from copy import deepcopy

import numpy as np

from aiidalab_itensor_spectra.graph_layout import arrange_graph, layout_quality
from aiidalab_itensor_spectra.graph_text import parse_graph_text

EXAMPLE = """sites 6 S=0.5
site 5 S=1
site 6 S=1
bond 1 2 J=1
bond 1 3 J=0.2
bond 2 3 J=0.7
bond 2 4 J=0.8
bond 4 5 J=0.5
bond 5 6 J=0.2
"""


def test_triangle_with_tail_is_spaced_and_has_no_bonds_through_sites():
    graph = parse_graph_text(EXAMPLE)
    graph["site_positions"] = [[100 + 30 * i, 100] for i in range(6)]
    before = deepcopy(graph)
    result = arrange_graph(graph)
    edges = [(edge["i"] - 1, edge["j"] - 1) for edge in result["exchange_edges"]]
    quality = layout_quality(result["site_positions"], edges)
    assert quality["overlaps"] == quality["through_sites"] == quality["crossings"] == 0
    assert graph == before
    assert result["site_spins"] == graph["site_spins"]
    assert result["exchange_edges"] == graph["exchange_edges"]


def test_folded_chain_and_disconnected_components_preserve_labels():
    chain = parse_graph_text("chain 50 S=1/2 J=1")
    graph = arrange_graph(chain)
    edges = [(e["i"] - 1, e["j"] - 1) for e in graph["exchange_edges"]]
    assert layout_quality(graph["site_positions"], edges)["overlaps"] == 0
    disconnected = {
        "site_spins": [0.5] * 7,
        "exchange_edges": [{"i": 1, "j": 4, "J_meV": 0}, {"i": 2, "j": 5, "J_meV": -0.3}],
    }
    result = arrange_graph(disconnected)
    assert result["exchange_edges"] == disconnected["exchange_edges"]
    assert layout_quality(result["site_positions"], [(0, 3), (1, 4)])["overlaps"] == 0


def test_arrangement_preserves_solved_results_and_explicit_mps_order():
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    workbench = GraphWorkbench()
    workbench.load_graph_text(EXAMPLE)
    workbench._solve()
    result = workbench.result
    workbench.dmrg_controls.order.value = "6, 5, 4, 3, 2, 1"
    order = workbench.dmrg_controls.order_value()
    physical = json.dumps(
        {k: workbench.editor.value[k] for k in ("site_spins", "exchange_edges")}, sort_keys=True
    )
    workbench.editor.arrange_graph()
    assert workbench.result is result
    assert workbench.dmrg_controls.order_value() == order
    assert (
        json.dumps(
            {k: workbench.editor.value[k] for k in ("site_spins", "exchange_edges")}, sort_keys=True
        )
        == physical
    )
    workbench.close()


def test_new_bonds_arrange_once_but_toggle_import_and_parameter_edits_preserve_geometry():
    from aiidalab_itensor_spectra.graph_editor import SpinGraphEditor

    graph = parse_graph_text("chain 4 S=1/2 J=1")
    graph["site_positions"] = [[100, 100], [140, 100], [180, 100], [220, 100]]
    editor = SpinGraphEditor(graph)
    changed = deepcopy(graph)
    changed["exchange_edges"].append({"i": 1, "j": 3, "J_meV": 0.2})
    editor.value = changed
    assert editor.value["site_positions"] != changed["site_positions"]
    editor.canvas.auto_arrange = False
    changed = deepcopy(editor.value)
    changed["exchange_edges"].append({"i": 1, "j": 4, "J_meV": 0.1})
    editor.value = changed
    assert editor.value == changed
    editor.canvas.auto_arrange = True
    editor.set_graph(graph, preserve_layout=True)
    assert editor.value == graph
    changed = deepcopy(graph)
    changed["exchange_edges"][0]["J_meV"] = -2
    editor.value = changed
    assert editor.value["site_positions"] == graph["site_positions"]
    editor.canvas.layout_request += 1
    assert not np.array_equal(editor.value["site_positions"], graph["site_positions"])
    editor.close()


def test_canvas_events_defer_layout_until_widget_link_finishes_and_import_cancels_it():
    from aiidalab_itensor_spectra.graph_editor import SpinGraphEditor

    async def exercise():
        graph = parse_graph_text("chain 4 S=1/2 J=1")
        editor = SpinGraphEditor(graph)
        changed = deepcopy(graph)
        changed["exchange_edges"].append({"i": 1, "j": 3, "J_meV": 0.2})
        editor.canvas.value = changed
        await asyncio.sleep(0)
        assert editor.value["site_positions"] != changed["site_positions"]
        changed = deepcopy(editor.value)
        changed["exchange_edges"].append({"i": 1, "j": 4, "J_meV": 0.1})
        editor.canvas.value = changed
        editor.set_graph(graph, preserve_layout=True)
        await asyncio.sleep(0)
        assert editor.value == graph
        editor.canvas.value = changed
        editor.close()
        await asyncio.sleep(0)
        assert editor._layout_handle.cancelled()

    asyncio.run(exercise())
