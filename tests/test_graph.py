"""Independent analytic and import checks for the safe local graph workbench."""

from datetime import UTC

import numpy as np
import pytest

from aiidalab_itensor_spectra.graph_exact import solve_graph
from aiidalab_itensor_spectra.graph_import import import_cdxml
from aiidalab_itensor_spectra.graph_schema import GRAPH_MODEL_IDENTIFIER
from aiidalab_itensor_spectra.models import MODEL_REGISTRY, collect_parameters


def graph(spins, edges):
    return {
        "site_spins": spins,
        "exchange_edges": [{"i": i, "j": j, "J_meV": jval} for i, j, jval in edges],
    }


def test_antiferromagnetic_dimer_energy_weights_and_correlations():
    r = solve_graph(graph([0.5] * 2, [(1, 2, 1)]))
    assert r["energies_meV"] == pytest.approx([-0.75, 0.25, 0.25, 0.25])
    assert r["ground_degeneracy"] == 1
    assert r["correlations"][(1, 2)] == pytest.approx(-0.75)
    for omega, weight in r["transitions"].values():
        assert np.sum(weight) == pytest.approx(0.75)
        assert np.sum(weight[omega > 0.5]) == pytest.approx(0.75)


def test_frustrated_triangle_and_ferromagnetic_degeneracy():
    r = solve_graph(graph([0.5] * 3, [(1, 2, 1), (2, 3, 1), (1, 3, 1)]))
    assert r["energies_meV"] == pytest.approx([-0.75] * 4 + [0.75] * 4)
    assert r["ground_degeneracy"] == 4
    for omega, weight in r["transitions"].values():
        assert sum(weight) == pytest.approx(0.75)
    assert solve_graph(graph([0.5] * 2, [(1, 2, -1)]))["ground_degeneracy"] == 3


def test_mixed_spin_branch_obeys_energy_and_local_sum_rules():
    g = graph([0.5, 1, 0.5, 0.5], [(1, 2, 0.8), (2, 3, -0.3), (2, 4, 1.1)])
    r = solve_graph(g)
    assert sum(
        e["J_meV"] * r["correlations"][(e["i"], e["j"])] for e in g["exchange_edges"]
    ) == pytest.approx(r["energies_meV"][0])
    for site, (_, weight) in r["transitions"].items():
        spin = g["site_spins"][site - 1]
        assert sum(weight) == pytest.approx(spin * (spin + 1))


def test_size_limit_checked_before_allocating_matrices():
    with pytest.raises(ValueError, match="limited"):
        solve_graph(graph([10] * 8, [(1, 2, 1)]))


def test_model_registry_expands_graph_without_chain_bond_inference():
    model = MODEL_REGISTRY[GRAPH_MODEL_IDENTIFIER]
    p = collect_parameters(
        model.identifier, {item.key: item.default for item in model.basic + model.advanced}
    )
    assert len(p["exchange_edges"]) == 4
    assert "couplings_meV" not in p


def test_cdxml_preserves_topology_and_requires_unlabelled_values_to_be_reviewed():
    xml = """<!DOCTYPE CDXML SYSTEM "https://example.invalid/CDXML.dtd"><CDXML><page><fragment>
    <n id="5" p="1000 1000" Element="6"><t><s>S=1/2</s></t></n><n id="9" p="1100 1000"/>
    <n id="11" p="1050 1200" Spin="1"/><b B="5" E="9" Order="2"/><b B="11" E="5" J_meV="-0.2"/>
    </fragment></page></CDXML>"""
    g = import_cdxml(xml)
    assert g["site_spins"] == [0.5, None, 1]
    assert g["exchange_edges"] == [{"i": 1, "j": 2, "J_meV": None}, {"i": 1, "j": 3, "J_meV": -0.2}]
    assert all(0 < x < 800 and 0 < y < 340 for x, y in g["site_positions"])
    with pytest.raises(ValueError):
        solve_graph(g)


@pytest.mark.parametrize(
    "xml",
    [
        "<broken>",
        '<!DOCTYPE CDXML [<!ENTITY x "x">]><CDXML/>',
        '<CDXML><fragment><n id="1" p="0 0"/><n id="1" p="1 1"/></fragment></CDXML>',
    ],
)
def test_unsupported_or_unsafe_cdxml_is_rejected(xml):
    with pytest.raises(ValueError):
        import_cdxml(xml)


def test_workbench_solves_without_loading_aiida_profile(monkeypatch):
    import aiida

    monkeypatch.setattr(
        aiida,
        "load_profile",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must stay local")),
    )
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    widget = GraphWorkbench()
    widget._solve()
    assert widget.result["dimension"] == 16
    assert "image/png" in widget.results.outputs[0]["data"]
    assert "⟨Sᵢ·Sⱼ⟩" in widget.results.outputs[1]["data"]["text/html"]
    widget.editor.canvas.selected_site = 3
    assert widget.site.value == 3
    assert len(widget.results.outputs) == 2
    assert "image/png" in widget.results.outputs[0]["data"]
    changed = dict(widget.editor.value)
    changed["site_spins"] = [1, 0.5, 0.5, 0.5]
    widget.editor.value = changed
    assert widget.result is None
    widget.close()


def test_submission_form_exposes_graph_but_cannot_use_existing_production_codes(monkeypatch):
    from aiidalab_itensor_spectra import widgets
    from aiidalab_itensor_spectra.models import supports_graph_submission

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", list)
    form = widgets.SubmissionWidget()
    if supports_graph_submission():
        form.model.value = GRAPH_MODEL_IDENTIFIER
        assert "spin_graph" in form.inputs
        assert form.submit_button.disabled
        assert not form.sectors.disabled
    else:
        assert GRAPH_MODEL_IDENTIFIER not in [value for _, value in form.model.options]
    form.close()


def test_unreviewed_cdxml_values_reach_widget_without_becoming_defaults():
    from datetime import datetime

    from aiidalab_itensor_spectra.graph_editor import SpinGraphEditor

    xml = b'<CDXML><fragment><n id="1" p="0 0"/><n id="2" p="1 0"/><b B="1" E="2"/></fragment></CDXML>'
    editor = SpinGraphEditor()
    editor.upload.value = (
        {
            "name": "unknown.cdxml",
            "type": "text/xml",
            "size": len(xml),
            "content": memoryview(xml),
            "last_modified": datetime.now(UTC),
        },
    )
    assert editor.value["site_spins"] == [None, None]
    assert editor.value["exchange_edges"][0]["J_meV"] is None
    assert "Edit the missing values" in editor.review.value
    editor.close()


def test_app_and_workflow_agree_on_spin_graphs():
    from aiida_itensor_spin.graphs import normalize_spin_graph as backend_graph
    from aiidalab_itensor_spectra.graph_schema import normalize_spin_graph as app_graph

    valid = graph([1, 0.5, 1], [(3, 2, -0.4), (2, 1, 0.8)])
    valid["site_positions"] = [[1, 0], [0, 1], [-1, 0]]
    assert app_graph(valid) == backend_graph(valid)
    for invalid in (graph([1, 0.3], [(1, 2, 1)]), graph([1, 1], [(1, 2, 0.5), (2, 1, 0.5)])):
        for normalize in (app_graph, backend_graph):
            with pytest.raises(ValueError):
                normalize(invalid)
