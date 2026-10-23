"""Text/CLI graph definitions must agree with drawing inputs and solver physics."""

import json
from base64 import b64decode
from copy import deepcopy
from datetime import UTC, datetime

import numpy as np
import pytest

from aiidalab_itensor_spectra.graph_compile import compile_graph
from aiidalab_itensor_spectra.graph_exact import solve_graph
from aiidalab_itensor_spectra.graph_text import CHAIN_EXAMPLE, format_graph_text, parse_graph_text


def physics(graph):
    return {key: graph[key] for key in ("site_spins", "exchange_edges")}


def test_chain50_defect_compiles_without_dense_matrix(monkeypatch):
    graph = parse_graph_text(CHAIN_EXAMPLE)
    assert graph["site_spins"] == [0.5] * 24 + [1] + [0.5] * 25
    edges = {(e["i"], e["j"]): e["J_meV"] for e in graph["exchange_edges"]}
    assert len(edges) == 49
    assert edges[(24, 25)] == edges[(25, 26)] == 0.4
    assert edges[(23, 24)] == edges[(26, 27)] == 1
    assert len(set(map(tuple, graph["site_positions"]))) == 50
    monkeypatch.setattr(np, "kron", lambda *a: pytest.fail("must not allocate full Hilbert space"))
    compiled = compile_graph(graph)
    assert {
        tuple(op["site"] for op in term["operators"]) for term in compiled["terms"]
    } == set(edges)
    assert physics(parse_graph_text(format_graph_text(graph))) == physics(graph)


def test_text_small_graph_has_same_energies_and_correlations_as_explicit_model():
    graph = parse_graph_text("chain 3 S=1/2 J=1\nsite 2 S=1\nbond 3 1 J=-1/4\nbond 2 3 J=0\n")
    explicit = {
        "site_spins": [0.5, 1, 0.5],
        "exchange_edges": [
            {"i": 1, "j": 2, "J_meV": 1},
            {"i": 1, "j": 3, "J_meV": -0.25},
            {"i": 2, "j": 3, "J_meV": 0},
        ],
    }
    a, b = solve_graph(graph), solve_graph(explicit)
    np.testing.assert_allclose(a["energies_meV"], b["energies_meV"], atol=1e-13)
    assert a["correlations"] == pytest.approx(b["correlations"])
    assert solve_graph(parse_graph_text("chain 2 S=1/2 J=1"))["energies_meV"][0] == pytest.approx(
        -0.75
    )


@pytest.mark.parametrize(
    "source",
    [
        "chain 4 S=1 J=2 boundary=periodic\nremove 1 4\nbond 1 3 J=-2e-2",
        "sites 4 S=1/2\nsite 4 S=3/2\nbond 4 2 J=3/4\nbond 1 3 J=0",
        "chain 3 S=1 J=1 boundary=periodic\nbond 1 3 J=2\nsite 2 S=1/2",
    ],
)
def test_arbitrary_topology_roundtrip_including_zeros_and_ring_override(source):
    graph = parse_graph_text(source)
    assert physics(parse_graph_text(format_graph_text(graph))) == physics(graph)


@pytest.mark.parametrize(
    "source, message",
    [
        ("chain 5000000 S=1/2 J=1", "128"),
        ("chain 4 S=0.6 J=1", "half-integer"),
        ("chain 4 S=1e308 J=1", "half-integer"),
        ("chain 4 S=1/2 J=nan", "number"),
        ("chain 4 S=1/2 J=1/0", "number"),
        ("chain 4 S=1/2 J=1\nsite 0 S=1", "Line 2"),
        ("chain 4 S=1/2 J=1\nbond 1 1 J=2", "different"),
        ("chain 4 S=1/2 J=1 J=2", "repeated"),
        ("chain 4 S=1/2 J=1\nchain 5 S=1 J=2", "exactly one"),
        ("chain 2 S=1/2 J=1 boundary=periodic", "three"),
        ("chain 4 S=1/2 J=1\nremove 1 4", "does not exist"),
        ("chain 4 S=1/2 J=1\nimport os", "Unknown command"),
        ("chain 4 S=1/2 J=__import__('os')", "number"),
        ("chain 4 S=1/2 J=1\nsite 2 S=?", "Line 2"),
    ],
)
def test_invalid_or_executable_input_is_rejected_with_useful_error(source, message):
    with pytest.raises(ValueError, match=message):
        parse_graph_text(source)


def test_widget_pending_draft_atomic_errors_graph_sync_and_preserved_positions():
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    widget = GraphWorkbench()
    text = widget.graph_text
    before = deepcopy(widget.editor.value)
    text.source.value = "chain 3 S=1/2 J=1\nsite 9 S=1"
    assert widget.solve_button.disabled and widget.save_model.disabled
    text.apply.click()
    assert widget.editor.value == before
    assert "Line 2" in text.message.value
    widget.editor.canvas.auto_arrange = False
    text.source.value = "chain 4 S=1/2 J=1\nsite 2 S=1"
    text.apply.click()
    assert not text.pending
    assert widget.editor.value["site_positions"] == before["site_positions"]
    widget.editor.canvas.auto_arrange = True
    assert widget.editor.value["site_spins"][1] == 1
    assert not widget.solve_button.disabled
    changed = deepcopy(widget.editor.value)
    changed["exchange_edges"][0]["J_meV"] = -0.2
    widget.editor.value = changed
    assert not text.pending
    assert physics(parse_graph_text(text.source.value)) == physics(changed)
    # A pending draft survives a drawing edit, even if later reverted to old text.
    old_text = text.source.value
    text.source.value += "\n# my unfinished draft"
    draft = text.source.value
    changed = deepcopy(changed)
    changed["site_spins"][2] = 1
    widget.editor.value = changed
    assert text.source.value == draft and "graph changed" in text.message.value
    text.source.value = old_text
    assert text.pending and widget.solve_button.disabled
    text.refresh.click()
    assert not text.pending
    assert physics(parse_graph_text(text.source.value)) == physics(changed)
    widget._set_busy(True)
    assert text.source.disabled and text.apply.disabled
    widget._set_busy(False)
    widget.close()


def test_text_applies_to_existing_solver_and_complete_export():
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    widget = GraphWorkbench()
    widget.load_graph_text("chain 2 S=1/2 J=1")
    widget._solve()
    assert widget.result["energies_meV"][0] == pytest.approx(-0.75)
    widget.graph_text.example.click()
    widget._solve()
    assert widget.result is None and "draft" in widget.status.value
    widget.graph_text.apply.click()
    assert widget.solve_button.disabled and "Try DMRG" in widget.size_info.value
    widget.solver.value = "DMRG"
    assert not widget.solve_button.disabled
    widget._export_model()
    encoded = widget.download.value.split("base64,", 1)[1].split('"', 1)[0]
    payload = json.loads(b64decode(encoded))
    assert physics(payload["graph"]) == physics(parse_graph_text(CHAIN_EXAMPLE))
    assert len(payload["dmrg"]["order"]) == 50
    widget.close()


def test_cli_model_imports_with_custom_hamiltonian_and_never_loads_aiida(
    tmp_path, capsys, monkeypatch
):
    import aiida

    from aiidalab_itensor_spectra.graph_cli import main
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    monkeypatch.setattr(
        aiida, "load_profile", lambda *a, **kw: pytest.fail("CLI must stay isolated")
    )
    source = tmp_path / "model.spin"
    source.write_text("chain 2 S=1 J=1")
    parameters = tmp_path / "coefficients.txt"
    parameters.write_text("K = 1/5")
    output = tmp_path / "model.json"
    args = [
        str(source),
        "--output",
        str(output),
        "--expression",
        "sum_edges(J*dot(i,j)+K*dot(i,j)**2)",
        "--parameters",
        str(parameters),
        "--solver",
        "DMRG",
    ]
    assert main(args) == 0
    payload = json.loads(output.read_text())
    assert payload["hamiltonian"]["parameters"] == {"K": 0.2}
    content = output.read_bytes()
    widget = GraphWorkbench()
    widget.import_model.value = (
        {
            "name": "model.json",
            "type": "application/json",
            "size": len(content),
            "content": memoryview(content),
            "last_modified": datetime.now(UTC),
        },
    )
    assert "Complete model imported" in widget.status.value
    assert widget.solver.value == "DMRG"
    assert not widget.graph_text.pending
    assert physics(parse_graph_text(widget.graph_text.source.value)) == physics(payload["graph"])
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2  # Do not overwrite an existing file.
    assert output.read_bytes() == content
    widget.close()
