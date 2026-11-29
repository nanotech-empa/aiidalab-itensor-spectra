"""Unified app must preserve legacy inputs and reject unsupported transfers."""

import json
from pathlib import Path

import pytest

from aiidalab_itensor_spectra.graph_schema import GRAPH_MODEL_IDENTIFIER
from aiidalab_itensor_spectra.graph_text import parse_graph_text
from aiidalab_itensor_spectra.models import MIXED_MODEL_IDENTIFIER
from aiidalab_itensor_spectra.simulation import SimulationWidget, chain_from_graph


def test_unified_selector_preserves_chain_state_and_transfers_physics(monkeypatch):
    from aiidalab_itensor_spectra import widgets

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", list)
    app = SimulationWidget()
    chain = app.views["chain"]
    chain.inputs["length"].value = 5
    chain.inputs["JL_meV"].value = 0.3
    chain.inputs["JR_meV"].value = -0.2
    chain.label.value = "my preserved simulation"
    app.to_graph.click()
    graph = app.views["graph"]
    assert app.model.value == GRAPH_MODEL_IDENTIFIER
    assert graph.editor.value["site_spins"] == [1, 1, 0.5, 1, 1]
    assert graph.editor.value["exchange_edges"][1]["J_meV"] == 0.3
    assert graph.editor.value["exchange_edges"][2]["J_meV"] == -0.2
    graph.load_graph_text("chain 5 S=1/2 J=1\nsite 3 S=1\nbond 2 3 J=0.4")
    app.to_chain.click()
    assert app.model.value == MIXED_MODEL_IDENTIFIER
    assert chain.inputs["site_spins"].value == "0.5, 0.5, 1.0, 0.5, 0.5"
    assert chain.inputs["couplings_meV"].value == "1.0, 0.4, 1.0, 1.0"
    assert chain.label.value == "my preserved simulation"
    assert "No calculation has been submitted" in app.status.value
    app.to_graph.click()
    graph.graph_text.source.value += "\n# unfinished draft"
    app.to_chain.click()
    assert app.model.value == GRAPH_MODEL_IDENTIFIER
    assert "Apply the graph text" in app.status.value
    app.close()
    app.close()  # Repeated notebook cleanup must be harmless.


def test_switching_chain_models_restores_each_draft_and_sector_selection(monkeypatch):
    from aiidalab_itensor_spectra import widgets
    from aiidalab_itensor_spectra.models import MODEL_IDENTIFIER

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", list)
    app = SimulationWidget()
    try:
        chain = app.views["chain"]
        chain.inputs["length"].value = 5
        chain.inputs["JL_meV"].value = 1.73
        chain.inputs["JR_meV"].value = 0.61
        app.model.value = MIXED_MODEL_IDENTIFIER
        chain.inputs["site_spins"].value = "1, 0.5, 1, 0.5"
        chain.inputs["couplings_meV"].value = "0.71, 1.13, 0.89"
        chain.sectors.value = (-2, 2)
        for _ in range(2):
            app.model.value = MODEL_IDENTIFIER
            assert chain.inputs["length"].value == 5
            assert chain.inputs["impurity_site"].value == 3
            assert chain.inputs["JL_meV"].value == 1.73
            assert chain.inputs["JR_meV"].value == 0.61
            assert chain.sectors.value == (1,)
            app.model.value = MIXED_MODEL_IDENTIFIER
            assert chain.inputs["site_spins"].value == "1, 0.5, 1, 0.5"
            assert chain.inputs["couplings_meV"].value == "0.71, 1.13, 0.89"
            assert chain.sectors.value == (-2, 2)
    finally:
        app.close()


@pytest.mark.parametrize(
    "source, expression",
    [
        ("chain 4 S=1/2 J=1 boundary=periodic", "sum_edges(J*dot(i,j))"),
        ("chain 4 S=1/2 J=1\nbond 1 3 J=0.1", "sum_edges(J*dot(i,j))"),
        ("chain 4 S=1 J=1", "sum_edges(J*dot(i,j)+0.2*dot(i,j)**2)"),
        ("chain 2 S=1/2 J=1", "sum_edges(J*dot(i,j))"),
    ],
)
def test_unsupported_physics_cannot_be_sent_to_chain_backend(source, expression):
    with pytest.raises(ValueError):
        chain_from_graph(parse_graph_text(source), expression)


def test_old_backend_cannot_receive_general_graph_even_with_a_fake_code(monkeypatch):
    from aiidalab_itensor_spectra import models, process

    monkeypatch.setattr(models, "supports_graph_submission", lambda: False)
    with pytest.raises(ValueError, match="installed workflow backend"):
        process.build_workchain(
            code_pair=None,
            label="",
            description="",
            parameters={"model": GRAPH_MODEL_IDENTIFIER},
            execution={},
        )


def test_separate_runtime_checks_hashes_and_never_falls_back_after_tampering(tmp_path, monkeypatch):
    import hashlib

    from aiidalab_itensor_spectra import model_runtime

    for name in model_runtime.FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source fixture")
    (tmp_path / "runtime-manifest.json").write_text(
        json.dumps(
            {
                "format": "itensor-model-runtime-v1",
                "source_revision": "test",
                "files": {
                    name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                    for name in model_runtime.FILES
                },
            }
        )
    )
    monkeypatch.setenv("ITENSOR_MODEL_RUNTIME", str(tmp_path))
    directory, metadata = model_runtime.resolve_runtime()
    assert directory == tmp_path and metadata["source_revision"] == "test"
    (tmp_path / "general_graph_dmrg.jl").write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        model_runtime.resolve_runtime()


def test_regular_submission_notebook_uses_unified_app_without_path_overrides():
    notebook = json.loads((Path(__file__).parents[1] / "submit.ipynb").read_text())
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "SimulationWidget()" in code
    assert "sys.path" not in code and "worktrees" not in code


def test_assistant_follows_model_switches_and_never_submits(monkeypatch):
    from aiidalab_itensor_spectra import widgets
    from aiidalab_itensor_spectra.assistant import make_adapter
    from aiidalab_itensor_spectra.hubbard import MODEL_IDENTIFIER as HUBBARD
    ToolRegistry = pytest.importorskip("aiidalab_ai_assistant.tools").ToolRegistry
    monkeypatch.setattr(widgets, 'load_profile', lambda: None)
    monkeypatch.setattr(widgets, 'find_code_pairs', list)
    app=SimulationWidget()
    try:
        adapter=make_adapter(app)
        registry=ToolRegistry()
        adapter.register(registry)
        revision=adapter.context()['revision']
        adapter.update(revision, {'model':HUBBARD})
        with pytest.raises(ValueError,match='changed'):
            adapter.update(revision, {'electrons':4})
        adapter.update(adapter.context()['revision'], {'electrons':4})
        assert app.views['hubbard'].electrons.value==4
        assert app.views['hubbard'].result is None
        assert registry.tools['app_execute_action'].action
        assert not registry.pending  # Editing never requests or executes a solver.
        assert 'model_text' in adapter.context()['context']
    finally:
        app.close()
