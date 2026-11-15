import ipywidgets as ipw
import pytest

from aiidalab_itensor_spectra import assistant, widgets
from aiidalab_itensor_spectra.graph_schema import GRAPH_MODEL_IDENTIFIER
from aiidalab_itensor_spectra.models import MIXED_MODEL_IDENTIFIER
from aiidalab_itensor_spectra.simulation import SimulationWidget


@pytest.fixture
def gui(monkeypatch):
    ToolRegistry = pytest.importorskip("aiidalab_ai_assistant.tools").ToolRegistry

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", list)
    monkeypatch.setattr(assistant, "create_panel", lambda _: ipw.HTML())
    app = SimulationWidget()
    adapter = assistant.make_adapter(app)
    registry = ToolRegistry()
    adapter.register(registry)
    yield app, adapter, registry
    app.close()


def call(registry, name, **arguments):
    arguments["expected_revision"] = registry.call("app_get_state", {})["revision"]
    result = registry.call(name, arguments)
    assert "error" not in result, result
    return result


def test_chat_builds_requested_open_chain_and_transfers_to_graph(gui):
    app, adapter, registry = gui
    call(registry, "app_update_draft", fields={"model": MIXED_MODEL_IDENTIFIER})
    call(
        registry,
        "app_update_draft",
        fields={
            "site_spins": ", ".join(["0.5"] * 8),
            "couplings_meV": ", ".join(["10"] * 7),
            "sectors": [0],
        },
    )
    current = app.views["chain"]
    assert current.inputs["site_spins"].value == ", ".join(["0.5"] * 8)
    assert current.sectors.value == (0,)
    call(registry, "app_prepare_action", action="edit_chain_as_graph")
    graph = app.views["graph"].editor.value
    assert graph["site_spins"] == [0.5] * 8
    assert [edge["J_meV"] for edge in graph["exchange_edges"]] == [10] * 7
    assert not adapter.context()["context"]["result_available"]


def test_graph_text_defect_applies_and_ed_requires_current_approved_review(gui):
    app, adapter, registry = gui
    call(registry, "app_update_draft", fields={"model": GRAPH_MODEL_IDENTIFIER})
    call(
        registry,
        "app_update_draft",
        fields={"graph_text": "chain 4 S=1/2 J=1\nsite 2 S=1\nbond 1 2 J=0.4"},
    )
    graph = app.views["graph"]
    assert graph.graph_text.pending and graph.result is None
    call(registry, "app_prepare_action", action="apply_model_text")
    assert not graph.graph_text.pending
    assert graph.editor.value["site_spins"] == [0.5, 1, 0.5, 0.5]
    call(registry, "app_review_action", action="solve_model")
    pending = call(registry, "app_execute_action", action="solve_model")
    assert graph.result is None
    call(registry, "app_update_draft", fields={"dmrg_max_bond": 64})
    assert "error" in registry.approve(pending["action_id"])
    assert graph.result is None
    call(registry, "app_review_action", action="solve_model")
    pending = call(registry, "app_execute_action", action="solve_model")
    result = registry.approve(pending["action_id"])
    assert "error" not in result
    assert graph.result is not None
    assert result["state"]["context"]["result_available"]


def test_invalid_graph_draft_stays_pending_and_cannot_solve(gui):
    app, adapter, registry = gui
    call(registry, "app_update_draft", fields={"model": GRAPH_MODEL_IDENTIFIER})
    before = app.views["graph"].editor.value
    call(registry, "app_update_draft", fields={"graph_text": "chain nonsense"})
    call(registry, "app_prepare_action", action="apply_model_text")
    assert app.views["graph"].editor.value == before
    state = adapter.context()
    assert state["context"]["pending_text"]
    assert not state["execution_actions"]["solve_model"]["enabled"]
