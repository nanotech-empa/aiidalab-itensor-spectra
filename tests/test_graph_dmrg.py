"""Compiler/order invariance and DMRG UI checks; real Julia checks are separate."""

import asyncio
import itertools
import json
import subprocess
import sys
import time
from base64 import b64decode
from datetime import UTC, datetime

import numpy as np
import pytest

from aiidalab_itensor_spectra.graph_compile import compile_graph
from aiidalab_itensor_spectra.graph_dmrg import validate_settings, write_input
from aiidalab_itensor_spectra.graph_exact import spin_matrices
from aiidalab_itensor_spectra.graph_language import OperatorExpression
from aiidalab_itensor_spectra.graph_ordering import (
    interaction_supports,
    optimize_order,
    ordering_metrics,
    validate_order,
)


def graph(spins):
    return {
        "site_spins": spins,
        "exchange_edges": [
            {"i": i, "j": i + 1, "J_meV": 0.3 + i * 0.1} for i in range(1, len(spins))
        ],
    }


def compiled_matrix(compiled, order=None):
    order = order or list(range(1, len(compiled["graph"]["site_spins"]) + 1))
    dims = [round(2 * compiled["graph"]["site_spins"][i - 1]) + 1 for i in order]
    matrices = {
        op["name"]: np.array(op["real"]) + 1j * np.array(op["imag"]) for op in compiled["operators"]
    }
    result = np.eye(np.prod(dims), dtype=complex) * compiled["offset_meV"]
    for term in compiled["terms"]:
        operators = {op["site"]: matrices[op["name"]] for op in term["operators"]}
        value = np.ones((1, 1), complex)
        for label, dimension in zip(order, dims):
            value = np.kron(value, operators.get(label, np.eye(dimension)))
        result += term["coefficient"] * value
    return result


@pytest.mark.parametrize(
    "expression",
    [
        "sum_edges(J*dot(i,j)+0.2*dot(i,j)**2)",
        "sum_sites(0.2*Sz(i)**2 - 0.1*Sx(i)) + dot(1,3)",
        "0.3*(Sx(1)*Sy(3)-Sy(1)*Sx(3))",
        "1j*(Sx(1)*Sy(1)-Sy(1)*Sx(1))+Sz(1)",
        "Sp(2)*Sm(2)+Sm(2)*Sp(2)-2*Sz(2)**2",
        "(dot(1,2)+dot(2,3))**2 + 0.2*I",
        "2 + sum_sites(0.1)",
        "0*I",
    ],
)
def test_compiler_matches_dense_matrix_including_ordered_products(expression):
    g = graph([0.5, 1, 0.5])
    dims = [2, 3, 2]
    local = []
    for index, spin in enumerate(g["site_spins"]):
        ops = []
        for matrix in spin_matrices(spin):
            value = np.ones((1, 1), complex)
            for j, dimension in enumerate(dims):
                value = np.kron(value, matrix if index == j else np.eye(dimension))
            ops.append(value)
        local.append(ops)
    expected = OperatorExpression(expression, {}).matrix(g, local)
    compiled = compile_graph(g, expression)
    np.testing.assert_allclose(compiled_matrix(compiled), expected, atol=1e-13)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(compiled_matrix(compiled, [3, 1, 2])),
        np.linalg.eigvalsh(expected),
        atol=1e-12,
    )


def test_compiler_never_builds_full_matrix_on_large_graph(monkeypatch):
    monkeypatch.setattr(
        np, "kron", lambda *args: pytest.fail("full tensor-product matrix allocated")
    )
    compiled = compile_graph(graph([0.5] * 60), "sum_edges(J*dot(i,j))")
    assert len(compiled["terms"]) == 3 * 59


@pytest.mark.parametrize("expression", ["Sp(1)", "Sx(1)*Sy(1)", "1j*I"])
def test_compiler_rejects_nonhermitian_models(expression):
    with pytest.raises(ValueError, match="not Hermitian"):
        compile_graph(graph([0.5, 0.5]), expression)


def test_order_optimizer_improves_scrambled_chain_and_preserves_labels():
    g = graph([0.5] * 7)
    labels = [1, 4, 2, 6, 3, 7, 5]
    g["exchange_edges"] = [{"i": a, "j": b, "J_meV": 1} for a, b in itertools.pairwise(labels)]
    before = json.dumps(g, sort_keys=True)
    compiled = compile_graph(g)
    result = optimize_order(compiled, seconds=0.03)
    assert sorted(result["order"]) == list(range(1, 8))
    assert result["after"]["weighted_span"] < result["before"]["weighted_span"]
    assert json.dumps(g, sort_keys=True) == before
    supports = interaction_supports(compiled)
    assert ordering_metrics(labels, supports)["weighted_span"] == pytest.approx(
        result["after"]["weighted_span"]
    )


def test_ordering_sees_explicit_interactions_outside_drawing():
    compiled = compile_graph(graph([0.5] * 5), "dot(1,5)")
    result = optimize_order(compiled, seconds=0.01)
    assert abs(result["order"].index(1) - result["order"].index(5)) == 1
    with pytest.raises(ValueError, match="permutation"):
        validate_order([1, 1, 3, 4, 5], 5)


def test_dmrg_defaults_are_bounded_and_written_as_data(tmp_path):
    import tomllib

    settings = validate_settings()
    assert settings["maxdim_schedule"] == [16, 32, 64, 128] + [256] * 8
    path = tmp_path / "input.toml"
    compiled = compile_graph(graph([1, 1]), "sum_edges(J*dot(i,j)+0.2*dot(i,j)**2)")
    write_input(path, compiled, [2, 1], settings)
    data = tomllib.loads(path.read_text())
    assert data["order"] == [2, 1]
    assert len(data["operators"]) > 0
    for invalid in [
        {"sweeps": 1},
        {"max_bond": 5000},
        {"cutoff": float("nan")},
        {"cutoff": 1},
        {"unknown": 1},
    ]:
        with pytest.raises(ValueError):
            validate_settings(invalid)


def test_workbench_ed_size_warning_and_order_controls():
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    widget = GraphWorkbench()
    widget.editor.value = graph([0.5] * 9)
    assert widget.solve_button.disabled
    assert "Try DMRG" in widget.size_info.value
    assert "512" in widget.size_info.value
    widget.solver.value = "DMRG"
    assert not widget.solve_button.disabled
    assert widget.dmrg_controls.layout.display == ""
    widget.dmrg_controls.optimize.click()
    assert widget.dmrg_controls.proposal is not None
    widget.dmrg_controls.apply.click()
    assert sorted(widget.dmrg_controls.order_value()) == list(range(1, 10))
    widget.close()


def test_workbench_async_dmrg_launch_progress_and_result(monkeypatch):
    import aiida

    from aiidalab_itensor_spectra import graph_dmrg
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    monkeypatch.setattr(aiida, "load_profile", lambda *a, **k: pytest.fail("must stay isolated"))

    class FakeProcess:
        def poll(self):
            return 0

    class FakeRun:
        def __init__(self, compiled, order, settings):
            self.settings, self.process = settings, FakeProcess()

        def poll(self):
            return 0

        def result(self):
            return {
                "solver": "DMRG",
                "energy_meV": -1,
                "residual_meV": 1e-9,
                "diagnostics_passed": True,
                "sweeps": [
                    {
                        "sweep": i,
                        "energy_meV": -1,
                        "delta_energy_meV": 1e-10,
                        "max_bond_dimension": 2,
                        "maximum_truncation_error": 1e-12,
                    }
                    for i in range(1, 5)
                ],
                "settings": {
                    "energy_tolerance_meV": 1e-8,
                    "residual_tolerance_meV": 1e-5,
                    "maxdim_schedule": [16, 32, 64, 128],
                },
                "order": [1, 2],
                "entanglement_entropy_nats": [0.2],
                "bond_cap_hit": False,
                "magnetization": [],
                "correlations": [],
                "energy_variance_meV2": 1e-18,
                "energy_stable": True,
                "residual_ok": True,
                "elapsed_seconds": 0.5,
                "wall_elapsed_seconds": 1.0,
                "resource_estimate": {"working_storage_estimate_MiB": 1.0},
                "mpo_bond_dimension": 3,
                "directory": "local-preview-test",
            }

        def close(self):
            pass

    monkeypatch.setattr(graph_dmrg, "DMRGRun", FakeRun)
    widget = GraphWorkbench()

    async def exercise():
        widget.solver.value = "DMRG"
        widget._solve()
        assert widget.solve_button.disabled
        assert widget.stop_button.disabled is False
        await widget._task
        assert widget.result["energy_meV"] == -1
        # Async callbacks must serialize output explicitly, without a display parent.
        assert len(widget.results.outputs) == 2
        assert "image/png" in widget.results.outputs[0]["data"]
        assert "Download full convergence report" in widget.results.outputs[1]["data"]["text/html"]
        assert widget._run is None
        assert widget.stop_button.disabled
        widget.dmrg_controls.fields["max_bond"].value = 128
        assert widget.result is None

    asyncio.run(exercise())
    widget.close()


def test_process_cancellation_timeout_and_exclusive_preview_lock(monkeypatch, tmp_path):
    from aiidalab_itensor_spectra import graph_dmrg, model_runtime

    popen = subprocess.Popen
    launched = []

    def launch(command, **kwargs):
        assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
        assert kwargs["env"]["JULIA_NUM_THREADS"] == "1,0"
        assert str(tmp_path) in kwargs["env"]["JULIA_DEPOT_PATH"].split(":")[0]
        process = popen([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(graph_dmrg.subprocess, "Popen", launch)
    monkeypatch.setattr(graph_dmrg, "julia_executable", lambda: sys.executable)
    monkeypatch.setattr(
        model_runtime, "resolve_runtime", lambda: (tmp_path, {"source": "test fixture"})
    )
    compiled = compile_graph(graph([0.5, 0.5]))
    first = graph_dmrg.DMRGRun(compiled, cache_root=tmp_path)
    try:
        with pytest.raises(ValueError, match="Another local spin/Hubbard DMRG"):
            graph_dmrg.DMRGRun(compiled, cache_root=tmp_path)
        first.cancel()
        assert first.process.poll() is not None
        second = graph_dmrg.DMRGRun(compiled, cache_root=tmp_path)
        second.settings["timeout_seconds"] = 0.001
        time.sleep(0.01)
        with pytest.raises(ValueError, match="time budget"):
            second.poll()
        assert second.process.poll() is not None
    finally:
        first.cancel()
        for process in launched:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=2)


def test_complete_model_roundtrip_preserves_dmrg_order_and_controls():
    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    widget = GraphWorkbench()
    other = GraphWorkbench()
    widget.solver.value = "DMRG"
    widget.dmrg_controls.order.value = "4, 2, 1, 3"
    widget.dmrg_controls.fields["max_bond"].value = 128
    widget.save_model.click()
    encoded = widget.download.value.split("base64,", 1)[1].split('"', 1)[0]
    content = b64decode(encoded)
    other.import_model.value = (
        {
            "name": "model.json",
            "type": "application/json",
            "size": len(content),
            "content": memoryview(content),
            "last_modified": datetime.now(UTC),
        },
    )
    assert other.solver.value == "DMRG"
    assert other.dmrg_controls.order_value() == [4, 2, 1, 3]
    assert other.dmrg_controls.fields["max_bond"].value == 128
    widget.close()
    other.close()
