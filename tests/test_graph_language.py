"""Analytic physics, restricted grammar and UI checks for custom Hamiltonians."""

import json
from base64 import b64decode
from datetime import UTC, datetime

import pytest

from aiidalab_itensor_spectra.graph_exact import solve_graph
from aiidalab_itensor_spectra.graph_language import parse_parameters
from aiidalab_itensor_spectra.graph_language_help import EXAMPLES


def dimer(spin=0.5, coupling=1):
    return {"site_spins": [spin, spin], "exchange_edges": [{"i": 1, "j": 2, "J_meV": coupling}]}


@pytest.mark.parametrize("j,k", [(1, 0.2), (0.4, 0.8), (-0.5, -0.3)])
def test_spin_one_bilinear_biquadratic_multiplets(j, k):
    expression = EXAMPLES["Bilinear–biquadratic"][0]
    result = solve_graph(dimer(1, j), expression, {"K": k})
    # Total S = 0,1,2 gives dot eigenvalues -2,-1,1 with multiplicities 1,3,5.
    expected = [-2 * j + 4 * k] + [-j + k] * 3 + [j + k] * 5
    assert result["energies_meV"] == pytest.approx(sorted(expected))
    for _, weights in result["transitions"].values():
        assert sum(weights) == pytest.approx(2)


def test_spin_half_biquadratic_identity():
    k = 0.37
    actual = solve_graph(dimer(), EXAMPLES["Bilinear–biquadratic"][0], {"K": k})
    equivalent = solve_graph(dimer(coupling=1 - k / 2))
    assert actual["energies_meV"] == pytest.approx(equivalent["energies_meV"] + 3 * k / 16)


def test_xxz_dimer_and_transverse_field_without_sz_conservation():
    delta = 1.3
    result = solve_graph(dimer(), EXAMPLES["XXZ"][0], {"Delta": delta})
    assert result["energies_meV"] == pytest.approx(
        sorted([-delta / 4 - 0.5, -delta / 4 + 0.5, delta / 4, delta / 4])
    )
    result = solve_graph(dimer(coupling=0), "-h * sum_sites(Sx(i))", {"h": 0.4})
    assert result["energies_meV"] == pytest.approx([-0.4, 0, 0, 0.4])
    assert result["ground_degeneracy"] == 1
    for _, weights in result["transitions"].values():
        assert sum(weights) == pytest.approx(0.75)


def test_single_ion_anisotropy_and_uniform_scalar_shift():
    result = solve_graph(dimer(1), "sum_sites(D * Sz(i)**2) + 0.3", {"D": 0.2})
    assert result["energies_meV"] == pytest.approx([0.3] + [0.5] * 4 + [0.7] * 4)


def test_complex_coefficients_and_operator_order():
    expression = "1j * (Sx(1)*Sy(1) - Sy(1)*Sx(1)) + Sz(1)"
    # [Sx,Sy] = i Sz; therefore H = 0. This detects reversing or commuting products.
    result = solve_graph(dimer(), expression)
    assert result["energies_meV"] == pytest.approx([0] * 4)
    dm = solve_graph(dimer(), "D * (Sx(1)*Sy(2) - Sy(1)*Sx(2))", {"D": 0.6})
    assert dm["energies_meV"] == pytest.approx([-0.3, 0, 0, 0.3])


def test_edge_sum_counts_only_drawn_edges_with_their_own_j():
    graph = {
        "site_spins": [0.5] * 3,
        "exchange_edges": [{"i": 1, "j": 2, "J_meV": 0.2}, {"i": 1, "j": 3, "J_meV": 0.7}],
    }
    result = solve_graph(graph, "sum_edges(J * Sz(i)*Sz(j))")
    assert result["energies_meV"] == pytest.approx(
        sorted([-0.225] * 2 + [-0.125] * 2 + [0.125] * 2 + [0.225] * 2)
    )


@pytest.mark.parametrize(
    "expression,message",
    [
        ("Sp(1)", "not Hermitian"),
        ("Sx(1)*Sy(1)", "not Hermitian"),
        ("sum_edges(K*dot(i,j))", "Unknown name 'K'"),
        ("sum_sites(J*Sz(i))", "Unknown name 'J'"),
        ("dot(1,3)", "does not exist"),
        ("Sz(0)", "does not exist"),
        ("Sz(1.5)", "integers"),
        ("sum_edges(dot(i,j)^2)", "power is"),
        ("Sz(1)**20", "Powers"),
        ("Sz(1)**-1", "Powers"),
        ("Sz(1) / Sz(2)", "nonzero scalar"),
        ("Sz(1) / 0", "nonzero scalar"),
        ("sum_edges(sum_sites(Sz(i)))", "Nested sums"),
        ("__import__('os').system('echo unsafe')", "Unsupported syntax"),
        ("I.__class__", "Unsupported syntax"),
        ("I[0]", "Unsupported syntax"),
        ("[Sz(i) for i in range(2)]", "Unsupported syntax"),
        ("dot(1, j=2)", "documented operator"),
        ("True", "Unsupported syntax"),
        ("1e309 * I", "finite numeric"),
        ("Sz(1) +", "Invalid expression syntax"),
    ],
)
def test_rejects_invalid_or_unsafe_expressions(expression, message):
    with pytest.raises(ValueError, match=message):
        solve_graph(dimer(), expression)


def test_coefficient_language_is_restricted_and_explained():
    assert parse_parameters("K = 1/2 # meV\nDelta = 1.2") == {"K": 0.5, "Delta": 1.2}
    for text in ["J = 1", "K = nan", "K = 1/0", "K = __import__('os')", "K = 1\nK = 2"]:
        with pytest.raises(ValueError):
            parse_parameters(text)


@pytest.mark.parametrize("example", EXAMPLES.values())
def test_every_documented_example_solves(example):
    expression, text = example
    assert solve_graph(dimer(1), expression, parse_parameters(text))["dimension"] == 9


def test_widget_examples_invalidate_results_and_complete_model_roundtrip(monkeypatch):
    import aiida

    from aiidalab_itensor_spectra.graph_editor import GraphWorkbench

    monkeypatch.setattr(aiida, "load_profile", lambda *a, **k: pytest.fail("must stay local"))
    widget = GraphWorkbench()
    widget._solve()
    assert widget.result is not None
    widget.example_buttons[1].click()
    assert widget.result is None
    assert "K" in widget.expression.value
    widget.editor.value = dimer(1)
    widget._solve()
    assert widget.result["dimension"] == 9
    widget.save_model.click()
    encoded = widget.download.value.split("base64,", 1)[1].split('"', 1)[0]
    content = b64decode(encoded)
    payload = json.loads(content)
    assert payload["hamiltonian"]["parameters"] == {"K": 0.2}
    other = GraphWorkbench()
    other.import_model.value = (
        {
            "name": "model.json",
            "type": "application/json",
            "size": len(content),
            "content": memoryview(content),
            "last_modified": datetime.now(UTC),
        },
    )
    assert other.expression.value == widget.expression.value
    assert other.editor.value == widget.editor.value
    other._solve()
    assert other.result["energies_meV"] == pytest.approx(widget.result["energies_meV"])
    other.parameters.value = "K = missing"
    assert other.result is None
    other._solve()
    assert "enter a number" in other.status.value
    assert "spin-½" in widget.guide.value
    widget.close()
    other.close()
