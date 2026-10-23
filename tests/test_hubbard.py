"""Fermionic signs, sectors and independent analytic/Jordan-Wigner references."""

from copy import deepcopy

import numpy as np
import pytest

from aiidalab_itensor_spectra import hubbard
from aiidalab_itensor_spectra.graph_ordering import optimize_support_order
from aiidalab_itensor_spectra.hubbard_exact import hamiltonian, solve


@pytest.mark.parametrize("u,v", [(0, 0), (4, 0), (4, 1), (7.29, 2.916)])
def test_analytic_extended_hubbard_dimer(u, v):
    model = hubbard.parse_text(f"chain 2 t=1 U={u} V={v}")
    singlet = solve(model)
    triplet = solve({**model, "two_sz": 2})
    expected = (u + v - np.sqrt((u - v) ** 2 + 16)) / 2
    assert singlet["energy_eV"] == pytest.approx(expected, abs=1e-12)
    assert triplet["energy_eV"] == pytest.approx(v, abs=1e-12)
    assert singlet["S2"] == pytest.approx(0, abs=1e-12)
    assert triplet["S2"] == pytest.approx(2, abs=1e-12)
    assert sum(singlet["density"]) == pytest.approx(2)
    assert sum(singlet["natural_occupations"]) == pytest.approx(2)
    assert singlet["spin_correlations"][0][1] < 0


def test_occupation_bit_matrix_matches_independent_full_jordan_wigner_matrices():
    model = hubbard.parse_text(
        "chain 3 t=1 U=3 V=.4\nsite 2 U=4 epsilon=.2\nbond 1 3 t=-.3 V=.1\nSz 1/2"
    )
    matrix, states = hamiltonian(model)
    identity, parity, annihilation = (
        np.eye(2),
        np.diag([1.0, -1.0]),
        np.array([[0.0, 1.0], [0.0, 0.0]]),
    )
    operators = []
    for target in range(6):
        factors = [
            parity if mode < target else annihilation if mode == target else identity
            for mode in range(6)
        ]
        operator = np.array([[1.0]])
        for factor in reversed(factors):
            operator = np.kron(operator, factor)
        operators.append(operator)
    number = [op.T @ op for op in operators]
    total = [number[i] + number[3 + i] for i in range(3)]
    reference = np.zeros((64, 64))
    for i, site in enumerate(model["sites"]):
        reference += site["U_eV"] * number[i] @ number[3 + i] + site["epsilon_eV"] * total[i]
    for edge in model["hoppings"]:
        for offset in (0, 3):
            i, j = edge["i"] - 1 + offset, edge["j"] - 1 + offset
            reference -= edge["t_eV"] * (
                operators[i].T @ operators[j] + operators[j].T @ operators[i]
            )
    for edge in model["interactions"]:
        reference += edge["V_eV"] * total[edge["i"] - 1] @ total[edge["j"] - 1]
    assert np.allclose(matrix, reference[np.ix_(states, states)], atol=1e-12)
    # A permutation changes fermionic basis signs, while spectra and observables
    # mapped back to physical labels must agree.
    order = [3, 1, 2]
    positions = {label: index + 1 for index, label in enumerate(order)}
    permuted = deepcopy(model)
    permuted["sites"] = [model["sites"][i - 1] for i in order]
    for group in ("hoppings", "interactions"):
        for edge in permuted[group]:
            edge["i"], edge["j"] = positions[edge["i"]], positions[edge["j"]]
    a, b = solve(model), solve(permuted)
    assert np.allclose(a["energies_eV"], b["energies_eV"], atol=1e-12)
    assert np.allclose(np.array(a["density"])[np.array(order) - 1], b["density"])
    assert a["S2"] == pytest.approx(b["S2"], abs=1e-12)


def test_free_chain_matches_filled_single_particle_levels():
    model = hubbard.parse_text("chain 4 t=.8 U=0\nelectrons 4\nSz 0")
    one_body = np.diag([-0.8] * 3, 1) + np.diag([-0.8] * 3, -1)
    assert solve(model)["energy_eV"] == pytest.approx(
        2 * sum(np.linalg.eigvalsh(one_body)[:2]), abs=1e-12
    )


def test_text_roundtrip_validation_and_ed_preflight():
    model = hubbard.parse_text(
        "chain 4 t=1 U=4 V=1 boundary=periodic\nsite 2 epsilon=.2 U=3\nbond 1 3 t=-.2\nbond 2 4 V=.3\nremove 1 4 t\nelectrons 3\nSz 1/2"
    )
    assert hubbard.parse_text(hubbard.format_text(model)) == model
    with pytest.raises(ValueError, match="Line 2"):
        hubbard.parse_text("sites 4 U=4\nsite 9 U=2")
    with pytest.raises(ValueError, match="allowed occupation"):
        hubbard.parse_text("chain 3 t=1 U=4\nSz 0")
    with pytest.raises(ValueError, match="Repeated"):
        hubbard.normalize_model({**model, "hoppings": model["hoppings"] + [model["hoppings"][0]]})
    with pytest.raises(ValueError, match="Select DMRG"):
        hamiltonian(hubbard.phenalenyl())


def test_paper_connectivity_hoppings_and_ordering_objective():
    model = hubbard.phenalenyl(0)
    assert len(model["sites"]) == model["electrons"] == 26
    assert len(model["hoppings"]) == 35
    assert len(model["interactions"]) == 31
    # Authors' public Figure_3/b/DMRG/GS_pS2/E_S2.jl, NN_list.
    neighbors = [
        [3, 4],
        [4, 5],
        [1, 6],
        [1, 2, 7],
        [2, 8],
        [3, 9],
        [4, 9, 10],
        [5, 10],
        [6, 7, 12],
        [7, 8, 13],
        [12, 13, 14],
        [9, 11],
        [10, 11],
        [11, 15, 16],
        [14, 17],
        [14, 18],
        [15, 19, 20],
        [16, 20, 21],
        [17, 22],
        [17, 18, 23],
        [18, 24],
        [19, 25],
        [20, 25, 26],
        [21, 26],
        [22, 23],
        [23, 24],
    ]
    expected = {(i, j) for i, adjacent in enumerate(neighbors, 1) for j in adjacent if i < j}
    assert {(e["i"], e["j"]) for e in model["interactions"]} == expected
    hoppings = {(e["i"], e["j"]): e["t_eV"] for e in model["hoppings"]}
    assert hoppings[11, 14] == 2.7
    assert hoppings[12, 15] == pytest.approx(0.5206130461037394)
    assert hoppings[12, 16] == pytest.approx(0.17984590375399767)
    assert model["sites"][0]["U_eV"] == 7.29
    assert model["interactions"][0]["V_eV"] == 2.916
    assert not any((e["i"], e["j"]) == (12, 15) for e in model["interactions"])
    supports = hubbard.interaction_supports(model)
    suggested = optimize_support_order(26, supports, list(reversed(range(1, 27))), seconds=0.05)
    assert sorted(suggested["order"]) == list(range(1, 27))
    assert suggested["after"]["weighted_span"] <= suggested["before"]["weighted_span"]
    assert hubbard.sector_dimension(model) == 108172480360000


def test_hubbard_workbench_ed_gap_drafts_and_geometry_preserve_results():
    from aiidalab_itensor_spectra.hubbard_ui import HubbardWorkbench

    widget = HubbardWorkbench()
    try:
        widget._solve()
        assert len(widget.results_by_sector) == 2
        assert "1000" in widget.status.value  # analytic t=1,U=4,V=1 gap = 1 eV
        assert "image/png" in widget.results.outputs[0]["data"]
        result = widget.result
        widget._arrange()
        assert widget.result is result
        widget.source.value = "chain 3 t=1 U=4\nsite 9 U=2"
        before = deepcopy(widget.model)
        widget.apply.click()
        assert widget.model == before and widget.pending and widget.solve_button.disabled
        widget.current.click()
        assert not widget.pending and not widget.solve_button.disabled
        widget.preset.value = "phena0"
        widget.load_preset.click()
        assert len(widget.model["sites"]) == 26 and widget.solve_button.disabled
        widget.solver.value = "DMRG"
        widget.suggest.click()
        proposed = widget._proposal["order"]
        widget.apply_order.click()
        assert widget._order_value() == proposed
        widget.paper_order.click()
        assert widget._order_value() == list(range(1, 27))
        widget._export(None)
        assert "hubbard-model.json" in widget.download.value
    finally:
        widget.close()


def test_carbon_cdxml_requires_explicit_defaults_and_rejects_noncarbon():
    from aiidalab_itensor_spectra.hubbard_import import import_carbon_cdxml

    xml = b'<CDXML><page><fragment><n id="1" p="0 0"/><n id="2" p="1 0"/><b B="1" E="2" Order="2"/></fragment></page></CDXML>'
    model = import_carbon_cdxml(xml, 4, 0.7, 1)
    assert model["hoppings"] == [{"i": 1, "j": 2, "t_eV": 0.7}]
    assert model["interactions"] == [{"i": 1, "j": 2, "V_eV": 1.0}]
    with pytest.raises(ValueError, match="carbon"):
        import_carbon_cdxml(xml.replace(b'id="2"', b'id="2" Element="1"'), 4, 0.7, 1)


def test_unified_app_hubbard_is_lazy_and_does_not_offer_chain_transfer(monkeypatch):
    from aiidalab_itensor_spectra import widgets
    from aiidalab_itensor_spectra.graph_schema import GRAPH_MODEL_IDENTIFIER
    from aiidalab_itensor_spectra.simulation import SimulationWidget

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", list)
    app = SimulationWidget()
    try:
        assert "hubbard" not in app.views
        app.model.value = hubbard.MODEL_IDENTIFIER
        view = app.views["hubbard"]
        assert app.to_graph.layout.display == app.to_chain.layout.display == "none"
        view.source.value += "\n# unfinished"
        app.model.value = GRAPH_MODEL_IDENTIFIER
        app.model.value = hubbard.MODEL_IDENTIFIER
        assert app.views["hubbard"] is view and view.pending
    finally:
        app.close()


def test_cli_roundtrip_preserves_solver_order_and_settings_and_never_overwrites(tmp_path):
    import json
    import subprocess
    import sys

    source = tmp_path / "model.txt"
    source.write_text("chain 4 t=1 U=4 V=1\nsite 2 epsilon=.2")
    output = tmp_path / "model.json"
    command = [sys.executable, "-m", "aiidalab_itensor_spectra.hubbard_cli"]
    subprocess.run(
        [*command, str(source), "--solver", "ED", "--output", str(output)], check=True, cwd=tmp_path
    )
    payload = json.loads(output.read_text())
    payload["order"] = [4, 3, 2, 1]
    payload["settings"]["max_bond"] = 64
    output.write_text(json.dumps(payload))
    completed = subprocess.run(
        [*command, str(output)], check=True, cwd=tmp_path, capture_output=True, text=True
    )
    assert json.loads(completed.stdout) == payload
    before = output.read_bytes()
    completed = subprocess.run(
        [*command, str(source), "--output", str(output)],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 2 and output.read_bytes() == before


def test_local_dmrg_preflight_guards_before_starting_process(monkeypatch):
    from aiidalab_itensor_spectra import hubbard_dmrg

    def forbidden(*args, **kwargs):
        raise AssertionError("No process should start after invalid input")

    monkeypatch.setattr(hubbard_dmrg.subprocess, "Popen", forbidden)
    model = hubbard.phenalenyl()
    with pytest.raises(ValueError, match="max_bond"):
        hubbard_dmrg.HubbardDMRGRun(model, settings={"max_bond": 5000})
    with pytest.raises(ValueError, match="permutation"):
        hubbard_dmrg.HubbardDMRGRun(model, order=[1] * 26)
    with pytest.raises(ValueError, match="1024 MiB"):
        hubbard_dmrg.HubbardDMRGRun(model, settings={"max_bond": 512})
