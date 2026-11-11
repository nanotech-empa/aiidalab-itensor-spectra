import json

from aiida_itensor_spin.contracts import MIXED_MODEL_IDENTIFIER, MODEL_IDENTIFIER

from aiidalab_itensor_spectra.viewer_details import (
    chain_rows,
    input_summary_html,
    task_details_html,
)


def test_mixed_chain_summary_uses_stored_spins_and_bonds():
    values = {
        "model": MIXED_MODEL_IDENTIFIER, "length": 5,
        "site_spins": [0.5, 1, 2, 1, 0.5], "couplings_meV": [18.4, 16.7, 96.8, 16.7],
        "spectral_cutoff": 1e-6, "seed": 123,
    }
    original = json.dumps(values, sort_keys=True)
    result = input_summary_html(values, {"length": 5}, {"spectral_cutoff": 1e-8, "max_bond_dimension": 8000})
    assert "site 3: S=2" in result and "S=1/2" in result
    assert "bond 3–4: 96.8 meV" in result
    assert "Maximum spectral bond dimension" in result and "8000" in result
    assert "1e-08" in result and "123" in result
    assert chain_rows(values, {})[-1] == (5, 0.5, None)
    assert json.dumps(values, sort_keys=True) == original


def test_legacy_impurity_model_is_expanded_exactly():
    values = {"model": MODEL_IDENTIFIER, "length": 5, "impurity_site": 3,
              "J_meV": 18.4, "JL_meV": 16.7, "JR_meV": 51.1}
    assert chain_rows(values, {}) == [
        (1, 1.0, 18.4), (2, 1.0, 16.7), (3, 0.5, 51.1), (4, 1.0, 18.4), (5, 1.0, None)
    ]


def test_missing_inputs_are_not_filled_from_current_gui_defaults():
    result = input_summary_html({}, {"length": 2, "model": "future_<model>"}, {})
    assert "future_&lt;model&gt;" in result
    assert "S=—" in result and "18.4" not in result


def test_task_table_reports_measured_peak_and_marks_unknown_legacy_values():
    rows = [
        {"task": 1, "state": 1, "site": 2, "channel": "zz", "seconds": 12.5,
         "max_bond_dimension": 8000, "max_observed_bond_dimension": 120,
         "cap_reached_bonds": 0, "cutoff_exceeded_bonds": 0, "max_discarded_weight": 1e-9},
        {"task": 2, "state": 1, "site": 2, "channel": "pm", "seconds": 8.5},
    ]
    result = task_details_html(rows)
    assert "<td>120</td><td>8000</td><td>no</td>" in result
    assert "not recorded" in result
    assert "12.50" in result


def test_task_plot_filters_initial_state_and_shows_bond_measurements(monkeypatch):
    import numpy as np
    import aiidalab_itensor_spectra.widgets as widgets

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "query_records", lambda: [])
    figures = []
    monkeypatch.setattr(widgets, "display", figures.append)
    viewer = widgets.ResultsViewer()
    viewer.spectra = {1: {1: (np.array([0., 1.]), np.array([0.1, 0.2]))}}
    viewer.timings = [
        {"task": 1, "state": 1, "site": 1, "channel": "zz", "seconds": 12.5,
         "max_observed_bond_dimension": 23},
        {"task": 2, "state": 2, "site": 1, "channel": "zz", "seconds": 999.},
    ]
    viewer.state.options = [("State 1", 1)]
    viewer.state.value = 1
    viewer.kind.value = "timings"
    assert len(figures[-1].axes) == 2
    assert list(figures[-1].axes[0].collections[0].get_offsets()[:, 1]) == [12.5]
    assert list(figures[-1].axes[1].collections[0].get_offsets()[:, 1]) == [23]
    assert "999" not in viewer.task_details.value
    assert viewer.task_details.layout.display == ""
    viewer.close()
