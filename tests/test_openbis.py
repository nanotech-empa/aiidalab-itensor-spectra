import json

import numpy as np
import pytest

from aiidalab_itensor_spectra.graph_exact import solve_graph
from aiidalab_itensor_spectra.graph_text import parse_graph_text
from aiidalab_itensor_spectra.openbis import snapshot_arguments


def test_ed_snapshot_preserves_transition_weights_and_pair_labels():
    result = solve_graph(parse_graph_text("chain 3 S=1/2 J=1"))
    snapshot = snapshot_arguments("spin_graph", [result])
    saved = json.loads(snapshot["files"]["model-results.json"])
    np.testing.assert_array_equal(saved["results"][0]["energies_meV"], result["energies_meV"])
    for site, (energy, weights) in result["transitions"].items():
        np.testing.assert_array_equal(saved["results"][0]["transitions"][str(site)][1], weights)
    assert "1,2" in saved["results"][0]["correlations"]
    assert saved["solver"] == "ED"
    assert saved["units"]["energy"] == "meV"


def test_hubbard_keeps_all_sectors_and_partial_verdict():
    results = [
        {
            "solver": "DMRG",
            "diagnostics_passed": passed,
            "model": {"two_sz": sector},
            "energy_eV": -1.0 + sector,
        }
        for sector, passed in [(0, True), (2, False)]
    ]
    snapshot = snapshot_arguments("hubbard", results)
    assert len(snapshot["payload"]["results"]) == 2
    assert snapshot["payload"]["converged"] is False
    assert snapshot["payload"]["units"]["energy"] == "eV"
    with pytest.raises(ValueError):
        snapshot_arguments("hubbard", [])
