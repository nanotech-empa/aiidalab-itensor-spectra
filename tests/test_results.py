import numpy as np

from aiidalab_itensor_spectra.results import (
    parse_ground_state_summary,
    parse_spectrum,
    parse_task_timings,
)


def test_ground_state_summary():
    text = """# List of energies:
[-3.0, -2.5]
# Energy of highest-energy state:
4.25
# List of S:
[0.5, 1.5]
# List of Sz:
[0.5, 0.5]
# List of energies after symmetrization:
[-3.0]
"""
    result = parse_ground_state_summary(text)
    assert result.energies_meV == (-3.0, -2.5)
    assert result.symmetrized_energies_meV == (-3.0,)
    assert result.highest_energy_meV == 4.25


def test_spectrum_and_timings():
    data = parse_spectrum("state\tsite\tomega_meV\tchi\n1\t1\t1.0\t0.2\n1\t1\t0.0\t0.1\n")
    np.testing.assert_allclose(data[1][1][0], [0.0, 1.0])
    rows = parse_task_timings(
        "task\tstate\tsite\tchannel\tweight\tworker\tthreads\tthreading_mode\tseconds\tfile\n"
        "1\t1\t2\tzz\t1\t0\t2\tblocksparse\t12.5\tx\n"
    )
    assert rows[0]["seconds"] == 12.5


def test_bond_cap_diagnostics_are_read_without_claiming_convergence():
    rows = parse_task_timings(
        "task\tstate\tsite\tchannel\tseconds\tmax_bond_dimension\tcap_reached_bonds\tcutoff_exceeded_bonds\tmax_discarded_weight\n"
        "1\t1\t2\tzz\t12.5\t9500\t8\t3\t2.5e-7\n"
    )
    assert rows[0]["max_bond_dimension"] == 9500
    assert rows[0]["cutoff_exceeded_bonds"] == 3
    assert rows[0]["max_discarded_weight"] == 2.5e-7


def test_actual_peak_is_distinct_from_cap():
    text = (
        "task\tstate\tsite\tchannel\tseconds\tmax_bond_dimension\tcap_reached_bonds\tcutoff_exceeded_bonds\tmax_discarded_weight\n"
        "1\t1\t2\tzz\t12.5\t8000\t0\t0\t1e-9\n"
        "2\t1\t2\tpm\t11.0\t8000\t0\t0\t1e-9\n"
    )
    report = (
        "task=1 state=1 site=2 channel=zz max_bond_dimension=8000\n"
        'compression_diagnostics=Dict("max_observed_bond_dimension" => 321, "measured_bonds" => 100)\n'
        "task=2 state=1 site=2 channel=pm max_bond_dimension=8000\n"
        'compression_diagnostics=Dict("max_observed_bond_dimension" => 0, "measured_bonds" => 0)\n'
    )
    rows = parse_task_timings(text, report)
    assert rows[0]["max_observed_bond_dimension"] == 321
    assert rows[0]["max_bond_dimension"] == 8000
    assert "max_observed_bond_dimension" not in rows[1]
    assert "max_observed_bond_dimension" not in parse_task_timings(text)[0]


def test_peak_can_be_read_from_compact_table():
    rows = parse_task_timings(
        "task\tstate\tsite\tchannel\tseconds\tmax_observed_bond_dimension\n"
        "1\t1\t2\tzz\t12.5\t42\n"
    )
    assert rows[0]["max_observed_bond_dimension"] == 42
