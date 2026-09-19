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
