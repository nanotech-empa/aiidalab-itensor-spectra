import inspect

from aiidalab_itensor_spectra import process
from aiidalab_itensor_spectra.process import supported_suffix


def test_supported_code_versions():
    assert supported_suffix("0.4.0-local")
    assert supported_suffix("0.5.1")
    assert not supported_suffix("0.3.0-v6")
    assert not supported_suffix("l23-gold")


def test_spectral_cutoff_is_an_explicit_spectral_input():
    source = inspect.getsource(process.build_workchain)
    assert chr(34) + "spectral_cutoff" + chr(34) + ": normalized_parameters[" in source


def test_restart_uses_official_inventory_first_workchain():
    source = inspect.getsource(process.build_restart_workchain)
    assert 'WorkflowFactory("itensor_spin.spectra_restart")' in source
    assert 'builder.restart_folder = source["restart_folder"]' in source
    assert 'builder.max_node_hours' in source
