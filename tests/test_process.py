from aiidalab_itensor_spectra.process import supported_suffix


def test_supported_code_versions():
    assert supported_suffix("0.4.0-local")
    assert supported_suffix("0.5.1")
    assert not supported_suffix("0.3.0-v6")
    assert not supported_suffix("l23-gold")
