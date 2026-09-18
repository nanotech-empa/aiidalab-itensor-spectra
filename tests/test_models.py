from aiida_itensor_spin.contracts import MODEL_IDENTIFIER

from aiidalab_itensor_spectra.models import MODEL_REGISTRY, collect_parameters


def test_registered_model_and_defaults():
    model = MODEL_REGISTRY[MODEL_IDENTIFIER]
    values = {item.key: item.default for item in model.basic + model.advanced}
    result = collect_parameters(MODEL_IDENTIFIER, values)
    assert result["length"] == 11
    assert result["impurity_site"] == 6
    assert result["spectral_cutoff"] == 1e-6
    assert {"J_meV", "JL_meV", "JR_meV"} <= set(result)
