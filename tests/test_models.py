import pytest
from aiida_itensor_spin.contracts import MIXED_MODEL_IDENTIFIER, MODEL_IDENTIFIER

from aiidalab_itensor_spectra.models import (
    MODEL_REGISTRY,
    allowed_twice_sz_sectors,
    collect_parameters,
)


def test_registered_model_and_defaults():
    model = MODEL_REGISTRY[MODEL_IDENTIFIER]
    values = {item.key: item.default for item in model.basic + model.advanced}
    result = collect_parameters(MODEL_IDENTIFIER, values)
    assert result["length"] == 11
    assert result["impurity_site"] == 6
    assert result["spectral_cutoff"] == 1e-6
    assert {"J_meV", "JL_meV", "JR_meV"} <= set(result)


def test_spectral_bond_cap_is_exposed_for_both_models():
    for model in MODEL_REGISTRY.values():
        parameter = next(p for p in model.advanced if p.key == "max_bond_dimension")
        assert parameter.default == 0
        assert parameter.minimum == 0
        assert "does not cap DMRG" in parameter.help


def test_mixed_spin_chain_and_sector_choices():
    model = MODEL_REGISTRY[MIXED_MODEL_IDENTIFIER]
    values = {item.key: item.default for item in model.basic + model.advanced}
    values["site_spins"] = "0.5, 1, 2, 1, 0.5"
    values["couplings_meV"] = "10, 10, 10, 10"
    result = collect_parameters(MIXED_MODEL_IDENTIFIER, values)

    assert result["length"] == 5
    assert result["site_spins"] == [0.5, 1.0, 2.0, 1.0, 0.5]
    assert result["couplings_meV"] == [10.0, 10.0, 10.0, 10.0]
    assert allowed_twice_sz_sectors(result["site_spins"]) == list(range(-10, 11, 2))


def test_mixed_spin_chain_rejects_invalid_sites_and_bond_count():
    model = MODEL_REGISTRY[MIXED_MODEL_IDENTIFIER]
    values = {item.key: item.default for item in model.basic + model.advanced}
    values["site_spins"] = "0.5, 0.7, 1"
    values["couplings_meV"] = "1, 1"
    with pytest.raises(ValueError, match="integer or half-integer"):
        collect_parameters(MIXED_MODEL_IDENTIFIER, values)

    values["site_spins"] = "0.5, 1, 0.5"
    values["couplings_meV"] = "1"
    with pytest.raises(ValueError, match="one bond coupling"):
        collect_parameters(MIXED_MODEL_IDENTIFIER, values)
