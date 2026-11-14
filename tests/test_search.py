import inspect
from types import SimpleNamespace

import pytest

from aiidalab_itensor_spectra import search
from aiidalab_itensor_spectra.search import (
    can_restart_node,
    paused_process,
    recovery_for_node,
    state_name,
)


class Namespace(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exception:
            raise AttributeError(key) from exception


def test_recovery_is_resolved_through_ground_state_uuid():
    ground_state = SimpleNamespace(uuid="ground-state-uuid")
    spectral_parameters = SimpleNamespace(get_dict=lambda: {"spectral_cutoff": 1e-8})
    original = SimpleNamespace(
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=ground_state),
        inputs=Namespace(spectral_parameters=spectral_parameters),
    )
    recovery = SimpleNamespace(uuid="recovery-uuid")
    signature = ("ground-state-uuid", '{"spectral_cutoff":1e-08}')

    assert recovery_for_node(original, {signature: recovery}) is recovery

    completed = SimpleNamespace(
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=ground_state, spectrum=object()),
        inputs=Namespace(spectral_parameters=spectral_parameters),
    )
    assert recovery_for_node(completed, {"ground-state-uuid": recovery}) is None


def test_nonzero_finished_process_is_not_reported_as_success():
    node = SimpleNamespace(
        is_finished_ok=False,
        is_excepted=False,
        is_killed=False,
        base=SimpleNamespace(attributes={}),
        process_state=SimpleNamespace(value="finished"),
    )
    assert state_name(node) == "Failed"


def test_incomplete_parent_with_remote_state_is_restartable():
    node = SimpleNamespace(
        process_label="SpinChainWorkChain",
        is_finished_ok=False,
        is_terminated=True,
        outputs=Namespace(
            ground_state=object(),
            ground_state_metadata=object(),
            final_remote_folder=object(),
        ),
        inputs=Namespace(spectral_parameters=object()),
    )
    assert can_restart_node(node)


def test_completed_parent_is_not_restartable():
    node = SimpleNamespace(
        process_label="SpinChainWorkChain",
        is_finished_ok=True,
        outputs=Namespace(spectrum=object()),
    )
    assert not can_restart_node(node)


def test_recovery_requires_matching_spectral_parameters():
    ground_state = SimpleNamespace(uuid="ground-state-uuid")
    parameters = SimpleNamespace(get_dict=lambda: {"spectral_cutoff": 1e-8})
    node = SimpleNamespace(
        process_label="SpinSpectraWorkChain",
        outputs=Namespace(),
        inputs=Namespace(ground_state=ground_state, spectral_parameters=parameters),
    )
    wrong_signature = ("ground-state-uuid", '{"spectral_cutoff":1e-06}')
    assert recovery_for_node(node, {wrong_signature: object()}) is None


def test_active_restart_suppresses_duplicate_continue_action():
    source = inspect.getsource(search.record_from_node)
    assert '"Continuing"' in source
    assert 'active is None' in source


def test_nested_adaptive_pause_is_visible_on_active_restart():
    running = SimpleNamespace(
        base=SimpleNamespace(attributes={}),
        called_descendants=[
            SimpleNamespace(base=SimpleNamespace(attributes={})),
            SimpleNamespace(base=SimpleNamespace(attributes={"paused": True}), pk=42),
        ],
    )

    assert paused_process(running).pk == 42
    assert paused_process(SimpleNamespace(base=SimpleNamespace(attributes={}), called_descendants=[])) is None


@pytest.mark.parametrize(
    "changed",
    [
        {},
        {"spectral_cutoff": 1e-6},
        {"max_bond_dimension": 4000},
        {"omega_step": 0.02},
    ],
)
def test_blas_recovery_matches_only_the_same_numerical_calculation(changed):
    parameters = {
        "spectral_cutoff": 1e-8,
        "max_bond_dimension": 8000,
        "omega_step": 0.01,
    }
    gs = SimpleNamespace(uuid="same-ground-state")
    original = SimpleNamespace(
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=gs),
        inputs=Namespace(spectral_parameters=SimpleNamespace(get_dict=lambda: parameters)),
    )
    continued = {
        **parameters,
        "kernel_threading_mode": "blas",
        "blas_threads": 8,
        **changed,
    }
    signature = search.recovery_signature(gs, SimpleNamespace(get_dict=lambda: continued))
    recovery = object()
    assert (recovery_for_node(original, {signature: recovery}) is recovery) == (not changed)
    wrong_gs = search.recovery_signature(
        SimpleNamespace(uuid="another-ground-state"),
        SimpleNamespace(get_dict=lambda: continued),
    )
    assert recovery_for_node(original, {wrong_gs: recovery}) is None


def test_adaptive_continuation_is_continuing_then_recovered(monkeypatch):
    gs = SimpleNamespace(uuid="ground-state")
    parameters = {"spectral_cutoff": 1e-8, "max_bond_dimension": 8000}
    original = SimpleNamespace(
        uuid="original-uuid",
        pk=1,
        label="L50",
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=gs),
        inputs=Namespace(
            spectral_parameters=SimpleNamespace(get_dict=lambda: parameters),
            ground_state_parameters=SimpleNamespace(get_dict=lambda: {"length": 50}),
        ),
        is_finished_ok=False,
        is_excepted=False,
        is_killed=False,
        base=SimpleNamespace(attributes={"paused": True}),
        called_descendants=[],
    )
    continuation = SimpleNamespace(
        uuid="continuation-uuid",
        pk=2,
        process_label="AdaptiveSpinSpectraWorkChain",
        inputs=Namespace(
            ground_state=gs,
            spectral_parameters=SimpleNamespace(
                get_dict=lambda: {**parameters, "kernel_threading_mode": "blas", "blas_threads": 8}
            ),
        ),
        outputs=Namespace(),
        is_finished_ok=False,
        is_terminated=False,
        base=SimpleNamespace(
            attributes={}, extras={"restart_source_uuid": "original-uuid"}
        ),
        called_descendants=[],
    )

    class RecoveryQuery:
        def append(self, _node_type, *, filters, project):
            self.labels = filters["attributes.process_label"]["in"]
            return self

        def order_by(self, _order):
            return self

        def all(self, *, flat):
            return [continuation] if continuation.process_label in self.labels else []

    monkeypatch.setattr(search.orm, "QueryBuilder", RecoveryQuery)
    monkeypatch.setattr(search, "can_restart_node", lambda _node: True)
    recoveries = search.completed_recoveries_by_ground_state()
    active = search.active_restarts_by_source()
    record = search.record_from_node(original, recoveries, active)
    assert record.state == "Continuing"
    assert not record.has_results
    assert not record.can_restart
    assert record.uuid == "original-uuid"

    # Finishing without a spectrum must not advertise recovered results.
    continuation.is_finished_ok = True
    continuation.is_terminated = True
    assert not search.completed_recoveries_by_ground_state()
    continuation.outputs["spectrum"] = object()
    recoveries = search.completed_recoveries_by_ground_state()
    record = search.record_from_node(original, recoveries, search.active_restarts_by_source())
    assert record.state == "Recovered"
    assert record.has_results
    assert not record.can_restart
    assert record.uuid == "original-uuid"
    assert recovery_for_node(original, recoveries) is continuation
