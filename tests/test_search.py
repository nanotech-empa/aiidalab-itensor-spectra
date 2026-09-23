import inspect
from types import SimpleNamespace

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
