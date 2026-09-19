from types import SimpleNamespace

from aiidalab_itensor_spectra.search import recovery_for_node, state_name


class Namespace(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exception:
            raise AttributeError(key) from exception


def test_recovery_is_resolved_through_ground_state_uuid():
    ground_state = SimpleNamespace(uuid="ground-state-uuid")
    original = SimpleNamespace(
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=ground_state),
    )
    recovery = SimpleNamespace(uuid="recovery-uuid")

    assert recovery_for_node(
        original, {"ground-state-uuid": recovery}
    ) is recovery

    completed = SimpleNamespace(
        process_label="SpinChainWorkChain",
        outputs=Namespace(ground_state=ground_state, spectrum=object()),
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
