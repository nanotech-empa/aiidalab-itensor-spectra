"""Real isolated provenance for stopping and continuing an interrupted spectrum."""

import io
from types import SimpleNamespace

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState

from aiidalab_itensor_spectra import process, search

pytest_plugins = ["aiida.tools.pytest_fixtures"]


@pytest.fixture
def interrupted(aiida_profile, aiida_localhost):
    def node(cls, label, kind):
        n = cls(process_type=kind)
        n.set_process_label(label)
        n.set_process_state(ProcessState.RUNNING)
        return n

    root = node(orm.WorkChainNode, "SpinChainWorkChain", "aiida.workflows:itensor_spin.full")
    physics = orm.Dict(dict={"model": "spin1_chain_spinhalf_impurity_v1", "length": 3,
                             "impurity_site": 2}).store()
    root.base.links.add_incoming(physics, link_type=LinkType.INPUT_WORK,
                                link_label="ground_state_parameters")
    params = orm.Dict(dict={"backend": "streaming", "threading_mode": "blocksparse",
                           "chebyshev_convention": "chebyshev-2n-minus-1-v2",
                           "spectral_cutoff": 1e-6, "max_bond_dimension": 0}).store()
    root.base.links.add_incoming(params, link_type=LinkType.INPUT_WORK,
                                link_label="spectral_parameters")
    root.store()
    gs_job = node(orm.CalcJobNode, "GroundStateCalculation",
                  "aiida.calculations:itensor_spin.ground_state")
    gs_job.base.links.add_incoming(root, link_type=LinkType.CALL_CALC, link_label="gs")
    gs_job.store()
    gs = orm.SinglefileData(file=io.BytesIO(b"retained fixture checkpoint"))
    gs.base.links.add_incoming(gs_job, link_type=LinkType.CREATE, link_label="ground_state")
    gs.store()
    metadata = orm.Dict(dict={"length": 3, "ground_states": 1, "total_tasks": 9})
    metadata.base.links.add_incoming(gs_job, link_type=LinkType.CREATE,
                                     link_label="ground_state_metadata")
    metadata.store()
    for data, label in [(gs, "ground_state"), (metadata, "ground_state_metadata")]:
        data.base.links.add_incoming(root, link_type=LinkType.RETURN, link_label=label)
    gs_job.set_process_state(ProcessState.FINISHED)
    gs_job.set_exit_status(0)
    adaptive = node(orm.WorkChainNode, "AdaptiveSpinSpectraWorkChain",
                    "aiida.workflows:itensor_spin.spectra_adaptive")
    adaptive.base.links.add_incoming(root, link_type=LinkType.CALL_WORK, link_label="spectra")
    adaptive.store()
    adaptive.base.attributes.set("paused", True)

    def segment(index=0, wrong_gs=False, wrong_parameters=False, invalid_status=False,
                exit_status=0):
        job = node(orm.CalcJobNode, "SpectralSegmentCalculation",
                   "aiida.calculations:itensor_spin.spectral_segment")
        job.base.links.add_incoming(adaptive, link_type=LinkType.CALL_CALC,
                                    link_label=f"segment_{index}")
        source = orm.SinglefileData(file=io.BytesIO(b"another checkpoint")).store() if wrong_gs else gs
        job.base.links.add_incoming(source, link_type=LinkType.INPUT_CALC, link_label="ground_state")
        values = {**params.get_dict(), "expected_total_tasks": 9}
        if wrong_parameters:
            values["spectral_cutoff"] = 1e-8
        plan = orm.Dict(dict={"parameters": values}).store()
        job.base.links.add_incoming(plan, link_type=LinkType.INPUT_CALC, link_label="resource_plan")
        job.store()
        status = orm.Dict(dict={"format_version": 1, "state": "checkpointed", "length": 3,
                               "ground_states": 1, "total_tasks": 8 if invalid_status else 9,
                               "completed_tasks": 0, "progress_units_completed": index,
                               "progress_units_total": 117, "segment_index": index,
                               "chebyshev_convention": "chebyshev-2n-minus-1-v2",
                               "backend": "streaming", "threading_mode": "blocksparse"})
        status.base.links.add_incoming(job, link_type=LinkType.CREATE, link_label="segment_status")
        status.store()
        folder = orm.RemoteData(computer=aiida_localhost,
                                remote_path=f"/tmp/preserved-fixture-{job.uuid}")
        folder.base.links.add_incoming(job, link_type=LinkType.CREATE, link_label="remote_folder")
        folder.store()
        job.set_process_state(ProcessState.FINISHED)
        job.set_exit_status(exit_status)
        return job, folder

    def stop():
        adaptive.set_process_state(ProcessState.KILLED)
        root.set_process_state(ProcessState.KILLED)

    return SimpleNamespace(root=root, adaptive=adaptive, gs=gs, metadata=metadata,
                           parameters=params, segment=segment, stop=stop,
                           computer=aiida_localhost)


def test_original_parent_exposes_its_nested_pause(interrupted):
    f = interrupted
    f.segment()
    record = search.record_from_node(f.root, recoveries={}, active_restarts={})
    assert record.state == "Paused"
    assert record.control_pk == f.adaptive.pk
    assert record.progress == "0/9 tasks"
    assert not record.can_restart


def test_stop_then_build_inventory_only_from_actual_preserved_segment(interrupted):
    f = interrupted
    _, folder = f.segment()
    f.stop()
    before = f.root.base.attributes.all
    original = f.parameters.get_dict()
    source = process.restart_source_nodes(f.root)
    assert source["ground_state"].uuid == f.gs.uuid
    assert source["restart_folder"].uuid == folder.uuid
    code = orm.InstalledCode(computer=f.computer, filepath_executable="/bin/true").store()
    builder = process.build_restart_workchain(
        source_node=f.root, code_pair=SimpleNamespace(spectral_uuid=str(code.uuid)),
        label="Stopped campaign continuation", description="Inventory before new spectral work",
        execution={"wallclock_seconds": 1200, "internal_stop_seconds": 1128,
                   "max_nodes": 1, "max_processes_per_node": 1, "max_threads_per_process": 1,
                   "partition": "local", "max_segments": 1, "max_node_hours": .5,
                   "max_stalled_segments": 1, "max_failed_segments": 0},
    )
    assert builder.ground_state.uuid == f.gs.uuid
    assert builder.restart_folder.uuid == folder.uuid
    assert builder.spectral_parameters.uuid == f.parameters.uuid
    assert "ground_state_code" not in builder
    assert builder.resource_limits.get_dict()["wallclock_seconds"] == 1200
    assert f.parameters.get_dict() == original
    assert f.root.base.attributes.all == before
    assert search.can_restart_node(f.root)
    record = search.record_from_node(f.root, recoveries={}, active_restarts={})
    assert record.state == "Killed"
    assert record.control_pk is None
    assert record.can_restart


def test_live_parent_cannot_start_a_separate_continuation(interrupted):
    f = interrupted
    f.segment()
    with pytest.raises(ValueError, match="Stop"):
        process.restart_source_nodes(f.root)


def test_terminal_parent_waits_for_its_remaining_children(interrupted):
    f = interrupted
    f.segment()
    f.root.set_process_state(ProcessState.KILLED)
    with pytest.raises(ValueError, match="remaining child"):
        process.restart_source_nodes(f.root)


def test_unsuccessful_segment_is_not_a_restart_source(interrupted):
    f = interrupted
    f.segment(exit_status=310)
    f.stop()
    with pytest.raises(ValueError, match="preserved spectral"):
        process.restart_source_nodes(f.root)


@pytest.mark.parametrize("mismatch", ["wrong_gs", "wrong_parameters", "invalid_status"])
def test_unrelated_or_invalid_segment_is_not_a_restart_source(interrupted, mismatch):
    f = interrupted
    f.segment(**{mismatch: True})
    f.stop()
    with pytest.raises(ValueError, match="preserved spectral"):
        process.restart_source_nodes(f.root)


def test_latest_valid_segment_is_selected_without_changing_older_sources(interrupted):
    f = interrupted
    first, old = f.segment(0)
    second, latest = f.segment(1)
    f.stop()
    attrs = first.base.attributes.all
    assert process.restart_source_nodes(f.root)["restart_folder"].uuid == latest.uuid
    assert old.is_stored and latest.is_stored
    assert first.base.attributes.all == attrs
