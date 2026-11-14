"""Code discovery and standard WorkChain builder construction."""

import re
from dataclasses import dataclass

from aiida import orm
from aiida.engine import submit
from aiida.plugins import WorkflowFactory
from aiida_itensor_spin.contracts import (
    MIXED_MODEL_IDENTIFIER,
    MOMENT_CONVENTION,
    build_sector_ensemble_plan,
    normalize_ground_state_parameters,
    normalize_layout,
    normalize_parameters,
    normalize_resource_limits,
    validate_segment_status,
)

from . import APP_IDENTIFIER, __version__
from .graph_schema import GRAPH_MODEL_IDENTIFIER

GS_PREFIX = "itensor-spin-gs-"
SEG_PREFIX = "itensor-spin-segment-"
VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:[-.].*)?$")


@dataclass(frozen=True)
class CodePair:
    suffix: str
    computer_label: str
    ground_state_uuid: str
    spectral_uuid: str

    @property
    def key(self):
        return self.ground_state_uuid + "|" + self.spectral_uuid

    @property
    def display_label(self):
        return f"{self.suffix} — {self.computer_label}"


def supported_suffix(suffix):
    match = VERSION.match(suffix)
    return bool(match and tuple(map(int, match.groups())) >= (0, 4, 0))


def find_code_pairs():
    query = orm.QueryBuilder().append(orm.InstalledCode, project=["*"])
    ground, spectra = {}, {}
    for code in query.all(flat=True):
        plugin, label = getattr(code, "default_calc_job_plugin", None), code.label
        if plugin == "itensor_spin.ground_state" and label.startswith(GS_PREFIX):
            suffix = label[len(GS_PREFIX) :]
            if supported_suffix(suffix):
                ground[(str(code.computer.uuid), suffix)] = code
        elif plugin == "itensor_spin.spectral_segment" and label.startswith(SEG_PREFIX):
            suffix = label[len(SEG_PREFIX) :]
            if supported_suffix(suffix):
                spectra[(str(code.computer.uuid), suffix)] = code
    pairs = []
    for key, gs_code in ground.items():
        spectral = spectra.get(key)
        if spectral:
            pairs.append(
                CodePair(
                    key[1],
                    gs_code.computer.label,
                    str(gs_code.uuid),
                    str(spectral.uuid),
                )
            )
    return sorted(
        pairs,
        key=lambda pair: (
            pair.computer_label != "localhost",
            "dev" in pair.suffix,
            pair.display_label,
        ),
    )


def build_workchain(
    *,
    code_pair,
    label,
    description,
    parameters,
    execution,
    requested_sectors=None,
):
    """Build either one fixed-model workflow or a generic sector ensemble."""
    raw_parameters = dict(parameters)
    if raw_parameters.get("model") == GRAPH_MODEL_IDENTIFIER:
        from .models import supports_graph_submission

        if not supports_graph_submission():
            raise ValueError("The installed workflow backend does not support general graphs. Use the local graph solvers, or copy a supported open Heisenberg chain to the chain workflow.")
    is_ensemble = requested_sectors is not None
    if is_ensemble and raw_parameters.get("model") not in {MIXED_MODEL_IDENTIFIER, GRAPH_MODEL_IDENTIFIER}:
        raise ValueError("Explicit sector ensembles require the general mixed-spin model")
    if is_ensemble and "target_twice_sz" in raw_parameters:
        raise ValueError("Select sectors through the sector selector, not target_twice_sz")

    normalized_parameters = normalize_ground_state_parameters(raw_parameters)
    if normalized_parameters["model"] == GRAPH_MODEL_IDENTIFIER:
        graph_code = orm.load_code(code_pair.ground_state_uuid)
        if not graph_code.base.extras.get("supports_spin_graph", False):
            raise ValueError("This model requires a separately deployed graph-capable Code; existing production Codes cannot run it")
        del graph_code
    if parameters.get("max_bond_dimension", 0):
        spectral_code = orm.load_code(code_pair.spectral_uuid)
        if not spectral_code.base.extras.get("supports_spectral_bond_cap", False):
            raise ValueError("Choose a bond-cap-enabled execution target; the selected engine cannot enforce this limit")
    if is_ensemble:
        normalized_parameters.pop("target_twice_sz", None)

    wallclock = int(execution["wallclock_seconds"])
    common = {
        "wallclock_seconds": wallclock,
        "internal_stop_seconds": int(execution["internal_stop_seconds"]),
        "partition": str(execution["partition"]),
    }
    gs_resources = normalize_layout(
        {
            "nodes": 1,
            "processes_per_node": 1,
            "threads_per_process": int(execution["ground_state_threads"]),
            **common,
        }
    )
    spectral_parameters = normalize_parameters(
        {
            "chebyshev_convention": MOMENT_CONVENTION,
            "backend": "streaming",
            "threading_mode": normalized_parameters["threading_mode"],
            "ground_state_filename": "gs_checkpoint.jld2",
            "checkpoint_every": int(execution["checkpoint_every"]),
            "heartbeat_every": 1,
            "spectral_cutoff": normalized_parameters["spectral_cutoff"],
            "max_bond_dimension": parameters.get("max_bond_dimension", 0),
        }
    )
    spectral_resources = normalize_resource_limits(
        {
            "max_nodes": int(execution["max_nodes"]),
            "max_processes_per_node": int(execution["max_processes_per_node"]),
            "max_threads_per_process": int(execution["max_threads_per_process"]),
            **common,
        }
    )

    if is_ensemble:
        ensemble_resources = {
            "max_total_nodes": int(execution["max_total_nodes"]),
            "max_concurrent_sectors": int(execution["max_concurrent_sectors"]),
        }
        plan = build_sector_ensemble_plan(
            normalized_parameters,
            list(requested_sectors),
            spectral_resources,
            ensemble_resources,
        )
        builder = WorkflowFactory("itensor_spin.sector_ensemble").get_builder()
        builder.requested_sectors = orm.List(list=plan["requested_sectors"])
        builder.ensemble_resources = orm.Dict(dict=ensemble_resources)
    else:
        builder = WorkflowFactory("itensor_spin.full").get_builder()

    builder.metadata.label = label.strip() or f"ITensor L{normalized_parameters.get('length')}"
    builder.metadata.description = description.strip()
    builder.ground_state_code = orm.load_code(code_pair.ground_state_uuid)
    builder.spectral_code = orm.load_code(code_pair.spectral_uuid)
    builder.ground_state_parameters = orm.Dict(dict=normalized_parameters)
    builder.ground_state_resources = orm.Dict(dict=gs_resources)
    builder.spectral_parameters = orm.Dict(dict=spectral_parameters)
    builder.spectral_resources = orm.Dict(dict=spectral_resources)
    builder.max_segments = orm.Int(int(execution["max_segments"]))
    builder.max_node_hours = orm.Float(float(execution["max_node_hours"]))
    builder.max_stalled_segments = orm.Int(int(execution["max_stalled_segments"]))
    builder.max_failed_segments = orm.Int(int(execution["max_failed_segments"]))
    return builder


def submit_workchain(builder, model):
    node = submit(builder)
    extras = {
        "aiidalab_app": APP_IDENTIFIER,
        "aiidalab_app_version": __version__,
        "hamiltonian_model": model,
    }
    if "requested_sectors" in node.inputs:
        extras["requested_twice_sz_sectors"] = node.inputs.requested_sectors.get_list()
    node.base.extras.set_many(extras)
    return node


def _preserved_segment_folder(node, ground_state, metadata, spectral_parameters):
    """Find validated state in a stopped parent's actual provenance descendants."""
    descendants = list(node.called_descendants)
    if any(not child.is_terminated for child in descendants):
        raise ValueError("Stop the calculation's remaining child processes before continuing separately")
    candidates = []
    original = spectral_parameters.get_dict()
    total_tasks = metadata.get_dict().get("total_tasks")
    for child in descendants:
        if (
            not isinstance(child, orm.CalcJobNode)
            or child.process_type != "aiida.calculations:itensor_spin.spectral_segment"
            or not child.is_finished_ok
        ):
            continue
        try:
            if child.inputs.ground_state.uuid != ground_state.uuid:
                continue
            parameters = child.inputs.resource_plan.get_dict()["parameters"]
            if any(parameters.get(key) != value for key, value in original.items()):
                continue
            status = validate_segment_status(child.outputs.segment_status.get_dict(), parameters)
            if status["total_tasks"] != total_tasks:
                continue
            folder = child.outputs.remote_folder
            if not isinstance(folder, orm.RemoteData):
                continue
            candidates.append((int(status.get("segment_index", 0)), child.ctime, child.pk, folder))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    if not candidates:
        raise ValueError("Calculation has no validated preserved spectral RemoteData")
    return max(candidates, key=lambda item: item[:3])[3]


def restart_source_nodes(node):
    """Resolve supported immutable inputs for a spectral continuation."""
    if not node.is_terminated:
        raise ValueError("Stop this calculation before starting a separate continuation")
    if node.process_label in {"SpinSpectraWorkChain", "SpinSpectraRestartWorkChain"}:
        ground_state = node.inputs.ground_state
        ground_state_metadata = node.inputs.ground_state_metadata
        spectral_parameters = node.inputs.spectral_parameters
    elif node.process_label == "SpinChainWorkChain":
        ground_state = node.outputs.ground_state
        ground_state_metadata = node.outputs.ground_state_metadata
        spectral_parameters = node.inputs.spectral_parameters
    else:
        raise ValueError(f"{node.process_label} does not support spectral continuation")
    try:
        restart_folder = node.outputs.final_remote_folder
    except (AttributeError, KeyError):
        restart_folder = _preserved_segment_folder(
            node, ground_state, ground_state_metadata, spectral_parameters
        )
    return {
        "ground_state": ground_state,
        "ground_state_metadata": ground_state_metadata,
        "spectral_parameters": spectral_parameters,
        "restart_folder": restart_folder,
    }


def build_restart_workchain(*, source_node, code_pair, label, description, execution):
    """Build the official inventory-first spectral restart WorkChain."""
    source = restart_source_nodes(source_node)
    code = orm.load_code(code_pair.spectral_uuid)
    if source["restart_folder"].computer.uuid != code.computer.uuid:
        raise ValueError("Selected execution target differs from the restart RemoteData computer")
    original_parameters = source["spectral_parameters"].get_dict()
    requested_cap = execution.get("max_bond_dimension", original_parameters.get("max_bond_dimension", 0))
    if requested_cap and not code.base.extras.get("supports_spectral_bond_cap", False):
        raise ValueError("Choose a bond-cap-enabled engine for this continuation")
    spectral_parameters = source["spectral_parameters"]
    if requested_cap != original_parameters.get("max_bond_dimension", 0):
        original_parameters["max_bond_dimension"] = requested_cap
        spectral_parameters = orm.Dict(dict=normalize_parameters(original_parameters))

    wallclock = int(execution["wallclock_seconds"])
    resource_limits = normalize_resource_limits(
        {
            "max_nodes": int(execution["max_nodes"]),
            "max_processes_per_node": int(execution["max_processes_per_node"]),
            "max_threads_per_process": int(execution["max_threads_per_process"]),
            "wallclock_seconds": wallclock,
            "internal_stop_seconds": int(execution["internal_stop_seconds"]),
            "partition": str(execution["partition"]),
        }
    )
    builder = WorkflowFactory("itensor_spin.spectra_restart").get_builder()
    builder.metadata.label = label.strip() or f"Continuation of {source_node.label}"
    builder.metadata.description = description.strip()
    builder.code = code
    builder.ground_state = source["ground_state"]
    builder.ground_state_metadata = source["ground_state_metadata"]
    builder.spectral_parameters = spectral_parameters
    builder.resource_limits = orm.Dict(dict=resource_limits)
    builder.restart_folder = source["restart_folder"]
    builder.max_segments = orm.Int(int(execution["max_segments"]))
    builder.max_node_hours = orm.Float(float(execution["max_node_hours"]))
    builder.max_stalled_segments = orm.Int(int(execution["max_stalled_segments"]))
    builder.max_failed_segments = orm.Int(int(execution["max_failed_segments"]))
    return builder


def submit_restart_workchain(builder, source_node):
    node = submit(builder)
    node.base.extras.set_many(
        {
            "aiidalab_app": APP_IDENTIFIER,
            "aiidalab_app_version": __version__,
            "restart_source_uuid": str(source_node.uuid),
        }
    )
    return node
