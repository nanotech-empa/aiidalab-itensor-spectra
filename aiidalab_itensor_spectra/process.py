"""Code discovery and standard full-WorkChain builder construction."""

import re
from dataclasses import dataclass

from aiida import orm
from aiida.engine import submit
from aiida.plugins import WorkflowFactory
from aiida_itensor_spin.contracts import (
    MOMENT_CONVENTION,
    normalize_ground_state_parameters,
    normalize_layout,
    normalize_parameters,
    normalize_resource_limits,
)

from . import APP_IDENTIFIER, __version__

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
            suffix = label[len(GS_PREFIX):]
            if supported_suffix(suffix):
                ground[(str(code.computer.uuid), suffix)] = code
        elif plugin == "itensor_spin.spectral_segment" and label.startswith(SEG_PREFIX):
            suffix = label[len(SEG_PREFIX):]
            if supported_suffix(suffix):
                spectra[(str(code.computer.uuid), suffix)] = code
    pairs = []
    for key, gs_code in ground.items():
        spectral = spectra.get(key)
        if spectral:
            pairs.append(CodePair(key[1], gs_code.computer.label, str(gs_code.uuid),
                                  str(spectral.uuid)))
    return sorted(pairs, key=lambda pair: (pair.computer_label != "localhost",
                                           "dev" in pair.suffix, pair.display_label))


def build_workchain(*, code_pair, label, description, parameters, execution):
    parameters = normalize_ground_state_parameters(parameters)
    wallclock = int(execution["wallclock_seconds"])
    common = {
        "wallclock_seconds": wallclock,
        "internal_stop_seconds": int(execution["internal_stop_seconds"]),
        "partition": str(execution["partition"]),
    }
    gs_resources = normalize_layout({
        "nodes": 1, "processes_per_node": 1,
        "threads_per_process": int(execution["ground_state_threads"]), **common,
    })
    spectral_parameters = normalize_parameters({
        "chebyshev_convention": MOMENT_CONVENTION,
        "backend": "streaming",
        "threading_mode": parameters["threading_mode"],
        "ground_state_filename": "gs_checkpoint.jld2",
        "checkpoint_every": int(execution["checkpoint_every"]),
        "heartbeat_every": 1,
    })
    spectral_resources = normalize_resource_limits({
        "max_nodes": int(execution["max_nodes"]),
        "max_processes_per_node": int(execution["max_processes_per_node"]),
        "max_threads_per_process": int(execution["max_threads_per_process"]), **common,
    })
    builder = WorkflowFactory("itensor_spin.full").get_builder()
    builder.metadata.label = label.strip() or f"ITensor L{parameters['length']}"
    builder.metadata.description = description.strip()
    builder.ground_state_code = orm.load_code(code_pair.ground_state_uuid)
    builder.spectral_code = orm.load_code(code_pair.spectral_uuid)
    builder.ground_state_parameters = orm.Dict(dict=parameters)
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
    node.base.extras.set_many({
        "aiidalab_app": APP_IDENTIFIER,
        "aiidalab_app_version": __version__,
        "hamiltonian_model": model,
    })
    return node
