"""Compact search records for single-sector and ensemble WorkChains."""

from dataclasses import dataclass

from aiida import orm
from aiida_itensor_spin.contracts import MODEL_IDENTIFIER

from .models import MODEL_REGISTRY

PROCESS_LABELS = ("SpinChainWorkChain", "SpinSectorEnsembleWorkChain")
RECOVERY_PROCESS_LABEL = "SpinSpectraWorkChain"


@dataclass(frozen=True)
class SearchRecord:
    uuid: str
    label: str
    model_identifier: str
    model_label: str
    length: int | None
    impurity_site: int | None
    sectors: tuple[int, ...]
    state: str
    progress: str
    has_results: bool


def output_dict(node, label):
    try:
        value = getattr(node.outputs, label)
    except (AttributeError, KeyError):
        return None
    return value.get_dict() if isinstance(value, orm.Dict) else None


def completed_recoveries_by_ground_state():
    """Return the latest successful standalone spectral recovery per GS node."""
    query = (
        orm.QueryBuilder()
        .append(
            orm.WorkChainNode,
            filters={"attributes.process_label": RECOVERY_PROCESS_LABEL},
            project=["*"],
        )
        .order_by({orm.WorkChainNode: {"ctime": "asc"}})
    )
    recoveries = {}
    for node in query.all(flat=True):
        if not node.is_finished_ok or "spectrum" not in node.outputs:
            continue
        try:
            ground_state = node.inputs.ground_state
        except (AttributeError, KeyError):
            continue
        recoveries[str(ground_state.uuid)] = node
    return recoveries


def recovery_for_node(node, recoveries=None):
    """Resolve a successful standalone continuation without changing provenance."""
    if node.process_label != "SpinChainWorkChain" or "spectrum" in node.outputs:
        return None
    try:
        ground_state = node.outputs.ground_state
    except (AttributeError, KeyError):
        return None
    if recoveries is None:
        recoveries = completed_recoveries_by_ground_state()
    return recoveries.get(str(ground_state.uuid))


def latest_progress(node, recovery=None):
    if node.process_label == "SpinSectorEnsembleWorkChain":
        requested = node.inputs.requested_sectors.get_list()
        summary = output_dict(node, "sector_summary")
        if summary:
            results = summary.get("results", [])
            scanned = sum(
                item.get("scan_state") == "complete" or item.get("state") == "complete"
                for item in results
            )
            selected = summary.get("selected_spectral_sectors")
            if selected is not None:
                spectra = sum(item.get("spectrum_state") == "complete" for item in results)
                return f"{scanned}/{len(requested)} scans - {spectra}/{len(selected)} spectra"
            return f"{scanned}/{len(requested)} sectors"

        try:
            scanned = len(node.outputs.sector_scan_metadata)
        except (AttributeError, KeyError):
            scanned = 0
        selection = output_dict(node, "spectral_sector_plan")
        if selection and selection.get("state") == "selected":
            selected = selection.get("selected_sectors", [])
            completed = sum(
                descendant.process_label == "SpinChainWorkChain"
                and descendant.is_finished_ok
                for descendant in node.called_descendants
            )
            return f"{scanned}/{len(requested)} scans - {completed}/{len(selected)} spectra"
        return f"{scanned}/{len(requested)} scans"

    target = recovery or node
    candidates = []
    for item in [target, *target.called_descendants]:
        status = output_dict(item, "final_status") or output_dict(item, "segment_status")
        if status:
            candidates.append(
                (
                    int(status.get("progress_units_completed", 0)),
                    int(status.get("completed_tasks", 0)),
                    int(status.get("total_tasks", 0)),
                )
            )
    if not candidates:
        return "—"
    _, completed, total = max(candidates)
    return f"{completed}/{total} tasks" if total else "—"


def state_name(node):
    if node.is_finished_ok:
        return "Finished"
    if node.is_excepted:
        return "Excepted"
    if node.is_killed:
        return "Killed"
    if bool(node.base.attributes.get("paused", False)):
        return "Paused"
    if node.process_state and node.process_state.value == "finished":
        return "Failed"
    return node.process_state.value.capitalize() if node.process_state else "Created"


def record_from_node(node, recoveries=None):
    try:
        params = node.inputs.ground_state_parameters.get_dict()
    except (AttributeError, KeyError):
        params = {}
    legacy_model = MODEL_IDENTIFIER if "impurity_site" in params else "unknown"
    identifier = str(params.get("model", legacy_model))
    model = MODEL_REGISTRY.get(identifier)
    recovery = recovery_for_node(node, recoveries)
    if node.process_label == "SpinSectorEnsembleWorkChain":
        sectors = tuple(node.inputs.requested_sectors.get_list())
        has_results = (
            node.is_finished_ok
            and "sector_spectra" in node.outputs
            and bool(node.outputs.sector_spectra)
        )
    else:
        sector = params.get("target_twice_sz")
        sectors = () if sector is None else (int(sector),)
        has_results = (
            node.is_finished_ok and "spectrum" in node.outputs
        ) or recovery is not None
    length = params.get("length")
    if length is None and isinstance(params.get("site_spins"), list):
        length = len(params["site_spins"])
    return SearchRecord(
        str(node.uuid),
        node.label or f"ITensor calculation {node.pk}",
        identifier,
        model.label if model else identifier,
        length,
        params.get("impurity_site"),
        sectors,
        "Recovered" if recovery is not None else state_name(node),
        latest_progress(node, recovery),
        has_results,
    )


def query_records(limit=100):
    recoveries = completed_recoveries_by_ground_state()
    query = (
        orm.QueryBuilder()
        .append(
            orm.WorkChainNode,
            filters={"attributes.process_label": {"in": list(PROCESS_LABELS)}},
            project=["*"],
        )
        .order_by({orm.WorkChainNode: {"ctime": "desc"}})
        .limit(limit)
    )
    return [record_from_node(node, recoveries) for node in query.all(flat=True)]
