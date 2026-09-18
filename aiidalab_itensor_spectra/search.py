"""Compact search records for full spin-chain WorkChains."""

from dataclasses import dataclass

from aiida import orm

from .models import MODEL_REGISTRY

PROCESS_LABEL = "SpinChainWorkChain"


@dataclass(frozen=True)
class SearchRecord:
    uuid: str
    label: str
    model_identifier: str
    model_label: str
    length: int | None
    impurity_site: int | None
    state: str
    progress: str
    has_results: bool


def output_dict(node, label):
    try:
        value = getattr(node.outputs, label)
    except (AttributeError, KeyError):
        return None
    return value.get_dict() if isinstance(value, orm.Dict) else None


def latest_progress(node):
    candidates = []
    for item in [node, *node.called_descendants]:
        status = output_dict(item, "final_status") or output_dict(item, "segment_status")
        if status:
            candidates.append((int(status.get("progress_units_completed", 0)),
                               int(status.get("completed_tasks", 0)),
                               int(status.get("total_tasks", 0))))
    if not candidates:
        return None
    _, completed, total = max(candidates)
    return completed, total


def state_name(node):
    if node.is_finished_ok:
        return "Finished"
    if node.is_excepted:
        return "Excepted"
    if node.is_killed:
        return "Killed"
    if bool(node.base.attributes.get("paused", False)):
        return "Paused"
    return node.process_state.value.capitalize() if node.process_state else "Created"


def record_from_node(node):
    try:
        params = node.inputs.ground_state_parameters.get_dict()
    except (AttributeError, KeyError):
        params = {}
    identifier = str(params.get("model", "unknown"))
    model = MODEL_REGISTRY.get(identifier)
    found = latest_progress(node)
    progress = f"{found[0]}/{found[1]} tasks" if found and found[1] else "—"
    return SearchRecord(str(node.uuid), node.label or f"ITensor calculation {node.pk}",
                        identifier, model.label if model else identifier,
                        params.get("length"), params.get("impurity_site"), state_name(node),
                        progress, node.is_finished_ok and "spectrum" in node.outputs)


def query_records(limit=100):
    query = (orm.QueryBuilder()
             .append(orm.WorkChainNode,
                     filters={"attributes.process_label": PROCESS_LABEL}, project=["*"])
             .order_by({orm.WorkChainNode: {"ctime": "desc"}}).limit(limit))
    return [record_from_node(node) for node in query.all(flat=True)]
