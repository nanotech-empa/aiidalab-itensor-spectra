"""Notebook widgets for submission, search, and scientific results."""

import html
import os
from base64 import b64encode

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
from aiida import load_profile, orm
from aiida_itensor_spin.contracts import MIXED_MODEL_IDENTIFIER
from IPython.display import HTML, clear_output, display

from .graph_schema import GRAPH_MODEL_IDENTIFIER
from .models import (
    MODEL_REGISTRY,
    allowed_twice_sz_sectors,
    collect_parameters,
    supports_graph_submission,
)
from .notebook_layout import FULL_PAGE_STYLE
from .process import (
    build_restart_workchain,
    build_workchain,
    find_code_pairs,
    restart_source_nodes,
    submit_restart_workchain,
    submit_workchain,
)
from .results import (
    parse_ground_state_summary,
    parse_spectrum,
    parse_task_timings,
    read_singlefile_data,
)
from .search import query_records, recovery_for_node
from .viewer_details import input_summary_html, task_details_html

STYLE = FULL_PAGE_STYLE + """
<style>
.its-hero{background:linear-gradient(135deg,#163451,#177d96);color:white;border-radius:12px;
 padding:21px 25px;margin:2px 0 15px;box-shadow:0 7px 22px #17324d22}
.its-hero h2{margin:0 0 5px;font-size:25px}.its-hero p{margin:0;color:#e5f4f7}
.its-note{background:#edf8fa;border-left:4px solid #1688a5;padding:9px 12px;
 border-radius:4px;color:#294d5b;font-size:13px}.its-help{color:#5f7382;font-size:12px;
 line-height:1.4;margin:2px 0 8px 4px}.its-ok{color:#087f5b;font-weight:650}
.its-error{color:#b42318;font-weight:650}.its-warn{color:#b26a00;font-weight:650}
.its-table{border-collapse:collapse;width:100%;font-size:13px}.its-table th,.its-table td{
 padding:8px 9px;border-bottom:1px solid #e5edf2;text-align:left}.its-table th{
 background:#f4f8fa;color:#334e68}.its-table code{font-size:11px}
.its-metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;
 margin:9px 0}.its-metric{background:#f2f7f9;border-radius:8px;padding:10px 12px}
.its-metric b{display:block;color:#607483;font-size:11px;text-transform:uppercase}
.its-metric span{display:block;color:#17324d;font-size:17px;margin-top:3px}
</style>
"""


def format_twice_sz(twice_sz):
    if twice_sz == 0:
        return "0"
    if twice_sz % 2 == 0:
        return f"{twice_sz // 2:+d}"
    return f"{twice_sz:+d}/2"


def hero(title, text):
    return ipw.HTML(
        STYLE + f"<div class='its-hero'><h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(text)}</p></div>"
    )


def parameter_widget(item):
    label = item.label + (f" ({item.unit})" if item.unit else "")
    style, layout = {"description_width": "175px"}, ipw.Layout(width="620px")
    if item.kind == "graph":
        from .graph_editor import SpinGraphEditor
        return SpinGraphEditor(value=item.default)
    if item.kind == "float_list":
        value = ", ".join(f"{number:g}" for number in item.default)
        return ipw.Text(value=value, description=label, style=style, layout=layout)
    if item.kind == "int":
        return ipw.BoundedIntText(
            value=int(item.default),
            min=int(item.minimum or 0),
            max=int(item.maximum or 2**31 - 1),
            step=int(item.step or 1),
            description=label,
            style=style,
            layout=layout,
        )
    if item.kind == "bool":
        return ipw.Checkbox(
            value=bool(item.default), description=label, indent=False, layout=layout
        )
    if item.kind == "choice":
        return ipw.Dropdown(
            value=item.default, options=item.choices, description=label, style=style, layout=layout
        )
    return ipw.FloatText(value=float(item.default), description=label, style=style, layout=layout)


class _SubmissionForm(ipw.VBox):
    """Remember the last accepted request in this form and kernel."""

    def _submission_row(self):
        self._last_submission = None
        self.submitted_process_uuid = None
        self.repeat_button = ipw.Button(
            description="Allow identical submission", layout=ipw.Layout(display="none", width="auto")
        )
        self.repeat_button.on_click(self._allow_repeat)
        return ipw.HBox([self.submit_button, self.repeat_button, self.status])

    def _allow_repeat(self, _):
        self._last_submission = None
        self.repeat_button.layout.display = "none"
        self.status.value = "Ready. Click the submit button to start another run."

    def _already_submitted(self, request):
        if self._last_submission is None or self._last_submission[0] != request:
            return False
        self.submitted_process_uuid = self._last_submission[1]
        self.status.value = (
            f"Already submitted (UUID {self.submitted_process_uuid}). "
            "Change the request or allow an identical submission."
        )
        self.repeat_button.layout.display = ""
        return True

    def _remember_submission(self, request, node):
        self.submitted_process_uuid = str(node.uuid)
        self._last_submission = (request, self.submitted_process_uuid)
        self.repeat_button.layout.display = "none"


class SubmissionWidget(_SubmissionForm):
    """Model-aware form submitting only the official full WorkChain."""

    def __init__(self):
        load_profile()
        self.pairs, self.inputs, self.help_widgets = {}, {}, []
        self._model_drafts = {}
        self.model = ipw.Dropdown(
            options=[(model.label, key) for key, model in MODEL_REGISTRY.items()
                     if key != GRAPH_MODEL_IDENTIFIER or supports_graph_submission()],
            description="Hamiltonian",
            style={"description_width": "110px"},
            layout=ipw.Layout(width="700px"),
        )
        self.model.observe(self._model_changed, names="value")
        self.model_help = ipw.HTML()
        self.center = ipw.Checkbox(
            value=True,
            description="Keep impurity at the middle site",
            indent=False,
        )
        self.center.observe(self._center_changed, names="value")
        self.sectors = ipw.SelectMultiple(
            description="Sectors",
            rows=6,
            style={"description_width": "110px"},
            layout=ipw.Layout(width="520px"),
        )
        self.nonnegative_sectors = ipw.Button(description="Nonnegative sectors")
        self.all_sectors = ipw.Button(description="All sectors")
        self.nonnegative_sectors.on_click(self._select_nonnegative_sectors)
        self.all_sectors.on_click(self._select_all_sectors)
        self.sector_help = ipw.HTML()
        self.sector_box = ipw.VBox(
            [
                self.sectors,
                ipw.HBox([self.nonnegative_sectors, self.all_sectors]),
                self.sector_help,
            ]
        )
        self.basic = ipw.VBox()
        self.advanced = ipw.VBox()
        self.show_help = ipw.Checkbox(
            value=False, description="Show explanations for advanced parameters", indent=False
        )
        self.show_help.observe(self._toggle_help, names="value")

        self.code_pair = ipw.Dropdown(
            description="Execution target",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="700px"),
        )
        self.label = ipw.Text(
            value="ITensor spin spectrum",
            description="Label",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="700px"),
        )
        self.description = ipw.Textarea(
            value="Submitted with the AiiDAlab ITensor spin-spectra app.",
            description="Description",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="700px", height="72px"),
        )
        cpu_count = max(1, len(os.sched_getaffinity(0)))
        self.gs_threads = ipw.BoundedIntText(
            value=min(8, cpu_count), min=1, max=288, description="GS threads"
        )
        self.max_nodes = ipw.BoundedIntText(
            value=1, min=1, max=1000, description="Nodes/sector"
        )
        self.max_total_nodes = ipw.BoundedIntText(
            value=1, min=1, max=1000, description="Total nodes"
        )
        self.max_concurrent_sectors = ipw.BoundedIntText(
            value=1, min=1, max=1000, description="Parallel sectors"
        )
        self.max_processes = ipw.BoundedIntText(
            value=min(4, cpu_count), min=1, max=288, description="Procs/node"
        )
        self.max_threads = ipw.BoundedIntText(
            value=min(2, cpu_count), min=1, max=288, description="Threads/proc"
        )
        self.wallclock = ipw.BoundedFloatText(
            value=3.0, min=0.05, max=24.0, step=0.25, description="Walltime (h)"
        )
        self.stop_early = ipw.BoundedFloatText(
            value=0.5, min=0.01, max=12.0, step=0.25, description="Stop early (h)"
        )
        self.partition = ipw.Text(value="local", description="Partition")
        self.max_segments = ipw.BoundedIntText(
            value=6, min=1, max=100, description="Max segments"
        )
        self.max_node_hours = ipw.BoundedFloatText(
            value=24.0, min=0.05, max=100000.0, description="Node-hours cap"
        )
        self.checkpoint_every = ipw.BoundedIntText(
            value=10, min=1, max=10000, description="Checkpoint every"
        )
        self.max_stalled = ipw.BoundedIntText(
            value=1, min=1, max=20, description="Stall limit"
        )
        self.max_failed = ipw.BoundedIntText(value=1, min=0, max=20, description="Failure limit")

        execution_fields = (
            self.gs_threads,
            self.wallclock,
            self.stop_early,
            self.max_nodes,
            self.max_processes,
            self.max_threads,
            self.max_total_nodes,
            self.max_concurrent_sectors,
            self.max_node_hours,
            self.partition,
            self.max_segments,
            self.checkpoint_every,
            self.max_stalled,
            self.max_failed,
        )
        for field in execution_fields:
            field.style.description_width = "120px"
            field.layout = ipw.Layout(width="32%", min_width="285px")

        execution_row_layout = ipw.Layout(
            width="100%",
            display="flex",
            flex_flow="row wrap",
            justify_content="space-between",
        )

        def execution_row(*fields):
            return ipw.HBox(fields, layout=execution_row_layout)

        execution = ipw.VBox(
            [
                ipw.HTML(
                    "<div class='its-note'>These are ceilings. After the ground state, "
                    "the WorkChain selects the actual spectral layout.</div>"
                ),
                self.code_pair,
                self.label,
                self.description,
                execution_row(self.gs_threads, self.wallclock, self.stop_early),
                execution_row(self.max_nodes, self.max_processes, self.max_threads),
                execution_row(
                    self.max_total_nodes,
                    self.max_concurrent_sectors,
                    self.max_node_hours,
                ),
                execution_row(self.partition, self.max_segments, self.checkpoint_every),
                execution_row(self.max_stalled, self.max_failed),
                ipw.HTML(
                    "<div class='its-help'><b>Abbreviations:</b> GS = ground state; "
                    "procs = spectral worker processes. <b>Stop early</b> is the safety "
                    "margin reserved before Slurm walltime for the slowest iteration, "
                    "checkpoint publication and final accounting. Node-hours cap and segment "
                    "limits bound automatic continuation; the WorkChain may use less.</div>"
                ),
            ]
        )
        self.tabs = ipw.Tab(children=[self.basic, self.advanced, execution])
        for index, title in enumerate(("Physics", "Advanced", "Execution")):
            self.tabs.set_title(index, title)

        self.submit_button = ipw.Button(
            description="Submit simulation", icon="paper-plane", button_style="primary"
        )
        self.submit_button.on_click(self._submit)
        self.status = ipw.HTML()
        self.submitted_process_uuid = None
        self._model_changed()
        self.refresh_codes()
        super().__init__(
            [
                hero(
                    "New ITensor spin simulation",
                    "Configure a Hamiltonian and submit the complete restartable AiiDA WorkChain.",
                ),
                self.model,
                self.model_help,
                self.tabs,
                self._submission_row(),
            ]
        )
        self.add_class("itensor-spectra-page")

    def _model_changed(self, change=None):
        if change is not None:
            self._model_drafts[change["old"]] = (
                {key: widget.value for key, widget in self.inputs.items()},
                self.sectors.value,
            )
        model = MODEL_REGISTRY[self.model.value]
        values, sectors = self._model_drafts.get(self.model.value, ({}, None))
        basic_rows = [self.center] if self.model.value not in {MIXED_MODEL_IDENTIFIER, GRAPH_MODEL_IDENTIFIER} else []
        advanced_rows = []
        self.inputs, self.help_widgets = {}, []
        for item in model.basic:
            widget = parameter_widget(item)
            if item.key in values:
                widget.value = values[item.key]
            self.inputs[item.key] = widget
            basic_rows.append(
                ipw.VBox(
                    [
                        widget,
                        ipw.HTML(f'<div class="its-help">{html.escape(item.help)}</div>'),
                    ]
                )
            )
        for item in model.advanced:
            widget = parameter_widget(item)
            if item.key in values:
                widget.value = values[item.key]
            self.inputs[item.key] = widget
            help_widget = ipw.HTML(
                f'<div class="its-help">{html.escape(item.help)}</div>',
                layout=ipw.Layout(display="none"),
            )
            self.help_widgets.append(help_widget)
            advanced_rows.append(ipw.VBox([widget, help_widget]))
        basic_rows.append(self.sector_box)
        self.basic.children = tuple(basic_rows)
        self.advanced.children = (self.show_help, *advanced_rows)
        self.model_help.value = (
            f'<div class="its-note"><b>{html.escape(model.label)}</b><br>'
            f"{html.escape(model.description)}</div>"
        )
        if self.model.value == GRAPH_MODEL_IDENTIFIER:
            self.inputs["spin_graph"].observe(self._chain_changed, names="value")
        elif self.model.value == MIXED_MODEL_IDENTIFIER:
            self.inputs["site_spins"].observe(self._chain_changed, names="value")
        else:
            self.inputs["length"].observe(self._length_changed, names="value")
        self._apply_center()
        self.sectors.value = ()
        self._update_sector_choices()
        if sectors is not None:
            self.sectors.value = sectors
        if hasattr(self, "submit_button"):
            self.refresh_codes()

    def _toggle_help(self, change):
        for widget in self.help_widgets:
            widget.layout.display = "" if change["new"] else "none"

    def _center_changed(self, _):
        self._apply_center()

    def _length_changed(self, _):
        self._apply_center()

    def _chain_changed(self, _):
        self._update_sector_choices()

    def _apply_center(self):
        if "length" not in self.inputs or "impurity_site" not in self.inputs:
            return
        length, impurity = self.inputs["length"], self.inputs["impurity_site"]
        impurity.max = length.value
        impurity.disabled = self.center.value
        if self.center.value:
            impurity.value = (length.value + 1) // 2
        else:
            impurity.value = min(impurity.value, length.value)

    @staticmethod
    def _sector_label(twice_sz):
        if twice_sz == 0:
            value = "0"
        elif twice_sz % 2 == 0:
            value = f"{twice_sz // 2:+d}"
        else:
            value = f"{twice_sz:+d}/2"
        return f"Sz = {value}   (2Sz = {twice_sz:+d})"

    def _update_sector_choices(self):
        if self.model.value not in {MIXED_MODEL_IDENTIFIER, GRAPH_MODEL_IDENTIFIER}:
            self.sectors.options = [(self._sector_label(1) + " — fixed by model", 1)]
            self.sectors.value = (1,)
            self.sectors.disabled = True
            self.nonnegative_sectors.disabled = True
            self.all_sectors.disabled = True
            self.sector_help.value = (
                '<div class="its-help">The original impurity adapter prepares '
                "Sz=+1/2; transverse spectral channels access adjacent sectors.</div>"
            )
            return

        try:
            spins = (self.inputs["spin_graph"].value.get("site_spins", [])
                     if self.model.value == GRAPH_MODEL_IDENTIFIER else self.inputs["site_spins"].value)
            allowed = allowed_twice_sz_sectors(spins)
        except ValueError as exception:
            self.sectors.options = []
            self.sectors.value = ()
            self.sectors.disabled = True
            self.nonnegative_sectors.disabled = True
            self.all_sectors.disabled = True
            self.sector_help.value = f'<div class="its-error">{html.escape(str(exception))}</div>'
            return

        previous = tuple(value for value in self.sectors.value if value in allowed)
        default = min((value for value in allowed if value >= 0), key=abs)
        self.sectors.options = [(self._sector_label(value), value) for value in allowed]
        self.sectors.value = previous or (default,)
        self.sectors.disabled = False
        self.nonnegative_sectors.disabled = False
        self.all_sectors.disabled = False
        self.sector_help.value = (
            '<div class="its-help">Every selected sector receives a lightweight DMRG '
            "energy scan. Full Chebyshev spectra are then run automatically only for "
            "sectors within max(k<sub>B</sub>T/5, the energy precision) of the global minimum. "
            "For this zero-field isotropic model, positive and negative sectors are "
            "spin-inversion partners; the nonnegative shortcut avoids redundant scans.</div>"
        )

    def _select_nonnegative_sectors(self, _):
        allowed = [value for _label, value in self.sectors.options]
        self.sectors.value = tuple(value for value in allowed if value >= 0)

    def _select_all_sectors(self, _):
        self.sectors.value = tuple(value for _label, value in self.sectors.options)

    def refresh_codes(self):
        found = find_code_pairs()
        if self.model.value == GRAPH_MODEL_IDENTIFIER:
            found = ([pair for pair in found if orm.load_code(pair.ground_state_uuid).base.extras.get("supports_spin_graph", False)]
                     if supports_graph_submission() else [])
        self.pairs = {pair.key: pair for pair in found}
        self.code_pair.options = [(pair.display_label, pair.key) for pair in found]
        if found:
            self.code_pair.value = found[0].key
        self.submit_button.disabled = not found
        if not found:
            self.status.value = "<span class='its-error'>No compatible Code pair found.</span>"

    def execution_values(self):
        wallclock = max(60, round(self.wallclock.value * 3600))
        stop_early_seconds = max(1, round(self.stop_early.value * 3600))
        if stop_early_seconds >= wallclock:
            raise ValueError("Stop-early margin must be smaller than walltime")
        return {
            "ground_state_threads": self.gs_threads.value,
            "max_nodes": self.max_nodes.value,
            "max_total_nodes": self.max_total_nodes.value,
            "max_concurrent_sectors": self.max_concurrent_sectors.value,
            "max_processes_per_node": self.max_processes.value,
            "max_threads_per_process": self.max_threads.value,
            "wallclock_seconds": wallclock,
            "internal_stop_seconds": wallclock - stop_early_seconds,
            "partition": self.partition.value.strip() or "local",
            "max_segments": self.max_segments.value,
            "max_node_hours": self.max_node_hours.value,
            "checkpoint_every": self.checkpoint_every.value,
            "max_stalled_segments": self.max_stalled.value,
            "max_failed_segments": self.max_failed.value,
        }

    def _submit(self, _):
        if self.submit_button.disabled:
            return
        self.submit_button.disabled = True
        self.submitted_process_uuid = None
        self.status.value = "<span class='its-warn'>Validating…</span>"
        try:
            parameters = collect_parameters(
                self.model.value, {key: widget.value for key, widget in self.inputs.items()}
            )
            requested_sectors = (
                list(self.sectors.value) if self.model.value in {MIXED_MODEL_IDENTIFIER, GRAPH_MODEL_IDENTIFIER} else None
            )
            if requested_sectors == []:
                raise ValueError("Select at least one total-Sz sector")
            request = dict(
                code_pair=self.pairs[self.code_pair.value],
                label=self.label.value,
                description=self.description.value,
                parameters=parameters,
                execution=self.execution_values(),
                requested_sectors=requested_sectors,
            )
            if self._already_submitted(request):
                return
            builder = build_workchain(**request)
            node = submit_workchain(builder, self.model.value)
        except Exception as exc:  # noqa: BLE001 -- notebook boundary shows backend errors
            self.status.value = f"<span class='its-error'>{html.escape(str(exc))}</span>"
        else:
            self._remember_submission(request, node)
            self.status.value = (
                f"<span class='its-ok'>Submitted {html.escape(node.label)} "
                f"(UUID {str(node.uuid)[:8]}…). "
                "<a href='./search.ipynb' target='_blank'>Open search</a></span>"
            )
        finally:
            self.submit_button.disabled = False


class SearchWidget(ipw.VBox):
    """Compact search without machine or timestamp columns."""

    def __init__(self):
        load_profile()
        self.label_filter = ipw.Text(description="Label contains")
        self.model_filter = ipw.Dropdown(
            description="Model",
            options=[("All", "")] + [(model.label, key) for key, model in MODEL_REGISTRY.items()],
        )
        self.length_filter = ipw.BoundedIntText(value=0, min=0, max=1001, description="L (0 = all)")
        self.state_filter = ipw.Dropdown(
            description="Status",
            options=[
                "All",
                "Running",
                "Continuing",
                "Finished",
                "Recovered",
                "Failed",
                "Paused",
                "Excepted",
                "Killed",
            ],
        )
        self.button = ipw.Button(description="Search", icon="search", button_style="info")
        self.button.on_click(self.refresh)
        self.output = ipw.HTML()
        super().__init__(
            [
                hero(
                    "Search spin calculations",
                    "Open the scientific viewer for any completed ITensor spectrum.",
                ),
                ipw.HBox([self.label_filter, self.model_filter]),
                ipw.HBox([self.length_filter, self.state_filter, self.button]),
                self.output,
            ]
        )
        self.add_class("itensor-spectra-page")
        self.refresh()

    def refresh(self, _=None):
        rows, needle = [], self.label_filter.value.strip().lower()
        for record in query_records():
            if needle and needle not in record.label.lower():
                continue
            if self.model_filter.value and record.model_identifier != self.model_filter.value:
                continue
            if self.length_filter.value and record.length != self.length_filter.value:
                continue
            if self.state_filter.value != "All" and record.state != self.state_filter.value:
                continue
            css = (
                "its-ok"
                if record.state in {"Finished", "Recovered"}
                else "its-error"
                if record.state in {"Failed", "Excepted", "Killed"}
                else "its-warn"
            )
            if record.has_results:
                action = (
                    f"<a href='./view.ipynb?uuid={record.uuid}' target='_blank'>Open results</a>"
                )
            elif record.control_pk is not None:
                action = (
                    f"<code>verdi process report {record.control_pk}</code><br>"
                    f"<code>verdi process play {record.control_pk}</code>"
                )
            elif record.can_restart:
                action = (
                    f"<a href='./restart.ipynb?uuid={record.uuid}' target='_blank'>"
                    "Continue</a>"
                )
            else:
                action = "—"
            sectors = ", ".join(format_twice_sz(value) for value in record.sectors) or "—"
            rows.append(
                f"<tr><td>{html.escape(record.label)}</td>"
                f"<td>{html.escape(record.model_label)}</td>"
                f"<td>{record.length if record.length is not None else '—'}</td>"
                f"<td>{record.impurity_site if record.impurity_site is not None else '—'}</td>"
                f"<td>{html.escape(sectors)}</td>"
                f"<td><span class='{css}'>{record.state}</span></td>"
                f"<td>{record.progress}</td>"
                f"<td><code title='{record.uuid}'>{record.uuid[:8]}…</code></td>"
                f"<td>{action}</td></tr>"
            )
        if not rows:
            self.output.value = "<div class='its-note'>No matching calculations.</div>"
            return
        self.output.value = (
            "<table class='its-table'><thead><tr><th>Label</th><th>Model</th><th>L</th>"
            "<th>Impurity</th><th>Sz sectors</th><th>Status</th><th>Progress</th>"
            "<th>UUID</th><th></th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )


class RestartWidget(_SubmissionForm):
    """Continue preserved spectral checkpoints through an official WorkChain."""

    def __init__(self, uuid=None):
        load_profile()
        self.pairs = {}
        available = [record for record in query_records() if record.can_restart]
        self.source = ipw.Dropdown(
            description="Calculation",
            options=[(f"{item.label} · {item.uuid[:8]}…", item.uuid) for item in available],
            style={"description_width": "125px"},
            layout=ipw.Layout(width="780px"),
        )
        known = {value for _label, value in self.source.options}
        if uuid in known:
            self.source.value = uuid
        self.source.observe(self._source_changed, names="value")
        self.source_info = ipw.HTML()
        self.code_pair = ipw.Dropdown(
            description="Execution target",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="780px"),
        )
        self.label = ipw.Text(
            description="Label",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="780px"),
        )
        self.description = ipw.Textarea(
            value=(
                "Inventory preserved checkpoints and continue only unfinished spectral tasks."
            ),
            description="Description",
            style={"description_width": "125px"},
            layout=ipw.Layout(width="780px", height="72px"),
        )
        self.wallclock = ipw.BoundedFloatText(
            value=14.0, min=0.1, max=24.0, step=0.5, description="Walltime (h)"
        )
        self.stop_early = ipw.BoundedFloatText(
            value=2.0, min=0.01, max=12.0, step=0.25, description="Stop early (h)"
        )
        self.max_nodes = ipw.BoundedIntText(
            value=80, min=1, max=1000, description="Max nodes"
        )
        self.max_processes = ipw.BoundedIntText(
            value=12, min=1, max=288, description="Max procs/node"
        )
        self.max_threads = ipw.BoundedIntText(
            value=4, min=1, max=288, description="Max threads/proc"
        )
        self.partition = ipw.Text(value="normal", description="Partition")
        self.max_segments = ipw.BoundedIntText(
            value=24, min=1, max=100, description="Max segments"
        )
        self.max_node_hours = ipw.BoundedFloatText(
            value=10000.0, min=0.05, max=100000.0, description="Node-hours cap"
        )
        self.max_stalled = ipw.BoundedIntText(
            value=2, min=1, max=20, description="Stall limit"
        )
        self.max_failed = ipw.BoundedIntText(
            value=2, min=0, max=20, description="Failure limit"
        )
        self.max_bond_dimension = ipw.BoundedIntText(
            value=0, min=0, max=1000000, description="Max bond dim."
        )
        fields = (
            self.wallclock,
            self.stop_early,
            self.max_nodes,
            self.max_processes,
            self.max_threads,
            self.partition,
            self.max_segments,
            self.max_node_hours,
            self.max_stalled,
            self.max_failed,
            self.max_bond_dimension,
        )
        for field in fields:
            field.style.description_width = "125px"
            field.layout = ipw.Layout(width="32%", min_width="285px")
        row_layout = ipw.Layout(
            width="100%", display="flex", flex_flow="row wrap", justify_content="space-between"
        )

        def row(*children):
            return ipw.HBox(children, layout=row_layout)

        self.submit_button = ipw.Button(
            description="Inventory and continue", icon="play", button_style="primary"
        )
        self.submit_button.on_click(self._submit)
        self.status = ipw.HTML()
        controls = ipw.VBox(
            [
                ipw.HTML(
                    "<div class='its-note'>The WorkChain first inventories the immutable "
                    "RemoteData using a one-node CalcJob. It then recomputes the resource "
                    "plan from actual checkpoints and runs only unfinished tasks.</div>"
                ),
                self.code_pair,
                self.label,
                self.description,
                row(self.wallclock, self.stop_early, self.max_node_hours),
                row(self.max_nodes, self.max_processes, self.max_threads),
                row(self.partition, self.max_segments, self.max_bond_dimension),
                row(self.max_stalled, self.max_failed),
                ipw.HTML(
                    "<div class='its-help'><b>Stop early</b> reserves time before Slurm "
                    "walltime for a slow iteration, checkpoint publication, and final "
                    "accounting. <b>Node-hours cap</b> is the WorkChain safety ceiling, "
                    "not a resource request. If a spectral segment runs out of memory, "
                    "the WorkChain records a lower processes-per-node plan and pauses before "
                    "submitting it. Inspect the paused child with <code>verdi process report "
                    "PK</code>, approve it with <code>verdi process play PK</code>, or abort it "
                    "with <code>verdi process kill PK</code>.</div>"
                ),
                ipw.HTML(
                    "<div class='its-help'><b>Max bond dim.</b>: spectral MPS cap; 0 means "
                    "unlimited. Choose a bond-cap-enabled target for a positive limit. "
                    "A new limit applies to unfinished recurrence work only; earlier moments "
                    "and completed tasks retain their recorded policy. Discarded weights "
                    "and cutoff violations are reported, not hidden.</div>"
                ),
            ]
        )
        super().__init__(
            [
                hero(
                    "Continue an interrupted spectrum",
                    "Reuse the ground state and preserved task checkpoints with full AiiDA provenance.",
                ),
                self.source,
                self.source_info,
                controls,
                self._submission_row(),
            ]
        )
        self.add_class("itensor-spectra-page")
        self._source_changed()

    def _source_changed(self, _=None):
        self.pairs = {}
        if not self.source.value:
            self.source_info.value = (
                "<div class='its-note'>No restartable calculation was found.</div>"
            )
            self.code_pair.options = []
            self.submit_button.disabled = True
            return
        try:
            node = orm.load_node(self.source.value)
            source = restart_source_nodes(node)
            computer_uuid = str(source["restart_folder"].computer.uuid)
            found = [
                pair
                for pair in find_code_pairs()
                if str(orm.load_code(pair.spectral_uuid).computer.uuid) == computer_uuid
            ]
            metadata = source["ground_state_metadata"].get_dict()
            self.max_bond_dimension.value = source["spectral_parameters"].get_dict().get("max_bond_dimension", 0)
        except Exception as exc:  # noqa: BLE001 -- notebook boundary
            self.source_info.value = f"<div class='its-error'>{html.escape(str(exc))}</div>"
            self.code_pair.options = []
            self.submit_button.disabled = True
            return
        self.pairs = {pair.key: pair for pair in found}
        self.code_pair.options = [(pair.display_label, pair.key) for pair in found]
        if found:
            self.code_pair.value = found[-1].key
        self.submit_button.disabled = not found
        self.label.value = f"Continuation — {node.label or node.pk}"
        self.partition.value = "local" if source["restart_folder"].computer.label == "localhost" else "normal"
        total = metadata.get("total_tasks", "?")
        self.source_info.value = (
            "<div class='its-note'>Preserved state on <b>"
            f"{html.escape(source['restart_folder'].computer.label)}</b>; "
            f"L={metadata.get('length', '?')}, {total} spectral tasks. "
            "The exact completed count will be measured by the inventory CalcJob.</div>"
        )
        if not found:
            self.status.value = (
                "<span class='its-error'>No compatible Code pair exists on this computer.</span>"
            )

    def execution_values(self):
        wallclock = max(60, round(self.wallclock.value * 3600))
        stop_early = max(1, round(self.stop_early.value * 3600))
        if stop_early >= wallclock:
            raise ValueError("Stop-early margin must be smaller than walltime")
        return {
            "max_nodes": self.max_nodes.value,
            "max_processes_per_node": self.max_processes.value,
            "max_threads_per_process": self.max_threads.value,
            "wallclock_seconds": wallclock,
            "internal_stop_seconds": wallclock - stop_early,
            "partition": self.partition.value.strip() or "normal",
            "max_bond_dimension": self.max_bond_dimension.value,
            "max_segments": self.max_segments.value,
            "max_node_hours": self.max_node_hours.value,
            "max_stalled_segments": self.max_stalled.value,
            "max_failed_segments": self.max_failed.value,
        }

    def _submit(self, _):
        if self.submit_button.disabled:
            return
        self.submit_button.disabled = True
        self.status.value = "<span class='its-warn'>Validating…</span>"
        try:
            options = dict(
                code_pair=self.pairs[self.code_pair.value],
                label=self.label.value,
                description=self.description.value,
                execution=self.execution_values(),
            )
            request = {"source_uuid": self.source.value, **options}
            if self._already_submitted(request):
                return
            source_node = orm.load_node(self.source.value)
            builder = build_restart_workchain(source_node=source_node, **options)
            node = submit_restart_workchain(builder, source_node)
        except Exception as exc:  # noqa: BLE001 -- notebook boundary
            self.status.value = f"<span class='its-error'>{html.escape(str(exc))}</span>"
        else:
            self._remember_submission(request, node)
            self.status.value = (
                f"<span class='its-ok'>Submitted continuation {str(node.uuid)[:8]}…. "
                "The one-node inventory runs first; its report records the fresh resource "
                "decision. <a href='./search.ipynb' target='_blank'>Open search</a></span>"
            )
        finally:
            self.submit_button.disabled = not bool(self.pairs)


class ResultsViewer(ipw.VBox):
    """Scientific result viewer supporting single-sector and ensemble outputs."""

    def __init__(self, uuid=None):
        load_profile()
        self.node_uuid, self.result_node_uuid = None, None
        self.spectra, self.timings = {}, []
        self.output_uuids = {}
        self.ensemble_summary = None
        self.recovery_note = ""
        completed = [record for record in query_records() if record.has_results]
        self.calculation = ipw.Dropdown(
            description="Calculation",
            options=[(f"{item.label} · {item.uuid[:8]}…", item.uuid) for item in completed],
            layout=ipw.Layout(width="720px"),
        )
        available = {value for _, value in self.calculation.options}
        if uuid in available:
            self.calculation.value = uuid
        self.load_button = ipw.Button(
            description="Load results", icon="bar-chart", button_style="info"
        )
        self.load_button.on_click(self.load)
        self.summary = ipw.HTML()
        self.input_summary = ipw.HTML()
        self.graph_view = ipw.VBox()
        self.sector = ipw.Dropdown(description="Sz sector")
        self.sector.observe(self._sector_changed, names="value")
        self.state = ipw.Dropdown(description="GS state")
        self.kind = ipw.ToggleButtons(
            options=[
                ("Heatmap", "heatmap"),
                ("Selected sites", "lines"),
                ("Task diagnostics", "timings"),
            ]
        )
        self.sites = ipw.SelectMultiple(description="Sites", rows=5)
        for widget in (self.state, self.kind, self.sites):
            widget.observe(self.plot, names="value")
        self.plot_output = ipw.Output()
        self.task_details = ipw.HTML(layout=ipw.Layout(display="none"))
        self.download_button = ipw.Button(description="Prepare downloads", icon="download")
        self.download_button.on_click(self.downloads)
        self.download_output = ipw.Output()
        self.diagnostics = ipw.HTML()
        self.diagnostics_box = ipw.Accordion(children=[self.diagnostics], selected_index=None)
        self.diagnostics_box.set_title(0, "Diagnostics")
        from .openbis import OpenbisExportPanel

        self.openbis_export = OpenbisExportPanel(
            lambda: self.result_node_uuid if self.output_uuids else None
        )
        self.openbis_export.prepare.disabled = self.download_button.disabled = True
        super().__init__(
            [
                hero(
                    "ITensor spin-spectrum results",
                    "Ground-state energies, spectra, inputs, and per-task timing/bond diagnostics.",
                ),
                ipw.HBox([self.calculation, self.load_button]),
                self.summary,
                self.input_summary,
                self.graph_view,
                ipw.HBox([self.sector, self.state, self.kind, self.sites]),
                self.plot_output,
                self.task_details,
                ipw.HBox([self.download_button, self.download_output]),
                self.diagnostics_box,
                self.openbis_export,
            ]
        )
        self.add_class("itensor-spectra-page")
        if self.calculation.options:
            self.load()

    def _clear_result(self):
        self.spectra = {}
        self.timings = []
        self.state.options = ()
        self.sites.options = ()
        self.graph_view.children = ()
        self.summary.value = self.input_summary.value = self.task_details.value = ""
        self.task_details.layout.display = "none"
        self.plot_output.clear_output(wait=False)
        self.openbis_export.clear_result()
        self.openbis_export.prepare.disabled = self.download_button.disabled = True
        self.output_uuids = {}
        self.download_output.clear_output(wait=False)

    def load(self, _=None):
        previous = self.sector.value
        self.node_uuid = self.result_node_uuid = None
        self.sector.options = ()
        self.sector.disabled = True
        self.ensemble_summary = None
        self.recovery_note = self.diagnostics.value = ""
        self._clear_result()
        if not self.calculation.value:
            self.summary.value = "<div class='its-note'>No completed result is available.</div>"
            return
        node = orm.load_node(self.calculation.value)
        recovery = recovery_for_node(node)
        result_node = recovery or node
        # Only serialized identifiers survive a widget callback. Reload ORM
        # nodes at the point of use, including downloads and sector changes.
        is_ensemble = node.process_label == "SpinSectorEnsembleWorkChain"
        result_label = "sector_spectra" if is_ensemble else "spectrum"
        if not result_node.is_finished_ok or result_label not in result_node.outputs:
            self.summary.value = "<div class='its-error'>No complete spectrum is available.</div>"
            self.show_diagnostics(result_node)
            return
        self.recovery_note = (
            ""
            if recovery is None
            else (
                "<div class='its-note'>The original parent stopped before collection. "
                "These results were completed by recovery WorkChain "
                f"<code>{recovery.uuid!s}</code>.</div>"
            )
        )

        if is_ensemble:
            self.ensemble_summary = (
                node.outputs.sector_summary.get_dict()
                if "sector_summary" in node.outputs
                else None
            )
            required = {
                "sector_plan",
                "sector_ground_state_summaries",
                "sector_metadata",
                "sector_spectra",
                "sector_task_timings",
            }
            missing = required - set(node.outputs)
            if missing:
                self.summary.value = (
                    "<div class='its-error'>This ensemble predates complete viewer outputs: "
                    + html.escape(", ".join(sorted(missing)))
                    + ".</div>"
                )
                return
            plan = node.outputs.sector_plan.get_dict()
            labels = plan["sector_labels"]
            sectors = plan["requested_sectors"]
            available = set(node.outputs.sector_spectra)
            options = [
                (f"Sz = {format_twice_sz(sector)}", label)
                for sector, label in zip(sectors, labels, strict=True)
                if label in available
            ]
            if not options:
                self.summary.value = "<div class='its-error'>No completed sector is available.</div>"
                return
            self.sector.options = options
            if previous in {value for _label, value in options}:
                self.sector.value = previous
            elif options:
                self.sector.value = options[0][1]
            self.sector.disabled = len(options) <= 1
        else:
            self.ensemble_summary = None
            self.sector.options = [("Model default", "__single__")]
            self.sector.value = "__single__"
            self.sector.disabled = True
        self.node_uuid = str(node.uuid)
        self.result_node_uuid = str(result_node.uuid)
        self.show_diagnostics(result_node)
        self._load_selected_sector()

    def _sector_changed(self, _):
        if self.node_uuid is not None:
            self._load_selected_sector()

    def _load_selected_sector(self):
        previous_state = self.state.value
        self._clear_result()
        if self.node_uuid is None or self.sector.value is None:
            return
        node = orm.load_node(self.node_uuid)
        result_node = orm.load_node(self.result_node_uuid or self.node_uuid)
        is_ensemble = node.process_label == "SpinSectorEnsembleWorkChain"
        if is_ensemble:
            key = self.sector.value
            required = ("sector_metadata", "sector_ground_state_summaries", "sector_task_timings")
            if any(key not in node.outputs[label] for label in required):
                self.summary.value = "<div class='its-error'>This sector has incomplete outputs.</div>"
                return
            metadata_node = node.outputs.sector_metadata[key]
            output_nodes = {
                "ground_state_summary": node.outputs.sector_ground_state_summaries[key],
                "spectrum": node.outputs.sector_spectra[key],
                "task_timings": node.outputs.sector_task_timings[key],
            }
            if (
                "sector_collection_reports" in node.outputs
                and key in node.outputs.sector_collection_reports
            ):
                output_nodes["collection_report"] = node.outputs.sector_collection_reports[key]
            metadata = metadata_node.get_dict()
            status = {
                "completed_tasks": metadata["total_tasks"],
                "total_tasks": metadata["total_tasks"],
            }
        else:
            output_nodes = {}
            if "ground_state_summary" in node.outputs:
                output_nodes["ground_state_summary"] = node.outputs.ground_state_summary
            else:
                try:
                    ground_state = node.inputs.ground_state
                    output_nodes["ground_state_summary"] = (
                        ground_state.creator.outputs.ground_state_summary
                    )
                except (AttributeError, KeyError):
                    pass
            for label in ("spectrum", "task_timings", "collection_report"):
                if label in result_node.outputs:
                    output_nodes[label] = result_node.outputs[label]
            try:
                metadata = node.outputs.ground_state_metadata.get_dict()
            except (AttributeError, KeyError):
                metadata = node.inputs.ground_state_metadata.get_dict()
            status = result_node.outputs.final_status.get_dict()

        if "ground_state_summary" not in output_nodes:
            self.summary.value = (
                "<div class='its-error'>The spectrum is complete, but its ground-state "
                "summary cannot be resolved from provenance.</div>"
            )
            return
        gs = parse_ground_state_summary(
            read_singlefile_data(output_nodes["ground_state_summary"])
        )
        self.spectra = parse_spectrum(read_singlefile_data(output_nodes["spectrum"]))
        collection_report = (
            read_singlefile_data(output_nodes["collection_report"])
            if "collection_report" in output_nodes else ""
        )
        self.timings = parse_task_timings(
            read_singlefile_data(output_nodes["task_timings"]), collection_report
        )
        physics = {}
        try:
            physics = node.inputs.ground_state_parameters.get_dict()
        except (AttributeError, KeyError):
            try:
                physics = node.inputs.ground_state.creator.inputs.parameters.get_dict()
            except (AttributeError, KeyError):
                pass
        try:
            spectral_parameters = result_node.inputs.spectral_parameters.get_dict()
        except (AttributeError, KeyError):
            spectral_parameters = {}
        self.input_summary.value = input_summary_html(physics, metadata, spectral_parameters)
        gs_energy = (gs.symmetrized_energies_meV or gs.energies_meV)[0]
        rows = []
        for index, energy in enumerate(gs.energies_meV):
            spin = gs.spins[index] if index < len(gs.spins) else float("nan")
            spin_z = gs.spin_z[index] if index < len(gs.spin_z) else float("nan")
            rows.append(
                f"<tr><td>{index}</td><td>{energy:.10f}</td>"
                f"<td>{spin:.6g}</td><td>{spin_z:.6g}</td></tr>"
            )
        highest = "—" if gs.highest_energy_meV is None else f"{gs.highest_energy_meV:.8f} meV"
        target = metadata.get("target_twice_sz")
        sector_metric = (
            ""
            if target is None
            else (
                "<div class='its-metric'><b>Sz sector</b>"
                f"<span>{html.escape(format_twice_sz(target))}</span></div>"
            )
        )
        scan_overview = ""
        if is_ensemble and self.ensemble_summary:
            scan_rows = []
            global_energy = self.ensemble_summary.get("global_ground_energy_meV")
            for item in self.ensemble_summary.get("results", []):
                energy = item.get("ground_energy_meV")
                delta = (
                    "—"
                    if energy is None or global_energy is None
                    else f"{energy - global_energy:.10g}"
                )
                energy_text = "—" if energy is None else f"{energy:.10f}"
                spectrum_state = item.get("spectrum_state")
                if spectrum_state is None:
                    spectrum_state = (
                        "complete" if item.get("state") == "complete" else "not available"
                    )
                scan_rows.append(
                    "<tr>"
                    f"<td>{html.escape(format_twice_sz(item['target_twice_sz']))}</td>"
                    f"<td>{energy_text}</td><td>{delta}</td>"
                    f"<td>{html.escape(str(spectrum_state).replace('_', ' '))}</td>"
                    "</tr>"
                )
            window = self.ensemble_summary.get("selection_window_meV")
            window_text = "—" if window is None else f"{window:.6g} meV"
            scan_overview = (
                "<h3>Sector energy scan</h3>"
                f"<div class='its-help'>Spectral selection window: {window_text}. "
                "Sectors marked not selected retain their DMRG energy result but do "
                "not run the present nonnegative-frequency Chebyshev stage.</div>"
                "<table class='its-table'><thead><tr><th>Sz</th>"
                "<th>Lowest energy (meV)</th><th>ΔE from global minimum (meV)</th>"
                "<th>Spectrum</th></tr></thead><tbody>"
                + "".join(scan_rows)
                + "</tbody></table>"
            )

        self.summary.value = (
            self.recovery_note
            + scan_overview
            + (
                "<div class='its-note'>Spectral bond cap reached in "
                f"{sum(row.get('cap_reached_bonds', 0) > 0 for row in self.timings)} task(s). "
                f"Maximum measured discarded weight: {max((row.get('max_discarded_weight', 0.0) for row in self.timings), default=0.0):.3g}. "
                "Inspect the collection report for task/bond/iteration details; this is "
                "not an error bound on the final spectrum.</div>"
                if any(row.get("cap_reached_bonds", 0) > 0 for row in self.timings) else ""
            )
            + "<div class='its-metrics'>"
            f"<div class='its-metric'><b>Chain length</b><span>{metadata['length']}</span></div>"
            + sector_metric
            + f"<div class='its-metric'><b>Ground-state energy</b><span>{gs_energy:.8f} meV</span></div>"
            f"<div class='its-metric'><b>Highest energy</b><span>{highest}</span></div>"
            f"<div class='its-metric'><b>Spectral tasks</b><span>"
            f"{status['completed_tasks']}/{status['total_tasks']}</span></div></div>"
            "<table class='its-table'><thead><tr><th>State</th><th>Energy (meV)</th>"
            "<th>S</th><th>Sz</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
        states = sorted(self.spectra)
        self.state.options = [(f"State {value}", value) for value in states]
        self.state.value = previous_state if previous_state in states else states[0]
        sites = sorted(self.spectra[states[0]])
        self.sites.options = sites
        focal_site = int(metadata.get("impurity_site", sites[(len(sites) - 1) // 2]))
        self.sites.value = tuple(dict.fromkeys((sites[0], focal_site, sites[-1])))
        self.graph_view.children = ()
        if physics.get("model") == GRAPH_MODEL_IDENTIFIER:
            from .graph_editor import GraphCanvas
            from .graph_schema import normalize_spin_graph
            canvas = GraphCanvas(value=normalize_spin_graph(physics), read_only=True)
            def select_graph_site(change):
                if change["new"] in self.sites.options:
                    self.kind.value = "lines"
                    self.sites.value = (change["new"],)
            canvas.observe(select_graph_site, names="selected_site")
            self.graph_view.children = (canvas,)
        self.output_uuids = {label: str(value.uuid) for label, value in output_nodes.items()}
        self.openbis_export.prepare.disabled = self.download_button.disabled = False
        self.plot()

    def plot(self, _=None):
        if not self.spectra or self.state.value is None:
            return
        data, sites = self.spectra[self.state.value], sorted(self.spectra[self.state.value])
        self.task_details.layout.display = "" if self.kind.value == "timings" else "none"
        with self.plot_output:
            clear_output(wait=True)
            if self.kind.value == "timings":
                fig, (axis, bond_axis) = plt.subplots(
                    2, 1, figsize=(9.0, 7.2), sharex=True, constrained_layout=True
                )
            else:
                fig, axis = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
            if self.kind.value == "heatmap":
                omega = data[sites[0]][0]
                matrix = np.column_stack([data[site][1] for site in sites])
                image = axis.imshow(
                    matrix,
                    origin="lower",
                    aspect="auto",
                    extent=[sites[0] - 0.5, sites[-1] + 0.5, omega[0], omega[-1]],
                    cmap="magma",
                )
                fig.colorbar(image, ax=axis, label="χ")
                axis.set(
                    xlabel="Site",
                    ylabel="ω (meV)",
                    title="Local spin spectral function",
                )
            elif self.kind.value == "lines":
                selected = self.sites.value or (sites[(len(sites) - 1) // 2],)
                for site in selected:
                    axis.plot(*data[site], label=f"site {site}")
                axis.set(
                    xlabel="ω (meV)",
                    ylabel="χ",
                    title="Selected local spectra",
                )
                axis.grid(alpha=0.2)
                axis.legend()
            else:
                colors = {"zz": "#2a6fbb", "pm": "#e07a32", "mp": "#2a9d65"}
                selected_rows = [row for row in self.timings if row["state"] == self.state.value]
                for channel in ("zz", "pm", "mp"):
                    rows = [row for row in selected_rows if row["channel"] == channel]
                    axis.scatter(
                        [row["site"] for row in rows],
                        [row["seconds"] for row in rows],
                        s=28,
                        alpha=0.8,
                        color=colors[channel],
                        label=channel,
                    )
                    measured = [row for row in rows if row.get("max_observed_bond_dimension") is not None]
                    if measured:
                        bond_axis.scatter(
                            [row["site"] for row in measured],
                            [row["max_observed_bond_dimension"] for row in measured],
                            s=28, alpha=0.8, color=colors[channel], label=channel,
                        )
                axis.set(
                    ylabel="Task time (s)",
                    title=f"Spectral task diagnostics — initial state {self.state.value}",
                )
                axis.grid(alpha=0.2)
                axis.legend(title="Channel")
                known = any(row.get("max_observed_bond_dimension") is not None for row in selected_rows)
                if known:
                    caps = sorted({row["max_bond_dimension"] for row in selected_rows if row.get("max_bond_dimension", 0) > 0})
                    for cap in caps:
                        bond_axis.axhline(cap, color="#b26a00", ls="--", lw=1, label=f"cap {cap}")
                    bond_axis.legend(title="Channel / requested cap")
                else:
                    bond_axis.text(
                        0.5, 0.5, "Actual bond dimensions were not recorded for this run.",
                        ha="center", va="center", transform=bond_axis.transAxes,
                    )
                bond_axis.set(xlabel="Site", ylabel="Peak measured bond dimension")
                bond_axis.grid(alpha=0.2)
                self.task_details.value = task_details_html(selected_rows)
            display(fig)
            plt.close(fig)

    def show_diagnostics(self, node):
        if node.is_finished_ok:
            self.diagnostics.value = (
                "<div class='its-note'>The WorkChain completed without reported errors.</div>"
            )
            return
        messages = [
            f"{entry.time}: {entry.levelname}: {entry.message}"
            for entry in orm.Log.collection.get_logs_for(node)
        ]
        self.diagnostics.value = (
            "<pre>" + html.escape("\n".join(messages) or "No log messages.") + "</pre>"
        )
        self.diagnostics_box.selected_index = 0

    def downloads(self, _):
        if self.node_uuid is None:
            return
        prefix = "" if self.sector.value == "__single__" else f"{self.sector.value}_"
        links = []
        for source_uuid in self.output_uuids.values():
            source = orm.load_node(source_uuid)
            filename = html.escape(f"{prefix}{source.filename}", quote=True)
            with source.open(mode="rb") as handle:
                payload = b64encode(handle.read()).decode("ascii")
            links.append(HTML(
                f'<a download="{filename}" href="data:text/plain;base64,{payload}">'
                f'Download {filename}</a>'
            ))
        with self.download_output:
            clear_output(wait=True)
            for link in links:
                display(link)
