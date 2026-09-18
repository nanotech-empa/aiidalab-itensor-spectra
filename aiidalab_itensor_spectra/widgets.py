"""Notebook widgets for submission, search, and scientific results."""

import html
import os
from pathlib import Path

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
from aiida import load_profile, orm
from IPython.display import FileLink, clear_output, display

from .models import MODEL_REGISTRY, collect_parameters
from .process import build_workchain, find_code_pairs, submit_workchain
from .results import (
    parse_ground_state_summary,
    parse_spectrum,
    parse_task_timings,
    read_singlefile,
)
from .search import query_records

STYLE = """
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


def hero(title, text):
    return ipw.HTML(
        STYLE + f"<div class='its-hero'><h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(text)}</p></div>"
    )


def parameter_widget(item):
    label = item.label + (f" ({item.unit})" if item.unit else "")
    style, layout = {"description_width": "175px"}, ipw.Layout(width="350px")
    if item.kind == "int":
        return ipw.BoundedIntText(value=int(item.default), min=int(item.minimum or 0),
                                  max=int(item.maximum or 2**31 - 1),
                                  step=int(item.step or 1), description=label,
                                  style=style, layout=layout)
    if item.kind == "bool":
        return ipw.Checkbox(value=bool(item.default), description=label,
                            indent=False, layout=layout)
    if item.kind == "choice":
        return ipw.Dropdown(value=item.default, options=item.choices,
                            description=label, style=style, layout=layout)
    return ipw.FloatText(value=float(item.default), description=label,
                         style=style, layout=layout)


class SubmissionWidget(ipw.VBox):
    """Model-aware form submitting only the official full WorkChain."""

    def __init__(self):
        load_profile()
        self.pairs, self.inputs, self.help_widgets = {}, {}, []
        self.model = ipw.Dropdown(
            options=[(model.label, key) for key, model in MODEL_REGISTRY.items()],
            description="Hamiltonian", style={"description_width": "110px"},
            layout=ipw.Layout(width="700px"))
        self.model.observe(self._model_changed, names="value")
        self.model_help = ipw.HTML()
        self.center = ipw.Checkbox(value=True, description="Keep impurity at the middle site",
                                   indent=False)
        self.center.observe(self._center_changed, names="value")
        self.basic = ipw.VBox()
        self.advanced = ipw.VBox()
        self.show_help = ipw.Checkbox(
            value=False, description="Show explanations for advanced parameters", indent=False)
        self.show_help.observe(self._toggle_help, names="value")

        self.code_pair = ipw.Dropdown(
            description="Execution target", style={"description_width": "125px"},
            layout=ipw.Layout(width="700px"))
        self.label = ipw.Text(value="ITensor spin spectrum", description="Label",
                              style={"description_width": "125px"},
                              layout=ipw.Layout(width="700px"))
        self.description = ipw.Textarea(
            value="Submitted with the AiiDAlab ITensor spin-spectra app.",
            description="Description", style={"description_width": "125px"},
            layout=ipw.Layout(width="700px", height="72px"))
        cpu_count = max(1, len(os.sched_getaffinity(0)))
        self.gs_threads = ipw.BoundedIntText(value=min(8, cpu_count), min=1, max=288,
                                             description="GS threads")
        self.max_nodes = ipw.BoundedIntText(value=1, min=1, max=1000,
                                            description="Maximum nodes")
        self.max_processes = ipw.BoundedIntText(value=min(4, cpu_count), min=1, max=288,
                                                description="Max processes/node")
        self.max_threads = ipw.BoundedIntText(value=min(2, cpu_count), min=1, max=288,
                                              description="Max threads/process")
        self.wallclock = ipw.BoundedFloatText(value=3.0, min=0.05, max=24.0, step=0.25,
                                              description="Walltime (hours)")
        self.partition = ipw.Text(value="local", description="Partition")
        self.max_segments = ipw.BoundedIntText(value=6, min=1, max=100,
                                               description="Maximum segments")
        self.max_node_hours = ipw.BoundedFloatText(value=24.0, min=0.05, max=100000.0,
                                                   description="Maximum node-hours")
        self.checkpoint_every = ipw.BoundedIntText(value=10, min=1, max=10000,
                                                   description="Checkpoint interval")
        self.max_stalled = ipw.BoundedIntText(value=1, min=1, max=20,
                                              description="Stalled segments")
        self.max_failed = ipw.BoundedIntText(value=1, min=0, max=20,
                                             description="Failed segments")
        execution = ipw.VBox([
            ipw.HTML("<div class='its-note'>These are ceilings. After the ground state, "
                     "the WorkChain selects the actual spectral layout.</div>"),
            self.code_pair, self.label, self.description,
            ipw.HBox([self.gs_threads, self.wallclock]),
            ipw.HBox([self.max_nodes, self.max_processes, self.max_threads]),
            ipw.HBox([self.partition, self.max_segments, self.max_node_hours]),
            ipw.HBox([self.checkpoint_every, self.max_stalled, self.max_failed]),
        ])
        self.tabs = ipw.Tab(children=[self.basic, self.advanced, execution])
        for index, title in enumerate(("Physics", "Advanced", "Execution")):
            self.tabs.set_title(index, title)

        self.submit_button = ipw.Button(description="Submit simulation", icon="paper-plane",
                                        button_style="primary")
        self.submit_button.on_click(self._submit)
        self.status = ipw.HTML()
        self._model_changed()
        self.refresh_codes()
        super().__init__([
            hero("New ITensor spin simulation",
                 "Configure a Hamiltonian and submit the complete restartable AiiDA WorkChain."),
            self.model, self.model_help, self.tabs,
            ipw.HBox([self.submit_button, self.status]),
        ])

    def _model_changed(self, _=None):
        model = MODEL_REGISTRY[self.model.value]
        old = {key: widget.value for key, widget in self.inputs.items()}
        self.inputs, basic_rows, advanced_rows, self.help_widgets = {}, [self.center], [], []
        for item in model.basic:
            widget = parameter_widget(item)
            if item.key in old:
                widget.value = old[item.key]
            self.inputs[item.key] = widget
            basic_rows.append(ipw.VBox([
                widget, ipw.HTML(f"<div class='its-help'>{html.escape(item.help)}</div>")]))
        for item in model.advanced:
            widget = parameter_widget(item)
            if item.key in old:
                widget.value = old[item.key]
            self.inputs[item.key] = widget
            help_widget = ipw.HTML(
                f"<div class='its-help'>{html.escape(item.help)}</div>",
                layout=ipw.Layout(display="none"))
            self.help_widgets.append(help_widget)
            advanced_rows.append(ipw.VBox([widget, help_widget]))
        self.basic.children = tuple(basic_rows)
        self.advanced.children = (self.show_help, *advanced_rows)
        self.model_help.value = (
            f"<div class='its-note'><b>{html.escape(model.label)}</b><br>"
            f"{html.escape(model.description)}</div>")
        self.inputs["length"].observe(self._length_changed, names="value")
        self._apply_center()

    def _toggle_help(self, change):
        for widget in self.help_widgets:
            widget.layout.display = "" if change["new"] else "none"

    def _center_changed(self, _):
        self._apply_center()

    def _length_changed(self, _):
        self._apply_center()

    def _apply_center(self):
        if not self.inputs:
            return
        length, impurity = self.inputs["length"], self.inputs["impurity_site"]
        impurity.max = length.value
        impurity.disabled = self.center.value
        if self.center.value:
            impurity.value = (length.value + 1) // 2
        else:
            impurity.value = min(impurity.value, length.value)

    def refresh_codes(self):
        found = find_code_pairs()
        self.pairs = {pair.key: pair for pair in found}
        self.code_pair.options = [(pair.display_label, pair.key) for pair in found]
        if found:
            self.code_pair.value = found[0].key
        self.submit_button.disabled = not found
        if not found:
            self.status.value = "<span class='its-error'>No compatible Code pair found.</span>"

    def execution_values(self):
        wallclock = max(60, round(self.wallclock.value * 3600))
        buffer_seconds = min(300, max(30, wallclock // 10))
        return {
            "ground_state_threads": self.gs_threads.value,
            "max_nodes": self.max_nodes.value,
            "max_processes_per_node": self.max_processes.value,
            "max_threads_per_process": self.max_threads.value,
            "wallclock_seconds": wallclock,
            "internal_stop_seconds": max(1, wallclock - buffer_seconds),
            "partition": self.partition.value.strip() or "local",
            "max_segments": self.max_segments.value,
            "max_node_hours": self.max_node_hours.value,
            "checkpoint_every": self.checkpoint_every.value,
            "max_stalled_segments": self.max_stalled.value,
            "max_failed_segments": self.max_failed.value,
        }

    def _submit(self, _):
        self.submit_button.disabled = True
        self.status.value = "<span class='its-warn'>Validating…</span>"
        try:
            parameters = collect_parameters(
                self.model.value, {key: widget.value for key, widget in self.inputs.items()})
            builder = build_workchain(
                code_pair=self.pairs[self.code_pair.value], label=self.label.value,
                description=self.description.value, parameters=parameters,
                execution=self.execution_values())
            node = submit_workchain(builder, self.model.value)
        except Exception as exc:  # noqa: BLE001 -- notebook boundary shows backend errors
            self.status.value = f"<span class='its-error'>{html.escape(str(exc))}</span>"
        else:
            self.status.value = (
                f"<span class='its-ok'>Submitted {html.escape(node.label)} "
                f"(UUID {str(node.uuid)[:8]}…). "
                "<a href='./search.ipynb' target='_blank'>Open search</a></span>")
        finally:
            self.submit_button.disabled = False


class SearchWidget(ipw.VBox):
    """Compact search without machine or timestamp columns."""

    def __init__(self):
        load_profile()
        self.label_filter = ipw.Text(description="Label contains")
        self.model_filter = ipw.Dropdown(
            description="Model", options=[("All", "")] +
            [(model.label, key) for key, model in MODEL_REGISTRY.items()])
        self.length_filter = ipw.BoundedIntText(value=0, min=0, max=1001,
                                                description="L (0 = all)")
        self.state_filter = ipw.Dropdown(
            description="Status",
            options=["All", "Running", "Finished", "Paused", "Excepted", "Killed"])
        self.button = ipw.Button(description="Search", icon="search", button_style="info")
        self.button.on_click(self.refresh)
        self.output = ipw.HTML()
        super().__init__([
            hero("Search spin calculations",
                 "Open the scientific viewer for any completed ITensor spectrum."),
            ipw.HBox([self.label_filter, self.model_filter]),
            ipw.HBox([self.length_filter, self.state_filter, self.button]), self.output,
        ])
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
            css = ("its-ok" if record.state == "Finished" else
                   "its-error" if record.state in {"Excepted", "Killed"} else "its-warn")
            action = (f"<a href='./view.ipynb?uuid={record.uuid}' target='_blank'>Open results</a>"
                      if record.has_results else "—")
            rows.append(
                f"<tr><td>{html.escape(record.label)}</td>"
                f"<td>{html.escape(record.model_label)}</td>"
                f"<td>{record.length if record.length is not None else '—'}</td>"
                f"<td>{record.impurity_site if record.impurity_site is not None else '—'}</td>"
                f"<td><span class='{css}'>{record.state}</span></td>"
                f"<td>{record.progress}</td>"
                f"<td><code title='{record.uuid}'>{record.uuid[:8]}…</code></td>"
                f"<td>{action}</td></tr>")
        if not rows:
            self.output.value = "<div class='its-note'>No matching calculations.</div>"
            return
        self.output.value = (
            "<table class='its-table'><thead><tr><th>Label</th><th>Model</th><th>L</th>"
            "<th>Impurity</th><th>Status</th><th>Progress</th><th>UUID</th><th></th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


class ResultsViewer(ipw.VBox):
    """Scientific result viewer without provenance or resource-plan panels."""

    def __init__(self, uuid=None):
        load_profile()
        self.node, self.spectra, self.timings = None, {}, []
        completed = [record for record in query_records() if record.has_results]
        self.calculation = ipw.Dropdown(
            description="Calculation",
            options=[(f"{item.label} · {item.uuid[:8]}…", item.uuid) for item in completed],
            layout=ipw.Layout(width="720px"))
        available = {value for _, value in self.calculation.options}
        if uuid in available:
            self.calculation.value = uuid
        self.load_button = ipw.Button(description="Load results", icon="bar-chart",
                                      button_style="info")
        self.load_button.on_click(self.load)
        self.summary = ipw.HTML()
        self.state = ipw.Dropdown(description="GS state")
        self.kind = ipw.ToggleButtons(options=[
            ("Heatmap", "heatmap"), ("Selected sites", "lines"), ("Task timings", "timings")])
        self.sites = ipw.SelectMultiple(description="Sites", rows=5)
        for widget in (self.state, self.kind, self.sites):
            widget.observe(self.plot, names="value")
        self.plot_output = ipw.Output()
        self.download_button = ipw.Button(description="Prepare downloads", icon="download")
        self.download_button.on_click(self.downloads)
        self.download_output = ipw.Output()
        self.diagnostics = ipw.HTML()
        self.diagnostics_box = ipw.Accordion(children=[self.diagnostics], selected_index=None)
        self.diagnostics_box.set_title(0, "Diagnostics")
        super().__init__([
            hero("ITensor spin-spectrum results",
                 "Ground-state energies, local spectra, and task timings."),
            ipw.HBox([self.calculation, self.load_button]), self.summary,
            ipw.HBox([self.state, self.kind, self.sites]), self.plot_output,
            ipw.HBox([self.download_button, self.download_output]), self.diagnostics_box,
        ])
        if self.calculation.options:
            self.load()

    def load(self, _=None):
        if not self.calculation.value:
            self.summary.value = "<div class='its-note'>No completed result is available.</div>"
            return
        node = orm.load_node(self.calculation.value)
        self.node = node
        if not node.is_finished_ok or "spectrum" not in node.outputs:
            self.summary.value = "<div class='its-error'>No complete spectrum is available.</div>"
            self.show_diagnostics(node)
            return
        gs = parse_ground_state_summary(read_singlefile(node, "ground_state_summary"))
        self.spectra = parse_spectrum(read_singlefile(node, "spectrum"))
        self.timings = parse_task_timings(read_singlefile(node, "task_timings"))
        status = node.outputs.final_status.get_dict()
        metadata = node.outputs.ground_state_metadata.get_dict()
        gs_energy = (gs.symmetrized_energies_meV or gs.energies_meV)[0]
        rows = []
        for index, energy in enumerate(gs.energies_meV):
            spin = gs.spins[index] if index < len(gs.spins) else float("nan")
            spin_z = gs.spin_z[index] if index < len(gs.spin_z) else float("nan")
            rows.append(f"<tr><td>{index}</td><td>{energy:.10f}</td>"
                        f"<td>{spin:.6g}</td><td>{spin_z:.6g}</td></tr>")
        highest = "—" if gs.highest_energy_meV is None else f"{gs.highest_energy_meV:.8f} meV"
        self.summary.value = (
            "<div class='its-metrics'>"
            f"<div class='its-metric'><b>Chain length</b><span>{metadata['length']}</span></div>"
            f"<div class='its-metric'><b>Ground-state energy</b><span>{gs_energy:.8f} meV</span></div>"
            f"<div class='its-metric'><b>Highest energy</b><span>{highest}</span></div>"
            f"<div class='its-metric'><b>Spectral tasks</b><span>"
            f"{status['completed_tasks']}/{status['total_tasks']}</span></div></div>"
            "<table class='its-table'><thead><tr><th>State</th><th>Energy (meV)</th>"
            "<th>S</th><th>Sz</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
        states = sorted(self.spectra)
        self.state.options = [(f"State {value}", value) for value in states]
        sites = sorted(self.spectra[states[0]])
        self.sites.options = sites
        impurity = int(metadata["impurity_site"])
        self.sites.value = tuple(dict.fromkeys((sites[0], impurity, sites[-1])))
        self.show_diagnostics(node)
        self.plot()

    def plot(self, _=None):
        if not self.spectra or self.state.value is None:
            return
        data, sites = self.spectra[self.state.value], sorted(self.spectra[self.state.value])
        with self.plot_output:
            clear_output(wait=True)
            fig, axis = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
            if self.kind.value == "heatmap":
                omega = data[sites[0]][0]
                matrix = np.column_stack([data[site][1] for site in sites])
                image = axis.imshow(matrix, origin="lower", aspect="auto",
                                    extent=[sites[0]-0.5, sites[-1]+0.5,
                                            omega[0], omega[-1]], cmap="magma")
                fig.colorbar(image, ax=axis, label="χ")
                axis.set(xlabel="Site", ylabel="ω (meV)", title="Local spin spectral function")
            elif self.kind.value == "lines":
                selected = self.sites.value or (sites[(len(sites)-1)//2],)
                for site in selected:
                    axis.plot(*data[site], label=f"site {site}")
                axis.set(xlabel="ω (meV)", ylabel="χ", title="Selected local spectra")
                axis.grid(alpha=0.2)
                axis.legend()
            else:
                colors = {"zz": "#2a6fbb", "pm": "#e07a32", "mp": "#2a9d65"}
                for channel in ("zz", "pm", "mp"):
                    rows = [row for row in self.timings if row["channel"] == channel]
                    axis.scatter([row["site"] for row in rows],
                                 [row["seconds"] for row in rows],
                                 s=28, alpha=0.8, color=colors[channel], label=channel)
                axis.set(xlabel="Site", ylabel="Task time (s)", title="Spectral task timings")
                axis.grid(alpha=0.2)
                axis.legend(title="Channel")
            display(fig)
            plt.close(fig)

    def show_diagnostics(self, node):
        if node.is_finished_ok:
            self.diagnostics.value = (
                "<div class='its-note'>The WorkChain completed without reported errors.</div>")
            return
        messages = [f"{entry.time}: {entry.levelname}: {entry.message}"
                    for entry in orm.Log.collection.get_logs_for(node)]
        self.diagnostics.value = "<pre>" + html.escape("\n".join(messages) or
                                                        "No log messages.") + "</pre>"
        self.diagnostics_box.selected_index = 0

    def downloads(self, _):
        if self.node is None:
            return
        target = Path("/home/jovyan/exports/itensor-spin") / str(self.node.uuid)
        target.mkdir(parents=True, exist_ok=True)
        links = []
        for label in ("ground_state_summary", "spectrum", "task_timings", "collection_report"):
            if label not in self.node.outputs:
                continue
            source = getattr(self.node.outputs, label)
            destination = target / source.filename
            with source.open(mode="rb") as src, destination.open("wb") as dst:
                dst.write(src.read())
            links.append(FileLink(destination))
        with self.download_output:
            clear_output(wait=True)
            for link in links:
                display(link)
