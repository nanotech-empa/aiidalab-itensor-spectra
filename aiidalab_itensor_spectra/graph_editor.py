"""Reusable notebook spin editor and bounded local drawing-to-results workbench."""

import asyncio
import html
import json
from base64 import b64encode
from copy import deepcopy
from io import BytesIO
from math import prod
from pathlib import Path

import anywidget
import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import traitlets
from IPython.display import HTML, Image

from .graph_import import import_cdxml
from .graph_language import DEFAULT_EXPRESSION, parse_parameters, validate_parameters
from .graph_language_help import EXAMPLES, OPERATOR_GUIDE
from .graph_schema import normalize_spin_graph

DEFAULT_GRAPH = {
    "site_spins": [0.5, 0.5, 0.5, 0.5],
    "exchange_edges": [
        {"i": 1, "j": 2, "J_meV": 1.0},
        {"i": 2, "j": 3, "J_meV": 0.7},
        {"i": 2, "j": 4, "J_meV": 0.8},
        {"i": 1, "j": 3, "J_meV": 0.2},
    ],
    "site_positions": [[140, 230], [380, 160], [620, 230], [380, 55]],
}


class GraphCanvas(anywidget.AnyWidget):
    _esm = Path(__file__).parent / "static" / "spin_graph.js"
    value = traitlets.Dict().tag(sync=True)
    selected_site = traitlets.Int(1).tag(sync=True)
    read_only = traitlets.Bool(False).tag(sync=True)
    auto_arrange = traitlets.Bool(True).tag(sync=True)
    layout_request = traitlets.Int(0).tag(sync=True)


class SpinGraphEditor(ipw.VBox):
    value = traitlets.Dict()

    def __init__(self, value=None):
        self._suppress_arrange = False
        self._layout_handle = None
        self._editor_closed = False
        self.canvas = GraphCanvas(value=deepcopy(value if value is not None else DEFAULT_GRAPH))
        self.value = deepcopy(self.canvas.value)
        self._link = traitlets.link((self, "value"), (self.canvas, "value"))
        self.upload = ipw.FileUpload(
            accept=".cdxml,.json", multiple=False, description="Import CDXML / JSON"
        )
        self.upload.observe(self._uploaded, names="value")
        self.review = ipw.HTML()
        self.value_table = ipw.HTML()
        self.observe(self._review, names="value")
        self.observe(self._auto_layout, names="value")
        self.canvas.observe(self._arrange_requested, names="layout_request")
        super().__init__([self.canvas, self.upload, self.review, self.value_table])
        self._review()

    def set_graph(self, graph, *, preserve_layout=False):
        if preserve_layout and self._layout_handle is not None:
            self._layout_handle.cancel()
            self._layout_handle = None
        self._suppress_arrange = preserve_layout
        try:
            self.value = deepcopy(graph)
        finally:
            self._suppress_arrange = False

    def _arrange_requested(self, change):
        self.arrange_graph()

    def arrange_graph(self):
        from .graph_layout import arrange_graph

        if self.canvas.read_only:
            return
        self.set_graph(arrange_graph(self.value), preserve_layout=True)

    def _auto_layout(self, change):
        if self._suppress_arrange or not self.canvas.auto_arrange or self.canvas.read_only:
            return

        def endpoints(graph):
            return {
                tuple(sorted((edge["i"], edge["j"]))) for edge in graph.get("exchange_edges", [])
            }

        if endpoints(change["new"]) - endpoints(change["old"]):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self.arrange_graph()
            else:
                # A canvas event is still inside traitlets' bidirectional link.
                # Change coordinates only after that link has finished propagating.
                if self._layout_handle is not None:
                    self._layout_handle.cancel()
                expected = (len(change["new"]["site_spins"]), endpoints(change["new"]))

                def apply_layout():
                    self._layout_handle = None
                    current = (len(self.value["site_spins"]), endpoints(self.value))
                    if not self._editor_closed and self.canvas.auto_arrange and current == expected:
                        self.arrange_graph()

                self._layout_handle = loop.call_soon(apply_layout)

    def close(self):
        if getattr(self, "_editor_closed", False):
            return
        self._editor_closed = True
        if getattr(self, "_layout_handle", None) is not None:
            self._layout_handle.cancel()
        if hasattr(self, "_link"):
            self._link.unlink()
            self.unobserve(self._auto_layout, names="value")
            self.unobserve(self._review, names="value")
            self.canvas.unobserve(self._arrange_requested, names="layout_request")
            self.canvas.close()
        super().close()

    def _uploaded(self, change):
        if not self.upload.value:
            return
        try:
            item = self.upload.value[0]
            content = bytes(item["content"])
            draft = (
                import_cdxml(content)
                if item["name"].lower().endswith(".cdxml")
                else json.loads(content)
            )
            if (
                not isinstance(draft, dict)
                or not isinstance(draft.get("site_spins"), list)
                or not isinstance(draft.get("exchange_edges"), list)
            ):
                raise TypeError("A graph JSON requires site_spins and exchange_edges lists")
            for edge in draft["exchange_edges"]:
                if not isinstance(edge, dict) or set(edge) != {"i", "j", "J_meV"}:
                    raise ValueError("Each connection requires i, j and J_meV")
                if any(
                    type(edge[k]) is not int or not 1 <= edge[k] <= len(draft["site_spins"])
                    for k in ("i", "j")
                ):
                    raise ValueError("Connection endpoints must refer to existing sites")
            if "site_positions" in draft and (
                len(draft["site_positions"]) != len(draft["site_spins"])
                or any(
                    not isinstance(p, list)
                    or len(p) != 2
                    or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in p)
                    for p in draft["site_positions"]
                )
            ):
                raise ValueError("Invalid drawing positions")
            self.set_graph(draft, preserve_layout=True)
            self._review()
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as error:
            self.review.value = f'<b style="color:#b42318">Import: {html.escape(str(error))}</b>'

    def _review(self, change=None):
        try:
            g = normalize_spin_graph(self.value)
            self.review.value = '<span style="color:#087f5b">Graph valid. Review every S and J below before solving. Positive J is antiferromagnetic.</span>'
        except (ValueError, TypeError) as error:
            g = self.value
            self.review.value = f'<b style="color:#b42318">{html.escape(str(error))}. Edit the missing values in the drawing.</b>'
        spins = "; ".join(
            f"{i}: S={s if s is not None else 'unset'}"
            for i, s in enumerate(g.get("site_spins", []), 1)
        )
        edges = "; ".join(
            f"{e.get('i')}–{e.get('j')}: J={e.get('J_meV') if e.get('J_meV') is not None else 'unset'} meV"
            for e in g.get("exchange_edges", [])
            if isinstance(e, dict)
        )
        self.value_table.value = f"<details><summary>Review all sites and connections</summary><p>{html.escape(spins)}</p><p>{html.escape(edges)}</p></details>"


class GraphWorkbench(ipw.VBox):
    """Small finite graphs solved in this kernel, with no AiiDA profile/daemon."""

    def __init__(self):
        from .notebook_layout import FULL_PAGE_STYLE

        self.editor = SpinGraphEditor()
        self.expression = ipw.Textarea(
            value=DEFAULT_EXPRESSION,
            description="H =",
            layout=ipw.Layout(width="100%", height="85px"),
        )
        self.parameters = ipw.Textarea(
            description="Coefficients",
            placeholder="K = 0.2  # meV; one name = number per line",
            layout=ipw.Layout(width="100%", height="85px"),
        )
        self.example_buttons = []
        for name in EXAMPLES:
            button = ipw.Button(description=name, layout=ipw.Layout(width="auto"))
            button.on_click(lambda clicked, name=name: self._load_example(name))
            self.example_buttons.append(button)
        self.guide = ipw.HTML(OPERATOR_GUIDE)
        self.expression.observe(self._hamiltonian_changed, names="value")
        self.parameters.observe(self._hamiltonian_changed, names="value")
        self.save_model = ipw.Button(description="Export complete model", icon="download")
        self.save_model.on_click(self._export_model)
        self.download = ipw.HTML()
        self.import_model = ipw.FileUpload(
            accept=".json", multiple=False, description="Import complete model"
        )
        self.import_model.observe(self._import_model, names="value")
        self.solve_button = ipw.Button(
            description="Solve small graph", icon="play", button_style="success"
        )
        self.solve_button.on_click(self._solve)
        self.status = ipw.HTML()
        self.results = ipw.Output()
        self.site = ipw.Dropdown(description="Spectrum at site")
        self.site.observe(self._plot, names="value")
        self.editor.canvas.observe(self._site_clicked, names="selected_site")
        self.editor.observe(self._graph_changed, names="value")
        self.result = None
        self._run = None
        self._task = None
        self._cancel_requested = False
        self.solver = ipw.Dropdown(
            options=[("Exact diagonalization (ED)", "ED"), ("DMRG — ground state", "DMRG")],
            description="Solver",
            layout=ipw.Layout(width="360px"),
        )
        self.solver.observe(self._solver_changed, names="value")
        self.size_info = ipw.HTML()
        self.stop_button = ipw.Button(description="Stop DMRG", icon="stop", disabled=True)
        self.stop_button.on_click(self._cancel_dmrg)
        from .graph_dmrg_ui import DMRGControls

        self.dmrg_controls = DMRGControls(
            lambda: self.editor.value,
            lambda: self.expression.value,
            lambda: parse_parameters(self.parameters.value),
            self._numerics_changed,
        )
        self.dmrg_controls.layout.display = "none"
        from .graph_text_ui import GraphTextControls

        self.graph_text = GraphTextControls(self.editor, self._text_pending_changed)
        from .openbis import OpenbisExportPanel, snapshot_arguments

        self.openbis_export = OpenbisExportPanel(
            lambda: snapshot_arguments("spin_graph", [self.result])
        )
        self.text_panel = ipw.Accordion(
            children=[self.graph_text],
            titles=["Define graph with text — chains and defects"],
            selected_index=0,
        )
        super().__init__(
            [
                ipw.HTML(
                    FULL_PAGE_STYLE
                    + "<h2>General spin graph — custom Hamiltonian</h2><p>Isolated T=0 preview. Choose exact diagonalization for small-system levels and spectra, or DMRG for a ground-state candidate and convergence diagnostics. ED averages all degenerate ground states; DMRG returns one state.</p>"
                ),
                self.text_panel,
                self.editor,
                self.guide,
                ipw.HBox(self.example_buttons, layout=ipw.Layout(flex_flow="row wrap")),
                self.expression,
                self.parameters,
                self.solver,
                self.size_info,
                self.dmrg_controls,
                ipw.HTML(
                    "<p>The drawing's export saves the graph only. Export the complete model below to keep H and its coefficients as well.</p>"
                ),
                ipw.HBox([self.save_model, self.import_model]),
                self.download,
                ipw.HBox([self.solve_button, self.stop_button]),
                self.status,
                self.site,
                self.results,
                self.openbis_export,
            ]
        )
        self.add_class("model-hamiltonians-page")
        self._solver_changed()

    def load_graph_text(self, source):
        """Apply a text-defined graph from a notebook; retain H and solver controls."""
        from .graph_text import parse_graph_text

        parse_graph_text(source)
        self.graph_text.source.value = source
        self.graph_text.apply.click()

    def _text_pending_changed(self):
        if self.graph_text.pending:
            if self._run is not None:
                self._cancel_dmrg()
            self.result = None
            self.results.clear_output(wait=False)
            self.status.value = (
                "Graph text draft is not applied. Apply it or use the current graph before solving."
            )
        elif "Graph text draft" in self.status.value:
            self.status.value = ""
        self._update_size()

    def _load_example(self, name):
        self.expression.value, self.parameters.value = EXAMPLES[name]

    def _hamiltonian_changed(self, change=None):
        if self._run is not None:
            self._cancel_dmrg()
        self.result = None
        self.results.clear_output(wait=False)
        self.download.value = ""
        self.status.value = "Hamiltonian changed. Solve again to update the results."
        if hasattr(self, "dmrg_controls"):
            self.dmrg_controls.reset_for_graph()

    def _numerics_changed(self, change=None):
        if self.result is not None and self.result.get("solver") == "DMRG":
            self.result = None
            self.results.clear_output(wait=False)
            self.status.value = "DMRG order or controls changed. Run again to update the results."
        if hasattr(self, "download"):
            self.download.value = ""

    def _solver_changed(self, change=None):
        self.result = None
        self.results.clear_output(wait=False)
        self.site.options = []
        self.dmrg_controls.layout.display = "" if self.solver.value == "DMRG" else "none"
        self.site.layout.display = "none" if self.solver.value == "DMRG" else ""
        self.stop_button.layout.display = "" if self.solver.value == "DMRG" else "none"
        self.solve_button.description = (
            "Run DMRG" if self.solver.value == "DMRG" else "Solve with ED"
        )
        self.status.value = ""
        self.download.value = ""
        self._update_size()

    def _update_size(self):
        from .graph_exact import MAX_DIMENSION

        too_large = False
        try:
            graph = normalize_spin_graph(self.editor.value)
            dimension = prod(round(2 * s) + 1 for s in graph["site_spins"])
            if self.solver.value == "ED" and dimension > MAX_DIMENSION:
                too_large = True
                self.size_info.value = f'<b style="color:#b42318">Size: {dimension:,} basis states. This size is not possible with ED in this preview (limit {MAX_DIMENSION}). Try DMRG using the solver selector.</b>'
            elif self.solver.value == "ED":
                self.size_info.value = (
                    f"ED size: {dimension:,} basis states (limit {MAX_DIMENSION})."
                )
            else:
                self.size_info.value = f"Full Hilbert dimension: {dimension:,}. DMRG uses an MPS and does not allocate this full matrix. Order and convergence settings affect cost and accuracy."
        except (ValueError, TypeError):
            self.size_info.value = "Review the missing or invalid graph values before solving."
        pending = hasattr(self, "graph_text") and self.graph_text.pending
        self.solve_button.disabled = too_large or self._run is not None or pending
        self.save_model.disabled = self._run is not None or pending

    def _export_model(self, button=None):
        try:
            if self.graph_text.pending:
                raise ValueError(
                    "Apply the graph text draft or use the current graph before exporting."
                )
            from .graph_language import OperatorExpression

            compiler = OperatorExpression(
                self.expression.value, parse_parameters(self.parameters.value)
            )
            payload = {
                "format": "spin-graph-preview-v1",
                "graph": normalize_spin_graph(self.editor.value),
                "hamiltonian": {
                    "expression": compiler.expression,
                    "parameters": compiler.parameters,
                },
                "solver": self.solver.value,
                "dmrg": {
                    "order": self.dmrg_controls.order_value(),
                    "settings": self.dmrg_controls.values(),
                },
            }
            encoded = b64encode(json.dumps(payload, indent=2).encode()).decode("ascii")
            self.download.value = f'<a download="spin-graph-model.json" href="data:application/json;base64,{encoded}">Download graph + Hamiltonian + coefficients</a><p>Export saves the input; choose Solve to check Hermiticity.</p>'
        except (ValueError, TypeError) as error:
            self.download.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    def _import_model(self, change):
        if not self.import_model.value:
            return
        try:
            from .graph_language import OperatorExpression

            content = bytes(self.import_model.value[0]["content"])
            if len(content) > 2_000_000:
                raise ValueError("Model JSON must be smaller than 2 MB.")
            payload = json.loads(content)
            if not isinstance(payload, dict) or payload.get("format") not in (
                "spin-graph-exact-v1",
                "spin-graph-preview-v1",
            ):
                raise ValueError("Use a complete-model JSON exported from this preview.")
            graph = normalize_spin_graph(payload["graph"])
            spec = payload["hamiltonian"]
            parameters = validate_parameters(spec["parameters"])
            compiler = OperatorExpression(spec["expression"], parameters)
            solver = payload.get("solver", "ED")
            if solver not in ("ED", "DMRG"):
                raise ValueError("Unknown solver in model JSON.")
            dmrg = payload.get("dmrg")
            if dmrg is not None:
                from .graph_dmrg import validate_settings
                from .graph_ordering import validate_order

                validate_settings(dmrg["settings"])
                validate_order(dmrg["order"], len(graph["site_spins"]))
            self.editor.set_graph(graph, preserve_layout=True)
            self.expression.value = compiler.expression
            self.parameters.value = "\n".join(
                f"{name} = {value!r}" for name, value in parameters.items()
            )
            self._hamiltonian_changed()
            self.solver.value = solver
            if dmrg is not None:
                for key, value in dmrg["settings"].items():
                    self.dmrg_controls.fields[key].value = value
                self.dmrg_controls.order.value = ", ".join(str(i) for i in dmrg["order"])
            self.status.value = (
                "Complete model imported. Review the drawing, H and coefficients, then solve."
            )
        except (ValueError, TypeError, KeyError) as error:
            self.status.value = f'<b style="color:#b42318">Import: {html.escape(str(error))}</b>'

    def _graph_changed(self, change):
        self.download.value = ""
        physical = any(
            change["old"].get(key) != change["new"].get(key)
            for key in ("site_spins", "exchange_edges")
        )
        if physical:
            if self._run is not None:
                self._cancel_dmrg()
            self.dmrg_controls.reset_for_graph()
        self._update_size()
        # Geometry-only changes do not invalidate physical results.
        if self.result is not None:
            old = self.result["graph"]
            new = change["new"]
            if old.get("site_spins") != new.get("site_spins") or old.get(
                "exchange_edges"
            ) != new.get("exchange_edges"):
                self.result = None
                self.results.clear_output(wait=False)
                self.status.value = "Inputs changed. Solve again to update the results."

    def _site_clicked(self, change):
        if self.result is not None and change["new"] in [value for _, value in self.site.options]:
            self.site.value = change["new"]

    def _solve(self, button=None):
        from .graph_exact import solve_graph

        if self.graph_text.pending:
            self._text_pending_changed()
            return
        if self.solver.value == "DMRG":
            self._start_dmrg()
            return
        self.solve_button.disabled = True
        try:
            result = solve_graph(
                self.editor.value, self.expression.value, parse_parameters(self.parameters.value)
            )
            self.result = result
            self.site.options = [
                (str(i), i) for i in range(1, len(result["graph"]["site_spins"]) + 1)
            ]
            self.site.value = min(
                max(1, self.editor.canvas.selected_site), len(result["graph"]["site_spins"])
            )
            self.status.value = f"E₀ = {result['energies_meV'][0]:.8g} meV · ground degeneracy {result['ground_degeneracy']} · dimension {result['dimension']}"
            self._plot()
        except (ValueError, TypeError) as error:
            self.result = None
            self.results.clear_output(wait=False)
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        finally:
            self._update_size()

    def _set_busy(self, busy):
        self.editor.canvas.read_only = busy
        self.editor.upload.disabled = busy
        self.expression.disabled = self.parameters.disabled = self.solver.disabled = busy
        self.import_model.disabled = busy
        self.graph_text.set_busy(busy)
        self.save_model.disabled = busy or self.graph_text.pending
        for button in self.example_buttons:
            button.disabled = busy
        self.dmrg_controls.set_busy(busy)
        self.solve_button.disabled = busy
        self.stop_button.disabled = not busy

    def _start_dmrg(self):
        from .graph_compile import compile_graph
        from .graph_dmrg import DMRGRun

        if self._run is not None:
            return
        try:
            loop = asyncio.get_running_loop()
            compiled = compile_graph(
                self.editor.value, self.expression.value, parse_parameters(self.parameters.value)
            )
            self._run = DMRGRun(
                compiled, self.dmrg_controls.order_value(), self.dmrg_controls.values()
            )
            self._cancel_requested = False
            self.result = None
            self.results.clear_output(wait=False)
            self._set_busy(True)
            self.status.value = (
                "Preparing the DMRG calculation. Progress will appear after the first sweep."
            )
            self._task = loop.create_task(self._watch_dmrg(self._run))
        except (ValueError, TypeError, RuntimeError, OSError) as error:
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    async def _watch_dmrg(self, run):
        try:
            while run.poll() is None:
                rows = run.progress().get("sweeps", [])
                if rows:
                    row = rows[-1]
                    self.status.value = f"DMRG sweep {row['sweep']}/{run.settings['sweeps']} · E = {row['energy_meV']:.9g} meV · bond {row['max_bond_dimension']} · discarded weight {row['maximum_truncation_error']:.3g}"
                await asyncio.sleep(0.5)
            if self._cancel_requested:
                self.status.value = (
                    "This preview's DMRG process was stopped. Adjust inputs and run again."
                )
            else:
                self.result = run.result()
                self.status.value = f"DMRG energy = {self.result['energy_meV']:.10g} meV · residual {self.result['residual_meV']:.3g} meV · {'diagnostics passed' if self.result['diagnostics_passed'] else 'needs refinement'}"
                self._plot()
        except (ValueError, TypeError, OSError) as error:
            self.result = None
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        finally:
            if run.process.poll() is None:
                run.cancel()
            run.close()
            self._run = None
            self._set_busy(False)
            self._update_size()

    def _cancel_dmrg(self, button=None):
        if self._run is not None:
            self._cancel_requested = True
            self._run.cancel()

    def close(self):
        if getattr(self, "_run", None) is not None:
            self._cancel_dmrg()
        if hasattr(self, "editor"):
            self.editor.close()
        super().close()

    def _plot(self, change=None):
        if self.result is None:
            return
        if self.result.get("solver") == "DMRG":
            from .graph_dmrg_ui import display_dmrg_result

            # Background tasks have no reliable frontend output-message parent.
            # Explicit output state updates work for both live notebooks and nbclient.
            self.results.outputs = ()
            display_dmrg_result(self.result, self.results)
            return
        if self.site.value is None:
            return
        result = self.result
        # Use explicit output state, as for DMRG, so callback parent messages
        # cannot hide the plot or its correlation table.
        self.results.outputs = ()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        gap = result["energies_meV"] - result["energies_meV"][0]
        for energy in gap:
            axes[0].hlines(energy, 0, 1, color="#167a91", alpha=0.6)
        axes[0].set(xticks=[], ylabel="E − E₀ (meV)", title="Full-system energy levels")
        omega, weight = result["transitions"][self.site.value]
        mask = weight > 1e-12
        axes[1].vlines(omega[mask], 0, weight[mask], color="#167a91", linewidth=2)
        axes[1].set(
            xlabel="Excitation energy (meV)",
            ylabel="Transition weight",
            title=f"Local spin spectrum (x+y+z) · site {self.site.value}",
        )
        fig.tight_layout()
        image = BytesIO()
        fig.savefig(image, format="png", dpi=fig.dpi, bbox_inches="tight")
        self.results.append_display_data(Image(data=image.getvalue()))
        plt.close(fig)
        rows = "".join(
            f"<tr><td>{i}–{j}</td><td>{value:.8g}</td></tr>"
            for (i, j), value in result["correlations"].items()
        )
        self.results.append_display_data(
            HTML(
                "<p>Spectrum = Szz + ½(S⁺⁻ + S⁻⁺), including elastic weight at zero energy.</p><table><tr><th>Connection</th><th>⟨Sᵢ·Sⱼ⟩</th></tr>"
                + rows
                + "</table>"
            )
        )
