"""Reusable notebook spin editor and bounded local drawing-to-results workbench."""

import html
import json
from base64 import b64encode
from copy import deepcopy
from pathlib import Path

import anywidget
import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import traitlets
from aiida_itensor_spin.graphs import normalize_spin_graph
from IPython.display import display

from .graph_import import import_cdxml
from .graph_language import DEFAULT_EXPRESSION, parse_parameters, validate_parameters
from .graph_language_help import EXAMPLES, OPERATOR_GUIDE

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


class SpinGraphEditor(ipw.VBox):
    value = traitlets.Dict()

    def __init__(self, value=None):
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
        super().__init__([self.canvas, self.upload, self.review, self.value_table])
        self._review()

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
            self.value = draft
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
        super().__init__(
            [
                ipw.HTML(
                    "<h2>General spin graph — custom Hamiltonian</h2><p>Small-system preview: exact diagonalization at T=0, at most 256 basis states. All degenerate ground states receive equal weight. Uses only this notebook kernel.</p>"
                ),
                self.editor,
                self.guide,
                ipw.HBox(self.example_buttons, layout=ipw.Layout(flex_flow="row wrap")),
                self.expression,
                self.parameters,
                ipw.HTML(
                    "<p>The drawing's export saves the graph only. Export the complete model below to keep H and its coefficients as well.</p>"
                ),
                ipw.HBox([self.save_model, self.import_model]),
                self.download,
                ipw.HBox([self.solve_button, self.status]),
                self.site,
                self.results,
            ]
        )

    def _load_example(self, name):
        self.expression.value, self.parameters.value = EXAMPLES[name]

    def _hamiltonian_changed(self, change=None):
        self.result = None
        self.results.clear_output(wait=False)
        self.download.value = ""
        self.status.value = "Hamiltonian changed. Solve again to update the results."

    def _export_model(self, button=None):
        try:
            from .graph_language import OperatorExpression

            compiler = OperatorExpression(
                self.expression.value, parse_parameters(self.parameters.value)
            )
            payload = {
                "format": "spin-graph-exact-v1",
                "graph": normalize_spin_graph(self.editor.value),
                "hamiltonian": {
                    "expression": compiler.expression,
                    "parameters": compiler.parameters,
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
            if not isinstance(payload, dict) or payload.get("format") != "spin-graph-exact-v1":
                raise ValueError("Use a complete-model JSON exported from this preview.")
            graph = normalize_spin_graph(payload["graph"])
            spec = payload["hamiltonian"]
            parameters = validate_parameters(spec["parameters"])
            compiler = OperatorExpression(spec["expression"], parameters)
            self.editor.value = graph
            self.expression.value = compiler.expression
            self.parameters.value = "\n".join(
                f"{name} = {value!r}" for name, value in parameters.items()
            )
            self._hamiltonian_changed()
            self.status.value = (
                "Complete model imported. Review the drawing, H and coefficients, then solve."
            )
        except (ValueError, TypeError, KeyError) as error:
            self.status.value = f'<b style="color:#b42318">Import: {html.escape(str(error))}</b>'

    def _graph_changed(self, change):
        self.download.value = ""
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

        self.solve_button.disabled = True
        try:
            result = solve_graph(
                self.editor.value, self.expression.value, parse_parameters(self.parameters.value)
            )
            self.result = result
            self.site.options = [
                (str(i), i) for i in range(1, len(result["graph"]["site_spins"]) + 1)
            ]
            self.status.value = f"E₀ = {result['energies_meV'][0]:.8g} meV · ground degeneracy {result['ground_degeneracy']} · dimension {result['dimension']}"
            self._plot()
        except (ValueError, TypeError) as error:
            self.result = None
            self.results.clear_output(wait=False)
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        finally:
            self.solve_button.disabled = False

    def _plot(self, change=None):
        if self.result is None or self.site.value is None:
            return
        result = self.result
        with self.results:
            self.results.clear_output(wait=True)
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
            display(fig)
            plt.close(fig)
            rows = "".join(
                f"<tr><td>{i}–{j}</td><td>{value:.8g}</td></tr>"
                for (i, j), value in result["correlations"].items()
            )
            display(
                ipw.HTML(
                    "<p>Spectrum = Szz + ½(S⁺⁻ + S⁻⁺), including elastic weight at zero energy.</p><table><tr><th>Connection</th><th>⟨Sᵢ·Sⱼ⟩</th></tr>"
                    + rows
                    + "</table>"
                )
            )
