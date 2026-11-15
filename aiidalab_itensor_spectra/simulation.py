"""One model selector for the existing workflow and local graph solvers."""

import ast
import html

import ipywidgets as ipw

from .graph_language import DEFAULT_EXPRESSION
from .graph_schema import GRAPH_MODEL_IDENTIFIER, normalize_spin_graph
from .hubbard import MODEL_IDENTIFIER as HUBBARD_MODEL_IDENTIFIER
from .models import MIXED_MODEL_IDENTIFIER, MODEL_IDENTIFIER, MODEL_REGISTRY, collect_parameters
from .notebook_layout import FULL_PAGE_STYLE


def graph_from_chain(parameters):
    """Expand existing chain inputs without altering the original calculation."""
    from .graph_text import MAX_SITES, drawing_positions
    from .viewer_details import chain_rows

    rows = chain_rows(parameters, {})
    if not 3 <= len(rows) <= MAX_SITES:
        raise ValueError(
            f"Text/drawing editing currently supports chains of 3–{MAX_SITES} sites. The existing chain workflow still accepts its original size range."
        )
    return normalize_spin_graph(
        {
            "site_spins": [row[1] for row in rows],
            "exchange_edges": [
                {"i": i, "j": i + 1, "J_meV": row[2]} for i, row in enumerate(rows[:-1], 1)
            ],
            "site_positions": drawing_positions(len(rows)),
        }
    )


def chain_from_graph(graph, expression):
    """Allow the existing workflow only for precisely its supported physics."""
    graph = normalize_spin_graph(graph)
    expected = ast.dump(ast.parse(DEFAULT_EXPRESSION, mode="eval"))
    if ast.dump(ast.parse(expression.strip(), mode="eval")) != expected:
        raise ValueError(
            "The chain spectra workflow accepts H = sum_edges(J * dot(i,j)). Use the graph solvers for a custom Hamiltonian."
        )
    size = len(graph["site_spins"])
    edges = {(edge["i"], edge["j"]): edge["J_meV"] for edge in graph["exchange_edges"]}
    if size < 3 or set(edges) != {(i, i + 1) for i in range(1, size)}:
        raise ValueError(
            "The chain spectra workflow requires at least three sites and only open-chain connections 1–2, 2–3, … . Use the graph solvers for other connectivity."
        )
    return graph["site_spins"], [edges[(i, i + 1)] for i in range(1, size)]


class SimulationWidget(ipw.VBox):
    """Keep model-specific state, and instantiate optional tools only when needed."""

    def __init__(self):
        self._closed = False
        self.views = {}
        self.model = ipw.Dropdown(
            description="Model",
            options=[
                (MODEL_REGISTRY[key].label, key)
                for key in (MODEL_IDENTIFIER, MIXED_MODEL_IDENTIFIER)
            ]
            + [
                ("General spin graph / custom Hamiltonian", GRAPH_MODEL_IDENTIFIER),
                ("Hubbard / extended Hubbard", HUBBARD_MODEL_IDENTIFIER),
            ],
            layout=ipw.Layout(width="95%"),
            style={"description_width": "110px"},
        )
        self.model.add_class("model-hamiltonians-selector")
        self.body = ipw.VBox()
        self.status = ipw.HTML()
        self.to_graph = ipw.Button(
            description="Edit this chain as text / drawing", layout=ipw.Layout(width="auto")
        )
        self.to_chain = ipw.Button(
            description="Use this chain for DMRG + spectra", layout=ipw.Layout(width="auto")
        )
        self.to_graph.on_click(self._to_graph)
        self.to_chain.on_click(self._to_chain)
        self.model.observe(self._select, names="value")
        super().__init__(
            [
                ipw.HTML(
                    FULL_PAGE_STYLE
                    + "<h2>Model Hamiltonians</h2><p>Choose a spin or Hubbard model. Define its parameters with the form, text, a drawing or an imported structure. Chain workflows provide restartable AiiDA DMRG and spectra; general spin and Hubbard graphs provide local ED or DMRG.</p>"
                ),
                self.model,
                self.body,
                ipw.HBox([self.to_graph, self.to_chain], layout=ipw.Layout(flex_flow="row wrap")),
                self.status,
            ]
        )
        self.add_class("model-hamiltonians-page")
        self._select()
        from .assistant import create_panel

        self.assistant_panel = create_panel(self)
        self.children = (*self.children, self.assistant_panel)

    def _chain_view(self):
        if "chain" not in self.views:
            from .widgets import SubmissionWidget

            self.views["chain"] = SubmissionWidget()
            self.views["chain"].model.layout.display = "none"
        return self.views["chain"]

    def _graph_view(self):
        if "graph" not in self.views:
            from .graph_editor import GraphWorkbench

            self.views["graph"] = GraphWorkbench()
        return self.views["graph"]

    def _select(self, change=None):
        self.status.value = ""
        graph = self.model.value == GRAPH_MODEL_IDENTIFIER
        hubbard = self.model.value == HUBBARD_MODEL_IDENTIFIER
        if hubbard:
            if "hubbard" not in self.views:
                from .hubbard_ui import HubbardWorkbench

                self.views["hubbard"] = HubbardWorkbench()
            view = self.views["hubbard"]
        elif graph:
            view = self._graph_view()
        else:
            view = self._chain_view()
            view.model.value = self.model.value
        self.body.children = (view,)
        self.to_graph.layout.display = "none" if graph or hubbard else ""
        self.to_chain.layout.display = "" if graph else "none"

    def _to_graph(self, button=None):
        try:
            chain = self._chain_view()
            parameters = collect_parameters(
                chain.model.value, {key: widget.value for key, widget in chain.inputs.items()}
            )
            graph = graph_from_chain(parameters)
            view = self._graph_view()
            if view.graph_text.pending:
                raise ValueError(
                    "Apply the pending graph text or choose Use current graph before replacing that model."
                )
            view.editor.value = graph
            view.expression.value = DEFAULT_EXPRESSION
            view.parameters.value = ""
            self.model.value = GRAPH_MODEL_IDENTIFIER
            self.status.value = "Chain copied to the text/drawing editor. S and J are preserved. Review the local solver controls before running."
        except (ValueError, TypeError) as error:
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    def _to_chain(self, button=None):
        try:
            graph = self._graph_view()
            if graph.graph_text.pending:
                raise ValueError(
                    "Apply the graph text before copying this chain to the spectra workflow."
                )
            spins, couplings = chain_from_graph(graph.editor.value, graph.expression.value)
            self.model.value = MIXED_MODEL_IDENTIFIER
            chain = self._chain_view()
            chain.inputs["site_spins"].value = ", ".join(map(str, spins))
            chain.inputs["couplings_meV"].value = ", ".join(map(str, couplings))
            self.status.value = "Chain copied to the standard DMRG + spectra setup. Review sectors, temperature, numerical settings and execution target, then Submit when ready. No calculation has been submitted."
        except (ValueError, TypeError, SyntaxError) as error:
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if getattr(self, "assistant_panel", None) is not None:
            self.assistant_panel.close()
        if hasattr(self, "model"):
            self.model.unobserve(self._select, names="value")
        for view in getattr(self, "views", {}).values():
            view.close()
        self.views = {}
        super().close()
