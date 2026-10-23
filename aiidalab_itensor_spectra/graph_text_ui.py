"""Text and drawing views of the same graph, with explicit draft application."""

import html
from copy import deepcopy

import ipywidgets as ipw

from .graph_text import CHAIN_EXAMPLE, format_graph_text, parse_graph_text

GUIDE = """<details><summary>Graph text guide — chains, defects and arbitrary connections</summary>
<p>Site numbers start at 1. S is a positive integer or half-integer; J is in meV.
Positive J is antiferromagnetic. Numbers, fractions, scientific notation and # comments are accepted.
Start with exactly one <code>chain N S=... J=...</code> (open by default;
add <code>boundary=periodic</code> for a ring), or <code>sites N S=...</code> for isolated sites.
Then use <code>site i S=...</code>, <code>bond i j J=...</code> to add/replace a coupling,
or <code>remove i j</code> to delete it. Commands run from top to bottom.</p>
<pre>chain 50 S=1/2 J=1
site 25 S=1
bond 24 25 J=0.4
bond 25 26 J=0.4</pre>
<p>Click <b>Apply text to graph</b> to use the draft. Drawing edits update the text when no draft is pending.
<b>Use current graph</b> replaces a pending draft with the current drawing.
This field defines sites and connections; enter H and its coefficients below.
Text contains topology and S/J values; complete-model JSON also saves drawing positions,
Hamiltonian and solver controls. Up to 128 sites in this preview.</p></details>"""


class GraphTextControls(ipw.VBox):
    def __init__(self, editor, on_pending):
        self.editor, self.on_pending = editor, on_pending
        self._updating = False
        self._baseline = format_graph_text(editor.value)
        self.source = ipw.Textarea(
            value=self._baseline,
            layout=ipw.Layout(width="100%", height="180px"),
        )
        self.source.add_class("graph-text-source")
        self.apply = ipw.Button(
            description="Apply text to graph", icon="check", button_style="info"
        )
        self.refresh = ipw.Button(description="Use current graph", icon="refresh")
        self.example = ipw.Button(description="Example: L50 + defect")
        for button in (self.apply, self.refresh, self.example):
            button.layout.width = "auto"
        self.message = ipw.HTML()
        self.apply.on_click(self._apply)
        self.refresh.on_click(self._refresh)
        self.example.on_click(lambda _: setattr(self.source, "value", CHAIN_EXAMPLE))
        self.source.observe(self._edited, names="value")
        editor.observe(self._graph_changed, names="value")
        super().__init__(
            [
                ipw.HTML(GUIDE),
                self.source,
                ipw.HBox(
                    [self.apply, self.refresh, self.example],
                    layout=ipw.Layout(flex_flow="row wrap"),
                ),
                self.message,
            ]
        )

    @property
    def pending(self):
        return self.source.value != self._baseline

    def _edited(self, change=None):
        if self._updating:
            return
        self.message.value = (
            "Draft not applied. Apply text to graph before solving or exporting the complete model."
            if self.pending
            else "Text matches the current graph."
        )
        self.on_pending()

    def _refresh(self, button=None):
        self._updating = True
        try:
            self._baseline = format_graph_text(self.editor.value)
            self.source.value = self._baseline
        finally:
            self._updating = False
        self.message.value = "Text updated from the current graph."
        self.on_pending()

    def _apply(self, button=None):
        try:
            graph = parse_graph_text(self.source.value)
            if len(graph["site_spins"]) == len(self.editor.value.get("site_spins", [])):
                positions = self.editor.value.get("site_positions")
                if positions is not None:
                    graph["site_positions"] = deepcopy(positions)
            self._updating = True
            try:
                self.editor.value = graph
                self._baseline = self.source.value
            finally:
                self._updating = False
            self.message.value = f"Applied: {len(graph['site_spins'])} sites, {len(graph['exchange_edges'])} connections. Review H and the solver below."
        except (ValueError, TypeError) as error:
            self.message.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        self.on_pending()

    def _graph_changed(self, change):
        if self._updating or all(
            change["old"].get(key) == change["new"].get(key)
            for key in ("site_spins", "exchange_edges")
        ):
            return
        if self.pending:
            self._baseline = format_graph_text(change["new"])
            self.message.value = "The graph changed while a text draft is pending. Apply text to graph replaces the graph; Use current graph replaces the draft."
            self.on_pending()
        else:
            self._refresh()

    def set_busy(self, busy):
        for control in (self.source, self.apply, self.refresh, self.example):
            control.disabled = busy
