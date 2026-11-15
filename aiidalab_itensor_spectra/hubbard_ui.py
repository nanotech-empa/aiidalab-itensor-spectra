"""Hubbard authoring and local ED/DMRG in the normal Model Hamiltonians app."""

import asyncio
import html
import json
from base64 import b64encode
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import anywidget
import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import traitlets
from IPython.display import HTML, Image

from . import hubbard
from .graph_layout import arrange_graph
from .graph_ordering import optimize_support_order, validate_order
from .hubbard_dmrg import DEFAULTS, HubbardDMRGRun, resource_estimate, validate_settings
from .notebook_layout import FULL_PAGE_STYLE

GUIDE = """<details><summary><b>Hubbard guide — states, signs, units and text examples</b></summary>
<p>Each orbital has four states: empty, ↑, ↓ and ↑↓. All energies here are in <b>eV</b>.
H = −Σᵢⱼσ tᵢⱼ(c†ᵢσcⱼσ + c†ⱼσcᵢσ) + Σᵢ[Uᵢnᵢ↑nᵢ↓ + εᵢnᵢ] + ΣᵢⱼVᵢⱼnᵢnⱼ.
Each undirected pair is counted once. Positive t gives a negative hopping matrix element.
V multiplies unshifted nᵢnⱼ, without subtracting a neutral background. Hopping and V can join different sets of pairs; drawing a crossing does not create an orbital.</p>
<pre>chain 4 t=1 U=4 V=1
electrons 4
Sz 0
site 2 U=5 epsilon=0.2
bond 1 3 t=0.2
bond 2 4 V=0.3
remove 1 2 V</pre>
<p>Use one <code>chain L t=... U=... [V=...] [boundary=periodic]</code> declaration, or <code>sites L U=...</code> followed by explicit bonds. Later <code>bond i j t=... V=...</code> commands set either or both quantities; omitted quantities are preserved. Numbers, fractions and # comments are accepted; text never executes code. Electron number and Sz must define integer N↑=(N+2Sz)/2 and N↓=(N−2Sz)/2 between 0 and L.</p>
<p><b>ED</b> uses an independent occupation basis and averages all degenerate ground states within the selected sector. <b>DMRG</b> uses native fermionic Electron sites and conserves electron number and Sz, returning one candidate state. Both report original orbital labels. A small residual identifies an approximate eigenstate; compare larger bond caps and different starts to establish the ground state.</p>
<p><b>Ordering</b> changes the MPS representation, including the fermionic signs required by that representation. The suggestion uses the actual hopping and V graph. Its heuristic minimizes weighted interaction span; it does not guarantee the fastest calculation. Drawing arrangement changes coordinates only.</p>
<p><b>DMRG controls</b>: Max sweeps is an upper limit. The bond cap grows from 16, 32, 64… toward the selected cap. Convergence is checked every sweep; energy, total spin and truncation must stabilize over two consecutive changes. A candidate checkpoint is saved after each complete sweep; restart from it is not yet exposed in the GUI. Residual is √(⟨H²⟩−⟨H⟩²). Cutoff controls truncation and does not bound observable errors. Local runs share a single-process lock with the spin preview, use one Julia/BLAS thread, and have a conservative 1024 MiB tensor-storage guard plus a time budget. No scheduler submission occurs.</p>
<p><b>Phenalenyl reference</b>: Catarina et al., Nano Letters 24, 12536 (2024), DOI 10.1021/acs.nanolett.4c03518. Site labels and paper order follow SI Figure S10; hoppings follow SI S10–S18, with UI t equal to minus the signed matrix element. U=7.29 eV and V₁=2.916 eV on the 31 carbon nearest-neighbour pairs. The four additional tₐ/tᵦ links carry hopping only. Published gaps of about 47, 33 and 17 meV at 0°, 19° and 32° are <b>reference targets</b>, not calculated results of this app. The paper used bond dimensions up to about 5000; local preview caps may not converge this reference. No automatic enlargement of local limits occurs.</p>
</details>"""


class HubbardCanvas(anywidget.AnyWidget):
    _esm = Path(__file__).parent / "static" / "hubbard_graph.js"
    value = traitlets.Dict().tag(sync=True)
    read_only = traitlets.Bool(False).tag(sync=True)
    auto_arrange = traitlets.Bool(True).tag(sync=True)
    layout_request = traitlets.Int(0).tag(sync=True)


class HubbardWorkbench(ipw.VBox):
    def __init__(self):
        self._closed, self._syncing, self._applying, self._preserve_layout = (
            False,
            False,
            False,
            False,
        )
        self._signature, self._pairs, self._proposal = None, set(), None
        self._run, self._task, self._stop = None, None, False
        self.result, self.results_by_sector = None, []
        initial = hubbard.parse_text("chain 2 t=1 U=4 V=1")
        self.canvas = HubbardCanvas(value=initial)
        self.source = ipw.Textarea(layout=ipw.Layout(width="100%", height="210px"))
        self.source.add_class("hubbard-text-source")
        self.apply = ipw.Button(
            description="Apply text to graph",
            button_style="info",
            icon="check",
            layout=ipw.Layout(width="auto"),
        )
        self.current = ipw.Button(
            description="Use current graph", icon="refresh", layout=ipw.Layout(width="auto")
        )
        self.text_status = ipw.HTML()
        self.review = ipw.HTML()
        self.electrons = ipw.BoundedIntText(value=2, min=0, max=256, description="Electrons")
        self.sz = ipw.FloatText(value=0, description="Sz")
        self.half = ipw.Button(description="Half filling", layout=ipw.Layout(width="auto"))
        self.preset = ipw.Dropdown(
            options=[
                ("Hubbard dimer", "dimer"),
                ("Six-orbital ring", "ring"),
                ("Phenalenyl dimer · 0°", "phena0"),
                ("Phenalenyl dimer · 19°", "phena19"),
                ("Phenalenyl dimer · 32°", "phena32"),
            ],
            description="Example",
            layout=ipw.Layout(width="420px"),
        )
        self.load_preset = ipw.Button(description="Load example", layout=ipw.Layout(width="auto"))
        self.upload = ipw.FileUpload(
            accept=".json,.cdxml",
            multiple=False,
            description="Import model / CDXML",
            layout=ipw.Layout(width="auto"),
        )
        self.import_u = ipw.FloatText(value=4, description="Import U (eV)")
        self.import_t = ipw.FloatText(value=1, description="Import t (eV)")
        self.import_v = ipw.FloatText(value=0, description="Import V (eV)")
        self.export = ipw.Button(
            description="Export complete model", icon="download", layout=ipw.Layout(width="auto")
        )
        self.download = ipw.HTML()
        self.solver = ipw.Dropdown(
            options=[("Exact diagonalization (ED)", "ED"), ("DMRG — ground state", "DMRG")],
            description="Solver",
            layout=ipw.Layout(width="400px"),
        )
        self.compare_gap = ipw.Checkbox(
            value=True,
            description="Also calculate singlet–triplet gap (even N, Sz=0)",
            indent=False,
            layout=ipw.Layout(width="auto"),
        )
        self.size_info = ipw.HTML()
        self.order = ipw.Text(
            value="1, 2", description="MPS order", layout=ipw.Layout(width="100%")
        )
        self.suggest = ipw.Button(
            description="Suggest better order", layout=ipw.Layout(width="auto")
        )
        self.apply_order = ipw.Button(
            description="Apply proposed order", disabled=True, layout=ipw.Layout(width="auto")
        )
        self.paper_order = ipw.Button(
            description="Use paper order", disabled=True, layout=ipw.Layout(width="auto")
        )
        self.order_info = ipw.HTML()
        self.fields = {}
        for key, label in (
            ("max_sweeps", "Max sweeps"),
            ("max_bond", "Bond cap"),
            ("cutoff", "Cutoff"),
            ("energy_tolerance_eV", "ΔE (eV)"),
            ("spin_tolerance", "Δ⟨S²⟩"),
            ("residual_tolerance_eV", "Residual (eV)"),
            ("seed", "Seed"),
            ("timeout_seconds", "Budget (s)"),
        ):
            kind = ipw.IntText if type(DEFAULTS[key]) is int else ipw.FloatText
            self.fields[key] = kind(
                value=DEFAULTS[key], description=label, style={"description_width": "120px"}
            )
        self.dmrg_panel = ipw.VBox(
            [
                self.order,
                ipw.HBox(
                    [self.suggest, self.apply_order, self.paper_order],
                    layout=ipw.Layout(flex_flow="row wrap"),
                ),
                self.order_info,
                ipw.Accordion(
                    children=[ipw.VBox(list(self.fields.values()))],
                    titles=["DMRG starting parameters — editable"],
                    selected_index=0,
                ),
            ]
        )
        self.solve_button = ipw.Button(
            description="Solve with ED",
            icon="play",
            button_style="success",
            layout=ipw.Layout(width="220px"),
        )
        self.stop_button = ipw.Button(description="Stop DMRG", icon="stop", disabled=True)
        self.status = ipw.HTML()
        self.status.add_class("hubbard-status")
        self.results = ipw.Output()
        title = ipw.HTML(
            FULL_PAGE_STYLE
            + "<h2>Hubbard / extended Hubbard</h2><p>Ground states, spin and charge correlations, natural occupations and optional singlet–triplet comparison. Define labeled orbitals by text, drawing or carbon CDXML. Energies are in eV; gaps are also reported in meV. This module runs locally and is pending physics review.</p>"
        )
        from .openbis import OpenbisExportPanel, snapshot_arguments

        self.openbis_export = OpenbisExportPanel(
            lambda: snapshot_arguments(
                "hubbard",
                self.results_by_sector if self.result is not None and not self.pending else [],
            )
        )
        super().__init__(
            [
                title,
                ipw.HTML(GUIDE),
                ipw.HBox([self.preset, self.load_preset], layout=ipw.Layout(flex_flow="row wrap")),
                ipw.Accordion(
                    children=[
                        ipw.VBox(
                            [self.source, ipw.HBox([self.apply, self.current]), self.text_status]
                        )
                    ],
                    titles=["Define Hubbard model with text"],
                    selected_index=0,
                ),
                self.canvas,
                ipw.HBox(
                    [self.electrons, self.sz, self.half], layout=ipw.Layout(flex_flow="row wrap")
                ),
                self.review,
                ipw.Accordion(
                    children=[
                        ipw.VBox(
                            [
                                ipw.HTML(
                                    "<p>CDXML: each carbon node becomes one orbital. Non-carbon nodes must be removed first. Chemical bond orders do not determine hopping. Set these defaults, import, then review all parameters.</p>"
                                ),
                                self.import_u,
                                self.import_t,
                                self.import_v,
                                self.upload,
                            ]
                        )
                    ],
                    titles=["Import complete JSON or carbon CDXML"],
                    selected_index=None,
                ),
                self.solver,
                self.compare_gap,
                self.size_info,
                self.dmrg_panel,
                ipw.HBox([self.export], layout=ipw.Layout(flex_flow="row wrap")),
                self.download,
                ipw.HBox([self.solve_button, self.stop_button]),
                self.status,
                self.results,
                self.openbis_export,
            ]
        )
        self.add_class("model-hamiltonians-page")
        self.add_class("hubbard-workbench")
        self.canvas.observe(self._changed, names="value")
        self.canvas.observe(lambda change: self._arrange(), names="layout_request")
        self.source.observe(self._draft_changed, names="value")
        self.electrons.observe(self._sector_changed, names="value")
        self.sz.observe(self._sector_changed, names="value")
        self.apply.on_click(self._apply_text)
        self.current.on_click(lambda button: self._set_text(hubbard.format_text(self.model)))
        self.half.on_click(self._half_fill)
        self.load_preset.on_click(self._load_preset)
        self.upload.observe(self._uploaded, names="value")
        self.export.on_click(self._export)
        self.solver.observe(self._solver_changed, names="value")
        self.suggest.on_click(self._suggest)
        self.apply_order.on_click(self._apply_order)
        self.paper_order.on_click(self._paper_order)
        self.solve_button.on_click(self._solve)
        self.stop_button.on_click(lambda button: self._cancel())
        self.order.observe(self._numerics_changed, names="value")
        self.compare_gap.observe(self._numerics_changed, names="value")
        for field in self.fields.values():
            field.observe(self._numerics_changed, names="value")
        self._applied_source = ""
        self._set_text(hubbard.format_text(initial))
        self._changed({"new": initial})
        self._solver_changed()

    @property
    def model(self):
        return hubbard.normalize_model(self.canvas.value)

    @property
    def pending(self):
        return self.source.value != self._applied_source

    def _set_text(self, source):
        self._syncing = True
        self._applied_source = source
        self.source.value = source
        self._syncing = False
        self.text_status.value = "Text and graph agree."
        self._update()

    def _draft_changed(self, change):
        if self._syncing:
            return
        self.text_status.value = "<b>Draft not applied.</b> Apply text or use the current graph before solving or exporting."
        self._update()

    def _apply_text(self, button=None):
        try:
            model = hubbard.parse_text(self.source.value)
            if len(model["sites"]) == len(self.canvas.value["sites"]):
                model["site_positions"] = deepcopy(self.canvas.value["site_positions"])
            self.set_model(model, preserve_layout=False)
        except ValueError as error:
            self.text_status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    def set_model(self, model, *, preserve_layout=True):
        model = hubbard.normalize_model(model)
        self._applying, self._preserve_layout = True, preserve_layout
        try:
            self.canvas.value = model
            self._changed({"new": self.canvas.value})
            self._set_text(hubbard.format_text(self.model))
        finally:
            self._applying, self._preserve_layout = False, False

    def _changed(self, change):
        try:
            model = hubbard.normalize_model(change["new"])
            pairs = {(e["i"], e["j"]) for key in ("hoppings", "interactions") for e in model[key]}
            added = pairs - self._pairs
            self._pairs = pairs
            if added and self.canvas.auto_arrange and not self._preserve_layout:
                self._arrange()
                return
            signature = json.dumps(
                {
                    key: model[key]
                    for key in ("sites", "hoppings", "interactions", "electrons", "two_sz")
                },
                sort_keys=True,
            )
            if signature != self._signature:
                self._cancel()
                self.result, self.results_by_sector = None, []
                self.results.outputs = ()
                self.download.value = ""
                self._signature, self._proposal = signature, None
                self.apply_order.disabled = True
                try:
                    self._order_value()
                except ValueError:
                    self.order.value = ", ".join(map(str, range(1, len(model["sites"]) + 1)))
                self.order_info.value = ""
            self._syncing = True
            self.electrons.value, self.sz.value = model["electrons"], model["two_sz"] / 2
            self._syncing = False
            self.paper_order.disabled = "paper_order" not in model.get("reference", {})
            if not self.pending or self._applying:
                self._set_text(hubbard.format_text(model))
            else:
                self.text_status.value = "<b>Draft not applied; the drawing changed.</b> Apply the draft or choose Use current graph."
            sites = "; ".join(
                f"{i}: U={s['U_eV']:g}, ε={s['epsilon_eV']:g}"
                for i, s in enumerate(model["sites"], 1)
            )
            edges = "; ".join(f"{e['i']}–{e['j']}: t={e['t_eV']:g}" for e in model["hoppings"])
            interactions = "; ".join(
                f"{e['i']}–{e['j']}: V={e['V_eV']:g}" for e in model["interactions"]
            )
            self.review.value = (
                "<details><summary>Review all orbitals and connections (eV)</summary><p>"
                + html.escape(sites)
                + "</p><p>"
                + html.escape(edges)
                + "</p><p>"
                + html.escape(interactions)
                + "</p></details>"
            )
        except ValueError as error:
            self.review.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        self._update()

    def _arrange(self):
        if self.canvas.read_only:
            return
        try:
            model = self.model
            model["site_positions"] = arrange_graph(hubbard.drawing_graph(model))["site_positions"]
            self.canvas.value = model
        except ValueError as error:
            self.status.value = html.escape(str(error))

    def _sector_changed(self, change):
        if not self._syncing:
            model = deepcopy(self.canvas.value)
            model["electrons"] = self.electrons.value
            if not np.isfinite(self.sz.value) or self.sz.value * 2 != round(self.sz.value * 2):
                self.status.value = "Sz must be an integer or half-integer."
                self.solve_button.disabled = True
                return
            model["two_sz"] = round(self.sz.value * 2)
            self.canvas.value = model

    def _half_fill(self, button):
        model = deepcopy(self.canvas.value)
        model.update(electrons=len(model["sites"]), two_sz=len(model["sites"]) % 2)
        self.canvas.value = model

    def _load_preset(self, button):
        if self.preset.value.startswith("phena"):
            model = hubbard.phenalenyl(int(self.preset.value[5:]))
        else:
            model = hubbard.parse_text(
                "chain 2 t=1 U=4 V=1"
                if self.preset.value == "dimer"
                else "chain 6 t=1 U=4 V=1 boundary=periodic"
            )
        self.set_model(model)
        if "reference" in model:
            # A geometric row order provides a useful independent baseline while
            # physical orbital labels remain those printed in SI Figure S10.
            self.order.value = ", ".join(
                map(
                    str,
                    sorted(
                        range(1, 27),
                        key=lambda i: (
                            model["site_positions"][i - 1][1],
                            model["site_positions"][i - 1][0],
                        ),
                    ),
                )
            )
            self.status.value = "Phenalenyl reference loaded. Drawing-row MPS order is the starting baseline; Use paper order applies SI Figure S10. Published gaps are targets pending convergence."

    def _uploaded(self, change):
        if not self.upload.value:
            return
        try:
            value = self.upload.value
            entry = next(iter(value.values())) if isinstance(value, dict) else value[0]
            content = bytes(entry["content"])
            if len(content) > 2_000_000:
                raise ValueError("Import files must be smaller than 2 MB.")
            if entry["name"].lower().endswith(".cdxml"):
                from .hubbard_import import import_carbon_cdxml

                model = import_carbon_cdxml(
                    content, self.import_u.value, self.import_t.value, self.import_v.value
                )
                self.set_model(model)
                self.status.value = "Carbon orbitals imported with the selected U/t/V defaults. Review every parameter and the electron number before solving."
            else:
                payload = json.loads(content)
                model = payload["model"] if payload.get("format") == "hubbard-model-v1" else payload
                model = hubbard.normalize_model(model)
                order = validate_order(
                    payload.get("order", list(range(1, len(model["sites"]) + 1))),
                    len(model["sites"]),
                )
                settings = validate_settings(payload.get("settings"))
                solver = payload.get("solver", "ED")
                if solver not in {"ED", "DMRG"}:
                    raise ValueError("Unknown solver.")
                self.set_model(model)
                self.order.value = ", ".join(map(str, order))
                for key, field in self.fields.items():
                    field.value = settings[key]
                self.solver.value = solver
                self.compare_gap.value = bool(payload.get("compare_gap", True))
                self.status.value = "Complete Hubbard model imported."
        except (ValueError, TypeError, KeyError) as error:
            self.status.value = f'<b style="color:#b42318">Import: {html.escape(str(error))}</b>'

    def _order_value(self):
        try:
            order = [int(x.strip()) for x in self.order.value.split(",")]
        except ValueError as error:
            raise ValueError(
                "MPS order must contain integer labels separated by commas."
            ) from error
        return validate_order(order, len(self.canvas.value["sites"]))

    def _suggest(self, button):
        try:
            self._proposal = optimize_support_order(
                len(self.model["sites"]),
                hubbard.interaction_supports(self.model),
                self._order_value(),
            )
            before, after = self._proposal["before"], self._proposal["after"]
            self.order_info.value = f"Proposed order: {self._proposal['order']}<br>Weighted span {before['weighted_span']:.4g} → {after['weighted_span']:.4g}; maximum cut weight {before['maximum_cut_weight']:.4g} → {after['maximum_cut_weight']:.4g}. Apply to use it. This is a heuristic, not a runtime guarantee."
            self.apply_order.disabled = False
        except ValueError as error:
            self.order_info.value = html.escape(str(error))

    def _apply_order(self, button):
        if self._proposal:
            self.order.value = ", ".join(map(str, self._proposal["order"]))

    def _paper_order(self, button):
        self.order.value = ", ".join(map(str, self.model["reference"]["paper_order"]))

    def _numerics_changed(self, change):
        if self.result and self.result["solver"] == "DMRG":
            self.result, self.results_by_sector = None, []
            self.results.outputs = ()
        self.download.value = ""
        self._update()

    def _solver_changed(self, change=None):
        self.dmrg_panel.layout.display = "" if self.solver.value == "DMRG" else "none"
        self.stop_button.layout.display = "" if self.solver.value == "DMRG" else "none"
        self._update()

    def _update(self):
        busy = self._run is not None or self._task is not None and not self._task.done()
        blocked = self.pending
        try:
            model = self.model
            dimension = hubbard.sector_dimension(model)
            if self.solver.value == "ED":
                blocked |= dimension > hubbard.ED_LIMIT
                self.size_info.value = (
                    f"Fixed N/Sz sector: {dimension:,} basis states (ED limit {hubbard.ED_LIMIT:,})."
                    + (
                        " <b>This size is not possible with ED here. Try DMRG.</b>"
                        if dimension > hubbard.ED_LIMIT
                        else ""
                    )
                )
            else:
                settings = validate_settings(
                    {key: field.value for key, field in self.fields.items()}
                )
                resources = resource_estimate(model, self._order_value(), settings)
                blocked |= resources["working_storage_estimate_MiB"] > 1024
                self.size_info.value = (
                    f"Fixed N/Sz sector: {dimension:,} states. DMRG conserves N and Sz without building that matrix. Conservative tensor-storage estimate: {resources['working_storage_estimate_MiB']:.0f} MiB / 1024 MiB local budget; runtime overhead is additional."
                    + (
                        " <b>Lower the cap or improve the order.</b>"
                        if resources["working_storage_estimate_MiB"] > 1024
                        else ""
                    )
                )
        except ValueError as error:
            blocked = True
            self.size_info.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        self.solve_button.disabled = busy or blocked
        self.solve_button.description = (
            "Run Hubbard DMRG" if self.solver.value == "DMRG" else "Solve with ED"
        )
        self.export.disabled = busy or blocked and self.pending

    def _set_busy(self, busy):
        self.canvas.read_only = busy
        for widget in [
            self.source,
            self.apply,
            self.current,
            self.electrons,
            self.sz,
            self.half,
            self.load_preset,
            self.preset,
            self.upload,
            self.solver,
            self.compare_gap,
            self.order,
            self.suggest,
            self.apply_order,
            self.paper_order,
            *self.fields.values(),
        ]:
            widget.disabled = busy
        if not busy:
            self.apply_order.disabled = self._proposal is None
            self.paper_order.disabled = "paper_order" not in self.canvas.value.get("reference", {})
        self.stop_button.disabled = not busy
        self._update()

    def _models_to_solve(self):
        model = self.model
        models = [model]
        if self.compare_gap.value:
            if model["electrons"] % 2 or model["two_sz"] != 0:
                raise ValueError(
                    "For a singlet–triplet comparison use even electron number and Sz=0, or uncheck the gap option."
                )
            triplet = hubbard.normalize_model({**model, "two_sz": 2})
            models.append(triplet)
        return models

    def _solve(self, button=None):
        try:
            if self.pending:
                raise ValueError("Apply the pending text before solving.")
            models = self._models_to_solve()
            if self.solver.value == "ED":
                from .hubbard_exact import solve

                self.solve_button.disabled = True
                self.results_by_sector = [solve(model) for model in models]
                self.result = self.results_by_sector[0]
                self._display()
                self._update()
            else:
                asyncio.get_running_loop()
                self._stop = False
                self._task = asyncio.create_task(self._solve_dmrg(models))
                self._set_busy(True)
        except (ValueError, RuntimeError) as error:
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
            self._update()

    async def _solve_dmrg(self, models):
        self.results_by_sector, self.result = [], None
        self.results.outputs = ()
        try:
            order = self._order_value()
            settings = validate_settings({key: field.value for key, field in self.fields.items()})
            for model in models:
                if self._stop:
                    break
                self.status.value = f"Starting isolated fermionic DMRG for Sz={model['two_sz'] / 2:g}. First use may compile Julia methods."
                run = self._run = await asyncio.to_thread(HubbardDMRGRun, model, order, settings)
                if self._stop:
                    run.cancel()
                    break
                while await asyncio.to_thread(run.poll) is None:
                    progress = await asyncio.to_thread(run.progress)
                    rows = progress.get("sweeps", [])
                    if rows:
                        row = rows[-1]
                        self.status.value = f"Sz={model['two_sz'] / 2:g}: sweep {row['sweep']}/{settings['max_sweeps']}, E={row['energy_eV']:.10g} eV, ⟨S²⟩={row['S2']:.6g}, bond={row['max_bond_dimension']}. Checkpoint saved after this sweep."
                    await asyncio.sleep(0.5)
                if self._stop:
                    break
                self.results_by_sector.append(await asyncio.to_thread(run.result))
                self._run = None
            if self._stop:
                self.status.value = "Hubbard DMRG stopped. The last complete sweep checkpoint, if available, remains in the run folder."
            elif self.results_by_sector:
                self.result = self.results_by_sector[0]
                self._display()
        except (ValueError, OSError, RuntimeError) as error:
            self.status.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        finally:
            if self._run:
                self._run.cancel()
            self._run, self._task = None, None
            if not self._closed:
                self._set_busy(False)

    def _cancel(self):
        if self._run or self._task and not self._task.done():
            self._stop = True
            if self._run:
                self._run.cancel()

    def _display(self):
        result = self.result
        self.results.outputs = ()
        primary_ok = result["diagnostics_passed"]
        status = (
            f"E₀ = {result['energy_eV']:.10g} eV · ⟨S²⟩ = {result['S2']:.7g} · {result['solver']}"
        )
        if len(self.results_by_sector) == 2:
            a, b = self.results_by_sector
            gap = 1000 * (b["energy_eV"] - a["energy_eV"])
            spin_ok = abs(a["S2"]) < 1e-3 and abs(b["S2"] - 2) < 1e-3
            converged = all(r["diagnostics_passed"] for r in self.results_by_sector)
            status += f"<br>Sz=1 minus Sz=0 energy difference: {gap:.7g} meV. "
            status += (
                "Spin checks identify a singlet–triplet gap."
                if spin_ok
                else "<b>Spin checks do not identify a clean singlet/triplet pair; inspect ⟨S²⟩.</b>"
            )
            if not converged:
                status += " <b>Convergence checks are incomplete: this gap is provisional.</b>"
        elif not primary_ok:
            status += "<br><b>Convergence checks are incomplete. Increase accuracy and compare starts/orders.</b>"
        self.status.value = status
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        labels = np.arange(1, len(result["density"]) + 1)
        axes[0, 0].plot(labels, result["density"], "o-", label="⟨n⟩")
        axes[0, 0].plot(labels, result["double_occupancy"], "s-", label="Double occupancy")
        axes[0, 0].set(xlabel="Original orbital label", ylabel="Occupation")
        axes[0, 0].legend()
        extent = (0.5, len(labels) + 0.5, 0.5, len(labels) + 0.5)
        image = axes[0, 1].imshow(result["spin_correlations"], origin="lower", extent=extent)
        axes[0, 1].set(title="⟨Sᵢ·Sⱼ⟩", xlabel="Orbital j", ylabel="Orbital i")
        fig.colorbar(image, ax=axes[0, 1])
        density = np.array(result["density"])
        image = axes[1, 0].imshow(
            np.array(result["charge_correlations"]) - np.outer(density, density),
            origin="lower",
            extent=extent,
        )
        axes[1, 0].set(
            title="Connected charge correlations", xlabel="Orbital j", ylabel="Orbital i"
        )
        fig.colorbar(image, ax=axes[1, 0])
        if result["solver"] == "DMRG":
            rows = result["sweeps"]
            axes[1, 1].plot([r["sweep"] for r in rows], [r["energy_eV"] for r in rows], "o-")
            axes[1, 1].set(xlabel="Sweep", ylabel="Energy (eV)", title="Convergence")
        else:
            axes[1, 1].plot(result["natural_occupations"], "o")
            axes[1, 1].set(
                xlabel="Natural orbital index", ylabel="Occupation", title="Natural occupations"
            )
        fig.tight_layout()
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        self.results.append_display_data(Image(data=buffer.getvalue()))
        rows = "".join(
            f"<tr><td>{r['model']['two_sz'] / 2:g}</td><td>{r['energy_eV']:.12g}</td><td>{r['S2']:.7g}</td><td>{r['residual_eV']:.4g}</td><td>{r.get('max_bond_dimension', '—')}</td><td>{r['diagnostics_passed']}</td></tr>"
            for r in self.results_by_sector
        )
        payload = b64encode(json.dumps(self.results_by_sector, indent=2).encode()).decode()
        details = (
            "<table><tr><th>Sz</th><th>E (eV)</th><th>⟨S²⟩</th><th>Residual (eV)</th><th>Max bond</th><th>Diagnostics passed</th></tr>"
            + rows
            + "</table>"
        )
        details += f'<p><a download="hubbard-results.json" href="data:application/json;base64,{payload}">Download full Hubbard results and provenance</a></p>'
        if result["solver"] == "DMRG":
            details += (
                "<p>Original labels are restored in all orbital observables. Bond entropies refer to the chosen MPS order. Candidate checkpoints and logs are retained in "
                + html.escape(result["directory"])
                + ". A passing diagnostic is evidence, not proof, of ground-state convergence.</p>"
            )
        else:
            details += (
                "<p>ED averages degenerate ground states within each selected N/Sz sector.</p>"
            )
        self.results.append_display_data(HTML(details))

    def _export(self, button):
        try:
            if self.pending:
                raise ValueError("Apply the pending draft before exporting.")
            payload = {
                "format": "hubbard-model-v1",
                "model": self.model,
                "order": self._order_value(),
                "settings": validate_settings(
                    {key: field.value for key, field in self.fields.items()}
                ),
                "solver": self.solver.value,
                "compare_gap": self.compare_gap.value,
            }
            encoded = b64encode(json.dumps(payload, indent=2).encode()).decode()
            self.download.value = f'<a download="hubbard-model.json" href="data:application/json;base64,{encoded}">Download complete Hubbard model</a>'
        except ValueError as error:
            self.status.value = html.escape(str(error))

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._cancel()
        if hasattr(self, "canvas"):
            self.canvas.close()
        super().close()
