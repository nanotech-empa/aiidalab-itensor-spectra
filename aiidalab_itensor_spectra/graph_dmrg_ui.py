"""DMRG controls, ordering review and convergence presentation for the prototype."""

import html
import json
from base64 import b64encode
from io import BytesIO

import ipywidgets as ipw
import matplotlib.pyplot as plt
from IPython.display import HTML, Image

from .graph_compile import compile_graph
from .graph_dmrg import DEFAULT_DMRG, validate_settings
from .graph_ordering import optimize_order, validate_order


class DMRGControls(ipw.VBox):
    def __init__(self, graph, expression, parameters, on_change):
        self.graph_getter, self.expression_getter, self.parameters_getter = (
            graph,
            expression,
            parameters,
        )
        self.on_change = on_change
        self.proposal = None
        self.order = ipw.Text(description="MPS order", layout=ipw.Layout(width="100%"))
        self.optimize = ipw.Button(
            description="Suggest better order", icon="sort", layout=ipw.Layout(width="auto")
        )
        self.apply = ipw.Button(
            description="Apply proposed order", disabled=True, layout=ipw.Layout(width="auto")
        )
        self.reset = ipw.Button(description="Original order", layout=ipw.Layout(width="auto"))
        self.order_info = ipw.HTML()
        self.optimize.on_click(self._suggest)
        self.apply.on_click(self._apply)
        self.reset.on_click(self._reset)
        self.order.observe(self._changed, names="value")
        self.fields = {
            "sweeps": ipw.BoundedIntText(value=12, min=4, max=40, description="Sweeps"),
            "max_bond": ipw.BoundedIntText(value=256, min=4, max=512, description="Bond cap"),
            "cutoff": ipw.FloatText(value=1e-10, description="Cutoff"),
            "energy_tolerance_meV": ipw.FloatText(value=1e-8, description="ΔE (meV)"),
            "residual_tolerance_meV": ipw.FloatText(value=1e-5, description="Residual (meV)"),
            "initial_bond": ipw.BoundedIntText(value=4, min=1, max=16, description="Initial bond"),
            "krylov_dimension": ipw.BoundedIntText(
                value=5, min=3, max=20, description="Krylov size"
            ),
            "seed": ipw.BoundedIntText(
                value=DEFAULT_DMRG["seed"], min=0, max=2**31 - 1, description="Seed"
            ),
            "timeout_seconds": ipw.BoundedIntText(
                value=600, min=30, max=1800, description="Budget (s)"
            ),
        }
        for field in self.fields.values():
            field.style.description_width = "115px"
            field.observe(self._changed, names="value")
        self.schedule = ipw.HTML()
        settings = ipw.Accordion(
            [ipw.VBox([*self.fields.values(), self.schedule])], selected_index=0
        )
        settings.set_title(0, "DMRG starting parameters — editable")
        guide = ipw.HTML("""<details><summary><b>DMRG guide: convergence, ordering and limits</b></summary>
<p>This mode searches for one ground-state candidate at T=0, without fixing Sz. It supports the same Hamiltonian language as ED. This first version returns energy, local magnetizations, drawn-pair correlations, entanglement and convergence diagnostics. Excitation spectra are a later step.</p>
<p><b>Ordering matters.</b> MPS order lists the original site labels from left to right in the tensor network; it does not change the drawing or Hamiltonian. The optimizer uses the actual compiled interactions, including explicit terms outside the drawing. It tries multiple graph traversals and local swaps, minimizing the sum of weighted interaction spans. Weights use absolute coefficients times normalized local Frobenius norms. Cut weights are also reported. This heuristic does not minimize entanglement directly or guarantee faster convergence. Compare the suggested order with the original when a model is difficult.</p>
<p><b>Starting parameters.</b> The bond cap grows gradually from 16 toward your chosen cap; its final value is repeated for remaining sweeps. Noise is 10⁻⁶, 10⁻⁷, 10⁻⁸, then zero. These are starting values, not an accuracy guarantee. The cutoff is a truncation control, not a bound on observable errors. Increase the cap and sweeps, tighten the cutoff, and repeat with a different seed or order until energies and observables are stable.</p>
<p><b>Diagnostics.</b> The final two sweep energy changes must meet ΔE, and the energy residual √(⟨H²⟩−⟨H⟩²) must meet its own tolerance. A small residual identifies an approximate eigenstate, which might still be an excited state. We also report discarded weight, bond-cap saturation and entropy. Passing these checks is evidence, not proof, of ground-state convergence. For small systems compare the energy with ED.</p>
<p><b>Degeneracy.</b> DMRG returns one candidate state; it does not establish ground-state degeneracy or average the complete manifold as ED does. Local magnetizations and correlations can differ between degenerate states.</p>
<p><b>Local preview limits.</b> One DMRG process at a time, one Julia/BLAS thread, up to 128 sites, bond cap 512, 40 sweeps and 30 minutes. A conservative tensor-storage estimate must also fit 1024 MiB; this estimate is not a peak-memory guarantee and Julia/runtime overhead is additional. These limits protect the shared notebook environment; dedicated compute deployment is a separate step. Dense connectivity and strong entanglement can remain expensive. There is a Stop button for this preview process. No AiiDA submission or daemon change occurs.</p>
<p><a href="https://docs.itensor.org/ITensorMPS/stable/faq/DMRG.html" target="_blank">ITensor convergence guidance</a></p></details>""")
        super().__init__(
            [
                guide,
                self.order,
                ipw.HBox([self.optimize, self.apply, self.reset]),
                self.order_info,
                settings,
            ]
        )
        self.reset_for_graph()
        self._schedule()

    def values(self):
        return {key: field.value for key, field in self.fields.items()}

    def order_value(self):
        try:
            order = [int(value.strip()) for value in self.order.value.split(",")]
        except ValueError as error:
            raise ValueError(
                "MPS order must contain comma-separated original site labels."
            ) from error
        return validate_order(order, len(self.graph_getter()["site_spins"]))

    def _schedule(self):
        try:
            values = validate_settings(self.values())
            schedule = ", ".join(str(i) for i in values["maxdim_schedule"])
            self.schedule.value = (
                f"<p>Bond caps per sweep: {schedule}. Noise ends after sweep 3.</p>"
            )
        except ValueError as error:
            self.schedule.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'

    def _changed(self, change):
        if hasattr(self, "fields"):
            self._schedule()
        self.on_change(change)

    def reset_for_graph(self):
        size = len(self.graph_getter().get("site_spins", []))
        self.proposal = None
        self.apply.disabled = True
        self.order_info.value = "Order affects numerical cost. Original site labels are preserved."
        try:
            self.order_value()
        except ValueError:
            self.order.value = ", ".join(str(i) for i in range(1, size + 1))

    def _reset(self, button=None):
        self.order.value = ", ".join(
            str(i) for i in range(1, len(self.graph_getter()["site_spins"]) + 1)
        )
        self.proposal = None
        self.apply.disabled = True
        self.order_info.value = "Using original site order."

    def _suggest(self, button=None):
        self.optimize.disabled = True
        try:
            compiled = compile_graph(
                self.graph_getter(), self.expression_getter(), self.parameters_getter()
            )
            self.proposal = optimize_order(compiled, self.order_value())
            before, after = self.proposal["before"], self.proposal["after"]
            order = ", ".join(str(i) for i in self.proposal["order"])
            self.order_info.value = f"<p>Proposed order: <b>{order}</b><br>Weighted span: {before['weighted_span']:.6g} → {after['weighted_span']:.6g}; maximum cut weight: {before['maximum_cut_weight']:.6g} → {after['maximum_cut_weight']:.6g}.<br>Heuristic improvement only; apply explicitly to use this order.</p>"
            self.apply.disabled = False
        except (ValueError, TypeError) as error:
            self.proposal = None
            self.apply.disabled = True
            self.order_info.value = f'<b style="color:#b42318">{html.escape(str(error))}</b>'
        finally:
            self.optimize.disabled = False

    def _apply(self, button=None):
        if self.proposal is not None:
            order = self.proposal["order"]
            self.order.value = ", ".join(str(i) for i in order)
            self.apply.disabled = True

    def set_busy(self, busy):
        self.order.disabled = busy
        for field in self.fields.values():
            field.disabled = busy
        self.optimize.disabled = self.reset.disabled = busy
        self.apply.disabled = busy or self.proposal is None


def display_dmrg_result(result, output):
    rows = result.get("sweeps", [])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    if rows:
        sweeps = [row["sweep"] for row in rows]
        axes[0, 0].plot(sweeps, [row["energy_meV"] for row in rows], "o-")
        axes[0, 1].semilogy(
            sweeps[1:], [max(row["delta_energy_meV"], 1e-16) for row in rows[1:]], "o-"
        )
        axes[0, 1].axhline(result["settings"]["energy_tolerance_meV"], color="gray", linestyle="--")
        axes[1, 0].plot(sweeps, [row["max_bond_dimension"] for row in rows], "o-")
        axes[1, 0].plot(
            sweeps, result["settings"]["maxdim_schedule"][: len(rows)], "--", label="cap"
        )
        axes[1, 0].legend()
    axes[0, 0].set(xlabel="Sweep", ylabel="Energy (meV)", title="Ground-state candidate")
    axes[0, 1].set(xlabel="Sweep", ylabel="|ΔE| (meV)", title="Energy changes")
    axes[1, 0].set(xlabel="Sweep", ylabel="Bond dimension", title="MPS size")
    axes[1, 1].plot(range(1, len(result["order"])), result["entanglement_entropy_nats"], "o-")
    axes[1, 1].set(
        xlabel="Cut in MPS order", ylabel="Entropy (nats)", title="Entanglement along chosen order"
    )
    fig.tight_layout()
    image = BytesIO()
    fig.savefig(image, format="png", dpi=120, bbox_inches="tight")
    output.append_display_data(Image(data=image.getvalue()))
    plt.close(fig)
    status = (
        "Diagnostics passed; verify with larger caps and another seed."
        if result["diagnostics_passed"]
        else "Diagnostics need refinement; increase resources or revise the starting state/order."
    )
    warning = (
        "The final bond cap was reached. Check whether increasing it changes the result."
        if result["bond_cap_hit"]
        else "The final bond cap was not reached."
    )
    mags = "".join(
        f"<tr><td>{r['site']}</td><td>{r['Sx']:.7g}</td><td>{r['Sy']:.7g}</td><td>{r['Sz']:.7g}</td></tr>"
        for r in result["magnetization"]
    )
    correlations = "".join(
        f"<tr><td>{r['i']}–{r['j']}</td><td>{r['dot']:.8g}</td></tr>"
        for r in result["correlations"]
    )
    report = b64encode(json.dumps(result, indent=2).encode()).decode("ascii")
    history = "".join(
        f"<tr><td>{r['sweep']}</td><td>{r['energy_meV']:.10g}</td><td>{r['delta_energy_meV']:.3g}</td><td>{r['max_bond_dimension']}</td><td>{r['maximum_truncation_error']:.3g}</td></tr>"
        for r in rows
    )
    summary = f"""<p><b>{status}</b> {warning}</p>
<p>Energy variance: {result["energy_variance_meV2"]:.5g} meV²; residual: {result["residual_meV"]:.5g} meV (target {result["settings"]["residual_tolerance_meV"]:.5g}).
Energy-change check: {"passed" if result["energy_stable"] else "not passed"}; residual check: {"passed" if result["residual_ok"] else "not passed"}.
Calculation: {result["elapsed_seconds"]:.1f} s; total including Julia startup: {result["wall_elapsed_seconds"]:.1f} s; MPO bond dimension: {result["mpo_bond_dimension"]}.</p>
<p>Conservative tensor-storage estimate: {result["resource_estimate"]["working_storage_estimate_MiB"]:.1f} MiB (Julia/runtime overhead is additional).</p>
<p>One state is returned. Ground-state degeneracy and a manifold average have not been established. Excitation spectra are not computed in this DMRG stage.</p>
<details><summary>Sweep-by-sweep diagnostics</summary><table><tr><th>Sweep</th><th>E (meV)</th><th>|ΔE| (meV)</th><th>Max bond</th><th>Max discarded weight</th></tr>{history}</table></details>
<table><tr><th>Original site</th><th>⟨Sx⟩</th><th>⟨Sy⟩</th><th>⟨Sz⟩</th></tr>{mags}</table>
<table><tr><th>Drawn pair</th><th>⟨Sᵢ·Sⱼ⟩</th></tr>{correlations}</table>
<p><a download="dmrg-report.json" href="data:application/json;base64,{report}">Download full convergence report</a></p>
<details><summary>Reproducibility and saved state</summary><p>MPS order (original labels): {html.escape(str(result["order"]))}. Settings, sweep diagnostics, interaction-span metrics and library versions are included in the report. The input, log and candidate MPS checkpoint are saved in {html.escape(result["directory"])}.</p></details>"""
    output.append_display_data(HTML(summary))
