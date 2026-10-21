# AiiDAlab ITensor spin spectra

A compact AiiDAlab application for the validated aiida-itensor-spin
WorkChains. Scientific CalcJobs, parsers, Julia code, checkpointing, and restart
logic remain in the backend package.

The interface provides:

- the original spin-1 chain with one spin-1/2 impurity;
- a general nearest-neighbour isotropic Heisenberg chain with per-site integer
  or half-integer spins and per-bond exchange couplings;
- automatic derivation and multi-selection of physically allowed total-Sz
  sectors;
- a two-stage, provenance-preserving sector-ensemble WorkChain that first
  DMRG-scans all requested sector energies and then runs Chebyshev spectra only
  for global/near-degenerate ground-state sectors, with global node and
  concurrency ceilings;
- compact search over single-sector and ensemble parents, with a one-click continuation action for interrupted spectra that have preserved remote checkpoints;
- a result viewer with the complete sector-energy table plus switches between
  the automatically selected sector spectra, plots, and task timings.

For the zero-field isotropic mixed-spin model, the form explains that positive
and negative sectors are spin-inversion partners and offers a nonnegative-sector
shortcut. The backend records every explicitly selected sector scan; sectors
outside max(k_B*T/5, the DMRG energy precision) of the global minimum are shown
as energy-only results instead of being silently removed.

The four entry notebooks are submit.ipynb, search.ipynb, restart.ipynb, and view.ipynb. The restart page exposes the early-stop safety margin and total node-hour ceiling, inventories immutable remote checkpoints through a provenance-recorded CalcJob, recomputes the resource layout from measured progress, and submits an official continuation WorkChain.
Compatible ground-state/spectral Code pairs are discovered by entry point,
computer, and matching version suffix; neither localhost nor Daint Code UUIDs
are hard-coded.

The viewer summarizes the stored model inputs, including every site spin S and
nearest-neighbour exchange J, and exposes exact input values in an expandable
section. Task diagnostics combine timings with peak measured MPS bond dimensions,
requested caps and truncation warnings. Legacy runs without bond telemetry are
explicitly marked "not recorded"; a configured cap is never shown as a measurement.

The spin-chain code is adapted from work by Gonçalo Catarina
([@GCatarina](https://github.com/GCatarina)).

## Manual qualification

See [the local GUI guide](docs/testing/localhost.md), including its exact
source/runtime admission and feature-specific scientific checks.
## General spin graph development preview

Open `graph-preview.ipynb` in a **fresh kernel** and run its cells. It imports the
separate graph development checkouts through that kernel's Python path. It does
not install packages, load an AiiDA profile, submit calculations, restart the
daemon, or change any existing Code. The production app remains unchanged.

The canvas supports adding, dragging, selecting and deleting spins, connecting
arbitrary pairs, editing S and J, undo, and graph JSON export/import. J is in meV;
positive J is antiferromagnetic in H = Σ J_ij S_i·S_j. Coordinates are presentation
only; crossing lines do not imply another site. Exported site order is the solver
order and is preserved explicitly. Automatic ordering optimization is future work.

**Solve small graph** uses exact diagonalization at zero temperature, up to 256
basis states. It includes the full degenerate ground manifold with equal weights
and the full Hilbert space. Results show energy levels, local x+y+z transition weights
(including elastic weight), and exchange-pair correlations. Clicking a dot selects
its site spectrum. Changing physical inputs invalidates old results; rearranging
coordinates does not. This preview is distinct from the finite-temperature
low-energy-manifold approximation used by the tensor-network workflow.

The preview now has a custom **H =** expression field, named coefficients, and an
expandable **Operator language guide** beside loadable examples. For example:

```text
sum_edges(J * dot(i,j) + K * dot(i,j)**2)
```

Set `K = 0.2` in the coefficient field (meV). `J` is taken from each drawn
connection; `K` is uniform over all connections. For the alternative
`J[dot + beta*dot²]` convention, use `J*beta` in place of `K` and define
dimensionless `beta`. The guide covers site labels, spin components, raising and
lowering operators, ordered products, powers, sums, constants, units, and errors.
Other loadable examples cover XXZ and single-ion anisotropy with a transverse field.
Use spin 1 or higher to explore an independent biquadratic interaction.

The restricted parser never executes Python. It accepts only documented operator
arithmetic, checks Hermiticity, and uses full-space diagonalization without assuming
conservation of Sz. The complete-model export/import preserves the graph,
expression and named coefficients together; the canvas export contains the drawing
only. Custom expressions remain confined to this local preview and have no
tensor-network submission adapter. Physics review with Gonçalo is still required
before production use.

CDXML import accepts one explicit node/bond fragment. Standard external CDXML DTD
headers are stripped without retrieval; entities/internal DTDs are rejected. Node
labels `S=1/2` (or a `Spin` attribute) and explicit bond `J_meV` attributes or attached
`J=...` labels are recognized. Unspecified S/J values remain unset for review;
chemical elements, bond orders and distances never supply physics defaults.
Nested fragments, repeat units and free graphical strokes require manual expansion
or editing. `examples/spin-triangle.cdxml` demonstrates the constrained convention.

The new `General spin graph — Heisenberg` model is also registered in the regular
submission/result interfaces. Existing Code pairs are blocked for this model;
a future tensor-network deployment must explicitly declare `supports_spin_graph`.
No graph Code has been registered and the shared daemon has not been reloaded.
The optional `graph` extra declares the new canvas dependency, `anywidget`; it is
already available in the preview environment and was not installed by this task.

Validation includes analytic dimer/triangle results, local spectral sum rules,
CDXML review behavior, fresh-kernel notebook execution, browser editing interactions
and companion Julia graph checks. The current container has Python 3.12.11,
AiiDA 2.8.0, AiiDAlab 26.5.2, ipywidgets 8.1.8 and anywidget 0.9.21. It has been left
untouched to protect production. This is not modern-platform qualification:
release validation still needs AiiDA >=2.9.2 and AiiDAlab >=26.9.0, a graph-capable
runtime deployment, and submission through the actual app/daemon on that stack.
