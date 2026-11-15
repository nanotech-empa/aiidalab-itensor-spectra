# Model Hamiltonians

An AiiDAlab application for spin and Hubbard Hamiltonians. Restartable chain
spectra use the paired aiida-itensor-spin backend; general-spin and Hubbard
workbenches provide bounded local ED and Julia DMRG. Scientific CalcJobs, parsers,
checkpointing and workflow restart logic remain in the backend package.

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

History follows linked adaptive continuations through their `restart_source_uuid`
extra: the original row shows **Continuing** while the continuation is active and
**Recovered** with **Open results** after a successful spectrum is available.
Recovery matching requires the same ground-state UUID and spectral settings;
only the execution-policy keys `kernel_threading_mode` and `blas_threads` are
excluded. The original process retains its own AiiDA state and provenance.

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

## Unified model setup

Open the app's normal **New simulation** page (`submit.ipynb`). Its **Model**
selector now includes the existing impurity/mixed-spin chain workflows and
**General spin graph / custom Hamiltonian** and **Hubbard / extended Hubbard**.
The general-spin workbench provides drawing,
CDXML/JSON import, graph text input, a Hamiltonian expression, and local ED/DMRG.
The chain options retain the existing restartable AiiDA submission path.
Search, restart and scientific viewers keep their existing entry pages.
The simulation, search, restart and results pages expand to their full height;
use the page scrollbar instead of nested notebook output or results-table scrollbars.

**Edit this chain as text / drawing** expands the current chain's actual S/J
values into the graph editor. **Use this chain for DMRG + spectra** copies an
applied, open nearest-neighbour Heisenberg chain back into the established
mixed-spin submission form. Neither action submits a calculation. Review sectors,
temperature, numerical controls and execution settings before clicking Submit.
Custom Hamiltonians, rings and extra connections are rejected by this transfer;
they remain available through the general graph solvers. Pending graph drafts
are preserved until explicitly applied or replaced.

The frontend validates its own graph inputs and works with the currently
installed chain backend. It offers graph AiiDA submission only if that backend
explicitly registers the model and a suitable graph Code is available. This is
separate from the local graph solver, which needs no graph-capable AiiDA Code.

Local general DMRG can use a frozen Julia runtime exported from the backend
repository, independently of the installed workflow package:

```bash
python -m aiidalab_itensor_spectra.model_runtime \
  --source /path/to/aiida-itensor-spin --revision COMMIT \
  --destination /path/to/new/model-runtime --configure
```

This copies four committed Julia/project files and records their SHA256 hashes.
It installs no packages and registers no Codes. Configuration lives in
`~/.config/aiidalab-itensor-spectra/model-runtime.json`; alternatively set
`ITENSOR_MODEL_RUNTIME` to an exported runtime directory. Checksums are verified
before every run, and the revision/hashes are saved with the result. An explicitly
configured runtime that fails validation is never replaced silently. Without
configuration, a backend development checkout containing the general engine can
still be used. The local limits and convergence qualifications below still apply.

The initial development preview preserved the then-installed backend and research
jobs. The complete candidate now pairs the maintained app and backend sources;
installation and manual qualification record their exact revisions and runtime.
Historical research is never resumed by opening the editor. The original graph
notebooks remain development examples; normal use starts in the app.

## Hubbard / extended Hubbard

The normal **New simulation** page also offers **Hubbard / extended Hubbard**.
This local module has its own fermionic ED and DMRG implementation, independent
of the spin-expression compiler and the installed AiiDA backend. It supports real,
spin-independent hopping, site-dependent U and orbital energies, and arbitrary
pairwise density interactions. All parameters are in **eV**:

```text
chain 4 t=1 U=4 V=1
electrons 4
Sz 0
site 2 U=5 epsilon=0.2
bond 1 3 t=0.2
bond 2 4 V=0.3
```

The hopping convention is `-t * (c†i cj + c†j ci)` for each spin, and V multiplies
unshifted `ni*nj`, counting each undirected pair once. Text, the orbital drawing,
complete JSON import/export, and carbon-only CDXML import share one model.
CDXML import uses explicitly selected U/t/V defaults; chemical bond orders do not
set hopping. Review all values and the electron number before solving.

ED is limited to 1024 states in the fixed N/Sz sector. Electron DMRG conserves N
and Sz and reports energy, total spin, local charge/double occupancy, spin/charge
correlations, natural occupations, sweep diagnostics and bond entropy. Optional
Sz=0/Sz=1 calculations estimate a singlet–triplet gap only when the resulting spin
checks identify the states. Incomplete convergence is explicitly labeled.
Checkpoints are saved after complete sweeps; GUI checkpoint restart is future work.

The examples include an analytic two-orbital model and the 26-orbital phenalenyl
dimers from Catarina et al., DOI `10.1021/acs.nanolett.4c03518`. The reference uses
SI Figure S10 labels and ordering, SI S10–S18 hoppings, U=7.29 eV and V=2.916 eV.
**Suggest better order**, **Apply proposed order**, and **Use paper order** permit
comparison of the same physical Hamiltonian in different MPS orders. The paper's
reported gaps are reference targets; loading its preset is not a reproduction.
Its stringent convergence required bond dimensions up to about 5000, exceeding
this shared local preview's cap of 512 and 1024 MiB storage guard. Increase accuracy
only within those guards; a dedicated compute deployment is required for larger runs.
The existing spin runtime, AiiDA Codes, daemon and remote jobs are unchanged.

CLI validation/export never starts a calculation and refuses to overwrite files:

```bash
python -m aiidalab_itensor_spectra.hubbard_cli model.hubbard --output model.json
python -m aiidalab_itensor_spectra.hubbard_cli --preset phena0 --output phena.json
```

## General spin graph development preview

Open `graph-preview.ipynb` in a **fresh kernel** and run its cells. It imports the
separate graph development checkouts through that kernel's Python path. It does
not install packages, load an AiiDA profile, submit calculations, restart the
daemon, or change any existing Code. Ordinary use now starts in the integrated app.

The same workbench is now also available from the normal app. The optional
development notebooks do not replace the ordinary New simulation page.

The canvas supports adding, dragging, selecting and deleting spins, connecting
arbitrary pairs, editing S and J, undo, and graph JSON export/import. J is in meV;
positive J is antiferromagnetic in H = Σ J_ij S_i·S_j. Coordinates are presentation
only; crossing lines do not imply another site. Site labels are preserved explicitly;
DMRG has a separate, editable ordering and an ordering heuristic described below.

The **Define graph with text — chains and defects** panel provides a second view
of the same graph. `model-input-preview.ipynb` is a fresh entry notebook for this
feature; it leaves an existing user's `graph-preview.ipynb` untouched. For example:

```text
chain 50 S=1/2 J=1
site 25 S=1
bond 24 25 J=0.4
bond 25 26 J=0.4
```

This illustrative model has 50 sites, a spin-1 defect at site 25, and weaker
couplings to its two neighbours. It is not the running production L50 input.
Click **Apply text to graph** to use the draft. Drawing edits update the text;
pending drafts are preserved, and solving/exporting is disabled until a draft is
applied or replaced with **Use current graph**. Invalid text leaves the existing
graph intact. **Example: L50 + defect** loads the example without solving it.
The drawing expands vertically to show long chains in folded rows. This layout
does not change site order or infer extra couplings between adjacent rows.

**Arrange graph** spaces the sites using their connectivity and reduces bonds
passing through sites. **Arrange when adding bonds** is enabled by default,
including when applying new connections from text; turn it off to retain a manual
layout. Imported CDXML/JSON positions are preserved. **Undo** restores the previous
drawing, including the connection and layout together after adding a bond.
Arrangement changes only coordinates: S/J values, site labels, solved results
and MPS order stay unchanged. Coupling labels also avoid sites and other labels
where space allows. Dense graphs can still have unavoidable crossings.

Start with one `chain N S=... J=...` (optionally `boundary=periodic`) or
`sites N S=...` for a graph without initial edges. Follow it with `site i S=...`,
`bond i j J=...` to add/replace an exchange, and `remove i j` to delete one.
Commands run in order. Site labels start at 1; J is in meV. Fractions, scientific
notation and `#` comments are accepted; Python and shell commands are not.
All S/J values must be specified before applying. Imported unknown values appear
as `?` in the text and must be replaced. This text language is for spin graphs. Hubbard input has its own parameters
and fermionic compiler in the separate model workbench described above.
H and named coefficients remain in their existing fields below the drawing.
Topology text excludes coordinates; complete-model JSON saves positions as well.

In a notebook, `workbench.load_graph_text(source)` validates and applies graph
text to the existing workbench, retaining H and the selected solver. For actual
command-line input, use the same parser to generate a complete-model JSON:

```bash
python -m aiidalab_itensor_spectra.graph_cli examples/chain50-defect.spin \
  --solver DMRG --output /tmp/chain50-defect.json
```

Import the resulting JSON using **Import complete model**. The CLI validates the
Hamiltonian without building its full matrix and starts no calculation. It uses
standard output when `--output` is omitted and refuses to overwrite existing
files. `--expression 'sum_edges(J*dot(i,j)+K*dot(i,j)**2)' --parameters coefficients.txt`
sets a custom Hamiltonian, using the same safe operator language and coefficient
file syntax as the GUI. The CLI is also usable after package installation; no
installation is needed in this isolated preview.

**Solve with ED** uses exact diagonalization at zero temperature, up to 256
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
arithmetic and checks Hermiticity. ED uses full-space diagonalization without
assuming conservation of Sz. The complete-model export/import preserves the graph,
expression and named coefficients together; the canvas export contains the drawing
only. Custom expressions run through the local graph solvers. Physics review
with Gonçalo is still required before production use.

Choose **Exact diagonalization (ED)** or **DMRG — ground state** from the solver
selector. If ED exceeds 256 basis states, the preview explains the size limit,
disables the ED solve button, and suggests DMRG. It never silently switches solvers.

The general DMRG option compiles the same operator AST into products of single-site
operators, then an ITensor MPO. It never allocates the full Hilbert matrix. A
linearly independent Hermitian local basis allows checking Hermiticity without
assuming Sz or total-spin conservation. Same-site multiplication order is
preserved. The compiler bounds expansion at 20,000 terms and single-site dimension
33. DMRG currently returns one ground-state candidate, drawn-pair correlations,
local magnetizations and entanglement; excitation spectra are deferred. Degenerate
states are not automatically averaged as in ED.

Starting controls are 12 sweeps, bond caps 16/32/64/128/256 (then 256), cutoff
1e-10, energy-change tolerance 1e-8 meV, energy-residual tolerance 1e-5 meV, initial
bond 4 and Krylov dimension 5. Noise is 1e-6/1e-7/1e-8 then zero. These values are
editable starting points, not guarantees of accuracy. The guide explains how to
increase resources and repeat with another seed. The result includes sweep
energies, energy changes, maximum discarded weights and bond dimensions, final
variance/residual, cap-saturation and convergence flags, entropy, library versions,
and a downloadable report. Candidate MPS checkpoints and logs are retained outside
the repositories. A small residual identifies an eigenstate, not necessarily the
ground state; convergence needs comparison of energies and observables.

**Suggest better order** uses the compiled Hamiltonian's interaction supports,
including explicitly entered couplings absent from the drawing. Multi-start
BFS/DFS and bounded local swaps minimize weighted interaction span; weights use
coefficients times normalized local Frobenius norms. Before/after span and cut
metrics are shown. Choose **Apply proposed order** to use it. This is a heuristic,
not an entanglement optimizer or a runtime guarantee. Original site labels and the
drawing stay unchanged; observables map back to the original labels. Complete-model
export/import includes solver choice, order and DMRG controls.

This local preview allows one DMRG process at a time, one Julia/BLAS thread, at most
128 sites, bond cap 512, 40 sweeps and 30 minutes. The Stop button terminates only
its own subprocess. A conservative tensor-storage preflight must fit 1024 MiB
(eight MPS copies, four MPO storage bounds and two bounds on left/right environment
storage). This is not a peak-RSS guarantee; Julia/runtime overhead is additional.
Julia caches and run artifacts use
`~/.cache/itensor-spin-graph-preview/`; the existing package depot is only a fallback
and no packages are installed. Julia is found through `ITENSOR_SPIN_JULIA`, PATH,
or the existing `~/opt/julia-*/bin/julia` installation. No production Code, daemon,
or scheduler is involved. A general-Hamiltonian production submission adapter
remains separate work.

Real Julia checks are reproducible with `python validation/check_general_dmrg.py --output
/path/outside/the/production/tree` and the development backend/app on PYTHONPATH.
They compare energies and unique-ground-state correlations with ED, verify label
mapping under reordering, and include analytic 12-site spin-1 AKLT and 40-site
transverse-field cases beyond the ED preview size limit.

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
unchanged at the environment/backend level to protect production. The frontend-only
integration on `feature/general-spin-graph-ui` retains this existing runtime as a
temporary compatibility window while L50 completes. It does not lower the modern
support targets. This is not modern-platform qualification:
release validation still needs AiiDA >=2.9.2 and AiiDAlab >=26.9.0, a graph-capable
runtime deployment, and submission through the actual app/daemon on that stack.

## Software attribution and scientific acknowledgements

Please credit [aiidalab-itensor-spectra](https://github.com/nanotech-empa/aiidalab-itensor-spectra) and its
[contributors](https://github.com/nanotech-empa/aiidalab-itensor-spectra/graphs/contributors),
and identify the release or immutable commit used. Existing author,
contributor and funding acknowledgements remain authoritative.

This revision has no top-level licence file. Preserve existing source
notices and confirm applicable reuse terms with the maintainers; this
citation guidance does not supply a licence.

For research using this app, acknowledge the [AiiDA team](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiida)
and [AiiDAlab team](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiidalab), and cite the three AiiDA papers
and both AiiDAlab platform papers listed in that guide.

Preserve the existing credit to Gonçalo Catarina and cite the aiida-itensor-spin backend separately. Also follow the citation instructions for the ITensor libraries and scientific methods used by that backend.

The [shared credit guide](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md) keeps software attribution, licence
compliance and scientific citation requests separate. Scientific citation
requests are not additional MIT licence conditions.

## Export to openBIS

Use **Prepare openBIS export** after solving the current model (or, in the
AiiDA results viewer, loading its completed result). This opens the common
openBIS review form for collection, concepts, previews and provenance; only its
explicit export action publishes. Install the companion aiidalab-openbis
version with model-result support and configure the ELN connection first.

Local solutions are recorded as immutable AiiDA snapshots of existing results;
the recording does not claim to execute the solver. Identical results reuse
their UUID. Arrays, diagnostics and units are preserved, while external
checkpoint directories remain references. No missing orbitals, checkpoints or
scientific results are computed or retrieved during export.

See the [shared result mappings](https://github.com/nanotech-empa/aiidalab-openbis/blob/master/docs/simulation_object_types.md#stored-model-and-additional-orca-results).
