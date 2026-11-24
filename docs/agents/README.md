# Helping a user with Model Hamiltonians

Start from `app_get_state` and the visible **Model** selector. Change the model
alone, reread its fields, then use `app_update_draft` with the fresh revision.
The shared chat edits the real form, applies model text, transfers compatible
chains between views, prepares solver/submission actions, and prepares result
export. When the user asks you to fill a form, do the edits; do not stop at a
list of instructions. Ask for missing physical choices, not repeated permission
for already-requested draft work.

`controls` includes labels, option values and option labels. `draft_actions`
lists available edit/apply controls; invoke one with `app_prepare_action` and a
fresh revision. Read the returned graph, pending-text flag and messages: a button
callback returning does not prove application succeeded. `execution_actions`
lists the current solve or submit control. Use `app_review_action`, explain the
model, method and resource budget, then `app_execute_action` presents the user's
execution button. Only an approved action runs; inspect the resulting state.
Draft preparation never implicitly authorizes running a calculation.

## Prepare a spin chain from a request

1. Determine the site count, each site's spin, J values/sign/units, open or periodic
   boundaries, defects and requested observables. Do not infer exchange from a
   drawn distance. Positive J in the Heisenberg convention is antiferromagnetic.
2. For the open nearest-neighbour isotropic DMRG/spectra workflow choose
   **General nearest-neighbour mixed-spin chain**. It also accepts uniform spins.
   Set `site_spins` to a comma-separated spin list and `couplings_meV` to one J
   per adjacent pair. Set the requested allowed sectors. Fill the execution
   controls from actual installed code options and the user's resource budget.
3. For a ring, custom connections or Hamiltonian choose **General spin graph /
   custom Hamiltonian**. Write `graph_text`, then use `apply_model_text` from
   `draft_actions`. For example, an explicitly requested six-site spin-half chain
   with a spin-one defect at site 3 and weaker adjacent bonds can be entered as:

   ```text
   chain 6 S=1/2 J=10
   site 3 S=1
   bond 2 3 J=4
   bond 3 4 J=4
   ```

   These example J values are meV, not a recommended physical protocol. Site
   indices start at 1. `chain N S=... J=... boundary=periodic` creates a ring;
   `sites N S=...` starts disconnected sites; `bond i j J=...` adds/replaces a
   connection and `remove i j` removes one. Enter H in `expression` and named
   coefficients in `parameters`. The default is `sum_edges(J*dot(i,j))`.
4. Read back the applied spins and every edge. Pending or invalid text must be
   resolved before solving. Choose ED or DMRG explicitly. DMRG controls include
   order, sweeps, bond cap, cutoff, energy/residual tolerances, seed and time budget;
   inspect size information and preserve the user's convergence target.
5. `edit_chain_as_graph` exposes a prepared workflow chain in the text/drawing
   view. `use_graph_for_chain_workflow` accepts only supported open, isotropic,
   nearest-neighbour chains. Never remove ring bonds or change H to force transfer.
6. Review and request `solve_model` or `submit_simulation` as appropriate. Inspect
   actual status/results after execution, then follow the result/export steps.

Hubbard models use the same draft/apply flow: edit `source`, use
`apply_model_text`, then inspect graph, electron count, Sz and units. The declared
controls also expose example selection, half filling and ordering operations.
An example or half-filling action is a physical choice; use it only when requested
or agreed. Do not reuse Heisenberg J units/signs as Hubbard hopping conventions.

## Choose the actual workflow

- Standard/mixed chains: configure Physics, Advanced and Execution, the intended
  sectors, configured code pair, threads, concurrency, wall time and total budget.
  Inspect those complete controls, then **Submit simulation** (or the reviewed
  `submit_simulation` chat action) launches the AiiDA
  workflow. Record its UUID and inspect status/reports through the common tools.
- General spin graph: inspect site spins, bonds, coefficients and Hamiltonian
  expression. Apply pending graph text before solving. ED gives small-system
  states/spectra; DMRG gives a ground-state candidate with diagnostics. Use the
  visible solver button or reviewed `solve_model` action after checking
  Hilbert-space size and numerical limits.
- Hubbard/extended Hubbard: apply the model text, check sites, hopping signs,
  interactions, electron count and Sz. If comparing singlet/triplet sectors,
  inspect both saved sector results. Review ordering and DMRG convergence budgets
  before **Solve with ED** or the displayed DMRG action.

Spin-graph/chain energies are meV; Hubbard energies are eV. Preserve explicit
units. Sz does not specify total S, and an allowed sector does not establish the
physical ground state. A completed workflow is not automatically converged.
Inspect bond-dimension/sweep diagnostics and relevant observables. ED ground-state
degeneracy averaging and a single DMRG state are distinct. Do not silently change
the Hamiltonian, sectors, convergence criteria or comparison target to get a pass.

## Inspect, restart and export

Use search.ipynb and view.ipynb to open a stored UUID; restart.ipynb provides the
existing recovery path. Read its inputs/status before continuing. Preserve
checkpoints, source UUIDs and scientific provenance; a browser reload does not
cancel an AiiDA job. Do not kill/restart other work or infer recovery safety from
an old chat message. Shared process-control tools have their own action review.

Local solved graph/Hubbard results offer **Prepare openBIS export** and
`app_prepare_export`. AiiDA workflow export is prepared from its Results view.
The snapshot records the existing solver output, all solved sectors and
convergence diagnostics. External checkpoint paths are references, not copied
files. Abstract models need no fabricated atoms, charge or molecular spin.
Review project/collection and result cards, then **Export** publishes through the
common exporter. Use MODEL_HAMILTONIAN with the explicit Spin Hamiltonian or
Hubbard Hamiltonian subtype and ED/DMRG method; never fall back to
UNCLASSIFIED_SIMULATION for a supported model. The stored graph or spectrum
supplies the default preview. Search openBIS by identifiers and source
UUID, checking model definitions and units before comparing results.


The shared assistant also has the same AiiDA structure/calculation search,
openBIS queries, images and provider web search as the other apps. Use literature
for a requested Hamiltonian or parameter reference, citing the exact source and
units, then fill the model text/fields using this app's tools. This does not
require an atomistic geometry. A chemical sketch alone does not specify numerical
J, hopping or interaction parameters; distinguish sourced values from proposals.

## Direct app destinations

Read `workflow_pages` from `list_apps` and pass the requested key to `open_app`.
Use the returned link directly; do not substitute the default notebook for
another task. A source calculation remains separate from the chosen page.

- `submit`: `submit.ipynb`.
- `results`: `view.ipynb`.
- `restart`: `restart.ipynb`.
- `search`: `search.ipynb`.
