# Model Hamiltonians — local manual GUI qualification

Qualify the complete `nanotech-empa/aiidalab-itensor-spectra` application and
paired `nanotech-empa/aiida-itensor-spin` backend. The selected version includes
the Hamiltonian editor, mixed-spin/sector workflows, general-spin ED/DMRG,
Hubbard/extended-Hubbard ED/DMRG, current results and continuation interfaces.
The earlier chain-only restriction and exposed-parameter inclusion question
are superseded by the user's explicit complete-app decision. This app is
separate from ORCA molecular DMRG. XPS and research continuations are excluded.

## Admission, limits and evidence

Start only after the unified readiness report, PASS installation preflight and
the user's start instruction. Record canonical main heads, actual imported
sources, dependency versions, reviewed candidate exceptions/missing releases,
preflight/source fingerprints, Julia version, committed Project/Manifest and
wrapper hashes, local Code/Computer UUIDs and configured model runtime.
Relevant source changes invalidate affected qualification. Historical L23,
L50 and L101 evidence remains historical; it does not qualify this installation.

The browser operator performs every case through the actual app. Unit tests,
terminal input generation and backend-only execution do not supply a GUI PASS.
Record the exact controls, effective Hamiltonian, solver convention, expected
and observed values, timings/resources/files, downloads, reopening route and
independent audit. Keep functional integration, numerical convergence and
physical checks as separate verdicts. PASS meets the frozen criterion; FAIL
contradicts it; BLOCKED names a prerequisite; SKIPPED names an explicit exclusion.
An unconfigured optional route is not a successful feature test.

Run one native job at a time, including local Julia subprocesses and ORCA,
CP2K/QE, render or helper jobs. Use one CPU thread for these tiny Model cases.
For AiiDA forms explicitly set **GS threads = 1**, **Nodes/sector = 1**, **Total
nodes = 1**, **Parallel sectors = 1**, **Procs/node = 1**, **Threads/proc = 1**,
**Walltime (h) = 0.3333333333** (verify native 1200 s), **Stop early (h) = 0.02**,
**Partition = local**, **Max segments = 1**, **Node-hours cap = 0.5**,
**Failure limit = 0**, **Stall limit = 1**, **Checkpoint every = 10**. Restart
forms use **Max nodes / Max procs/node / Max threads/proc** with the same limits.
Inspect the effective stop interval: 1200 − 72 = 1128 s. The spectral
checkpoint predictor reserves at least 600 s after timing a recurrence
iteration. A 600 s walltime with a 72 s margin cannot complete that recurrence;
use the budget above rather than weakening the checkpoint policy.
For local graph/Hubbard DMRG use **Budget (s) = 600**, at most 12 sweeps and
bond cap 32 initially. Tensor-storage estimates do not bound peak resident RAM.

Allow 1 GiB new files per tiny case and retain at least 6 GiB disk headroom.
Observe actual subprocess count, RAM, disk and progress every 30 s; record maxima
as observed samples, not true peaks. A prepared frozen Julia depot may be
instantiated/precompiled as installation work, but no hidden scientific warm-up
is allowed. Freeze case tolerances before inspecting outputs. Expected tiny
native cost is seconds to a few minutes after compilation, not a benchmark.
Stop the exact owned case on a serious new fault and preserve diagnostics.
Do not kill unrelated or historical paused research. Agree the supported exact-
root AiiDA stop route before submission; local solver **Stop DMRG** controls only
its owned subprocess. Timeout/cancellation/partial data must remain disclosed.

## M00 — Launcher, models and runtime (no solve/submission)

1. Open canonical `submit.ipynb`. Exercise **Model** choices: the impurity
   chain, mixed-spin Heisenberg chain, **General spin graph / custom Hamiltonian**
   and **Hubbard / extended Hubbard**. Each must show its own form/help and retain
   its own draft when switched away and back. Opening a model starts no solver.
2. Inspect chain **Physics**, **Advanced**, **Execution**, parameter explanations
   and centering controls. Change L=3 to 5 and back, with **Keep impurity at the
   middle site** ON. Require one-based impurity index 2 for L=3 and index 3 for
   L=5. Review actual spins and all exchange bonds, not just the label.
3. Require a compatible localhost **Execution target** pair with ground-state
   and spectral-segment entry points, the same reviewed native version and
   computer. A missing pair is BLOCKED; never select a remote substitute.
4. Verify the frozen Julia environment is usable by the app, the local runtime
   manifest matches committed sources, and graph/Hubbard drawing assets load.
   An installed Python package alone does not qualify Julia or the graph widget.
5. Draft-only, inspect malformed spin/index, missing target and nonpositive
   budgets. Never Submit an invalid scientific draft. Record absent diagnostics
   explicitly. Confirm notebook content expands without nested output scrolling.

## M01 — Graph drawing, text, Hamiltonian and model roundtrip (no solve)

1. Select **General spin graph / custom Hamiltonian**. In **Define graph with
   text — chains and defects**, enter `chain 3 S=1/2 J=1`, then **Apply text to
   graph**. Require three spin-half sites and only bonds 1–2 and 2–3, J=1 meV.
2. Move sites, change a spin/bond, add and remove a temporary site/bond and use
   **Arrange graph** and **Arrange when adding bonds**. Review all site indices, spins and exchange values. Coordinates
   change the drawing, not H. Use **Use current graph** to refresh text explicitly.
3. Leave a text draft unapplied. Solving/export must not silently use that draft
   as the graph. Try an out-of-range site, self-edge, invalid spin and an invalid
   operator name separately. Require useful feedback and preservation of the
   last valid model; restore valid text before continuing.
4. Set **H =** `sum_edges(J * dot(i,j))`. Export drawing graph JSON and **Export
   complete model** separately. The latter must retain graph, H and coefficient
   values. Import it through **Import complete model** in a fresh page and
   compare all physical inputs; a graph-only export is not a full-model backup.
5. From an open chain use **Use this chain for DMRG + spectra**, review the
   expanded S/J values and return via **Edit this chain as text / drawing**.
   A ring, extra edge or custom H must be rejected by this chain bridge without
   altering the graph; supported local graph solving remains available.
6. Exercise actual CDXML import using a tiny locally saved supported fixture.
   Review atom-to-site mapping, bonds and assigned S/J. If no suitable fixture is
   available, mark this import branch BLOCKED instead of claiming JSON covers it.

## M02 — General-spin ED, operators, units and degeneracy

1. Apply `chain 2 S=1/2 J=1`, default H, **Solver = Exact diagonalization (ED)**,
   then **Solve small graph** once. No AiiDA/native job is expected. Require
   levels −0.75 meV (singlet) and +0.25 meV (triplet), gap 1 meV, correlation
   ⟨S1·S2⟩=−0.75 and per-site integrated x+y+z weight S(S+1)=0.75, with the
   exported convention. Freeze energy tolerance 1e-10 meV for this ED case.
2. Select both **Spectrum at site** values. Require identical symmetry-related
   spectra with excitation at 1 meV. Check elastic contribution, units and raw
   level weights, not just plotted broadening. ED averages the entire degenerate
   ground manifold at T=0; it does not silently select one arbitrary vector.
3. Set J=−1 in the text and solve separately. Require triplet ground −0.25 meV
   and singlet +0.75 meV, with the threefold ground average and elastic weight
   handled according to the stated convention. Preserve both exported models.
4. Apply `chain 2 S=1 J=1`, H `sum_edges(J*dot(i,j) + K*dot(i,j)**2)` and
   **Coefficients** `K = 0.2`. Require multiplets −1.2 (1), −0.8 (3), +1.2 (5)
   meV. Add `+ 0.7 * I` to H: all levels shift by +0.7 meV and gaps stay fixed.
   Verify supported operator names, complex coefficients and compiler errors
   without passing executable Python into H. Do not infer arbitrary-operator
   physical validation from these representative checks.
5. After a changed model or invalid expression, old results/downloads must clear
   or be explicitly marked stale. Reloading a full model and solving again must
   reproduce the same physical arrays. Local workbench results are not AiiDA
   Search records; save the actual model/result downloads offered by the GUI.

## M03 — General-spin local DMRG versus ED

Needs the frozen Julia runtime. Use M02's antiferromagnetic spin-half dimer,
default H, **Solver = DMRG — ground state**. Select at most 12 sweeps, bond cap
16 initially, cutoff 1e-10, energy tolerance 1e-8 meV, residual tolerance 1e-5
meV, fixed recorded seed and budget 600 s. Review MPS ordering explicitly.

1. Start once. Audit one owned Julia process, one thread, exact committed engine
   and submitted model/order/parameters. Require E=−0.75 meV within 1e-6 meV,
   finite residual and reported sweep, bond/truncation and convergence evidence.
2. Reorder the two physical sites and repeat serially only after completion.
   Require the same energy/physical correlations with preserved site identities.
   One DMRG state is not the ED equal average over a degenerate manifold.
3. Compare the spin-one bilinear/biquadratic dimer from M02 using the same
   bounded controls, E=−1.2 meV within 1e-6. Do not claim excited spectra from
   a ground-state DMRG-only result. Record any operator/runtime limitation.
4. Exercise **Stop DMRG** only if a tiny owned run remains active long enough.
   Require actual process termination and retained partial/error feedback. If
   every run completes first, mark cancellation unvalidated; do not enlarge
   the physics solely to obtain a stop race. Starting another local solver while
   one owns the shared lock must be blocked without killing the first.

## M04 — Hubbard editor and exact dimer

1. Select **Hubbard / extended Hubbard**. Enter the following text and **Apply
   text to graph**. Review two orbitals, hopping t=1 eV, on-site U=4 eV,
   **Electrons = 2**, **Sz = 0**. Test **Half filling**, drawing edits and
   **Use current graph**. Pending/invalid text must not silently solve old input.

   ```text
   chain 2 t=1 U=4 V=0
   electrons 2
   Sz 0
   ```

2. Select ED, enable **Also calculate singlet–triplet gap (even N, Sz=0)** and
   **Solve with ED** once. Freeze energy/gap tolerance 1e-10 eV. Require
   E(S=0)=2−2√2=−0.828427124746 eV, E(S=1)=0 and gap +0.828427124746 eV
   (=828.427124746 meV). Audit N, Sz, ⟨S²⟩, site charge 1 and finite correlations/
   natural occupations. The selected Sz sector alone is not a spin label.
3. Repeat with V=1. The implemented intersite term is unshifted `V n1 n2`;
   require singlet E=0, triplet E=1 eV, gap 1 eV. Do not use the shifted-density
   extended-Hubbard convention. Adding +0.2 eV site energy to both orbitals
   shifts each two-electron energy by +0.4 eV and leaves gaps fixed; test through
   supported text/complete-model input and retain the actual model.
4. Optional bounded fermion-sign branch: a three-site periodic U=0, t=1,
   N=2, Sz=0 ring has E=−4 eV; changing all t to −1 gives E=−2 eV. Preserve
   loop/sign convention and do not treat that sign change as a gauge equivalence.
5. **Export complete model**, reopen/import and compare graph/t/U/V/site energies,
   N/Sz and labels. Import one small supported CDXML using explicit **Import U
   (eV)**, **Import t (eV)** and **Import V (eV)**; inspect mapping before solving.
   The phenalenyl paper preset may be loaded, drawn, reviewed and exported only.
   No large paper-reference DMRG or literature gap is qualified by the dimer.

## M05 — Hubbard local DMRG, spin and MPS ordering

Use M04's U=4,V=0 dimer. Choose DMRG, **Max sweeps = 12**, **Bond cap = 16**,
**Cutoff = 1e-10**, **ΔE (eV) = 1e-8**, **Δ⟨S²⟩ = 1e-6**, **Residual (eV) =
1e-5**, recorded **Seed**, **Budget (s) = 600**, **MPS order = 1, 2**.

1. Enable singlet–triplet comparison and start once. Its two Julia solves must
   be serial. Require energies/gap within 1e-6 eV of M04, correct N/Sz/S²,
   reported convergence and residuals. Finite energies alone are insufficient.
2. Review **Suggest better order**, **Apply proposed order**, and, when available,
   **Use paper order**. Repeat the tiny dimer with `2, 1` after completion; physical
   identities and energies must agree. Duplicate/missing site indices must be
   rejected. Drawing coordinates must not alter hopping or site order silently.
3. Export complete model and actual result/provenance download. Compare native
   sweeps, occupations, correlations and order/source identity with the GUI.
   A written checkpoint is not proof of a GUI resume feature: local Hubbard
   checkpoint resume is not exposed by this interface and remains unsupported.
4. Check shared-lock/Stop feedback as in M03 without launching parallel native
   work. Preserve failed/partial outputs; no file masking or manual status edits.

## M06 — Three-site AiiDA chain, real GUI submission

Choose impurity chain, L=3/site2, **J = JL = JR = 1 meV**, T=0 K, seed 20260724,
excited states 2, **maximum frequency 2 meV**, smearing 0.1 meV, Chebyshev cutoff
1e-6, DMRG cutoff 1e-10 and energy precision 1e-8 meV. The spectral window must
fit the native bandwidth 2.5 meV; the earlier draft's 4 meV was invalid.
Apply all admission execution limits explicitly and capture the final form.

1. Set unique Label/Description, select the reviewed localhost Code pair and
   press **Submit simulation** once. Record parent/children UUIDs and actual
   native recipe, budgets, source, spin/site and bond identity. Require GS before
   spectral work and no native overlap. Do not submit again to probe duplicates.
2. H=`S1·s2+s2·S3` meV with endpoint spin1/impurity spin-half has dimension 18,
   ground E=−1.5 meV and highest E=+1 meV. Freeze 1e-6 meV native energy tolerance.
   Coupling endpoint R=0,1,2 to s=1/2 gives
   `E=[T(T+1)−R(R+1)−3/4]/2` meV. Audit actual raw/symmetrized energies, S/Sz,
   root count, convergence and rescaling. Two optimized roots do not prove full
   multiplet coverage. Report the exact retained thermal/ground manifold.
3. Require finite spectra with correct site/state/channel identity, completion
   and consistent frequency grids. An independent audit must match operator,
   Chebyshev/broadening, elastic and manifold-weight conventions to the 18-state
   reference before claiming spectral physics PASS. Do not normalize away errors.

## M07 — Mixed-spin sector scan and selective spectra

Use three spin-half sites with J=1 meV on an open chain and T=0. Select **Sectors**
Sz=+1/2 and +3/2, **Parallel sectors = 1**, **Total nodes = 1** and the same tiny
execution limits. Set frequency 1 meV, below the 1.5 meV global bandwidth.

1. Review expanded site spins/bonds, actual Hamiltonian and sectors; submit once
   through Chrome. Require serial ground-state scans. The lowest sector energy
   is −1 meV in Sz=+1/2; Sz=+3/2 has E=+0.5 meV. Freeze tolerance 1e-6 meV.
2. Verify global-ground selection and T=0 weights. The higher-energy sector is
   energy-only and must not silently receive spectral work. Audit sector plan,
   task identities, selected-state weights and all allocations.
3. Select **Nonnegative sectors** / **All sectors** in a draft only and review
   expanded work before restoring the bounded pair. This is not permission to
   launch the larger scan. Report missing/unsupported sectors explicitly.

## M08 — Results, downloads, Search and fresh reopening

1. Open `search.ipynb`; filter **Label contains**, **Model**, **L (0 = all)** and
   **Status**. Select each M06/M07 UUID and open `view.ipynb`. Click **Load results**.
   Compare summary, energy/S/Sz, sector/GS-state choices, chain/graph drawing,
   site heatmap, local curves, task timing and completion with native outputs.
2. Click **Prepare downloads**. Save/parse actual summaries, spectra, timings
   and collection reports. Compare units, IDs and numeric arrays at exported
   precision. Local graph/Hubbard model exports use their own workbench routes;
   do not invent AiiDA Search persistence for them.
3. Close the completed result page; reopen the same UUID through Search in a
   fresh page and require identical results with no new job. Switch to another
   saved run and then an empty/missing-output selection: old plots/downloads
   must clear or be explicitly stale. Never delete data to construct this case.
4. Examine diagnostic/partial displays only with an available authorized case.
   Otherwise record BLOCKED. Smooth plots and Finished0 are not convergence.

## M09 — Inventory-first continuation and bounded recovery

1. Open canonical `restart.ipynb`; select only a new campaign chain, not historical
   paused research. Inspect source/target compatibility, inventory, checkpoint
   identity and unchanged science before **Inventory and continue**.
   Search must show a paused child on the original parent, including its control
   identifier. Before a separate continuation, stop that calculation through
   supported AiiDA controls and wait for parent and children to terminate. If the
   parent stopped before publishing its final folder, the app can resolve its
   latest validated finished spectral segment with the same ground state and
   scientific inputs. Inventory reads that preserved folder; it never edits it.
2. Explicitly replace multi-hour/multi-node defaults with the admission limits.
   Inspect max bond/cutoff override help. A changed cutoff/cap must have explicit
   provenance and interpretation; it is not merely an execution-layout change.
3. Run one continuation only if the selected tiny campaign provides a supported,
   meaningful inventory/restart path. Verify cumulative segment numbering,
   already-completed task retention, bounded new work and no duplicate active
   continuation. A fully complete source may require inventory only; record what
   actually happens. Do not damage or timeout a healthy run to force recovery.
4. OOM backoff, partial-worker packing, checkpoint deadline/resume and alternative
   BLAS modes need actual suitable evidence to be GUI-qualified. Preserve prior
   validation and mark uncovered branches unvalidated rather than extending to
   large L50/L101 research or remote compute.

## M10 — Draft invalidation, duplicate protection and limits

Submit simulation and Inventory and continue remember the last successful request
in the open form. A repeated click shows the existing workflow UUID. To repeat
deliberately, click **Allow identical submission** and then submit. A change to
the request can be submitted directly. A fresh kernel has its own form state.
Exercise replay with an isolated submission boundary; never send two live jobs
to test this control. Local graph/Hubbard
runs additionally share an owned-process lock; pending edits and parameter/source
changes must invalidate previous results/reviews. Check these transitions using
tiny models and draft edits. One successful route does not qualify optional
unconfigured graph-capable AiiDA Codes, local Hubbard resume, excited-state local
DMRG spectra, arbitrary large graphs or paper-reference accuracy.

## DOC01 and tab lifecycle

Review help for graph-to-chain restrictions, indices/spins, signs, meV versus eV,
Hubbard V convention, fixed Sz versus total spin, degenerate-manifold averaging,
root/thermal weights, tensor/Chebyshev cutoffs, numerical versus physics limits,
MPS ordering, local versus AiiDA storage, cancellation and restart provenance.
Record which missing help belongs in GUI, README, this suite or assistant source.
Do not claim chatbot ingestion without retrieval evidence. Preserve Gonçalo
Catarina's attribution plus ITensor/AiiDA scientific citations.

After each completed manual case record verdict, evidence/result identity and
reopening route, then close only its Chrome AiiDAlab tabs. Keep active cases,
pending user reviews and unrelated tabs. Closing a tab must not stop a process.
