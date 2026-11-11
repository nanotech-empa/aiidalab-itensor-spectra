# Model Hamiltonians — local manual GUI qualification

This guide covers the `nanotech-empa/aiidalab-itensor-spectra` app's registered
**Spin-1 chain with a spin-½ impurity** model. It is separate from the ORCA
molecular DMRG interface. General graphs, mixed-spin extensions and Hubbard
editors on held branches are not qualified by these cases. XPS is excluded.

## Admission and evidence

Do not start before the unified source/runtime readiness report, a passing
installation preflight and the user's start instruction. Record the exact app
main and backend commit, official/candidate dependency versions, imported paths,
Julia/project/Manifest and native wrapper hashes, Code/Computer UUIDs and
preflight/source fingerprints. Source changes invalidate affected qualification.
No terminal/native submission substitutes for the actual browser path.

**Known preparation mismatch:** app main requires `aiida-itensor-spin>=0.4.0.dev0`
and imports `GROUND_STATE_DEFAULTS`; the historical backend main is 0.3.0.dev0
and lacks that contract. Backend PR2 contains the ARM64 localhost/0.4 candidate
but records an outstanding physical-parameter review. Resolve the exact intended
backend through the release ledger; do not silently install a held feature
branch or call this prerequisite PASS merely because the app checkout exists.
Remove this mismatch from the active handoff only with canonical content proof.
The current container also needs a qualified Julia/ITensor runtime and local
GS/spectral Code pair. Setup/installer GUI expansion is a later, separate phase.

Use one local native job at a time. For the first tiny case choose one node,
**GS threads = 1**, **Max processes/node = 1**, **Max threads/process = 1**,
**Walltime (hours) = 0.1666666667** (verify native 600 seconds), **Maximum segments
= 1**, **Maximum node-hours = 0.5**, **Failed segments = 0**, **Stalled segments
= 1**, **Checkpoint interval = 10**, **Partition = local**. These are execution
ceilings, not CP2K's MPI controls; record the layout actually selected by the
backend. Allow 1 GiB new local files and observe RAM/headroom every 30 seconds.
A first Julia compile can exceed the budget: report BLOCKED/timeout and retain
logs instead of hiding it in a terminal warm-up or raising limits silently.
No parallel independent case or remote submission is allowed.

Every case records controls, inputs, UUIDs, native provenance/results, expected
and observed values, exports/reopening and independent maintainer evidence.
Functional plotting, native convergence and physical validation have separate
verdicts. PASS requires the observed criterion; FAIL contradicts it; BLOCKED
names a missing prerequisite; SKIPPED names an explicit scope exclusion.

## M00 — Entry, model/help and Code pair (no submission)

1. Open the maintained `submit.ipynb` launcher. Inspect **Physics**, **Advanced**
   and **Execution** tabs. Require the named model and units on all couplings,
   frequency, temperature and precision fields. Opening/subtab changes submit
   nothing. Review the help for total site count and one-based impurity index.
2. In Physics choose **Chain length L = 3**, keep **Keep impurity at the middle
   site** ON and verify **Impurity site = 2**. Change to L=5 and back; the middle
   index must update. Toggle the centering option, edit a valid index, then
   restore L=3/site2 and record the effective Hamiltonian.
3. Inspect **Execution target**. A compatible pair shares computer and version
   suffix and has the `itensor_spin.ground_state` / `itensor_spin.spectral_segment`
   entry points. Both must be localhost, supported version and the same reviewed
   Julia project/wrappers. A missing or incompatible pair is BLOCKED, not a
   reason to select a remote code. Do not register codes through this form.
4. Set all execution ceilings above explicitly. Defaults can be substantially
   larger and are not a test budget. Capture the complete final form.
5. Draft-only: inspect malformed/inconsistent impurity index, missing Code pair
   and nonpositive physical/execution inputs. Record visible validation or
   missing inline help. Never click Submit with an invalid scientific draft.

## M01 — Three-site Heisenberg chain, real GUI submission

Needs M00 and a verified backend/native contract. Set **J = JL = JR = 1 meV**,
L=3/site2, temperature 0 K, seed 20260724, **Excited states = 2**, maximum
frequency 4 meV, frequency smearing 0.1 meV, Chebyshev cutoff 1e-6, DMRG cutoff
1e-10 and energy precision 1e-8 meV. Keep the other reviewed advanced defaults
and record them. These are provisional tiny-case settings, not a substitute for
reviewing the code's spin/channel and low-energy-state conventions.

1. Set a unique campaign **Label** and complete **Description**. Recheck local
   Codes, all physics/advanced values and execution ceilings. Press **Submit
   simulation** exactly once and record the displayed parent UUID and children.
   The current form has direct submission, not an ORCA-style Review action.
2. Monitor that exact tree. Require GS before spectral tasks, no overlapping
   native processes and actual allocation/walltime consistent with the form.
   Record timing, memory and local/retrieved growth; stop this tree through its
   agreed supported stop route if a serious fault or budget breach occurs.
3. Audit the actual three-site Hamiltonian:
   `H = 1 meV × (S1·s2 + s2·S3)`, with endpoint spin1 and impurity spin½.
   Its ground energy is **−1.5 meV**, highest energy **+1 meV**. Propose 1e-6 meV
   energy tolerance, frozen before inspection. Derivation: couple endpoint spin
   R=0,1,2 to s=½, giving `E=[T(T+1)-R(R+1)-3/4]/2` meV. The Hilbert space has
   18 states. This reference does not assume all degeneracies are explicitly
   optimized or all low-energy states have been retained by this tiny run.
4. Compare raw and symmetrized energies, S and Sz, convergence/cutoffs, actual
   ground-state manifold, highest-state rescaling and completed/total tasks.
   Determine which spin sectors the native solver actually optimized. Scientific
   PASS requires the intended Hamiltonian and correct sector-resolved energies,
   not only Finished0. Do not claim global degeneracy coverage from two roots.
5. Check finite frequency/spectrum arrays, units, state/site/channel identities,
   consistent frequency grids, completion and the backend's actual Chebyshev
   convention. The maintainer can compare the 18-state reference using precisely
   the exported operator, broadening, elastic contribution and thermal/ground-
   manifold weighting. Do not normalize curves or infer a spectral sum rule
   without matching those conventions. Keep any unverified spectral physics
   explicit even when GUI/task integration passes.

## M02 — Results plots, downloads, Search and durable reopening

Needs the actual M01 outputs. No native jobs.

1. Open `search.ipynb`, filter **Label contains**, **Model**, **L (0 = all)** and
   **Status**, click **Search** and select this run. Record its `view.ipynb`
   route/UUID; do not invent a UUID search field absent from the form.
2. In results use **Load results**. Compare the table's energy/S/Sz and total
   spectral tasks with native outputs. Select each available **GS state** and
   **Sites**, then inspect heatmap, selected local spectra and task timing
   views. Axes must say site, frequency meV and time seconds where applicable.
   A smooth positive picture alone does not establish physical normalization.
3. Click **Prepare downloads**. Save and independently parse the actual
   ground-state summary, spectrum, timings and collection report. Compare raw
   numbers, state/site IDs, units and reported completion; verify no previous
   run's links/data are reused. Do not claim PNG/ZIP controls not present.
4. Close the completed result tab, reopen through Search and load the same UUID
   in a fresh page. Require identical stored arrays/results and no jobs. Loading
   a different recorded run or empty/missing-output selection must clear stale
   result/download feedback or identify it as stale. Never delete scientific
   files to manufacture a missing-output case.
5. Test the diagnostics branch only using an already available authorized
   failed/incomplete run. It must not show a completed spectrum/old summary as
   the selected run's new result. Otherwise mark this branch BLOCKED/unvalidated.

## M03 — Duplicate and continuation limits

The inspected direct Submit callback disables its button during submission but
reenables it afterward. That does not establish a durable duplicate lock.
Do not click twice on a real scientific request to demonstrate the omission.
Record duplicate protection as unqualified until a focused guard and safe real
GUI retest are available. Source/backend unit tests cannot supply a GUI PASS.

The app has no general restart-from-UUID selector in this main interface.
Do not mark interactive restart/recovery PASS from backend-only functionality.
A bounded continuation/timeout case needs a separate concrete existing GUI route,
case budget and exact-root stop plan; retain the original task/checkpoint data.
The larger historical L=23 reference validates a different cost/model setting,
and does not qualify this new source or replace the small GUI case.

## DOC01 and tab lifecycle

Review help for site/spin indexing, meV units, J versus JL/JR, low-energy roots
and degeneracies, thermal averaging, tensor/Chebyshev cutoffs, execution ceilings
and diagnostics. Record missing/misleading text and identify actual maintained
sources used by AiiDAlab/in-app assistants; documentation alone does not prove
chatbot retrieval. Preserve Gonçalo Catarina's attribution and ITensor/AiiDA
citations. At the end of each completed manual GUI case, record the result and
reopen route, then close its Chrome AiiDAlab tabs. Keep active tests, pending user
reviews and unrelated tabs. Closing tabs must not cancel processes or services.
