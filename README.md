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
