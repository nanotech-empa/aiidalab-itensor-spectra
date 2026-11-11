# AiiDAlab ITensor spin spectra

A small AiiDAlab application for the validated aiida-itensor-spin WorkChain.

The app deliberately contains no scientific CalcJob, parser, Julia template, or restart logic.
Those belong to the aiida-itensor-spin backend. This package provides:

- a model-aware submission form;
- a compact search page for SpinChainWorkChain calculations;
- a scientific results viewer with spectral and timing plots.

The first registered Hamiltonian is the spin-1 Heisenberg chain with a spin-1/2 impurity,
adapted from code by Gonçalo Catarina (@GCatarina).

The three entry notebooks are submit.ipynb, search.ipynb, and view.ipynb. The app discovers
compatible ground-state/spectral Code pairs by entry point, computer, and matching version
suffix. It does not hard-code localhost or Daint Code UUIDs.

## Manual qualification

See [the bounded localhost GUI guide](docs/testing/localhost.md), including its
explicit backend/runtime admission and known persistence/duplicate limits.
