"""Compare isolated fermionic DMRG with independent occupation-basis ED.

Run explicitly with --output outside the application discovery root. Four small
calculations exercise two spin sectors and three MPS orders; no AiiDA submission.
Cold Julia startup/compilation is included, so timings are not a speed benchmark.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aiidalab_itensor_spectra.graph_ordering import optimize_support_order
from aiidalab_itensor_spectra.hubbard import interaction_supports, parse_text
from aiidalab_itensor_spectra.hubbard_dmrg import HubbardDMRGRun
from aiidalab_itensor_spectra.hubbard_exact import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = parse_text("chain 4 t=1 U=4 V=1\nbond 1 3 t=.2 V=.3")
    orders = {"natural": [1, 2, 3, 4], "crossed": [1, 3, 2, 4]}
    orders["automatic"] = optimize_support_order(4, interaction_supports(model), orders["crossed"])[
        "order"
    ]
    reports = []
    for name, order in orders.items():
        for two_sz in [0, 2] if name == "natural" else [0]:
            candidate = {**model, "two_sz": two_sz}
            reference = solve(candidate)
            run = HubbardDMRGRun(
                candidate, order, {"max_sweeps": 8, "max_bond": 32, "timeout_seconds": 300}
            )
            print(f"{name}: Sz={two_sz / 2:g}, order={order}; {run.directory}", flush=True)
            try:
                while run.poll() is None:
                    time.sleep(0.5)
                result = run.result()
            finally:
                run.cancel()
            errors = {"energy_eV": abs(result["energy_eV"] - reference["energy_eV"])}
            errors.update(
                {
                    key: float(np.max(abs(np.array(result[key]) - reference[key])))
                    for key in (
                        "spin_correlations",
                        "charge_correlations",
                        "one_particle_density_matrix",
                    )
                }
            )
            reports.append(
                {"order_name": name, "two_sz": two_sz, "errors": errors, "result": result}
            )
            (args.output / "comparison.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(errors, flush=True)
            assert errors["energy_eV"] < 1e-7
            assert all(error < 1e-6 for key, error in errors.items() if key != "energy_eV")
    print("PASS: Hubbard DMRG agrees with independent ED across sectors and orders.", flush=True)


if __name__ == "__main__":
    main()
