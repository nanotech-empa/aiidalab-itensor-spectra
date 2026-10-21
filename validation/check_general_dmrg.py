"""Real Julia DMRG checks; all files and caches stay outside the production stack."""

import argparse
import json
import os
import subprocess
import tomllib
from pathlib import Path

import numpy as np
from aiida_itensor_spin import graphs

from aiidalab_itensor_spectra.graph_compile import compile_graph
from aiidalab_itensor_spectra.graph_dmrg import julia_executable, validate_settings, write_input
from aiidalab_itensor_spectra.graph_exact import solve_graph


def graph(spins, edges=None):
    return {
        "site_spins": spins,
        "exchange_edges": edges
        or [{"i": i, "j": i + 1, "J_meV": 1.0} for i in range(1, len(spins))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = [
        (
            "spin1_biquadratic",
            graph([1, 1]),
            "sum_edges(J*dot(i,j)+K*dot(i,j)**2)",
            {"K": 0.2},
            [1, 2],
            -1.2,
        ),
        (
            "mixed_branch",
            graph(
                [0.5, 1, 0.5, 0.5],
                [
                    {"i": 1, "j": 2, "J_meV": 0.8},
                    {"i": 2, "j": 3, "J_meV": -0.3},
                    {"i": 2, "j": 4, "J_meV": 1.1},
                ],
            ),
            "sum_edges(J*dot(i,j)) - 0.17*sum_sites(Sx(i))",
            {},
            [1, 2, 3, 4],
            None,
        ),
        (
            "mixed_branch_reordered",
            graph(
                [0.5, 1, 0.5, 0.5],
                [
                    {"i": 1, "j": 2, "J_meV": 0.8},
                    {"i": 2, "j": 3, "J_meV": -0.3},
                    {"i": 2, "j": 4, "J_meV": 1.1},
                ],
            ),
            "sum_edges(J*dot(i,j)) - 0.17*sum_sites(Sx(i))",
            {},
            [4, 2, 1, 3],
            None,
        ),
        (
            "xxz_anisotropy",
            graph([1, 1, 1]),
            "sum_edges(J*(Sx(i)*Sx(j)+Sy(i)*Sy(j)+1.2*Sz(i)*Sz(j))) + sum_sites(0.13*Sz(i)**2-0.07*Sx(i))",
            {},
            [3, 1, 2],
            None,
        ),
        (
            "complex_chiral",
            graph([0.5, 0.5]),
            "0.3*(Sx(1)*Sy(2)-Sy(1)*Sx(2)) + 0.1*sum_sites(Sz(i))",
            {},
            [2, 1],
            -0.15,
        ),
        (
            "aklt12",
            graph([1] * 12),
            "sum_edges(J*dot(i,j)+dot(i,j)**2/3)",
            {},
            list(range(1, 13)),
            -22 / 3,
        ),
        (
            "transverse_field40",
            graph([0.5] * 40),
            "-0.4*sum_sites(Sx(i))",
            {},
            list(range(40, 0, -1)),
            -8,
        ),
        ("constant", graph([0.5, 0.5]), "3*I", {}, [2, 1], 3),
    ]
    expected = {}
    for name, g, expression, parameters, order, analytic in cases:
        folder = output / name
        folder.mkdir(exist_ok=True)
        compiled = compile_graph(g, expression, parameters)
        settings = validate_settings(
            {
                "sweeps": 10,
                "max_bond": 64,
                "cutoff": 1e-12,
                "energy_tolerance_meV": 1e-9,
                "residual_tolerance_meV": 1e-5,
                "timeout_seconds": 300,
            }
        )
        write_input(folder / "input.toml", compiled, order, settings)
        (folder / "model.json").write_text(
            json.dumps(
                {"graph": g, "expression": expression, "parameters": parameters, "order": order},
                indent=2,
            )
        )
        if name not in {"aklt12", "transverse_field40"}:
            exact = solve_graph(g, expression, parameters)
            expected[name] = {
                "energy": float(exact["energies_meV"][0]),
                "exact": exact,
                "analytic": analytic,
            }
        else:
            expected[name] = {"energy": analytic, "analytic": analytic}
    engine = Path(graphs.__file__).resolve().parents[2] / "remote" / "engine"
    driver = output / "driver.jl"
    driver.write_text(
        "include("
        + json.dumps(str(engine / "general_graph_dmrg.jl"))
        + ")\n"
        + "\n".join(
            f'println("CASE {name}"); run_preview({json.dumps(str(output / name / "input.toml"))}, {json.dumps(str(output / name))})'
            for name, *_ in cases
        )
    )
    depot = output / "julia-depot"
    depot.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "JULIA_DEPOT_PATH": str(depot) + ":/home/jovyan/.julia-itensor-spin-localhost",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "JULIA_NUM_THREADS": "1,0",
        "JULIA_PKG_PRECOMPILE_AUTO": "0",
    }
    command = [
        julia_executable(),
        "--startup-file=no",
        "--compiled-modules=existing",
        "--threads=1,0",
        f"--project={engine / 'ITensor_env'}",
        str(driver),
    ]
    with (output / "julia.log").open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600
        )
    report = {}
    results = {}
    for name, *_ in cases:
        result = tomllib.loads((output / name / "result.toml").read_text())
        results[name] = result
        reference = expected[name]
        error = abs(result["energy_meV"] - reference["energy"])
        assert error < 1e-7, (name, error)
        if reference["analytic"] is not None:
            assert abs(result["energy_meV"] - reference["analytic"]) < 1e-7
        assert abs(result["energy_variance_meV2"]) < 1e-7, (name, result["energy_variance_meV2"])
        if reference.get("exact", {}).get("ground_degeneracy") == 1:
            for entry in result["correlations"]:
                key = tuple(sorted([entry["i"], entry["j"]]))
                assert abs(entry["dot"] - reference["exact"]["correlations"][key]) < 1e-6
        report[name] = {
            "ground_energy_abs_error_meV": error,
            "variance_meV2": result["energy_variance_meV2"],
            "max_bond_dimension": result["max_bond_dimension"],
            "diagnostics_passed": result["diagnostics_passed"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
    for left, right in zip(
        results["mixed_branch"]["magnetization"], results["mixed_branch_reordered"]["magnetization"]
    ):
        assert left["site"] == right["site"]
        for component in ("Sx", "Sy", "Sz"):
            assert abs(left[component] - right[component]) < 1e-6
    field = results["transverse_field40"]
    np.testing.assert_allclose([entry["Sx"] for entry in field["magnetization"]], 0.5, atol=1e-8)
    np.testing.assert_allclose([entry["dot"] for entry in field["correlations"]], 0.25, atol=1e-8)
    (output / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
