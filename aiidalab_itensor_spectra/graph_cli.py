"""Build the preview's complete-model JSON from graph text, without submitting work.

Usage: python -m aiidalab_itensor_spectra.graph_cli INPUT --output MODEL.json
"""

import argparse
import json
import sys
from pathlib import Path

from .graph_compile import compile_graph
from .graph_dmrg import DEFAULT_DMRG
from .graph_language import DEFAULT_EXPRESSION, parse_parameters
from .graph_text import MAX_TEXT, parse_graph_text


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build and validate spin model JSON from graph text. Does not start a calculation."
    )
    parser.add_argument("input", help="Graph text file, or - for standard input")
    parser.add_argument(
        "--output", "-o", default="-", help="Complete-model JSON file (default: standard output)"
    )
    parser.add_argument(
        "--expression",
        default=DEFAULT_EXPRESSION,
        help="Hamiltonian in the existing operator language",
    )
    parser.add_argument(
        "--parameters", type=Path, help="Coefficient file, one name=number per line"
    )
    parser.add_argument(
        "--solver",
        choices=("ED", "DMRG"),
        default="ED",
        help="Solver selected when the model is imported; no solver is run here",
    )
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            source = sys.stdin.read(MAX_TEXT + 1)
        else:
            with Path(args.input).open() as handle:
                source = handle.read(MAX_TEXT + 1)
        graph = parse_graph_text(source)
        parameters = parse_parameters(args.parameters.read_text()) if args.parameters else {}
        compiled = compile_graph(graph, args.expression, parameters)
        payload = {
            "format": "spin-graph-preview-v1",
            "graph": compiled["graph"],
            "hamiltonian": {
                "expression": compiled["expression"],
                "parameters": compiled["parameters"],
            },
            "solver": args.solver,
            "dmrg": {
                "order": list(range(1, len(graph["site_spins"]) + 1)),
                "settings": DEFAULT_DMRG.copy(),
            },
        }
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if args.output == "-":
            sys.stdout.write(serialized)
        else:
            # Exclusive creation also protects against accidentally replacing the input.
            with Path(args.output).open("x") as handle:
                handle.write(serialized)
            print(
                f"Saved {len(graph['site_spins'])} sites, {len(graph['exchange_edges'])} connections to {args.output}. No calculation started.",
                file=sys.stderr,
            )
    except (ValueError, TypeError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
