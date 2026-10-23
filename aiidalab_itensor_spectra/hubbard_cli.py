"""Validate Hubbard text/JSON and export a complete model without starting jobs."""

import argparse
import json
import sys
from pathlib import Path

from .graph_ordering import validate_order
from .hubbard import ED_LIMIT, normalize_model, parse_text, phenalenyl, sector_dimension
from .hubbard_dmrg import DEFAULTS, validate_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="Text or JSON file, or - for stdin")
    parser.add_argument("--preset", choices=["dimer", "ring", "phena0", "phena19", "phena32"])
    parser.add_argument("--solver", choices=["ED", "DMRG"])
    parser.add_argument("--output", type=Path, help="New JSON file; defaults to stdout")
    args = parser.parse_args()
    try:
        original = {}
        if bool(args.input) == bool(args.preset):
            raise ValueError("Specify one input file or one --preset.")
        if args.preset:
            model = (
                phenalenyl(int(args.preset[5:]))
                if args.preset.startswith("phena")
                else parse_text(
                    "chain 2 t=1 U=4 V=1"
                    if args.preset == "dimer"
                    else "chain 6 t=1 U=4 V=1 boundary=periodic"
                )
            )
        else:
            source = sys.stdin.read() if args.input == "-" else Path(args.input).read_text()
            if source.lstrip().startswith("{"):
                raw = json.loads(source)
                model = normalize_model(raw.get("model", raw))
                if raw.get("format") == "hubbard-model-v1":
                    original = raw
            else:
                model = parse_text(source)
        solver = args.solver or original.get("solver", "DMRG")
        if solver not in {"ED", "DMRG"}:
            raise ValueError("Unknown solver.")
        if solver == "ED" and sector_dimension(model) > ED_LIMIT:
            raise ValueError("This sector exceeds the local ED size limit. Choose --solver DMRG.")
        payload = {
            "format": "hubbard-model-v1",
            "model": model,
            "solver": solver,
            "order": validate_order(
                original.get("order", list(range(1, len(model["sites"]) + 1))), len(model["sites"])
            ),
            "settings": validate_settings(original.get("settings", DEFAULTS)),
            "compare_gap": original.get(
                "compare_gap",
                model["two_sz"] == 0 and 0 < model["electrons"] < 2 * len(model["sites"]),
            ),
        }
        text = json.dumps(payload, indent=2) + "\n"
        if args.output:
            with args.output.open("x") as handle:
                handle.write(text)
        else:
            sys.stdout.write(text)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Hubbard model: {error}\n")


if __name__ == "__main__":
    main()
