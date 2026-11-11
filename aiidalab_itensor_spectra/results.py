"""Readers for scientific WorkChain outputs."""

import ast
import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroundStateResults:
    energies_meV: tuple[float, ...]
    symmetrized_energies_meV: tuple[float, ...]
    highest_energy_meV: float | None
    spins: tuple[float, ...]
    spin_z: tuple[float, ...]


def read_singlefile_data(data):
    with data.open(mode="r") as handle:
        return handle.read()


def read_singlefile(node, label):
    return read_singlefile_data(getattr(node.outputs, label))


def list_after(text, heading):
    match = re.search(re.escape(heading) + r"\s*\n(\[[^\n]*\])", text)
    return tuple(map(float, ast.literal_eval(match.group(1)))) if match else ()


def float_after(text, heading):
    match = re.search(re.escape(heading) + r"\s*\n([-+0-9.eE]+)", text)
    return float(match.group(1)) if match else None


def parse_ground_state_summary(text):
    return GroundStateResults(
        list_after(text, "# List of energies:"),
        list_after(text, "# List of energies after symmetrization:"),
        float_after(text, "# Energy of highest-energy state:"),
        list_after(text, "# List of S:"),
        list_after(text, "# List of Sz:"),
    )


def parse_spectrum(text):
    records = defaultdict(list)
    for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
        records[(int(row["state"]), int(row["site"]))].append(
            (float(row["omega_meV"]), float(row["chi"]))
        )
    result = defaultdict(dict)
    for (state, site), values in records.items():
        values.sort()
        result[state][site] = (np.array([v[0] for v in values]), np.array([v[1] for v in values]))
    return dict(result)


def parse_task_timings(text, collection_report=""):
    """Read measured bond dimensions, never substitute the configured cap."""
    peaks = {}
    current_task = None
    for line in collection_report.splitlines():
        task = re.match(r"task=(\d+)\b", line)
        if task:
            current_task = int(task.group(1))
        elif current_task is not None and line.startswith("compression_diagnostics="):
            measured = re.search(r'"measured_bonds"\s*=>\s*(\d+)', line)
            peak = re.search(r'"max_observed_bond_dimension"\s*=>\s*(\d+)', line)
            if measured and int(measured.group(1)) > 0 and peak and int(peak.group(1)) > 0:
                peaks[current_task] = int(peak.group(1))
    result = []
    for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
        item = {
            "task": int(row["task"]),
            "state": int(row["state"]),
            "site": int(row["site"]),
            "channel": row["channel"],
            "seconds": float(row["seconds"]),
            **(
                {
                    "max_bond_dimension": int(row["max_bond_dimension"]),
                    "cap_reached_bonds": int(row["cap_reached_bonds"]),
                    "cutoff_exceeded_bonds": int(row["cutoff_exceeded_bonds"]),
                    "max_discarded_weight": float(row["max_discarded_weight"]),
                    "compression_measurement": row.get("compression_measurement", "unknown"),
                }
                if "max_bond_dimension" in row else {}
            ),
        }
        # Newer compact tables may expose the measurement directly. The pinned
        # bond-cap engine already writes it in its detailed collection report.
        peak = row.get("max_observed_bond_dimension")
        if peak and int(peak) > 0:
            item["max_observed_bond_dimension"] = int(peak)
        elif item["task"] in peaks:
            item["max_observed_bond_dimension"] = peaks[item["task"]]
        result.append(item)
    return result
