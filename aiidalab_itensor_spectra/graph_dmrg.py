"""Local, bounded Julia subprocess for the isolated general-Hamiltonian preview."""

import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import time
import tomllib
from pathlib import Path
from uuid import uuid4

from .graph_ordering import interaction_supports, ordering_metrics, validate_order

DEFAULT_DMRG = {
    "sweeps": 12,
    "max_bond": 256,
    "cutoff": 1e-10,
    "energy_tolerance_meV": 1e-8,
    "residual_tolerance_meV": 1e-5,
    "initial_bond": 4,
    "krylov_dimension": 5,
    "seed": 20261021,
    "timeout_seconds": 600,
}


def validate_settings(settings=None):
    result = {**DEFAULT_DMRG, **(settings or {})}
    if set(result) != set(DEFAULT_DMRG):
        raise ValueError("Unknown DMRG setting.")
    limits = {
        "sweeps": (4, 40),
        "max_bond": (4, 512),
        "initial_bond": (1, 16),
        "krylov_dimension": (3, 20),
        "seed": (0, 2**31 - 1),
        "timeout_seconds": (30, 1800),
    }
    for key, (low, high) in limits.items():
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError(
                f"{key} must be an integer from {low} to {high} in this local preview."
            )
    for key in ("cutoff", "energy_tolerance_meV", "residual_tolerance_meV"):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number.")
    if result["cutoff"] >= 1 or result["initial_bond"] > result["max_bond"]:
        raise ValueError("Use cutoff < 1 and an initial bond no larger than the final bond cap.")
    result["maxdim_schedule"] = [
        min(result["max_bond"], 16 * 2 ** min(sweep, 5)) for sweep in range(result["sweeps"])
    ]
    return result


def julia_executable():
    configured = os.environ.get("ITENSOR_SPIN_JULIA")
    candidates = [configured, shutil.which("julia")]
    candidates += [
        str(path) for path in sorted((Path.home() / "opt").glob("julia-*/bin/julia"), reverse=True)
    ]
    for path in candidates:
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            return str(Path(path).resolve())
    raise ValueError("Julia is unavailable. Configure ITENSOR_SPIN_JULIA for this preview kernel.")


def write_input(path, compiled, order, settings):
    graph = compiled["graph"]
    lines = [
        f"two_spins = {json.dumps([round(2 * s) for s in graph['site_spins']])}",
        f"order = {json.dumps(order)}",
        f"offset_meV = {compiled['offset_meV']!r}",
        f"edges = {json.dumps([[e['i'], e['j']] for e in graph['exchange_edges']])}",
        "[settings]",
    ]
    lines += [f"{key} = {json.dumps(value)}" for key, value in settings.items()]
    for operator in compiled["operators"]:
        lines += ["[[operators]]"] + [
            f"{key} = {json.dumps(value)}" for key, value in operator.items()
        ]
    for term in compiled["terms"]:
        lines += [
            "[[terms]]",
            f"coefficient = {term['coefficient']!r}",
            f"sites = {json.dumps([op['site'] for op in term['operators']])}",
            f"names = {json.dumps([op['name'] for op in term['operators']])}",
        ]
    path.write_text("\n".join(lines) + "\n")


def estimate_resources(compiled, order, settings):
    """Conservative tensor-storage estimate, not a peak-RSS prediction."""
    dimensions = [round(2 * compiled["graph"]["site_spins"][label - 1]) + 1 for label in order]
    positions = {label: index for index, label in enumerate(order)}
    total = math.prod(dimensions)
    prefix = 1
    bonds = [1]
    for dimension in dimensions[:-1]:
        prefix *= dimension
        bonds.append(min(settings["max_bond"], prefix, total // prefix))
    bonds.append(1)
    state_bytes = 16 * sum(
        bonds[i] * dimension * bonds[i + 1] for i, dimension in enumerate(dimensions)
    )
    crossing = [0] * (len(order) - 1)
    for term in compiled["terms"]:
        support = [positions[operator["site"]] for operator in term["operators"]]
        for cut in range(min(support), max(support)):
            crossing[cut] += 1
    mpo_bonds = [1] + [count + 2 for count in crossing] + [1]
    mpo_bytes = 16 * sum(
        mpo_bonds[i] * dimension**2 * mpo_bonds[i + 1] for i, dimension in enumerate(dimensions)
    )
    environments_bytes = 32 * sum(
        (count + 2) * bond**2 for count, bond in zip(crossing, bonds[1:-1])
    )
    working_bytes = 8 * state_bytes + 4 * mpo_bytes + 2 * environments_bytes
    return {
        "candidate_mps_upper_MiB": state_bytes / 2**20,
        "mpo_storage_upper_MiB": mpo_bytes / 2**20,
        "working_storage_estimate_MiB": working_bytes / 2**20,
        "local_storage_budget_MiB": 1024,
        "method": "8 MPS storage copies + 4 conservative MPO storage bounds + 2 left/right environment storage bounds; excludes Julia/runtime overhead",
    }


class DMRGRun:
    """Own only this preview's process, files and lock; never touch AiiDA."""

    def __init__(self, compiled, order=None, settings=None, cache_root=None):
        import aiida_itensor_spin.graphs as graph_module

        self.compiled = compiled
        graph = compiled["graph"]
        size = len(graph["site_spins"])
        if size > 128:
            raise ValueError(
                "This notebook preview is limited to 128 sites. Larger jobs need a dedicated runtime deployment."
            )
        self.order = validate_order(order if order is not None else list(range(1, size + 1)), size)
        self.settings = validate_settings(settings)
        self.resources = estimate_resources(compiled, self.order, self.settings)
        if (
            self.resources["working_storage_estimate_MiB"]
            > self.resources["local_storage_budget_MiB"]
        ):
            raise ValueError(
                f"Conservative tensor-storage estimate {self.resources['working_storage_estimate_MiB']:.0f} MiB exceeds this local preview's 1024 MiB budget (runtime overhead is additional). Lower the bond cap or use a dedicated runtime for this model."
            )
        engine = Path(graph_module.__file__).resolve().parents[2] / "remote" / "engine"
        script = engine / "general_graph_dmrg.jl"
        if not script.is_file():
            raise ValueError(
                "The general DMRG development engine is unavailable in this kernel. Reopen the isolated preview in a fresh kernel."
            )
        executable = julia_executable()
        root = (
            Path(cache_root)
            if cache_root
            else Path.home() / ".cache" / "itensor-spin-graph-preview"
        )
        root.mkdir(parents=True, exist_ok=True)
        self.lock = (root / "dmrg.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            raise ValueError(
                "Another local graph DMRG preview is running. Stop it or wait for it to finish."
            ) from error
        self.directory = root / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])
        self.directory.mkdir(parents=True)
        self.started = time.monotonic()
        self.process = None
        self.log = None
        self.closed = False
        try:
            write_input(self.directory / "input.toml", compiled, self.order, self.settings)
            (self.directory / "model.json").write_text(
                json.dumps(
                    {"compiled": compiled, "order": self.order, "settings": self.settings}, indent=2
                )
            )
            private_depot = root / "julia-depot"
            private_depot.mkdir(exist_ok=True)
            shared = Path.home() / ".julia-itensor-spin-localhost"
            depot = os.environ.get(
                "ITENSOR_SPIN_JULIA_DEPOT",
                str(shared if shared.is_dir() else Path.home() / ".julia"),
            )
            environment = {
                **os.environ,
                "JULIA_DEPOT_PATH": str(private_depot) + os.pathsep + depot,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "JULIA_NUM_THREADS": "1,0",
                "JULIA_PKG_PRECOMPILE_AUTO": "0",
                "GKSwstype": "100",
            }
            command = [
                executable,
                "--startup-file=no",
                "--compiled-modules=existing",
                "--threads=1,0",
                "--heap-size-hint=1G",
                f"--project={engine / 'ITensor_env'}",
                str(script),
                str(self.directory / "input.toml"),
                str(self.directory),
            ]
            self.log = (self.directory / "julia.log").open("w")
            self.process = subprocess.Popen(
                command,
                cwd=self.directory,
                env=environment,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            self.close()
            raise

    def progress(self):
        path = self.directory / "progress.toml"
        return tomllib.loads(path.read_text()) if path.is_file() else {"sweeps": []}

    def poll(self):
        if (
            self.process.poll() is None
            and time.monotonic() - self.started > self.settings["timeout_seconds"]
        ):
            self.cancel()
            raise ValueError(
                "DMRG preview reached its time budget. The local process was stopped; increase the budget or simplify the model."
            )
        return self.process.poll()

    def result(self):
        if self.poll() is None:
            raise RuntimeError("DMRG is still running.")
        if self.process.returncode != 0:
            self.close()
            tail = (self.directory / "julia.log").read_text()[-4000:]
            raise ValueError(f"DMRG did not finish. Log: {self.directory / 'julia.log'}\n{tail}")
        try:
            result = tomllib.loads((self.directory / "result.toml").read_text())
        finally:
            self.close()
        result.update(
            {
                "graph": self.compiled["graph"],
                "hamiltonian": {
                    "expression": self.compiled["expression"],
                    "parameters": self.compiled["parameters"],
                },
                "directory": str(self.directory),
                "dimension": math.prod(
                    round(2 * s) + 1 for s in self.compiled["graph"]["site_spins"]
                ),
                "operator_terms": len(self.compiled["terms"]),
                "resource_estimate": self.resources,
                "wall_elapsed_seconds": time.monotonic() - self.started,
                "ordering_metrics": ordering_metrics(
                    self.order, interaction_supports(self.compiled)
                ),
            }
        )
        return result

    def cancel(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=2)
        self.close()

    def close(self):
        if not self.closed:
            if self.log is not None:
                self.log.close()
            self.lock.close()
            self.closed = True
