"""Bounded local electron DMRG using the existing frozen Julia environment."""

import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
import tomllib
from pathlib import Path
from uuid import uuid4

from .graph_dmrg import DMRGRun, estimate_resources, julia_executable
from .graph_ordering import ordering_metrics, validate_order
from .hubbard import interaction_supports, normalize_model

DEFAULTS = {
    "max_sweeps": 16,
    "max_bond": 128,
    "cutoff": 1e-8,
    "energy_tolerance_eV": 1e-6,
    "spin_tolerance": 1e-3,
    "residual_tolerance_eV": 1e-4,
    "seed": 20261023,
    "timeout_seconds": 600,
}


def validate_settings(settings=None):
    settings = {**DEFAULTS, **(settings or {})}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown Hubbard DMRG setting.")
    for name, low, high in (
        ("max_sweeps", 4, 40),
        ("max_bond", 4, 512),
        ("seed", 0, 2**31 - 1),
        ("timeout_seconds", 30, 1800),
    ):
        if type(settings[name]) is not int or not low <= settings[name] <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high} for local DMRG.")
    for name in ("cutoff", "energy_tolerance_eV", "spin_tolerance", "residual_tolerance_eV"):
        if (
            type(settings[name]) not in (int, float)
            or not math.isfinite(settings[name])
            or settings[name] <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number.")
    if settings["cutoff"] >= 1:
        raise ValueError("Use a cutoff smaller than one.")
    return settings


def resource_estimate(model, order, settings):
    # The generic storage bound uses local dimension four. Fermionic parity
    # strings do not require additional physical edges, but cross the same cuts.
    terms = []
    for name, multiplicity in (("hoppings", 4), ("interactions", 1)):
        for edge in model[name]:
            terms += [{"operators": [{"site": edge["i"]}, {"site": edge["j"]}]}] * multiplicity
    terms += [{"operators": [{"site": i}]} for i in range(1, len(order) + 1)]
    return estimate_resources(
        {"graph": {"site_spins": [1.5] * len(order)}, "terms": terms}, order, settings
    )


def write_input(path, model, order, settings):
    values = {
        "U_eV": [s["U_eV"] for s in model["sites"]],
        "epsilon_eV": [s["epsilon_eV"] for s in model["sites"]],
        "electrons": model["electrons"],
        "two_sz": model["two_sz"],
        "order": order,
    }
    lines = [f"{key} = {json.dumps(value)}" for key, value in values.items()]
    for group in ("hoppings", "interactions"):
        for edge in model[group]:
            lines += [f"[[{group}]]"] + [
                f"{key} = {json.dumps(value)}" for key, value in edge.items()
            ]
    lines += ["[settings]"] + [f"{key} = {json.dumps(value)}" for key, value in settings.items()]
    path.write_text("\n".join(lines) + "\n")


class HubbardDMRGRun(DMRGRun):
    """Reuse process ownership/cancellation; never submit through AiiDA."""

    def __init__(self, model, order=None, settings=None, cache_root=None):
        from .model_runtime import resolve_runtime

        self.model = normalize_model(model)
        self.order = validate_order(
            order if order is not None else list(range(1, len(self.model["sites"]) + 1)),
            len(self.model["sites"]),
        )
        self.settings = validate_settings(settings)
        self.resources = resource_estimate(self.model, self.order, self.settings)
        if self.resources["working_storage_estimate_MiB"] > 1024:
            raise ValueError(
                f"Conservative tensor-storage estimate {self.resources['working_storage_estimate_MiB']:.0f} MiB exceeds the local 1024 MiB budget. Lower the bond cap or improve the order; larger runs require a dedicated runtime."
            )
        engine, runtime = resolve_runtime()
        script = Path(__file__).parent / "static" / "hubbard_dmrg.jl"
        script_contents = script.read_bytes()
        self.runtime = {
            **runtime,
            "hubbard_script_sha256": hashlib.sha256(script_contents).hexdigest(),
            "source_script": str(script),
        }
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
                "Another local spin/Hubbard DMRG process is running. Stop it or wait for it to finish."
            ) from error
        self.directory = (
            root / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-hubbard-" + uuid4().hex[:8])
        )
        self.directory.mkdir(parents=True)
        self.started, self.process, self.log, self.closed = time.monotonic(), None, None, False
        try:
            script = self.directory / "hubbard_dmrg.jl"
            script.write_bytes(script_contents)
            self.runtime["hubbard_script"] = str(script)
            write_input(self.directory / "input.toml", self.model, self.order, self.settings)
            (self.directory / "model.json").write_text(
                json.dumps(
                    {
                        "model": self.model,
                        "order": self.order,
                        "settings": self.settings,
                        "runtime": self.runtime,
                    },
                    indent=2,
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
                "JULIA_PKG_OFFLINE": "true",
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

    def result(self):
        if self.poll() is None:
            raise RuntimeError("Hubbard DMRG is still running.")
        try:
            if self.process.returncode != 0:
                raise ValueError(
                    f"Hubbard DMRG stopped; inspect {self.directory / 'julia.log'}.\n"
                    + (self.directory / "julia.log").read_text()[-3000:]
                )
            result = tomllib.loads((self.directory / "result.toml").read_text())
        finally:
            self.close()
        result.update(
            model=self.model,
            directory=str(self.directory),
            runtime=self.runtime,
            resource_estimate=self.resources,
            wall_elapsed_seconds=time.monotonic() - self.started,
            ordering_metrics=ordering_metrics(self.order, interaction_supports(self.model)),
        )
        return result
