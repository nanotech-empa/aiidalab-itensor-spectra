"""Versioned local model runtime, independent of AiiDA's installed backend."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

FILES = (
    "general_graph_dmrg.jl",
    "GenericSpinSites.jl",
    "ITensor_env/Project.toml",
    "ITensor_env/Manifest.toml",
)


def config_path():
    return Path.home() / ".config" / "aiidalab-itensor-spectra" / "model-runtime.json"


def _verified(directory):
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads((directory / "runtime-manifest.json").read_text())
    if manifest.get("format") != "itensor-model-runtime-v1" or set(
        manifest.get("files", {})
    ) != set(FILES):
        raise ValueError("Invalid model runtime manifest.")
    for name, checksum in manifest["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Model runtime checksum mismatch: {name}.")
    return directory, {**manifest, "directory": str(directory)}


def resolve_runtime():
    """Explicit configuration wins; development backends remain usable as fallback."""
    override = os.environ.get("ITENSOR_MODEL_RUNTIME")
    if override:
        return _verified(override)
    path = config_path()
    if path.exists():
        return _verified(json.loads(path.read_text())["directory"])
    spec = importlib.util.find_spec("aiida_itensor_spin")
    if spec and spec.origin:
        engine = Path(spec.origin).resolve().parents[2] / "remote" / "engine"
        if all((engine / name).is_file() for name in FILES):
            return engine, {"directory": str(engine), "source": "development backend checkout"}
    raise ValueError(
        "Local model DMRG is not configured. Configure a separate model runtime; the existing AiiDA backend does not need to be replaced."
    )


def export_runtime(source, destination, revision="HEAD", configure=False):
    """Copy exact committed Julia sources; never install packages or register Codes."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()
    contents = {
        name: subprocess.check_output(
            ["git", "-C", str(source), "show", f"{commit}:remote/engine/{name}"]
        )
        for name in FILES
    }
    manifest = {
        "format": "itensor-model-runtime-v1",
        "repository": "https://github.com/nanotech-empa/aiida-itensor-spin",
        "source_revision": commit,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
    }
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in contents.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (destination / "runtime-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _verified(destination)
    if configure:
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as handle:
            handle.write(json.dumps({"directory": str(destination)}, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Backend Git checkout")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument(
        "--configure",
        action="store_true",
        help="Create the local app runtime configuration; refuses to overwrite it",
    )
    args = parser.parse_args()
    try:
        manifest = export_runtime(args.source, args.destination, args.revision, args.configure)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Runtime configuration: {error}\n")
    print(
        f"Model runtime exported from {manifest['source_revision']} to {args.destination}. No packages installed or Codes changed."
    )


if __name__ == "__main__":
    main()
