"""Common openBIS handoff for AiiDA workflows and local model results."""

import json
from html import escape
from importlib.metadata import version

import ipywidgets as ipw
import numpy as np


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {
            (",".join(map(str, key)) if isinstance(key, tuple) else str(key)): _plain(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def snapshot_arguments(kind, results):
    if (
        kind not in {"spin_graph", "hubbard"}
        or not results
        or any(result is None for result in results)
    ):
        raise ValueError("Solve the current model before preparing an export.")
    rows = _plain(results)
    solvers = {row.get("solver", "DMRG" if "sweeps" in row else "ED") for row in rows}
    if len(solvers) != 1:
        raise ValueError("The result set has mixed solver identities.")
    solver = solvers.pop()
    if solver not in {"ED", "DMRG"}:
        raise ValueError("Unsupported model solver.")
    payload = {
        "kind": kind,
        "solver": solver,
        "title": ("Spin graph" if kind == "spin_graph" else "Hubbard model") + " / " + solver,
        "converged": all(row.get("diagnostics_passed", solver == "ED") for row in rows),
        "units": {"energy": "meV" if kind == "spin_graph" else "eV"},
        "energy_reference": "Hamiltonian as defined by the saved model; no ab-initio or ionic reference is inferred.",
        "software": {"aiidalab-itensor-spectra": version("aiidalab-itensor-spectra")},
        "results": rows,
        "external_files": "Local run-directory and checkpoint paths are references only; their contents are not copied.",
        "tuple_key_convention": "Spin-pair correlation keys i,j use original one-based site labels.",
    }
    content = json.dumps(payload, allow_nan=False, indent=2).encode()
    return {"payload": payload, "files": {"model-results.json": content}}


class OpenbisExportPanel(ipw.VBox):
    """Resolve the result at click time; retain only plain data/UUIDs."""

    def __init__(self, source):
        self.source = source
        self.prepare = ipw.Button(
            description="Prepare openBIS export", icon="upload", layout=ipw.Layout(width="auto")
        )
        self.status = ipw.HTML()
        self.body = ipw.VBox()
        self.source_uuid = None
        self._task = None
        self.prepare.on_click(self._prepare)
        super().__init__([self.prepare, self.status, self.body])

    def _prepare(self, _=None):
        if self.prepare.disabled:
            return
        self.prepare.disabled = True
        try:
            from aiida_openbis.snapshots import run_recording_callback

            self._task = run_recording_callback(self._record_and_review)
        except ImportError:
            self.status.value = "Install the openBIS app with model export support to use this action."
            self.prepare.disabled = False

    def clear_result(self):
        self.source_uuid = None
        self.status.value = ""
        for child in self.body.children:
            child.close()
        self.body.children = ()

    def _record_and_review(self):
        self.clear_result()
        try:
            from aiida_openbis.export import make_export_widget

            source = self.source()
            if isinstance(source, dict):
                from aiida_openbis.snapshots import save_snapshot

                source = save_snapshot(**source)
            if not source:
                raise ValueError("Load a completed result first.")
            self.source_uuid = str(source)
            self.status.value = f"Result: <code>{escape(str(source))}</code>. Review the destination and result cards below."
            self.body.children = (make_export_widget(str(source)),)
        except ImportError:
            self.status.value = (
                "Install the openBIS app with model export support to use this action."
            )
        except Exception:
            # pyBIS errors may contain credentials; never render their text.
            saved = f" Saved result UUID: {escape(self.source_uuid)}." if self.source_uuid else ""
            self.status.value = (
                "Could not prepare the export. Load a completed current result and check the ELN connection."
                + saved
            )
        finally:
            self.prepare.disabled = False
