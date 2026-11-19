from base64 import b64decode
from html.parser import HTMLParser
from io import BytesIO
from types import SimpleNamespace

import ipywidgets as ipw
import pytest

from aiidalab_itensor_spectra import widgets


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs))


@pytest.mark.parametrize("sector,prefix", [("__single__", ""), ("sz_p1", "sz_p1_")])
@pytest.mark.parametrize("filename,payload", [
    ("spectrum.tsv", b"state\tsite\tomega_meV\tchi\n1\t2\t0.5\t0.75\n"),
    ('résumé \"spin\" &.txt', "exact UTF-8: ω\n<&>\n".encode()),
])
def test_result_links_download_exact_bytes_without_server_paths(
    monkeypatch, tmp_path, sector, prefix, filename, payload
):
    source = SimpleNamespace(filename=filename, open=lambda mode: BytesIO(payload))
    monkeypatch.setattr(widgets.orm, "load_node", lambda uuid: source)
    # Keep the broken implementation's absolute export writes inside this test.
    monkeypatch.setattr(widgets, "Path", lambda value: tmp_path, raising=False)
    displayed = []
    monkeypatch.setattr(widgets, "display", displayed.append)
    viewer = SimpleNamespace(
        node_uuid="source-uuid", sector=SimpleNamespace(value=sector),
        output_uuids={"spectrum": "result-uuid"}, download_output=ipw.Output(),
    )

    widgets.ResultsViewer.downloads(viewer, None)

    parser = Links()
    for item in displayed:
        parser.feed(item._repr_html_())
    assert len(parser.links) == 1
    link = parser.links[0]
    assert link["download"] == prefix + filename
    assert link["href"].startswith("data:text/plain;base64,")
    assert b64decode(link["href"].split(",", 1)[1], validate=True) == payload
    assert not list(tmp_path.iterdir())


def test_no_selected_source_does_not_offer_downloads(monkeypatch):
    monkeypatch.setattr(widgets.orm, "load_node", lambda uuid: pytest.fail("No source"))
    viewer = SimpleNamespace(node_uuid=None)
    widgets.ResultsViewer.downloads(viewer, None)


@pytest.mark.parametrize("callback", ["load", "_load_selected_sector"])
def test_changing_source_or_sector_clears_entire_previous_result(monkeypatch, callback):
    from unittest.mock import Mock

    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "query_records", lambda: [])
    viewer = widgets.ResultsViewer()
    viewer.result_node_uuid = "previous"
    viewer.output_uuids = {"spectrum": "old-file"}
    viewer.spectra = {1: {}}
    viewer.timings = [{"old": True}]
    viewer.input_summary.value = viewer.task_details.value = "previous result"
    viewer.graph_view.children = (ipw.Label("old graph"),)
    viewer.openbis_export.body.children = (ipw.Label("old export"),)
    viewer.openbis_export.source_uuid = "previous"
    clear = Mock()
    monkeypatch.setattr(viewer.download_output, "clear_output", clear)
    if callback == "load":
        node = SimpleNamespace(uuid="old-ensemble", process_label="SpinSectorEnsembleWorkChain",
                               is_finished_ok=True, outputs={"sector_spectra": {}})
        viewer.calculation.options = [node.uuid]
        viewer.calculation.value = node.uuid
        monkeypatch.setattr(widgets.orm, "load_node", lambda uuid: node)
        monkeypatch.setattr(widgets, "recovery_for_node", lambda node: None)
    getattr(viewer, callback)()
    if callback == "load":
        assert "predates" in viewer.summary.value
    assert not viewer.input_summary.value and not viewer.spectra and not viewer.timings
    assert not viewer.graph_view.children and not viewer.task_details.value
    assert viewer.output_uuids == {} and viewer.download_button.disabled
    assert not viewer.openbis_export.body.children and viewer.openbis_export.prepare.disabled
    assert viewer.openbis_export.source() is None and viewer.openbis_export.source_uuid is None
    clear.assert_called_with(wait=False)
