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
@pytest.mark.parametrize("previous_result", ["impurity-result", "mixed-sector-result"])
def test_reloading_or_changing_sector_discards_previous_downloads(callback, previous_result):
    from types import MethodType
    from unittest.mock import Mock

    viewer = SimpleNamespace(
        node_uuid="previous-source", calculation=SimpleNamespace(value=None),
        sector=SimpleNamespace(value=None), summary=SimpleNamespace(value=""),
        output_uuids={"spectrum": previous_result}, download_output=Mock(),
    )
    # Exercise the actual callbacks on both old and corrected implementations.
    clear = getattr(widgets.ResultsViewer, "_clear_downloads", lambda self: None)
    viewer._clear_downloads = MethodType(clear, viewer)

    getattr(widgets.ResultsViewer, callback)(viewer)

    assert viewer.output_uuids == {}
    viewer.download_output.clear_output.assert_called_once_with(wait=False)
