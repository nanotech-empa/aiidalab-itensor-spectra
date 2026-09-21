import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("name", ["submit.ipynb", "search.ipynb", "restart.ipynb", "view.ipynb"])
def test_notebook_json(name):
    notebook = json.loads(Path(name).read_text())
    assert notebook["nbformat"] == 4
    assert notebook["cells"]
