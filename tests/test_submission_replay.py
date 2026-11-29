"""Exercise normal widget click delivery without an AiiDA profile or daemon."""

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from aiidalab_itensor_spectra import widgets
from aiidalab_itensor_spectra.process import CodePair
pytest_plugins = ["aiida.tools.pytest_fixtures"]


def isolated_form(monkeypatch, restart):
    pair = CodePair("0.4.3", "localhost", str(uuid4()), str(uuid4()))
    monkeypatch.setattr(widgets, "load_profile", lambda: None)
    monkeypatch.setattr(widgets, "find_code_pairs", lambda: [pair])
    launch = Mock(side_effect=lambda *_: SimpleNamespace(uuid=uuid4(), label="test dimer"))
    if restart:
        source = SimpleNamespace(uuid=str(uuid4()), pk=1, label="test source", can_restart=True)
        computer = SimpleNamespace(uuid=uuid4(), label="localhost")
        preserved = {
            "restart_folder": SimpleNamespace(computer=computer),
            "ground_state_metadata": SimpleNamespace(get_dict=lambda: {}),
            "spectral_parameters": SimpleNamespace(get_dict=lambda: {}),
        }
        monkeypatch.setattr(widgets, "query_records", lambda: [source])
        monkeypatch.setattr(widgets.orm, "load_node", lambda _: source)
        monkeypatch.setattr(widgets.orm, "load_code", lambda _: SimpleNamespace(computer=computer))
        monkeypatch.setattr(widgets, "restart_source_nodes", lambda _: preserved)
        monkeypatch.setattr(widgets, "build_restart_workchain", lambda **options: options)
        monkeypatch.setattr(widgets, "submit_restart_workchain", launch)
        form = widgets.RestartWidget()
    else:
        monkeypatch.setattr(widgets, "build_workchain", lambda **options: options)
        monkeypatch.setattr(widgets, "submit_workchain", launch)
        form = widgets.SubmissionWidget()
    return form, launch


@pytest.mark.parametrize("restart", [False, True], ids=["submit", "continue"])
def test_replayed_click_then_changed_or_intentional_repeat(monkeypatch, restart):
    form, launch = isolated_form(monkeypatch, restart)
    form.submit_button.click()
    form.submit_button.click()
    assert launch.call_count == 1
    assert "Already submitted" in form.status.value
    assert str(form.submitted_process_uuid) in form.status.value
    form.repeat_button.click()
    assert launch.call_count == 1
    form.submit_button.click()
    assert launch.call_count == 2
    form.max_nodes.value += 1
    form.submit_button.click()
    assert launch.call_count == 3
    form.submit_button.click()
    assert launch.call_count == 3


@pytest.mark.parametrize("restart", [False, True], ids=["submit", "continue"])
def test_failure_allows_retry_and_inflight_click_is_ignored(monkeypatch, restart):
    form, launch = isolated_form(monkeypatch, restart)
    def fail_then_accept(*args):
        if launch.call_count == 1:
            raise ValueError("test validation failure")
        assert form.submit_button.disabled
        if launch.call_count == 2:
            form.submit_button.click()
        return SimpleNamespace(uuid=uuid4(), label="accepted")
    launch.side_effect = fail_then_accept
    form.submit_button.click()
    assert "test validation failure" in form.status.value
    form.submit_button.click()
    assert launch.call_count == 2
    assert form.submitted_process_uuid



def test_duplicate_click_reaches_real_builder_and_engine_boundary_once(
    aiida_profile, aiida_localhost, monkeypatch
):
    from aiida import orm
    from aiidalab_itensor_spectra import process

    for label, plugin in [("gs", "ground_state"), ("segment", "spectral_segment")]:
        orm.InstalledCode(
            label=f"itensor-spin-{label}-0.4.3-local",
            computer=aiida_localhost,
            filepath_executable="/bin/true",
            default_calc_job_plugin=f"itensor_spin.{plugin}",
        ).store()

    builders = []
    def accept(builder):
        builders.append(builder)
        return orm.WorkChainNode().store()

    monkeypatch.setattr(process, "submit", accept)
    form = widgets.SubmissionWidget()
    form.submit_button.click()
    form.submit_button.click()
    assert len(builders) == 1, form.status.value
    assert builders[0].ground_state_code.computer.uuid == aiida_localhost.uuid
    receipt = orm.load_node(form.submitted_process_uuid)
    assert receipt.base.extras.get("hamiltonian_model") == form.model.value
