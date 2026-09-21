import inspect

from aiidalab_itensor_spectra.widgets import RestartWidget, SubmissionWidget


def test_stop_early_is_an_explicit_execution_input():
    source = inspect.getsource(SubmissionWidget.execution_values)
    assert 'self.stop_early.value * 3600' in source
    assert 'wallclock - stop_early_seconds' in source


def test_restart_defaults_are_safe_for_long_daint_segments():
    source = inspect.getsource(RestartWidget.__init__)
    assert 'value=2.0' in source
    assert 'value=10000.0' in source
