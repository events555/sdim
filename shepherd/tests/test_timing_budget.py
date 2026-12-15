"""_timing.time_budget: unscaled in a normal build, scaled only under a sanitizer or by request."""

import pytest

import _timing


def test_budget_is_unscaled_without_a_sanitizer(monkeypatch):
    if _timing.sanitizer_loaded():
        pytest.skip("this process runs under a sanitizer")
    monkeypatch.delenv("SDIM_TEST_TIME_SCALE", raising=False)
    assert _timing.time_budget(2.0) == 2.0


def test_budget_scales_by_the_environment(monkeypatch):
    monkeypatch.setenv("SDIM_TEST_TIME_SCALE", "3")
    assert _timing.time_budget(2.0) == 6.0
    for bad in ("0.5", "nan", "-2"):
        monkeypatch.setenv("SDIM_TEST_TIME_SCALE", bad)
        with pytest.raises(ValueError, match="SDIM_TEST_TIME_SCALE"):
            _timing.time_budget(2.0)


def test_budget_scales_under_a_sanitizer(monkeypatch):
    monkeypatch.delenv("SDIM_TEST_TIME_SCALE", raising=False)
    monkeypatch.setattr(_timing, "sanitizer_loaded", lambda: True)
    assert _timing.time_budget(2.0) == 2.0 * _timing.SANITIZER_SCALE
