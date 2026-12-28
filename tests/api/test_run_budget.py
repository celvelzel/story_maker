"""The API reads the run budget from the environment, and checks it.

The budget used to be a constant inside the runtime, so a deployment
could not give a turn more room.  It can now, but only within limits,
and only while it still fits inside the reservation lease: a lease that
expires mid-run would let a duplicate request take the turn over and
pay for a second model call.
"""
import pytest

from apps.api.main import (
    DEFAULT_AGENT_MAX_STEPS,
    DEFAULT_AGENT_TOTAL_TIMEOUT_SECONDS,
    DEFAULT_TURN_RESERVATION_LEASE_SECONDS,
    TURN_SUBMISSION_MARGIN_SECONDS,
    build_runtime_budget,
    read_lease_seconds,
    read_positive_float,
    read_positive_int,
)
from apps.api.main import create_app


def test_the_app_runs_with_the_budget_the_environment_names(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_STEPS", "7")
    monkeypatch.setenv("AGENT_TOTAL_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("TURN_RESERVATION_LEASE_SECONDS", "300")
    app = create_app()
    runtime = app.state.runtime_factory()
    assert runtime.max_steps == 7
    assert runtime.total_timeout_seconds == 45.0


def test_the_defaults_are_the_ones_the_runtime_always_used():
    assert DEFAULT_AGENT_MAX_STEPS == 4
    # The timeout was raised from 30 to 180 seconds: a measured turn on a
    # real reasoning model took 97 seconds over three model calls, and
    # the shorter budget ended those turns with `total_timeout` before
    # the model could answer.
    assert DEFAULT_AGENT_TOTAL_TIMEOUT_SECONDS == 180.0
    assert DEFAULT_TURN_RESERVATION_LEASE_SECONDS == 240.0


def test_an_environment_without_a_budget_keeps_the_defaults(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_STEPS", raising=False)
    monkeypatch.delenv("AGENT_TOTAL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("TURN_RESERVATION_LEASE_SECONDS", raising=False)
    assert build_runtime_budget() == (4, 180.0)


def test_the_environment_can_raise_the_budget(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_STEPS", "8")
    monkeypatch.setenv("AGENT_TOTAL_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("TURN_RESERVATION_LEASE_SECONDS", "300")
    assert build_runtime_budget() == (8, 90.0)


@pytest.mark.parametrize("value", ["0", "-1", "33", "abc", "2.5"])
def test_an_invalid_step_budget_is_refused(monkeypatch, value):
    monkeypatch.setenv("AGENT_MAX_STEPS", value)
    with pytest.raises(ValueError, match="AGENT_MAX_STEPS"):
        read_positive_int("AGENT_MAX_STEPS", default=4, upper=32)


@pytest.mark.parametrize("value", ["0", "-5", "601", "abc"])
def test_an_invalid_timeout_budget_is_refused(monkeypatch, value):
    monkeypatch.setenv("AGENT_TOTAL_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="AGENT_TOTAL_TIMEOUT_SECONDS"):
        read_positive_float("AGENT_TOTAL_TIMEOUT_SECONDS", default=30.0, upper=600.0)


def test_a_budget_that_outlasts_the_lease_is_refused(monkeypatch):
    monkeypatch.setenv("AGENT_TOTAL_TIMEOUT_SECONDS", "300")
    monkeypatch.delenv("AGENT_MAX_STEPS", raising=False)
    with pytest.raises(ValueError, match="reservation lease"):
        build_runtime_budget()


def test_the_default_budget_fits_the_default_lease(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_STEPS", raising=False)
    monkeypatch.delenv("AGENT_TOTAL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("TURN_RESERVATION_LEASE_SECONDS", raising=False)
    _max_steps, total_timeout = build_runtime_budget()
    assert total_timeout + TURN_SUBMISSION_MARGIN_SECONDS < DEFAULT_TURN_RESERVATION_LEASE_SECONDS


def test_an_invalid_lease_is_refused(monkeypatch):
    monkeypatch.setenv("TURN_RESERVATION_LEASE_SECONDS", "0")
    with pytest.raises(ValueError, match="TURN_RESERVATION_LEASE_SECONDS"):
        read_lease_seconds()
