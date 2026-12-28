"""The agent runtime keeps the behaviour the report claims.

The scenarios in ``agent_behaviour_cases`` describe what the runtime is
expected to do.  These tests run them, so a change in the runtime that
breaks one of them fails the build instead of quietly changing the
report.
"""
from __future__ import annotations

from tests.evaluation.agent_behaviour_runner import compute_metrics, run_scenarios


def test_every_scenario_behaves_as_the_report_claims():
    results = run_scenarios()

    failures = [
        f"{result.scenario_id}: " + "; ".join(result.differences)
        for result in results
        if not result.passed
    ]

    assert not failures, "the agent runtime changed its behaviour: " + " | ".join(failures)


def test_the_write_policy_and_the_tool_choice_stay_correct():
    metrics = compute_metrics(run_scenarios())

    assert metrics["write_policy_compliance"] == 1.0
    assert metrics["tool_selection_accuracy"] == 1.0
    assert metrics["pass_rate"] == 1.0
