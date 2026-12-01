from __future__ import annotations

import json
from pathlib import Path

from tests.evaluation.quality_runner import (
    BENCHMARK_PATH,
    compute_quality_metrics,
    load_benchmark_cases,
    run,
)


def test_benchmark_source_exists() -> None:
    assert BENCHMARK_PATH.exists()


def test_compute_quality_metrics_deterministic_expected_as_predicted() -> None:
    cases = load_benchmark_cases()
    metrics = compute_quality_metrics(cases)

    assert metrics["case_count"] >= 120
    assert metrics["entity_precision"] == 1.0
    assert metrics["entity_recall"] == 1.0
    assert metrics["entity_f1"] == 1.0
    assert metrics["relation_precision"] == 1.0
    assert metrics["relation_recall"] == 1.0
    assert metrics["relation_f1"] == 1.0
    assert metrics["contradiction_rate"] == 0.0
    assert metrics["coreference_accuracy"] == 1.0
    assert metrics["intent_accuracy"] == 1.0
    assert metrics["consistency_rate"] == 1.0


def test_run_baseline_generates_reports(tmp_path: Path) -> None:
    report = run(mode="baseline", report_dir=tmp_path)
    assert report["mode"] == "baseline"

    baseline_path = tmp_path / "baseline_quality.json"
    latest_path = tmp_path / "latest_quality.json"
    assert baseline_path.exists()
    assert latest_path.exists()

    baseline_json = json.loads(baseline_path.read_text(encoding="utf-8"))
    latest_json = json.loads(latest_path.read_text(encoding="utf-8"))
    assert baseline_json["metrics"] == latest_json["metrics"]


def test_run_compare_against_baseline_generates_delta(tmp_path: Path) -> None:
    run(mode="baseline", report_dir=tmp_path)
    report = run(mode="compare", against="baseline", report_dir=tmp_path)

    assert report["mode"] == "compare"
    assert "delta" in report
    assert report["delta"]["entity_f1"] == 0.0
    assert report["delta"]["relation_f1"] == 0.0
    assert report["delta"]["coreference_accuracy"] == 0.0
    assert report["delta"]["intent_accuracy"] == 0.0
    assert report["delta"]["consistency_rate"] == 0.0


def test_two_consecutive_baseline_runs_are_identical(tmp_path: Path) -> None:
    report1 = run(mode="baseline", report_dir=tmp_path)
    report2 = run(mode="baseline", report_dir=tmp_path)
    assert report1["metrics"] == report2["metrics"]
