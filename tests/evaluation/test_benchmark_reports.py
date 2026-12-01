"""Contracts for the two benchmark reports."""
from scripts.eval.run_kg_on_off_benchmark import _render_report


def test_kg_report_uses_the_same_condition_for_values_and_winner():
    report = _render_report(
        genre="fantasy", turns=1, runs=1, results=[],
        kg_on={"auto_metrics": {"distinct_1": 0.8, "self_bleu": 0.2}, "llm_judge": {"average": 8}},
        kg_off={"auto_metrics": {"distinct_1": 0.3, "self_bleu": 0.6}, "llm_judge": {"average": 3}},
    )

    assert "| distinct_1 | 0.8000 | 0.3000 |" in report
    assert "| self_bleu | 0.2000 | 0.6000 |" in report
    assert "| average | 8.00 | 3.00 |" in report
    assert "kg_on 更优 (kg_on=8.00, kg_off=3.00)" in report
    assert "kg_on 胜 2 项, kg_off 胜 0 项" in report
    assert "综合判断：kg_on 更好" in report
