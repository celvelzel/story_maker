"""Contracts for the two benchmark reports."""
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.eval import run_eval_benchmark as general
from scripts.eval import run_kg_on_off_benchmark as comparison
from src.engine import game_engine
from src.evaluation import llm_judge, metrics


def test_kg_report_uses_the_same_condition_for_values_and_winner():
    report = comparison._render_report(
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



def test_benchmark_entrypoints_share_turns_and_metrics_without_changing_conditions(monkeypatch):
    option = SimpleNamespace(text="first option")
    played = []

    class FakeEngine:
        all_story_texts = ["Opening", "Next turn"]
        kg_entity_names = ["Hero"]
        turn_conflict_counts = [0]
        kg_density_inputs = []

        def __init__(self, *, genre):
            self.conflict_det = SimpleNamespace(check_all=lambda *_: ["conflict"])

        def _current_kg_summary(self):
            return "enabled"

        def start_game(self):
            self.conflict_det = SimpleNamespace(check_all=lambda *_: ["conflict"])
            return SimpleNamespace(options=[option, SimpleNamespace(text="other option")])

        def process_turn(self, action):
            played.append((action, self._current_kg_summary(), self.conflict_det.check_all()))
            return SimpleNamespace(options=[])

    monkeypatch.setattr(game_engine, "GameEngine", FakeEngine)
    score = Mock(return_value={"consistency": 8, "average": 8.0})
    evaluate = Mock(return_value={"distinct_1": 0.75})
    monkeypatch.setattr(llm_judge, "judge", score)
    monkeypatch.setattr(metrics, "full_evaluation", evaluate)

    normal = asdict(general.run_one_session(1, "fantasy", 2))
    disabled = asdict(comparison.run_one_session(1, "kg_off", "fantasy", 2))

    assert disabled.pop("condition") == "kg_off"
    assert normal.keys() == disabled.keys()
    for key in ("session_id", "genre", "turns_executed", "auto_metrics", "llm_judge", "error"):
        assert normal[key] == disabled[key]
    assert normal["turns_executed"] == 1
    assert normal["auto_metrics"]["distinct_1"] == 0.75
    assert normal["llm_judge"]["average"] == 8.0
    assert played == [("first option", "enabled", ["conflict"]), ("first option", "", [])]
    assert evaluate.call_count == score.call_count == 2
    evaluate.assert_called_with(
        texts=["Opening", "Next turn"], entity_names=["Hero"], turn_conflict_counts=[0], kg_turn_stats=[],
    )
    score.assert_called_with("Opening\nNext turn")
