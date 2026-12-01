"""Run one benchmark session using the shared first-option policy."""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from src.evaluation.benchmark import AUTO_KEYS, DIMENSIONS, default_auto_metrics, default_llm_scores, latency_stats

if TYPE_CHECKING:
    from src.engine.game_engine import GameEngine


def measure_session(
    genre: str, max_turns: int, *, configure: Callable[[GameEngine], None] | None = None,
) -> dict[str, Any]:
    from src.engine.game_engine import GameEngine
    from src.evaluation.llm_judge import judge
    from src.evaluation.metrics import full_evaluation

    latencies: list[float] = []
    error = ""
    try:
        engine = GameEngine(genre=genre)
        if configure:
            configure(engine)
        opening = engine.start_game()
        if configure:
            configure(engine)  # Starting the game can replace engine services.
        options = opening.options

        while len(latencies) < max_turns and options:
            action = options[0].text
            started = time.perf_counter()
            result = engine.process_turn(action)
            latencies.append(time.perf_counter() - started)
            options = result.options

        auto = full_evaluation(
            texts=engine.all_story_texts,
            entity_names=engine.kg_entity_names,
            turn_conflict_counts=engine.turn_conflict_counts,
            kg_turn_stats=engine.kg_density_inputs,
        )
        scores = judge("\n".join(engine.all_story_texts))
        auto_metrics = {key: float(auto.get(key, 0.0)) for key in AUTO_KEYS}
        llm_judge = {
            **{dimension: int(scores.get(dimension, 0)) for dimension in DIMENSIONS},
            "average": float(scores.get("average", 0.0)),
        }
    except Exception as exc:
        auto_metrics = default_auto_metrics()
        llm_judge = default_llm_scores()
        error = str(exc)

    return {
        "turns_executed": len(latencies),
        **{f"response_{name}_s": value for name, value in latency_stats(latencies).items()},
        "auto_metrics": auto_metrics,
        "llm_judge": llm_judge,
        "error": error,
    }
