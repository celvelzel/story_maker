"""The numbers every benchmark report is made of.

Two benchmarks run from ``scripts/eval``: one compares the platform over
several genres, the other compares it with the knowledge graph switched
on and off.  They measure different things, but they summarise the same
measurements the same way, so the summary is written once here.
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, List

#: The automatic metrics that ``src.evaluation.metrics.full_evaluation``
#: returns, in the order the reports list them.
AUTO_KEYS: List[str] = [
    "distinct_1",
    "distinct_2",
    "distinct_3",
    "self_bleu",
    "entity_coverage",
    "consistency_rate",
    "type_token_ratio",
    "flesch_reading_ease",
    "lexical_overlap",
    "graph_density_average",
    "graph_density_delta",
]

#: The dimensions the LLM judge scores.
DIMENSIONS: List[str] = [
    "narrative_quality",
    "consistency",
    "player_agency",
    "creativity",
    "pacing",
    "option_relevance",
    "causal_link",
    "local_coherence",
]


def percentile(values: List[float], p: float) -> float:
    """Return the p-th percentile of the values, linearly interpolated."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    sorted_vals = sorted(values)
    pos = (len(sorted_vals) - 1) * p
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_vals[low]
    frac = pos - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def latency_stats(latencies: List[float]) -> Dict[str, float]:
    """Return the latency summary the reports show."""
    if not latencies:
        return {
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    return {
        "mean": statistics.fmean(latencies),
        "p50": percentile(latencies, 0.50),
        "p90": percentile(latencies, 0.90),
        "p95": percentile(latencies, 0.95),
        "std": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        "min": min(latencies),
        "max": max(latencies),
    }


def default_auto_metrics() -> Dict[str, float]:
    """Return the automatic metrics of a session that produced none."""
    return {key: 0.0 for key in AUTO_KEYS}


def default_llm_scores() -> Dict[str, int | float]:
    """Return the judge scores of a session that was never judged."""
    scores: Dict[str, int | float] = {dimension: 0 for dimension in DIMENSIONS}
    scores["average"] = 0.0
    return scores


def format_metric(value: float) -> str:
    """Return a latency or an automatic metric with the precision the reports use."""
    return f"{value:.4f}"


def format_score(value: float) -> str:
    """Return a judge score with the precision the reports use."""
    return f"{value:.2f}"

