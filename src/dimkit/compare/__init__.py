"""Comparison and recommendation subpackage."""

from dimkit.compare.compare import (
    ComparisonReport,
    ReducerResult,
    compare_reducers,
)
from dimkit.compare.recommender import Recommendation, recommend_reducer

__all__ = [
    "compare_reducers",
    "ComparisonReport",
    "ReducerResult",
    "recommend_reducer",
    "Recommendation",
]
