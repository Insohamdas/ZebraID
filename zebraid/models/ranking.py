"""Ranking helpers for leave-one-out re-identification."""

import numpy as np


def rank_other_samples(distances: np.ndarray, query_index: int) -> np.ndarray:
    """Rank gallery rows by increasing distance, breaking ties by row index."""
    ranked = np.argsort(distances, kind="stable")
    return ranked[ranked != query_index]


def average_precision(matches: np.ndarray) -> float:
    """Average precision for the ranked gallery's relevant samples."""
    positions = np.flatnonzero(matches) + 1
    return float(np.mean(np.arange(1, len(positions) + 1) / positions)) if len(positions) else 0.0
