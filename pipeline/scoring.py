"""Module 3+4: Normalization and CSS scoring.

Percentile ranking, directional anomaly scoring, and composite
suspiciousness score (additive and multiplicative).
"""

import numpy as np
from scipy.stats import rankdata

# Directions per Table 2.6: '↓' = lower tail suspicious, '↑' = upper tail suspicious
DIRECTIONS = ["down", "down", "up", "down", "down", "up", "up", "down", "up", "down", "down"]
#               f1      f2     f3    f4      f5      f6    f7     f8     f9    f10     f11


def percentile_rank(X: np.ndarray) -> np.ndarray:
    """Compute percentile ranks for each column. Output in [0, 1]."""
    N = X.shape[0]
    ranks = np.zeros_like(X, dtype=np.float64)
    for col in range(X.shape[1]):
        ranks[:, col] = rankdata(X[:, col], method="average") / N
    return ranks


def directional_score(ranks: np.ndarray, directions: list[str] | None = None) -> np.ndarray:
    """Convert percentile ranks to anomaly scores [0, 1].

    Upper tail: a = max(0, r - 0.5) * 2
    Lower tail: a = max(0, 0.5 - r) * 2
    """
    if directions is None:
        directions = DIRECTIONS
    scores = np.zeros_like(ranks, dtype=np.float64)
    for col, d in enumerate(directions):
        if d == "up":
            scores[:, col] = np.maximum(0, ranks[:, col] - 0.5) * 2
        else:
            scores[:, col] = np.maximum(0, 0.5 - ranks[:, col]) * 2
    return scores


def css_additive(anomaly_scores: np.ndarray) -> np.ndarray:
    """CSS_add = (1/n) * sum(a_i) for each user."""
    n = anomaly_scores.shape[1]
    return anomaly_scores.mean(axis=1)


def css_multiplicative(anomaly_scores: np.ndarray) -> np.ndarray:
    """CSS_mult = prod(1 + a_i) for each user."""
    return np.prod(1 + anomaly_scores, axis=1)


def compute_css(X: np.ndarray, X_ref: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Full CSS pipeline.

    Args:
        X: feature matrix to score (N, 11)
        X_ref: reference population for percentile ranks (pre-injection).
               If None, uses X itself.

    Returns dict with 'css_add', 'css_mult', 'anomaly_scores', 'ranks'.
    """
    if X_ref is None:
        X_ref = X

    # Rank X values against X_ref distribution
    N_ref = X_ref.shape[0]
    ranks = np.zeros_like(X, dtype=np.float64)
    for col in range(X.shape[1]):
        for i in range(X.shape[0]):
            ranks[i, col] = np.searchsorted(np.sort(X_ref[:, col]), X[i, col], side="right") / N_ref

    scores = directional_score(ranks)

    return {
        "css_add": css_additive(scores),
        "css_mult": css_multiplicative(scores),
        "anomaly_scores": scores,
        "ranks": ranks,
    }
