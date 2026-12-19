"""Evaluation & Statistical Significance Utilities (Wilcoxon, Holm-Bonferroni, Cohen's d, Fleiss' kappa)."""

from typing import List, Tuple
import numpy as np
from scipy.stats import wilcoxon


def compute_factscore(audit_log: List[dict]) -> float:
    if not audit_log:
        return 0.0
    passed = sum(1 for row in audit_log if row.get("status") == "PASS")
    return 100.0 * passed / len(audit_log)


def wilcoxon_report(proposed: List[float], baseline: List[float]) -> dict:
    stat, p_val = wilcoxon(proposed, baseline)
    diffs = np.asarray(proposed) - np.asarray(baseline)
    cohens_d = float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-9))
    return {
        "mean_diff": float(np.mean(diffs)),
        "wilcoxon_W": float(stat),
        "p_value": float(p_val),
        "cohens_d": cohens_d,
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """ratings_matrix shape: (n_items, n_categories) with counts of raters per cell."""
    n_items, _ = ratings_matrix.shape
    n_raters = float(np.sum(ratings_matrix[0]))
    p_j = np.sum(ratings_matrix, axis=0) / (n_items * n_raters)
    p_i = (np.sum(ratings_matrix ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    return (p_bar - p_e) / (1.0 - p_e + 1e-9)
