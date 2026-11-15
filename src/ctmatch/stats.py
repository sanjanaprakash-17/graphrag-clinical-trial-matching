"""Paired significance testing: Wilcoxon signed-rank, Cliff's delta, bootstrap CI, BH correction."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta in [-1, 1]: P(a > b) - P(a < b) over all pairs."""
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def magnitude(d: float) -> str:
    d = abs(d)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def bootstrap_ci(diff: np.ndarray, n: int = 10000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def benjamini_hochberg(p: list[float]) -> list[float]:
    """BH-adjusted p-values (FDR control)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank, idx in zip(range(m, 0, -1), order[::-1]):
        prev = min(prev, p[idx] * m / rank)
        adj[idx] = prev
    return adj.tolist()


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare per-topic scores a (system) vs b (baseline), two-sided."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    try:
        p = float(wilcoxon(a, b, zero_method="wilcox").pvalue) if np.any(diff != 0) else 1.0
    except ValueError:
        p = 1.0
    lo, hi = bootstrap_ci(diff)
    d = cliffs_delta(a, b)
    return {"mean_a": a.mean(), "mean_b": b.mean(), "mean_diff": diff.mean(), "ci_low": lo, "ci_high": hi,
            "p_value": p, "cliffs_delta": d, "effect": magnitude(d)}
