"""Ranking metrics. Grades follow TREC CT 2021: 2 = eligible, 1 = excluded, 0 = not relevant.

nDCG uses the graded gains (2/1/0). Precision@k counts only 'eligible' (grade 2) as relevant,
which is the strict TREC CT definition; a relaxed variant (grade >= 1) is also provided.
Unjudged documents are treated as non-relevant (standard TREC practice).
"""
from __future__ import annotations

import math


def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranking: list[str], qrel: dict[str, int], k: int = 10) -> float:
    gains = [qrel.get(d, 0) for d in ranking[:k]]
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def precision_at_k(ranking: list[str], qrel: dict[str, int], k: int = 10, min_grade: int = 2) -> float:
    top = ranking[:k]
    return sum(1 for d in top if qrel.get(d, 0) >= min_grade) / k


def recall_at_k(ranking: list[str], qrel: dict[str, int], k: int = 100, min_grade: int = 2) -> float:
    rel = {d for d, g in qrel.items() if g >= min_grade}
    if not rel:
        return 0.0
    return len(rel & set(ranking[:k])) / len(rel)


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per-topic metrics for a run {topic: ranked nct ids}."""
    out = {}
    for t, ranking in run.items():
        q = qrels.get(t, {})
        out[t] = {
            "ndcg@10": ndcg_at_k(ranking, q, 10),
            "P@10": precision_at_k(ranking, q, 10),
            "P@5": precision_at_k(ranking, q, 5),
            "P@10_relaxed": precision_at_k(ranking, q, 10, min_grade=1),
            "recall@100": recall_at_k(ranking, q, 100),
        }
    return out


def mean_metrics(per_topic: dict[str, dict[str, float]]) -> dict[str, float]:
    keys = next(iter(per_topic.values())).keys()
    return {k: sum(v[k] for v in per_topic.values()) / len(per_topic) for k in keys}
