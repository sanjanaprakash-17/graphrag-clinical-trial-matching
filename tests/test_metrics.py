import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctmatch.metrics import ndcg_at_k, precision_at_k, recall_at_k  # noqa: E402


def test_perfect_ranking_ndcg_is_one():
    q = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], q, 10) == 1.0


def test_worst_ranking_less_than_one():
    q = {"a": 2, "b": 1}
    assert ndcg_at_k(["b", "a"], q, 10) < 1.0


def test_ndcg_known_value():
    q = {"a": 2}
    # relevant doc at rank 2 -> gain 2/log2(3), ideal 2/log2(2)
    assert math.isclose(ndcg_at_k(["x", "a"], q, 10), 1 / math.log2(3))


def test_precision_strict_vs_relaxed():
    q = {"a": 2, "b": 1}
    assert precision_at_k(["a", "b", "c", "d", "e"], q, 5) == 0.2
    assert precision_at_k(["a", "b", "c", "d", "e"], q, 5, min_grade=1) == 0.4


def test_recall():
    q = {"a": 2, "b": 2}
    assert recall_at_k(["a", "x"], q, 100) == 0.5


def test_no_relevant_gives_zero():
    assert ndcg_at_k(["a"], {"a": 0}, 10) == 0.0
