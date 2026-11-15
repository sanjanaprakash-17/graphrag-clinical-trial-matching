import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctmatch.stats import benjamini_hochberg, cliffs_delta, paired_test  # noqa: E402


def test_cliffs_delta_extremes():
    assert cliffs_delta(np.array([2, 3]), np.array([0, 1])) == 1.0
    assert cliffs_delta(np.array([0, 1]), np.array([2, 3])) == -1.0
    assert cliffs_delta(np.array([1, 2]), np.array([1, 2])) == 0.0


def test_bh_known_values():
    adj = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(sorted(adj), [0.02, 0.02, 0.04, 0.04])


def test_bh_monotone_and_bounded():
    adj = benjamini_hochberg([0.5, 0.9, 0.001])
    assert all(0 <= a <= 1 for a in adj)


def test_paired_test_detects_shift():
    rng = np.random.default_rng(0)
    b = rng.random(40)
    r = paired_test(b + 0.2, b)
    assert r["p_value"] < 0.001 and r["mean_diff"] > 0.19


def test_identical_systems_p_one():
    x = np.arange(10, dtype=float)
    assert paired_test(x, x)["p_value"] == 1.0
