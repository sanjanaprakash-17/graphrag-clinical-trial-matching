"""Step 11: robustness check of the nDCG@10 significance results with a paired randomisation test and paired t-test.

Smucker, Allan and Carterette (2007) recommend randomisation/bootstrap/t-tests over the Wilcoxon signed-rank test for
IR system comparison, so the main comparisons (script 04, Wilcoxon) are re-tested here. The randomisation test flips the
sign of each paired per-topic difference at random (100,000 times, seed 42) and compares the mean difference with the
observed one. P-values are corrected across the 7 pre-specified comparisons with Benjamini-Hochberg.

Usage: python scripts/11_robustness_tests.py   ->   results/robustness_tests.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.stats import benjamini_hochberg  # noqa: E402

PAIRS = [("hybrid_graphrag", "dense"), ("hybrid_graphrag", "bm25"), ("hybrid_graphrag", "bm25_dense_rrf"),
         ("hybrid_bm25_dense_graph", "dense"), ("hybrid_bm25_dense_graph", "bm25_dense_rrf"),
         ("graph_only", "dense"), ("bm25_dense_rrf", "dense")]
N_PERM = 100_000


def per_topic(name: str) -> pd.Series:
    d = pd.read_csv(ROOT / "results" / "runs" / f"{name}_per_topic.csv", index_col=0)
    d.index = d.index.astype(str)
    return d["ndcg@10"].astype(float)


def main() -> None:
    rng = np.random.default_rng(42)
    sig = pd.read_csv(ROOT / "results" / "significance.csv")
    sig = sig[(sig.subset == "all_75") & (sig.metric == "ndcg@10")].set_index(["system", "baseline"])
    rows = []
    for a, b in PAIRS:
        x, y = per_topic(a), per_topic(b)
        idx = x.index.intersection(y.index)
        d = (x[idx] - y[idx]).values
        obs = abs(d.mean())
        signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(d)))
        perm = np.abs((signs * d).mean(axis=1))
        p_rand = (np.sum(perm >= obs - 1e-15) + 1) / (N_PERM + 1)
        rows.append({"system": a, "baseline": b, "n_topics": len(d), "mean_diff": d.mean(), "p_randomisation": p_rand,
                     "p_paired_t": float(ttest_rel(x[idx], y[idx]).pvalue), "p_wilcoxon_BH": float(sig.loc[(a, b), "p_adj_BH"])})
    df = pd.DataFrame(rows)
    df["p_randomisation_BH"] = benjamini_hochberg(df["p_randomisation"].tolist())
    df["p_paired_t_BH"] = benjamini_hochberg(df["p_paired_t"].tolist())
    df["sig_wilcoxon"] = df["p_wilcoxon_BH"] < 0.05
    df["sig_randomisation"] = df["p_randomisation_BH"] < 0.05
    df["sig_t"] = df["p_paired_t_BH"] < 0.05
    df.to_csv(ROOT / "results" / "robustness_tests.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
