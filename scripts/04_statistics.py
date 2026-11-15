"""Step 4: paired significance tests between systems (all 75 topics + oncology subset).

Comparisons are pre-specified: each proposed graph system against the vector-only and
BM25+dense baselines. p-values are Benjamini-Hochberg corrected across all comparisons per metric.
Usage: python scripts/04_statistics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.stats import benjamini_hochberg, paired_test  # noqa: E402

RUNS = ROOT / "results" / "runs"
# Oncology-related TREC CT 2021 topics (cancer diagnosis in the patient description), chosen by manual reading.
ONCOLOGY_TOPICS = ["1", "11", "15", "17", "25", "31", "61"]
COMPARISONS = [
    ("hybrid_graphrag", "dense"),
    ("hybrid_graphrag", "bm25"),
    ("hybrid_graphrag", "bm25_dense_rrf"),
    ("hybrid_bm25_dense_graph", "dense"),
    ("hybrid_bm25_dense_graph", "bm25_dense_rrf"),
    ("graph_only", "dense"),
    ("bm25_dense_rrf", "dense"),
]
METRICS = ["ndcg@10", "P@10"]


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(RUNS / f"{name}_per_topic.csv", index_col=0)
    df.index = df.index.astype(str)
    return df


def run(subset: list[str] | None, label: str) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for a, b in COMPARISONS:
            da, db = load(a), load(b)
            idx = sorted(da.index if subset is None else subset, key=int)
            r = paired_test(da.loc[idx, metric].values, db.loc[idx, metric].values)
            rows.append({"subset": label, "n_topics": len(idx), "metric": metric, "system": a, "baseline": b, **r})
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = np.nan
    for metric in METRICS:
        m = df["metric"] == metric
        df.loc[m, "p_adj_BH"] = benjamini_hochberg(df.loc[m, "p_value"].tolist())
    df["significant_0.05"] = df["p_adj_BH"] < 0.05
    return df


def main() -> None:
    out = pd.concat([run(None, "all_75"), run(ONCOLOGY_TOPICS, "oncology_7")])
    out.to_csv(ROOT / "results" / "significance.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["subset", "metric", "system", "baseline", "mean_diff", "ci_low", "ci_high", "p_adj_BH", "cliffs_delta", "effect"]
    print(out[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
