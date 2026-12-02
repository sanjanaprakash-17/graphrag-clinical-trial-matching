"""Step 12: fine-grained fusion-weight analysis, with a measure that explains the sharp drop seen in the coarse grid.

For each graph weight w the fused ranking is built from the stored run files (top-100 lists) and scored with nDCG@10.
The explanatory measure is the average number of the graph's own top-10 trials that enter the fused top-10 (and, for
dense+graph, the number of fused top-10 trials that are not in the dense top-10): when the graph's weight reaches the
weight of the other rankings, graph-only trials start to displace the text rankings' trials in the top 10.

Usage: python scripts/12_fusion_fine_grid.py   ->   results/fusion_fine_grid.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics  # noqa: E402
from ctmatch.metrics import ndcg_at_k  # noqa: E402
from ctmatch.retrievers import rrf  # noqa: E402

DG = [round(0.30 + 0.02 * i, 2) for i in range(16)]            # 0.30 ... 0.60, dense weight = 1 - w
TW = [round(0.50 + 0.25 * i, 2) for i in range(9)]             # 0.50 ... 2.50, BM25 and dense weights = 1


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    runs = ROOT / "results" / "runs"
    dense = json.loads((runs / "dense.json").read_text())
    bm25 = json.loads((runs / "bm25.json").read_text())
    graph = json.loads((runs / "graph_only.json").read_text())
    K, RK = cfg["retrieval"]["top_k"], cfg["fusion"]["rrf_k"]
    tids = sorted(topics, key=int)
    rows = []

    def evaluate(system, w, fuse, base_top10):
        nd, from_graph, new_vs_base = [], [], []
        for t in tids:
            fused = [d for d, _ in fuse(t, w)][:K]
            nd.append(ndcg_at_k(fused, qrels.get(t, {}), 10))
            from_graph.append(len(set(fused[:10]) & set(graph[t][:10])))
            new_vs_base.append(len(set(fused[:10]) - set(base_top10(t))))
        rows.append({"system": system, "graph_weight": w, "ndcg@10": float(np.mean(nd)),
                     "graph_top10_in_fused_top10": float(np.mean(from_graph)),
                     "fused_top10_not_in_text_top10": float(np.mean(new_vs_base))})

    for w in DG:
        evaluate("dense+graph", w, lambda t, w: rrf([dense[t], graph[t]], [1 - w, w], RK), lambda t: dense[t][:10])
    base_rrf = {t: [d for d, _ in rrf([bm25[t], dense[t]], None, RK)][:10] for t in tids}
    for w in TW:
        evaluate("bm25+dense+graph", w, lambda t, w: rrf([bm25[t], dense[t], graph[t]], [1.0, 1.0, w], RK), lambda t: base_rrf[t])
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "fusion_fine_grid.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
