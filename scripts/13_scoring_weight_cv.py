"""Step 13: sensitivity of the hand-set graph scoring weights, with 5-fold cross-validation over topics.

The default scoring weights (script 03) were set by hand and revised once after the first results, and were never checked
on unseen topics. Here three of them are varied over a small fixed grid (27 settings): the age/sex mismatch penalty, the
missing-attribute penalty and the inclusion-match reward. For each setting the graph ranking is recomputed and scored
alone and inside the three-way hybrid (equal fusion weights). Then, over five folds of topics (seed 42), the setting that
maximises the hybrid's mean nDCG@10 on the training topics is applied to the held-out topics and compared with the default.

Usage: python scripts/13_scoring_weight_cv.py
Outputs: results/scoring_weight_grid.csv, results/scoring_weight_cv.json
"""
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics, read_jsonl  # noqa: E402
from ctmatch.extract import Lexicon, parse_patient  # noqa: E402
from ctmatch.graph import GraphConfig, TrialGraph  # noqa: E402
from ctmatch.metrics import ndcg_at_k  # noqa: E402
from ctmatch.retrievers import rrf  # noqa: E402

W_DEMO = [1.5, 3.0, 4.5]
W_MISS = [0.25, 0.5, 1.0]
W_MATCH = [0.5, 1.0, 2.0]
DEFAULT = (3.0, 0.5, 1.0)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    proc = ROOT / cfg["data"]["processed_dir"]
    K, RK = cfg["retrieval"]["top_k"], cfg["fusion"]["rrf_k"]
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    lex = Lexicon(read_jsonl(proc / "corpus.jsonl"))
    graph = TrialGraph(read_jsonl(proc / "graph_records.jsonl"), lex)
    profiles = {t: parse_patient(q, lex) for t, q in topics.items()}
    runs = ROOT / "results" / "runs"
    dense = json.loads((runs / "dense.json").read_text())
    bm25 = json.loads((runs / "bm25.json").read_text())
    tids = sorted(topics, key=int)

    per_graph, per_hybrid, rows = {}, {}, []
    for wd, wm, wk in itertools.product(W_DEMO, W_MISS, W_MATCH):
        gcfg = replace(GraphConfig(), w_demographic=wd, w_missing=wm, w_match=wk)
        g_nd, h_nd = {}, {}
        for t in tids:
            g = [d for d, _ in graph.search(profiles[t], K, gcfg)]
            h = [d for d, _ in rrf([bm25[t], dense[t], g], None, RK)][:K]
            g_nd[t] = ndcg_at_k(g, qrels.get(t, {}), 10)
            h_nd[t] = ndcg_at_k(h, qrels.get(t, {}), 10)
        key = (wd, wm, wk)
        per_graph[key], per_hybrid[key] = g_nd, h_nd
        rows.append({"w_demographic": wd, "w_missing": wm, "w_match": wk,
                     "graph_only_ndcg@10": float(np.mean(list(g_nd.values()))),
                     "hybrid_ndcg@10": float(np.mean(list(h_nd.values())))})
        print(rows[-1], flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(ROOT / "results" / "scoring_weight_grid.csv", index=False)

    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(tids))
    folds = [[tids[i] for i in order[k::5]] for k in range(5)]
    tuned, default = {}, {}
    chosen = []
    for test in folds:
        train = [t for t in tids if t not in test]
        best = max(per_hybrid, key=lambda k: np.mean([per_hybrid[k][t] for t in train]))
        chosen.append(best)
        for t in test:
            tuned[t], default[t] = per_hybrid[best][t], per_hybrid[DEFAULT][t]
    a = np.array([tuned[t] for t in tids])
    b = np.array([default[t] for t in tids])
    try:
        p = float(wilcoxon(a - b).pvalue)
    except ValueError:
        p = float("nan")
    h = grid["hybrid_ndcg@10"]
    summary = {"grid_size": len(grid), "hybrid_min": float(h.min()), "hybrid_max": float(h.max()),
               "graph_min": float(grid["graph_only_ndcg@10"].min()), "graph_max": float(grid["graph_only_ndcg@10"].max()),
               "default_hybrid": float(grid[(grid.w_demographic == DEFAULT[0]) & (grid.w_missing == DEFAULT[1]) & (grid.w_match == DEFAULT[2])]["hybrid_ndcg@10"].iloc[0]),
               "default_rank_of_27": int((h > grid[(grid.w_demographic == DEFAULT[0]) & (grid.w_missing == DEFAULT[1]) & (grid.w_match == DEFAULT[2])]["hybrid_ndcg@10"].iloc[0] + 1e-12).sum() + 1),
               "heldout_tuned": float(a.mean()), "heldout_default": float(b.mean()), "heldout_difference": float((a - b).mean()),
               "wilcoxon_p": p, "chosen_per_fold": [list(c) for c in chosen]}
    (ROOT / "results" / "scoring_weight_cv.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
