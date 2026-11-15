"""Step 10: fusion-weight sensitivity and 5-fold cross-validated tuning over topics (held-out check).

Addresses two limitations of the main experiments: (i) the fusion weights were never varied, and (ii) there was
no held-out evaluation. Both analyses use the SAME retrieval runs and extractor (v1) as the headline results.

A. Sensitivity (descriptive, all 75 topics): graph weight in the fusion varied over a fixed grid.
B. Cross-validation (5 folds over topics, seed 42): on the training topics choose the (fusion weight, exclusion-
   conflict weight) that maximises mean nDCG@10 from a small fixed grid, then score the held-out topics with it.
   Pooled held-out scores are compared with the default settings used in the headline results.

Usage: python scripts/10_sensitivity_cv.py
Outputs: results/sensitivity.csv, results/cv_folds.csv, results/cv_summary.json
"""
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

W_GRAPH = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]          # dense+graph: weights (1-w, w)
W3 = [0.0, 0.25, 0.5, 1.0, 2.0]                     # three-way: weights (1, 1, w)
W_CONFLICT = [0.0, 1.0]                             # graph scoring: exclusion-conflict weight (1.0 = default)
DEFAULT = {"dense_graph": (0.5, 1.0), "three_way": (1.0, 1.0)}   # (fusion weight, conflict weight)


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

    # graph rankings for each conflict weight (the only graph setting varied)
    grank = {}
    for wc in W_CONFLICT:
        gcfg = replace(GraphConfig(), w_conflict=wc)
        grank[wc] = {t: [d for d, _ in graph.search(profiles[t], K, gcfg)] for t in tids}
        print("graph rankings done for w_conflict =", wc, flush=True)

    def score(rank, t):
        return ndcg_at_k(rank, qrels.get(t, {}), 10)

    def dg(t, w, wc):
        return [d for d, _ in rrf([dense[t], grank[wc][t]], [1 - w, w], RK)][:K]

    def tw(t, w, wc):
        return [d for d, _ in rrf([bm25[t], dense[t], grank[wc][t]], [1.0, 1.0, w], RK)][:K]

    # ---- A. sensitivity (default conflict weight)
    rows = []
    for w in W_GRAPH:
        rows.append({"system": "dense+graph", "graph_weight": w, "ndcg@10": np.mean([score(dg(t, w, 1.0), t) for t in tids])})
    for w in W3:
        rows.append({"system": "bm25+dense+graph", "graph_weight": w, "ndcg@10": np.mean([score(tw(t, w, 1.0), t) for t in tids])})
    sens = pd.DataFrame(rows)
    sens.to_csv(ROOT / "results" / "sensitivity.csv", index=False)
    print(sens.round(4).to_string(index=False), flush=True)

    # ---- B. 5-fold cross-validation over topics
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(tids))
    folds = [[tids[i] for i in order[k::5]] for k in range(5)]
    fold_rows, pooled = [], {"dense_graph": {}, "three_way": {}}
    pooled_def = {"dense_graph": {}, "three_way": {}}
    for name, fn, grid in (("dense_graph", dg, W_GRAPH), ("three_way", tw, W3)):
        table = {(w, wc): {t: score(fn(t, w, wc), t) for t in tids} for w in grid for wc in W_CONFLICT}
        for k, test in enumerate(folds):
            train = [t for t in tids if t not in test]
            best = max(table, key=lambda key: np.mean([table[key][t] for t in train]))
            for t in test:
                pooled[name][t] = table[best][t]
                pooled_def[name][t] = table[DEFAULT[name]][t]
            fold_rows.append({"system": name, "fold": k + 1, "chosen_fusion_weight": best[0], "chosen_conflict_weight": best[1],
                              "train_ndcg": np.mean([table[best][t] for t in train]),
                              "heldout_ndcg_tuned": np.mean([table[best][t] for t in test]),
                              "heldout_ndcg_default": np.mean([table[DEFAULT[name]][t] for t in test])})
    pd.DataFrame(fold_rows).to_csv(ROOT / "results" / "cv_folds.csv", index=False)
    summary = {}
    for name in pooled:
        a = np.array([pooled[name][t] for t in tids])
        b = np.array([pooled_def[name][t] for t in tids])
        try:
            p = float(wilcoxon(a, b).pvalue)
        except ValueError:
            p = float("nan")
        # held-out tuned system against its relevant text-only baseline (dense for dense+graph; BM25+dense for three-way)
        base_run = dense if name == "dense_graph" else json.loads((runs / "bm25_dense_rrf.json").read_text())
        c = np.array([score(base_run[t], t) for t in tids])
        d = a - c
        try:
            pw = float(wilcoxon(d).pvalue)
        except ValueError:
            pw = float("nan")
        r2 = np.random.default_rng(cfg["seed"])
        flips = r2.choice([-1.0, 1.0], size=(100000, len(d)))
        p_rand = float((np.sum(np.abs((flips * d).mean(axis=1)) >= abs(d.mean()) - 1e-15) + 1) / 100001)
        summary[name] = {"heldout_tuned_mean_ndcg": float(a.mean()), "default_mean_ndcg": float(b.mean()),
                         "mean_difference": float((a - b).mean()), "wilcoxon_p": p,
                         "baseline": "dense" if name == "dense_graph" else "bm25_dense_rrf",
                         "baseline_mean_ndcg": float(c.mean()), "tuned_vs_baseline_mean_diff": float(d.mean()),
                         "tuned_vs_baseline_wilcoxon_p": pw, "tuned_vs_baseline_randomisation_p": p_rand,
                         "tuned_wins_ties_losses_vs_baseline": [int((d > 1e-9).sum()), int((np.abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                         "grid_size": len(W_GRAPH if name == "dense_graph" else W3) * len(W_CONFLICT)}
    (ROOT / "results" / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(fold_rows).round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
