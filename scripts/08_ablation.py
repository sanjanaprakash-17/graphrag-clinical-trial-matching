"""Step 8: ablation of the graph scoring components (explains WHAT drives the graph's contribution).

Each variant switches one component off (weight set to 0) and re-scores graph-only and the
BM25+dense+graph hybrid on all 75 topics. This is analysis, not tuning: the headline systems keep
the default GraphConfig fixed in advance.
Usage: python scripts/08_ablation.py
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics, read_jsonl  # noqa: E402
from ctmatch.extract import Lexicon, parse_patient  # noqa: E402
from ctmatch.graph import GraphConfig, TrialGraph  # noqa: E402
from ctmatch.metrics import evaluate_run, mean_metrics  # noqa: E402
from ctmatch.retrievers import rrf  # noqa: E402

VARIANTS = {
    "full (default)": {},
    "- demographic filter (age/sex)": {"w_demographic": 0.0},
    "- exclusion conflicts": {"w_conflict": 0.0},
    "- missing-attribute penalty": {"w_missing": 0.0},
    "- inclusion matches": {"w_match": 0.0},
    "- drug matching": {"w_drug": 0.0},
    "- condition matching (criteria only)": {"w_condition": 0.0},
    "condition matching only": {"w_match": 0.0, "w_conflict": 0.0, "w_missing": 0.0, "w_demographic": 0.0, "w_drug": 0.0},
}


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    proc = ROOT / cfg["data"]["processed_dir"]
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    lex = Lexicon(read_jsonl(proc / "corpus.jsonl"))
    graph = TrialGraph(read_jsonl(proc / "graph_records.jsonl"), lex)
    profiles = {t: parse_patient(q, lex) for t, q in topics.items()}
    runs_dir = ROOT / "results" / "runs"
    dense = json.loads((runs_dir / "dense.json").read_text())
    bm25 = json.loads((runs_dir / "bm25.json").read_text())
    K = cfg["retrieval"]["top_k"]

    rows = []
    for name, over in VARIANTS.items():
        g_cfg = replace(GraphConfig(), **over)
        g_run, h_run = {}, {}
        for tid in topics:
            g = [d for d, _ in graph.search(profiles[tid], K, g_cfg)]
            g_run[tid] = g
            h_run[tid] = [d for d, _ in rrf([bm25[tid], dense[tid], g], None, cfg["fusion"]["rrf_k"])][:K]
        mg = mean_metrics(evaluate_run(g_run, qrels))
        mh = mean_metrics(evaluate_run(h_run, qrels))
        rows.append({"variant": name, "graph_only_ndcg@10": mg["ndcg@10"], "graph_only_P@10": mg["P@10"],
                     "hybrid_ndcg@10": mh["ndcg@10"], "hybrid_P@10": mh["P@10"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "ablation.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
