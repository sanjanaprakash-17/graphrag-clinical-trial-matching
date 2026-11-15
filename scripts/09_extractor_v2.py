"""Step 9: re-run the graph systems with the corrected extractor (v2) and compare with v1.

v2 only fixes the error types found in the manual validation (07): generic-word entities, hard-wrapped
criteria split into fragments, and negated inclusion statements. The graph scoring weights are NOT changed.
v1 results (results/*) are kept untouched; v2 outputs go to results/v2/.
Usage: python scripts/09_extractor_v2.py
"""
import os

os.environ["CTMATCH_EXTRACTOR"] = "v2"  # must be set before importing ctmatch.extract
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics, read_jsonl  # noqa: E402
from ctmatch.extract import VERSION, Lexicon, parse_patient, parse_trial_graph_record  # noqa: E402
from ctmatch.graph import GraphConfig, TrialGraph  # noqa: E402
from ctmatch.metrics import evaluate_run, mean_metrics  # noqa: E402
from ctmatch.retrievers import rrf  # noqa: E402


def main() -> None:
    assert VERSION == "v2"
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    proc = ROOT / cfg["data"]["processed_dir"]
    out = ROOT / "results" / "v2"
    out.mkdir(exist_ok=True)
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    corpus = read_jsonl(proc / "corpus.jsonl")
    K = cfg["retrieval"]["top_k"]
    lex = Lexicon(corpus)
    cache = proc / "graph_records_v2.jsonl"
    if cache.exists():
        records = read_jsonl(cache)
    else:
        records = [parse_trial_graph_record(t, lex) for t in corpus]
        cache.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    graph = TrialGraph(records, lex)
    print("v2 graph:", graph.stats(), flush=True)
    profiles = {t: parse_patient(q, lex) for t, q in topics.items()}

    runs_dir = ROOT / "results" / "runs"
    dense = json.loads((runs_dir / "dense.json").read_text())
    bm25 = json.loads((runs_dir / "bm25.json").read_text())
    rrfk = cfg["fusion"]["rrf_k"]
    w = [cfg["fusion"]["w_dense"], cfg["fusion"]["w_graph"]]

    def run_all(gcfg):
        r = {"graph_only": {}, "hybrid_graphrag": {}, "hybrid_bm25_dense_graph": {}}
        for tid in topics:
            g = [d for d, _ in graph.search(profiles[tid], K, gcfg)]
            r["graph_only"][tid] = g
            r["hybrid_graphrag"][tid] = [d for d, _ in rrf([dense[tid], g], w, rrfk)][:K]
            r["hybrid_bm25_dense_graph"][tid] = [d for d, _ in rrf([bm25[tid], dense[tid], g], None, rrfk)][:K]
        return r

    runs = run_all(GraphConfig())
    rows, per_topic = [], {}
    for name, run in runs.items():
        (out / f"{name}.json").write_text(json.dumps(run))
        per = evaluate_run(run, qrels)
        per_topic[name] = per
        m = mean_metrics(per)
        m["system"] = name + "_v2"
        rows.append(m)
        old = pd.read_csv(runs_dir / f"{name}_per_topic.csv", index_col=0)
        new = pd.DataFrame(per).T
        idx = new.index.intersection(old.index.astype(str))
        a = new.loc[idx, "ndcg@10"].astype(float).values
        b = old.loc[[i for i in idx], "ndcg@10"].astype(float).values if idx[0] in old.index else old.loc[idx.astype(int), "ndcg@10"].values
        try:
            p = wilcoxon(a, b).pvalue
        except ValueError:
            p = float("nan")
        rows[-1]["delta_ndcg_vs_v1"] = float(a.mean() - b.mean())
        rows[-1]["wilcoxon_p_vs_v1"] = p
    # diagnostic ablation with v2 (weights otherwise unchanged)
    for label, over in {"v2 - exclusion conflicts": {"w_conflict": 0.0}}.items():
        r = run_all(replace(GraphConfig(), **over))
        for name in ("graph_only", "hybrid_bm25_dense_graph"):
            m = mean_metrics(evaluate_run(r[name], qrels))
            m["system"] = f"{name} [{label}]"
            rows.append(m)
    df = pd.DataFrame(rows).set_index("system")
    df.to_csv(out / "v2_metrics.csv")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
