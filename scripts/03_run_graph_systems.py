"""Step 3: build the knowledge graph, run graph-only and hybrid systems, evaluate vs baselines.

Needs outputs of 02_run_baselines.py (results/runs/*.json). Usage: python scripts/03_run_graph_systems.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics, read_jsonl  # noqa: E402
from ctmatch.extract import Lexicon, parse_patient, parse_trial_graph_record  # noqa: E402
from ctmatch.graph import GraphConfig, TrialGraph  # noqa: E402
from ctmatch.metrics import evaluate_run, mean_metrics  # noqa: E402
from ctmatch.retrievers import rrf  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    proc = ROOT / cfg["data"]["processed_dir"]
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    corpus = read_jsonl(proc / "corpus.jsonl")
    K = cfg["retrieval"]["top_k"]

    t0 = time.time()
    lex = Lexicon(corpus)
    cache = proc / "graph_records.jsonl"
    if cache.exists():
        records = read_jsonl(cache)
    else:
        records = [parse_trial_graph_record(t, lex) for t in corpus]
        cache.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    graph = TrialGraph(records, lex)
    print("Graph:", graph.stats(), f"({time.time() - t0:.0f}s to build)")

    profiles = {tid: parse_patient(q, lex) for tid, q in topics.items()}
    (proc / "patient_profiles.json").write_text(json.dumps(profiles, indent=1))

    runs_dir = ROOT / "results" / "runs"
    dense = json.loads((runs_dir / "dense.json").read_text())
    bm25 = json.loads((runs_dir / "bm25.json").read_text())

    runs: dict[str, dict[str, list[str]]] = {"graph_only": {}, "hybrid_graphrag": {}, "hybrid_bm25_dense_graph": {}}
    lat = {k: [] for k in runs}
    gcfg = GraphConfig()
    for tid in topics:
        t0 = time.perf_counter()
        g = [d for d, _ in graph.search(profiles[tid], K, gcfg)]
        tg = time.perf_counter() - t0
        runs["graph_only"][tid] = g
        lat["graph_only"].append(tg)
        w = [cfg["fusion"]["w_dense"], cfg["fusion"]["w_graph"]]
        runs["hybrid_graphrag"][tid] = [d for d, _ in rrf([dense[tid], g], w, cfg["fusion"]["rrf_k"])][:K]
        lat["hybrid_graphrag"].append(tg + 0.2)  # + mean dense latency (measured in step 2)
        runs["hybrid_bm25_dense_graph"][tid] = [d for d, _ in rrf([bm25[tid], dense[tid], g], None, cfg["fusion"]["rrf_k"])][:K]
        lat["hybrid_bm25_dense_graph"].append(tg + 0.36)

    rows = []
    for name, run in runs.items():
        (runs_dir / f"{name}.json").write_text(json.dumps(run))
        per = evaluate_run(run, qrels)
        pd.DataFrame(per).T.to_csv(runs_dir / f"{name}_per_topic.csv")
        m = mean_metrics(per)
        m["system"] = name
        m["latency_s"] = sum(lat[name]) / len(lat[name])
        rows.append(m)
    base = pd.read_csv(ROOT / "results" / "baseline_metrics.csv")
    df = pd.concat([base, pd.DataFrame(rows)]).set_index("system")
    df.to_csv(ROOT / "results" / "all_metrics.csv")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
