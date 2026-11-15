"""Step 2: run BM25, dense and BM25+dense (RRF) baselines on all 75 TREC CT 2021 topics.

Writes results/runs/<system>.json (ranked NCT ids per topic) and results/baseline_metrics.csv.
Usage: python scripts/02_run_baselines.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, load_topics, read_jsonl, trial_text  # noqa: E402
from ctmatch.metrics import evaluate_run, mean_metrics  # noqa: E402
from ctmatch.retrievers import BM25, DenseIndex, rrf  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    proc = ROOT / cfg["data"]["processed_dir"]
    topics = load_topics(ROOT / cfg["data"]["topics"])
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    corpus = read_jsonl(proc / "corpus.jsonl")
    ids = [t["nct_id"] for t in corpus]
    texts = [trial_text(t) for t in corpus]
    K = cfg["retrieval"]["top_k"]
    print(f"{len(topics)} topics, {len(corpus)} trials")

    bm25 = BM25(ids, texts)
    dense = DenseIndex(cfg["dense"]["model"], proc)
    dense.build(ids, texts, cfg["dense"]["chunk_words"], cfg["dense"]["chunk_overlap"])

    runs: dict[str, dict[str, list[str]]] = {"bm25": {}, "dense": {}, "bm25_dense_rrf": {}}
    lat: dict[str, list[float]] = {k: [] for k in runs}
    for tid, q in topics.items():
        t0 = time.perf_counter()
        b = [d for d, _ in bm25.search(q, K)]
        lat["bm25"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        d = [x for x, _ in dense.search(q, K)]
        lat["dense"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        f = [x for x, _ in rrf([b, d], k=cfg["fusion"]["rrf_k"])][:K]
        lat["bm25_dense_rrf"].append(lat["bm25"][-1] + lat["dense"][-1] + time.perf_counter() - t0)
        runs["bm25"][tid], runs["dense"][tid], runs["bm25_dense_rrf"][tid] = b, d, f

    (ROOT / "results" / "runs").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run in runs.items():
        (ROOT / "results" / "runs" / f"{name}.json").write_text(json.dumps(run))
        per = evaluate_run(run, qrels)
        pd.DataFrame(per).T.to_csv(ROOT / "results" / "runs" / f"{name}_per_topic.csv")
        m = mean_metrics(per)
        m["system"] = name
        m["latency_s"] = sum(lat[name]) / len(lat[name])
        rows.append(m)
    df = pd.DataFrame(rows).set_index("system")
    df.to_csv(ROOT / "results" / "baseline_metrics.csv")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
