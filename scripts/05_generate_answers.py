"""Step 5: generate answers for each RAG system and topic (resumable; cached in results/answers.jsonl).

Usage: python scripts/05_generate_answers.py [--limit N]   (N topics, for a quick test)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_topics, read_jsonl  # noqa: E402
from ctmatch.rag import Generator, build_context, extract_ids  # noqa: E402

SYSTEMS = ["dense", "bm25_dense_rrf", "hybrid_graphrag", "hybrid_bm25_dense_graph"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    topics = load_topics(ROOT / cfg["data"]["topics"])
    trials = {t["nct_id"]: t for t in read_jsonl(ROOT / cfg["data"]["processed_dir"] / "corpus.jsonl")}
    runs = {s: json.loads((ROOT / "results" / "runs" / f"{s}.json").read_text()) for s in SYSTEMS}
    out_path = ROOT / "results" / "answers.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["system"], r["topic"]))

    gen = Generator()
    tids = list(topics)[: args.limit] if args.limit else list(topics)
    with open(out_path, "a", encoding="utf-8") as f:
        for tid in tids:
            for s in SYSTEMS:
                if (s, tid) in done:
                    continue
                ctx, ctx_ids = build_context(runs[s][tid], trials, gen.tok, cfg["retrieval"]["context_budget_tokens"])
                t0 = time.perf_counter()
                ans, n_in, n_out = gen.answer(topics[tid], ctx)
                rec = {"system": s, "topic": tid, "answer": ans, "answer_ids": extract_ids(ans),
                       "context_ids": ctx_ids, "prompt_tokens": n_in, "completion_tokens": n_out,
                       "gen_latency_s": time.perf_counter() - t0}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(tid, s, f"{rec['gen_latency_s']:.1f}s", len(ctx_ids), "ctx trials ->", rec["answer_ids"], flush=True)


if __name__ == "__main__":
    main()
