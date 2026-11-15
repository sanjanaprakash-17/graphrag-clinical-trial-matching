"""Step 6: score generated answers (RAGAS-inspired, fully local, reproducible).

Metrics per (system, topic):
  context_recall     fraction of the topic's eligible trials (qrels grade 2) that made it into the context
  context_precision  fraction of context trials that are eligible
  answer_precision   fraction of the trials named in the answer that are eligible (grade 2)
  answer_precision_relaxed  ... that are eligible or excluded (grade >= 1)
  citation_validity  fraction of NCT ids in the answer that appear in the context (1 - hallucination rate)
  faithfulness       (with --nli) fraction of answer claims entailed by the cited trial's context record
Also: prompt/completion tokens, generation latency. API cost is 0 USD (local model); tokens are reported.

Usage: python scripts/06_evaluate_answers.py [--nli]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import load_qrels, read_jsonl  # noqa: E402
from ctmatch.rag import snippet  # noqa: E402


def claims(answer: str) -> list[tuple[str, str]]:
    """[(nct_id, reason_text)] from lines such as '1. NCT0123 - reason'."""
    out = []
    for line in answer.splitlines():
        m = re.search(r"(NCT\d{8})\s*[-:–]?\s*(.*)", line)
        if m:
            out.append((m.group(1), m.group(2).strip()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    answers = read_jsonl(ROOT / "results" / "answers.jsonl")
    trials = {t["nct_id"]: t for t in read_jsonl(ROOT / cfg["data"]["processed_dir"] / "corpus.jsonl")}

    nli = None
    if args.nli:
        import os
        os.environ.setdefault("USE_TF", "0")
        from sentence_transformers import CrossEncoder
        nli = CrossEncoder("cross-encoder/nli-deberta-v3-small", device="cpu")  # labels: contradiction, entailment, neutral

    rows = []
    for a in answers:
        q = qrels.get(a["topic"], {})
        elig = {d for d, g in q.items() if g == 2}
        ctx = set(a["context_ids"])
        ids = a["answer_ids"]
        row = {
            "system": a["system"], "topic": a["topic"],
            "context_recall": len(elig & ctx) / len(elig) if elig else np.nan,
            "context_precision": len(elig & ctx) / len(ctx) if ctx else 0.0,
            "answer_precision": sum(q.get(d, 0) == 2 for d in ids) / len(ids) if ids else 0.0,
            "answer_precision_relaxed": sum(q.get(d, 0) >= 1 for d in ids) / len(ids) if ids else 0.0,
            "citation_validity": sum(d in ctx for d in ids) / len(ids) if ids else 0.0,
            "n_answer_ids": len(ids),
            "prompt_tokens": a["prompt_tokens"], "completion_tokens": a["completion_tokens"],
            "gen_latency_s": a["gen_latency_s"],
        }
        if nli is not None:
            cl = claims(a["answer"])
            pairs, valid = [], []
            for nid, reason in cl:
                if nid in ctx and reason:
                    pairs.append((snippet(trials[nid]), reason))
                    valid.append(True)
                else:
                    valid.append(False)
            ent = 0
            if pairs:
                probs = nli.predict(pairs, apply_softmax=True)
                ent = int((probs.argmax(axis=1) == 1).sum())
            row["faithfulness"] = ent / len(cl) if cl else 0.0
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "answer_metrics_per_topic.csv", index=False)
    summary = df.drop(columns=["topic"]).groupby("system").mean(numeric_only=True)
    summary.to_csv(ROOT / "results" / "answer_metrics.csv")
    print(f"{df['topic'].nunique()} topics, {len(df)} answers")
    print(summary.round(4).T.to_string())


if __name__ == "__main__":
    main()
