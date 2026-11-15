"""Check the report against the stored results.

1. Every chapter renders without an unknown or missing placeholder (all numbers come from results/ via facts.py).
2. No hand-typed placeholder braces or unresolved citation keys remain.
3. If the TREC qrels are available, nDCG@10 and P@10 are recomputed independently from the stored run files and compared
   with the numbers in results/all_metrics.csv.
Usage: python report/verify_report.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import build_pdf as B  # noqa: E402
from facts import SYS, build, f3  # noqa: E402
from facts import render as render_facts  # noqa: E402

problems = []
facts = build()
for f in ["00_abstract.md"] + B.CHAPTERS + ["10_appendices.md"]:
    raw = (HERE / f).read_text(encoding="utf-8")
    try:
        out = B.cite(B.strip_references(raw)) if f in B.CHAPTERS else render_facts(raw)
    except KeyError as e:
        problems.append(f"{f}: {e}")
        continue
    if re.search(r"\{\{|\[@", out):
        problems.append(f"{f}: unresolved placeholder or citation key remains")
print(f"{len(B.CHAPTERS) + 2} files rendered; {len(facts)} generated values")

qrels = HERE.parent / "data" / "raw" / "qrels2021.txt"
if qrels.exists():
    from ctmatch.data import load_qrels
    from ctmatch.metrics import evaluate_run, mean_metrics
    q = load_qrels(qrels)
    for k, name in SYS.items():
        run = json.loads((HERE.parent / "results" / "runs" / f"{name}.json").read_text())
        m = mean_metrics(evaluate_run(run, q))
        if f3(m["ndcg@10"]) != facts[f"ndcg_{k}"] or f3(m["P@10"]) != facts[f"p10_{k}"]:
            problems.append(f"{name}: recomputed nDCG@10/P@10 differ from results/all_metrics.csv")
    print("Independent recomputation of nDCG@10 and P@10 from run files + qrels: done")
else:
    print("qrels not present: independent recomputation skipped (the rest was checked)")

for p in problems:
    print("PROBLEM:", p)
print("OK" if not problems else f"{len(problems)} problem(s)")
sys.exit(1 if problems else 0)
