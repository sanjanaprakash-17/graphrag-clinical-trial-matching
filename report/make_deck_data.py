"""Collect every number used on the presentation slides from results/ (nothing is typed by hand).

Usage: python report/make_deck_data.py <output.json>
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from facts import build  # noqa: E402

R = HERE.parent / "results"
F = build()
am = pd.read_csv(R / "all_metrics.csv").set_index("system")
order = ["bm25", "dense", "bm25_dense_rrf", "graph_only", "hybrid_graphrag", "hybrid_bm25_dense_graph"]
labels = ["BM25", "Dense", "BM25 + Dense", "Graph only", "Dense + Graph", "BM25 + Dense + Graph"]
ab = pd.read_csv(R / "ablation.csv")
fg = pd.read_csv(R / "fusion_fine_grid.csv")
sig = pd.read_csv(R / "robustness_tests.csv")
ev = json.loads((R / "extraction_validation.json").read_text())
an = pd.read_csv(R / "answer_metrics.csv").set_index("system")

out = {
    "facts": {k: v for k, v in F.items() if not k.startswith("T")},
    "systems": {"labels": labels, "ndcg": [round(float(am.loc[s, "ndcg@10"]), 3) for s in order],
                "p10": [round(float(am.loc[s, "P@10"]), 3) for s in order]},
    "ablation": {"labels": ["Full model", "No age/sex filter", "No exclusion conflicts", "No missing penalty", "No inclusion match",
                            "No drug match", "No condition match", "Condition match only"],
                 "graph": [round(float(v), 3) for v in ab["graph_only_ndcg@10"]],
                 "hybrid": [round(float(v), 3) for v in ab["hybrid_ndcg@10"]]},
    "fusion": {"dg_w": [float(w) for w in fg[fg.system == "dense+graph"].graph_weight],
               "dg": [round(float(v), 3) for v in fg[fg.system == "dense+graph"]["ndcg@10"]],
               "dg_graph10": [round(float(v), 2) for v in fg[fg.system == "dense+graph"]["graph_top10_in_fused_top10"]],
               "tw_w": [float(w) for w in fg[fg.system == "bm25+dense+graph"].graph_weight],
               "tw": [round(float(v), 3) for v in fg[fg.system == "bm25+dense+graph"]["ndcg@10"]]},
    "extraction": {"tp": ev["entity"]["TP"], "fp": ev["entity"]["FP"], "fn": ev["entity"]["FN"],
                   "precision": ev["entity"]["precision"], "recall": ev["entity"]["recall"], "seg": ev["segmentation_ok_rate"]},
    "answers": {s: {k: round(float(an.loc[s, k]), 3) for k in ["context_precision", "answer_precision", "faithfulness"]} for s in an.index},
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print("deck data written:", sys.argv[1], len(out["facts"]), "facts")
