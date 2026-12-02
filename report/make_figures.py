"""Generate report figures from results/ (no numbers are typed by hand)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
F = R / "report" / "figures"
P = R / "pictures"
F.mkdir(exist_ok=True)
P.mkdir(exist_ok=True)


def save(fig, name):
    """Save a figure for the report and a copy in the top-level pictures/ folder."""
    fig.savefig(F / name)
    fig.savefig(P / name)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
NAMES = {"bm25": "BM25", "dense": "Dense", "bm25_dense_rrf": "BM25+Dense", "graph_only": "Graph only",
         "hybrid_graphrag": "Dense+Graph", "hybrid_bm25_dense_graph": "BM25+Dense+Graph"}
COL = {"bm25": "#7f8c8d", "dense": "#2e86c1", "bm25_dense_rrf": "#1b4f72", "graph_only": "#e67e22",
       "hybrid_graphrag": "#a569bd", "hybrid_bm25_dense_graph": "#117a65"}
per = {n: pd.read_csv(R / "results/runs" / f"{n}_per_topic.csv", index_col=0) for n in NAMES}
rng = np.random.default_rng(42)

# Fig 1: nDCG@10 with bootstrap CI over topics
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, n in enumerate(NAMES):
    v = per[n]["ndcg@10"].values
    boots = [rng.choice(v, len(v)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    ax.bar(i, v.mean(), color=COL[n], yerr=[[v.mean() - lo], [hi - v.mean()]], capsize=3)
    ax.text(i, hi + 0.012, f"{v.mean():.3f}", ha="center", fontsize=9)
ax.set_xticks(range(len(NAMES))); ax.set_xticklabels([NAMES[n] for n in NAMES], rotation=20, ha="right")
ax.set_ylabel("nDCG@10 (mean of 75 topics)"); ax.set_ylim(0, 0.65)
fig.tight_layout(); save(fig, "fig_ndcg.png"); plt.close(fig)

# Fig 2: paired per-topic comparison, three-way hybrid vs BM25+Dense
a = per["bm25_dense_rrf"]["ndcg@10"]; b = per["hybrid_bm25_dense_graph"]["ndcg@10"]
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
c = np.where(b > a + 1e-9, "#117a65", np.where(b < a - 1e-9, "#c0392b", "#7f8c8d"))
ax.scatter(a, b, c=c, s=22, alpha=.85)
ax.set_xlabel("BM25+Dense nDCG@10"); ax.set_ylabel("BM25+Dense+Graph nDCG@10")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(.03, .93, f"graph better: {(b>a+1e-9).sum()}\nworse: {(b<a-1e-9).sum()}\ntied: {(abs(b-a)<=1e-9).sum()}", fontsize=9, va="top")
fig.tight_layout(); save(fig, "fig_paired.png"); plt.close(fig)

# Fig 3: ablation
ab = pd.read_csv(R / "results/ablation.csv")
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
y = np.arange(len(ab))[::-1]
for ax, col, title, colr in [(axs[0], "graph_only_ndcg@10", "Graph only", COL["graph_only"]),
                             (axs[1], "hybrid_ndcg@10", "BM25+Dense+Graph", COL["hybrid_bm25_dense_graph"])]:
    ax.barh(y, ab[col], color=colr); ax.set_title(title, fontsize=10)
    ax.axvline(ab[col].iloc[0], color="#333", lw=1, ls="--")
    for yy, v in zip(y, ab[col]): ax.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("nDCG@10")
axs[0].set_yticks(y); axs[0].set_yticklabels(ab["variant"], fontsize=8)
axs[0].set_xlim(0, 0.3); axs[1].set_xlim(0.4, 0.58)
fig.tight_layout(); save(fig, "fig_ablation.png"); plt.close(fig)

# Fig 6: fusion-weight sensitivity (fine grid) with the explanatory measure
fgp = R / "results/fusion_fine_grid.csv"
if fgp.exists():
    fg = pd.read_csv(fgp)
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.5))
    base = {"dense": per["dense"]["ndcg@10"].mean(), "rrf": per["bm25_dense_rrf"]["ndcg@10"].mean()}
    for ax, sysname, title, ref, refname, col, dflt in [
            (axs[0], "dense+graph", "Dense + Graph (dense weight = 1 - w)", base["dense"], "Dense alone", COL["hybrid_graphrag"], 0.5),
            (axs[1], "bm25+dense+graph", "BM25 + Dense + Graph (other weights = 1)", base["rrf"], "BM25 + Dense", COL["hybrid_bm25_dense_graph"], 1.0)]:
        d = fg[fg.system == sysname]
        ax.plot(d.graph_weight, d["ndcg@10"], marker="o", ms=3, color=col, label="nDCG@10")
        ax.axhline(ref, color="#333", ls="--", lw=1); ax.text(d.graph_weight.min(), ref + 0.006, refname, fontsize=8)
        ax.axvline(dflt, color="#999", ls=":", lw=1)
        ax.set_title(title, fontsize=9); ax.set_xlabel("Graph weight w in the fusion"); ax.set_ylabel("nDCG@10 (75 topics)")
        ax2 = ax.twinx(); ax2.plot(d.graph_weight, d["graph_top10_in_fused_top10"], color="#c0392b", lw=1.2, ls="-.", label="graph trials in fused top 10")
        ax2.set_ylabel("Graph's own top-10 trials in fused top 10", color="#c0392b", fontsize=8); ax2.tick_params(axis="y", colors="#c0392b")
        ax2.spines["top"].set_visible(False)
    fig.tight_layout(); save(fig, "fig_sensitivity.png")

# Fig 4: answer metrics
am = pd.read_csv(R / "results/answer_metrics.csv").set_index("system")
order = ["dense", "bm25_dense_rrf", "hybrid_graphrag", "hybrid_bm25_dense_graph"]
mets = ["context_precision", "answer_precision", "faithfulness"]
fig, ax = plt.subplots(figsize=(7, 3.4)); w = .2
for j, n in enumerate(order):
    ax.bar(np.arange(3) + j * w, [am.loc[n, m] for m in mets], w, color=COL[n], label=NAMES[n])
ax.set_xticks(np.arange(3) + 1.5 * w); ax.set_xticklabels(["Context precision", "Answer precision (strict)", "Faithfulness (NLI)"])
ax.set_ylim(0, 0.5); ax.legend(fontsize=8, frameon=False, ncol=2)
fig.tight_layout(); save(fig, "fig_answers.png"); plt.close(fig)

# Fig 5: architecture diagram
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.axis("off")
def box(x, y, w, h, t, c):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="#333", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
box(0.0, .62, .17, .28, "Patient topic\n(75, TREC 2021)", "#eaf2f8")
box(0.0, .12, .17, .28, "46,162 trials\n(judged + 20k random)", "#eaf2f8")
box(.27, .75, .17, .2, "BM25", "#d6eaf8"); box(.27, .5, .17, .2, "Dense\n(MiniLM chunks)", "#d6eaf8")
box(.27, .12, .17, .3, "Extractor +\nKnowledge graph\n(<=2 hops, scoring)", "#fdebd0")
box(.56, .42, .17, .3, "Reciprocal Rank\nFusion (k=60)", "#e8daef")
box(.8, .62, .19, .28, "Ranked trials\nnDCG@10, P@10,\nrecall@100", "#d5f5e3"); box(.8, .12, .19, .28, "Top trials -> context\n(4,000 tokens)\n-> Qwen2.5-0.5B", "#d5f5e3")
for (x1, y1, x2, y2) in [(.17, .76, .27, .85), (.17, .7, .27, .6), (.17, .66, .27, .3), (.17, .26, .27, .6), (.17, .22, .27, .27),
                         (.44, .85, .56, .6), (.44, .6, .56, .57), (.44, .27, .56, .5), (.73, .57, .8, .75), (.73, .5, .8, .27)]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#333"))
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout(); save(fig, "fig_pipeline.png"); plt.close(fig)
print("ok", sorted(p.name for p in F.glob("*.png")))
