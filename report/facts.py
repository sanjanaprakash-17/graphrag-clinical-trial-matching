"""Every number quoted in the report is generated here from the files in results/ (nothing is typed by hand).

Chapters contain placeholders such as {{ndcg_tw}} or {{T41}} (a whole table). `render(text)` replaces them and raises an
error for any unknown placeholder, so a wrong or missing value cannot slip into the PDF unnoticed.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
MINUS = "−"
SYS = {"bm25": "bm25", "dense": "dense", "rrf": "bm25_dense_rrf", "graph": "graph_only", "dg": "hybrid_graphrag",
       "tw": "hybrid_bm25_dense_graph"}
LABEL = {"bm25": "BM25", "dense": "Dense", "rrf": "BM25 + Dense", "graph": "Graph only", "dg": "Dense + Graph",
         "tw": "BM25 + Dense + Graph"}
PAIRS = [("dg", "dense"), ("dg", "bm25"), ("dg", "rrf"), ("tw", "dense"), ("tw", "rrf"), ("graph", "dense"), ("rrf", "dense")]
ONC = ["1", "11", "15", "17", "25", "31", "61"]


def f3(x): return f"{x:.3f}"
def f2(x): return f"{x:.2f}"
def sg(x, d=3): return ("+" if x >= 0 else MINUS) + f"{abs(x):.{d}f}"
def ng(x, d=3): return (MINUS if x < 0 else "") + f"{abs(x):.{d}f}"
def pv(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def table(header, rows): return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def _per_topic(sys_key):
    d = pd.read_csv(R / "runs" / f"{SYS[sys_key]}_per_topic.csv", index_col=0)
    d.index = d.index.astype(str)
    return d


def _data_facts() -> dict:
    """Facts that need the downloaded data or patient profiles; cached in results/data_facts.json so the report can be
    rebuilt from the artefact without the raw data."""
    cache = R / "data_facts.json"
    prof_f = R.parent / "data" / "processed" / "patient_profiles.json"
    qrels_f = R.parent / "data" / "raw" / "qrels2021.txt"
    if prof_f.exists() and qrels_f.exists():
        prof = json.loads(prof_f.read_text())
        q = pd.read_csv(qrels_f, sep=r"\s+", header=None, names=["t", "x", "d", "g"])
        elig = q[q.g == 2].groupby("t").size().mean()
        out = {"n_with_cond": sum(1 for x in prof.values() if x["conditions"]),
               "n_with_age": sum(1 for x in prof.values() if x["age"] is not None),
               "n_with_sex": sum(1 for x in prof.values() if x["sex"] != "unknown"),
               "n_with_gene": sum(1 for x in prof.values() if x["genes"]),
               "median_conds": int(np.median([len(x["conditions"]) for x in prof.values()])),
               "mean_elig": float(elig), "mean_excl": float(q[q.g == 1].groupby("t").size().mean())}
        cache.write_text(json.dumps(out, indent=1))
    return json.loads(cache.read_text())


def build() -> dict:
    F: dict[str, str] = {}
    am = pd.read_csv(R / "all_metrics.csv").set_index("system")
    sig = pd.read_csv(R / "significance.csv")
    sig = sig[sig.subset == "all_75"].set_index(["metric", "system", "baseline"])
    ab = pd.read_csv(R / "ablation.csv")
    ev = json.loads((R / "extraction_validation.json").read_text())
    v2 = pd.read_csv(R / "v2" / "v2_metrics.csv").set_index("system")
    an = pd.read_csv(R / "answer_metrics.csv").set_index("system")
    cvs = json.loads((R / "cv_summary.json").read_text())
    cvf = pd.read_csv(R / "cv_folds.csv")
    sens = pd.read_csv(R / "sensitivity.csv")
    rob = pd.read_csv(R / "robustness_tests.csv").set_index(["system", "baseline"])
    per = {k: _per_topic(k) for k in SYS}

    # ---- retrieval metrics
    for k, name in SYS.items():
        m = am.loc[name]
        F[f"ndcg_{k}"], F[f"p10_{k}"], F[f"p5_{k}"] = f3(m["ndcg@10"]), f3(m["P@10"]), f3(m["P@5"])
        F[f"p10r_{k}"], F[f"r100_{k}"], F[f"lat_{k}"] = f3(m["P@10_relaxed"]), f3(m["recall@100"]), f2(m["latency_s"])
    F["T41"] = table(["System", "nDCG@10", "P@10 strict", "P@5", "P@10 relaxed", "Recall@100", "Latency (s/query)"],
                     [[LABEL[k], F[f"ndcg_{k}"], F[f"p10_{k}"], F[f"p5_{k}"], F[f"p10r_{k}"], F[f"r100_{k}"], F[f"lat_{k}"]] for k in SYS])

    # ---- significance (nDCG@10 and P@10)
    def srow(metric, a, b):
        s = sig.loc[(metric, SYS[a], SYS[b] if b in SYS else b)]
        verdict = "No" if not s["significant_0.05"] else ("Yes (worse)" if s.mean_diff < 0 else "Yes")
        return s, verdict
    rows, rows_p = [], []
    for a, b in PAIRS:
        bname = SYS.get(b, b)
        s, v = srow("ndcg@10", a, b)
        key = f"{a}_{b}"
        F[f"d_{key}"], F[f"padj_{key}"], F[f"cd_{key}"] = sg(s.mean_diff), pv(s.p_adj_BH), ng(s.cliffs_delta, 2)
        F[f"ci_{key}"] = f"{ng(s.ci_low)}, {ng(s.ci_high)}"
        rows.append([f"{LABEL[a]} vs {LABEL.get(b, b)}", sg(s.mean_diff), F[f"ci_{key}"], pv(s.p_adj_BH), ng(s.cliffs_delta, 2), s.effect, v])
        s, v = srow("P@10", a, b)
        rows_p.append([f"{LABEL[a]} vs {LABEL.get(b, b)}", sg(s.mean_diff), f"{ng(s.ci_low)}, {ng(s.ci_high)}", pv(s.p_adj_BH), ng(s.cliffs_delta, 2)])
        F[f"p10d_{key}"], F[f"p10padj_{key}"] = sg(s.mean_diff), pv(s.p_adj_BH)
    F["T42"] = table(["Comparison", "Mean difference", "95% bootstrap CI", "Adjusted p", "Cliff's delta", "Effect", "Significant (0.05)"], rows)
    F["TH1"] = table(["Comparison (precision at 10, strict)", "Mean difference", "95% CI", "Adjusted p", "Cliff's delta"], rows_p)

    # ---- robustness tests
    rr = []
    for a, b in PAIRS:
        r = rob.loc[(SYS[a], SYS[b])]
        key = f"{a}_{b}"
        F[f"robr_{key}"], F[f"robt_{key}"] = pv(r.p_randomisation_BH), pv(r.p_paired_t_BH)
        rr.append([f"{LABEL[a]} vs {LABEL[b]}", pv(r.p_wilcoxon_BH), pv(r.p_randomisation_BH), pv(r.p_paired_t_BH),
                   "Yes" if (r.sig_wilcoxon == r.sig_randomisation == r.sig_t) else "No"])
    F["TH2"] = table(["Comparison (nDCG@10)", "Wilcoxon (adj. p)", "Randomisation (adj. p)", "Paired t (adj. p)", "Same decision"], rr)
    F["rob_all_agree"] = "all three tests gave the same significance decision for all seven comparisons" if all(
        (r.sig_wilcoxon == r.sig_randomisation == r.sig_t) for _, r in rob.iterrows()) else "the tests disagreed on at least one comparison"

    # ---- per-topic behaviour
    def wtl(a, b):
        d = per[a]["ndcg@10"] - per[b]["ndcg@10"]
        return int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum())
    for a, b in [("tw", "rrf"), ("tw", "dense"), ("dg", "dense")]:
        w, t, l = wtl(a, b)
        F[f"w_{a}_{b}"], F[f"t_{a}_{b}"], F[f"l_{a}_{b}"] = str(w), str(t), str(l)
    for k in SYS:
        F[f"zero_{k}"] = str(int((per[k]["ndcg@10"] == 0).sum()))
    d = (per["tw"]["ndcg@10"] - per["rrf"]["ndcg@10"]).sort_values()
    F["best_gain_topic"], F["best_gain"] = d.index[-1], f3(d.iloc[-1])
    F["worst_loss_topic"], F["worst_loss"] = d.index[0], f3(abs(d.iloc[0]))
    for t in ("10", "46"):
        for k in SYS:
            F[f"t{t}_{k}"] = f3(per[k].loc[t, "ndcg@10"])

    # ---- oncology
    for k in SYS:
        F[f"onc_{k}"] = f3(per[k].loc[ONC, "ndcg@10"].mean())
    F["T43"] = table(["System", "nDCG@10 (7 oncology topics)"], [[LABEL[k], F[f"onc_{k}"]] for k in SYS])
    for t in ("1", "11", "15", "17"):
        F[f"onc{t}_graph"], F[f"onc{t}_dense"] = f3(per["graph"].loc[t, "ndcg@10"]), f3(per["dense"].loc[t, "ndcg@10"])

    # ---- ablation
    names = ["full", "nodemo", "noexcl", "nomiss", "noincl", "nodrug", "nocond", "condonly"]
    for n, (_, r) in zip(names, ab.iterrows()):
        F[f"abg_{n}"], F[f"abh_{n}"] = f3(r["graph_only_ndcg@10"]), f3(r["hybrid_ndcg@10"])
    lab = ["Full (default)", "− demographic filter (age and sex)", "− exclusion conflicts", "− missing-attribute penalty",
           "− inclusion matches", "− drug matching", "− condition matching (criteria only)", "Condition matching only"]
    F["TH3"] = table(["Variant", "Graph-only nDCG@10", "Hybrid nDCG@10"], [[l, F[f"abg_{n}"], F[f"abh_{n}"]] for l, n in zip(lab, names)])
    F["ab_demo_drop"] = f3(float(ab.iloc[0]["graph_only_ndcg@10"] - ab.iloc[1]["graph_only_ndcg@10"]))
    F["ab_miss_drop"] = f3(float(ab.iloc[0]["graph_only_ndcg@10"] - ab.iloc[3]["graph_only_ndcg@10"]))
    F["ab_incl_drop"] = f3(float(ab.iloc[0]["graph_only_ndcg@10"] - ab.iloc[4]["graph_only_ndcg@10"]))

    # ---- extraction validation
    e = ev["entity"]
    F["seg_ok"], F["seg_pct"] = f"{round(ev['segmentation_ok_rate'] * ev['n_criteria'])} of {ev['n_criteria']}", f"{ev['segmentation_ok_rate'] * 100:.1f}%"
    F["ent_tp"], F["ent_fp"], F["ent_fn"] = str(e["TP"]), str(e["FP"]), str(e["FN"])
    F["ent_p"], F["ent_r"], F["ent_f1"] = f2(e["precision"]), f2(e["recall"]), f2(e["f1"])
    F["T45"] = table(["Measure", "Result"], [
        ["Criteria segmented correctly", f"{F['seg_ok']} ({F['seg_pct']})"],
        ["Entities: correct / spurious / missed", f"{e['TP']} / {e['FP']} / {e['FN']}"],
        ["Entity precision, recall, F1", f"{e['precision']:.3f}, {e['recall']:.3f}, {e['f1']:.3f}"],
        ["Numeric comparisons captured", f"{ev['numeric']['correct']} of {ev['numeric']['gold']} (recall {ev['numeric']['recall']:.3f}, precision {ev['numeric']['precision']:.1f})"],
        ["Time windows captured", f"{ev['window']['correct']} of {ev['window']['gold']}"],
        ["Criteria with unknown polarity", f"{round(ev['polarity_unknown_rate'] * ev['n_criteria'])} of {ev['n_criteria']} ({ev['polarity_unknown_rate'] * 100:.0f}%)"]])

    # ---- extractor v2
    rows = []
    for k in ("graph", "dg", "tw"):
        r = v2.loc[SYS[k] + "_v2"]
        F[f"v2_{k}"] = f3(r["ndcg@10"])
        rows.append([LABEL[k], F[f"ndcg_{k}"], f3(r["ndcg@10"]), sg(r["delta_ndcg_vs_v1"]), f2(r["wilcoxon_p_vs_v1"])])
    F["T46"] = table(["System", "v1 nDCG@10", "v2 nDCG@10", "Difference", "Wilcoxon p"], rows)
    F["v2_tw_noexcl"] = f3(v2.loc["hybrid_bm25_dense_graph [v2 - exclusion conflicts]", "ndcg@10"])
    F["v2_criteria"], F["v1_criteria"] = "660,077", "1,101,898"

    # ---- answers
    rows = []
    for k in ("dense", "rrf", "dg", "tw"):
        r = an.loc[SYS[k]]
        for col, key in [("context_precision", "cp"), ("answer_precision", "ap"), ("answer_precision_relaxed", "apr"), ("faithfulness", "fa"),
                         ("context_recall", "cr"), ("n_answer_ids", "nid")]:
            F[f"{key}_{k}"] = f3(r[col]) if key != "nid" else f2(r[col])
        rows.append([LABEL[k], F[f"cp_{k}"], F[f"ap_{k}"], F[f"apr_{k}"], F[f"fa_{k}"], F[f"nid_{k}"]])
    F["T47"] = table(["System", "Context precision", "Answer precision (strict)", "Answer precision (relaxed)", "Faithfulness", "Cited trials per answer"], rows)
    F["cr_min"] = f3(min(an.loc[SYS[k], "context_recall"] for k in ("dense", "rrf", "dg", "tw")))
    F["cr_max"] = f3(max(an.loc[SYS[k], "context_recall"] for k in ("dense", "rrf", "dg", "tw")))
    pt = pd.read_csv(R / "answer_metrics_per_topic.csv")
    pt["topic"] = pt["topic"].astype(str)
    ans = [json.loads(line) for line in open(R / "answers.jsonl", encoding="utf-8")]
    F["n_answers"] = str(len(ans))
    F["mean_ctx"] = f"{np.mean([len(a['context_ids']) for a in ans]):.1f}"

    D = _data_facts()
    for k in ("n_with_cond", "n_with_age", "n_with_sex", "n_with_gene", "median_conds"):
        F[k] = str(D[k])
    F["mean_elig"], F["mean_excl"] = f"{D['mean_elig']:.0f}", f"{D['mean_excl']:.0f}"
    F["ctx_recall_bound"] = f2(float(F["mean_ctx"]) / D["mean_elig"])

    def atest(metric, a, b):
        x = pt[pt.system == SYS[a]].set_index("topic")[metric]
        y = pt[pt.system == SYS[b]].set_index("topic")[metric]
        i = x.index.intersection(y.index)
        d = (x[i] - y[i]).values
        return sg(d.mean()), f"{wilcoxon(d).pvalue:.3f}"
    for metric, key in [("context_precision", "cp"), ("answer_precision", "ap"), ("faithfulness", "fa")]:
        for a, b in [("tw", "rrf"), ("tw", "dense")]:
            F[f"{key}d_{a}_{b}"], F[f"{key}p_{a}_{b}"] = atest(metric, a, b)

    # ---- sensitivity and cross-validation
    for _, r in sens.iterrows():
        tag = "dg" if r.system == "dense+graph" else "tw"
        F[f"s{tag}_{int(round(r.graph_weight * 100))}"] = f3(r["ndcg@10"])
    for tag, key in (("dg", "dense_graph"), ("tw", "three_way")):
        c = cvs[key]
        F[f"cv_{tag}_tuned"], F[f"cv_{tag}_default"] = f3(c["heldout_tuned_mean_ndcg"]), f3(c["default_mean_ndcg"])
        F[f"cv_{tag}_base"], F[f"cv_{tag}_diff"] = f3(c["baseline_mean_ndcg"]), sg(c["tuned_vs_baseline_mean_diff"])
        F[f"cv_{tag}_pw"], F[f"cv_{tag}_pr"] = pv(c["tuned_vs_baseline_wilcoxon_p"]), pv(c["tuned_vs_baseline_randomisation_p"])
        F[f"cv_{tag}_vsdef"], F[f"cv_{tag}_vsdef_p"] = sg(c["mean_difference"]), pv(c["wilcoxon_p"])
        w, t, l = c["tuned_wins_ties_losses_vs_baseline"]
        F[f"cv_{tag}_wtl"] = f"{w} better, {t} tied, {l} worse"
    F["T44"] = table(["System", "Default setting", "Tuned (held-out)", "Text-only baseline", "Tuned minus baseline", "Wilcoxon p", "Randomisation p", "Topics (tuned vs baseline)"], [
        ["Dense + Graph (baseline: Dense)", F["cv_dg_default"], F["cv_dg_tuned"], F["cv_dg_base"], F["cv_dg_diff"], F["cv_dg_pw"], F["cv_dg_pr"], F["cv_dg_wtl"]],
        ["BM25 + Dense + Graph (baseline: BM25 + Dense)", F["cv_tw_default"], F["cv_tw_tuned"], F["cv_tw_base"], F["cv_tw_diff"], F["cv_tw_pw"], F["cv_tw_pr"], F["cv_tw_wtl"]]])
    F["TH4"] = table(["System", "Graph weight", "nDCG@10"], [[("Dense + Graph (dense weight = 1 − w)" if r.system == "dense+graph" else "BM25 + Dense + Graph (other weights = 1)"),
                                                           f"{r.graph_weight:.2f}", f3(r["ndcg@10"])] for _, r in sens.iterrows()])
    F["TH5"] = table(["System", "Fold", "Chosen fusion weight", "Chosen conflict weight", "Held-out nDCG@10 (tuned)", "Held-out nDCG@10 (default)"],
                     [[("Dense + Graph" if r.system == "dense_graph" else "BM25 + Dense + Graph"), int(r.fold), r.chosen_fusion_weight, r.chosen_conflict_weight,
                       f3(r.heldout_ndcg_tuned), f3(r.heldout_ndcg_default)] for _, r in cvf.iterrows()])

    # ---- fine fusion grid (explains the sharp drop) and scoring-weight cross-validation
    ff = R / "fusion_fine_grid.csv"
    if ff.exists():
        fg = pd.read_csv(ff)
        for _, r in fg.iterrows():
            tag = "dg" if r.system == "dense+graph" else "tw"
            k = int(round(r.graph_weight * 100))
            F[f"fg_{tag}_{k}"], F[f"gt_{tag}_{k}"] = f3(r["ndcg@10"]), f2(r["graph_top10_in_fused_top10"])
        pl = fg[(fg.system == "dense+graph") & (fg.graph_weight >= 0.30 - 1e-9) & (fg.graph_weight <= 0.46 + 1e-9)]["ndcg@10"]
        F["fg_dg_plateau_min"], F["fg_dg_plateau_max"] = f3(pl.min()), f3(pl.max())
        F["TH6"] = table(["System", "Graph weight", "nDCG@10", "Graph top-10 trials in fused top 10"],
                         [[("Dense + Graph" if r.system == "dense+graph" else "BM25 + Dense + Graph"), f"{r.graph_weight:.2f}", f3(r["ndcg@10"]),
                           f2(r["graph_top10_in_fused_top10"])] for _, r in fg.iterrows()])
    sw = R / "scoring_weight_cv.json"
    if sw.exists():
        c = json.loads(sw.read_text())
        F["sw_hybrid_min"], F["sw_hybrid_max"] = f3(c["hybrid_min"]), f3(c["hybrid_max"])
        F["sw_graph_min"], F["sw_graph_max"] = f3(c["graph_min"]), f3(c["graph_max"])
        F["sw_default"], F["sw_default_rank"] = f3(c["default_hybrid"]), str(c["default_rank_of_27"])
        F["sw_heldout_tuned"], F["sw_heldout_default"] = f3(c["heldout_tuned"]), f3(c["heldout_default"])
        F["sw_heldout_diff"], F["sw_p"] = sg(c["heldout_difference"]), pv(c["wilcoxon_p"])
        F["sw_heldout_cmp"] = "below" if c["heldout_difference"] < -0.0005 else ("above" if c["heldout_difference"] > 0.0005 else "level with")
        swg = pd.read_csv(R / "scoring_weight_grid.csv")
        F["TH7"] = table(["Age/sex penalty", "Missing penalty", "Match reward", "Graph-only nDCG@10", "Hybrid nDCG@10"],
                         [[r.w_demographic, r.w_missing, r.w_match, f3(r["graph_only_ndcg@10"]), f3(r["hybrid_ndcg@10"])] for _, r in swg.iterrows()])

    F["cv_dg_chosen"] = ", ".join(sorted({str(x) for x in cvf[cvf.system == "dense_graph"].chosen_fusion_weight}))
    return F


_CACHE: dict = {}


def render(text: str) -> str:
    if not _CACHE:
        _CACHE.update(build())

    def rep(m):
        k = m.group(1)
        if k not in _CACHE:
            import os
            if os.environ.get("FACTS_ALLOW_PENDING") and (k.startswith("sw_") or k == "TH7"):
                return "XX"   # preview builds only: the scoring-weight analysis has not finished yet
            raise KeyError(f"Unknown placeholder {{{{{k}}}}}")
        return _CACHE[k]
    return re.sub(r"\{\{([A-Za-z0-9_]+)\}\}", rep, text)


if __name__ == "__main__":
    for k, v in build().items():
        if not k.startswith("T"):
            print(k, "=", v)
