"""Unit tests for BM25, rank fusion, the rule-based extractor and graph scoring (small, deterministic)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctmatch import extract  # noqa: E402
from ctmatch.extract import (canon_tokens, is_negated, norm, parse_age_bound, parse_criterion, parse_patient,  # noqa: E402
                             soft_match, split_criteria, Lexicon)
from ctmatch.graph import GraphConfig, TrialGraph  # noqa: E402
from ctmatch.retrievers import BM25, rrf, tokenize  # noqa: E402


# ------------------------------------------------------------------ BM25 / fusion
def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Patient has Diabetes") == ["diabetes"]


def test_bm25_ranks_matching_document_first():
    ids = ["d1", "d2", "d3"]
    texts = ["breast cancer chemotherapy", "asthma inhaler children", "heart failure diuretic"]
    top = BM25(ids, texts).search("breast cancer", k=3)
    assert top[0][0] == "d1" and top[0][1] > top[1][1]


def test_rrf_prefers_document_ranked_high_in_both_lists():
    fused = rrf([["a", "b", "c"], ["a", "c", "b"]], None, 60)
    assert fused[0][0] == "a"


def test_rrf_weight_zero_ignores_a_list():
    fused = rrf([["a", "b"], ["b", "a"]], [1.0, 0.0], 60)
    assert [d for d, _ in fused] == ["a", "b"]


def test_rrf_score_matches_formula():
    fused = dict(rrf([["x"]], None, 60))
    assert abs(fused["x"] - 1 / 61) < 1e-12


# ------------------------------------------------------------------ extractor
def test_norm_expands_abbreviation_and_strips_plural():
    assert norm("HTN") == "hypertension"
    assert norm("tumors") == "tumor"


def test_parse_age_bound_units():
    assert parse_age_bound("18 Years") == 18.0
    assert abs(parse_age_bound("6 Months") - 0.5) < 1e-9
    assert parse_age_bound("N/A") is None


def test_soft_match_synonyms_and_non_match():
    assert soft_match(canon_tokens("breast carcinoma"), canon_tokens("breast cancer"))
    assert not soft_match(canon_tokens("breast cancer"), canon_tokens("lung cancer"))


def test_negation_window():
    assert is_negated("patient denies chest pain", 15)
    assert not is_negated("patient reports chest pain", 17)


def test_split_criteria_assigns_polarity():
    text = "Inclusion Criteria:\n - Adults with asthma\nExclusion Criteria:\n - Pregnancy at screening"
    pairs = split_criteria(text)
    assert ("inclusion", "Adults with asthma") in pairs
    assert ("exclusion", "Pregnancy at screening") in pairs


def test_parse_criterion_numeric_and_window():
    lex = Lexicon([{"conditions": [], "interventions": []}])
    c = parse_criterion("inclusion", "Hemoglobin >= 10 g/dl within 12 weeks of enrolment", lex)
    assert c["numeric"] and c["numeric"][0]["op"] == ">=" and c["numeric"][0]["value"] == 10.0
    assert c["window"] == {"direction": "within", "value": 12, "unit": "week"}


def test_parse_criterion_genes_and_variants():
    lex = Lexicon([{"conditions": [], "interventions": []}])
    c = parse_criterion("inclusion", "EGFR L858R mutation, adenocarcinoma, first-line therapy", lex)
    assert "EGFR" in c["genes"] and "L858R" in c["variants"]
    assert "adenocarcinoma" in c["histology"] and "first-line" in c["therapy"]


def test_parse_patient_age_and_sex():
    lex = Lexicon([{"conditions": [], "interventions": []}])
    p = parse_patient("A 45-year-old woman presents with fever.", lex)
    assert p["age"] == 45.0 and p["sex"] == "female"


def test_v2_rejoins_wrapped_lines_and_flips_negated_inclusion():
    text = "Inclusion Criteria:\n  - No prior treatment with sunitinib\n  - Age 18 years\n    or older\n"
    old = extract.VERSION
    try:
        extract.VERSION = "v1"
        v1 = split_criteria(text)
        extract.VERSION = "v2"
        v2 = split_criteria(text)
    finally:
        extract.VERSION = old
    assert any(t.startswith("or older") for _, t in v1)           # v1 breaks the wrapped line apart
    assert ("inclusion", "Age 18 years or older") in v2            # v2 rejoins it
    assert ("exclusion", "No prior treatment with sunitinib") in v2  # negated inclusion becomes an exclusion


# ------------------------------------------------------------------ graph scoring
class _Lex:
    def idf(self, term, kind="cond"):
        return 5.0


def _crit(text, pol, conds):
    return {"text": text, "polarity": pol, "conditions": conds, "drugs": [], "genes": [], "variants": [],
            "histology": [], "therapy": [], "numeric": [], "window": None, "uncertain": False}


def _rec(nid, conds, criteria, gender="all", min_age=None, max_age=None):
    return {"nct_id": nid, "conditions": conds, "interventions": [], "gender": gender, "min_age": min_age,
            "max_age": max_age, "criteria": criteria}


def _graph():
    recs = [
        _rec("T_MATCH", ["asthma"], [_crit("history of asthma", "inclusion", ["asthma"])]),
        _rec("T_EXCL", ["asthma"], [_crit("history of asthma", "exclusion", ["asthma"])]),
        _rec("T_MALE", ["asthma"], [], gender="male"),
        _rec("T_OLD", ["asthma"], [], min_age=65.0),
        _rec("T_OTHER", ["glaucoma"], []),
    ]
    return TrialGraph(recs, _Lex())


PATIENT = {"age": 30.0, "sex": "female", "conditions": ["asthma"], "drugs": [], "genes": [], "variants": [],
           "histology": [], "therapy": []}


def test_graph_candidates_only_include_matching_trials():
    cands = _graph().candidates(PATIENT)
    assert "T_MATCH" in cands and "T_OTHER" not in cands


def test_graph_inclusion_match_outranks_exclusion_conflict():
    ranking = [t for t, _ in _graph().search(PATIENT, 10)]
    assert ranking.index("T_MATCH") < ranking.index("T_EXCL")


def test_graph_demographic_mismatch_is_penalised():
    scores = dict(_graph().search(PATIENT, 10))
    assert scores["T_MALE"] < scores["T_MATCH"] and scores["T_OLD"] < scores["T_MATCH"]


def test_graph_weight_zero_removes_conflict_penalty():
    g = _graph()
    base = dict(g.search(PATIENT, 10))["T_EXCL"]
    off = dict(g.search(PATIENT, 10, GraphConfig(w_conflict=0.0)))["T_EXCL"]
    assert off > base


def test_graph_ties_are_broken_by_trial_id():
    recs = [_rec(n, ["asthma"], []) for n in ("T_C", "T_A", "T_B")]
    ranking = [t for t, _ in TrialGraph(recs, _Lex()).search(PATIENT, 10)]
    assert ranking == ["T_A", "T_B", "T_C"]
