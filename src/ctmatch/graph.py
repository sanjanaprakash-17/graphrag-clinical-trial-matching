"""Knowledge graph over trials + schema-constrained retrieval (graph-only scoring).

Schema (node labels): Condition, Drug, Gene, Variant, Histology, TherapyLine, ClinicalTrial,
EligibilityCriterion.  Relationships: HAS_CONDITION, INVESTIGATES_DRUG, HAS_ELIGIBILITY_CRITERION,
MENTIONS_CONDITION / MENTIONS_DRUG, TARGETS_VARIANT, TARGETS_GENE, APPLIES_TO_HISTOLOGY,
REQUIRES_THERAPY_LINE.  The same typed edges are (a) held in in-memory adjacency indexes for fast
experiments and (b) exported as CSV for loading into Neo4j (scripts/04_export_neo4j.py).

Scoring fixes the proposal's formula so the missing-attribute penalty sits INSIDE the criterion sum
and is capped (to avoid penalising long criteria lists); weights are stated in GraphConfig.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .extract import canon_tokens, soft_match

ENTITY_KINDS = ("conditions", "drugs", "genes", "variants", "histology", "therapy")


@dataclass
class GraphConfig:
    w_condition: float = 2.0      # trial lists the patient's condition (1-hop)
    w_drug: float = 0.5           # trial intervention matches a patient drug (1-hop)
    w_match: float = 1.0          # inclusion criterion matches patient entity (2-hop via criterion)
    w_conflict: float = 1.0       # exclusion criterion matches patient entity
    w_missing: float = 0.5        # inclusion entity with no counterpart in the patient profile
    missing_cap: int = 6
    match_cap: int = 3
    w_demographic: float = 3.0    # age / sex hard mismatch
    hop_tiebreak: float = 1e-3    # prefer 1-hop (direct) paths when scores tie


class TrialGraph:
    def __init__(self, records: list[dict], lexicon):
        self.rec = {r["nct_id"]: r for r in records}
        self.lex = lexicon
        # entity -> trials, by hop type
        self.direct: dict[tuple[str, str], set[str]] = defaultdict(set)    # Trial -[HAS_CONDITION|INVESTIGATES_DRUG]-> entity
        self.via_crit: dict[tuple[str, str], set[str]] = defaultdict(set)  # Trial -> Criterion -> entity
        for r in records:
            for c in r["conditions"]:
                self.direct[("conditions", c)].add(r["nct_id"])
            for d in r["interventions"]:
                self.direct[("drugs", d)].add(r["nct_id"])
            for crit in r["criteria"]:
                for kind in ENTITY_KINDS:
                    for e in crit[kind]:
                        self.via_crit[(kind, e)].add(r["nct_id"])

        # token -> condition names (for soft matching); built over every condition name in the graph
        self._cond_names = {e for (k, e) in list(self.direct) + list(self.via_crit) if k == "conditions"}
        self._tok_index: dict[str, set[str]] = defaultdict(set)
        self._canon: dict[str, frozenset] = {}
        for name in self._cond_names:
            ct = canon_tokens(name)
            self._canon[name] = ct
            for tok in ct:
                self._tok_index[tok].add(name)
        self._expand_cache: dict[str, set[str]] = {}

    def expand_condition(self, term: str) -> set[str]:
        """All graph condition nodes that soft-match a patient condition (itself included)."""
        if term in self._expand_cache:
            return self._expand_cache[term]
        ct = canon_tokens(term)
        pool: set[str] = set()
        for tok in ct:
            if tok != "cancer" or len(ct) == 1:
                pool |= self._tok_index.get(tok, set())
        out = {n for n in pool if soft_match(ct, self._canon[n])} | ({term} & self._cond_names)
        self._expand_cache[term] = out
        return out

    # ------------------------------------------------------------ stats
    def stats(self) -> dict:
        n_crit = sum(len(r["criteria"]) for r in self.rec.values())
        edges = sum(len(v) for v in self.direct.values()) + sum(len(v) for v in self.via_crit.values())
        return {"trials": len(self.rec), "criteria": n_crit, "entity_nodes": len(self.direct) + len(self.via_crit),
                "entity_trial_edges": edges}

    # ------------------------------------------------------------ retrieval
    def _profile(self, p: dict) -> dict[str, set[str]]:
        prof = {k: set(p.get(k, [])) for k in ENTITY_KINDS}
        expanded: set[str] = set()
        for c in prof["conditions"]:
            expanded |= self.expand_condition(c)
        prof["conditions"] |= expanded
        return prof

    def candidates(self, p: dict) -> dict[str, int]:
        """Trial -> hop distance (1 = direct, 2 = via eligibility criterion)."""
        prof, cand = self._profile(p), {}
        for kind in ("conditions", "drugs"):
            for e in prof[kind]:
                for t in self.direct.get((kind, e), ()):
                    cand[t] = 1
        for kind in ENTITY_KINDS:
            for e in prof[kind]:
                for t in self.via_crit.get((kind, e), ()):
                    cand.setdefault(t, 2)
        return cand

    def score(self, tid: str, p: dict, hop: int, cfg: GraphConfig) -> tuple[float, dict]:
        r, prof = self.rec[tid], self._profile(p)
        s, why = 0.0, {"matched": [], "conflicts": [], "missing": 0, "demographic": []}
        for e in prof["conditions"] & set(r["conditions"]):
            s += cfg.w_condition * self.lex.idf(e) / 10
            why["matched"].append(e)
        for e in prof["drugs"] & set(r["interventions"]):
            s += cfg.w_drug * self.lex.idf(e, "drug") / 10
        missing = matches = 0
        for c in r["criteria"]:
            ents = {(k, e) for k in ENTITY_KINDS for e in c[k]}
            if not ents:
                continue
            hit = any(e in prof[k] for k, e in ents)
            if c["polarity"] == "exclusion":
                if hit:
                    s -= cfg.w_conflict
                    why["conflicts"].append(c["text"][:80])
            elif c["polarity"] == "inclusion":
                if hit:
                    matches += 1
                else:
                    missing += 1
        s += cfg.w_match * min(matches, cfg.match_cap)
        s -= cfg.w_missing * min(missing, cfg.missing_cap)
        why["missing"] = missing
        age = p.get("age")
        if age is not None:
            if (r["min_age"] is not None and age < r["min_age"]) or (r["max_age"] is not None and age > r["max_age"]):
                s -= cfg.w_demographic
                why["demographic"].append("age")
        sex = p.get("sex", "unknown")
        if sex != "unknown" and r["gender"] in ("male", "female") and r["gender"] != sex:
            s -= cfg.w_demographic
            why["demographic"].append("sex")
        s += cfg.hop_tiebreak * (2 - hop)
        return s, why

    def search(self, p: dict, k: int = 100, cfg: GraphConfig | None = None) -> list[tuple[str, float]]:
        cfg = cfg or GraphConfig()
        scored = [(t, self.score(t, p, hop, cfg)[0]) for t, hop in self.candidates(p).items()]
        scored.sort(key=lambda x: (-x[1], x[0]))  # ties broken by trial id: deterministic across runs
        return scored[:k]

    # ------------------------------------------------------------ export for Neo4j
    def edge_rows(self):
        """Yield (src_label, src_key, rel, dst_label, dst_key) tuples."""
        label = {"conditions": "Condition", "drugs": "Drug", "genes": "Gene", "variants": "Variant",
                 "histology": "Histology", "therapy": "TherapyLine"}
        rel = {"conditions": "TARGETS_CONDITION", "genes": "TARGETS_GENE", "variants": "TARGETS_VARIANT",
               "histology": "APPLIES_TO_HISTOLOGY", "therapy": "REQUIRES_THERAPY_LINE", "drugs": "MENTIONS_DRUG"}
        for tid, r in self.rec.items():
            for c in r["conditions"]:
                yield "ClinicalTrial", tid, "HAS_CONDITION", "Condition", c
            for d in r["interventions"]:
                yield "ClinicalTrial", tid, "INVESTIGATES_DRUG", "Drug", d
            for i, crit in enumerate(r["criteria"]):
                cid = f"{tid}#{i}"
                yield "ClinicalTrial", tid, "HAS_ELIGIBILITY_CRITERION", "EligibilityCriterion", cid
                for kind in ENTITY_KINDS:
                    for e in crit[kind]:
                        yield "EligibilityCriterion", cid, rel[kind], label[kind], e
