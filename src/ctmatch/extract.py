"""Rule-based entity and eligibility-criterion extraction (no paid APIs, no UMLS licence needed).

Design (documented limitation: a corpus-derived lexicon replaces UMLS/MedCAT):
  * Lexicon of conditions / interventions is derived from the trials' own structured fields.
  * Oncology-specific genes, variants, histologies and therapy lines use curated regexes.
  * Negation uses a NegEx-style window; uncertain items are flagged, never silently resolved.
  * Criteria are split into inclusion/exclusion polarity, with numeric thresholds and time windows.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

# "v1" = original extractor (headline results; the default, unchanged).
# "v2" = fixes for errors found in the manual validation (07_extraction_validation.py):
#   generic-word entities, criteria fragmented by hard line-wraps, negated inclusion statements.
VERSION = os.environ.get("CTMATCH_EXTRACTOR", "v1")

ABBREVIATIONS = {
    "htn": "hypertension", "dm": "diabetes mellitus", "t2dm": "type 2 diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus", "chf": "heart failure", "cad": "coronary artery disease",
    "mi": "myocardial infarction", "copd": "chronic obstructive pulmonary disease",
    "ckd": "chronic kidney disease", "esrd": "end stage renal disease", "afib": "atrial fibrillation",
    "hld": "hyperlipidemia", "gerd": "gastroesophageal reflux disease", "mdd": "major depressive disorder",
    "hcv": "hepatitis c", "hbv": "hepatitis b", "hiv": "hiv infection", "ra": "rheumatoid arthritis",
    "sle": "systemic lupus erythematosus", "tb": "tuberculosis", "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism", "cva": "stroke", "nsclc": "non-small cell lung cancer",
    "sclc": "small cell lung cancer", "aml": "acute myeloid leukemia", "cll": "chronic lymphocytic leukemia",
    "hcc": "hepatocellular carcinoma", "uti": "urinary tract infection", "osa": "obstructive sleep apnea",
}

GENES = ["EGFR", "ALK", "ROS1", "KRAS", "NRAS", "BRAF", "HER2", "ERBB2", "PD-L1", "PDL1", "BRCA1", "BRCA2",
         "MET", "RET", "NTRK", "TP53", "PIK3CA", "IDH1", "IDH2", "FLT3", "JAK2", "BCR-ABL", "MSI-H", "ER", "PR"]
GENE_RE = re.compile(r"\b(" + "|".join(re.escape(g) for g in GENES) + r")\b")
VARIANT_RE = re.compile(
    r"\b(exon\s*\d+\s*(?:deletion|insertion|skipping)|[LGTVEDR]\d{2,4}[A-Z]|T790M|L858R|G12[CDV]|V600E)\b", re.I)
HISTOLOGY = ["adenocarcinoma", "squamous", "small cell", "large cell", "ductal", "lobular", "papillary",
             "follicular", "glioblastoma", "astrocytoma", "melanoma", "lymphoma", "myeloma", "sarcoma"]
HIST_RE = re.compile(r"\b(" + "|".join(HISTOLOGY) + r")\b", re.I)
THERAPY_RE = re.compile(
    r"\b(first[- ]line|second[- ]line|third[- ]line|treatment[- ]naive|previously treated|prior (?:chemo\w*|"
    r"radiation|radiotherapy|therapy|treatment|surgery)|neoadjuvant|adjuvant|maintenance)\b", re.I)

NEG_CUES = re.compile(r"\b(no|not|denies|denied|without|negative for|absence of|free of|never|none|ruled out)\b", re.I)
OP_WORDS = {
    ">=": [r"≥", r">=", r"at least", r"greater than or equal to", r"no less than", r"minimum of"],
    "<=": [r"≤", r"<=", r"at most", r"less than or equal to", r"no more than", r"not more than", r"maximum of"],
    ">": [r">", r"greater than", r"more than", r"above", r"exceed\w*"],
    "<": [r"<", r"less than", r"fewer than", r"below", r"under"],
}
_OP_RE = "|".join(f"(?P<op{i}>{'|'.join(v)})" for i, v in enumerate(OP_WORDS.values()))
NUMERIC_RE = re.compile(
    r"(?P<name>[A-Za-z][A-Za-z0-9 /\-]{2,35}?)\s*(?:of|is|was|:)?\s*(?:" + _OP_RE + r")\s*(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|mg/dl|g/dl|mmol/l|x ?10\^?\d+/l|/mm3|/ul|ml/min|mg|kg|mm ?hg|years?|months?|weeks?|days?)?",
    re.I)
WINDOW_RE = re.compile(
    r"\b(within|in the (?:past|last|previous)|during the (?:past|last)|prior to|before)\s+(?:the\s+)?(?:last\s+|past\s+)?"
    r"(\d+)\s*(day|week|month|year)s?", re.I)

_TOK = re.compile(r"[a-z0-9][a-z0-9\-']*")


def norm(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\- ]+", " ", t)
    toks = [ABBREVIATIONS.get(w, w) for w in t.split()]
    toks = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in toks]
    return " ".join(" ".join(toks).split())


SYNONYMS = {
    "carcinoma": "cancer", "neoplasm": "cancer", "neoplasia": "cancer", "malignancy": "cancer",
    "malignant": "cancer", "tumor": "cancer", "tumour": "cancer", "cancers": "cancer",
    "cervix": "cervical", "breast": "breast", "mammary": "breast", "kidney": "renal", "liver": "hepatic",
    "heart": "cardiac", "lung": "pulmonary", "myocardial": "cardiac", "infarction": "infarct",
    "hypertensive": "hypertension", "diabetic": "diabetes", "leukaemia": "leukemia",
}
_CANON_STOP = {"of", "and", "the", "in", "with", "type", "stage", "primary", "disease", "syndrome", "chronic",
               "acute", "advanced", "metastatic", "recurrent", "unspecified", "other"}


def canon_tokens(term: str) -> frozenset[str]:
    """Canonical token set used for soft (synonym-aware) condition matching."""
    return frozenset(SYNONYMS.get(w, w) for w in norm(term).split() if w not in _CANON_STOP)


def soft_match(a: frozenset[str], b: frozenset[str]) -> bool:
    if not a or not b:
        return False
    inter = a & b
    if not inter:
        return False
    if len(inter) / len(a | b) >= 0.5:
        return True
    return (a <= b or b <= a) and bool(inter - {"cancer"})


class Lexicon:
    """Corpus-derived vocabulary of condition and intervention names with IDF weights."""

    def __init__(self, corpus: list[dict], max_words: int = 5, min_len: int = 4):
        self.cond_df: Counter = Counter()
        self.drug_df: Counter = Counter()
        for t in corpus:
            for c in {norm(x) for x in t["conditions"] if x}:
                if min_len <= len(c) and len(c.split()) <= max_words:
                    self.cond_df[c] += 1
            for d in {norm(x) for x in t["interventions"] if x}:
                if min_len <= len(d) and len(d.split()) <= max_words:
                    self.drug_df[d] += 1
        self.n = len(corpus)
        self.max_words = max_words

    def idf(self, term: str, kind: str = "cond") -> float:
        df = (self.cond_df if kind == "cond" else self.drug_df).get(term, 0)
        return math.log((self.n + 1) / (df + 1))

    GENERIC = {
        "patient", "children", "healthy", "severe", "walking", "knee", "therapy", "radiation", "rest", "routine",
        "test", "woman", "man", "tumor", "recurrent", "spinal", "high-dose", "smoke", "weakness", "steroid",
        "cancer patient", "treatment", "surgery", "disease", "pain", "chemotherapy", "drug", "placebo", "control",
        "standard of care", "usual care", "no intervention", "observation", "questionnaire", "exercise", "diet",
    }

    GENERIC_V2 = {
        "other", "prior treatment", "participation", "time", "assessment", "information", "intervention",
        "medication", "exposure", "affect", "birth", "high risk", "symptom", "active", "chronic", "caregiver",
        "appendix", "physician", "diagnosi", "cohort", "examination", "history", "clinical investigation",
        "investigational", "resting", "female", "male", "women", "men", "child", "adult", "subject", "pregnancy",
        "consent", "informed consent", "study", "trial", "clinical trial", "participant", "condition", "illness",
        "infection", "abnormal", "allergic", "complication", "function", "level", "life", "age",
    }

    def find(self, text: str, kind: str = "cond", min_idf: float = 3.3) -> list[str]:
        """Longest-match n-gram lookup of lexicon terms in text (after normalisation)."""
        vocab = self.cond_df if kind == "cond" else self.drug_df
        toks = norm(text).split()
        found, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(self.max_words, len(toks) - i), 0, -1):
                cand = " ".join(toks[i : i + n])
                if (cand in vocab and cand not in self.GENERIC and self.idf(cand, kind) >= min_idf
                        and not (VERSION == "v2" and cand in self.GENERIC_V2)):
                    hit = (cand, n)
                    break
            if hit:
                found.append(hit[0])
                i += hit[1]
            else:
                i += 1
        return found


def is_negated(text: str, start: int, window: int = 40) -> bool:
    return bool(NEG_CUES.search(text[max(0, start - window): start]))


def parse_age_bound(s: str) -> float | None:
    m = re.match(r"\s*(\d+)\s*(year|month|week|day)", s or "", re.I)
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2).lower()
    return v / {"year": 1, "month": 12, "week": 52, "day": 365}[unit]


# ------------------------------------------------------------------ patient (topic) side
def parse_patient(text: str, lex: Lexicon) -> dict:
    """Structured patient profile from a free-text topic. Unresolved info stays 'unknown'."""
    age = None
    m = re.search(r"(\d{1,3})[- ]?(?:year|yr|y/?o\b|yo\b)", text, re.I)
    if m:
        age = float(m.group(1))
    else:
        m = re.search(r"(\d{1,2})[- ]?(month|week|day)[- ]?old", text, re.I)
        if m:
            age = float(m.group(1)) / {"month": 12, "week": 52, "day": 365}[m.group(2).lower()]
    low = text.lower()
    sex = "unknown"
    if re.search(r"\b(woman|female|girl|she|her|mrs|ms)\b|\b\d+\s?(?:yo|y/o)?\s?f\b", low):
        sex = "female"
    if re.search(r"\b(man|male|boy|he|his|mr)\b|\b\d+\s?(?:yo|y/o)?\s?m\b", low):
        sex = "male" if sex == "unknown" else sex  # ambiguous mixes stay with first cue only if unique
        if re.search(r"\b(woman|female|girl)\b", low) and re.search(r"\b(man|male|boy)\b", low):
            sex = "unknown"

    conds_pos, conds_neg = [], []
    for sent in re.split(r"(?<=[.;])\s+", text):
        low_sent = sent.lower()
        for term in lex.find(sent, "cond"):
            pos = low_sent.find(term.split()[0][:5])  # approximate mention position
            (conds_neg if pos > 0 and is_negated(low_sent, pos) else conds_pos).append(term)
    drugs = sorted(set(lex.find(text, "drug")))
    return {
        "age": age, "sex": sex,
        "conditions": sorted(set(conds_pos) - set(conds_neg)),
        "negated_conditions": sorted(set(conds_neg)),
        "drugs": drugs,
        "genes": sorted({g.upper() for g in GENE_RE.findall(text)}),
        "variants": sorted({v.upper() for v in VARIANT_RE.findall(text)}),
        "histology": sorted({h.lower() for h in HIST_RE.findall(text)}),
        "therapy": sorted({norm(t) for t in THERAPY_RE.findall(text)}),
    }


# ------------------------------------------------------------------ trial side
_SECTION = re.compile(r"(inclusion|exclusion)\s+criteria\s*:?", re.I)


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)]|[A-Za-z][.)]|\(\w{1,3}\))\s+")
_NEG_START = re.compile(r"^\s*(?:no|not|without|absence of|never|none)\b", re.I)


def _split_lines_v2(block: str) -> list[str]:
    """Split a block into criteria, re-joining lines that were only hard-wrapped (continuations)."""
    items: list[str] = []
    for raw in block.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if not items or _BULLET.match(raw):
            items.append(line)
        elif not re.search(r"[.;:]$", items[-1]) or line[0].islower():
            items[-1] = items[-1] + " " + line  # continuation of a wrapped criterion
        else:
            items.append(line)
    return items


def split_criteria(criteria: str) -> list[tuple[str, str]]:
    """Return [(polarity, criterion_text)]; polarity in {'inclusion','exclusion','unknown'}."""
    if not criteria:
        return []
    parts = _SECTION.split(criteria)
    pairs: list[tuple[str, str]] = []
    if len(parts) == 1:
        pol, blocks = "unknown", [criteria]
        pairs = [(pol, b) for b in blocks]
    else:
        if parts[0].strip():
            pairs.append(("unknown", parts[0]))
        for i in range(1, len(parts), 2):
            pairs.append((parts[i].lower(), parts[i + 1] if i + 1 < len(parts) else ""))
    out = []
    for pol, block in pairs:
        if VERSION == "v2":
            lines = _split_lines_v2(block)
        else:
            lines = re.split(r"\n\s*(?:[-*•]|\d+[.)])\s*|\n", block)
        for line in lines:
            line = re.sub(r"\s+", " ", line).strip(" -*•")
            if VERSION == "v2" and line.endswith(":") and len(line.split()) <= 4:
                continue  # section header such as "Cohorts:"
            if len(line) >= 6:
                p = pol
                if VERSION == "v2" and pol == "inclusion" and _NEG_START.match(line):
                    p = "exclusion"  # "No prior treatment with X" under Inclusion: patient must NOT have X
                out.append((p, line))
    return out


def parse_criterion(pol: str, text: str, lex: Lexicon) -> dict:
    nums = []
    for m in NUMERIC_RE.finditer(text):
        op = next((list(OP_WORDS)[i] for i in range(4) if m.group(f"op{i}")), None)
        if op:
            nums.append({"attr": norm(m.group("name")), "op": op, "value": float(m.group("val")),
                         "unit": (m.group("unit") or "unknown").lower()})
    w = WINDOW_RE.search(text)
    return {
        "text": text, "polarity": pol,
        "conditions": sorted(set(lex.find(text, "cond"))),
        "drugs": sorted(set(lex.find(text, "drug"))),
        "genes": sorted({g.upper() for g in GENE_RE.findall(text)}),
        "variants": sorted({v.upper() for v in VARIANT_RE.findall(text)}),
        "histology": sorted({h.lower() for h in HIST_RE.findall(text)}),
        "therapy": sorted({norm(t) for t in THERAPY_RE.findall(text)}),
        "numeric": nums,
        "window": {"direction": w.group(1).lower(), "value": int(w.group(2)), "unit": w.group(3).lower()} if w else None,
        "uncertain": pol == "unknown",
    }


def parse_trial_graph_record(trial: dict, lex: Lexicon) -> dict:
    return {
        "nct_id": trial["nct_id"],
        "conditions": sorted({norm(c) for c in trial["conditions"] if c}),
        "interventions": sorted({norm(i) for i in trial["interventions"] if i}),
        "gender": trial["gender"].lower() or "all",
        "min_age": parse_age_bound(trial["min_age"]),
        "max_age": parse_age_bound(trial["max_age"]),
        "criteria": [parse_criterion(p, t, lex) for p, t in split_criteria(trial["criteria"])],
    }
