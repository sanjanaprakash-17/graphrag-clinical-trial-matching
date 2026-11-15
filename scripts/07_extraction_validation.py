"""Step 7: extraction-quality validation on a manually annotated random sample of 60 eligibility criteria.

Sample: results/extraction_validation_sample.csv (random.Random(42) over all 1.1M extracted criteria).
Annotation: the per-criterion judgements below were made by reading each criterion and the extractor's output.
NOTE: annotated by a single annotator (AI-assisted review, not a clinician). A clinician spot-check of this
sample is recommended and is listed as a limitation in the report.

Per criterion id: (segmentation_ok, TP, FP, FN) for clinical entities.
  TP = extracted entity that is a correct clinical entity; FP = spurious/generic entity;
  FN = clinical entity present in the text but not extracted.
Numeric: gold items (comparisons present in the text) vs correctly extracted (operator+value correct).
Windows: time windows present vs correctly extracted.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BAD_SEGMENTS = {4, 9, 10, 11, 12, 20, 22, 25, 27, 30, 35, 38, 41, 44, 46, 48, 52, 54, 57, 58}  # fragments / merged / headers
# id: (TP, FP, FN)  -- ids not listed have (0, 0, 0)
ENTITIES = {
    1: (3, 1, 1), 2: (1, 0, 0), 5: (0, 2, 0), 6: (0, 0, 1), 7: (2, 3, 1), 9: (1, 0, 0), 10: (0, 1, 0), 11: (1, 1, 0),
    13: (2, 1, 0), 14: (2, 1, 0), 15: (0, 0, 1), 16: (0, 4, 1), 17: (3, 1, 1), 19: (0, 1, 0), 20: (0, 1, 0),
    22: (0, 1, 0), 23: (3, 1, 0), 24: (0, 1, 0), 28: (1, 1, 0), 29: (3, 0, 3), 30: (0, 1, 0), 31: (1, 1, 0),
    32: (1, 0, 0), 33: (1, 0, 0), 34: (0, 0, 1), 35: (1, 0, 0), 36: (0, 2, 0), 37: (1, 0, 0), 38: (0, 1, 0),
    39: (1, 0, 0), 40: (0, 2, 0), 42: (1, 1, 0), 43: (1, 0, 0), 45: (1, 0, 0), 46: (1, 1, 0), 48: (0, 1, 0),
    49: (1, 0, 0), 50: (1, 0, 0), 51: (0, 0, 1), 52: (1, 0, 0), 53: (1, 0, 0), 54: (2, 2, 0), 55: (3, 0, 0),
    56: (2, 2, 0), 57: (1, 1, 0), 59: (1, 0, 0), 60: (0, 1, 0),
}
NUMERIC_GOLD = {5: 1, 8: 1, 9: 1, 18: 1, 28: 1, 32: 1, 33: 1, 34: 2, 41: 2, 53: 1}
NUMERIC_CORRECT = {33: 1, 34: 1, 41: 2, 53: 1}
WINDOW_GOLD = {13, 31, 48}
WINDOW_CORRECT = {13, 31, 48}
N = 60


def main() -> None:
    tp = sum(v[0] for v in ENTITIES.values())
    fp = sum(v[1] for v in ENTITIES.values())
    fn = sum(v[2] for v in ENTITIES.values())
    p, r = tp / (tp + fp), tp / (tp + fn)
    ng, nc = sum(NUMERIC_GOLD.values()), sum(NUMERIC_CORRECT.values())
    res = {
        "n_criteria": N,
        "segmentation_ok_rate": (N - len(BAD_SEGMENTS)) / N,
        "entity": {"TP": tp, "FP": fp, "FN": fn, "precision": round(p, 3), "recall": round(r, 3),
                   "f1": round(2 * p * r / (p + r), 3)},
        "numeric": {"gold": ng, "correct": nc, "recall": round(nc / ng, 3), "precision": 1.0},
        "window": {"gold": len(WINDOW_GOLD), "correct": len(WINDOW_CORRECT)},
        "polarity_unknown_rate": 3 / N,
        "annotator": "single annotator, AI-assisted; clinician check recommended",
        "dominant_errors": [
            "generic words matched by the corpus-derived lexicon (e.g. 'other', 'participation', 'time')",
            "line-based splitting breaks multi-line criteria into fragments (33% of sampled criteria)",
            "comparison regex misses ages ('> 18 years', 'Ages 18 - 95') and names containing parentheses",
            "negated inclusion statements ('No prior treatment with X') are not inverted",
        ],
    }
    out = ROOT / "results" / "extraction_validation.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
