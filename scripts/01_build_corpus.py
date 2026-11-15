"""Step 1: build the experiment corpus (judged trials + random distractors) as JSONL.

Usage: python scripts/01_build_corpus.py
"""
import glob
import json
import random
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ctmatch.data import iter_trials, load_qrels  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    rng = random.Random(cfg["seed"])
    zips = sorted(Path(p) for p in glob.glob(str(ROOT / cfg["data"]["trials_zip_glob"])))
    assert zips, "No trial zips found - run the download first."

    qrels = load_qrels(ROOT / cfg["data"]["qrels"])
    judged = {d for docs in qrels.values() for d in docs}

    all_ids = []
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            all_ids += [Path(n).stem for n in zf.namelist() if n.endswith(".xml")]
    print(f"Collection size: {len(all_ids)} trials; judged: {len(judged)}")

    pool = sorted(set(all_ids) - judged)
    distractors = set(rng.sample(pool, min(cfg["corpus"]["n_distractors"], len(pool))))
    keep = judged | distractors

    out = ROOT / cfg["data"]["processed_dir"] / "corpus.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for rec in iter_trials(zips, wanted=keep):
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"Wrote {n} trials to {out} ({len(judged)} judged + {len(distractors)} distractors requested)")


if __name__ == "__main__":
    main()
