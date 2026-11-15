# Data (not included in the artefact)

The experiments use public data that must be downloaded; nothing here is a real patient record.

1. TREC Clinical Trials 2021 topics and relevance judgements (qrels): https://www.trec-cds.org/2021.html and
   https://trec.nist.gov/data/trials/qrels2021.txt  ->  save as `data/raw/topics2021.xml` and `data/raw/qrels2021.txt`.
2. The 27 April 2021 ClinicalTrials.gov snapshot used by the track (five files `ClinicalTrials.2021-04-27.part1.zip` ...
   `part5.zip`, 375,580 trials) from the same track page  ->  `data/raw/`.
3. `python scripts/01_build_corpus.py` then creates `data/processed/` (46,162-trial corpus); later scripts create the
   embedding cache, graph records and Neo4j export. These derived files are large and are regenerated, not shipped.

Stored run files and result tables in `results/` let you check every reported number without downloading anything
(see the Quick verification section of the README).
