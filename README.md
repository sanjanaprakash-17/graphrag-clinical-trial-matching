# Hybrid graph + vector retrieval vs vector-RAG for clinical trial matching (TREC CT 2021)

MSc dissertation artefact (LDSCI7237). Repository: https://github.com/sanjanaprakash-17/graphrag-clinical-trial-matching A controlled comparison of six retrieval systems on the official TREC Clinical
Trials 2021 track (75 topics, official graded relevance judgements), with answer generation under a fixed context budget.

> Research prototype for information-retrieval evaluation only. Not a clinical decision-support tool.

## Systems compared
| Name | Description | nDCG@10 |
|---|---|---|
| `bm25` | Okapi BM25 over trial text | 0.421 |
| `dense` | MiniLM-L6-v2 chunk embeddings, trial score = max chunk similarity | 0.436 |
| `bm25_dense_rrf` | Reciprocal-rank fusion of BM25 + dense | 0.478 |
| `graph_only` | Schema-constrained knowledge-graph retrieval (<=2 hops), eligibility-aware scoring | 0.159 |
| `hybrid_graphrag` | Dense + graph, equal fusion weights (the proposal's hybrid) | 0.400 |
| `hybrid_bm25_dense_graph` | BM25 + dense + graph (additional system) | 0.508 |

Main finding: the pre-stated hypothesis (dense + graph beats dense) is **not supported** at equal fusion weights; adding the
graph to BM25 + dense gives a statistically significant but small gain (+0.030 nDCG@10). The corpus is a 46,162-trial subset
(all judged trials + 20,000 random ones), so scores are comparable between systems only. Full analysis: `report/Dissertation.pdf`.

## Quick verification (no data, no GPU needed)
```bash
pip install -r requirements.txt
python -m pytest tests                  # 30 unit tests
python report/verify_report.py          # rebuilds every number in the report from results/ and checks it
```
`results/` holds every metric table, run file and the 300 generated answers, so each reported number can be checked directly.

## Full pipeline (needs the public data, see data/README.md)
```bash
python scripts/01_build_corpus.py        # judged trials + 20k random distractors -> data/processed/corpus.jsonl
python scripts/02_run_baselines.py       # BM25, dense, BM25+dense
python scripts/03_run_graph_systems.py   # build graph; graph-only and hybrid systems; results/all_metrics.csv
python scripts/04_statistics.py          # Wilcoxon, Cliff's delta, bootstrap CI, Benjamini-Hochberg
python scripts/05_generate_answers.py    # local LLM answers under a 4,000-token budget (~2 h on a GTX 1650)
python scripts/06_evaluate_answers.py --nli
python scripts/07_extraction_validation.py   # extraction quality on 60 annotated criteria
python scripts/08_ablation.py            # scoring-component ablation
python scripts/09_extractor_v2.py        # corrected extractor robustness check (results/v2/)
python scripts/10_sensitivity_cv.py      # fusion-weight sensitivity + 5-fold cross-validation
python scripts/11_robustness_tests.py    # randomisation and paired t-tests
python scripts/12_fusion_fine_grid.py    # fine fusion-weight grid + why performance drops
python scripts/13_scoring_weight_cv.py   # cross-validation of the hand-set scoring weights
python scripts/05b_export_neo4j.py       # optional: CSV + Cypher export of the graph for Neo4j
```
All settings are in `config.yaml` (seed 42). To rebuild the report PDF: `pip install -r requirements-report.txt`, then
`python report/make_figures.py` and `python report/build_pdf.py` (needs Microsoft Edge or Google Chrome).

## Folder map
| Folder / file | Content |
|---|---|
| `src/ctmatch/` | data loading, BM25/dense/RRF, extractor, graph + scoring, metrics, statistics, RAG |
| `scripts/` | numbered experiment steps (above) and `package_artefact.py` |
| `tests/` | 30 unit tests |
| `results/` | metric tables, significance, ablation, validation, sensitivity/CV, answers, `runs/` (ranked lists) |
| `pictures/` | every report figure as PNG |
| `report/` | chapter sources (Markdown), `facts.py` (all numbers generated from results), build scripts, final PDF |
| `data/README.md` | how to obtain the public data (raw/processed data are not included) |

## Deviations from the proposal (documented, with reasons)
1. **Topics:** no official TREC CT 2021 topic is an NSCLC case, so all 75 topics are used (7 oncology topics reported separately).
2. **Corpus:** 26,162 judged trials + 20,000 random distractors (not the full 375,580) for feasibility.
3. **No paid APIs:** MiniLM embeddings (not OpenAI) and a local Qwen2.5-0.5B-Instruct generator (not GPT-4o-mini).
4. **Extraction:** rule-based with a corpus-derived lexicon (no UMLS/MedCAT/PubMedBERT).
5. **Graph formula:** the missing-attribute penalty sits inside the criterion sum and is capped; match points are capped.
6. **Fusion:** weighted Reciprocal Rank Fusion (k = 60) replaces "alpha = 0.5".
7. **Answer evaluation:** RAGAS-inspired local metrics (NLI entailment, qrels-based recall) instead of an LLM judge.
8. **Graph store:** an in-memory typed graph for the experiments; a Neo4j CSV/Cypher export is provided.

## Reproducibility notes
- Seeds, model versions, chunk sizes, weights and budgets are fixed in `config.yaml`; library versions are pinned.
- Graph ties are broken by trial id (deterministic). The answers were generated from the run files kept in
  `results/runs_at_answer_generation/`, made before this tie-break fix (largest nDCG@10 change 0.001).
- Known environment issues: transformers > 4.46.3 failed with torch 2.5.1; TensorFlow is disabled in code (`USE_TF=0`)
  because of a Keras clash; on Windows run Python with `-X utf8` when printing non-ASCII characters.

## Limitations
Single-annotator extraction validation; small local generator; corpus subset; the graph scoring was revised once after the first
results (no separate held-out topic set; a cross-validated check of the fusion weights is provided); Neo4j export not loaded
into a running database.

## Presentation
`presentation/Dissertation_Presentation.pptx` (interactive slides: menu, Home/Back/Next buttons, clickable question menu with backup slides) and `presentation/Presenter_Script.docx` / `.pdf` (what to say on each slide).

`Dissertation_editable.docx` is the same report as `Dissertation.pdf` in an editable Word format (built by `report/build_docx.py`).
