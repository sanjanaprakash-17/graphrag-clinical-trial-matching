# Appendices

## Appendix A. Reproduction guide

The artefact is published in the GitHub repository https://github.com/sanjanaprakash-17/graphrag-clinical-trial-matching. It contains `src/` (library code), `scripts/` (numbered experiment steps), `tests/`, `config.yaml`, `requirements.txt`, `README.md`, `results/`, `pictures/` and `report/`. To check the work without any data, install the requirements and run the unit tests and `report/verify_report.py`. To reproduce the full results, place the TREC Clinical Trials 2021 topics, relevance judgements and the five ClinicalTrials.gov archive files of 27 April 2021 in `data/raw/` (see `data/README.md`) and run the scripts in order:

```
pip install -r requirements.txt
python scripts/01_build_corpus.py
python scripts/02_run_baselines.py
python scripts/03_run_graph_systems.py
python scripts/04_statistics.py
python scripts/05_generate_answers.py
python scripts/06_evaluate_answers.py --nli
python scripts/07_extraction_validation.py
python scripts/08_ablation.py
python scripts/09_extractor_v2.py
python scripts/10_sensitivity_cv.py
python scripts/11_robustness_tests.py
python scripts/12_fusion_fine_grid.py
python scripts/13_scoring_weight_cv.py
python scripts/05b_export_neo4j.py      # optional
python -m pytest tests                   # 30 unit tests
```

Answer generation takes about two hours on a GTX 1650. The run file of every system is stored in `results/runs/`, so scores can be recomputed without re-running retrieval. The report is rebuilt with `python report/make_figures.py` and `python report/build_pdf.py` (needs `requirements-report.txt` and Microsoft Edge or Google Chrome).

## Appendix B. Configuration

The settings below are the single source of truth for the experiments (`config.yaml`).

```
{CONFIG}
```

Graph scoring weights (`GraphConfig`): condition 2.0, drug 0.5, inclusion match 1.0 (cap 3), exclusion conflict 1.0, missing attribute 0.5 (cap 6), age or sex mismatch 3.0, one-hop tie-breaker 0.001.

## Appendix C. Implementation environment

Windows 11; Python 3.12.1; NVIDIA GeForce GTX 1650 (4 GB); PyTorch 2.5.1 (CUDA 12.1); Transformers 4.46.3; Sentence-Transformers 3.3.1; SciPy, pandas, NumPy and pytest (pinned in `requirements.txt`). The dense encoder is sentence-transformers/all-MiniLM-L6-v2, the generator is Qwen/Qwen2.5-0.5B-Instruct and the entailment model is cross-encoder/nli-deberta-v3-small. TensorFlow and Flax were disabled in code because of a Keras conflict.

## Appendix D. Artefact access

The final project is available in the GitHub repository: https://github.com/sanjanaprakash-17/graphrag-clinical-trial-matching

## Appendix E. Word count statement

The body of the dissertation (Chapters 1 to 9, excluding the cover page, declaration, abstract, acknowledgements, contents, references, appendices, figure captions and the text inside tables) contains {WORDS_EXCL} words. Including the text of tables and captions the count is {WORDS_INCL} words. Counts were produced by `report/wordcount.py`.

## Appendix F. Response to supervisory feedback

The supervisor's feedback of 2 December 2026 had 23 points. Table F1 lists each point, the action taken and where it is addressed.

| Feedback point | Action taken | Where |
|---|---|---|
| 1. Chapter numbering broken from Chapter 2 | Document rebuilt with correct chapter and section numbers; every table, figure and cross-reference follows them | All chapters |
| 2. Contents page numbers out of date | Contents list regenerated from the final pages | Contents |
| 3. Abstract not readable on its own | Abstract rewritten in plain language | Abstract |
| 4. Unclear sentences (scope, research gap, graph statistics and scoring, statistics paragraph, topic examples) | All five passages rewritten | 1.3, 2.9, 3.5, 3.8, 4.3 |
| 5. Contradictions with tables | Oncology ordering, Cliff's delta wording, judged versus eligible counts and the Wilcoxon sentence corrected; Threats to validity heading restored; AI use stated in the declaration; P@5 and latency defined; reference slips fixed | 4.4, 4.2, 4.1, 3.8, 6.4, declaration, references |
| 6. Editing note, unfinished text, empty Appendix F | Note and placeholders removed; reflection completed; this appendix filled | 7.1 to 7.6, Appendix F |
| 7. Table 7.1 had no actual dates | Planned dates (proposal) and actual dates (file timestamps) given for every package | Table 7.1, Appendix J |
| 8. Risk table was an after-the-event log | Rebuilt from the proposal's risk matrix with impact, likelihood, planned mitigation, what happened and outcome | Table 7.2 |
| 9. Only three meetings; five-week gap | Recorded as they were and the gap and its cost are stated; the feedback of 02/12/2026 is added; no meetings were added | 7.5, Table 7.3 |
| 10. Git created at the end | Cannot be changed afterwards. Stated as a weakness; dated file evidence added | 7.3, Appendix J |
| 11. Ethics and data governance too short | Expanded into its own section | 7.4 |
| 12. Scoring revised on the same topics; weights not checked on unseen topics | Added cross-validation of three scoring weights (27 settings) and of the fusion and conflict weights; the limitation is stated | 3.9, 4.6, 6.4, Table H8 |
| 13. TREC 2022 offers 50 new topics | Not run, for lack of time. Stated as the main remaining limitation and as the first item of further work | 6.4, 8 |
| 14. Sharp drop in the fusion study, grid too coarse | Finer grid added; the drop is explained by the graph's top trials displacing the text rankings' trials in the fused top 10, and the default weight is shown to lie on a plateau | 4.6, Figure 4.4, Table H6 |
| 15. Gain comes from eligibility rules, not graph traversal | Stated in the Discussion; a flat-table comparison is listed as further work | 6.2, 8 |
| 16. RQ4 weakly tested | Framed as inconclusive throughout | 4.9, 6.1, Abstract, 9 |
| 17. Corpus subset: scores not comparable with TREC | Stated in the Introduction, Results, Discussion and Abstract | 1.3, 4, 6.4 |
| 18. Extraction validation: 60 criteria, one annotator; v2 not re-validated | Limitation stated; v2 re-validation listed as further work | 6.4, 8 |
| 19. Research-gap paragraph unreadable | Rewritten | 2.9 |
| 20. Few recent references | Added later TREC tracks, LLM-based trial matching and knowledge-graph work; 19 of the 43 references are now from 2022 or later | 2.2, 2.5, 2.7, References |
| 21. Citations not supporting their sentences; track years wrong | Track history now cites the TREC pages; Precision Medicine years corrected to 2017 to 2020 | 2.1 |
| 22. Two unclear sentences (Kusa and Ghafourian; Nogueira and Cho) | Rewritten | 2.2 |
| 23. arXiv entries where a published version exists | Replaced with the published versions where one exists; the remaining entries have no published version | References |

*Table F1: Supervisor feedback of 02/12/2026 and the changes made.*

## Appendix G. Extraction validation details

The 60-criterion sample is stored in `results/extraction_validation_sample.csv` and the per-criterion judgements are encoded in `scripts/07_extraction_validation.py`. Of the 60 sampled criteria, 20 were not segmented correctly (fragments, merged criteria or section headers). The dominant error types were: generic words matched by the lexicon (for example "other", "participation", "time"); line-based splitting of multi-line criteria (a third of the sample); numeric patterns that miss ages written as "> 18 years" or "Ages 18 - 95"; and negated inclusion statements that are not inverted. The annotation was done by a single annotator with the AI assistance described in the declaration, and was not checked by a second person or a clinician.

## Appendix H. Further results

{{TH1}}

*Table H1: Precision at 10 (strict) comparisons, 75 topics, Benjamini–Hochberg adjusted.*

{{TH2}}

*Table H2: Adjusted p-values for the nDCG@10 comparisons under three significance tests.*

{{TH3}}

*Table H3: Ablation results (75 topics).*

{{TH4}}

*Table H4: Fusion-weight sensitivity, coarse grid (75 topics).*

{{TH5}}

*Table H5: Cross-validation folds (chosen settings and held-out scores).*

{{TH6}}

*Table H6: Fusion-weight sensitivity, fine grid, with the number of the graph's own top-10 trials that enter the fused top 10 (75 topics).*

{{T43}}

*Table H7: Mean nDCG@10 on the seven oncology topics.*

{{T44}}

*Table H8: Cross-validated (held-out) nDCG@10 for tuned hybrids compared with the default setting and the text-only baseline (unadjusted p-values).*

{{TH7}}

*Table H9: Scoring-weight sensitivity: 27 settings of the age and sex penalty, the missing-attribute penalty and the inclusion-match reward.*

## Appendix I. Provenance of reported results

| Reported in | Source file |
|---|---|
| Tables 4.1, 4.2, H1 and H2 | `results/all_metrics.csv`, `results/significance.csv`, `results/robustness_tests.csv` |
| Table H3 and Figure 4.3 | `results/ablation.csv` |
| Figure 4.4, Tables H4 to H6 | `results/sensitivity.csv`, `results/cv_folds.csv`, `results/fusion_fine_grid.csv` |
| Tables H8 and H9 | `results/cv_summary.json`, `results/scoring_weight_grid.csv`, `results/scoring_weight_cv.json` |
| Table 4.3 | `results/extraction_validation.json` |
| Table 4.4 | `results/v2/v2_metrics.csv` |
| Table 4.5 and answer tests | `results/answer_metrics*.csv`, `results/answers.jsonl` |
| Numbers and tables in Chapter 4 | generated by `report/facts.py` from the files above |
| Figures | `report/make_figures.py` (also saved in `pictures/`) |
| Run files used for answer generation | `results/runs_at_answer_generation/` |

## Appendix J. Dated evidence of progress

The Git repository was created late (Section 7.3). The dates below come from the creation and modification times of the project files and from the supervision record.

| Evidence | Date and time (2026) |
|---|---|
| Proposal accepted; proposal draft reviewed | 30 Sep; 13 Oct (supervision record) |
| TREC topics and relevance judgements downloaded | 13 Nov, 20:43 |
| ClinicalTrials.gov archive files downloaded | 13 Nov, 20:45 to 20:49 |
| Corpus built | 13 Nov, 21:01 |
| Baseline runs (BM25, dense) | 13 Nov, 21:23 |
| Graph records and graph-only run | 13 Nov, 21:32 to 21:33 |
| Answer generation (300 answers) | 13 Nov, 21:49 to 23:55 |
| Extraction validation | 13 Nov, 21:54 |
| Ablation | 13 Nov, 22:11 |
| Extractor v2 and its results | 14 Nov, 00:21 to 00:32 |
| Sensitivity, cross-validation and robustness results | 15 Nov, 21:36 |
| Tie-breaking fix and recomputation of all graph results | 15 Nov, 21:42 to 22:05 |
| Report sources first written | 15 Nov, 22:02 |
| Draft sent to supervisor | 30 Nov (supervision record) |
| Supervisor feedback received | 2 Dec (supervision record) |
| Fine fusion grid and scoring-weight cross-validation | 2 Dec |

*Table J1: Dated evidence of progress.*
