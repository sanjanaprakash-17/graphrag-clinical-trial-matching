# Appendices

## Appendix A. Reproduction guide

The artefact is a folder containing `src/` (library code), `scripts/` (numbered experiment steps), `tests/`, `config.yaml`, `requirements.txt`, `README.md`, `results/`, `pictures/` and `report/`. To check the work without any data, install the requirements and run the unit tests and `report/verify_report.py`. To reproduce the full results, place the TREC Clinical Trials 2021 topics, relevance judgements and the five ClinicalTrials.gov archive files of 27 April 2021 in `data/raw/` (see `data/README.md`) and run the scripts in order:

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

[Insert the link to the repository or the name of the submitted zip file, and any access instructions for markers.]

## Appendix E. Word count statement

The body of the dissertation (Chapters 1 to 9, excluding the cover page, declaration, abstract, acknowledgements, contents, references, appendices, figure captions and the text inside tables) contains {WORDS_EXCL} words. Including the text of tables and captions the count is {WORDS_INCL} words. Counts were produced by `report/wordcount.py`; [check the final count with your word processor before submission and update this statement].

## Appendix F. Response to supervisory feedback

| Feedback point | Action taken | Where |
|---|---|---|
| [feedback 1] | [action] | [section] |
| [feedback 2] | [action] | [section] |
| [feedback 3] | [action] | [section] |

*Table F1. Feedback and changes. [Complete from your supervisor meetings.]*

## Appendix G. Extraction validation details

The 60-criterion sample is stored in `results/extraction_validation_sample.csv` and the per-criterion judgements are encoded in `scripts/07_extraction_validation.py`. Of the 60 sampled criteria, 20 were not segmented correctly (fragments, merged criteria or section headers). The dominant error types were: generic words matched by the lexicon (for example "other", "participation", "time"); line-based splitting of multi-line criteria (a third of the sample); numeric patterns that miss ages written as "> 18 years" or "Ages 18 - 95"; and negated inclusion statements that are not inverted. [State who annotated the sample and whether a second person checked it.]

## Appendix H. Further results

{{TH1}}

*Table H1: Precision at 10 (strict) comparisons, 75 topics, Benjamini–Hochberg adjusted.*

{{TH2}}

*Table H2: Adjusted p-values for the nDCG@10 comparisons under three significance tests.*

{{TH3}}

*Table H3: Ablation results (75 topics).*

{{TH4}}

*Table H4: Fusion-weight sensitivity (75 topics).*

{{TH5}}

*Table H5: Cross-validation folds (chosen settings and held-out scores).*

{{T43}}

*Table H6: Mean nDCG@10 on the seven oncology topics.*

{{T44}}

*Table H7: Cross-validated (held-out) nDCG@10 for tuned hybrids compared with the default setting and the text-only baseline (unadjusted p-values).*

## Appendix I. Provenance of reported results

| Reported in | Source file |
|---|---|
| Tables 4.1 and H6 | `results/all_metrics.csv`, `results/runs/*_per_topic.csv` |
| Tables 4.2, H1, H2 | `results/significance.csv`, `results/robustness_tests.csv` |
| Table H3 and Figure 4.3 | `results/ablation.csv` |
| Figure 4.4, Tables H4, H5 and H7 | `results/cv_summary.json`, `results/cv_folds.csv`, `results/sensitivity.csv` |
| Table 4.5 | `results/extraction_validation.json` |
| Table 4.6 | `results/v2/v2_metrics.csv` |
| Table 4.7 and answer tests | `results/answer_metrics*.csv`, `results/answers.jsonl` |
| All numbers in the text and tables of Chapter 4 | generated by `report/facts.py` from the files above |
| Figures | `report/make_figures.py` (also saved in `pictures/`) |
| Run files used for answer generation | `results/runs_at_answer_generation/` |
