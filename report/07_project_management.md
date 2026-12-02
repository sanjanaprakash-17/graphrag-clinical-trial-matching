# 7. Project Management and Reflection

## 7.1 Plan against outcome

The proposal set a 12-week plan from 19 October 2026 to 10 January 2027, but the submission deadline is 4 December 2026, so the plan was compressed. Table 7.1 compares planned and actual dates; the actual dates come from the timestamps of the project files (Appendix J) and the supervision record (Section 7.5).

| Work package | Type | Planned (proposal) | Actual (2026) | Outcome |
|---|---|---|---|---|
| Proposal and initial literature review | Fixed | before 19 Oct | proposal accepted 30 Sep; draft reviewed 13 Oct | Completed |
| Data acquisition and corpus construction | Flexible | 19 Oct to 8 Nov | 13 Nov | Completed; subset corpus |
| Baselines (BM25, dense, fusion) | Flexible | 19 Oct to 8 Nov | 13 Nov | Completed |
| Extractor, graph, extraction validation | Flexible | 9 to 29 Nov | 13 to 14 Nov | Completed; scoring revised once |
| Hybrids, statistics, ablation | Flexible | 30 Nov to 13 Dec | 13 Nov | Completed |
| Answer generation and evaluation | Flexible | 14 to 27 Dec | 13 to 14 Nov | Completed (0.5B model) |
| Extractor v2, sensitivity, cross-validation, robustness, tie-break fix | Flexible | not planned | 14 to 15 Nov | Added; graph results recomputed |
| Report drafting and revision | Fixed | 28 Dec to 10 Jan | first draft 15 Nov; revised 25 to 28 Nov | Completed |
| Draft to supervisor | Fixed | not specified | 30 Nov | Completed |
| Extra analyses and corrections after feedback | Flexible | not planned | 2 Dec | Completed (Appendix F) |
| Final submission | Fixed | 10 Jan 2027 | 4 Dec, 1 pm GMT (deadline) | Due |

*Table 7.1: Work packages: planned (proposal) against actual (file dates).*

The main experiments were therefore carried out in three days (13 to 15 November), far faster than planned. This was possible because the paid-API and graph-database components of the proposal were replaced by local models and an in-memory graph (Section 3.1), but it left little room for supervisor review during the build (Section 7.5).

## 7.2 Risk management

Table 7.2 lists the risks in the proposal, with the impact, likelihood and mitigation given there, and what happened. Three further risks arose. No risk register was kept during the project, so the table was reconstructed from the proposal and the project record.

| Risk | Impact / likelihood (proposal) | Planned mitigation (proposal) | What happened | Outcome |
|---|---|---|---|---|
| Text2Cypher syntax or schema errors | High / Medium | Restricted schema, validation, unit tests, template fallback | Did not arise: retrieval is rule-based on a fixed schema | Avoided by design (3.5) |
| Extraction quality | High / Medium | Annotated validation subset; report precision, recall, F1 | Materialised: entity precision about 0.55 | Validated; corrected extractor tried; limitation remains (4.7, 4.8) |
| UMLS or MedCAT access | Medium / Medium | Confirm access early; find an alternative | Materialised: not used | Rule-based extractor (3.4) |
| Incomplete judgements | Medium / Medium | Use official qrels; acknowledge limits | Accepted: unjudged counts as not relevant | Threat to validity (6.4) |
| API budget or model availability | Medium / Medium | Spending cap; caching; local fallback | Materialised: no paid APIs used | Open local models (3.1) |
| Clinical-expert access | Medium / Low | Clinical expert for regular reviews | Extraction validation not checked by a clinician | Limitation (6.4) |
| Few NSCLC topics | High / Medium | Verify topic count upfront; report topic-level results | Materialised: no NSCLC topics exist | All 75 topics used (3.1) |
| Hardware limits | Not in proposal | None planned | 4 GB GPU could not index 375,580 trials or run a 1.5B generator | Subset corpus; 0.5B generator |
| Software conflicts | Not in proposal | None planned | New library failed with PyTorch; TensorFlow clashed with Keras | Versions pinned |
| Non-reproducible ranking | Not in proposal | None planned | Tie-breaking depended on hash order (found late) | Deterministic tie-break (3.10) |

*Table 7.2: Risks, planned mitigation, and outcome.*

## 7.3 Tools, version control and governance

The code is in the GitHub repository https://github.com/sanjanaprakash-17/graphrag-clinical-trial-matching. Development used Python with PyTorch, Sentence-Transformers, SciPy and pytest, one configuration file with a fixed seed, and numbered scripts with 30 unit tests. A Git repository was created only after the main experiments, so its history does not show the earlier development; dated file evidence is given in Appendix J instead. Before the extractor was changed, a full copy of the project was saved as a backup. Committing from the first day would have given a verifiable history, and this was a weakness.

## 7.4 Ethics and data governance

All data are public: the TREC Clinical Trials 2021 topics and judgements, which describe synthetic patients, and trial records from ClinicalTrials.gov. No patient records or personal data were used and no human participants took part. The data were used only for this research, in line with the terms of their public sources, and are not redistributed in the artefact, which explains how to obtain them. The language models (all-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct) are open and run locally, so no data left the computer. The system is a research prototype for evaluating retrieval, not a medical device, and its output must not be used for diagnosis, treatment or trial referral. Generative AI was used as described in the declaration.

## 7.5 Supervision and response to feedback

Supervisor: Dr Waleed Iqbal, Assistant Professor in Data Science.

| Date | Topics discussed |
|---|---|
| 30/09/2026 | The project topic and proposal were explained to the supervisor and accepted. |
| 13/10/2026 | The draft proposal was shared and review comments were received, to be addressed afterwards. |
| 19/11/2026 | Final project review: the results obtained were discussed and the draft report was ready to be shared. |
| 30/11/2026 | Draft report sent to the supervisor. |
| 02/12/2026 | Written feedback from the supervisor on the draft (23 points). |

*Table 7.3: Supervision meetings and feedback.*

There were three meetings before the draft. None took place between 13 October and 19 November, and the main build (13 to 15 November) happened inside that gap, so the design and results were reviewed only after the experiments had finished. This was a weakness: earlier meetings would have allowed comment on choices such as the corpus subset and the fusion weights before the results were fixed. The feedback of 2 December led to the changes listed in Appendix F.

## 7.6 Reflection

Five lessons stand out. First, checking the proposal's assumptions against the real dataset (the absence of NSCLC topics) avoided a result that would have been hard to defend. Second, an evaluation should be planned to explain negative results as well as positive ones. Third, a controlled comparison needs discipline about what is tuned and when: reserving topics for testing, or using the TREC 2022 topics, would have been better than adding cross-validation afterwards. Fourth, reproducibility has to be tested, not assumed: the hash-order tie-breaking problem was found only because an experiment was repeated. Fifth, constraints such as hardware, licences and cost should be written into the design and reported. If the project were repeated, effort would go earlier into extraction quality, a clinician or second annotator would check the annotation, and I would keep version control, a dated risk register and a regular meeting schedule from the first week.
