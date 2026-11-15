# 7. Project Management and Reflection

*Text in square brackets is for the author to complete before submission. Dates, meeting details and the supervisor's name are deliberately left blank and must be filled with real information only. Delete this note when done.*

## 7.1 Plan against outcome

The proposal's plan ran beyond the submission date of 4 December 2026, so it was compressed. Work was organised in packages, separating fixed commitments from flexible activities that could absorb delay (Table 7.1).

| Work package | Type | Planned | Outcome |
|---|---|---|---|
| Proposal and literature review | Fixed | [dates] | Completed |
| Data acquisition and corpus construction | Flexible | [dates] | Completed; corpus restricted to judged trials plus 20,000 distractors |
| Baselines (BM25, dense, fusion) | Flexible | [dates] | Completed |
| Extractor and knowledge graph | Flexible | [dates] | Completed; scoring revised once after the first results |
| Hybrids, statistics, ablation | Flexible | [dates] | Completed |
| Answer generation and evaluation | Flexible | [dates] | Completed with a 0.5B model (1.5B too slow) |
| Extractor v2, sensitivity, cross-validation, robustness tests | Flexible | [dates] | Completed |
| Report writing | Fixed | [dates] | [status] |
| Draft to supervisor | Fixed | [date] | [status] |
| Final submission | Fixed | 4 December 2026, 1 pm GMT | [status] |

*Table 7.1: Work packages, planned against outcome. [Complete dates and statuses.]*

Separating fixed and flexible items helped: when a technical problem consumed time, only flexible packages had to be re-sequenced and the fixed dates were not at risk.

## 7.2 Risk management in practice

Table 7.2 records the risks that arose, what was done and the result.

| Risk | What happened | Action taken | Result |
|---|---|---|---|
| Benchmark differs from proposal | No topic is an NSCLC case | Used all 75 topics; 7 oncology topics separate | Documented (Section 3.1) |
| Hardware limits | 4 GB GPU could not index 375,580 trials or run a 1.5B generator | 46,162-trial corpus; 0.5B generator | Reported as threats |
| No paid services | Proposal assumed paid APIs | Open local models | Local RAGAS-style measures |
| Software conflicts | New library failed with PyTorch; TensorFlow clashed with Keras | Pinned versions; disabled TensorFlow | Recorded in requirements |
| Weak graph results | First graph-only score very low | Diagnosed, revised, disclosed | Cross-validation added |
| Overwriting results | Extractor v2 could replace earlier outputs | Full backup; v2 in separate files | v1 reproducible |
| Non-reproducible ranking | Tie-breaking depended on hash order (found late) | Deterministic tie-break; recomputed | Section 3.10 |
| Schedule | Proposal timeline ended after the deadline | Plan compressed; experiments first | [add outcome] |

*Table 7.2: Risks, actions and results.*

## 7.3 Tools, version control and governance

Development used Python with PyTorch, Sentence-Transformers, SciPy and pytest. Settings were held in one configuration file with a fixed seed, and the pipeline is a sequence of numbered scripts with 30 unit tests. A Git repository was created late in the project, after the main experiments, so its history does not record earlier progress; before the extractor changes a full copy of the project and its results was kept as a backup. [State where the repository or zip is stored for marker access.] The data are public and contain no real patient records.

## 7.4 Supervision and response to feedback

Supervisor: [supervisor name, role and department].

| Date | Topics discussed | Actions agreed |
|---|---|---|
| [date] | [e.g. title, scope, proposal feedback] | [actions] |
| [date] | [e.g. results and the negative finding] | [actions] |
| [date] | [e.g. draft feedback] | [actions] |

*Table 7.3: Supervision meetings. [Complete from your own notes; do not add meetings that did not happen.]*

[Summarise how feedback changed the work, for example agreement to use all 75 topics and to report the negative result as a main finding.]

## 7.5 Reflection

Five lessons stand out. First, checking the proposal's assumptions against the real data early (the absence of NSCLC topics) avoided a result that could not be defended. Second, a negative result is easier to handle when evaluation, statistics and validation are built to explain it and not merely to report it. Third, a controlled comparison needs discipline about what is tuned and when; reserving topics for a held-out check from the start would have been better than adding cross-validation afterwards. Fourth, reproducibility needs testing, not assumption: the hash-order tie-breaking problem was only found by re-running the same experiment. Fifth, constraints such as hardware and cost should be written into the design as explicit limits and reported.

If the project were repeated, effort would go earlier into extraction quality, since it limits everything downstream, and a clinician or second rater would be recruited to check the annotation. [Add your own reflection on your learning and working practice.]
