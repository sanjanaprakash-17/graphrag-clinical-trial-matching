# 8. Further work

**Better Extraction.** The most straightforward next step stems from the insight that poor extraction affects the graph. Instead of using the extracted entities from a corpus-based lexicon, a biomedical named entity recognition tool, based on PubMedBERT [@gu2021] or any of the models included in scispaCy [@neumann2019], in combination with normalisation to UMLS [@bodenreider2004], will eliminate the noisy entities. The criteria should be split using a line-wrapping splitter, and reliable negation and numeric information (e.g., age and laboratory cutoffs) should be captured and incorporated into the scoring process, which currently does not use numeric criteria.

**Held-out evaluation and learned weights.** The scoring weights were set by hand, and only some were checked by cross-validation on the same 75 topics. The most important next test is the 2022 TREC Clinical Trials track, which used the same collection with 50 new topics [@roberts2022]: the weights frozen here could be tested on those topics, or learned on the 2021 topics with learning-to-rank. A score-based fusion, such as the convex combination that Bruch et al. found to outperform RRF [@bruch2023], would also remove the sensitivity to rank-fusion weights seen in Section 4.6.

**Separating the graph from the rules.** The same eligibility rules should be applied to a flat table of extracted criteria, without a graph, to test whether the graph structure itself adds anything beyond the rules.

**Criterion-level reasoning on the top results.** The graph could shortlist trials, with a stronger language model judging each criterion for the shortlist, as in recent work on language-model trial matching [@jin2024; @wornow2025; @nievas2024]. This limits the cost of an expensive model to a few trials and uses the graph where it is strongest, as a structured filter on eligibility.

**Full dataset and large models.** Replicate the experiments on the full 375,580-trial dataset with a larger generator and language model for faithfulness, in order to allow answer-level conclusions based on more than a 0.5-billion parameter model.

**Clinical validation.** A clinician or a second annotator should check a larger sample of extracted criteria, including criteria from the corrected extractor, and a sample of retrieved trials, giving inter-rater agreement and a view of whether the rankings would be useful in practice.

**Graph database and queries.** The graph is exported to Neo4j but not loaded in the experiments. Loading the graph would enable the formulation and testing of typed multi-hop queries, and the development of community summaries as in GraphRAG [@edge2024].
