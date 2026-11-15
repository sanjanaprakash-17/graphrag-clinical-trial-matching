# 8. Further work

**Better extraction.** The clearest next step follows from the finding that extraction quality limits the graph. A biomedical named-entity model, such as one based on PubMedBERT [@gu2021] or the models in scispaCy [@neumann2019], combined with normalisation to a standard vocabulary such as UMLS [@bodenreider2004], would replace the corpus-derived lexicon and reduce spurious entities. Criteria should be segmented with a method that handles wrapped lines, and negation and numeric constraints (such as age limits and laboratory thresholds) should be extracted reliably and used in the scoring, which the current scoring does not do for numbers.

**Held-out evaluation and learned weights.** The scoring weights were set by hand and only the fusion and conflict weights were tuned, by cross-validation. With a held-out set, such as the topics of a later TREC Clinical Trials year, the scoring and fusion weights could be learned with a learning-to-rank method and tested on unseen topics. A score-based fusion, such as the convex combination of normalised scores that Bruch et al. found to outperform RRF [@bruch2023], is a natural alternative to test, and would remove the sensitivity to rank-fusion weights seen in Section 4.6.

**Criterion-level reasoning on the top results.** The graph could shortlist trials, with a stronger language model judging each criterion for the shortlist, as in recent work on language-model trial matching [@jin2024]. This limits the cost of an expensive model to a few trials and uses the graph where it is strongest, as a structured filter on eligibility.

**Full collection and larger models.** The experiments should be repeated on the full collection of 375,580 trials, which needs more memory and compute, and with a larger generator and a language-model judge for faithfulness, so that answer-level conclusions are not limited by a 0.5-billion-parameter model.

**Clinical validation.** A clinician or second annotator should check a larger sample of extracted criteria and of retrieved trials, giving agreement figures and a view of whether the rankings would be useful in practice.

**Graph database and queries.** The graph is exported for Neo4j but was not loaded in the experiments. Loading it would allow typed multi-hop queries to be written and tested directly, and would be the basis for community summaries of the kind used in GraphRAG [@edge2024].
