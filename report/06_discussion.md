# 6. Discussion

## 6.1 Answering the research questions

**RQ1: does graph plus dense retrieval beat dense retrieval?** Not with the pre-specified design. Dense plus graph with equal fusion weights scored {{ndcg_dg}} against {{ndcg_dense}} for dense retrieval, a difference that is not significant, and it is significantly worse than BM25 plus dense. The sensitivity study and cross-validation add nuance: with a smaller graph weight (0.3 to 0.4), dense plus graph rises above dense alone on the whole topic set ({{sdg_40}} at 0.4), and its cross-validated held-out score is {{cv_dg_tuned}}. The margin over dense alone ({{cv_dg_diff}}) is not significant, so the hypothesis is not supported, but a small benefit at a lower fusion weight cannot be excluded. At equal weights the graph, scoring {{ndcg_graph}} alone and zero on {{zero_graph}} of 75 topics, is too poor to be given equal influence over a good dense ranking.

**RQ2: does the graph add to BM25 plus dense?** Slightly. The three-way hybrid improved nDCG@10 by {{d_tw_rrf}} over BM25 plus dense (adjusted p = {{padj_tw_rrf}}; {{robr_tw_rrf}} with a randomisation test) and strict precision at 10 by {{p10d_tw_rrf}}, and gave a higher proportion of eligible trials in the answer context. The effect size is negligible (Cliff's delta {{cd_tw_rrf}}) and the gain came from a modest majority of topics ({{w_tw_rrf}} better, {{l_tw_rrf}} worse, {{t_tw_rrf}} tied).

**RQ3: what explains the behaviour of the graph?** Four things. Extraction quality: precision is about {{ent_p}}, patient profiles contain a median of {{median_conds}} "conditions" including findings such as "heart rate", and about a third of sampled criteria are broken into fragments. Scoring: the eligibility-aware terms (age and sex filter, inclusion matches, missing-attribute penalty) help, but the exclusion-conflict term does not, because with noisy entities a conflict is often a false alarm. Coverage: when the main disease is not recognised, or no gene or variant is present, the graph has little to work with. Fusion: performance collapses when the graph is weighted as heavily as the other rankings combined. The corrected extractor did not change the results, so fixing the three most frequent error types is not enough; the remaining gap is a limit of rule-based extraction from this kind of text.

**RQ4: do retrieval differences carry through to answers?** Only weakly. The three-way hybrid gave the highest context precision and strict answer precision, and its context precision was significantly higher in unadjusted tests, but answer precision and faithfulness did not differ significantly. A 0.5-billion-parameter generator, a context of about {{mean_ctx}} trials and an answer naming about two trials leave little room for retrieval quality to show.

## 6.2 Interpretation

A graph built with low-cost extraction is a weak ranker by itself but a useful additional signal for a system that already has lexical and neural evidence. The gain arises because the graph supplies what the text systems lack: an explicit judgement about eligibility (age and sex limits, matching inclusion criteria), which matters because the benchmark rewards eligible trials above excluded ones. This fits the large gap between relaxed and strict precision for the text systems. The size of the gain is limited by how well the graph can make that judgement.

It also explains why the equal-weight hybrid failed while the three-way hybrid succeeded. With two rankings and equal weights, a poor ranking can drag down a good one, because rank fusion cannot tell that one input is less reliable. With three rankings, the two text rankings together outweigh the graph, so they can overrule it where it is wrong while it still adds evidence where it is right. The sensitivity study is consistent with this and with the finding that rank fusion is sensitive to its parameters [@bruch2023], but the pattern is an observation from a coarse grid and not a tested mechanism.

## 6.3 Relationship to the literature

The findings agree with the warning that the quality of a healthcare graph is limited by extraction and normalisation [@abusalih2023]; with the TREC 2021 reports that a well-configured BM25 system is hard to beat without suitable training data [@biester2021] and that criteria-based re-ranking is not automatically beneficial [@kusa2021] (here a criteria-based graph score also hurt at equal weight and helped slightly as a minority signal); and with the trial-matching literature that criterion-level reasoning is valuable but hard to automate without strong language models [@yuan2019; @jin2024]. The work does not reproduce the gains reported for graph-based RAG on multi-hop question answering [@gutierrez2024; @edge2024]; this is not a contradiction, because those systems address a different task with language-model extraction on different data. Medical RAG results show that retrieval quality matters for answers [@xiong2024]; the weak link here more likely reflects the small generator than a general property of the approach.

## 6.4 Threats to validity

**Internal.** (i) The graph formula was revised once after the first results (Section 3.10) and the track has no separate held-out topic set, so the headline graph scores are not those of a system frozen before testing; the cross-validation covers the fusion and conflict weights but not the earlier revision. (ii) The ablation and extractor comparison are descriptive. (iii) Answer-level and cross-validation tests are unadjusted for multiple comparisons. (iv) The sensitivity grid was examined on all 75 topics, so the best weights it suggests are optimistic. (v) A tie-breaking flaw was found late and fixed (Section 3.10).

**External.** The corpus is a 46,162-trial subset, so absolute scores are inflated; the 75 topics are synthetic and only seven describe cancer; conclusions apply to this benchmark, to rule-based extraction and to this scoring design.

**Construct.** Trials without a judgement for a topic count as not relevant, although some may be eligible; these are the random distractors and trials judged only for other topics, and there is no reason to expect them to favour one system, although this was not tested. The answer-level measures are local approximations of RAGAS-style measures and use a small entailment model, so faithfulness is not comparable with published values.

**Statistical.** Seventy-five topics give limited power, which is why several effects are called negligible even at adjusted p < 0.05. The main comparisons were fixed in advance, corrected for multiplicity and checked with two further tests; the ablation, sensitivity and answer-level comparisons were exploratory.

**Annotation.** The extraction validation covers 60 criteria from a single annotator, without a second rater or clinician, so its estimates are imprecise and could contain systematic errors.

## 6.5 Practical implications

The results do not justify replacing text retrieval with a graph, nor ignoring graphs. A team building a trial-matching tool should start with hybrid lexical and neural retrieval, add structured eligibility signals as a minority component, and invest in extraction quality before expecting those signals to carry weight. The system built here is a research prototype and is not suitable for clinical use.
