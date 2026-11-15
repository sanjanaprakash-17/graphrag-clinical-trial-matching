# 3. Work undertaken

This chapter describes what was built and how it was evaluated. The aim was a controlled comparison: every system sees the same trials, the same patient topics and the same ranking depth, so differences in the results can be attributed to the retrieval method. All settings are held in one configuration file with a fixed random seed (42).

![Figure 3.1: Overview of the experimental pipeline. Patient topics and 46,162 trials feed three retrievers (BM25, dense, graph); their rankings are fused with Reciprocal Rank Fusion; the final ranking is scored with the official judgements and its top trials are used as context for answer generation.](figures/fig_pipeline.png)

## 3.1 Scope and changes from the proposal

The proposal planned to evaluate on about fourteen non-small cell lung cancer (NSCLC) topics with an OpenAI embedding model and GPT-4o-mini. A keyword search of all 75 official topics found none describing an NSCLC patient, so all 75 are used and the seven cancer topics (numbers 1, 11, 15, 17, 25, 31 and 61, found by keyword search) are reported separately. No paid services were available, so free local models are used. Table 3.1 lists all deviations.

| Proposal | What was done | Reason |
|---|---|---|
| About 14 NSCLC topics | All 75 topics; 7 oncology topics reported separately | No official topic is an NSCLC case |
| Full collection | 26,162 judged plus 20,000 random trials | 4 GB laptop GPU |
| OpenAI embeddings and GPT-4o-mini | all-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct | No paid APIs |
| Biomedical NER and UMLS [@bodenreider2004] | Rule-based extractor, corpus-derived lexicon | No licence or training data |
| Hybrid score, alpha = 0.5 | Weighted RRF | Scores not comparable |
| RAGAS with an LLM judge | Local RAGAS-style metrics | 0.5B model cannot judge |
| Neo4j database | In-memory graph plus Neo4j export | No server installed |

*Table 3.1: Deviations from the proposal.*

## 3.2 Data and corpus construction

Topics and official relevance judgements (qrels) came from the TREC Clinical Trials 2021 track page, and trial records from the five archive files of the 27 April 2021 ClinicalTrials.gov snapshot (375,580 trials). Each record was parsed into identifier, title, summary, conditions, interventions, sex, age limits and eligibility text, keeping line breaks because the extractor needs them to find criteria.

Indexing 375,580 trials with chunked embeddings was not feasible on the available hardware (Windows laptop, NVIDIA GTX 1650, 4 GB). The corpus is therefore every trial with at least one judgement for any topic (26,162 trials) plus 20,000 trials drawn at random with the fixed seed: 46,162 trials. This makes retrieval easier than in the full track, because the judged pool contains trials already retrieved by participating systems, so absolute scores should be compared only between the systems here (see Chapter 6).

## 3.3 Baseline retrievers

Each trial is converted to one text of its title, summary, conditions, interventions and criteria, and the query is the full topic description.

**BM25.** An Okapi BM25 inverted index was implemented directly with the standard parameters k1 = 1.2 and b = 0.75 [@robertson2009].

**Dense retrieval.** Trial texts are split into chunks of 200 words with 40 words of overlap and encoded with the all-MiniLM-L6-v2 sentence encoder [@reimers2019; @wang2020]. A trial's score is the highest cosine similarity among its chunks. Chunk embeddings are cached so experiments can be repeated without re-encoding.

**BM25 + dense.** The two ranked lists are merged with Reciprocal Rank Fusion, in which each trial scores the sum of 1/(k + rank) over the lists with k = 60 [@cormack2009].

## 3.4 Information extraction

Because UMLS licences and trained biomedical NER models were not available, a rule-based extractor was built (`extract.py`).

**Lexicon.** Condition and intervention names come from the structured fields of the 46,162 trials, normalised (lower case, plural stripping, a small abbreviation table) and counted by document frequency. A term is accepted only if its inverse document frequency is at least 3.3, and a short stoplist removes generic terms such as "patient". Entities are found by longest-match lookup of up to five words. Regular expressions add genes (for example EGFR, KRAS), variants (for example T790M, V600E), histologies and therapy lines (for example "first-line").

**Criteria.** Eligibility text is split at the "Inclusion Criteria" and "Exclusion Criteria" headings and then into lines, each marked inclusion, exclusion or unknown. Each criterion is parsed for entities, numeric comparisons with units and time windows. Negation uses a NegEx-style trigger-word window [@chapman2001]. Criteria of unknown polarity are flagged as uncertain.

**Patients.** The same lexicon and patterns give each topic a profile of age, sex, conditions (separating negated ones), drugs, genes, variants, histology and therapy; anything undetermined stays "unknown".

## 3.5 Knowledge graph and graph retrieval

**Schema.** Node types are Condition, Drug, Gene, Variant, Histology, TherapyLine, ClinicalTrial and EligibilityCriterion. A trial links to its conditions and interventions and to its criteria, and each criterion links to the entities it mentions. The graph covers 46,162 trials with 1,101,898 criteria and 69,096 distinct entity nodes (22,840 conditions, 46,077 drugs or interventions, 113 variants, 27 therapy lines, 25 genes and 14 histologies). The Neo4j export has 1,217,106 nodes and 3,117,949 relationships; the 50 trials with no extracted conditions, interventions or criteria have no edges, leaving 46,112 trial nodes. The experiments use an equivalent in-memory structure with adjacency indexes, which is much faster for repeated scoring.

**Candidate generation.** Retrieval is limited to two hops from the patient's entities. A trial is a one-hop candidate if one of its conditions or interventions matches the patient, and a two-hop candidate if one of its criteria mentions a patient entity. Condition matching is soft: names are reduced to canonical tokens with a small synonym table (for example "carcinoma" and "neoplasm" map to "cancer"), so "breast cancer" reaches trials registered as "mammary carcinoma".

**Scoring.** A candidate's score combines: a condition match weighted by the rarity of the condition; a smaller drug match; a reward for matching inclusion criteria (capped at three); a penalty for each exclusion criterion that matches the patient; a capped penalty for inclusion criteria whose entities the profile lacks; a penalty when age or sex falls outside the trial's limits; and a tiny tie-breaker preferring one-hop paths. The weights are 2.0 (condition), 0.5 (drug), 1.0 (match), 1.0 (conflict), 0.5 (missing, cap 6) and 3.0 (age or sex mismatch). They were set from the structure of the task, not searched. Two changes were made to the proposal's formula: the missing-attribute penalty sits inside the criterion sum and is capped, and the match reward is capped, because otherwise trials with long criteria lists dominate.

## 3.6 Hybrid systems

Two hybrids fuse the graph ranking with the baselines using the same RRF. `hybrid_graphrag` is the proposal's system: dense plus graph, with equal weights of 0.5. `hybrid_bm25_dense_graph` fuses BM25, dense and graph rankings with equal weights; it was added after the baseline results, to test whether the graph adds value to a stronger baseline (RQ2), and is labelled as additional because it was not in the proposal.

## 3.7 Answer generation

To test whether retrieval differences carry through to answers (RQ4), four systems (dense, BM25 + dense, `hybrid_graphrag` and `hybrid_bm25_dense_graph`) each answered all 75 topics, giving 300 answers. Top-ranked trials are written into a context as short snippets (title, conditions, sex and age range, a 60-word summary and the first 90 words of the criteria) until a budget of 4,000 tokens, less a reserve for the answer, is reached. The same prompt asks the model to choose up to three trials the patient is likely eligible for, to cite each by identifier and to use only the supplied records. The generator is Qwen2.5-0.5B-Instruct with greedy decoding and at most 160 new tokens [@qwen2024]. A 1.5-billion-parameter model took about 55 seconds per answer in a speed test against about 14 seconds for the smaller one, so the smaller was used. Prompt, snippets, budget and decoding are identical across systems, so differences arise only from which trials were retrieved.

## 3.8 Evaluation protocol

**Retrieval metrics.** The primary metric is nDCG@10 with graded relevance (2 eligible, 1 excluded, 0 not relevant) [@jarvelin2002]. Also reported are precision at 10 under a strict definition (grade 2 only) and a relaxed one (grades 1 and 2), precision at 5 and recall at 100, all scored with the official qrels over the 75 topics.

**Statistics.** For each pair of systems, per-topic nDCG@10 values are compared with a paired Wilcoxon signed-rank test [@wilcoxon1945], Benjamini–Hochberg correction across comparisons [@benjamini1995] and Cliff's delta as effect size [@cliff1993]. Bootstrap 95% confidence intervals for the mean difference are computed over topics. The comparisons (each graph system against the vector-only and lexical baselines) were specified before the results were seen. Because Smucker et al. recommend randomisation and t-tests over the Wilcoxon test [@smucker2007], they are repeated with a paired randomisation test (100,000 sign flips, seed 42) and a paired t-test. The seven-topic oncology subset is descriptive.

**Answer metrics.** Answers are scored with local measures inspired by RAGAS [@es2023]. Context recall and precision use the qrels (the share of judged-eligible trials that appear in the context, and the share of context trials judged eligible). Answer precision is the share of cited trials judged eligible (the relaxed version also counts excluded ones). Citation validity checks that every cited identifier occurs in the context. Faithfulness is the share of the answer's claims whose reason is entailed by the cited trial's snippet, judged by a small natural-language-inference model based on DeBERTaV3 [@he2021], with a claim citing a trial outside the context counted as unsupported. These replace an LLM judge, which a 0.5B model cannot perform reliably.

## 3.9 Analyses that explain the results

**Extraction validation.** A random sample of 60 extracted criteria (fixed seed, drawn from all criteria) was annotated by reading each criterion and the extractor's output, recording whether it was segmented correctly, how many extracted entities were correct, spurious or missed, and whether numeric comparisons and time windows were captured. The annotation was done by [name the annotator and state whether a second person checked it] and was not checked by a clinician.

**Ablation.** Seven variants switch off one component by setting its weight to zero (demographic penalty, exclusion conflicts, missing-attribute penalty, inclusion matches, drug matching, condition matching) or keep only condition matching. Each is scored as graph-only and as the three-way hybrid. This is analysis, not tuning.

**Extractor v2.** A corrected extractor addresses the three most common validation errors: generic words extracted as entities, criteria broken into fragments by hard line wraps, and negated inclusion statements such as "No prior treatment with X". The graph systems were re-run with the same weights. The original extractor (v1) remains the basis of the headline results.

**Fusion sensitivity and cross-validation.** The graph's fusion weight was varied over a fixed grid, descriptively, on all topics. To give a held-out check, topics were split into five folds (seed 42). On the training folds the fusion weight and the exclusion-conflict weight were chosen from a small fixed grid (12 settings for dense plus graph, 10 for the three-way hybrid) by mean nDCG@10, and the chosen setting was applied to the held-out fold. Pooled held-out scores are compared with the default settings and with the text-only baselines.

## 3.10 Development process and decisions

The work followed the order data, baselines, graph, hybrids, statistics, answers, analysis, with 30 unit tests for metrics, statistics, retrieval, extraction and graph scoring.

The first complete graph-only run scored an nDCG@10 of 0.073, much lower than expected. Inspection showed that condition names were matched only exactly, so "mammary carcinoma" and "breast cancer" did not match, and that long criteria lists dominated the score. Synonym-aware soft matching and the match cap were added in response, raising the score to 0.160. These changes were made while looking at the same 75 topics that are reported, so the graph scores are not those of a system frozen before testing, and the cross-validation in Section 3.9 was added to give a held-out check on the remaining free settings. After this revision the default weights were frozen.

After the answers had been generated, the graph ranker's tie-breaking was found to depend on Python's string-hash order, so repeated runs differed slightly. Ties are now broken by trial identifier and all graph results were recomputed; the largest change in nDCG@10 was 0.001 (0.005 in any measure). The answers were generated from the earlier run files, which are kept in `results/runs_at_answer_generation`.

Library versions were pinned (transformers 4.46.3, because the newest release failed with the installed PyTorch) and TensorFlow was disabled because it conflicted with Keras.
