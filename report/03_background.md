# 2. Background

This chapter sets out the problem of matching patients to clinical trials, the retrieval techniques compared in this project, what earlier work found, and the gap that the research questions address.

## 2.1 Clinical trial matching as a retrieval problem

A clinical trial is registered with a free-text description and a set of eligibility criteria: a list of inclusion and exclusion statements that a patient must satisfy, such as age ranges, diagnoses, prior treatments, laboratory thresholds and genetic markers. The public registry ClinicalTrials.gov holds several hundred thousand such records. Finding the trials that a given patient could join is difficult for three reasons. The criteria are written as unstructured prose with abbreviations and negation; a patient may match a trial's condition but still be excluded by a single criterion; and the number of trials is too large for manual review [@yuan2019; @jin2024].

Information retrieval research treats this as a ranking task: given a patient description, order the trials so that eligible ones appear first. Koopman and Zuccon built an early test collection for matching patient records to trials [@koopman2016]. The Text REtrieval Conference (TREC) later ran clinical trial tasks in its Precision Medicine track (2017 to 2019) and, in 2021, a dedicated Clinical Trials track, which was the first edition of that track [@rybinski2021]. The 2021 collection is a snapshot of ClinicalTrials.gov from 27 April 2021 with 75 synthetic patient topics written as short admission-note descriptions of five to ten sentences [@trec2021; @biester2021]. Assessors judged a pool of trials for each topic on a three-point scale: eligible, excluded (the patient has the condition but fails a criterion), and not relevant. The graded scale matters because a system that returns trials for the right disease but ignores exclusion criteria should score lower than one that respects them. Official judgements let systems be compared on equal terms, so this project uses them instead of its own labels.

## 2.2 Approaches used at TREC 2021

Three participant reports from the 2021 track are directly relevant because they used the same topics and judgements. Kusa and Ghafourian started from BM25 and studied post-processing with patient metadata and a custom re-ranking formula built on eligibility criteria; they found that the metadata post-processing improved over the baseline but that the criteria-based re-ranking lowered the average results [@kusa2021]. Biester et al. retrieved two thousand candidates with BM25 and semantic similarity models and re-ranked them with BERT-based neural models; their BM25-based ranker outperformed their neural models, which they attributed to a lack of high-quality training data [@biester2021]. Rybinski et al. explored BERT re-ranking and query re-weighting, and their best method was BERT re-ranking trained on scientific literature [@rybinski2021]. Re-ranking with BERT follows the passage re-ranking approach of Nogueira and Cho [@nogueira2019].

Two lessons follow. A well-configured BM25 system is hard to beat without suitable training data, which fits the finding that BM25 is a robust zero-shot baseline across many retrieval tasks [@thakur2021]. And eligibility criteria are not automatically a beneficial re-ranking signal, the question that graph-based eligibility scoring raises in a different form.

## 2.3 Lexical and dense retrieval

**Lexical retrieval** scores documents by the terms they share with the query. The BM25 function, which weights terms by their rarity across the collection and normalises for document length, has remained a strong baseline for decades [@robertson2009]. It is fast, needs no training and matches exact terms such as gene and drug names, but suffers vocabulary mismatch: "heart attack" will not match "myocardial infarction".

**Dense retrieval** encodes queries and documents as vectors with a neural network and ranks by vector similarity. Karpukhin et al. showed that learned dense representations can outperform BM25 on open-domain question answering [@karpukhin2020]. Sentence-level encoders such as Sentence-BERT make this practical by producing embeddings that can be compared directly [@reimers2019], and compact distilled models such as MiniLM reduce the cost of doing so [@wang2020]. Dense models capture paraphrase and synonymy, but they compress a passage into one vector and so can blur precise details such as a specific mutation or a numeric threshold. Because trials are long and the encoder has a limited input size, long documents must be split into chunks and the chunk scores combined.

**Fusion.** Lexical and dense rankings are complementary and are often combined. Reciprocal Rank Fusion (RRF) merges ranked lists using only each document's rank in each list, which avoids calibrating scores from different systems [@cormack2009]. Bruch et al. compared RRF with a convex combination of normalised scores and found RRF to be sensitive to its parameters and the convex combination to outperform it while needing only a small number of examples to tune [@bruch2023]. RRF is used in this project because it needs no score calibration, but the sensitivity of fusion to its weights is examined directly (Chapter 4).

## 2.4 Retrieval-augmented generation

Retrieval-augmented generation (RAG) supplies a language model with retrieved passages so that its answer is grounded in source documents and not only in what the model memorised [@lewis2020]. In medicine this is attractive because it can reduce unsupported statements and allows answers to cite their sources. Xiong et al. introduced a benchmark for medical RAG and found that the choice of retriever and corpus strongly affects answer quality [@xiong2024]. A RAG system is therefore only as good as its retrieval stage, which is why this project evaluates retrieval directly before examining generated answers.

Evaluating RAG answers is itself an open problem. The RAGAS framework proposed reference-free measures such as faithfulness (whether claims are supported by the retrieved context) and context relevance, usually scored by a language model acting as judge [@es2023]. These ideas guide the answer-level evaluation here, with the judge replaced by local, cheaper checks.

## 2.5 Graph-based retrieval

A knowledge graph represents entities (conditions, drugs, genes, criteria) as nodes and relationships as edges, so that a query can follow explicit connections instead of comparing whole documents. Surveys of graph-based RAG describe a common workflow of graph-based indexing, graph-guided retrieval and graph-enhanced generation [@peng2024], and a wider roadmap describes how knowledge graphs and language models can be combined in several ways [@pan2023].

Several systems apply the idea. GraphRAG builds an entity graph from a corpus, clusters it into communities and summarises each community to answer broad, corpus-level questions [@edge2024]. HippoRAG uses a graph together with personalised PageRank to connect facts spread across documents [@gutierrez2024]. In the medical domain, MedRAG uses a knowledge graph to elicit diagnostic reasoning and retrieve relevant evidence for a healthcare assistant [@zhao2025]. These works report gains on multi-hop or global questions, but they are mostly evaluated on question answering rather than on ranking trials against official relevance judgements, and they usually assume a graph that has already been built.

## 2.6 Entity extraction for the graph

Building the graph is the hard part. Healthcare knowledge graph construction depends on entity extraction, normalisation to a vocabulary and relation extraction, and the quality of each step limits the final graph [@abusalih2023]. Standard vocabularies such as the Unified Medical Language System (UMLS) integrate many biomedical terminologies and are the usual target for normalisation [@bodenreider2004]. Biomedical named entity recognition has moved from rule-based methods to deep neural models [@song2021], pretrained models such as PubMedBERT improve accuracy on biomedical text [@gu2021], and toolkits such as scispaCy package biomedical entity recognition [@neumann2019]. Such models need training data, compute and often licensed vocabularies. Where these are unavailable, a rule-based extractor with a lexicon and NegEx-style negation detection [@chapman2001] is a feasible alternative, at the cost of lower precision and recall; the consequences for retrieval are part of what this project measures.

## 2.7 Structured and language-model approaches to trial matching

Work specific to trial matching shows both the promise and the difficulty of structured approaches. Criteria2Query converts free-text eligibility criteria into structured queries over clinical databases, showing that criteria can be parsed into entities, negation and numeric constraints [@yuan2019]. More recently, Jin et al. developed TrialGPT, which uses large language models to retrieve candidate trials, predict criterion-level eligibility with explanations and rank trials, and reported that its criterion-level judgements agreed closely with expert annotations [@jin2024]. These results show that criterion-level reasoning is valuable, but they depend on large proprietary models that are costly to run over a whole collection and are not available under the constraints of this project.

## 2.8 Evaluation methods

Retrieval results should be reported with measures that respect graded relevance and with statistical tests. Normalised discounted cumulative gain at rank 10 (nDCG@10) rewards placing the most relevant documents highest and uses the graded judgements directly [@jarvelin2002]; precision at 10 and recall at 100 describe the top of the ranking and the depth of coverage. Because the same 75 topics are scored under every system, per-topic scores are paired, so a paired test is appropriate. The Wilcoxon signed-rank test makes no assumption of normality [@wilcoxon1945], but Smucker et al. compared significance tests for retrieval evaluation and recommended randomisation, bootstrap or t-tests over the Wilcoxon and sign tests [@smucker2007]. This project therefore reports a paired randomisation test and a paired t-test alongside the Wilcoxon test. When several systems are compared, the false discovery rate should be controlled, for example with the Benjamini–Hochberg procedure [@benjamini1995]. A significant difference can still be too small to matter, so an effect size is reported with the p-value; Cliff's delta is an ordinal effect size suited to per-topic scores [@cliff1993].

## 2.9 Summary of related work, gap and research questions

| Work | Task and data | Method | Finding relevant here |
|---|---|---|---|
| Koopman and Zuccon [@koopman2016] | Patient-to-trial matching | Test collection | A resource for evaluating trial retrieval |
| Kusa and Ghafourian [@kusa2021] | TREC CT 2021 | BM25, metadata post-processing, criteria re-ranking | Metadata helped; criteria re-ranking lowered the average |
| Biester et al. [@biester2021] | TREC CT 2021 | BM25 and semantic candidates, BERT re-ranking | BM25 ranker beat neural models without good training data |
| Rybinski et al. [@rybinski2021] | TREC CT 2021 | BERT re-ranking, query re-weighting | Best: BERT trained on scientific literature |
| Yuan et al. [@yuan2019] | Criteria parsing | Criteria to structured queries | Criteria can be parsed into entities and constraints |
| Jin et al. [@jin2024] | Trial matching | Language-model criterion reasoning | Agrees closely with expert criterion judgements; needs large models |
| Edge et al.; Gutiérrez et al.; Zhao et al. [@edge2024; @gutierrez2024; @zhao2025] | Question answering, diagnosis support | Graph-based RAG | Gains on multi-hop or global questions; not trial ranking |
| Bruch et al. [@bruch2023] | Hybrid retrieval | Fusion analysis | RRF sensitive to parameters |

*Table 2.1: Summary of related work and what it implies for this project.*

The literature suggests that graph structure could help match criteria precisely, and that eligibility criteria are an under-used signal, but it leaves three points open for trial matching. First, graph-based retrieval is rarely compared against strong lexical and dense baselines on an official trial-matching benchmark with graded judgements. Second, the effect of imperfect, low-cost entity extraction on a graph's usefulness is seldom measured directly. Third, many reported systems depend on paid models, which limits reproducibility for a student project or a small clinical team.

This project therefore asks:

- **RQ1.** Does adding graph-based retrieval to dense retrieval improve ranking of trials on TREC Clinical Trials 2021, compared with dense retrieval alone?
- **RQ2.** Does adding the graph to a combined lexical and dense retriever improve it further?
- **RQ3.** How much of the graph's performance is explained by extraction quality, by individual scoring components and by the fusion weight?
- **RQ4.** Do the retrieval differences carry through to answers generated under a fixed context budget?

The hypothesis stated before the experiments, that hybrid graph and dense retrieval would outperform dense retrieval alone, corresponds to RQ1. The following chapters describe the design used to test it and report the results, including where the hypothesis was not supported.
