# 1. Introduction

## 1.1 Background and motivation

Clinical trials are how new treatments are tested, but few trials attract enough patients and few patients know that they may be eligible. Only people who meet a trial's eligibility criteria can be enrolled, and those criteria are free text that can run to dozens of statements about age, diagnosis, previous therapy, laboratory values and genetic markers. A clinician looking for trials for one patient must search a registry of hundreds of thousands of records, read each candidate and compare it with the patient's history. Automated trial matching tries to ease this slow work.

Search systems for this task have moved from keywords to neural methods that match meaning, and more recently to retrieval-augmented generation (RAG), where a language model writes an answer from retrieved documents. This dissertation implements both stages: every retrieval system feeds the same local language model, but most of the analysis is at the retrieval stage, where the systems differ. A different idea from recent graph-based RAG is to turn text into a knowledge graph of entities and relations and to retrieve by following explicit connections. This suits trials, because eligibility criteria are statements about conditions, drugs, genes and treatment history that a graph can represent, link to trials and use in rules such as "this exclusion criterion matches the patient".

Existing evidence for graph-based retrieval comes mostly from question answering and assumes that a good graph is already available. For clinical trials, the graph has to be built from untidy eligibility text, and errors made during extraction pass into the ranking. It is therefore unclear how much a graph adds to a strong keyword-plus-neural baseline, how its benefit depends on extraction quality and on how it is combined with other rankings, and whether any benefit carries through to generated answers. Studies that depend on large proprietary models are also hard for a student or a small clinical team to reproduce.

## 1.2 Aim, objectives and hypothesis

**Aim:** To test, under controlled conditions and with an official benchmark, if the addition of graph-based retrieval to vector (dense) retrieval is a benefit for clinical trial matching and to explain the benefit.

**Hypothesis (stated before the experiments)**. Eligible trials are ranked higher with a hybrid of dense and graph-based retrieval than with dense retrieval alone**.**

**Objectives.**

1. Create a reproducible evaluation set from the TREC Clinical Trials 2021 topics, trials and official relevance judgements.

2. Use keyword (BM25), dense and fused baselines.

3. Build a rule-based extractor and a typed knowledge graph, with eligibility-aware, schema-constrained retrieval and scoring.

4. Integrate the graph with the baselines in hybrid systems and compare all the systems using the appropriate statistical tests and graded metrics.

5. Explain the results through an extraction validation, a component ablation, a fusion-weight sensitivity study and a cross-validated held-out check.

6. Explore the effect of retrieval differences on answers produced in the same context under a fixed context budget, given a local language model**.**

The four research questions set out in Section 2.9 are used throughout: RQ1 (does graph plus dense beat dense?), RQ2 (does the graph add to BM25 plus dense?), RQ3 (what explains the graph's behaviour?) and RQ4 (do retrieval differences carry through to answers?).

## 1.3 Scope and constraints

This project is an information-retrieval evaluation, not a clinical decision-support tool. Four constraints affect how the results should be read. None of the 75 official topics describes a patient with non-small cell lung cancer, the disease named in the original proposal, so all topics are used and the seven cancer topics are reported separately (Section 3.1). The corpus is a subset of the collection (26,162 judged trials plus 20,000 random trials), so scores are meaningful only between the systems here and cannot be compared with published TREC results. No paid services were used, so embeddings come from a small open model, extraction is rule-based and the language model has 0.5 billion parameters. The graph is held in memory for the experiments, and an equivalent export for Neo4j is provided.

## 1.4 Contributions

1. Six retrieval systems are compared, all on the 75 official topics, with graded relevance, paired tests, effect sizes and multiple-testing correction, whose main conclusions are checked by two additional significance tests.

2. An extractor (rule-based), a typed knowledge graph, an eligibility-aware scorer, and an export to Neo4j, all of which are reproducible and have been tested without paid services.

3. An explanation of the graph's behaviour: it is weak on its own, and the reasons lie in extraction quality, in the scoring and in how the graph is fused with other rankings.

4. A qualified result: The pre-stated hypothesis was not supported; hybrid using the graph in addition to BM25 plus dense shows that a significant but minimal improvement is gained.

5. An answer-level evaluation of four systems with identical prompts and budgets, using local measures.

## 1.5 Structure of the dissertation

Chapter 2 reviews trial matching, retrieval methods, graph-based RAG and evaluation practice, and states the research questions. Chapter 3 describes the data, systems and evaluation design, including development decisions. Chapter 4 reports the results and Chapter 5 describes the outputs and the artefact. Chapter 6 answers the research questions and discusses threats to validity. Chapter 7 reviews project management and reflects on the work, Chapter 8 proposes further work and Chapter 9 concludes. The brief permits the use of AI, and the declaration at the front of the dissertation states how it was used.
