# 1. Introduction

## 1.1 Background and motivation

Clinical trials are how new treatments are tested, yet many trials struggle to recruit enough participants and many patients never learn that a suitable trial exists. A trial can only enrol people who satisfy its eligibility criteria, which are written as free text and can run to dozens of statements about age, diagnosis, previous treatment, laboratory values and genetic markers. A clinician who wants to find trials for one patient must search a registry holding hundreds of thousands of records, read each candidate and judge it against the patient's history. Automated trial matching tries to ease this slow work.

Search systems for this task have moved from keyword matching to neural methods that compare meaning, and more recently to retrieval-augmented generation (RAG), in which a language model writes an answer from retrieved documents. This dissertation implements both stages: every retrieval system feeds the same local language model, but most of the analysis is at the retrieval stage, where the systems differ. Both kinds of system treat a trial as a block of text. A different idea, popular in recent work on graph-based RAG, is to turn text into a knowledge graph of entities and relations and to retrieve by following explicit connections. For trial matching the appeal is clear: eligibility criteria are statements about conditions, drugs, genes and treatment history, and a graph can represent them, link them to trials and apply rules such as "this exclusion criterion matches the patient".

Existing evidence for graph-based retrieval comes mostly from question answering and assumes that a good graph is already available. For clinical trials the graph has to be built from messy eligibility text, and extraction errors pass into the ranking. It is not clear how much a graph adds to a good keyword-plus-neural baseline, how its benefit depends on extraction quality and on how it is combined with other rankings, and whether any benefit survives into generated answers. Studies using large proprietary models are also hard to reproduce for a student or small clinical group.

## 1.2 Aim, objectives and hypothesis

**Aim.** To evaluate, under controlled conditions and on an official benchmark, whether adding graph-based retrieval to vector (dense) retrieval improves clinical trial matching, and to explain the result.

**Hypothesis (stated before the experiments).** A hybrid of dense and graph-based retrieval ranks eligible trials higher than dense retrieval alone.

**Objectives.**

1. Build a reproducible evaluation set from the TREC Clinical Trials 2021 topics, trials and official relevance judgements.
2. Implement keyword (BM25), dense and fused baselines.
3. Build a rule-based extractor and a typed knowledge graph with eligibility-aware, schema-constrained retrieval and scoring.
4. Combine the graph with the baselines in hybrid systems and compare all systems with graded metrics and appropriate statistical tests.
5. Explain the results through an extraction validation, a component ablation, a fusion-weight sensitivity study and a cross-validated held-out check.
6. Test whether retrieval differences carry through to answers generated under a fixed context budget with a local language model.

The four research questions derived in Section 2.9 are used throughout: RQ1 (does graph plus dense beat dense?), RQ2 (does the graph add to BM25 plus dense?), RQ3 (what explains the graph's behaviour?) and RQ4 (do retrieval differences carry through to answers?).

## 1.3 Scope and constraints

The project is an information-retrieval evaluation, not a clinical decision-support tool. Four constraints affect the results. None of the 75 official topics describes a patient with non-small cell lung cancer, the disease named in the original proposal, so all topics are used and the seven cancer topics are reported separately (Section 3.1). The corpus is a subset of the collection (26,162 judged trials plus 20,000 random trials), so absolute scores are meaningful only between the systems compared here. No paid services were used, so embeddings come from a small open model, extraction is rule-based and the generator has 0.5 billion parameters. The graph is held in memory for the experiments, and an equivalent export for Neo4j is provided.

## 1.4 Contributions

1. A controlled comparison of six retrieval systems on all 75 official topics, with graded relevance, paired tests, effect sizes and multiple-testing correction, whose main conclusions are checked with two further significance tests.
2. A reproducible, tested pipeline (rule-based extractor, typed knowledge graph, eligibility-aware scoring, Neo4j export) that runs without paid services.
3. An explanation of the graph's behaviour: it is weak alone, and the reasons lie in extraction quality, scoring and how it is fused.
4. A qualified result: the pre-stated hypothesis was not supported, while a hybrid that adds the graph to BM25 plus dense gives a significant but small improvement.
5. An answer-level evaluation of four systems with identical prompts and budgets, using local measures.

## 1.5 Structure of the dissertation

Chapter 2 reviews trial matching, retrieval methods, graph-based RAG and evaluation practice, and states the research questions. Chapter 3 describes the data, systems and evaluation design, including development decisions. Chapter 4 reports the results and Chapter 5 the outputs and artefact. Chapter 6 answers the research questions and discusses threats to validity. Chapter 7 reviews project management, Chapter 8 proposes further work and Chapter 9 concludes. The brief permits the use of AI, and the declaration at the front of the dissertation states how it was used.
