# Reproducible information-retrieval evaluation

`benchmarks/ir_eval.py` evaluates the NOVARA lexical retriever against fixed corpus, query, and relevance-judgment files. It reports macro-averaged nDCG, MRR, and Recall at a selected cutoff, plus per-query results.

## TSV schemas

- Corpus: `doc_id<TAB>title<TAB>text`
- Queries: `query_id<TAB>query`
- Qrels: `query_id<TAB>doc_id<TAB>relevance`

Relevance is a non-negative integer; zero is non-relevant. Duplicate IDs and duplicate query/document judgments are rejected. Relevant qrels for documents absent from the corpus remain in the recall denominator.

## Run

```bash
python -m benchmarks.ir_eval \
  --corpus data/corpus.tsv \
  --queries data/queries.tsv \
  --qrels data/qrels.tsv \
  --dataset BEIR/scifact \
  --version <pinned-dataset-version-or-commit> \
  --split test \
  --k 10
```

The output records dataset identity, split, corpus/query/qrel counts, macro nDCG@k, MRR@k, Recall@k, and per-query rankings. Keep the source dataset, exact version, split, and any preprocessing steps alongside results. Do not tune against the final test split.

This harness is evaluation infrastructure, not evidence of retrieval quality. NOVARA must not claim relevance performance until it has been run on a named public dataset with pinned data and independently reviewed relevance judgments. Compare against declared baselines using the same corpus, queries, qrels, and cutoffs.
