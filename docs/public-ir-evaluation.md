# Public information-retrieval evaluation

NOVARA BM25 is evaluated against the BEIR SciFact test split with `python -m benchmarks.beir_scifact`. The default runner downloads the corpus, queries and qrels from immutable Hugging Face revisions and verifies SHA-256 checksums before parsing. It reports nDCG@10, MRR@10 and Recall@100, records dataset counts and source revisions in JSON, and CI uploads the result artifact.

## Pinned dataset inputs

- Corpus and queries: `BeIR/scifact`, revision `dfb5d0e7aa6f2ace386740fdf81d6908a454a636`.
- Corpus SHA-256: `2f4a2a264485e5b5b95ae9cd5534817447757423991a4767d6da811539c0853e`.
- Queries SHA-256: `c29574b9cb8fdf043df8494f689de15f4604ac4b585eb34bda9b6a389aa6c4d3`.
- Test qrels: `BeIR/scifact-qrels`, revision `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029`.
- Qrels SHA-256: `0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c`.

The original BEIR ZIP remains supported through `--archive` and is checked against MD5 `5f7d1de60b170fc8027bb7898e2efca1`. The default CI path uses the pinned file mirror because the original archive host has intermittent availability. The dataset is distributed under CC BY-SA 4.0.

Do not tune BM25 parameters on the test split; freeze parameters before test evaluation. SciFact is a scientific fact-verification retrieval benchmark, not a proxy for general web search or causal reasoning.

## Measured baseline (2026-12-20)

The pinned mirror completed successfully in GitHub Actions on Python 3.13:

| Metric | Result |
|---|---:|
| nDCG@10 | 0.661676 |
| MRR@10 | 0.627618 |
| Recall@100 | 0.885889 |
| Corpus documents | 5,183 |
| Queries loaded | 1,109 |
| Queries evaluated | 300 |
| Qrels | 339 |

The generated bundle MD5 for this run was `490a5b777e0511e7a75cb11bc15caf2a`; individual source files are pinned by immutable revisions and SHA-256. These are a reproducible BM25 baseline, not evidence that NOVARA outperforms other retrievers. A comparison against an independently implemented baseline on the same split and protocol is still required.

Dataset source: https://huggingface.co/datasets/BeIR/scifact and https://huggingface.co/datasets/BeIR/scifact-qrels. Citation: Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS Datasets and Benchmarks 2021.
