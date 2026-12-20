# Public information-retrieval evaluation\n\nNOVARA BM25 is evaluated against the official BEIR SciFact test split with python -m benchmarks.beir_scifact. The runner downloads the BEIR archive, verifies its published MD5 (5f7d1de60b170fc8027bb7898e2efca1), reads corpus, queries and test qrels without third-party runtime dependencies, and reports nDCG@10, MRR@10 and Recall@100. It records counts and the archive checksum in JSON. CI uploads the measured JSON artifact.\n\nThe checksum pins exact benchmark bytes although the upstream URL is not versioned. Do not tune BM25 parameters on the test split; freeze parameters before test evaluation. SciFact is a scientific fact-verification retrieval benchmark, not a proxy for general web search or causal reasoning.\n\nDataset and download instructions: https://github.com/beir-cellar/beir/wiki/Datasets-available. Citation: Thakur et al., BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models, NeurIPS Datasets and Benchmarks 2021.\n
## Measured baseline (2026-12-20)

The pinned official archive completed successfully in GitHub Actions on Python 3.13:

| Metric | Result |
|---|---:|
| nDCG@10 | 0.661676 |
| MRR@10 | 0.627618 |
| Recall@100 | 0.885889 |
| Corpus documents | 5,183 |
| Queries loaded | 1,109 |
| Queries evaluated | 300 |
| Qrels | 339 |

Archive MD5: 5f7d1de60b170fc8027bb7898e2efca1. These are a reproducible BM25 baseline, not evidence that NOVARA outperforms other retrievers. A comparison against an independently implemented baseline on the same split and protocol is still required.
