# NOVARA search evolution roadmap

## Scope

NOVARA is being extended in the existing repository with a search subsystem. The
target is a Hummingbird-inspired architecture based on publicly described search
capabilities: interpreting complete queries, handling natural-language and
conversational phrasing, decomposing compound requests, and using entity/context
signals. Google's proprietary implementation is not public; this project does not
claim to reproduce Google's source code or achieve parity with Google Search.

The existing adaptive decision engine remains a separate ranking component. Search
retrieval must remain deterministic and independently evaluable before any
outcome-driven adaptation is allowed to influence ranking.

## Architecture stages

1. **Lexical retrieval foundation (current PR):** NFC-normalized Unicode tokenization
   that preserves combining marks, in-memory inverted index, BM25 scoring, stable
   tie-breaking without a per-query full-corpus scan, and additive score explanations.
   No external runtime dependencies.
2. **Query understanding:** normalization, phrase/compound-query parsing, explicit
   query intent representation, and conservative decomposition. Preserve the
   original query and avoid destructive rewrites.
3. **Entity layer:** entity candidates, aliases, disambiguation, and relation
   extraction with confidence and provenance. Never silently treat uncertain
   entity matches as facts.
4. **Semantic retrieval:** add an embedding-backed retriever behind a narrow
   interface. Keep model/provider optional and benchmark lexical-only separately.
5. **Hybrid candidate fusion:** merge lexical and semantic candidates using a
   reproducible method such as reciprocal-rank fusion. Add ablations for each
   retrieval source and each query-understanding feature.
6. **NOVARA adaptive reranking:** integrate only after retrieval quality is stable.
   Use bounded, delayed, auditable reward signals; do not treat raw clicks as
   unbiased relevance labels. Target evidence must dominate any future donor
   evidence, and unsafe cross-context transfer remains disabled.
7. **Evaluation and pilot:** use public IR datasets with documented licenses and
   fixed train/validation/test separation. Report nDCG@10, MRR@10, Recall@100,
   MAP where appropriate, latency, memory, confidence intervals, and per-query
   failure analysis. Compare against BM25 and established hybrid baselines.

## Current lexical API

- Document(id, title, text, metadata={})
- SearchIndex(k1=1.2, b=0.75).add_document(document)
- SearchIndex.search(query, limit=10) returns SearchResult objects with the
  source document, BM25 score, and per-term score contributions.
- SearchIndex.remove_document(document_id) updates postings and corpus stats.

The current index is in-memory, single-process, and lexical-only. It does not
provide stemming, stop-word removal, persistence, semantic embeddings, entity
resolution, or query intent inference. These omissions are deliberate until
they can be added with tests and measurable retrieval gains.

## Acceptance gates

- Existing decision-engine APIs and tests remain unchanged.
- Search tests cover tokenization, ranking, IDF, length normalization, deterministic
  ties, add/remove consistency, invalid inputs, and explanation accounting.
- Every later retrieval feature has a baseline comparison and an ablation.
- No feature is merged to main solely because it improves a hand-picked demo.
- Search quality claims require a named dataset, exact split, reproducible command,
  commit SHA, query/document counts, and uncertainty estimates.
- The real-world pilot gate remains separate from offline benchmark success.
