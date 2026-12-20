# NOVARA search, learning and evidence CLI

The CLI connects the live Brave Web Search adapter to persistent evidence storage, BM25 retrieval, feedback-driven evidence selection, and explicit claim review. It does not generate factual conclusions or treat search snippets as verified facts.

## Setup

- Python 3.10+
- Set a Brave Search API key in the process environment as `BRAVE_SEARCH_API_KEY`. The `search-context` adapter also accepts `BRAVE_API_KEY`. Never commit the key or pass it as a command-line argument.
- Install NOVARA from the repository root with `python -m pip install .`. Database parent directories are created automatically.

## Search and persist

```bash
export BRAVE_SEARCH_API_KEY="your-key"
python -m novara_research search "causal discovery" --db data/evidence.sqlite3 --country PK --language en --limit 10
```

The command prints JSON containing the query ID, provider identity, stored count, evidence IDs, source URLs, titles, and BM25 scores. Save the query ID to reproduce the provenance trail. The default evidence database is `novara-evidence.sqlite3`.


## Agent-oriented context search

```bash
python -m novara_research search-context "causal discovery" --db data/evidence.sqlite3 --country ALL --limit 10
```

This command uses Brave LLM Context to store pre-extracted snippets for agent/RAG workflows. It supports up to 50 URLs per request and defaults to worldwide results, English, moderate Safe Search, and balanced context filtering. Use this when you want extracted page context rather than the shorter descriptions returned by the standard `search` command. Both commands persist evidence with the same provenance model.

## Retrieve and select

```bash
python -m novara_research retrieve "causal discovery" --db data/evidence.sqlite3 --limit 10
python -m novara_research select "causal discovery" --db data/evidence.sqlite3 --query-id QUERY_ID --learning-db data/learning.sqlite3
```

Selection accepts up to 1,000 unique candidate URLs per decision and uses NOVARA's stochastic adaptive policy with a non-zero support floor. BM25 score is only the initial relevance prediction; the learned reward comes only from explicit user/evaluator feedback. The returned `selection_probability` is the exact action propensity for audit/off-policy analysis, not a probability that the source is true or relevant. The command returns a `decision_id` that must be supplied when feedback arrives.

## Record relevance feedback

```bash
python -m novara_research pending --learning-db data/learning.sqlite3
python -m novara_research feedback DECISION_ID 0.9 --learning-db data/learning.sqlite3
python -m novara_research learning-report "causal discovery" "https://source.example/paper" --learning-db data/learning.sqlite3
```

Rewards must be finite values from 0 to 1. Use the same normalized query text and exact canonical source URL when requesting a learning report. Pending decisions survive process restarts and can be recovered with `pending`. Each pending record includes its propensity and pseudonymous query context. Run one active learner process per learning database; concurrent adapter instances are not synchronized.

## Evaluate logged decisions

```bash
python -m novara_research off-policy --learning-db data/learning.sqlite3 --min-contexts 10 --min-ess 20
```

The command estimates BM25-top and uniform baselines using IPS/SNIPS from logged propensities and candidate snapshots. It reports effective sample size, clustered confidence intervals, skipped legacy/pending rows, and a conservative comparison gate. It does not change the learner or adopt parameters.

## Review a claim

```bash
python -m novara_research review "Claim text" --db data/evidence.sqlite3 \\
  --method manual-review --status contradicted \\
  --supports EVIDENCE_ID_1 --contradicts EVIDENCE_ID_2
python -m novara_research show-review ASSESSMENT_ID --db data/evidence.sqlite3
python -m novara_research list --db data/evidence.sqlite3 --limit 50
```

Assessments are append-only and require referenced evidence IDs to exist. Confidence is optional; do not provide a numeric confidence unless the assessment method is calibrated.

## Safety boundaries

- Search snippets remain untrusted data; no content is executed and result URLs are not fetched.
- The Brave adapter calls the provider API only. It does not crawl result pages.
- Provider terms, licensing, retention rules, rate limits, and data protection obligations must be checked before use.
- Search ingestion validates URI syntax but does not make arbitrary future URL fetching safe from SSRF.
- There is no automatic claim acceptance, source-truth inference, source reliability learning, source-code modification, or automatic adoption of evolved parameters.
