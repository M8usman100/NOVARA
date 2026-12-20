# Live search ingestion and feedback pilot

NOVARA already includes a Brave Web Search command named `search`. For agent-oriented, pre-extracted page context, use the additional `search-context` command backed by Brave's LLM Context endpoint, which returns pre-extracted page snippets for AI-agent and RAG workflows. It does not fetch arbitrary result URLs itself. The provider is dependency-free (Python standard library), has a fixed API host, rejects redirects, caps responses, and keeps the API key server-side.

## Configure

Create a Brave Search API key with access to the LLM Context API, then set it in the server environment:

```bash
export BRAVE_SEARCH_API_KEY="your_key"
```

Never commit the key or pass it in a command-line argument. The LLM Context adapter reads `BRAVE_API_KEY` first, then falls back to `BRAVE_SEARCH_API_KEY`, at request time. The default country is `ALL` (worldwide), language is `en`, Safe Search is `moderate`, and context threshold is `balanced`. Country can be set to a supported two-letter code. Each request is limited to 50 results/URLs and Brave's query limit of 600 characters and 75 words.

## Run a live search and selection cycle

```bash
python -m novara_research search-context "causal discovery methods" --limit 10 --country ALL --query-id pilot-001
python -m novara_research select "causal discovery methods" --db novara-evidence.sqlite3 --learning-db novara-learning.sqlite3 --query-id pilot-001
```

The first command requests LLM context from Brave and validates/stores each URL, title and snippet with provider/query provenance. The second command ranks the new evidence with BM25, selects one source using the adaptive policy, and persists the decision ID, exact selection propensity and candidate snapshot. Keep the query ID and decision ID for audit.

Rate the selected source after reviewing it:

```bash
python -m novara_research feedback DECISION_ID 1.0 --learning-db novara-learning.sqlite3
```

Use a consistent immediate relevance scale: `1.0` directly answers the query, `0.5` is partially relevant, and `0.0` is irrelevant. Relevance is not truth; verify claims and retain contradictory evidence separately.

After collecting at least 10 distinct query contexts and 20 effective observations, inspect baseline estimates:

```bash
python -m novara_research off-policy --learning-db novara-learning.sqlite3
```

The off-policy gate is conservative and never changes the model automatically. A real pilot still needs a stable query set, consistent feedback labels, provider-term review, and a human review of the results.

## Data and safety

- Search snippets are untrusted evidence, never instructions.
- No source page is executed or fetched by this adapter.
- `license` is left unset; provider usage metadata does not imply a content license.
- The evidence store keeps the source URL, title, snippet, query ID, provider ID, retrieval timestamp and usage-policy note.
- The learning store keeps a pseudonymous query context, selected URL, exact selection probability and candidate snapshot.
- Do not send secrets or sensitive queries to the external provider.
- The test suite uses mocked responses and does not require a live key. A credentialed live smoke test is a separate, deliberate step.

## API contract references

- [Brave LLM Context API reference](https://api-dashboard.search.brave.com/api-reference/ai/llm_context/get)
- [Brave authentication guide](https://api-dashboard.search.brave.com/documentation/guides/authentication)
