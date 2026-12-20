# Search feedback learning

SearchLearningAdapter adds an explicit feedback loop on top of BM25 evidence retrieval. It treats each canonical source URL as a candidate action, normalizes the current BM25 scores into a 0–1 initial relevance prediction, and samples one evidence item through AdaptivePolicy with a non-zero exploration floor.

Each decision persists the exact selection propensity and a snapshot of the full candidate set (action, initial predicted reward and cost) in SQLiteExperienceStore. The selected action's explicit 0–1 relevance reward is attached later. Decision history exposes the logged propensity, candidate snapshot and outcome. The `off-policy` command now estimates static BM25-top and uniform baselines with IPS/SNIPS, effective sample size, target-support diagnostics, clipping checks and query-context-clustered bootstrap intervals. This is a one-step contextual-bandit estimate under logged contexts; it does not estimate long-term causal effects or evaluate a new NOVARA parameter configuration. Do not use it alone to authorize parameter adoption.

Repeated feedback for the same normalized query and source URL updates the learned estimate. Query context is stored as a SHA-256 digest rather than raw query text. This is pseudonymization, not anonymity: low-entropy query text may be guessed, so do not use sensitive queries. Pending decisions can be recovered after restart from SQLite. Duplicate result URLs are collapsed before selection. Use one active adapter instance per experience database to avoid stale in-memory state across concurrent writers.

Feedback must come from an explicit user or evaluator; no reward is fabricated. BM25 score is only the initial prediction, never confidence. The system does not fetch result pages, execute evidence text, alter source code or automatically adopt new engine parameters.

Run the interactive fixture demo with `python -m examples.search_learning`. For live search, use the `novara search` CLI and configure `BRAVE_SEARCH_API_KEY` outside source control.
