# Search feedback learning

SearchLearningAdapter adds an explicit feedback loop on top of BM25 evidence retrieval. It treats each canonical source URL as a candidate action, normalizes the current BM25 scores into a 0–1 initial relevance prediction, and asks the existing AdaptiveDecisionEngine to select one evidence item. The decision is persisted in SQLiteExperienceStore. A caller then records a graded relevance reward from 0 to 1; the adapter replays the observation into the engine and persists it for restart recovery.

Repeated feedback for the same normalized query and source URL updates the learned estimate. Query context is stored as a SHA-256 digest rather than raw query text. Pending decisions can be recovered after restart from SQLite. Duplicate result URLs are collapsed before selection. The adapter requires one active instance per experience database to avoid stale in-memory state across concurrent writers.

This is feedback-driven learning, not autonomous truth detection. BM25 score is only the initial prediction, never confidence. Feedback must come from an explicit user or evaluator; no reward is fabricated. The system does not fetch result pages, execute evidence text, alter source code or automatically adopt new engine parameters.

Run the interactive fixture demo with `python -m examples.search_learning`. For live search, replace FixtureSearchProvider with BraveSearchProvider and configure BRAVE_SEARCH_API_KEY outside source control.
