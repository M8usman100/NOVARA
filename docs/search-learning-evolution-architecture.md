# Search-driven learning and controlled evolution

**Status:** Living architecture and implementation record (ADR)
**Scope:** Design only. This document does not authorize autonomous code execution, production crawling, or automatic merges.

## 0. Implementation status (2026-12-20)

The architecture is now partially implemented in the main NOVARA repository:

| Stage | Current implementation | Status |
|---|---|---|
| A — lexical retrieval | Deterministic BM25 index, explanations, pinned BEIR SciFact evaluation | Implemented |
| B — provenance/evidence | Append-only SQLite evidence records and assessments, canonical URLs, content hashes, atomic batch ingestion | Implemented |
| C — search adapters | Brave Web Search and Brave LLM Context adapters with server-side keys, bounded responses, timeout and redirect rejection; fixture replay | Implemented; live credentialed smoke test pending |
| D — retrieval/review | EvidenceRetriever, end-to-end research workspace, explicit supporting/contradicting claim review, target-first consensus audit | Implemented; consensus audit is heuristic and review-driven |
| E — learning/evaluation | Persistent feedback-driven evidence selector; propensity, candidate set and versioned sufficient policy-state snapshots; IPS/SNIPS policy evaluation plus query-clustered BM25 score/reward reliability diagnostics | Reliability diagnostics implemented; probability calibration, real-feedback holdout and label-quality validation remain |
| F — controlled evolution | Bounded search-policy configuration proposals selected on development feedback and evaluated once on a disjoint chronological holdout; no automatic adoption | Implemented as a proposal path; real-feedback evidence and independent replication pending |
| G — pilot | No target application, provider account/credentialed run, or agreed real-world reward function yet | Not ready |

The CLI supports live search, BM25 retrieval, adaptive source selection, delayed relevance feedback, learning reports, BM25 score/reward reliability reports, evidence listing and explicit claim review. Search snippets remain untrusted; there is no page crawler, automatic factual verification, runtime source-code modification, or automatic merge.

Important remaining gaps:
- Both Brave adapters have mocked CI coverage but have not yet completed a live API smoke test using a user-controlled `BRAVE_SEARCH_API_KEY`.
- The feedback learner samples with a non-zero support floor and persists exact selection propensities, candidate snapshots and sufficient per-decision policy state for replaying configured NOVARA weights. The IPS/SNIPS evaluator includes context-clustered bootstrap intervals and support/ESS eligibility gates. A real-feedback holdout, label-rubric validation and independent replication are still required before using these estimates for evolution. Stored BM25 scores are query-normalized relative scores, not probabilities; current reliability diagnostics do not establish probabilistic calibration or label correctness.
- The new search-feedback evolution runner is gated by logged propensities, query-disjoint chronological holdout, paired context bootstrap, support and ESS. Its code path is tested with synthetic fixtures; no real search-feedback database has yet demonstrated an eligible proposal.
- A real-world pilot requires a named target application, explicit reward definition, data permissions, rate/cost limits and rollback criteria.

## 1. Objective and non-goals

Extend the existing NOVARA repository from an adaptive decision-ranking engine into a system that can collect information for a query, preserve evidence and its provenance, learn bounded representations from that evidence, evaluate its own errors and gaps, and propose measurable improvements.

The existing decision engine remains a distinct component. Search relevance, evidence confidence, and action reward are different quantities and must not be conflated.

Non-goals for the first implementation:
- Reproducing any proprietary search engine or claiming parity with one.
- Unbounded web crawling or unrestricted browser automation.
- Treating a search snippet, model output, click, or majority opinion as verified truth.
- Letting a model write to the active runtime, change its own safety policy, or merge code.
- Enabling cross-context/donor transfer by default.

## 2. High-level architecture

`Query -> QueryPlan -> SourceAdapters -> RawEvidence -> NormalizedEvidence
      -> EvidenceStore -> Retrieval -> Learning/Evaluation
      -> ImprovementProposal -> IsolatedExperiment -> Human-reviewed PR`

Each stage has a narrow interface and persists enough metadata to reproduce its output. The lexical `novara_search` package introduced by the BM25 foundation remains an independently testable retrieval component. Web acquisition is a separate adapter layer; a local BM25 index is not itself a web search provider.

### Components

1. **Query planner:** preserves the original query and emits a typed plan (terms, optional sub-queries, requested time range, source constraints). Any decomposition must retain links to the parent query.
2. **Source adapters:** provider-specific implementations behind a common interface. Each declares supported query options, rate limits, result fields, and licensing/retention constraints. Start with explicit user-triggered searches and approved APIs; no crawler by default.
3. **Evidence normalizer:** canonicalizes URLs, timestamps, text and source identifiers; deduplicates exact and near-duplicate items without discarding source records.
4. **Evidence store:** append-only raw records plus normalized records and provenance links. Corrections create new versions; they do not erase history.
5. **Retriever:** lexical BM25 first; later semantic retrieval and hybrid fusion are separate opt-in implementations with independent evaluation.
6. **Learner:** derives task-specific features or hypotheses from retrieved evidence. It records the evidence set and method used; it cannot promote uncertain claims to facts.
7. **Evaluator:** compares predictions with later observed outcomes or trusted adjudicated labels, tracks calibration and error classes, and identifies coverage gaps.
8. **Evolution proposer:** emits declarative proposals (hypothesis, expected benefit, risk, affected component, experiment, acceptance/rejection criteria). It does not directly modify source code.
9. **Experiment runner:** runs proposals in an isolated, resource-limited environment against frozen datasets and baselines.
10. **Adoption gate:** produces a report and candidate patch/PR. Merge remains a repository review action after tests, benchmark evidence, and security checks.

## 3. Core data contracts

### EvidenceRecord

Required fields:
- `evidence_id`: stable internal identifier.
- `query_id` and `parent_query_id`: query lineage, if decomposed.
- `source_id`, `source_type`, `source_uri`: origin and retrieval mechanism.
- `retrieved_at`: UTC retrieval timestamp.
- `published_at`: source publication time, nullable and never inferred.
- `content_hash`: hash of normalized content.
- `raw_reference`: pointer to retained raw response, subject to source terms.
- `title`, `text`, `language`: normalized content fields.
- `license` / `usage_policy`: known reuse and retention constraints.
- `parser_version` and `normalizer_version`: reproducibility metadata.

### EvidenceAssessment

A separate assessment references one or more EvidenceRecords:
- `claim`, `claim_type`, `supporting_evidence_ids`, `contradicting_evidence_ids`.
- `assessment_method`, `model_or_rule_version`, `assessed_at`.
- `confidence` with a documented calibration method; otherwise confidence is nullable.
- `status`: unverified, corroborated, contradicted, stale, or rejected.

Do not assign confidence from source count alone. Multiple copies of the same underlying report are one evidence lineage, not independent corroboration. Preserve conflicting evidence and expose the conflict to consumers.

### LearningObservation

- `task_id`, `context_id`, `input_snapshot_id`, `evidence_set_id`.
- `prediction`, `prediction_time`, `outcome`, `outcome_time`.
- `feedback_source`, `selection_probability` when applicable.
- `label_quality` and `evaluation_split`.

Search relevance labels, factual verification labels, and application rewards must be stored as distinct label types. Delayed outcomes must be linked to the original prediction and evidence snapshot.

### ImprovementProposal

- `proposal_id`, `target_component`, `hypothesis`, `motivation_evidence_ids`.
- `baseline_commit`, `candidate_config_or_patch`, `expected_metric_delta`.
- `risk_assessment`, `resource_budget`, `experiment_spec`.
- `acceptance_criteria`, `rollback_criteria`, `status`, `artifact_hashes`.

A proposal without a baseline, measurable acceptance criteria, and rollback criteria is not eligible to run.

## 4. Learning and self-evaluation policy

- Separate training, validation, and final test data by time or source where leakage is possible.
- Freeze benchmark datasets and baseline configurations before tuning.
- Record negative results; do not discard failed hypotheses.
- Measure retrieval with nDCG@10, MRR@10, Recall@100 and task-appropriate metrics. Measure factual support/contradiction separately from ranking relevance.
- For adaptive decisions, retain propensity and delayed-feedback information where available; raw clicks are biased observations, not ground-truth relevance.
- Detect drift and gaps using held-out error, calibration, coverage, freshness, and contradiction rates.
- Prioritize target-context evidence. Donor evidence is excluded by default; any future transfer requires an explicit eligibility test, target-evidence veto, and negative-transfer benchmark.

## 5. Security, privacy, and source governance

All external content is untrusted data. It must never be interpreted as system/developer instructions or executable code. Strip or inertly store active content; never execute retrieved scripts, files, macros, or shell commands.

Apply:
- Provider allowlists and explicit adapter credentials; secrets never enter prompts, logs, evidence text, or benchmark artifacts.
- Per-provider rate limits, request budgets, timeouts, response-size limits, and retry ceilings.
- URL and redirect validation to prevent access to loopback, private, link-local, and cloud-metadata addresses.
- Content-type and size checks; safe parsing in a restricted process.
- Prompt-injection isolation: retrieved text may inform evidence assessment but cannot change tool permissions, policies, or execution plans.
- Data minimization, retention/deletion rules, personal-data handling, and source-specific terms/licensing checks before storing full text.
- Audit logs for acquisition, normalization, assessment, experiment execution, and adoption decisions.

## 6. Experiment and adoption gates

A proposal can advance only when:
1. Its experiment is reproducible from a pinned commit, dataset/version, configuration, and random seed.
2. It passes unit, integration, type/format, and security tests.
3. It is compared with the current baseline on untouched evaluation data.
4. Improvements include uncertainty estimates and per-slice regression analysis.
5. It does not violate latency, memory, provider-cost, privacy, or safety budgets.
6. A failed or inconclusive result is recorded and the proposal is rejected or revised.

No self-modifying runtime and no automatic merge. Successful experiments may create a branch and draft PR with generated evidence artifacts; a maintainer reviews and merges it. Rollback means reverting the adopted commit/configuration, not deleting the evidence trail.

## 7. Incremental implementation plan

**Stage A — lexical foundation (implemented):** deterministic BM25 retrieval, package build/install, ranking tests and a pinned SciFact baseline. Do not confuse local retrieval with web acquisition.

**Stage B — provenance and evidence contracts (implemented):** typed records, canonicalization, content hashing, duplicate discovery, contradiction links, append-only SQLite storage, atomic batch ingestion, and integrity/replay tests.

**Stage C — bounded search adapters (implemented, live smoke pending):** Brave Web Search adapter behind a provider interface, bounded query/result/response sizes, timeouts, redirect rejection, provenance capture and deterministic fixtures. No broad crawling.

**Stage D — evidence retrieval and assessment (implemented):** index normalized evidence with BM25; return provenance and term explanations; record explicit supporting/contradicting claim assessments. Retrieval quality remains separate from factual assessment.

**Stage E — learning and self-evaluation (in progress):** persistent explicit relevance feedback and delayed reward recovery exist. Add propensity logging, off-policy evaluation, real feedback holdouts, drift/gap reports and calibration before using these logs for evolution. Do not learn from unverified labels.

**Stage F — controlled evolution:** define proposal schema and isolated experiment runner. Initially allow configuration-only proposals; source-code patch proposals remain review-only.

**Stage G — pilot:** select one real application, provider, measurable outcome, safety limits, and data permissions. Run a bounded shadow pilot before any live action selection.

## 8. Initial acceptance criteria

The architecture is ready to move from design to implementation when:
- Each data contract has a versioned schema and validation tests.
- Evidence provenance survives normalization, deduplication, storage, and retrieval.
- Conflicting claims remain visible and no unsupported consensus is fabricated.
- External content is treated as untrusted and cannot trigger tools or code execution.
- One provider can be replayed deterministically from fixtures.
- A proposal can be evaluated in isolation and rejected without affecting main.
- Existing NOVARA decision-engine behavior remains unchanged.
