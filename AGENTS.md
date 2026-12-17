# AGENTS.md — Virtual CA

> **Maintenance rule (mandatory):** Keep this file updated alongside every significant change.
> Whenever you add/remove files, commands, dependencies, env vars, schema details, or finish a
> phase, update the **Repository layout**, **Commands**, **Design invariants** (if changed), and
> **Progress log** sections below in the same change.

## Purpose

Virtual CA is a self-hosted, **all-local embedded**, **offline-document** Learning + Serving
GraphRAG backend for Indian Income Tax statutes (Income-tax Act 2025 / Rules 2026 compendiums;
historical Income-tax Act 1961 / Rules 1962 and Finance Acts). It consumes **offline post-Docling
bundles** (Docling JSON + Markdown + optional metadata/artifacts) — **no Docling Serve
dependency**. The **Learning** part loads/classifies/understands documents, deterministically
extracts structure, uses an LLM (`qwen3.8-flash-next`) for validated enrichment and memory notes,
and commits long-term memory to graph + vectors + FTS. The **Serving** part performs hybrid
GraphRAG retrieval and optional strictly grounded answering with citations. **All storage is
embedded and in-process** (ChromaDB, NetworkX, SQLite); there is no Postgres/AGE/pgvector, no
Docker, no database server, and no separate serving process — the embeddings/LLM gateway is the
only network dependency.

## Authoritative documents

1. `ARCHITECTURE.md` — **v3.2 authoritative design contract**: offline bundles, Learning/Serving
   agents, STM, contextual retrieval, small-to-big hydration, verification & stub rules,
   all-local embedded storage.
2. `PROPOSAL.md` — **v3.2 implementation blueprint**: phases/MVP order, testing/eval, prompt
   contracts, cost/risks, walkthroughs (renamed from `PRAPOSAL.md`).
3. `README.md` — user-facing setup, configuration, commands, layout.
4. `.env.example` — canonical list of environment variables and defaults (never put real secrets here).
5. `AGENTS.md` (this file) — contributor/agent conventions, invariants, and progress log.

## Current status

- **Phase 0 — Bootstrap: complete.** Package skeleton, pyproject/tooling configs, tests/data
  folders, docs, editable install in `.venv`; minimal `virtual-ca` console stub (`--version`).
- **Architecture v3.1 complete (docs/config only):** Docling Serve removed; offline dual-loop
  Learning + Serving design folded into `ARCHITECTURE.md`; six review fixes adopted: (1) 3 unified
  learning prompts (`table_classifier_v1`, `table_facts_v1`, `section_enricher_v1`) + drop
  `faq`/`concept_note` in v1 + `LLM_MAX_CALLS_PER_DOC=1500`, (2) hard filters only deterministic
  metadata + applicability boolean flags / soft boost, (3) serving hot path 1–2 LLM calls (delete
  planner/resolver prompts; post-turn `session_updater_v1`; repair only on hard failure), (4)
  Small-to-Big hydration of parent/sibling provisos, (5) union-based deterministic verification,
  (6) stub awareness (`has_full_text=false`). `PROPOSAL.md` replaces `PRAPOSAL.md`; 6 prompts
  total; `structure_repair_v1` deferred behind golden eval gate (Hit@8 ≥ 0.90).
- **Architecture v3.2 — all-local embedded storage: complete (code/docs/config).** Postgres +
  Apache AGE + pgvector and Docker removed from scope. LTM is exclusively the in-process
  embedded stack: ChromaDB (`PersistentClient`), NetworkX atomic `graph.json`, SQLite FTS5 +
  metadata/ledger/LLM-cache (`fts.db`), SQLite sessions (`sessions.db`). Removed
  `STORAGE_BACKEND`/`DATABASE_URL`/`POSTGRES_*` settings + validation, `storage/postgres/`,
  `postgres` extra (psycopg/pgvector) and Docker gitignore entries; stale env vars are ignored.
  `create_storage()` always builds the local stack; docs bumped to v3.2; Phase 7 deleted.
- **Phase 1 — Foundation: complete.** `config.py` (pydantic-settings, all 41 v3.1 envs, URL
  slash normalization, `SecretStr` keys, `LLM_API_KEY`→`EMBEDDING_API_KEY` fallback,
  `DATABASE_URL` required only for postgres), `models.py` (source/table/chunk/graph/applicability/
  memory-note/query-answer/verification/STM/registry-ledger contracts), storage `Protocol`s
  (`VectorStore`, `GraphStore`, `FTSStore`, `DocumentRegistry`, `LearningLedger`, `LLMCache`,
  `SessionStore`), local adapters (Chroma cosine with precomputed 2,560-dim vectors + scalar
  metadata/hard filters, NetworkX `MultiDiGraph` atomic `graph.json`, SQLite FTS5 + canonical
  chunks + `documents`/`learning_runs`/`learning_items`/`review_queue`/`llm_cache` in `fts.db`,
  `sessions.db`), `factory.py` (`create_storage`/`create_local_storage`; postgres raises
  NotImplementedError until Phase 7). 132 tests green (backend-agnostic contract suites in
  `tests/contracts/` reusable for Postgres parity); ruff/mypy-strict clean; coverage 95%.
- **Phase 2 — Clients + Offline Smart Loader: complete.** `clients/` — `embeddings.py`
  (batched qwen3-embedding-4b, strict 2,560-dim validation, instruction-aware query format,
  retry/backoff incl. `Retry-After`) and `llm.py` (chat/JSON-mode/JSON-schema/tools,
  `reasoning_content` kept separate from `content`, empty-content budget retry,
  `Retry-After`-aware retry/backoff, `LLM_CONCURRENCY` semaphore, temperature-0-only content-hash
  cache via the `LLMCache` protocol keyed by SHA-256(model, prompt_version, request), token-usage
  mapping incl. `cached_tokens`, call/cache/retry stats) + shared `_http.py` retry helper.
  `documents/` — `formats.py` (raw/wrapped/Markdown detection, bounded recursive unwrap of
  `json_content` strings, statute inference from filename/origin/cover with `ITA_2025`/
  `ITA_1961`/`ITR_2026`/`ITR_1962` patterns, `metadata.json` with unknown keys → `extra`),
  `furniture.py` (reference-bundle running-header/footer/page-number patterns),
  `tables.py` (span-expanding grid builder from `data.grid`/`data.table_cells`, `TableManifest`
  with header/first rows + column signature, deterministic classification guess), `segmentation.py`
  (baseline run-in section splitter: title-before-number + line-lead number-first patterns,
  banned-word cross-reference rejection, `(1)`-lookahead, greedy expected-sequence alignment
  with first-in-position selection + missing-coverage report), `loader.py` (`SourceBundleLoader`:
  `body.children` reading order with group recursion (incl. `form_area`/`list`/
  `key_value_area` groups and `document_index` tables), furniture stripping, SHA-256
  fingerprint → `doc_id`, sibling/`.md` + wrapped `md_content` attachment, directory dedup).
  214 tests green (incl. 3 skipped-if-absent reference-bundle regressions: 910 pages, 303/303
  tables, furniture residuals 0, baseline segmentation 468/536 sections with first=1/last=536);
  env-gated live smoke (`VIRTUAL_CA_LIVE=1`) verified against barsana; ruff/mypy-strict clean;
  coverage 93%.
- **Phase 3 — Deterministic Learning Core: complete.** `documents/normalize.py` (UID scheme
  `{STATUTE}:{TYPE}:{NORMALIZED_ID}` with `CH/SEC/SUB/PROV/EXPL/RULE/FORM/CIRC/NOTIF/SCH/TABLE/
  MEM` + `STATUTE` tokens, citation-prefix stripping, alpha-suffix preservation, `10(10D)` →
  base + `raw_reference`, `115TD to 115TF` range expansion, section ordering keys),
  `documents/mapping_tables.py` (comparative-mapping row state machine: banner/header rows
  without breaking forward-fill, chapter/group bands, blank-cell forward-fill across tables
  (orphan 532), bracket wraps `45 [Read with Schedule`+`XIII] 46`, merged `13 14`, trailing-dot
  bands, multi-section old cells, mapping types direct/split/merged/new via reverse index,
  rotated-table degradation via `looks_rotated`), `documents/segmentation.py` extended
  (sub-unit splitter: sub-sections incl. `(1)(a)`, provisos, explanations, clauses with parent
  anchors + `clause (a)` reference guards + year-parenthetical guards; chapter/schedule spans;
  `span_text`), `learning/extractors.py` (deterministic graph: Statute/Chapter/Section/
  SubSection/Schedule nodes + `ENACTS`/`CONTAINS`, `MAPS_FROM` new→old with 1961 stubs,
  `CROSS_REFERENCES` incl. cross-statute year refs + rule/form/schedule stubs with per-source
  caps, footnote `IMPLEMENTED_BY`/`AMENDED_BY` with `w.e.f.` date parsing), `learning/chunks.py`
  (statutory chunk drafts: lead-based section chunks, child units with `parent_uid` +
  hierarchy path, schedule chunks, bounded table attachments, template context headers, uid
  dedup), `learning/validator.py` (deterministic commit gate: UID/label/type whitelists,
  endpoint resolution, parent links, evidence-quote verification against section/table/block
  registries), `learning/committer.py` (idempotent graph+FTS upsert with force reconciliation),
  `learning/agent.py` (`LearningAgent`: registry SHA-256 skip → manifests → mapping state
  machine → expected-sequence segmentation → hierarchy → extraction → validation → commit →
  ledger; modes off/auto(det)/full(Phase 4); `--dry-run`; unchanged re-learn = no-op, `--force`
  = 0 net change), `cli.py` rewritten (`learn <bundle> [--statute] [--llm off|auto|full]
  [--force] [--dry-run]`, `version`, `--version`). Reference-bundle regression: **536/536
  mapping rows**, 566 `MAPS_FROM` edges, **43/43 rotated schedule tables flagged degraded &
  excluded**, 493/536 body-section anchors with the rest reported, ~3,900 chunks, ~3,800
  nodes/~6,100 edges, **0 rejected proposals**, idempotent. 253 tests green; ruff/mypy-strict
  clean; coverage 93%.
- **Phase 4 — Lean Learning Agent + LTM Commit: complete.** `prompts/` registry (`PromptTemplate`
  with SHA-256 content hashes; 3 learning prompts `table_classifier_v1`, `table_facts_v1`,
  `section_enricher_v1`; `learning_prompts_version()` feeds run signatures/cache invalidation);
  `learning/proposals.py` strict Pydantic LLM schemas (extra fields forbidden, enums/bounds,
  `ApplicabilityProposal` → `Applicability`); `learning/validator.py` extended (`ProposalValidator`
  gates: taxonomy/enum, distinct in-range column roles, legal direction, deterministic UID forms
  only, normalized evidence quotes ≥12 chars, numeric grounding for table facts, Rule/Form
  identifier grounding; Concept UID allowance); `learning/enrichment.py` (`LearningEnricher`:
  batched ≤10 table classification with heuristic fallback + column-role-aware mapping parse,
  rate/slab + compliance/form `table_facts_v1` with 40-row chunking, Rule/Form stubs +
  `PRESCRIBES` edges + `SUMMARIZES`, unified `section_enricher_v1` with oversized-section
  sub-unit splitting/merging, contextual headers, applicability boolean flags, Concept vertices
  + `TAGGED_WITH`, implicit `CROSS_REFERENCES` (stub targets, deterministic wins), `APPLIES_TO`
  facet concepts, `summary`/`mapping_explanation`/`table_fact` `MemoryNote`s, review-queue audit,
  LLM error → `partial`, budget hard stop → `budget_exhausted`); `learning/committer.py`
  contextual embedding batches (`context_header\n title\n statute_code\n markdown_content`,
  L2-normalize, 64-chunk slices, Chroma upsert, delete-by-doc reconcile, embedding failure
  degradation); `LearningAgent` modes off/auto/full (`auto` skips short/boilerplate sections,
  `full` enriches all + bypasses cache), signature skip (SHA-256 + mode/model/prompt hash = 0
  LLM calls; forced re-learn served from LLM cache), budget `max(cap, sections + tables + 50)`,
  dry-run parity; `cli.py`: `learn` (`--llm` defaults to `LEARN_LLM_MODE`,
  `--limit-sections`, `--report` JSON) + `review [--json]`; `scripts/learn_reference_bundle.py`
  offline synthetic embedder. Live barsana verification: hierarchy fixture `--llm auto --dry-run`
  (2/2 sections, 0 rejects) and committed run (12 vectors, unchanged skip); synthetic
  rate/compliance table doc (2 classified, 5 facts, 4 links, 9 notes, 0 rejects). **301 tests**
  green (2 live-skipped), reference-bundle deterministic regression unchanged, plus auto
  dry-run limited (233 tables in 24 batches, 3 sections); ruff/format/mypy-strict clean;
  coverage 92%.
- **Phase 5 — Lean Serving + STM (MVP): complete.** `prompts/serving.py` registers the 3
  serving prompts (`serving_agent_system_v1`, `session_updater_v1`, `answer_repair_v1`;
  **6 prompts total**) + `serving_prompts_version()`; `serving/analyzer.py` deterministic
  citation extraction (sections incl. sub-section/clause refs, rules, forms, schedules,
  AY/TY/FY years, Finance Acts, circulars/notifications, Act mentions, working-memory ordinal
  provisos); `serving/rrf.py` RRF (k=60) + multiplicative soft applicability boost (category
  0.15, regime 0.10, AY 0.05; hard filters stay deterministic-only, nothing dropped);
  `serving/context.py` authority tiers/ordering (current Act → prior Act → rules → forms →
  circulars → schedules → memory), stub blocks (`has_full_text=false`), provenance rendering
  with untrusted-data delimiters, context char budget; `serving/retrieval.py` `RetrievalEngine`
  (vector + FTS5 with deterministic hard filters + embedding-failure degradation to FTS,
  citation seeds incl. mapping-aware current/prior dual seeds + working-memory seeds, 1-hop
  graph expansion of top hits with mapping stubs/rules/forms/xrefs/children/notes, Small-to-Big
  hydration of every child hit via graph `CONTAINS` to parent section/sub-section + sibling
  provisos/explanations/sub-sections, bidirectional deterministic `resolve_mapping` with
  direct/split/merged/new/omitted statuses + `has_full_text`, `section_neighborhood` category
  filtering, trace with `seed/hybrid/expanded/hydrated/final/ranked_uids`); `serving/stm.py`
  `STMService` (sessions + TTL/reset/persistence, controlled profile slot vocab/normalization,
  override history, regex fallback, evidence/confidence-gated updater validation, extras,
  working memory active UIDs/section/mapping/last_provisos/recent_topic, rolling summary
  trigger + buffer trimming + deterministic fallback, prompt context formatting);
  `serving/tools.py` 4 strict OpenAI tool schemas + Pydantic arg validation (`resolve_mapping`,
  `get_section_neighborhood`, `hybrid_search` deterministic filters only, `get_chunk`), compact
  block payloads always carrying `has_full_text`; `serving/verifier.py` deterministic gate
  (strict `[uid]`, union-based plain-text mention check over context UIDs + 1-hop graph
  neighbors incl. stubs + verbatim context text, mapping status for split/merged/omitted, stub
  disclosure, groundedness/refusal, no reasoning leakage, soft regime/AY/prior-only warnings);
  `serving/agent.py` `ServingAgent` (`query` context-only no LLM; `ask` deterministic seed →
  bounded tool loop ≤ `SERVING_MAX_TOOL_CALLS` → verification → single `answer_repair_v1` only
  on hard failure → post-turn working-memory update + single `session_updater_v1` with regex
  fallback; 1-2 hot-path LLM calls typical; `Answer.trace`/`stm_delta` fields added to
  `models.py`); `app.py` `VirtualCA` facade (`.learn/.query/.ask/.session/.stats/.close`,
  `collect_stats`); `cli.py` `query`/`ask` (+ `--show-trace`)/`chat` (`--session-id`,
  `--new-session`, `--reset-session`)/`stats` + existing `learn`/`review`; local adapter helpers
  `SQLiteFTSStore.entity_type_counts` / `NetworkXGraphStore.label_counts`.
- **Phase 5 verification:** **365 passed, 2 live-skipped**, ruff/format/mypy-strict clean,
  coverage **90%**; new offline serving suites cover analyzer/RRF/soft boost/context authority/
  retrieval/hydration/expansion/mapping/neighborhood/tools/STM/verifier/agent (hot-path call
  counts, tool continuation, repair-once, mapping + stub disclosure, multi-turn profile +
  "second proviso", rolling summary, updater fallback, session isolation/TTL, LLM-disabled)/
  CLI/`VirtualCA` facade; initial golden eval in `tests/eval/` (31 cases, 5 categories) gate
  **Hit@8 = 1.00, MRR = 0.88** ≥ 0.90. Live barsana verification on a temp KB: committed 25
  chunks with real 2,560-dim embeddings; turn 1 passed verification with 2 hot-path calls
  (tool `get_section_neighborhood` + answer, 0 repairs) and extracted profile slots; turn 2
  ("second proviso") passed with 1 LLM call, no tools, via STM working memory; session persisted
  4 turns with profile Individual and `last_provisos` populated.
- **Phase 6 — Evaluation, Hardening & Live Integration: complete.**
  - **Expanded golden eval (`tests/eval/`)**: 34 curated retrieval queries across direct
    lookups, direct/split/merged/new/omitted mappings (9 expected mapping pairs), rules/forms,
    notes/applicability, conceptual, and rates/thresholds; 5 scripted multi-turn dialogues
    (10 turns: profile + second-proviso follow-up + split mapping/stub disclosure, slot
    override history, repair-once unknown citation, stub rule disclosure, rolling summary);
    10 labeled table-classification cases; scripted Learning Agent job for cost/safety/
    latency; optional reference-bundle retrieval eval (27 queries, 17 mapping pairs)
    (`tests/eval/runner.py`, `golden.py`, `dialogue.py`, `learning.py`, `reference.py`).
  - **Metrics report** (`tests/eval/eval_report.json`): synthetic retrieval **Hit@8 1.000
    (34/34), MRR 0.919, mapping-pair recall 1.000 (9/9)**, query p50 ~17 ms; dialogue
    verification pass 1.000, citation resolution 1.000 (12/12), unsupported claim rate 0.000,
    mapping-flag completeness 1.000, stub disclosure accuracy 1.000, STM slot accuracy 1.000
    (20/20), follow-up resolution 1.000 (1/1), hot-path within budget 1.000 (max 2 calls,
    1 repair); table classification accuracy 1.000 (10/10); Learning Agent scripted run
    completed (4 LLM calls, 48/24 tokens, ~$0.000019, ~146 ms, 27 accepted / 0 rejected /
    0 review, proposal safety 1.000). Reference bundle retrieval (ITA_2025, deterministic
    learn): **Hit@8 1.000 (27/27), MRR 0.909, mapping-pair recall 1.000 (17/17)**, query
    p50 ~63 ms. All 16 gates pass.
  - **Failure-driven tuning/hardening**: context assembly now selects blocks by relevance
    first (per-block content capped at 6,000 chars) then emits authority-ordered context, so
    long current-Act blocks no longer crowd out relevant prior-Act stubs/rules/forms/notes
    under `CONTEXT_MAX_CHARS`; 1-hop expansion uses edge-type decay (MAPS_FROM 0.8, SUMMARIZE
    0.75, rules/forms 0.65, CONTAINS 0.6, CROSS_REFERENCES 0.45) and a 15-neighbor per-source
    cap; deterministic title-overlap boost (with define/definition/repeal synonyms) for
    direct lookups; SQLite FTS5 BM25 column weights `title=5`, `context_header=2`,
    `markdown_content=1`; heuristic table classifier recognizes index vs toc, rate/slab
    cells, and compliance/form cells without captions. `structure_repair_v1` remains
    deferred/not needed (deterministic repairs + eval pass all gates; 536/536 reference
    mapping rows, 43 degraded excluded).
  - **Live integration script** (`scripts/integration_check.py`): `/models` check, chat +
    JSON-mode + forced tool-call smoke, 2,560-dim document/query embedding check, mini
    auto-learn on the hierarchy fixture with live embeddings/LLM → query + grounded ask
    (verification + citation resolution + session persistence) → stats; optional
    `--real-bundle [PATH] [--real-bundle-mode off|auto]` learn report + stats; non-zero exit
    on failure; all error output redacted (keys never printed). Unit tests with
    MockTransport cover pass/fail/redaction/optional path. Live run passed: models endpoint
    listed qwen3.8-flash-next (16 models), JSON + echo_value tool call ok, embeddings 2560,
    mini learn completed (12 chunks, 2 LLM calls), query 9 blocks, live answer verified with
    8 citations in 3 hot-path calls / 0 repairs, session persisted; optional real bundle
    skipped by default.
  - **Verification:** **372 passed, 2 live-skipped**, ruff/format/mypy-strict clean, coverage
    **90%**.
- **All delivery phases (0–6) are complete.** Storage remains all-local embedded; no
  Postgres/AGE/pgvector phase or external serving process.
- `.env` exists locally (git-ignored) and holds the gateway key (`EMBEDDING_API_KEY`).
- Barsana probes (live): `POST /gomodel/v1/chat/completions` with `qwen3.8-flash-next` works (200;
  returns `content` + `reasoning_content`; JSON mode works); `/gomodel/v1/models` lists it with
  262,144 context window, 32,768 max output, `function_calling`, `reasoning`, `structured_output`.
- Reference bundle inspected: `data/examples/income-tax-act-2025-india/` (910 pages, 303 tables;
  section mapping clean pp. 12–40, schedule mapping rotated/garbled pp. 41–83, run-in section
  headings). Details in **Reference dataset notes** below.

## Environment & tooling

- Platform: Windows (PowerShell). Interpreter: repo-local `.venv` — Python 3.10.11.
- Always prefer `.\.venv\Scripts\python.exe` (or activate `.venv`); do not rely on global `python`.
- Git repo on branch `main` with remote `origin` (branch renamed from `master` by user; pushes are
  user-controlled — commits are local unless asked). `.env` and `.venv/` are git-ignored.
- Package uses `src/` layout, Hatchling build backend, package `virtual_ca`, dist name `virtual-ca`.
- Optional extras: `dev` only (pytest, pytest-asyncio, pytest-cov, mypy, ruff, pre-commit).
  The former `postgres` extra (`psycopg`, `pgvector`) was removed in v3.2; those packages may
  still linger in an existing `.venv` but are not dependencies or used anywhere.

## Commands

| Task | Command |
|---|---|
| Install (editable + extras) | `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` |
| Run all tests | `.\.venv\Scripts\python.exe -m pytest` |
| Unit tests (offline) | `.\.venv\Scripts\python.exe -m pytest tests/unit` |
| Tests with coverage | `.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing` |
| Lint | `.\.venv\Scripts\python.exe -m ruff check .` |
| Lint + autofix | `.\.venv\Scripts\python.exe -m ruff check . --fix` |
| Format | `.\.venv\Scripts\python.exe -m ruff format .` |
| Format check | `.\.venv\Scripts\python.exe -m ruff format --check .` |
| Type check | `.\.venv\Scripts\python.exe -m mypy` |
| Golden eval (offline + reference) | `.\.venv\Scripts\python.exe -m tests.eval.runner --reference --report tests/eval/eval_report.json` |
| Golden eval (offline fast) | `.\.venv\Scripts\python.exe -m tests.eval.runner` |
| Live integration check | `.\.venv\Scripts\python.exe scripts\integration_check.py` (optional `--real-bundle`) |
| Pre-commit (optional) | `.\.venv\Scripts\pre-commit.exe install` then `run --all-files` |
| CLI version | `.\.venv\Scripts\virtual-ca.exe --version` |

## Repository layout

```text
virtual-ca/
├── ARCHITECTURE.md          # authoritative v3.2 design contract (do not silently diverge)
├── PROPOSAL.md              # v3.2 implementation blueprint (phase plan, eval, walkthroughs)
├── AGENTS.md                # this file — keep updated
├── README.md
├── pyproject.toml           # packaging + ruff/mypy/pytest/coverage settings
├── .env.example             # documented env vars; copy to .env
├── .gitignore               # ignores .env, .venv, .local_kb, data/examples/* (except README)
├── .editorconfig
├── .pre-commit-config.yaml
├── .python-version
├── .github/workflows/ci.yml
├── data/examples/           # offline post-Docling bundles (content git-ignored)
├── scripts/                 # integration_check.py (live gateway + optional real bundle),
│                            # learn_reference_bundle.py, probe_reference_bundle.py
├── src/virtual_ca/
│   ├── __init__.py          # `__version__`
│   ├── py.typed
│   ├── cli.py               # learn <bundle> [--statute] [--llm off|auto|full] [--force]
│   │                        # [--dry-run] [--limit-sections N] [--report PATH];
│   │                        # query/ask/chat/stats; review [--json]; version (Phase 5 ✅)
│   ├── app.py               # VirtualCA facade (.learn/.query/.ask/.session/.stats) (Phase 5 ✅)
│   ├── config.py            # pydantic-settings, all v3.2 envs (Phase 1 ✅; v3.2 local-only)
│   ├── models.py            # SourceDocument/Table, Chunk, Graph, Applicability, MemoryNote,
│   │                        # Query/Answer/Verification, STM, registry/ledger (Phase 1/5 ✅)
│   ├── clients/             # embeddings.py, llm.py + _http.py retry helper (Phase 2 ✅)
│   ├── prompts/             # registry.py (versioned templates + SHA-256 hashes),
│   │                        # learning.py (3 learning prompts) (Phase 4 ✅),
│   │                        # serving.py (3 serving prompts; 6 total) (Phase 5 ✅)
│   ├── documents/           # loader.py, formats.py, furniture.py, tables.py,
│   │                        # segmentation.py (Phase 2 ✅); normalize.py (UID scheme),
│   │                        # mapping_tables.py (row state machine, column roles) (Phase 3 ✅)
│   ├── learning/            # agent.py, extractors.py, chunks.py, committer.py (Phase 3 ✅);
│   │                        # proposals.py, enrichment.py, validator.py (Phase 4 ✅)
│   ├── serving/             # analyzer.py, rrf.py, retrieval.py, stm.py, tools.py,
│   │                        # verifier.py, context.py, agent.py (Phase 5 ✅)
│   └── storage/             # protocols.py, factory.py (Phase 1 ✅; local-only in v3.2)
│       └── local/           # chroma.py, networkx.py (atomic graph.json), sqlite_db.py, fts.py,
│                            # registry.py, ledger.py, llm_cache.py, sessions.py (Phase 1/5 ✅)
└── tests/
    ├── contracts/           # backend-agnostic contract suites (Phase 1 ✅)
    ├── unit/                # offline tests: config, models, prompts, storage contracts/
    │                        # persistence/factory, clients (MockTransport), documents (loader/
    │                        # formats/furniture/tables/normalize/mapping-tables/segmentation),
    │                        # learning (extractors/validator/proposal gates/agent/enrichment/
    │                        # helpers), serving (analyzer/rrf/context/retrieval/tools/stm/
    │                        # verifier/agent/cli/app), cli (learn/review), integration script
    ├── integration/         # env-gated live smoke (VIRTUAL_CA_LIVE=1) + skipped-if-absent
    │                        # reference-bundle regression (Phase 2 loads + Phase 3 learn +
    │                        # Phase 4 auto dry-run limited + Phase 6 reference golden eval)
    ├── fixtures/            # tracked synthetic Docling/wrapped/Markdown fixtures + metadata.json
    │                        # + mapping-glitch and hierarchy fixtures (Phase 3)
    └── eval/                # golden retrieval eval (34 synthetic + 27 reference queries),
                             # multi-turn scripts, learning/table eval, runner, eval_report.json
```

## Configuration rules

- **No hardcoded URLs or credentials anywhere in code.** Everything comes from env vars / `.env`
  through `virtual_ca.config` (pydantic-settings, added in Phase 1). `.env.example` is the canonical
  list of variable names and safe defaults. **No `DOCLING_*` variables** — Docling is not called.
- `.env` is git-ignored and holds `EMBEDDING_API_KEY` (barsana gateway key). Never print, log,
  echo, or commit the key.
- Normalize duplicate slashes in configured URLs in the config layer.
- `EMBEDDING_API_KEY` is sent as `Authorization: Bearer <key>` to **both** embeddings and LLM.
  `LLM_API_KEY` (optional) overrides it for LLM calls when non-empty.
- Embeddings: `EMBEDDING_API_URL=http://barsana/gomodel/v1/embeddings`, model
  `qwen3-embedding-4b`, 2,560 dims validated per response. Query embedding uses Qwen3
  instruction-aware format (`Instruct: <EMBEDDING_QUERY_INSTRUCTION>\nQuery: <query>`); documents
  embed `context_header + title + statute_code + markdown_content` without instruction
  (contextual retrieval header; deterministic template fallback when LLM off).
- LLM: `LLM_BASE_URL=http://barsana/gomodel/v1`, model `qwen3.8-flash-next`, OpenAI-compatible
  `/chat/completions`. Responses include `content` and `reasoning_content` — never store or return
  reasoning traces as memory/answer; handle empty `content` (token budget). Use structured/JSON
  output + Pydantic validation; cache LLM calls by SHA-256 of `(model, prompt_version, request)`.
  `LLM_MAX_CALLS_PER_DOC=1500` learning budget; `LEARN_LLM_MODE=auto`; STM config `STM_MAX_TURNS=8`,
  `STM_SUMMARY_TRIGGER=12`, `STM_DB_PATH=./.local_kb/sessions.db`, `STM_TTL_HOURS=72`.
- Storage is always all-local embedded under `LOCAL_KB_DIR` (Chroma `chroma/`, `graph.json`,
  `fts.db`, `sessions.db`). There are **no** `STORAGE_BACKEND`, `DATABASE_URL`, or `POSTGRES_*`
  settings; stale values for those removed variables are ignored (`extra="ignore"`).

## Design invariants (from ARCHITECTURE.md v3.2 — do not violate)

- **Offline document side:** no Docling HTTP calls, no async task polling, no multipart PDF upload.
  Accept offline post-Docling bundles: raw `DoclingDocument` JSON, docling-serve-style wrapped
  result (`document.json_content`/`md_content`), and Markdown-only fallback; optional
  `metadata.json`; ignore images/artifacts. Fingerprint source bytes with SHA-256 for dedup.
- **Two-part agent:** `learning/` writes long-term memory; `serving/` reads it. No cross-layer
  imports from `storage/` into learning/serving logic; both depend only on Protocols
  (`VectorStore`, `GraphStore`, `FTSStore`, plus registry/ledger/`SessionStore`).
- **Deterministic-first, LLM-validated:** deterministic parsers own structure/facts. Every LLM
  proposal must pass Pydantic schema validation, label/edge-type whitelist, UID resolution against
  the registry, evidence-quote verification (quote must exist in the referenced source block), and
  numeric check for table facts before commit. Rejected proposals are logged. LLM never invents
  arbitrary UIDs/citations.
- **Prompt budget (6 prompts total):**
  - Learning: `table_classifier_v1` (batched ≤ 10 tables/call, first 2–3 rows + heading only),
    `table_facts_v1` (rate/slab/compliance/form tables), `section_enricher_v1` (**one unified
    structured call per Section**: contextual header + applicability + concepts + implicit links +
    summary + evidence). **No `faq` / `concept_note` generation in v1**; no separate
    context-header/applicability/concept/linker prompts. `structure_repair_v1` deferred until
    golden eval requires it. Budget: `LLM_MAX_CALLS_PER_DOC=1500`
    (`effective = max(cap, sections + tables + 50)`); hard stop + resumable ledger; cached.
  - Serving: `serving_agent_system_v1` (handles reference resolution + planning + tool choice +
    grounded answer in one reasoning call; tool continuation up to `SERVING_MAX_TOOL_CALLS=4`),
    `session_updater_v1` (single post-turn call: profile slot deltas + rolling summary),
    `answer_repair_v1` (**only** after a hard deterministic verifier failure, once). No separate
    `query_planner_v1`, `reference_resolver_v1`, `slot_extractor_v1` prompts. Hot path = 1–2 LLM
    calls; citation extraction and verification are pure Python.
- **UID scheme:** deterministic `{STATUTE}:{TYPE}:{NORMALIZED_ID}`
  (e.g. `ITA_2025:SEC:80C`, `ITA_2025:SUB:2-1`, `ITA_2025:PROV:123-2`, `ITR_2026:RULE:5`,
  `ITA_2025:FORM:3CD`, `ITA_2025:CH:III`, `ITA_2025:SCH:XV`, `ITA_2025:MEM:SEC-2-summary`;
  global concepts `CONCEPT:<slug>`). Statute codes: `ITA_2025`, `ITR_2026`, `ITA_1961`, `ITR_1962`
  (CLI `--statute` override). All vertex/edge upserts idempotent; re-learning unchanged bundle is
  a no-op (cache document hash + model/prompt versions + LLM cache).
- **All-local embedded LTM (sole backend):** Chroma `PersistentClient(path=LOCAL_KB_DIR/"chroma")`
  / `EphemeralClient()` in tests; always pass precomputed 2,560-dim embeddings (never Chroma
  default EF). NetworkX `MultiDiGraph` persisted atomically to `LOCAL_KB_DIR/"graph.json"` via
  `nx.node_link_data` / `nx.node_link_graph` (pass `edges="edges"` explicitly; NetworkX 3.4+ uses
  `edges`, not `links`). SQLite `FTS5` in `LOCAL_KB_DIR/"fts.db"` for BM25 + canonical chunks +
  registry/ledger/LLM cache tables; STM in `LOCAL_KB_DIR/"sessions.db"` via `SessionStore`.
  No Postgres/AGE/pgvector, Docker assets, database server, or serving daemon; everything runs
  in-process in the CLI/library. The storage Protocols stay the only storage boundary, but no
  external-database adapter is part of the design.
- **Graph schema:** vertices `Statute`, `Chapter`, `Section`, `SubSection` (`kind` ∈ `sub_section |
  proviso | explanation | clause`), `Rule`, `Form`, `CircularOrNotification`, `Schedule`,
  `Concept`, `MemoryNote` (`kind` ∈ `summary | mapping_explanation | table_fact`); edges `ENACTS`,
  `CONTAINS`, `MAPS_FROM`, `IMPLEMENTED_BY`, `PRESCRIBES`, `CROSS_REFERENCES`, `AMENDED_BY` +
  `APPLIES_TO`, `SUMMARIZES`, `TAGGED_WITH`, `RELATES_TO`. Provenance attrs: `stub`,
  `has_full_text`, `method` (`deterministic`|`llm`), `confidence`, `learn_run_id`, `model`,
  `prompt_version`, `evidence`, `source_doc_id`, `source_page`.
- **Mappings:** `MAPS_FROM` direction is **new → old** (`ITA_2025` → `ITA_1961`);
  `mapping_type` ∈ `direct | split | merged | new | omitted`; clause-level old refs
  (`10(10D)`) normalize to base section with `raw_reference`. Only `comparative_mapping_table`
  (column roles from `table_classifier_v1` / deterministic schema) feeds `MAPS_FROM`; body tables
  are chunk context / `table_fact` notes; degraded/rotated tables excluded & flagged.
- **Smart loading & segmentation:** reading order from `body.children`; labels advisory (`code` is
  prose; `section_header` unreliable); strip embedded running headers/footers; grids from
  `table_cells` offsets/spans; `last_known_headers` + cross-page blank-cell carry-over; run-in
  section splitter using monotonic section numbers + title-before-number pattern; provisos and
  explanations split into child `SubSection` units (`kind`); cleaned Markdown built from JSON.
- **Small-to-Big hydration:** child units (sub-section/proviso/explanation/clause) are indexed for
  precision, but when a child is retrieved or fetched via `get_chunk`, **auto-hydrate parent
  Section/SubSection + sibling provisos/explanations** (deduped, budget-capped) before context
  reaches the Serving Agent. Never hand a naked proviso to the agent.
- **Long-term memory:** unified retrieval units in `statutory_chunks` (`uid` PK, `entity_type` ∈
  `section | subsection | proviso | explanation | rule | form | circular | notification |
  schedule | table_fact | memory_note`; `metadata` JSON with `context_header`, `parent_uid`,
  `hierarchy_path`, `has_full_text`, mapping info, `source_uids`, `memory_kind`, applicability
  JSON + boolean flags, method/confidence). `MemoryNote` kinds v1: `summary`,
  `mapping_explanation`, `table_fact` (no `concept_note`/`faq` chunks). Embedding text =
  `context_header + title + statute_code + markdown_content`.
- **Recall-safe filtering:** hard vector/FTS pre-filters ONLY on deterministic metadata
  (`statute_code`, `entity_type`, `doc_id`). Applicability (`regime`, `taxpayer_categories`,
  `assessment_year`) is stored as boolean flags (`applies_individual`, `applies_huf`,
  `applies_firm`, `applies_llp`, `applies_company`, `applies_trust`, `applies_aop_boi`,
  `applies_non_resident`, `applies_unspecified`, `applies_old_regime`, `applies_new_regime`,
  `applies_regime_both`) and applied as a **post-retrieval soft boost** in RRF/authority reranking
  — never a hard LLM-derived filter.
- **Serving:** deterministic prep (citation extraction + baseline retrieval seed + STM prompt) →
  `serving_agent_system_v1` with tools `resolve_mapping`, `get_section_neighborhood`,
  `hybrid_search`, `get_chunk` (1–2 calls typical, ≤ 4 tool continuations) → RRF (k=60) + soft
  applicability boost + 1-hop expansion + small-to-big hydration + authority order **Current Act
  (2025/2026) → Mapped Prior Act (1961/1962) → Rules → Forms → Circulars/Notifications →
  Schedules/Remarks → Memory notes**; provenance on every block. `query` = context blocks only;
  `ask`/`chat` = grounded answer + `[uid]` citations.
- **Deterministic self-verification gate (no LLM):** (1) every `[uid]` must exist in
  retrieved/hydrated/1-hop-expanded context blocks; (2) plain-text statutory mentions must be in
  the union of context-block UIDs, 1-hop graph neighbors (including stubs), or identifiers/numbers
  appearing verbatim in retrieved context text — else hard fail; (3) `MAPS_FROM` split/merged/
  omitted mapping status must be stated when discussed — else hard fail; (4) reliance on stub
  (`has_full_text=false`) must be disclosed as full text not loaded — else hard fail; (5) legal
  claims need ≥ 1 citation else refuse; (6) no `reasoning_content` leakage. Hard failure ⇒
  `answer_repair_v1` once; still failing ⇒ best effort + warnings + `VerificationReport`.
- **STM layers:** Taxpayer Profile slots (`assessee_type`, `tax_regime`, `assessment_year`,
  `residential_status`, `extras` + provenance/evidence/history), Active Legal Context
  (`active_uids`, `active_section`, `active_mapping`, `last_provisos`, `recent_topic`),
  Conversation Buffer (`STM_MAX_TURNS=8`) + rolling summary (`STM_SUMMARY_TRIGGER=12`, produced by
  the same post-turn `session_updater_v1`). Session isolation, TTL, `--reset-session`.
- **Stub awareness:** un-ingested targets (`ITA_1961`, `ITR_2026`, forms/rules) are stub nodes
  (`stub=true`, `has_full_text=false`); all tools/metadata expose `has_full_text`; agent must
  state *"Mapped from 1961 Act Section X (full 1961 statutory text not yet loaded in KB)"* rather
  than filling prior-law content from pretraining.
- **MVP-first delivery:** Phases 1→2→3→lean 4→lean 5 give `learn --llm auto` + `chat` end-to-end on
  `ITA_2025` (~8–10 dev-days). `structure_repair_v1` is deferred until local golden eval reaches
  **Hit@8 ≥ 0.90**. Storage stays all-local embedded (no Postgres/AGE/pgvector phase).

## Code conventions

- Python 3.10 syntax (`X | None`, built-in generics); `from __future__ import annotations`.
- Full type hints; mypy runs in `strict` mode over `src/`. Keep third-party untyped imports in
  `[[tool.mypy.overrides]]`.
- Async HTTP via `httpx.AsyncClient`; no blocking network calls in async paths.
- Pydantic v2 models for config, LLM I/O schemas, and data contracts; storage adapters speak the
  Pydantic contract models (converting to/from backend formats internally); protocols are typed
  with Pydantic models rather than untyped dicts.
- Library code logs via `logging`; no `print` except CLI output.
- Ruff rules include `E,F,W,I,N,B,UP,C4,SIM,ASYNC,RUF,PT`; line length 100; format on save.
- Keep modules small and aligned with the layout above; avoid cross-layer imports.

## Testing conventions

- Unit tests are fully offline and fast: `chromadb.EphemeralClient()`, in-memory NetworkX,
  SQLite `:memory:`, `httpx.MockTransport` for embedding + LLM clients, fake embedder/LLM, temp dirs.
- Storage contract suites live in `tests/contracts/` (backend-agnostic mixins) with concrete local
  adapter subclasses under `tests/unit/storage/`; every adapter must pass the same mixins.
  Contract conventions: search `score` is higher-is-better (vector = cosine
  similarity, FTS = negated BM25); `HardFilters` accepts only `statute_code`/`entity_type`/
  `doc_id`; edge identity = `(source, target, edge_type, resolved_key)` where an explicit `key`
  discriminates parallel edges and the default key (the edge type) replaces on re-upsert;
  Chroma `EphemeralClient` instances share one in-process system, so each test store needs a
  unique collection name; never pass `None`-valued metadata keys to Chroma (scalar-only).
- LLM tests must cover: JSON mode, `reasoning_content` + empty content handling, retry/backoff,
  prompt cache hits, tool-call parsing/validation, table-classifier batching (≤ 10), learning
  budget cap, proposal validator rejections (bad schema, disallowed label, unknown UID, missing/
  false evidence quote, mismatched numeric fact), and grounded answer citation enforcement.
- Serving tests must cover: deterministic verifier (strict `[uid]`, union-based plain-text mention
  check including verbatim context text & 1-hop stub nodes, mapping flags, stub disclosure,
  refusal), repair only on hard failure, Small-to-Big hydration (proviso hit returns parent +
  siblings), soft applicability boost with hard filters only on deterministic keys, STM slot
  extraction/override/evidence, working-memory "second proviso" resolution, rolling summary via
  `session_updater_v1`, session isolation/TTL, and hot-path LLM call count ≤ 2 on scripted turns.
- Mark external-service tests `@pytest.mark.integration`; live `barsana` calls also
  `@pytest.mark.live`.
- Required coverage areas: bundle loader variants, table classification/multi-page stitching,
  section splitting, proviso/explanation segmentation, cross-reference extraction, mapping-type
  derivation, RRF scoring + soft boost, idempotent upserts, authority ordering/provenance, memory
  notes (`summary`/`mapping_explanation`/`table_fact`) + concept tagging, golden eval (Hit@8 ≥
  0.90 release gate), reference-bundle regression (910 pages, 303 tables, 29 mapping
  tables, 43 degraded, 536/536 sections or reported misses).
- Do not bake real API keys into tests; read from env and skip live tests when absent.

## Data handling

- Offline post-Docling bundles for local runs: `data/examples/` (content git-ignored). Never commit
  large bundles/artifacts.
- Synthetic Docling JSON fixtures: `tests/fixtures/` (tracked).
- Local runtime artifacts: `.local_kb/` (git-ignored; embedded Chroma dir, `graph.json`,
  `fts.db` incl. chunks/registry/ledger/LLM cache, `sessions.db`). No external DB or Docker
  volumes are used.

## Reference dataset notes — `data/examples/income-tax-act-2025-india/`

Docling pre-processed output bundle for ICAI **Income Tax Act, 2025** (2nd ed., March 2026, amended
by Finance Act, 2026; Act 30 of 2025; in force 1-Apr-2026). Git-ignored; 253.9 MB total.

- Files: `Income-Tax-Act-2025.json` (17.3 MB, raw **DoclingDocument v1.12.0**, 910 pages, 4,328
  texts, 303 tables, 10 pictures, 42 groups), `.md` (2.78 MB, 10,304 lines), `.html`, `.doctags`,
  `.dclx` (zip: `document.xml` + assets), `artifacts/` (910 page PNGs + 10 images).
  No original PDF present. `origin.filename = "Income-Tax-Act-2025.pdf"`.
- **Statute code:** `ITA_2025`; `effective_from = 2026-04-01`.
- **Offline import:** loader accepts raw `DoclingDocument` OR wrapped `document.json_content`;
  compute document SHA-256 from bundle/source bytes; physical `prov.page_no` is 1-based PDF page.
- **Tables (303):**
  - PDF pp. 12–40 (tables 1–29, after cover table 0): clean 4-column **section mapping**
    (`Section No. | Chapter/title | Page No. | Parallel Section(s) of Income-tax Act, 1961`),
    covering 2025 sections 1–536 → 1961 sections. Header banner+header rows repeat on every page.
    Row types: chapter bands (`[1-3]` + `CHAPTER I-...`), sub-heading bands (`[123-137]` / `A. ...` /
    `1. Registration` — NOT chapters/sections), section rows (incl. `123 [Read with Schedule XV]`),
    continuation rows with blank leading cells + extra 1961 sections (rowspans and page carry-over:
    table 29 starts with orphan continuation rows for section 532 from table 28 → forward-fill state
    across tables/pages is mandatory). Old-section cells may contain multiple space/comma/"and"/range
    refs (`9 9A`, `10(10A)`, `166 167`, `11, 12 12A and 139`, `115TD to 115TF`). Known extraction
    glitches to repair in normalization: merged `13 14`, bracket wrap `45 [Read with Schedule` +
    `XIII] 46`, `55 [Read with Schedule` + `XIV]`, trailing-dot section numbers (`1.`).
  - PDF pp. 41–83 (tables 30–72, then t73 starts p89): **Schedule mapping tables are printed
    rotated 90°** and Docling did NOT deskew; extraction is garbled (3–11 columns, scrambled word
    order, mixed cells; confirmed against page images, e.g. p. 42). Exclude from section
    `MAPS_FROM` parsing via header/shape classifier; flag `quality: degraded`; optional LLM
    classification but never invent mappings. Schedule mapping isn't required for graph edges.
  - PDF pp. 89–905 (tables 73–302): 230 body/schedule tables (rule/form tables, rates, lists);
    keep schema-agnostic (attach rendered table Markdown to enclosing section/schedule chunk) —
    only tables matching the known mapping schema produce `MAPS_FROM` edges.
- **Text/segmentation findings:**
  - Section headings are **run-in**, not `section_header` labels: body blocks contain title before
    number, e.g. `"Short title, extent and commencement. 1. (1) This Act..."`, `"Definitions. 2. ..."`,
    `"Deductions to be made in computing total income. 122. (1) ..."`. Only 189 `section_header`
    items exist (mostly cover/TOC/chapter/`Table`). Section 2 spans PDF pp. 84–111; section 3 starts
    mid-block on p. 111. A deterministic section splitter keyed on monotonic section numbers
    (1..536) + title-before-number pattern is needed (simple `N. (1)` regex only finds ~321).
  - 490 prose blocks are mislabeled `code` (rendered as ``` fences in MD); treat both `text` and
    `code` labels as prose and build cleaned chunk Markdown from JSON, not the raw `.md`.
  - Running headers/footers leak into body blocks (`Direct Taxes Committee` ×825, `[Sec a-b]` ×597,
    `CH. ...` ×302, `Income-tax Act, 2025 [Sec ...]` ×219, standalone page numbers). Strip via
    regex in addition to ignoring `page_header`/`page_footer` labels.
  - Footnotes are mostly `list_item`/`text` items like `"15 Rule 163, Income Tax Rules, 2026."` and
    `"16 Substituted by the Finance Act, 2026, w.e.f. 1-4-2026..."` → feed `IMPLEMENTED_BY`,
    `PRESCRIBES`, `AMENDED_BY` extraction.
  - Minor encoding: 3 U+FFFD chars in MD (formula fractions); prose itself is clean UTF-8.
  - Use `body.children` refs for reading order (not raw array order); resolve `#/texts/N`,
    `#/tables/N`, `#/groups/N`; strip `![Image](artifacts/...)` refs.
- **Schedules:** 16 `SCHEDULE` headings in body (from `SCHEDULE I [See section 9(12)]` etc.);
  chunk/attach as statutory units (`entity_type=schedule`, optional `Schedule` vertex).

## Progress log

- **2026-12-17 — Phase 0 bootstrap complete**
  - Created Hatchling `pyproject.toml` (deps: chromadb, httpx, networkx, pydantic,
    pydantic-settings; extras `dev`, `postgres`; ruff/mypy/pytest/coverage config; console script
    `virtual-ca = virtual_ca.cli:main`).
  - Added `.env.example`, `.gitignore`, `.editorconfig`, `.python-version`,
    `.pre-commit-config.yaml`, `.github/workflows/ci.yml`, `README.md`, `AGENTS.md`.
  - Scaffolded `src/virtual_ca/` package with subpackages, `py.typed`, minimal CLI stub, bootstrap
    smoke test, `tests/{unit,integration,fixtures}`, `data/examples/`, `scripts/`, `docker/`.
  - Synced local `.env` (git-ignored) with `.env.example` keys while preserving
    `EMBEDDING_API_KEY`; installed `.venv` editable with `[dev,postgres]` (chromadb 1.5.9,
    networkx 3.4.2, httpx 0.29.0, pydantic 2.14.4, pydantic-settings 2.15.0, psycopg 3.3.10,
    pgvector 0.5.1, pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.7, mypy 1.20.2, pre-commit 4.6.2).
  - Tooling verified green: `ruff check .`, `ruff format --check .`, `mypy`, `pytest` (3 smoke
    tests), `virtual-ca --version` → `virtual-ca 0.1.0`.
  - Inspected `data/examples/income-tax-act-2025-india/` bundle; recorded **Reference dataset
    notes** above.
- **2026-12-17 — Architecture v2 (offline Learning + Serving)**
  - Rewrote `ARCHITECTURE.md` to v2: offline post-Docling bundle contract (raw DoclingDocument /
    wrapped result / Markdown fallback / optional `metadata.json`), smart loader & table
    classification, deterministic-first + LLM-validated **Learning Agent** with long-term memory
    (`Concept`, `MemoryNote`, `SUMMARIZES`/`TAGGED_WITH`/`RELATES_TO`), **Serving Agent** with
    hybrid retrieval + grounded `ask`, unified `statutory_chunks` table for chunks + memory notes
    (`metadata jsonb`), documents table without Docling task id, LLM gateway contract.
  - Removed all `DOCLING_*` configuration and Docling Serve references; added `DOCUMENTS_DIR` and
    `LLM_*` variables (`LLM_BASE_URL`, `LLM_MODEL=qwen3.8-flash-next`, `LLM_API_KEY` fallback to
    `EMBEDDING_API_KEY`, timeouts/retries/cache/concurrency/min-confidence, `CONTEXT_MAX_CHARS`,
    `SERVING_MAX_TOOL_CALLS`); synced local `.env`.
  - Live-probed barsana LLM: `qwen3.8-flash-next` chat completion + JSON mode work; model metadata
    reports 262,144 context, 32,768 max output, function calling/reasoning/structured output;
    response carries `reasoning_content` alongside `content`.
  - Renamed package placeholders `ingestion/` → `learning/`, `retrieval/` → `serving/`; added
    `documents/`; updated `README.md`, `data/examples/README.md`, `docker/README.md`, `AGENTS.md`.
- **2026-12-17 — Proposal v3 → v3.1 review fixes adopted; renamed to `PROPOSAL.md`**
  - Added proposal v3 (now `PROPOSAL.md`, renamed from `PRAPOSAL.md`): two-stage offline loader +
    LLM table/format taxonomy, contextual retrieval headers, applicability metadata + `APPLIES_TO`,
    hierarchical legal chunking, STM (taxpayer profile slots, working memory, conversation buffer
    + rolling summary), agentic Serving loop with `resolve_mapping` /
    `get_section_neighborhood` / `hybrid_search` tools + verification, testing/eval, cost/privacy,
    risks, walkthroughs.
  - Accepted six engineering review fixes as **v3.1** and folded them into `ARCHITECTURE.md` v3.1:
    1. Collapsed learning prompts to 3 (`table_classifier_v1`, `table_facts_v1`, unified
       `section_enricher_v1`); dropped `faq`/`concept_note` generation in v1; deferred
       `structure_repair_v1`; `LLM_MAX_CALLS_PER_DOC=1500` (scales with sections+tables).
    2. Hard filters only on deterministic metadata (`statute_code`, `entity_type`, `doc_id`);
       applicability stored as boolean flags and applied as post-RRF soft boost.
    3. Serving hot path 1–2 LLM calls: deleted planner/resolver prompts; reference resolution +
       tool choice inside `serving_agent_system_v1`; deterministic verification in Python;
       `answer_repair_v1` only on hard failure; single post-turn `session_updater_v1`.
    4. Small-to-Big hydration: child units indexed; parent section/sub-section + sibling
       provisos/explanations auto-hydrated before context reaches the agent.
    5. Verification union rule: strict `[uid]` check; plain-text mentions validated against union
       of context UIDs, 1-hop graph nodes (incl. stubs), and identifiers verbatim in context text.
    6. Stub awareness: `has_full_text=false` exposed by tools/context; missing prior-law text must
       be disclosed, never filled from pretraining.
  - Removed duplicate `entity_type` metadata key in proposal; added v3.1 env vars to `.env.example`
    and synced `.env` (`LLM_MAX_CALLS_PER_DOC=1500`, `LEARN_LLM_MODE=auto`, `STM_MAX_TURNS=8`,
    `STM_SUMMARY_TRIGGER=12`, `STM_DB_PATH=./.local_kb/sessions.db`, `STM_TTL_HOURS=72`).
  - Delivery re-ordered MVP-first: Phases 1–5 give `learn --llm auto` + `chat` end-to-end (~8–10
    dev-days); Phase 6 golden eval (Hit@8 ≥ 0.90 gate); Phase 7 Postgres/AGE deferred behind gate.
  - Prompt inventory now **6 prompts total** (3 learning + serving agent + session updater +
    conditional repair). `AGENTS.md`, `README.md`, `ARCHITECTURE.md`, `PROPOSAL.md` reconciled.
- **2026-12-17 — Phase 1 (Foundation) complete**
  - `config.py`: pydantic-settings with all 41 v3.1 env vars; URL slash normalization; `SecretStr`
    for API keys/DSN; `LLM_API_KEY` falls back to `EMBEDDING_API_KEY`; `DATABASE_URL` required
    only for postgres; cross-field checks (STM trigger ≥ turns, pool min/max); path helpers.
  - `models.py`: controlled vocabularies + `SourceDocument`/`SourceBlock`/`TableData`/
    `TableManifest`, `Chunk`/`ChunkMetadata` (12 applicability boolean flags synced from
    `Applicability`), `MemoryNote` (+ `to_chunk()`), graph `GraphNode`/`GraphEdge` (resolved-key
    identity)/`GraphSubgraph`, `HardFilters` (deterministic keys only), `ContextBlock`/
    `QueryRequest`/`QueryResult`/`Citation`/`VerificationReport`/`Answer`, STM (`ProfileSlot`+
    history, `TaxpayerProfile`, `ActiveLegalContext`, `ConversationTurn`, `SessionState` with TTL),
    registry/ledger (`DocumentRecord`, `LearningRun`, `LearningItem`, `ReviewItem`, `LLMCacheEntry`).
  - `storage/protocols.py`: `VectorStore`, `GraphStore` (1–2 hop neighbors, edge identity
    `(source,target,type,key)` with default key = edge type), `FTSStore`, `DocumentRegistry`
    (SHA-256 dedup), `LearningLedger` (runs/items/review queue), `LLMCache`, `SessionStore`
    (TTL-aware load + prune); all scores higher-is-better.
  - Local adapters: `chroma.py` (cosine, precomputed 2,560-dim vectors, scalar metadata + hard
    filters, `close()`), `networkx.py` (atomic `graph.json` via temp file + `os.replace`,
    `edges="edges"` node-link format, `GraphPersistenceError`), `sqlite_db.py` (shared connection
    + WAL + idempotent schema), `fts.py` (FTS5 `unicode61 remove_diacritics 2`, operator-safe
    query sanitizer, BM25 negated to higher-is-better, canonical `chunks` table for hydration),
    `registry.py`/`ledger.py`/`llm_cache.py`/`sessions.py`; `factory.py` (`create_storage` /
    `create_local_storage`; postgres → `NotImplementedError` until Phase 7).
  - Tests: 132 green; backend-agnostic contract suites in `tests/contracts/` with local concrete
    subclasses (Postgres parity reuse); persistence tests (graph.json atomic layout, SQLite +
    Chroma reopen); config/models tests. `ruff check`, `ruff format --check`, `mypy` clean;
    coverage 95% (Phase 1 modules 84–100%).
- **2026-12-17 — Phase 2 (Clients + Offline Smart Loader) complete**
  - `clients/_http.py`: shared `post_json_with_retry` (retryable statuses {429,500,502,503,504},
    `Retry-After`-aware backoff with jitter, transport-error retries, bounded attempts) +
    `error_detail`/`backoff_delay` helpers.
  - `clients/embeddings.py`: `EmbeddingsClient` — batched (`EMBEDDING_BATCH_SIZE`), strict
    count + 2,560-dim + numeric validation per response, Qwen3 query format
    (`Instruct: <instruction>\nQuery: <q>`), Bearer auth from `EMBEDDING_API_KEY`, owned/injected
    `httpx.AsyncClient` lifecycle, typed errors (`EmbeddingsHTTPStatusError` /
    `EmbeddingsTransportError` / `EmbeddingsResponseError`).
  - `clients/llm.py`: `LLMClient` — chat with JSON mode / JSON schema (`response_format`),
    tool-call parsing into validated `ToolCall` models, `reasoning_content` kept strictly
    separate from `content` (never returned as answer), empty-content budget retries raising
    `LLMEmptyContentError(reasoning=...)` on exhaustion, `LLM_CONCURRENCY` semaphore around
    network calls, temperature-0-only cache via `LLMCache` protocol (key = SHA-256 of
    canonical `{model, prompt_version, request}`), usage mapping incl.
    `prompt_tokens_details.cached_tokens`, `stats_calls/cache_hits/retries` + `reset_stats()`.
  - `documents/formats.py`: `detect_format` (raw Docling v1.x / wrapped / Markdown),
    `unwrap_docling` (bounded depth-5 recursive unwrap incl. JSON-string `json_content` +
    `md_content` extraction), `infer_metadata` (filename → origin.name → cover content, 4
    statute patterns), `load_metadata_json` (unknown keys stored in `BundleMetadata.extra`).
  - `documents/furniture.py`: reference-bundle patterns (`Direct Taxes Committee`,
    `[Sec ...]`, standalone `CH. ...`, `Income-tax Act, 2025 [Sec ...]` running titles),
    leading/trailing standalone page-number lines, page-number-only detection, Markdown
    image-ref stripping.
  - `documents/tables.py`: `build_grid` (prefers expanded `data.grid`; falls back to
    `data.table_cells` with span filling), `build_table_manifest` (shape, header rows via
    keyword/data-row heuristics, first 3 rows, column signature, caption/heading), deterministic
    `guess_classification` (mapping via caption/4-col shape, toc/rate/form keywords),
    `build_manifests(doc)` with nearest preceding text block as heading (caption label → caption).
  - `documents/segmentation.py`: baseline run-in splitter — title-before-number regex with
    `(1)`-or-capital lookahead, line-lead number-first regex for TOC/Markdown headings,
    banned-word title rejection (`section/rule/chapter/...` kills cross-reference phrases),
    no-title `N. (1)` fallback, greedy expected-sequence alignment (first in-position candidate
    wins; schedule-list/TOC noise skipped), duplicate/out-of-sequence + missing-coverage warnings.
  - `documents/loader.py`: `SourceBundleLoader` — `body.children` reading order with group
    recursion (Docling labels `form_area`/`list`/`key_value_area`), `seen` dedup by `self_ref`,
    picture refs silently ignored, `_is_table_item` by label or `data.grid`/`table_cells`
    (catches `document_index` tables), furniture strip + skip counters in `SourceDocument.warnings`,
    SHA-256 fingerprint → `doc_id = sha256[:16]`, page count = `len(pages)` else max prov page,
    sibling `.md` / wrapped `md_content` attachment, Markdown fallback (heading-led text blocks +
    pipe tables, no page numbers), directory dedup by SHA-256.
  - Fixtures (tracked, synthetic): `docling_sections.json` (shuffled `body.children` order,
    multi-page mapping tables with headerless continuation rows, furniture-labeled blocks,
    code-mislabeled prose, group + picture refs), `docling_wrapped.json` (string `json_content`
    + `md_content`), `markdown_only.md` (ATX headings + pipe table + image ref),
    `metadata.json` (with `custom_field` → `extra`).
  - Tests: 83 new (214 total, 2 live-skipped) — `MockTransport` client suites (JSON mode,
    `reasoning_content` separation, empty-content retry/exhaustion, tools round-trip +
    malformed args, cache hits/keys/temperature-0-only, 429+`Retry-After`, concurrency semaphore
    in-flight cap, usage mapping, stats reset, owned/injected close semantics) and documents
    suites (formats/unwrap/inference, furniture, loader reading-order/furniture/dedup/pages/
    markdown, grids/spans/manifests/classification, segmentation incl. duplicates, cross-ref
    rejection, non-monotonic, markdown fixture); `tests/integration/test_live_clients.py`
    (`VIRTUAL_CA_LIVE=1` gate — verified against barsana: 2,560-dim embeddings + LLM JSON mode)
    and `tests/integration/test_reference_bundle.py` (skipped-if-absent: 910 pages, 303/303
    tables, furniture residuals 0, baseline segmentation 468/536 first=1/last=536).
  - `scripts/probe_reference_bundle.py`: local regression probe (load/manifests/segmentation
    report). `ruff check`, `ruff format --check`, `mypy` strict clean; coverage 93% (Phase 2
    modules 81–100%).
- **2026-12-17 — Phase 3 (Deterministic Learning Core) complete**
  - `documents/normalize.py`: UID scheme + `parse_uid`/`make_uid`/`statute_uid`/`concept_uid`,
    citation normalization (strips `Section`/`Sec.`/`u/s`, dots/spaces/hyphens, keeps alpha
    suffixes), `section_key` ordering, `parse_old_section_cell` (comma/space/`and` refs,
    clause citations `10(10A)` → base + clause, same-base alpha-range expansion `115TD to
    115TF` bounded at 30).
  - `documents/mapping_tables.py`: `parse_mapping_tables` row state machine — banner/header
    rows skipped without breaking cross-table forward-fill, chapter bands (`[1-3]` +
    `CHAPTER I-PRELIMINARY` split across cells) feed `chapter_titles`, sub-heading bands
    (`A.`, `5. Violations`) reset state, bracket wraps (`45 [Read with Schedule` +
    `XIII] 46`; bare `XIV]`), merged `13 14` → two rows + warning, trailing-dot band numbers,
    blank-cell continuation accumulates old refs (orphan 532 across tables), mapping types
    (`direct`/`split`/`merged` via reverse old→new index/`new`), rotated/garbled tables
    flagged `degraded_unreadable`/`quality=degraded` and yield zero mappings.
  - `documents/segmentation.py` extended: `split_sub_units` (sub-section markers incl.
    `(1)(a)` sequences, `Provided (also|further) that`, `Explanation N.—`, clauses with
    container anchors; sentence-start prefix + capital/quote/paren lookahead guards reject
    `sub-section (2)`, `clause (a)`, `sub-sections (1) and (2)`, year parens `(2025)`),
    `detect_chapters`/`detect_schedules` (line-anchored roman spans), `span_text`
    (positional extraction). Title extraction: `(1)(a)` lookahead, `[Read with` lookahead,
    uppercase-suffix fallback for mid-sentence block starts, trailing non-letter rejection
    (`₹ 500` prose guard); banned-word list unchanged (all-words).
  - `learning/extractors.py`: `build_deterministic_graph` — Statute/Chapter/Section/
    SubSection/Schedule vertices with provenance, `ENACTS` (statute→chapter/schedule),
    `CONTAINS` (chapter→section, section→sub-unit, sub-unit→clause), `MAPS_FROM` new→old with
    1961 statute/section stubs (`mapping_type`, `raw_reference`, `remarks`, `evidence_source`),
    `CROSS_REFERENCES` (sections incl. hyphenated `80-IA` + cross-statute year suffix,
    `sub-section (n) [of section X]`, rules → `ITR_2026` stubs, `Form No.` → FORM stubs,
    `Schedule <roman>`; self-ref skip; 50-targets/section cap), footnote
    `IMPLEMENTED_BY` (Rule 163 → `ITR_2026:RULE` stub) and `AMENDED_BY` (Finance Act →
    `FA_<year>` statute stub with `w.e.f.` date normalization); edge identity dedup.
  - `learning/chunks.py`: `build_chunks` — section chunks (lead or full text, template
    context header, hierarchy path, mapping metadata, page ranges), child-unit chunks
    (subsection/proviso/explanation with `parent_uid`; clauses as subsection chunks),
    schedule chunks, bounded Markdown table attachments (`render_table_markdown`), uid dedup
    with warnings.
  - `learning/validator.py`: deterministic commit gate — UID format, node-label/edge-type
    whitelists, endpoint resolution, chunk parent links/entity types, evidence-quote
    verification against section/table-row/block registries (mapping evidence = exact
    `row N:` grid line).
  - `learning/committer.py` + `learning/agent.py`: `MemoryCommitter` (idempotent upserts,
    `force` = `delete_by_doc` reconcile), `LearningAgent.learn_document/learn_bundle`
    (registry SHA-256 skip → manifests → mapping parse → expected-sequence segmentation →
    chapters/schedules → sub-units → graph → chunks → validation → commit → ledger
    `LearningRun`/`LearningItem` summaries + rejects; `off`/`auto`(→off + warning)/`full`
    (NotImplementedError until Phase 4); `--dry-run` commits nothing).
  - `cli.py` rewritten: `virtual-ca learn <bundle> [--statute CODE] [--llm off|auto|full]
    [--force] [--dry-run]` + `version`/`--version` (storage closed by `main`).
  - Fixtures: `docling_mapping_glitches.json` (banner/header/bands, `13 14`, 45/55 bracket
    wraps, orphan 532 continuation across tables, rotated table), `docling_hierarchy.json`
    (chapter line, proviso/explanation/clause section, Rule/Finance-Act footnotes).
  - Tests: 39 new (253 total) — normalize, mapping state machine, sub-units/chapters/
    schedules/span_text, extractors (hierarchy/MAPS_FROM+xrefs+footnotes/stubs), validator
    (incl. `model_construct` invalid labels/types), agent end-to-end (graph/FTS/registry/
    ledger spot checks, idempotency unchanged-skip + force zero-net-change, dry-run, modes),
    CLI learn dry-run; reference-bundle regression extended: 536/536 mapping rows, 566
    `MAPS_FROM` edges, 43/43 degraded rotated tables, 493/536 body anchors (misses reported),
    ~3,900 chunks/~3,800 nodes/~6,100 edges, **0 rejected proposals**.
  - `scripts/learn_reference_bundle.py`: local learn regression probe (load + learn +
    idempotency). `ruff check`, `ruff format --check`, `mypy` strict clean; coverage 93%
    (Phase 3 modules 77–100%).
- **2026-12-17 — Architecture v3.2: all-local embedded storage only (Postgres/AGE/pgvector removed)**
  - Confirmed LTM needs only the embedded stack already implemented in Phase 1: ChromaDB
    (`PersistentClient`, precomputed 2,560-dim vectors), NetworkX `MultiDiGraph` → atomic
    `graph.json`, SQLite FTS5 + canonical chunks + registry/ledger/LLM cache (`fts.db`), SQLite
    STM (`sessions.db`) — all in-process under `LOCAL_KB_DIR`; no database server, Docker, or
    serving process.
  - `config.py`: removed `STORAGE_BACKEND`, `DATABASE_URL`, `POSTGRES_POOL_MIN_SIZE/MAX_SIZE`,
    `database_url_value`, and postgres/DSN cross-field validation. Legacy env vars are ignored
    by pydantic-settings (`extra="ignore"`).
  - `storage/factory.py`: `create_storage()` always builds the local stack; removed the
    `NotImplementedError` postgres branch. Deleted `storage/postgres/`.
  - `pyproject.toml`: dropped `postgres` optional extra (`psycopg`, `pgvector`) and their mypy
    overrides; description notes all-local embedded. `.env.example` dropped storage backend,
    `DATABASE_URL`, `POSTGRES_*`; `.gitignore` dropped Docker volume entries.
  - Tests updated: removed postgres config/factory tests; added stale-env-var ignore test;
    contract suite docstrings now "every adapter must pass this suite". Docs bumped to **v3.2**
    (`ARCHITECTURE.md`, `PROPOSAL.md`, `README.md`, this file); Phase 7 deleted (full = Phases
    1–6).
- **2026-12-17 — Phase 4: Lean Learning Agent + LTM Commit complete**
  - `prompts/`: registry (`PromptTemplate` name/version/SHA-256 hash; `registry_version`),
    learning prompts `table_classifier_v1` (batch ≤10), `table_facts_v1`, `section_enricher_v1`;
    combined `learning_prompts_version()` stored as run `prompt_version` (prompt edits invalidate
    unchanged-skip signatures; cache keys include full prompt payloads).
  - `learning/proposals.py`: strict Pydantic outputs (`ColumnRoles`,
    `TableClassificationProposal`/`TableClassifierResponse`, `ApplicabilityProposal`,
    `TableLinkProposal`, `TableFactProposal`/`TableFactsResponse`, `ConceptProposal`,
    `ImplicitLinkProposal`, `SectionEnrichmentResponse`) + `applicability_from_proposal`,
    `slugify`/`concept_slug`.
  - `learning/validator.py`: `ProposalValidator` gates — taxonomy/confidence/legal direction,
    distinct valid in-range column roles (mapping requires new_col+old_col), normalized evidence
    quotes (NFKC/whitespace/casefold, min 12 chars or source length), numeric grounding of table
    facts against cells/heading/caption, Rule/Form identifier normalization + source grounding,
    deterministic UID resolution for implicit links (free-form/unknown-statute/self rejected),
    concept UID validation in deterministic commit gate.
  - `documents/mapping_tables.py`: `_apply_column_roles` reorders grids into canonical
    `[new, title, page, old]` using validated LLM column roles before the row state machine.
  - `learning/enrichment.py`: `EnrichmentBudget` (non-cached calls only; `set_limit` exact
    effective budget; cache hits free), `LearningEnricher` stages with audit items/review queue:
    table classification batches updating manifests (low confidence keeps heuristic + review),
    table facts with 40-row chunking (numeric/evidence gates; `MemoryNote` table_fact +
    `SUMMARIZES` + `APPLIES_TO` facets; Rule/Form stub nodes + `SUMMARIZES` + `PRESCRIBES`),
    section enrichment (auto skips `<120` chars or short-title/commencement/repeal/savings
    titles; full enriches all; oversized text split at sub-unit boundaries and merged;
    context_header + applicability + concepts + implicit links + summary/mapping_explanation
    with `MemoryNote` nodes/edges, double evidence validation, reject/review logging),
    `merge_section_responses`, applicability facet concepts
    (`taxpayer-*`, `regime-*`, `assessment-year-*`, `tax-year-*`, `statute-year-*`),
    `effective_budget_limit`, `estimate_cost_usd`, `select_uncertain_tables`.
  - `learning/committer.py`: `embedding_text` (contextual header + title + statute + markdown),
    `l2_normalize`, slice-wise async embed→Chroma upsert (64 chunks), `delete_by_doc` vector
    reconciliation under `force`/signature-change, graceful embedding-failure warning.
  - `learning/agent.py`: `LearningAgent` modes off/auto/full, lazy/injected LLM + embeddings
    clients, signature skip (completed run + mode/model/prompt version match ⇒ 0 calls),
    re-learn reconciliation, budget exhaustion/partial run statuses + resumable cache,
    ledger token usage/cost/finish status, `limit_sections`, `LearningReport` extensions.
  - `cli.py`: `--llm` defaults to `LEARN_LLM_MODE`, `--limit-sections`, `--report` JSON,
    `review [--json]`; `learning/__init__.py` exports; `scripts/learn_reference_bundle.py`
    offline synthetic embedder + vector count checks.
  - Tests: +51 (301 total) — prompts registry, proposal schema/gate unit tests (bad schema/
    direction/roles/numeric/evidence/UID/link rules), enrichment helpers (batching selection,
    section split/merge, facets, cost/budget, embedding text/L2), enrichment end-to-end
    (auto/full modes, metadata/flags/notes/concepts/implicit links/applicability/PRESCRIBES,
    FTS+vector retrievability, unchanged skip + forced cache-only re-learn, dry-run parity,
    classifier batch ≤10, validation/low-confidence rejections + review queue, JSON/schema/LLM/
    embedding failure handling, budget exhaustion + cached resume, 40-row table chunking,
    link/fact gate failures), mapping column-role reorder, review CLI/report/limit flags;
    reference-bundle auto dry-run limited proves 233 tables in 24 batches + 3 sections on the
    real 910-page bundle. Live barsana checks passed (hierarchy fixture auto dry-run + committed
    vectors + unchanged skip; synthetic table doc: 2 classified, 5 facts, 4 links, 9 notes,
    0 rejects). `ruff`, format, `mypy` strict clean; **301 passed, 2 skipped**; coverage 92%.
- **2026-12-17 — Phase 5: Lean Serving + STM (MVP) complete**
  - `prompts/serving.py`: 3 serving prompts (6 prompt total) + `serving_prompts_version()`.
  - `serving/analyzer.py`: deterministic citation extraction (sections incl. subsections/clauses,
    rules, forms, schedules, AY/TY/FY, Finance Acts, circulars/notifications, Act references,
    working-memory ordinal provisos).
  - `serving/rrf.py`: RRF k=60 + multiplicative soft applicability boost (category/regime/AY);
    nothing hard-filtered on LLM-derived metadata.
  - `serving/context.py`: authority tier classification + assembly (authority order primary,
    relevance within tier, char budget), provenance rendering with untrusted delimiters, stub
    blocks (`has_full_text=false`).
  - `serving/retrieval.py`: `RetrievalEngine` hybrid vector+FTS with deterministic hard filters
    + embedding-failure degradation; citation/working-memory seeds; 1-hop expansion (mapping
    stubs, rules, forms, xrefs, memory notes, children); Small-to-Big hydration (child hits →
    parent + siblings via graph `CONTAINS`); bidirectional `resolve_mapping`; category-filtered
    `section_neighborhood`; trace incl. `ranked_uids`.
  - `serving/stm.py`: `STMService` sessions/TTL/reset, profile slots + controlled vocabulary +
    override history + regex fallback, evidence/confidence-gated updater validation, working
    memory (active UIDs/section/mapping/last_provisos/recent_topic), rolling summary trigger +
    deterministic fallback + buffer trimming, context formatting.
  - `serving/tools.py`: 4 strict tool schemas + Pydantic arg validation; compact block payloads
    always expose `has_full_text`; errors returned as payloads.
  - `serving/verifier.py`: strict `[uid]`, union-based plain-text mention verification, mapping
    flag (split/merged/omitted), stub disclosure, groundedness/refusal, no reasoning leakage,
    soft regime/AY/prior-law-only warnings.
  - `serving/agent.py`: `ServingAgent.query` (context-only, no LLM) + `ask` (bounded tool loop,
    single repair only on hard failure, post-turn single `session_updater_v1` + regex fallback,
    working-memory update, persist session); `models.Answer` gained `trace`/`stm_delta`.
  - `app.py`: `VirtualCA` facade; `cli.py`: `query`/`ask`/`chat`/`stats`; adapter helpers
    `entity_type_counts`/`label_counts`.
  - Tests: +64 (365 total, 2 live-skipped) — analyzer/rrf/context/retrieval/tools/stm/verifier/
    agent/cli/app + eval; coverage 90%. Golden eval `tests/eval/` 31 cases over 5 categories:
    **Hit@8 1.00, MRR 0.88** (gate ≥ 0.90). Live barsana check: 25 real embeddings, turn 1
    verified with 2 hot-path calls (tool + answer, 0 repairs), turn 2 second-proviso answered
    with 1 call via STM working memory, profile/turns/last_provisos persisted.
- **2026-12-17 — Phase 6: Evaluation, Hardening & Live Integration complete**
  - Expanded `tests/eval/`: 34 retrieval cases with `expected_pairs` mapping-pair recall,
    latency percentiles; 5 scripted multi-turn dialogues (10 turns) covering profile slots,
    second-proviso follow-up via working memory + tool `get_chunk`, split mapping/stub
    disclosure, slot override history, repair-once unknown citation, stub rule disclosure,
    rolling summary; 10 labeled table-classification cases; scripted Learning Agent job; 27
    reference-bundle queries (direct/split/merged/new mappings + direct lookups); metrics
    runner (`python -m tests.eval.runner [--reference] [--json] [--report PATH]`) and
    committed report `tests/eval/eval_report.json`.
  - Metrics achieved: synthetic retrieval **Hit@8 1.000 (34/34), MRR 0.919, mapping-pair
    recall 1.000 (9/9)**, query p50 ~17 ms; dialogues all 1.000 (verification, citation
    resolution 12/12, unsupported claims 0.000, mapping flags, stub disclosure, STM slots
    20/20, follow-up 1/1, hot path max 2 calls, 1 repair); table classification 10/10; learning
    4 scripted calls, 48/24 tokens, ~$0.000019, ~146 ms, 27 accepted/0 rejected/0 review,
    safety 1.000; reference bundle **Hit@8 1.000 (27/27), MRR 0.909, mapping-pair recall
    1.000 (17/17)**, p50 ~63 ms; all gates pass.
  - Tuning driven by reference eval failures: context selection by relevance before authority
    ordering with 6,000-char per-block cap (prevents long current-Act blocks starving prior-Act
    mapping stubs/rules/forms/notes); expansion edge decay + 15-per-source cap; title-overlap
    boost with define/repeal synonyms; FTS5 BM25 column weights (title 5, context_header 2,
    content 1); heuristic table classifier handles index vs toc, rate/slab cells and
    compliance/form cells. `structure_repair_v1` stays deferred (not needed; gates pass).
  - `scripts/integration_check.py`: models + chat/JSON/tool smoke + 2560-dim embeddings +
    mini auto learn → query/ask (verification/citation resolution/session) → stats; optional
    `--real-bundle`; redacted errors; non-zero exit on failure. Live run passed all required
    steps (16 models listed, echo_value tool call ok, 2560 dims, mini learn 12 chunks / 2 LLM
    calls, query 9 blocks, live answer verified with 8 citations in 3 hot-path calls / 0
    repairs); optional real bundle skipped by default. Unit tests with MockTransport cover
    pass/fail paths and redaction.
  - Verification: **372 passed, 2 live-skipped**, ruff/format/mypy strict clean, coverage 90%.
    Docs updated (`AGENTS.md`, `README.md`, `ARCHITECTURE.md`, `PROPOSAL.md`).

## Phase checklist

- [x] **Phase 0** — Project bootstrap (packaging, tooling configs, directory layout, docs, data folder)
- [x] **Architecture v3.1** — Offline dual-loop Learning/Serving design + six review fixes folded into docs/env
- [x] **Architecture v3.2** — All-local embedded storage only: Postgres/AGE/pgvector + Docker removed; ChromaDB + NetworkX + SQLite in-process
- [x] **Phase 1** — Foundation: config (v3.2 envs), models, storage Protocols, local backend (Chroma/NetworkX/SQLite FTS + registry/ledger/STM tables) + tests
- [x] **Phase 2** — Clients (embeddings + LLM: retry/cache/JSON/tools) + offline smart bundle loader + table pre-parser + baseline segmenter + fixtures/tests
- [x] **Phase 3** — Deterministic Learning core: table state machine, UID normalization, hierarchy segmentation (provisos/explanations), extractors (`MAPS_FROM`, xrefs, rules/forms, amendments, stubs), ledger, `learn --llm off`
- [x] **Phase 4** — Lean Learning Agent (3 prompts) + validation gate + contextual embeddings + LTM commit + `learn` CLI (auto/off/full, dry-run, budget)
- [x] **Phase 5 — MVP** — Lean Serving + STM: deterministic prep, RRF + soft boost + 1-hop expansion + small-to-big hydration, tools, Serving Agent, deterministic verifier + conditional repair, `session_updater_v1`, CLI `query`/`ask`/`chat`/`stats`; golden eval Hit@8 ≥ 0.90 gate
- [x] **Phase 6** — Evaluation, hardening & live integration (expanded golden eval + reference bundle eval, tuning, `structure_repair_v1` deferred/not needed, `scripts/integration_check.py`)
