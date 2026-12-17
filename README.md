# Virtual CA — Income Tax Knowledge Graph & Hybrid GraphRAG

Self-hosted, offline-document **Learning + Serving** GraphRAG backend for Indian Income Tax
statutes: ICAI **Income-tax Act, 2025 / Income-tax Rules, 2026** compendiums and historical
**Income-tax Act, 1961 / Income-tax Rules, 1962** and Finance Acts.

- Authoritative design (v3.2): [`ARCHITECTURE.md`](ARCHITECTURE.md)
- End-to-end implementation blueprint / phases / STM / eval: [`PROPOSAL.md`](PROPOSAL.md)
- Repository conventions, invariants & progress: [`AGENTS.md`](AGENTS.md)

> **Status:** **Phases 0–6 complete (all delivery phases).** Architecture v3.2 adopted (offline
> post-Docling bundles, dual-loop Learning + Serving agent, Short-Term Memory, contextual
> retrieval, small-to-big hydration, `qwen3.8-flash-next`, **all-local embedded storage — no
> Postgres/AGE/pgvector, no Docker, no serving process**). Config, data models, storage
> Protocols, the local embedded backend (ChromaDB / NetworkX / SQLite FTS5 +
> registry/ledger/sessions), the embeddings + LLM gateway clients (retry/cache/JSON/tools), the
> offline smart loader (raw/wrapped/Markdown bundles, furniture stripping, table pre-parser,
> run-in section segmenter), the **deterministic learning core** (UID normalization,
> comparative-mapping row state machine, hierarchy sub-unit splitting, graph/chunk extraction,
> validation gate, ledger), the **lean Learning Agent + LTM commit** (versioned 3-prompt
> registry, strict proposal validation gates, table facts, unified section enrichment,
> contextual embeddings + Chroma vectors, review queue, budget/cache handling, `learn --llm
> auto|off|full` + `review` CLI), the **lean Serving + STM stack** (`serving/`: deterministic
> citation analysis, RRF + soft applicability boost, graph 1-hop expansion, Small-to-Big
> hydration, authority context assembly, 4 strict tools, deterministic verifier + one-shot
> repair, STM sessions/profile/working memory/rolling summary, `session_updater_v1`,
> `query`/`ask`/`chat`/`stats` CLI, `VirtualCA` facade), and **Phase 6 evaluation + hardening +
> live integration** (expanded golden eval with multi-turn scripts, reference-bundle eval and
> metrics report, tuning, `scripts/integration_check.py`) are implemented with 372 offline
> tests.

## Architecture at a glance

No live `docling-serve` dependency. Documents are provided as **offline post-Docling bundles**
(Docling JSON + Markdown + optional `metadata.json`/artifacts) in `data/examples/`.

| Part | What it does |
|---|---|
| **Learning** | Smart offline loader (Docling JSON variants, Markdown fallback, metadata inference) → hierarchy segmentation (sub-sections, provisos, explanations) → deterministic table/graph/cross-reference extraction → 3 unified LLM prompts (`table_classifier_v1`, `table_facts_v1`, `section_enricher_v1`) for table classification, contextual headers, applicability, concepts, implicit links & summaries → validation gate → contextual embeddings + graph + FTS |
| **Serving** | Short-Term Memory (taxpayer profile, active legal context, rolling conversation summary) + deterministic prep → 1–2-call tool-using Serving Agent (`resolve_mapping`, `get_section_neighborhood`, `hybrid_search`, `get_chunk`) → RRF + soft applicability boost + small-to-big hydration → deterministic self-verification (citations, mapping flags, stub disclosure) → grounded answer with `[uid]` citations |

| Layer | All-local embedded stack (in-process, under `LOCAL_KB_DIR`) |
|---|---|
| Vector store | ChromaDB embedded `PersistentClient` (precomputed 2,560-dim vectors, cosine) |
| Knowledge graph | NetworkX `MultiDiGraph` → atomic `graph.json` |
| Keyword search | SQLite `FTS5` (`fts.db`, BM25) |
| Metadata / ledger / cache / sessions | SQLite (`fts.db`, `sessions.db`) |
| Embeddings | `qwen3-embedding-4b` (OpenAI-compatible, 2,560 dims) |
| LLM | `qwen3.8-flash-next` at `barsana/gomodel/v1` (OpenAI-compatible; 262k context, JSON mode, tools) |

All storage access goes through `VectorStore`, `GraphStore`, and `FTSStore` `Protocol` interfaces.
Storage is exclusively local and embedded — no database server, Docker, or separate serving
process; the only network dependency is the embeddings/LLM gateway.

## Prerequisites

- Python **3.10+** (repo `.venv` uses Python 3.10.11)
- Network access to the `barsana` OpenAI-compatible gateway (embeddings + LLM), configured in `.env`
- No database server, Docker, or separate serving process is required (all storage is embedded)

## Quick start (Windows / PowerShell)

The virtualenv and `.env` already exist in this workspace. To recreate from scratch:

```powershell
# 1. Create / activate the virtualenv
.\.venv\Scripts\Activate.ps1

# 2. Install the package in editable mode with dev extras
python -m pip install -e ".[dev]"

# 3. Create your local env file (already present; never commit .env)
Copy-Item .env.example .env
#    -> fill in EMBEDDING_API_KEY (gateway key; also used for LLM unless LLM_API_KEY is set)

# 4. Optional: install pre-commit hooks
pre-commit install
```

## Configuration

All configuration is read from environment variables / `.env`. See [`.env.example`](.env.example)
for the complete, commented list. Key variables:

| Variable | Default | Notes |
|---|---|---|
| `LOCAL_KB_DIR` | `./.local_kb` | All-local embedded storage: Chroma store, `graph.json`, `fts.db`, `sessions.db` |
| `DOCUMENTS_DIR` | `./data/examples` | Offline post-Docling bundles for Learning |
| `EMBEDDING_API_URL` | `http://barsana/gomodel/v1/embeddings` | OpenAI-compatible embeddings endpoint |
| `EMBEDDING_MODEL` | `qwen3-embedding-4b` | Sent as `model` |
| `EMBEDDING_DIM` | `2560` | Validated on every embedding response |
| `EMBEDDING_API_KEY` | _(secret)_ | Gateway key: `Authorization: Bearer <key>`; never commit |
| `LLM_BASE_URL` | `http://barsana/gomodel/v1` | OpenAI-compatible chat base |
| `LLM_MODEL` | `qwen3.8-flash-next` | Learning + Serving reasoning model |
| `LLM_API_KEY` | _(blank)_ | Optional override; falls back to `EMBEDDING_API_KEY` |
| `LLM_MAX_CALLS_PER_DOC` | `1500` | Learning call budget guard (scales with sections + tables) |
| `LEARN_LLM_MODE` | `auto` | Default learning mode: `auto` / `off` / `full` |
| `STM_MAX_TURNS` / `STM_SUMMARY_TRIGGER` | `8` / `12` | Session buffer size / rolling summary trigger |
| `STM_DB_PATH` / `STM_TTL_HOURS` | `./.local_kb/sessions.db` / `72` | SQLite session store / expiry |

There is no `STORAGE_BACKEND`, `DATABASE_URL`, or `POSTGRES_*` configuration: storage is always
the local embedded stack. Stale values for those removed variables are ignored.

## Source documents (offline bundles)

Place post-Docling bundles in [`data/examples/`](data/examples/README.md) (git-ignored). Example:

```text
data/examples/income-tax-act-2025-india/
├── Income-Tax-Act-2025.json   # DoclingDocument JSON (or wrapped result)
├── Income-Tax-Act-2025.md     # optional Markdown export
├── metadata.json              # optional statute metadata manifest
└── artifacts/                 # optional page images (not parsed)
```

The loader accepts raw `DoclingDocument` JSON, docling-serve-style wrapped results
(`document.json_content`/`md_content`), and Markdown-only bundles. Offline tests use synthetic
fixtures in `tests/fixtures/`.

## CLI

```powershell
# Full learning (default mode from LEARN_LLM_MODE=auto; validated LLM enrichment + vectors)
.\.venv\Scripts\virtual-ca.exe learn data/examples/income-tax-act-2025-india/
.\.venv\Scripts\virtual-ca.exe learn <bundle> --statute ITA_2025 --llm auto
.\.venv\Scripts\virtual-ca.exe learn <bundle> --llm off --dry-run     # deterministic + templates
.\.venv\Scripts\virtual-ca.exe learn <bundle> --llm full --limit-sections 20 --report learn.json
.\.venv\Scripts\virtual-ca.exe learn <bundle> --force                 # reconcile + re-learn (cached)
.\.venv\Scripts\virtual-ca.exe review --json                         # pending rejected/low-confidence items

# Serving (all-local KB; the LLM/embeddings gateway is the only network dependency)
.\.venv\Scripts\virtual-ca.exe query "What does section 15 say?" --json
.\.venv\Scripts\virtual-ca.exe query "mapping for section 20" --statute ITA_2025 --top-k 8
.\.venv\Scripts\virtual-ca.exe ask "What deduction applies under section 15?" --show-trace
.\.venv\Scripts\virtual-ca.exe ask "I am an individual. What about the second proviso?" --session-id client-1 --json
.\.venv\Scripts\virtual-ca.exe chat --session-id client-1      # interactive persistent session
.\.venv\Scripts\virtual-ca.exe chat --new-session
.\.venv\Scripts\virtual-ca.exe chat --session-id client-1 --reset-session
.\.venv\Scripts\virtual-ca.exe stats --json                    # docs, sections, rules, forms, edges, chunks, notes
.\.venv\Scripts\virtual-ca.exe --version
```

Serving pipeline: deterministic prep (citation extraction + hybrid retrieval seed) → bounded
`serving_agent_system_v1` tool loop (`resolve_mapping`, `get_section_neighborhood`,
`hybrid_search`, `get_chunk`; ≤ `SERVING_MAX_TOOL_CALLS=4`, typical 1–2 LLM calls) → RRF (k=60)
+ soft applicability boost + 1-hop expansion + Small-to-Big hydration + authority-ordered
context → deterministic verifier (strict `[uid]`, union-based plain-text mentions, mapping
status flags for split/merged/omitted, stub `has_full_text=false` disclosure, groundedness,
no reasoning leakage) → one-shot `answer_repair_v1` only on hard failure → grounded answer with
citations + VerificationReport. A single post-turn `session_updater_v1` call updates taxpayer
profile slots (evidence-validated, override history) and the rolling summary when triggered;
working memory (active UIDs/section/mapping, last provisos) is updated deterministically.
`query` never calls the LLM; `ask`/`chat` persist sessions only when `--session-id` (or `chat`)
is used. Library facade: `VirtualCA(config)` with `.learn()`, `.query()`, `.ask()`,
`.session()`, `.stats()`, `.close()`.

Modes: `off` = deterministic extraction + template context headers + embeddings; `auto` =
batched `table_classifier_v1` (≤10 tables/call), `table_facts_v1` for rate/slab + compliance/form
tables, unified `section_enricher_v1` per section (short/boilerplate sections skipped);
`full` = enrich all sections and bypass the LLM response cache. Every proposal passes strict
schema/enum/column-role/UID/evidence/numeric/confidence gates; rejected and low-confidence items
go to the ledger + review queue and never enter LTM. The per-document budget is
`max(LLM_MAX_CALLS_PER_DOC, sections + tables + 50)`; budget exhaustion or gateway failure stops
gracefully (`budget_exhausted`/`partial` runs commit accepted work and resume from cache).
`learn` fingerprints each document (SHA-256 + mode/model/prompt-version signature): unchanged
bundles are skipped with 0 LLM calls; `--force` or a signature change reconciles stale
graph/vector/FTS content idempotently.

## Project layout

```text
virtual-ca/
├── ARCHITECTURE.md          # authoritative v3.2 design contract
├── PROPOSAL.md              # v3.2 implementation blueprint (phases, eval, STM, prompts)
├── AGENTS.md                # agent/contributor guide + progress log
├── README.md
├── pyproject.toml           # packaging, deps, ruff/mypy/pytest/coverage config
├── .env.example             # documented env vars (no secrets)
├── .pre-commit-config.yaml  # ruff + hygiene hooks
├── .github/workflows/ci.yml # lint, format, typecheck, tests
├── data/examples/           # offline post-Docling bundles (git-ignored content)
├── scripts/                 # integration_check.py (live gateway + optional real bundle),
│                            # learn_reference_bundle.py, probe_reference_bundle.py
├── src/virtual_ca/
│   ├── __init__.py
│   ├── py.typed
│   ├── config.py, models.py # config + Pydantic models              (Phase 1 ✅)
│   ├── app.py               # VirtualCA library facade               (Phase 5 ✅)
│   ├── cli.py               # learn/query/ask/chat/stats/review CLI  (Phase 5 ✅)
│   ├── clients/             # embeddings.py, llm.py (+ _http.py)    (Phase 2 ✅)
│   ├── prompts/             # registry.py + learning.py (3) + serving.py (3) (Phase 4-5 ✅)
│   ├── documents/           # loader.py, formats.py, furniture.py, tables.py,
│   │                        # segmentation.py (Phase 2 ✅); normalize.py, mapping_tables.py (Phase 3 ✅)
│   ├── learning/            # agent.py, extractors.py, chunks.py, committer.py (Phase 3 ✅);
│   │                        # proposals.py, enrichment.py, validator.py (Phase 4 ✅)
│   ├── serving/             # analyzer.py, rrf.py, context.py, retrieval.py, stm.py,
│   │                        # tools.py, verifier.py, agent.py        (Phase 5 ✅)
│   └── storage/             # protocols, factory                    (Phase 1 ✅)
│       └── local/           # embedded chroma, networkx (atomic graph.json), sqlite_db, fts,
│                            # registry, ledger, llm_cache, sessions (Phase 1/5 ✅)
└── tests/
    ├── contracts/           # backend-agnostic storage contract suites (Phase 1 ✅)
    ├── unit/                # offline tests (EphemeralClient, in-memory NX, sqlite :memory:,
    │                        # httpx MockTransport for clients, prompts + documents + learning
    │                        # + serving suites)
    ├── integration/         # env-gated live smoke + skipped-if-absent reference-bundle
    │                        # regression (loads + deterministic learn + auto dry-run limited)
    ├── fixtures/            # synthetic Docling/wrapped/Markdown fixtures + metadata.json
    │                        # + mapping-glitch and hierarchy fixtures (Phase 3)
    └── eval/                # golden retrieval eval (34 synthetic + 27 reference queries),
                             # multi-turn scripts, learning/table eval, runner, eval_report.json
```

## Development commands

| Task | Command |
|---|---|
| Run tests | `.\.venv\Scripts\python.exe -m pytest` |
| Unit tests only | `.\.venv\Scripts\python.exe -m pytest tests/unit` |
| Coverage | `.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing` |
| Lint | `.\.venv\Scripts\python.exe -m ruff check .` |
| Format | `.\.venv\Scripts\python.exe -m ruff format .` |
| Type check | `.\.venv\Scripts\python.exe -m mypy` |
| Golden eval (offline, fast) | `.\.venv\Scripts\python.exe -m tests.eval.runner` |
| Golden eval (with reference bundle + report) | `.\.venv\Scripts\python.exe -m tests.eval.runner --reference --report tests/eval/eval_report.json` |
| Live integration check | `.\.venv\Scripts\python.exe scripts\integration_check.py` (optional `--real-bundle`) |
| CLI version | `.\.venv\Scripts\virtual-ca.exe --version` |

## Roadmap

- [x] **Phase 0** — Project bootstrap: packaging, tooling configs, package/test/data layout, docs
- [x] **Phase 1** — Foundation: config, models, storage Protocols, local backend (Chroma / NetworkX / SQLite FTS5 + registry/ledger/STM tables)
- [x] **Phase 2** — Clients (embeddings + LLM with cache/retry/JSON/tools) + offline smart bundle loader + table pre-parser + baseline segmenter
- [x] **Phase 3** — Deterministic Learning core: table state machine, UID normalization, hierarchy segmentation, graph/link extraction, ledger, `learn --llm off`
- [x] **Phase 4** — Lean Learning Agent (3 prompts) + validation gate + contextual embeddings + LTM commit + `learn`/`review` CLI, budget/cache/idempotency
- [x] **Phase 5 (MVP)** — Lean Serving + STM: RRF + soft boost, small-to-big hydration, tools, Serving Agent, deterministic verifier, CLI `query`/`ask`/`chat`/`stats`; initial golden eval Hit@8 = 1.00 (gate ≥ 0.90)
- [x] **Phase 6** — Evaluation, hardening & live integration: expanded golden eval (retrieval Hit@8/MRR/mapping-pair recall/latency, multi-turn dialogue/STM/citation/mapping/stub/repair metrics, table classification, learning cost/safety, reference-bundle gate), tuning, live `scripts/integration_check.py`

Storage stays **all-local embedded** (ChromaDB + NetworkX + SQLite); there is no Postgres/AGE/pgvector phase.

## Golden evaluation & live integration

The offline golden eval runner (`tests/eval/`, report committed at `tests/eval/eval_report.json`)
covers 34 synthetic queries (direct lookups, direct/split/merged/new/omitted mappings with
expected new↔old pairs, rules/forms, notes/applicability, rates/thresholds, conceptual), 5
scripted multi-turn dialogues (profile slots, second-proviso follow-up via working memory,
slot override history, repair-once, stub disclosure, rolling summary), 10 labeled table
classification cases, a scripted Learning Agent cost/safety job, and an optional reference
bundle eval (27 queries, 17 mapping pairs). Current result: all gates pass — synthetic
Hit@8 **1.000** (34/34), mapping-pair recall **1.000** (9/9), reference Hit@8 **1.000**
(27/27), mapping-pair recall **1.000** (17/17); citation resolution 1.000, unsupported claim
rate 0.000, mapping-flag completeness 1.000, stub disclosure accuracy 1.000, STM slot accuracy
1.000, hot path max 2 calls on scripted turns, query p50 ~63 ms on the reference KB.

`scripts/integration_check.py` runs the live barsana checks: `/models`, chat + JSON-mode +
tool-call smoke, 2,560-dim embeddings, mini auto-learn on the hierarchy fixture → query/ask
with verification + citation resolution + session persistence → stats; `--real-bundle [PATH]`
adds an optional full reference-bundle learn report + stats (expensive). It exits non-zero on
failure and never prints API keys.

## Official references

- OpenAI-compatible Chat Completions API: <https://platform.openai.com/docs/api-reference/chat>
- Qwen3-Embedding-4B: <https://huggingface.co/Qwen/Qwen3-Embedding-4B>
- ChromaDB Python client: <https://docs.trychroma.com/reference/python/client>
- SQLite FTS5: <https://www.sqlite.org/fts5.html>
- NetworkX JSON graph (node-link): <https://networkx.org/documentation/stable/reference/readwrite/json_graph.html>
