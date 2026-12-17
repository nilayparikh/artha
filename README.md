# Virtual CA — Income Tax Knowledge Graph & Hybrid GraphRAG

Self-hosted, offline-document **Learning + Serving** GraphRAG backend for Indian Income Tax
statutes: ICAI **Income-tax Act, 2025 / Income-tax Rules, 2026** compendiums and historical
**Income-tax Act, 1961 / Income-tax Rules, 1962** and Finance Acts.

- Authoritative design (v3.1): [`ARCHITECTURE.md`](ARCHITECTURE.md)
- End-to-end implementation blueprint / phases / STM / eval: [`PROPOSAL.md`](PROPOSAL.md)
- Repository conventions, invariants & progress: [`AGENTS.md`](AGENTS.md)

> **Status:** Phases 0–3 complete; architecture v3.1 adopted (offline post-Docling bundles,
> dual-loop Learning + Serving agent, Short-Term Memory, contextual retrieval, small-to-big
> hydration, `qwen3.8-flash-next`). Config, data models, storage Protocols, the local backend
> (Chroma / NetworkX / SQLite FTS5 + registry/ledger/sessions), the embeddings + LLM gateway
> clients (retry/cache/JSON/tools), the offline smart loader (raw/wrapped/Markdown bundles,
> furniture stripping, table pre-parser, run-in section segmenter), and the **deterministic
> learning core** (UID normalization, comparative-mapping row state machine, hierarchy
> sub-unit splitting, graph/chunk extraction, validation gate, ledger, `learn --llm off`
> CLI) are implemented with 253 offline tests. `serving/` and LLM enrichment (Phase 4) are
> next.

## Architecture at a glance

No live `docling-serve` dependency. Documents are provided as **offline post-Docling bundles**
(Docling JSON + Markdown + optional `metadata.json`/artifacts) in `data/examples/`.

| Part | What it does |
|---|---|
| **Learning** | Smart offline loader (Docling JSON variants, Markdown fallback, metadata inference) → hierarchy segmentation (sub-sections, provisos, explanations) → deterministic table/graph/cross-reference extraction → 3 unified LLM prompts (`table_classifier_v1`, `table_facts_v1`, `section_enricher_v1`) for table classification, contextual headers, applicability, concepts, implicit links & summaries → validation gate → contextual embeddings + graph + FTS |
| **Serving** | Short-Term Memory (taxpayer profile, active legal context, rolling conversation summary) + deterministic prep → 1–2-call tool-using Serving Agent (`resolve_mapping`, `get_section_neighborhood`, `hybrid_search`, `get_chunk`) → RRF + soft applicability boost + small-to-big hydration → deterministic self-verification (citations, mapping flags, stub disclosure) → grounded answer with `[uid]` citations |

| Layer | Local backend (`STORAGE_BACKEND=local`, default) | Production backend (`STORAGE_BACKEND=postgres`) |
|---|---|---|
| Vector store | ChromaDB `PersistentClient` (precomputed 2,560-dim vectors) | `statutory_chunks.embedding halfvec(2560)` + HNSW `halfvec_cosine_ops` |
| Knowledge graph | NetworkX `MultiDiGraph` → atomic `graph.json` | Apache AGE graph `virtual_ca_kg` (openCypher) |
| Keyword search | SQLite `FTS5` (`fts.db`, BM25) | Generated `tsvector` column + GIN index |
| Embeddings | `qwen3-embedding-4b` (OpenAI-compatible, 2,560 dims) | Same |
| LLM | `qwen3.8-flash-next` at `barsana/gomodel/v1` (OpenAI-compatible; 262k context, JSON mode, tools) | Same |

All storage access goes through `VectorStore`, `GraphStore`, and `FTSStore` `Protocol` interfaces.

## Prerequisites

- Python **3.10+** (repo `.venv` uses Python 3.10.11)
- Network access to the `barsana` OpenAI-compatible gateway (embeddings + LLM), configured in `.env`
- Docker Desktop (optional, only for the `postgres` backend)

## Quick start (Windows / PowerShell)

The virtualenv and `.env` already exist in this workspace. To recreate from scratch:

```powershell
# 1. Create / activate the virtualenv
.\.venv\Scripts\Activate.ps1

# 2. Install the package in editable mode with dev + postgres extras
python -m pip install -e ".[dev,postgres]"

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
| `STORAGE_BACKEND` | `local` | `local` or `postgres` |
| `LOCAL_KB_DIR` | `./.local_kb` | Chroma store, `graph.json`, `fts.db`, LLM cache |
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
| `DATABASE_URL` | — | Only used when `STORAGE_BACKEND=postgres` |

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
# Deterministic learning (graph + FTS; vectors/LLM enrichment arrive in Phase 4)
.\.venv\Scripts\virtual-ca.exe learn data/examples/income-tax-act-2025-india/
.\.venv\Scripts\virtual-ca.exe learn <bundle> --statute ITA_2025 --llm off --dry-run
.\.venv\Scripts\virtual-ca.exe learn <bundle> --force   # reconcile + re-learn (0 net change)

.\.venv\Scripts\virtual-ca.exe --version
```

`learn` fingerprints each document (SHA-256) in the registry: unchanged bundles are skipped,
`--force` re-learns idempotently. `--llm auto|full` arrive in Phase 4; `off` is
deterministic-only.

## Project layout

```text
virtual-ca/
├── ARCHITECTURE.md          # authoritative v3.1 design contract
├── PROPOSAL.md              # v3.1 implementation blueprint (phases, eval, STM, prompts)
├── AGENTS.md                # agent/contributor guide + progress log
├── README.md
├── pyproject.toml           # packaging, deps, ruff/mypy/pytest/coverage config
├── .env.example             # documented env vars (no secrets)
├── .pre-commit-config.yaml  # ruff + hygiene hooks
├── .github/workflows/ci.yml # lint, format, typecheck, tests
├── docker/                  # optional Postgres + AGE + pgvector assets (Phase 7)
├── data/examples/           # offline post-Docling bundles (git-ignored content)
├── scripts/                 # integration_check.py (Phase 6/7)
├── src/virtual_ca/
│   ├── __init__.py
│   ├── cli.py               # console entry point (bootstrap stub)
│   ├── py.typed
│   ├── config.py, models.py # config + Pydantic models              (Phase 1 ✅)
│   ├── cli.py               # learn/version CLI                     (Phase 3 ✅)
│   ├── clients/             # embeddings.py, llm.py (+ _http.py)    (Phase 2 ✅)
│   ├── prompts/             # 6 versioned prompt templates           (Phase 4-5)
│   ├── documents/           # loader.py, formats.py, furniture.py, tables.py,
│   │                        # segmentation.py (Phase 2 ✅); normalize.py, mapping_tables.py (Phase 3 ✅)
│   ├── learning/            # agent.py, extractors.py, chunks.py, validator.py,
│   │                        # committer.py (Phase 3 ✅); 3 LLM prompts (Phase 4)
│   ├── serving/             # analyzer, RRF, retrieval, STM, tools, verifier, (Phase 5)
│   │                        # Serving Agent, context
│   └── storage/             # protocols, factory                    (Phase 1 ✅)
│       ├── local/           # chroma, networkx (atomic graph.json), sqlite_db, fts,
│       │                    # registry, ledger, llm_cache, sessions (Phase 1 ✅)
│       └── postgres/        # pool hook, pgvector, AGE, PG FTS      (Phase 7)
└── tests/
    ├── contracts/           # backend-agnostic storage contract suites (Phase 1 ✅; Phase 7 reuse)
    ├── unit/                # offline tests (EphemeralClient, in-memory NX, sqlite :memory:,
    │                        # httpx MockTransport for clients, documents + learning suites)
    ├── integration/         # env-gated live smoke + skipped-if-absent reference-bundle
    │                        # regression (Phase 2 loads + Phase 3 deterministic learn)
    ├── fixtures/            # synthetic Docling/wrapped/Markdown fixtures + metadata.json
    │                        # + mapping-glitch and hierarchy fixtures (Phase 3)
    └── eval/                # golden queries + expected citations/mappings (Phase 6)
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
| CLI version | `.\.venv\Scripts\virtual-ca.exe --version` |

## Roadmap

- [x] **Phase 0** — Project bootstrap: packaging, tooling configs, package/test/data layout, docs
- [x] **Phase 1** — Foundation: config, models, storage Protocols, local backend (Chroma / NetworkX / SQLite FTS5 + registry/ledger/STM tables)
- [x] **Phase 2** — Clients (embeddings + LLM with cache/retry/JSON/tools) + offline smart bundle loader + table pre-parser + baseline segmenter
- [x] **Phase 3** — Deterministic Learning core: table state machine, UID normalization, hierarchy segmentation, graph/link extraction, ledger, `learn --llm off`
- [ ] **Phase 4** — Lean Learning Agent (3 prompts) + validation gate + contextual embeddings + LTM commit + `learn` CLI
- [ ] **Phase 5 (MVP)** — Lean Serving + STM: RRF + soft boost, small-to-big hydration, tools, Serving Agent, deterministic verifier, CLI `query`/`ask`/`chat`/`stats`; golden eval Hit@8 ≥ 0.90 gate
- [ ] **Phase 6** — Evaluation, hardening & live integration (`scripts/integration_check.py`)
- [ ] **Phase 7** — Postgres/AGE/pgvector backend + docker assets + init SQL (after eval gate)

## Official references

- OpenAI-compatible Chat Completions API: <https://platform.openai.com/docs/api-reference/chat>
- Qwen3-Embedding-4B: <https://huggingface.co/Qwen/Qwen3-Embedding-4B>
- ChromaDB Python client: <https://docs.trychroma.com/reference/python/client>
- Apache AGE manual: <https://age.apache.org/age-manual/master/index.html>
- pgvector: <https://github.com/pgvector/pgvector>
- Postgres + AGE + pgvector reference: <https://github.com/sohamthakurdesai/postgres-age-pgvector>
