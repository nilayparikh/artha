# Virtual CA — End-to-End Proposal: Offline Dual-Loop Agentic GraphRAG (v3.2)

**Status:** Approved-direction implementation blueprint (supersedes `PRAPOSAL.md`; folded into `ARCHITECTURE.md` v3.2)
**Date:** 2026-12-17
**Target:** Offline **Learning Agent** (documents → Long-Term Memory) + interactive **Serving Agent** (Long-Term Memory + session Short-Term Memory → grounded answers)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [v3.1 Revisions Accepted (Six Engineering Fixes)](#2-v31-revisions-accepted-six-engineering-fixes)
3. [Goals, Non-Goals & Success Criteria](#3-goals-non-goals--success-criteria)
4. [System Overview](#4-system-overview)
5. [Technology Stack](#5-technology-stack)
6. [Offline Input Contract & Smart Loader](#6-offline-input-contract--smart-loader)
7. [Learning Agent (Documents → Long-Term Memory)](#7-learning-agent-documents--long-term-memory)
8. [Long-Term Memory Store](#8-long-term-memory-store)
9. [Serving Agent (LTM + Short-Term Memory)](#9-serving-agent-ltm--short-term-memory)
10. [External Service Contracts & Prompt Inventory](#10-external-service-contracts--prompt-inventory)
11. [Configuration](#11-configuration)
12. [CLI & Library Surface](#12-cli--library-surface)
13. [Repository Layout](#13-repository-layout)
14. [Testing, Evaluation & Acceptance Gates](#14-testing-evaluation--acceptance-gates)
15. [Observability, Cost & Privacy](#15-observability-cost--privacy)
16. [Risks & Mitigations](#16-risks--mitigations)
17. [Phased Implementation Plan (MVP-First)](#17-phased-implementation-plan-mvp-first)
18. [End-to-End Walkthroughs](#18-end-to-end-walkthroughs)
19. [Future Extensions](#19-future-extensions)

---

## 1. Executive Summary

Virtual CA is an **offline-document, dual-loop agentic GraphRAG system** for Indian Income Tax statutes:

- **Learning Agent (offline, batch):** consumes post-Docling bundles (JSON/Markdown + optional metadata), deterministically reconstructs document hierarchy and tables, uses `qwen3.8-flash-next` for *classification, contextualization, linking and distillation* (never to invent law), validates every proposal against source evidence, and commits **Long-Term Memory (LTM)** into graph + embeddings + FTS.
- **Serving Agent (interactive):** combines LTM with session-scoped **Short-Term Memory (STM)** (taxpayer profile, active legal context, conversation buffer + rolling summary), runs a low-latency bounded tool-calling loop, self-verifies citations/mapping flags/stubs deterministically, and returns provenance-rich context blocks or a strictly grounded answer.

**Core principle:** *Deterministic parsing owns structure and facts; the LLM owns judgment (classification, contextualization, linking, distillation); a validation gate owns truth; Python owns verification and latency-critical orchestration.*

---

## 2. v3.1 Revisions Accepted (Six Engineering Fixes)

The v3 draft was reviewed and six concrete flaws were fixed before coding:

| # | v3 flaw | v3.1 decision |
|---|---|---|
| 1 | **LLM call explosion & budget conflict:** 8 learning prompts vs `LLM_MAX_CALLS_PER_DOC=500`; 536 sections × 4–5 prompts tripped the cap | **3 learning prompts only:** batched `table_classifier_v1` (10 tables/call), `table_facts_v1` (rate/compliance tables), and **one unified `section_enricher_v1` per section** (context header + applicability + concepts + implicit links + summary). **Drop `faq` and `concept_note` generation in v1.** `LLM_MAX_CALLS_PER_DOC=1500` (effective budget scales with `sections + tables` if larger). Defer `structure_repair_v1`. |
| 2 | **ChromaDB filter misses:** flattening `taxpayer_category` to a scalar primary value silently drops valid matches; hard-filtering on LLM-inferred metadata breaks recall | **Hard pre-filter only on deterministic metadata** (`statute_code`, `entity_type`, `doc_id`). Store applicability as **boolean flags** (`applies_individual`, `applies_huf`, `applies_firm`, `applies_llp`, `applies_company`, `applies_trust`, `applies_aop_boi`, `applies_non_resident`, `applies_unspecified`, plus `applies_old_regime` / `applies_new_regime` / `applies_regime_both`) and apply `regime` / taxpayer category / AY as a **post-retrieval soft boost** inside RRF/authority reranking. |
| 3 | **Serving latency trap:** 6–9 sequential reasoning-model calls per chat turn (`reference_resolver` → `query_planner` → agent tool loops → `answer_repair` → `slot_extractor` → summary) | **1–2 LLM calls on the hot path:** delete separate `reference_resolver_v1` and `query_planner_v1` prompts — pass profile + working memory + recent turns directly to `serving_agent_system_v1`; make citation extraction and self-verification **100% deterministic Python**; call `answer_repair_v1` **only on hard verifier failure**; run a single post-turn **`session_updater_v1`** (profile slots + rolling summary together) after the answer is produced. |
| 4 | **Naked provisos:** isolated child chunks detach provisos/explanations from the operative clause | **Small-to-Big (parent-child) retrieval:** index child units with contextual headers for sharp vector/FTS matching; **auto-hydrate parent Section/SubSection + sibling provisos/explanations** at context assembly / `get_chunk` before handing context to the Serving Agent. |
| 5 | **False-positive verification failures:** requiring every plain-text section mention to be a retrieved chunk breaks on self-referential statutory text and stubs | Strict `[uid]` validation against retrieved/hydrated/1-hop expanded context blocks; plain-text statutory mentions validated against the **union of retrieved UIDs, 1-hop graph nodes (including stubs), and identifiers/numbers appearing verbatim in retrieved context text**. |
| 6 | **Stub blindness:** un-ingested prior laws (`ITA_1961`, `ITR_2026`) exist only as stubs; model could fill them from pretraining | Tools and context expose **`has_full_text: false`** on stubs; `serving_agent_system_v1` is instructed to state *"Mapped from 1961 Act Section X (full 1961 statutory text not yet loaded in KB)"* rather than inventing prior-law content. |

**Delivery order change:** build an **MVP vertical slice first** — Phases 1 → 2 → 3 → lean 4 → lean 5 — getting `learn --llm auto` + `chat` working end-to-end on `ITA_2025` in ~8–10 days. `structure_repair_v1` is deferred until the local golden eval set reaches **Hit@8 ≥ 0.90**.

**v3.2 storage decision:** Postgres + Apache AGE + pgvector (formerly Phase 7) and Docker assets are **removed**. Long-Term Memory is exclusively the **all-local embedded stack** — ChromaDB (vectors), NetworkX `graph.json`, SQLite FTS5/metadata/ledger/cache `fts.db`, SQLite `sessions.db` — running in-process with no database server, no Docker, and no separate serving process. `STORAGE_BACKEND`, `DATABASE_URL`, and `POSTGRES_*` settings are removed; stale env vars are ignored.

Cleanup applied: `PRAPOSAL.md` renamed to `PROPOSAL.md`; duplicate `entity_type` key removed from the metadata list.

---

## 3. Goals, Non-Goals & Success Criteria

### Goals

1. Fully offline document ingestion (no Docling service); accept local JSON/MD bundles in multiple shapes and infer statute metadata.
2. High-precision statutory structure: sections 1–536 from run-in headings; comparative section mapping extracted deterministically with LLM-identified column roles; degraded/rotated tables quarantined.
3. Long-Term Memory that is relational + semantic + lexical (graph + 2,560-dim contextualized embeddings + BM25).
4. Context-aware Serving with STM (taxpayer profile, active legal context, rolling summary), bounded tool calls, low latency.
5. Zero-hallucination posture: schema + evidence validation for learning; deterministic citation/mapping/stub verification for serving.
6. Idempotent, incremental, cached, resumable learning; cheap repeat queries.
7. All-local embedded storage: ChromaDB (vectors) + NetworkX (graph) + SQLite FTS5/relational/sessions — in-process, no database server, Docker, or separate serving process.

### Non-Goals (this iteration)

- PDF conversion / Docling calls; re-OCRing rotated schedule pages.
- Postgres/AGE/pgvector, Docker, or any external database/serving process; multi-node deployment.
- Web UI, multi-tenant server, auth (library + CLI first; sessions local single-user).
- Tax computation engines (slab arithmetic, return filing) or legal advice without grounding.
- Web search / external legal databases.
- Model fine-tuning; synthetic FAQ/concept-note generation (dropped v3.1).

### Success criteria (acceptance gates)

| Metric | Target |
|---|---|
| Section mapping extraction (ITA 2025 reference bundle) | 29/29 clean mapping tables parsed; sections 1–536 represented; known glitches repaired or reported; 43 rotated schedule tables excluded & flagged |
| Section splitter coverage | 536/536 section bodies found, or every miss listed in coverage report |
| LLM proposal safety | 100% committed LLM items pass schema + evidence-quote + UID + numeric checks; rejected items audited |
| Learning LLM budget (reference bundle) | ≤ 1,500 calls in `auto` mode (expected ~600–750 with cache); re-run unchanged bundle = **0 LLM calls** |
| Cross-reference precision (golden set) | ≥ 0.95 precision; recall reported |
| Retrieval quality (golden queries) | **Hit@8 ≥ 0.90** release gate; mapping queries include both new & old nodes when mapped |
| Citation faithfulness | 100% `[uid]` citations resolve to retrieved/hydrated/expanded blocks; unsupported claims rejected/repaired |
| STM accuracy (scripted dialogues) | ≥ 0.95 slot extraction accuracy; 0 cross-session leakage |
| Serving latency (reference KB) | `query` p50 < 1 s; `ask`/`chat` hot path **1–2 LLM calls** (post-turn updater after answer), tool calls ≤ 4 |
| Idempotency | Re-learning unchanged bundle makes 0 new graph nodes/edges and 0 LLM calls |
| Offline unit tests | All pass with no network; live integration passes against `barsana` |

---

## 4. System Overview

```text
                       ┌──────────────────────── LEARNING LOOP (offline, batch) ───────────────────────┐
                       │                                                                                │
  data/examples/       │  Bundle Loader ──► SourceDocument ──► Segmenter ──► Deterministic Extractors   │
  <bundle>/            │  (JSON/MD/metadata)   (blocks, grids)  (hierarchy)   (mapping rows, xrefs,    │
  *.json, *.md,        │        │                                                footnotes, rules/forms)│
  metadata.json        │        │                                   │                    │             │
                       │        └──► table_classifier_v1 (batched) ──┤                    ▼             │
                       │             (qwen3.8-flash-next)            │           Learning Agent (LLM)   │
                       │                                             │   table_facts_v1 (rate/compliance)│
                       │                                             │   section_enricher_v1 (1/section: │
                       │                                             │   header+applicability+concepts+  │
                       │                                             │   implicit links+summary)         │
                       │                                             ▼                    │             │
                       │                                     Validation Gate ◄────────────┘             │
                       │                              (schema, UID, evidence quote, numeric, whitelist) │
                       │                                             │                                │
                       │                     ┌───────────────────────┼─────────────────────┐            │
                       │                     ▼                       ▼                     ▼            │
                       │            ChromaDB (vectors)      NetworkX graph.json     SQLite FTS5        │
                       │            contextual chunks +     entities + typed edges  BM25 lexical       │
                       │            table facts/summaries   + concepts + notes      + ledger/cache     │
                       └────────────────────────────────────────────────────────────────────────────────┘
                                                LONG-TERM MEMORY (all-local embedded: ChromaDB + NetworkX + SQLite)

                       ┌──────────────────────── SERVING LOOP (interactive, per session) ───────────────┐
  user turn ──► STM load ──► deterministic prep ──► ServingAgent (serving_agent_system_v1, 1–2 calls)   │
  (session_id)  (profile,    citations + baseline    ├─ resolve_mapping(section, from_act, to_act)       │
                 working     hybrid/graph seed       ├─ get_section_neighborhood(uid, hops=1)            │
                 memory,                             ├─ hybrid_search(query, filters, top_k)             │
                 summary)                            └─ get_chunk(uid)  [small-to-big hydration]          │
                                                             │                                          │
                                                             ▼                                          │
                                                RRF + soft applicability boost + 1-hop expansion        │
                                                + small-to-big hydration + authority context assembly   │
                                                             │                                          │
                                                             ▼                                          │
                                                Deterministic Self-Verification Gate                    │
                                                (citations ∈ context, union check, mapping flags,       │
                                                 stub disclosure, groundedness) ──► answer_repair_v1    │
                                                             │                  (only on hard failure)  │
                                                             ▼                                          │
                                                Answer + [uid] citations + provenance + verification    │
                                                             │                                          │
                                                             ▼  (after answer is ready/streamed)         │
                                                session_updater_v1 (single call: profile slots +        │
                                                rolling summary) + working memory update ──► sessions.db│
                       └────────────────────────────────────────────────────────────────────────────────┘
```

### Design principles

1. **Deterministic-first, LLM-validated.**
2. **Provenance everywhere:** `source_doc_id`, `source_page`, `method`, `confidence`, `model`/`prompt_version`, `evidence_quote`, `learn_run_id`, `session_id`.
3. **Token & latency discipline:** unified prompts, batched classification, content-hash cache, bounded tool loop, post-turn state update, no LLM calls in verification.
4. **Graceful degradation:** LLM off/unavailable ⇒ deterministic loader, heuristic classifier, template contextual headers, deterministic retrieval; concepts/memory notes are additive.
5. **Idempotent, incremental, rebuildable:** deterministic UIDs + hash cache + ledger.
6. **Recall-safe filtering:** hard filters only on deterministic metadata; LLM-derived applicability only soft-boosts.
7. **Never hide stubs:** missing full text is explicit to the agent and the user.

---

## 5. Technology Stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python **3.10+** (repo `.venv` 3.10.11) | `src/` layout, Hatchling |
| Models/config | Pydantic v2, pydantic-settings | LLM I/O schemas, config from `.env` |
| HTTP | `httpx.AsyncClient` | Embeddings + LLM; `MockTransport` in tests |
| Vector | **ChromaDB** embedded `PersistentClient` / `EphemeralClient` (tests) | Precomputed 2,560-dim vectors; cosine; in-process |
| Graph | **NetworkX `MultiDiGraph`** → atomic `graph.json` | `nx.node_link_data`/`graph` with explicit `edges="edges"`; in-process |
| Lexical | **SQLite FTS5** (`fts.db`) | BM25; sanitized queries; `80C`, `194J`, `3CD`, `2(1)`; in-process |
| Sessions/ledger/cache | SQLite (`sessions.db`, metadata tables in `fts.db`) | STM, document registry, learning ledger, LLM cache |
| Embeddings | `qwen3-embedding-4b` @ `http://barsana/gomodel/v1/embeddings` | 2,560 dims; instruction-aware queries |
| LLM | **`qwen3.8-flash-next`** @ `http://barsana/gomodel/v1/` | 262,144 context / 32,768 output; JSON mode + tools; `content` + `reasoning_content` |
| Orchestration | Custom lean orchestrator (no LangChain/LlamaIndex) | Deterministic flow, validation gates, cache, bounded tool loop |
| Testing | pytest, pytest-asyncio, pytest-cov, `httpx.MockTransport` | Offline unit; live/integration markers |
| Quality | ruff, mypy strict, pre-commit, GitHub Actions | Already configured |

All storage components are embedded libraries running in-process inside the CLI/library. There
is no database server, Docker container, or separate serving process (no Postgres/AGE/pgvector).

---

## 6. Offline Input Contract & Smart Loader

### 6.1 Bundle format

```text
data/examples/<bundle-name>/
├── <Document>.json        # DoclingDocument v1.x (raw) OR wrapped conversion result
├── <Document>.md          # optional Markdown export (fallback/cross-check)
├── metadata.json          # optional statute manifest (recommended)
└── artifacts/             # optional page images (ignored; provenance/debug only)
```

`metadata.json`: `statute_code`, `statute_name`, `year`, `status` (`in_force` | `repealed`), `effective_from`, `doc_type` (`act_compendium` | `bare_act` | `rules` | `finance_act` | `circulars`), `edition`, `mapping_direction`, `statute_aliases[]`. If absent, infer from filename, `origin.filename`, cover/TOC text and optional LLM; CLI `--statute` overrides. Default registry: `ITA_2025`, `ITR_2026` (in force), `ITA_1961`, `ITR_1962` (repealed).

### 6.2 Accepted shapes

| Shape | Detection | Handling |
|---|---|---|
| Raw `DoclingDocument` | `schema_name == "DoclingDocument"` | Primary (`Income-Tax-Act-2025.json` = v1.12.0) |
| Wrapped result | `document.json_content` (str/dict) + `md_content` | Parse inner JSON; keep MD fallback |
| Job-result wrapper | nested `document`/result keys | Unwrap recursively (bounded) |
| Markdown-only | `.md` only | ATX headings + pipe-table fallback; reduced confidence; page provenance unavailable |
| Multi-doc bundle | multiple `.json`/`.md` pairs | Each registered as separate `doc_id` |
| HTML/doctags/dclx/images | extensions | Ignored |

### 6.3 Two-stage inspection

**Stage A — Deterministic pre-parser**

1. Discover files; compute **SHA-256** fingerprint (source JSON/MD bytes; stable `doc_id`); register in `DocumentRegistry`; skip unchanged unless `--force`.
2. Build **ordered blocks** via `body.children` refs (`#/texts/N`, `#/tables/N`, `#/groups/N`, recursive). Each block: `kind`, text/grid, `page_no` (1-based physical `prov.page_no`), `bbox`, original label, source path.
3. **Furniture stripping:** ignore `page_header`/`page_footer`; regex-strip embedded running headers/footers in prose (`Direct Taxes Committee`, `[Sec a-b]`, `CH. ...`, statute running titles, standalone page numbers).
4. **Table grid reconstruction:** expand `table_cells` using offsets + spans into 2D grids; keep raw cells; capture first 2–3 rows, column count, page, caption, preceding heading → table signature.
5. **Block/table inventory:** labels advisory (`text`/`code` → prose; `section_header` unreliable; `list_item`/`footnote`; `formula`; `picture` skipped); emit `TableManifest` per table (id, pages, shape, header snippet, context heading, heuristic guess, quality flags).
6. **Metadata/TOC inference:** statute metadata from manifest/filename/origin/cover; parse TOC for front-matter boundary.

**Stage B — LLM table/format classifier (`table_classifier_v1`, batched)**

- **Token-smart:** one structured call per batch of up to 10 uncertain tables (`label_tables` diagnostics); sends table id, context heading, column count, first 2–3 rows and heuristic guess only. Obvious schemas classified deterministically; all other/uncertain tables batched. Cached by signature hash.
- Output per table: `classification`, `confidence`, `column_roles` (`new_col`, `old_col`, `title_col`, `page_col`, `remarks_col`, nullable), `direction`, `statute_hint`, `applicability_hint`, `notes`.
- **Controlled taxonomy:**

| Classification | Routing / action |
|---|---|
| `comparative_mapping_table` | Deterministic mapping parser using LLM column roles → `MAPS_FROM` edges (new→old), mapping_type, remarks; page state machine remains deterministic |
| `rate_or_slab_table` | Raw Markdown table chunk + `table_facts_v1` converts each row/cell intersection into self-contained `table_fact` memory notes (structured payload: head, applicable_to, rate, threshold, conditions) + applicability |
| `compliance_or_form_table` | `table_facts_v1` identifies rule/form/due-date/threshold columns; deterministic upsert of `Rule`/`Form` stubs + `PRESCRIBES` edges + `table_fact` notes |
| `statutory_prose` / `proviso` / `explanation` | Routed to run-in statutory segmenter (§6.5) |
| `toc` / `index` / `other` / `degraded_unreadable` | Excluded from graph derivation; retained as context or quarantined with reason (e.g., rotated schedule tables pp. 41–83) |

- **Validation:** classification in enum; `column_roles` are distinct valid indices for table width; direction legal; low confidence falls back to heuristics. The LLM labels schema/roles/facts only; deterministic code parses cells with those roles.

### 6.4 Table/row state machine (deterministic)

- `last_known_headers` keyed by column signature; headerless continuation tables inherit active schema when column count/layout matches; banner + header rows repeated on every clean mapping page are recognized.
- Grid expansion with rowspans/colspans; row typing (`chapter_band`, `group_band`, `section_row`, `continuation_row`); blank-cell forward-fill carried **across tables/pages** (e.g., table 29 starts with orphan continuation rows for section 532 from table 28).
- Multi-section cells (`13 14` merged) repaired/reported; bracket-annotation wrapping repaired generically (`45 [Read with Schedule` + `XIII] 46`; `55 [Read with Schedule` + `XIV]`); trailing-dot band numbers disambiguated from section rows.
- Old-section cells split on space/comma/`and`/`/`/`to` ranges (`9 9A`, `166 167`, `11, 12 12A and 139`, `115TD to 115TF`); clause-level citations (`10(10D)`) normalize to base section `10` with `raw_reference: "10(10D)"`.
- `mapping_type`: `direct | split | merged | new | omitted` derived deterministically across exploded rows; LLM explanations become `mapping_explanation` notes only.

### 6.5 Legal-hierarchy segmentation

- **Act:** chapters (`CHAPTER <roman>`), sub-heading bands, **run-in section headings** (`Title. N.` / `Title. N. (1)` where number follows title), sub-sections `(1)`, clauses `(a)`, **provisos** (`Provided that...`), **explanations** (`Explanation.—...`), schedules (`SCHEDULE <roman>`). Uses monotonic expected section numbers (1–536) + title pattern + chapter transitions; splits mid-block boundaries; emits missing/unexpected number report.
- **Rules:** rule headings (`Rule N.`), sub-rules, forms/annexures, tables.
- **Forms/circulars/notifications:** form blocks, circular/notification numbers/dates.
- **Footnotes/amendments** (`15 Rule 163, Income Tax Rules, 2026.`, `16 Substituted by the Finance Act, 2026, w.e.f. 1-4-2026...`) attach to nearest unit and feed linking.
- **Hierarchical chunks (no arbitrary token splits):**
  - `Section` chunk = heading + lead body (and operative text); `SubSection`, `Proviso`, `Explanation` are independently chunked child units with `parent_uid` + hierarchy path metadata.
  - **Small-to-Big:** child units are indexed for precise matching; parent/siblings hydrate at retrieval time (§9.3).
  - Units kept whole within model limits; ultra-long sections split only at sub-section/clause boundaries (overlap-free coverage, `part i/n` metadata).
  - Cleaned Markdown generated from JSON blocks (never raw `.md` code fences/images); tables attach to enclosing unit or become table-fact units.

### 6.6 Reference bundle expectations (inspected)

`data/examples/income-tax-act-2025-india/` (910 pages, 4,328 texts, 303 tables): 29 clean section-mapping tables (PDF pp. 12–40) for 2025 sections 1–536; 43 rotated schedule tables (pp. 41–83) flagged `degraded_unreadable`; 230 body/schedule tables; run-in headings (section 2 spans pp. 84–111; section 3 starts mid-block p. 111); prose mislabeled `code`; running headers/footers leakage; known glitches (merged `13 14`, wrapped `45/46`, `55`, orphan continuation rows). Reference regression tests assert these.

---

## 7. Learning Agent (Documents → Long-Term Memory)

### 7.1 Pipeline

```text
discover → fingerprint → load (SourceDocument) → table classify (batched) → segment (hierarchy)
   → deterministic extract (graph drafts) → LLM enrich (table_facts, section_enricher)
   → validate → commit LTM (graph + vectors + FTS) → ledger/report
```

### 7.2 Deterministic extraction (always on)

- **Mappings:** table/row state machine → chapters/sections + `MAPS_FROM` (new→old) with `mapping_type`, `remarks`, `raw_reference`, `source_page`.
- **Explicit cross-references:** regex pass (`section X`, `u/s`, `sec.`, `rule N`, `Form No.`, `Schedule`, `read with`, Act years/Finance Acts, circulars/notifications); intra/inter-statute resolution; stub vertices for unseen valid targets; TOC/self/dup guards.
- **Footnotes/amendments:** `IMPLEMENTED_BY` (section→rule), `PRESCRIBES` (rule→form), `AMENDED_BY` (finance act + `w.e.f.` → Statute).
- **Hierarchy graph:** `Statute→ENACTS→Chapter/Schedule`, `Chapter→CONTAINS→Section`, `Section→CONTAINS→SubSection` (`kind` ∈ `sub_section | proviso | explanation | clause`).
- **Chunk drafts:** cleaned Markdown, page range, hierarchy path, table attachments, deterministic default applicability (`statute_year`, `unspecified` flags).

### 7.3 LLM-guided enrichment — 3 prompts only (v3.1)

| Prompt | Granularity | Output / routing |
|---|---|---|
| `table_classifier_v1` | Batched ≤ 10 tables/call | classification, confidence, column roles, direction, statute hints → deterministic routing |
| `table_facts_v1` | Per rate/slab or compliance/form table (chunked if huge) | Self-contained structured facts + applicability + raw Markdown preserved; numeric values must appear in source cells; compliance/form tables also drive Rule/Form stubs + `PRESCRIBES` edges |
| `section_enricher_v1` | **1 unified structured call per Section** (oversized sections split at sub-section boundaries and enriched per part, merged; cached) | Single JSON: `context_header` (2-sentence Contextual Retrieval header), `applicability` (controlled vocab + evidence), `concepts[]` (+aliases), `implicit_links[]` (typed candidates + evidence), `summary` (mapping_explanation included when mapped) + `evidence_quotes[]` |

- **Dropped in v1:** `faq`, `concept_note` generation (synthetic FAQs bloat/outrank statutory text); `structure_repair_v1` (deferred until golden eval shows need; deterministic repairs + review queue handle glitches now); separate `applicability_v1`, `context_header_v1`, `implicit_linker_v1`, `concept_tagger_v1`, `memory_note_v1` prompts (all collapsed into `section_enricher_v1`).
- **Contextual headers (Contextual Retrieval):** stored in `metadata.context_header`; embedding text = `context_header + title + statute_code + markdown_content`; raw Markdown preserved for display/citations. Deterministic template fallback when LLM off: `"From {statute_name}, {chapter/section}: {title} (mapped from {old refs})."`; cached by chunk content hash.
- **Applicability metadata (controlled vocab):**

```json
{
  "statute_year": 2025,
  "assessment_year": "AY 2026-27",
  "tax_year": "TY 2026-27",
  "taxpayer_categories": ["Individual", "HUF", "Firm", "Company", "LLP", "Trust", "AOP/BOI", "Non-resident"],
  "regime": "old|new|both|unspecified",
  "conditions": ["..."]
}
```
  Every non-default value requires an evidence quote. Stored as boolean flags in retrieval metadata (`applies_individual`, `applies_huf`, `applies_firm`, `applies_llp`, `applies_company`, `applies_trust`, `applies_aop_boi`, `applies_non_resident`, `applies_unspecified`, `applies_old_regime`, `applies_new_regime`, `applies_regime_both`) + structured JSON; **used only as soft boost**, never hard LLM-derived filter.
- **Memory notes (`MemoryNote`) kinds in v1:** `summary`, `mapping_explanation`, `table_fact` (produced by `section_enricher_v1` / `table_facts_v1`). Each with `source_uids[]`, `evidence_quotes[]`, `statute_code`, `model`, `prompt_version`, `content_hash`, `confidence`.
- **Concept tagging:** `Concept` vertices (`CONCEPT:<slug>` + aliases) + `TAGGED_WITH` / `RELATES_TO` edges from `section_enricher_v1` concepts; used for query expansion/soft retrieval, not embedded as separate synthetic FAQ notes.

### 7.4 Validation gate (single choke point)

1. Pydantic/JSON-schema validation (strict types, enums, allowed fields).
2. Vertex/edge label + property whitelist; no arbitrary Cypher/IDs; tool/LLM cannot create arbitrary scripts.
3. UID resolution against registry/graph; LLM free-form UIDs rejected; targets must exist or be valid deterministic UID forms.
4. Evidence check: normalized `evidence_quote` must occur in referenced source block/table cell(s) (whitespace/Unicode normalized, min length ~12 chars).
5. Numeric check: every rate/threshold/date/number in a `table_fact` must appear in source row/cells.
6. Confidence threshold (`LLM_MIN_CONFIDENCE=0.6` default) for auto-commit; below → `review_queue` + report.
7. Idempotency/dedup: canonical keys; deterministic facts win conflicts; rejected LLM claims logged with reason.

### 7.5 LTM commit, ledger & incremental behavior

- **Order:** deterministic graph drafts → accepted LLM edges/notes → chunks/notes to FTS → batch embed (contextualized text; validate 2,560 dims; L2 normalize; retries) → VectorStore upsert → graph upsert → atomic `graph.json` save → ledger/checkpoint.
- **Budget:** `LLM_MAX_CALLS_PER_DOC=1500` default; effective budget = `max(required, sections + tables + 50)`; per-run counters & hard stop with resumable ledger; expected reference-bundle usage ~600–750 calls in `auto` (536 section enrichments + ~25–30 classifier batches + ~60–120 table-fact calls), much less with cache.
- **Modes:** `--llm auto | off | full`:
  - `off`: deterministic + template headers, no LLM calls;
  - `auto` (default): batched table classification, table facts, unified section enrichment (cached; skip already-enriched unchanged content);
  - `full`: also enrich short/boilerplate sections and re-run without cache preference.
- **Ledger (SQLite `fts.db`):** `documents` (sha256, filename, statute_code, effective_date, source_path, source_format, metadata, learn_run_id, ingested_at), `learning_runs` (run_id, doc_id, mode, model, prompt_version, status, counts, token usage, cost, timings, errors), `learning_items` (stage/item status accepted/rejected/review + reason + evidence), `llm_cache`, `review_queue`.
- **Reconciliation:** changed document hash ⇒ re-learn and supersede/remove stale chunks/edges/notes for that `doc_id`; unchanged hash + same model/prompt versions ⇒ skip (0 LLM calls).
- **Chunk/vector metadata keys (deduped):** `uid`, `doc_id`, `statute_code`, `entity_type`, `section_number`, `title`, `parent_uid`, `has_full_text`, `source_page`/`page_range`, `mapping_type`, `mapping_remarks`, `memory_kind`, `context_header`, applicability booleans, `confidence`, `method`, `model`, `prompt_version`.

---

## 8. Long-Term Memory Store

### 8.1 All-local embedded backend (sole backend)

All stores are embedded in-process libraries under `LOCAL_KB_DIR`; there is no external database
server, Docker container, or serving process.

| Store | Tech | Contents |
|---|---|---|
| Semantic | ChromaDB `PersistentClient(LOCAL_KB_DIR/"chroma")`; `EphemeralClient` tests | Embeddings of contextualized chunks, table facts, memory notes; deterministic metadata for hard filters + boolean applicability flags for soft boost |
| Structural | NetworkX `MultiDiGraph` → atomic `graph.json` | Statutory + memory graph; idempotent upserts; 1–2 hop traversals |
| Lexical | SQLite `FTS5` (`fts.db`) | Cleaned title/content/context; BM25; sanitized queries |
| Metadata | SQLite tables in `fts.db`; `sessions.db` for STM | `documents`, `learning_runs`, `learning_items`, `llm_cache`, `review_queue`, `sessions`, `session_turns` |

### 8.2 Graph schema

**Vertices:** `Statute`, `Chapter`, `Section`, `SubSection` (`kind` ∈ `sub_section | proviso | explanation | clause`), `Rule`, `Form`, `CircularOrNotification`, `Schedule`, `Concept`, `MemoryNote` (`kind` ∈ `summary | mapping_explanation | table_fact`). Common provenance: `stub`, `has_full_text`, `method`, `confidence`, `learn_run_id`, `source_doc_id`, `source_page`, `model`, `prompt_version`, `evidence`.

**Edges:**

| Edge | From → To | Key props |
|---|---|---|
| `ENACTS` | Statute → Chapter / Schedule | |
| `CONTAINS` | Chapter → Section; Section → SubSection (incl. proviso/explanation) | |
| `MAPS_FROM` | Section (new) → Section (old) | `mapping_type`, `remarks`, `raw_reference`, source provenance |
| `IMPLEMENTED_BY` | Section → Rule | `source`, `reference_text` |
| `PRESCRIBES` | Rule → Form | `reference_text`, optional due-date/threshold metadata |
| `CROSS_REFERENCES` | Section/Rule/Schedule → Section/Rule/Form/Schedule | `reference_text`, `target_kind`, `implicit` (bool) |
| `AMENDED_BY` | Section → Statute | `finance_act`, `effective_date`, `reference_text` |
| `APPLIES_TO` | Section/Rule/Form/MemoryNote → Concept (facet) | `regime`, `assessment_year`, `taxpayer_category`, `confidence` |
| `SUMMARIZES` | MemoryNote → Section/Rule/Form/Chapter/Schedule/Concept/Statute | `kind` |
| `TAGGED_WITH` | statutory node/MemoryNote → Concept | `confidence`, `evidence` |
| `RELATES_TO` | Concept → Concept | `relation`, `weight` |

**UIDs:** `{STATUTE}:{TYPE}:{NORMALIZED_ID}` with types `CH, SEC, SUB, PROV, EXPL, RULE, FORM, CIRC, NOTIF, SCH, TABLE, MEM`; global concepts `CONCEPT:<slug>`; e.g. `ITA_2025:SEC:123`, `ITA_2025:PROV:123-2`, `ITA_2025:MEM:SEC-123-summary`.

### 8.3 Unified retrieval units (`statutory_chunks`)

- Fields: `uid` PK, `doc_id`, `statute_code`, `entity_type` (`section | subsection | proviso | explanation | rule | form | circular | notification | schedule | table_fact | memory_note`), `section_number`, `title`, `markdown_content`, `page_range`, `metadata` JSON, `embedding` (2,560-dim vector).
- Local mapping: canonical chunk rows + FTS5 BM25 index in SQLite `fts.db`; embeddings in the embedded ChromaDB collection (`statutory_chunks`, cosine, precomputed vectors); graph in NetworkX `graph.json`.
- Embedding text derived at embed time: `context_header + title + statute_code + markdown_content` (no instruction for docs; Qwen3 instruction prefix for queries only).
- `metadata`: `context_header`, `parent_uid`, `hierarchy_path`, `has_full_text`, `mapping_type`, `mapping_remarks`, `source_uids[]`, `memory_kind`, `applicability{...}` + boolean flags, `method`, `confidence`, `model`, `prompt_version`.
- **Hard filter keys (deterministic only):** `statute_code`, `entity_type`, `doc_id`.
- **Soft boost keys (LLM-inferred, never hard filters):** regime, taxpayer categories, assessment/tax year; applied post-retrieval in Python RRF/authority reranking.

---

## 9. Serving Agent (LTM + Short-Term Memory)

### 9.1 Short-Term Memory (STM)

Session-scoped (`session_id`); `SessionStore` Protocol with `InMemorySessionStore` (one-shot/tests) and `SQLiteSessionStore` (`LOCAL_KB_DIR/sessions.db`, persistent `chat`/`--session-id`). TTL/pruning.

**Layer 1 — Taxpayer Profile State (structured slots):**

```text
assessee_type:       Individual | HUF | Firm | LLP | Company | Trust | AOP/BOI | Non-resident | Other | None
tax_regime:          New | Old | Unspecified
assessment_year:     "AY 2026-27" / "TY 2026-27" | None
residential_status:  ROR | RNOR | NR | None
extras:              {turnover, business_type, age_category, ...}
provenance[slot]:    {value, source_turn, evidence_quote, confidence, updated_at, superseded[]}
```

Updated post-turn by **`session_updater_v1`** (single structured call with rolling summary; validated slots + evidence quotes; deterministic regex fallback). Never asks twice; newer explicit facts override older ones with history; session isolation.

**Layer 2 — Active Legal Context (working memory):**

```text
active_uids:     [{uid, kind, role, title, turn}]     # MRU retrieved/hydrated/used nodes
active_section:  uid | None
active_mapping:  {new_uid, old_uids[], mapping_type}
last_provisos:   [uid...]                              # for "the second proviso"
recent_topic:    short label
```

Maintained from retrieval results/answer citations each turn; injected into `serving_agent_system_v1` prompt so the reasoning model resolves "the second proviso"/"that section" directly with tool calls (no separate resolver prompt).

**Layer 3 — Conversation Buffer + Rolling Summary:**

Last `STM_MAX_TURNS` (8) turns verbatim; when buffer exceeds `STM_SUMMARY_TRIGGER` (12), older turns compressed by the **same** `session_updater_v1` call (not a separate call); token estimate tracked; summary + turn buffer persisted.

**Lifecycle:** load session → build prompt context → serve → print/stream answer → single post-turn `session_updater_v1` + working-memory update → persist. `--reset-session`, TTL cleanup.

### 9.2 Serving pipeline & latency budget

1. **Deterministic prep (no LLM):** citation extraction (sections, sub-sections, rules, forms, schedules, years, AY/TY, Finance Acts, circulars); baseline retrieval seed (graph traversal for detected entities + hybrid vector/FTS search with deterministic hard filters + applicability soft boost) when citations exist; load STM and assemble system prompt (rules + profile + summary + working memory + recent turns). On follow-ups with working memory, seed `get_chunk`/neighborhood for active entities.
2. **`serving_agent_system_v1`** (`qwen3.8-flash-next`, function calling) — **1 call** for planning+answer; if it emits tool calls, execute and continue up to `SERVING_MAX_TOOL_CALLS=4` (typical 0–2 tool rounds; tool results compact, `[uid]`-tagged, include `has_full_text`). The model handles reference resolution, statute scope, filters and tool choice in one reasoning step.
3. **Tools (strict JSON schemas, validated args):**
   - `resolve_mapping(section, from_act, to_act)` — deterministic both directions; returns UIDs, `mapping_type`, `remarks`, `raw_reference`, `has_full_text` flags, split/merged/omitted status.
   - `get_section_neighborhood(uid, hops=1, include=[provisos, rules, forms, xrefs, notes])` — hydrated parent + children/siblings, implementing rules, prescribed forms, cross-refs, memory notes, mapping info; stubs marked `has_full_text: false`.
   - `hybrid_search(query, filters, top_k)` — vector (Qwen3 instruction query) + FTS5 with RRF; hard filters only `statute_code` / `entity_type` (+ `doc_id`); applicability soft boost; returns context blocks with provenance/has_full_text.
   - `get_chunk(uid)` — small-to-big hydration: returns requested unit + parent Section/SubSection + sibling provisos/explanations (deduped, budget-capped).
4. **Small-to-big hydration & context assembly:** every child hit (proviso/explanation/subsection/clause) hydrates parent + siblings before context is handed to the agent; dedupe by `uid`; authority order **Current Act (2025/2026) → Mapped Prior Act (1961/1962) → Rules → Forms → Circulars/Notifications → Schedules/Remarks → Memory notes**; relevance within tier; context budget `CONTEXT_MAX_CHARS` (24000); each block carries provenance + `has_full_text` + `mapping_remarks` + contextual header.
5. **Deterministic self-verification gate (no LLM):**
   - **Strict `[uid]` tags:** every `[uid]` must exist in retrieved/hydrated/1-hop-expanded context blocks.
   - **Plain-text statutory mentions** (section/rule/form/schedule numbers): must exist in the union of (a) UIDs in context blocks, (b) 1-hop graph neighbors (including stubs), (c) identifiers/numbers appearing verbatim in retrieved context text. Unknown outside union ⇒ hard fail.
   - **Mapping flags:** if the answer discusses an entity with a `MAPS_FROM` edge whose `mapping_type` is `split | merged | omitted` (either direction), the answer must state the mapping status; missing ⇒ hard fail.
   - **Stub disclosure:** if the answer relies on a stub (`has_full_text=false`), it must state that full text is not loaded (e.g., *"Mapped from 1961 Act Section X (full 1961 statutory text not yet loaded in KB)"*); missing ⇒ hard fail.
   - **Groundedness:** legal claims require ≥ 1 citation; absent evidence ⇒ refusal/insufficient-info response.
   - **No reasoning leakage** (`reasoning_content` never in answer/citations).
   - Soft warnings (no repair): regime/AY mismatch with profile; prior-law-only reliance when current law exists.
   - On hard failure: **`answer_repair_v1`** once (only then); if still failing, return best effort + explicit warnings + `VerificationReport`.
6. **Output modes:** `query` (context blocks + JSON, no LLM); `ask` (answer + citations + provenance + verification + `has_full_text` flags + STM delta; tool trace optional); `chat` (interactive with persistent session); library `ServingAgent.ask(...)`.
7. **Post-turn state update (after answer ready/streamed):** single `session_updater_v1` call → profile slot deltas with evidence + rolling summary if triggered; working memory updated deterministically; persist session. Hot-path budget: **1–2 LLM calls** (agent call + optional tool continuation; repair rare; updater after output).

### 9.3 Stub-aware behavior (explicit)

- Stub = node exists from mapping/cross-ref/footnote but has no chunk/full text (`stub=true`, `has_full_text=false`).
- `resolve_mapping`, `get_section_neighborhood`, `hybrid_search` metadata and context headers always expose `has_full_text`.
- Serving prompt rule: never fill un-ingested prior-law/rule/form content from pretraining; answer only from loaded text and explicitly disclose missing text with the stub reference.

---

## 10. External Service Contracts & Prompt Inventory

### 10.1 Gateway (`barsana/gomodel/v1`, OpenAI-compatible)

- Base `http://barsana/gomodel/v1/` (slash-normalized); auth `Authorization: Bearer <key>` from `EMBEDDING_API_KEY` (optional `LLM_API_KEY` override).
- **Embeddings:** `POST /v1/embeddings`, `model=qwen3-embedding-4b`, `encoding_format=float`, validate dim 2,560; batch 16; retries/backoff/jitter on 408/409/429/5xx + transport; Qwen3 query format `Instruct: <EMBEDDING_QUERY_INSTRUCTION>\nQuery: <query>`; documents embedded raw with contextual header prepended.
- **LLM:** `POST /v1/chat/completions`, `model=qwen3.8-flash-next`; live-verified: 262,144 context, 32,768 max output, `function_calling`, `reasoning`, `structured_output`, JSON mode works; returns `content` + `reasoning_content`.
  - Structured calls: `temperature=0`, JSON mode/schema, Pydantic validation; reasoning excluded from memory/answers but usage tracked; handle empty `content` with token-budget retry.
  - Tools: OpenAI `tools`/`tool_choice`; validate args before execution.
  - Client: connect/read/total timeouts, retries, `LLM_CONCURRENCY` semaphore, token/cost accounting, content-hash cache (`model + prompt_version + canonical request`), prompt version registry.
  - Observed pricing metadata (budget estimates): $0.15/M input, $0.50/M output, $0.03/M cached input.

### 10.2 Prompt inventory — 6 prompts total (v3.1)

| Prompt | Side | When called | Output |
|---|---|---|---|
| `table_classifier_v1` | Learning | Batched ≤ 10 uncertain tables/call | classification, confidence, column roles, direction |
| `table_facts_v1` | Learning | Per rate/slab/compliance/form table | self-contained facts + applicability + evidence |
| `section_enricher_v1` | Learning | 1 unified call per Section (cached) | context header + applicability + concepts + implicit links + summary + evidence |
| `serving_agent_system_v1` | Serving | Hot path (1–2 calls incl. tool continuation) | tool calls or final cited answer (handles reference resolution/planning internally) |
| `session_updater_v1` | Serving | Post-turn (after answer) | profile slot deltas + rolling summary (if triggered) |
| `answer_repair_v1` | Serving | **Only** on hard deterministic verifier failure (once) | corrected answer |

**Deferred:** `structure_repair_v1`, FAQ/concept-note generation.

---

## 11. Configuration

`.env` / env via pydantic-settings; no hardcoded URLs/keys; `.env` git-ignored. Existing keys + planned additions (`.env.example` is canonical; Postgres/AGE settings were removed in v3.2):

| Variable | Default | Purpose |
|---|---|---|
| `LOCAL_KB_DIR` | `./.local_kb` | All-local embedded storage: Chroma, graph.json, fts.db, sessions.db |
| `DOCUMENTS_DIR` | `./data/examples` | Offline bundles root |
| `EMBEDDING_API_URL`, `EMBEDDING_MODEL=qwen3-embedding-4b`, `EMBEDDING_DIM=2560`, `EMBEDDING_API_KEY`, `EMBEDDING_BATCH_SIZE=16`, `EMBEDDING_TIMEOUT_SECONDS=120`, `EMBEDDING_MAX_RETRIES=3`, `EMBEDDING_QUERY_INSTRUCTION` | current | Embeddings + gateway key |
| `LLM_BASE_URL=http://barsana/gomodel/v1`, `LLM_MODEL=qwen3.8-flash-next`, `LLM_API_KEY` (blank → EMBEDDING_API_KEY), `LLM_ENABLED=true`, `LLM_TIMEOUT_SECONDS=180`, `LLM_MAX_RETRIES=3`, `LLM_MAX_OUTPUT_TOKENS=4096`, `LLM_TEMPERATURE=0`, `LLM_CONCURRENCY=2`, `LLM_CACHE_ENABLED=true`, `LLM_MIN_CONFIDENCE=0.6` | current | LLM client & validation |
| `LLM_MAX_CALLS_PER_DOC` | **`1500`** | Learning call budget guard (scales to `max(cap, sections + tables + 50)`) |
| `LEARN_LLM_MODE` | `auto` | Default learning LLM mode (`auto|off|full`) |
| `STM_MAX_TURNS` | `8` | Verbatim turns kept in STM |
| `STM_SUMMARY_TRIGGER` | `12` | Turns before rolling summary compression |
| `STM_DB_PATH` | `./.local_kb/sessions.db` | SQLite session store path |
| `STM_TTL_HOURS` | `72` | Session expiry |
| `VECTOR_COLLECTION_NAME=statutory_chunks`, `VECTOR_TOP_N=30`, `FTS_TOP_N=30`, `RRF_K=60`, `GRAPH_MAX_HOPS=2`, `EXPANSION_TOP_K=5`, `DEFAULT_QUERY_TOP_K=8`, `CONTEXT_MAX_CHARS=24000`, `SERVING_MAX_TOOL_CALLS=4` | current | Retrieval / serving |
| `LOG_LEVEL=INFO` | current | Logging |

No `DOCLING_*` variables. No external database/Docker variables: storage is always all-local
embedded (`STORAGE_BACKEND`, `DATABASE_URL`, `POSTGRES_*` removed in v3.2; stale values ignored).

---

## 12. CLI & Library Surface

```text
virtual-ca --version
virtual-ca learn <bundle-or-dir> [--statute CODE] [--llm auto|off|full] [--force]
                                 [--dry-run] [--limit-sections N] [--report PATH]
virtual-ca query "<question>"    [--top-k N] [--json] [--statute CODE] [--session-id ID]
virtual-ca ask   "<question>"    [--top-k N] [--json] [--session-id ID] [--show-trace]
virtual-ca chat                  [--session-id ID] [--new-session] [--reset-session]
virtual-ca stats                 [--json]      # docs, sections, rules, forms, edges, chunks, notes
virtual-ca review                [--json]      # rejected/low-confidence proposals
```

Library: `VirtualCA(config)` with `.learn()`, `.query()`, `.ask()`, `.session()`; direct `LearningAgent`, `ServingAgent` for tests/automation. `--json` emits Pydantic-serialized responses for all commands.

---

## 13. Repository Layout

```text
virtual-ca/
├── ARCHITECTURE.md          # authoritative v3.2 design contract
├── PROPOSAL.md              # this v3.2 implementation blueprint
├── AGENTS.md                # conventions, invariants, progress log
├── README.md
├── pyproject.toml
├── .env.example / .env
├── data/examples/           # offline bundles (git-ignored)
├── scripts/integration_check.py                  # Phase 6
├── src/virtual_ca/
│   ├── __init__.py, cli.py, py.typed
│   ├── config.py            # pydantic-settings (Phase 1)
│   ├── models.py            # SourceDocument, Chunk, Table, Graph, MemoryNote, Query/Answer, STM (Phase 1)
│   ├── clients/
│   │   ├── embeddings.py    # Qwen3 embedding client (Phase 2)
│   │   └── llm.py           # chat/JSON/tools/cache/usage (Phase 2)
│   ├── prompts/             # 6 versioned prompt templates + hashes (Phase 4-5)
│   ├── documents/
│   │   ├── loader.py        # bundle discovery + SourceDocument builder (Phase 2)
│   │   ├── formats.py       # Docling JSON variants, MD fallback, metadata inference (Phase 2)
│   │   ├── tables.py        # grid builder, classifier routing, row state machine (Phase 2-3)
│   │   ├── segmentation.py  # hierarchy splitter incl. provisos/explanations (Phase 3)
│   │   └── normalize.py     # identifiers → UIDs, applicability vocab (Phase 3)
│   ├── learning/
│   │   ├── agent.py         # LearningAgent orchestrator + modes (Phase 3-4)
│   │   ├── extractors.py    # deterministic mapping/xref/footnote/amendment extractors (Phase 3)
│   │   ├── enrichment.py    # table_classifier, table_facts, section_enricher (Phase 4)
│   │   ├── validator.py     # ProposalValidator (schema/UID/evidence/numeric) (Phase 4)
│   │   ├── memory.py        # LTM committer + contextual embedding batches (Phase 4)
│   │   └── ledger.py        # runs/items/review queue, incremental skip (Phase 3-4)
│   ├── serving/
│   │   ├── analyzer.py      # deterministic citation extraction (Phase 5)
│   │   ├── rrf.py           # RRF fusion + soft applicability boost (Phase 5)
│   │   ├── retrieval.py     # hybrid search + graph traversal + expansion + hydration (Phase 5)
│   │   ├── stm.py           # session store, profile, working memory, buffer/summary (Phase 5)
│   │   ├── tools.py         # tool schemas + execution (+ has_full_text) (Phase 5)
│   │   ├── verifier.py      # deterministic citation/mapping/stub verification (Phase 5)
│   │   ├── agent.py         # ServingAgent loop + repair + updater (Phase 5)
│   │   └── context.py       # authority ordering + provenance rendering (Phase 5)
│   └── storage/
│       ├── protocols.py, factory.py  # VectorStore, GraphStore, FTSStore, registry/ledger, SessionStore (Phase 1)
│       └── local/           # embedded chroma, networkx, sqlite FTS + metadata/session tables (Phase 1/5)
└── tests/
    ├── unit/
    ├── integration/
    ├── fixtures/            # synthetic + trimmed DoclingDocument fixtures
    └── eval/                # golden queries + expected citations/mappings (Phase 6)
```

---

## 14. Testing, Evaluation & Acceptance Gates

### 14.1 Unit tests (offline, no network)

- **Storage contracts:** Chroma `EphemeralClient`, in-memory NX, SQLite `:memory:`; upsert/query/delete/count; idempotent upserts; 1–2 hop traversal; FTS identifiers; `tmp_path` graph round-trip.
- **Loader:** raw DoclingDocument, wrapped `json_content`, Markdown-only, multi-doc bundle, metadata inference, furniture stripping, `body.children` order, artifacts ignored.
- **Tables:** offsets/spans; header state; continuation across pages (section 532); row typing; multi-section cells; bracket repair (`45/46`, `55`); degraded rotated tables excluded; `table_classifier` routing via `MockTransport`; invalid column-role rejection.
- **Segmentation:** run-in headings, monotonic splitter, mid-block start, proviso/explanation extraction, schedules/rules/forms; reference-bundle regression (local, skipped if folder absent): 910 pages, 303 tables, 29 mapping tables, 43 degraded, 536/536 sections or report, glitch repairs.
- **Deterministic graph:** UIDs, `MAPS_FROM` direction/mapping types, explicit xrefs/guards, footnotes (`IMPLEMENTED_BY`, `PRESCRIBES`, `AMENDED_BY`), stub flags.
- **LLM/validator (`MockTransport`):** JSON mode, `reasoning_content`/empty content handling, retries, cache hits, tool parsing; validator rejects bad schema/disallowed labels/unknown UID/false evidence quote/mismatched numeric facts; accepted proposals idempotent; table classifier batching ≤ 10; budget cap stops with resumable ledger.
- **Serving:** citations, RRF + soft boost (no hard LLM filter!), authority order, provenance; **small-to-big hydration** (proviso hit returns parent section + siblings); tools `has_full_text` on stubs; deterministic verifier: strict `[uid]`, union-based plain-text mention check, mapping flags, stub disclosure, groundedness; repair only on hard failure; STM slots/override/evidence, working-memory reference ("second proviso"), rolling summary via `session_updater_v1`, session isolation/TTL; prompt call-count assertions (hot path ≤ 2 LLM calls on scripted turn; updater after).

### 14.2 Golden evaluation set (Phase 6, `tests/eval/`)

~30–40 curated queries + multi-turn scripts: direct lookups, 1961↔2025 mappings (direct/split/merged/new/omitted), rules/forms, rate/slab/threshold, conceptual, follow-ups. Metrics: Hit@8, MRR, mapping-pair recall, citation resolution rate (100%), unsupported claim rate (0%), mapping-flag completeness (100%), stub disclosure accuracy, STM slot accuracy/follow-up resolution, table classification accuracy, learning token/cost/latency. **Gate: Hit@8 ≥ 0.90 (release gate).**

### 14.3 Integration & live checks (`scripts/integration_check.py`)

1. `/gomodel/v1/models` + chat + JSON-mode + tool-call smoke (`qwen3.8-flash-next`).
2. Embeddings dim == 2560.
3. Mini offline learn (trimmed fixture) → query/ask with live LLM → citations valid.
4. Optional real-bundle learn report + `stats`. Non-zero exit on failure; keys never printed.

---

## 15. Observability, Cost & Privacy

- Structured logging (`LOG_LEVEL`), run IDs, per-stage timers/counters; per-run and per-turn token/cost accounting (cache hits tracked), budget guards.
- `learn_report.json` + `virtual-ca review` for accepted/rejected/review proposals; `--json` everywhere for automation.
- Privacy/security: gateway key only in `.env`; sessions local SQLite; document text treated as untrusted data in prompts (delimited, no instruction following from content); fixed local tool whitelist, validated args, no shell/network tools; grounding + refusal; no `reasoning_content` leakage; legal disclaimer in answers.

---

## 16. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| LLM hallucinates mappings/facts | Wrong legal links | LLM only classifies schema/roles/facts with evidence; deterministic parsers build edges; numeric + evidence validation; reject → review queue |
| Rotated/garbled schedule tables | Lost schedule mappings | Flag degraded, exclude from edges, preserve as context; optional future rotated re-OCR |
| Run-in headings / mid-block starts missed | Missing chunks/edges | Monotonic splitter + coverage report; deterministic repairs; `structure_repair_v1` only if eval demands |
| LLM cost/latency explosion | Budget blow-up | 3 unified learning prompts, batching, cache, `--llm off` fallback, 1500 cap + ledger; serving hot path 1–2 calls |
| Chroma hard-filter recall misses | Silent misses | Hard filter only deterministic metadata; applicability boolean flags + post-RRF soft boost |
| Detached provisos | Misleading context | Small-to-big hydration (parent + siblings) before agent/context |
| Verifier false positives | Unnecessary repairs/refusals | Strict `[uid]` + union-based plain-text mention validation; repair only on hard failure; soft warnings separate |
| Stub fabrication from pretraining | Wrong prior-law claims | `has_full_text=false` everywhere + prompt rule requiring explicit missing-text disclosure |
| STM wrong client facts / drift | Wrong advice | Post-turn slot extractor with evidence, override history, profile displayed, session isolation, reset |
| Local KB growth (Chroma/`graph.json`/SQLite) | Slower loads at very large scale | Reference KB is ~4k chunks / ~7k edges; embedded stores handle it in-process; Protocols + contract suites isolate any future adapter need |
| Prompt injection from document text | Misbehavior | Untrusted-data delimiting, fixed tools, validation gate, no secrets in prompts |
| Session store growth | Disk bloat | TTL, rolling summaries, bounded turns, prune |

---

## 17. Phased Implementation Plan (MVP-First)

Estimates are indicative; every phase ends with green `ruff`, `mypy`, `pytest`, updated `AGENTS.md`.

### Phase 0 — Bootstrap ✅ (done)

Packaging, tooling, package skeleton, offline bundle docs, `.env` key, LLM live probe.

### Phase 1 — Foundation (≈1–1.5 days)

Config (all env vars incl. v3.1 additions; URL normalization; key fallback), Pydantic models
(SourceDocument/Block, Table/TableManifest, Chunk, Graph, Applicability, MemoryNote, Query/Answer/
Verification, Session), Protocols (`VectorStore`, `GraphStore`, `FTSStore`, `DocumentRegistry`,
`LearningLedger`, `SessionStore`), local adapters (Chroma, NetworkX, SQLite FTS + metadata tables).
**Accept:** contract tests + config tests green; 2,560-dim fake vector round-trip; graph 1–2 hop;
FTS identifiers; idempotent upserts.

### Phase 2 — Clients + Offline Smart Loader (≈2 days)

Embedding client; LLM client (chat/JSON/tools, `reasoning_content`, cache, usage, retries, concurrency);
bundle loader + format adapters (raw/wrapped/MD/metadata inference, `body.children` order, furniture
strip); deterministic table pre-parser + `TableManifest`; baseline segmenter; trimmed fixtures from
reference bundle; prompt registry skeleton.
**Accept:** reference bundle loads to canonical blocks/303 tables; `MockTransport` tests; env-gated
live smoke (embeddings dim + LLM chat/JSON/tools).

### Phase 3 — Deterministic Learning Core (≈2 days)

Table/row state machine (row typing, header state, cross-page carry-over, spans, repairs, mapping types);
normalization/UIDs; hierarchy segmentation (sections/provisos/explanations/chapters/schedules/rules/forms/
footnotes); deterministic extractors (`MAPS_FROM`, `CROSS_REFERENCES`, `IMPLEMENTED_BY`, `PRESCRIBES`,
`AMENDED_BY`, stubs); chunk drafts; ledger; `learn --llm off`.
**Accept:** reference-bundle assertions pass; deterministic graph + chunks built; idempotent re-run
0 net changes.

### Phase 4 — Lean Learning Agent + LTM Commit (≈2–3 days) — *(unified 3-prompt learning)* ✅ (done)

`table_classifier_v1` (batched), `table_facts_v1`, `section_enricher_v1` (1 unified call/section:
context header + applicability + concepts + implicit links + summary); validator (all gates);
contextual embedding batches + LTM commit (graph/FTS/Chroma, reconciliation, report); review queue;
`learn` CLI (`--llm auto|off|full`, `--dry-run`, `--force`); budget cap (`LLM_MAX_CALLS_PER_DOC=1500`).
**Accept:** full LTM built for `income-tax-act-2025-india`; all proposals validated/audited; unchanged
re-run 0 LLM calls; memory notes (`summary`, `mapping_explanation`, `table_fact`) retrievable.

### Phase 5 — Lean Serving + STM (≈2–3 days) — **MVP milestone** ✅ (done)

Deterministic citation extraction; RRF + applicability soft boost; graph traversal + 1-hop expansion;
small-to-big hydration; authority context assembly; STM (`SQLiteSessionStore`, profile/working memory/
buffer+summary); Serving Agent with 4 tools + bounded loop; deterministic verifier + conditional repair;
`session_updater_v1`; CLI `query`, `ask`, `chat`, `stats`.
**Accept:** `learn --llm auto` + `chat` works end-to-end on `ITA_2025`; scripted multi-turn dialogue
(profile + "second proviso" + stub disclosure) passes; hot path ≤ 2 LLM calls; citations 100% valid;
small-to-big hydration verified; gate: **local golden eval Hit@8 ≥ 0.90** (initial eval built here).

### Phase 6 — Evaluation, Hardening & Live Integration (≈1–2 days) ✅ (done)

Golden evaluation runner (`tests/eval/`), metrics report (`tests/eval/eval_report.json`),
failure-driven tuning (context selection/budgets, expansion decay, title boost, FTS BM25
column weights, table heuristics), `structure_repair_v1` deferred (deterministic repairs leave
no eval gaps), live `scripts/integration_check.py` (barsana `/models` + chat/JSON/tool smoke,
2,560-dim embeddings, mini learn → query/ask, optional real bundle).
**Accept:** eval thresholds from §3 met (all gates pass; synthetic Hit@8 1.000, reference
Hit@8 1.000, mapping-pair recall 1.000, citation resolution 100%, unsupported claims 0%,
mapping flags 100%, stub disclosure 100%, STM slots 100%, table classification 100%);
integration script passes live; docs updated.

**Total:** MVP (Phases 1–5) ≈ 8–10 dev-days; full (Phases 1–6) ≈ 10–12 dev-days. Storage remains
all-local embedded (ChromaDB + NetworkX + SQLite); there is no Postgres/AGE/pgvector phase.

```text
Phase 1 ─► Phase 2 ─► Phase 3 ─► Phase 4 ─► Phase 5 (MVP) ─► Phase 6 (eval gate Hit@8 ≥ 0.90 + live integration)
```

---

## 18. End-to-End Walkthroughs

### Learning: reference bundle

```powershell
.\.venv\Scripts\virtual-ca.exe learn data\examples\income-tax-act-2025-india --statute ITA_2025 --llm auto
```

Discover → fingerprint → load 910 pages → 303 table manifests → batched `table_classifier_v1`
(29 mapping, 43 degraded schedule, rest rate/compliance/body) → deterministic segmentation (536
sections, provisos/explanations, schedules, footnotes) → deterministic graph (`MAPS_FROM` with glitch
repairs, cross-refs, rule/form links, amendments) → `table_facts_v1` + `section_enricher_v1`
(context headers, applicability booleans, concepts, implicit links, summaries/mapping explanations) →
validation gate → contextualized embeddings (2,560-dim) + FTS + graph commit → report/ledger.

### Serving: multi-turn

```text
Turn 1: "My client is an individual opting for the new regime for AY 2026-27, business turnover
         ₹8 crore. Is tax audit applicable?"
  → Deterministic prep extracts citations; baseline retrieval + profile-loaded prompt → 1 agent call:
    hybrid_search (hard filter statute_code/entity_type; soft boost regime=new, category=Individual, AY=2026-27)
    → get_section_neighborhood(tax-audit section) → resolve_mapping(...)
    → answer cites current section/rule/form, states 1961 mapping status + has_full_text flags.
  → Deterministic verifier passes → print answer → session_updater_v1 updates profile slots + working
    memory (active_section, active_mapping, last_provisos) → persist.

Turn 2: "Does the second proviso apply if turnover is under 10 crore?"
  → Agent receives working memory (active section + last_provisos) directly; resolves "second proviso"
    itself in 1 call; get_chunk(proviso uid) hydrates parent section + sibling provisos (small-to-big)
    → answer cites proviso + parent + threshold rule; verifier checks citations/mapping/stub rules;
    post-turn updater merges new turnover fact ("under 10 crore") into profile/summary.
```

---

## 19. Future Extensions

- `structure_repair_v1` for residual ambiguous boundaries/cells (only if eval requires).
- HTTP API / UI over `VirtualCA` facade and `ServingAgent`.
- Additional statutes: ITR 2026, ITA 1961, ITR 1962, Finance Acts, circulars/notifications (resolving
  stubs into full-text nodes).
- Re-OCR rotated schedule-mapping pages to add schedule-level `MAPS_FROM`.
- Optional reranker / concept-graph query expansion; auto-tuned RRF/authority weights from golden set.
- Multi-user sessions/auth, session export/import, encrypted local session store.

---

*This v3.2 proposal is now folded into `ARCHITECTURE.md` v3.2. Implementation starts at Phase 1.*
