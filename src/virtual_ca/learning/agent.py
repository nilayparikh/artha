"""Deterministic Learning Agent: bundle → validated LTM commit (no LLM).

Phase 3 pipeline: fingerprint (registry SHA-256 skip) → manifests → mapping
table state machine → expected-sequence segmentation → hierarchy (chapters,
schedules, sub-units) → deterministic extractors (graph) → chunk drafts →
validation gate → commit (graph + FTS; vectors arrive with Phase 4
embeddings) → ledger. Idempotent: unchanged bundles are skipped; ``force``
reconciles by ``doc_id`` with zero net changes.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from pydantic import Field

from virtual_ca.config import Settings
from virtual_ca.documents.loader import BundleLoadError, SourceBundleLoader
from virtual_ca.documents.mapping_tables import parse_mapping_tables
from virtual_ca.documents.normalize import make_uid
from virtual_ca.documents.segmentation import (
    ChapterSpan,
    SectionSpan,
    SubUnit,
    detect_chapters,
    detect_schedules,
    segment_sections,
    span_text,
    split_sub_units,
)
from virtual_ca.documents.tables import build_manifests
from virtual_ca.learning.chunks import build_chunks, render_table_markdown
from virtual_ca.learning.committer import MemoryCommitter
from virtual_ca.learning.extractors import build_deterministic_graph
from virtual_ca.learning.validator import validate_deterministic_commit
from virtual_ca.models import (
    DocumentRecord,
    LearningItem,
    LearningRun,
    LearnMode,
    SourceDocument,
    TableManifest,
    _Model,
)
from virtual_ca.storage.factory import Storage

logger = logging.getLogger(__name__)


class LearningReport(_Model):
    """Outcome of one learning run (or of an unchanged-bundle skip)."""

    run_id: str = ""
    doc_id: str = ""
    status: str = "completed"  # completed | unchanged | failed | dry_run
    counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    error: str | None = None


class LearningAgent:
    """Deterministic-only learning agent (LLM enrichment arrives in Phase 4)."""

    def __init__(self, storage: Storage, *, settings: Settings | None = None) -> None:
        self._storage = storage
        self._settings = settings if settings is not None else Settings()
        self._committer = MemoryCommitter(storage.graph, storage.fts)

    async def learn_document(
        self,
        doc: SourceDocument,
        *,
        run_id: str | None = None,
        mode: LearnMode = "off",
        force: bool = False,
        dry_run: bool = False,
    ) -> LearningReport:
        """Learn one loaded document deterministically."""
        if mode == "full":
            raise NotImplementedError(
                "learn --llm full requires Phase 4 enrichment (not yet implemented)"
            )
        warnings: list[str] = []
        if mode == "auto":
            warnings.append(
                "learn --llm auto falls back to deterministic-only until Phase 4 enrichment"
            )

        registry = self._storage.registry
        existing = registry.get(doc.doc_id) or registry.get_by_sha256(doc.sha256)
        if existing is not None and not force:
            return LearningReport(
                run_id=existing.learn_run_id or "",
                doc_id=doc.doc_id,
                status="unchanged",
                counts={},
                warnings=[
                    f"document {doc.filename} already learned (SHA-256 {doc.sha256[:12]}...); "
                    "use --force to re-learn"
                ],
            )

        run = LearningRun(
            run_id=run_id or uuid.uuid4().hex,
            doc_id=doc.doc_id,
            mode="off" if mode == "auto" else mode,
            model=None,
            prompt_version=None,
            status="running",
        )
        if not dry_run:
            self._storage.ledger.create_run(run)

        try:
            report = self._learn_committed(
                doc, run, warnings=warnings, dry_run=dry_run, force=force
            )
            if not dry_run:
                self._storage.ledger.finish_run(
                    run.run_id,
                    status="completed",
                    counts=report.counts,
                )
                self._storage.registry.upsert(
                    DocumentRecord(
                        doc_id=doc.doc_id,
                        sha256=doc.sha256,
                        filename=doc.filename,
                        statute_code=doc.metadata.statute_code,
                        effective_date=doc.metadata.effective_from,
                        source_path=doc.source_path,
                        source_format=doc.source_format,
                        metadata=doc.metadata.model_dump(mode="json"),
                        learn_run_id=run.run_id,
                    )
                )
            return report
        except Exception as exc:  # pragma: no cover - safety net for ledger closure
            logger.exception("learning run %s failed", run.run_id)
            if not dry_run:
                self._storage.ledger.finish_run(run.run_id, status="failed", error=str(exc))
            return LearningReport(
                run_id=run.run_id,
                doc_id=doc.doc_id,
                status="failed",
                error=str(exc),
                warnings=warnings,
            )

    async def learn_bundle(
        self,
        path: Path | str,
        *,
        statute_override: str | None = None,
        run_id: str | None = None,
        mode: LearnMode = "off",
        force: bool = False,
        dry_run: bool = False,
    ) -> list[LearningReport]:
        """Load a bundle (file or directory) and learn every document in it."""
        bundle_path = Path(path)
        try:
            documents = _load_bundle_documents(bundle_path, statute_override)
        except BundleLoadError as exc:
            raise BundleLoadError(f"cannot load bundle {bundle_path}: {exc}") from exc
        reports: list[LearningReport] = []
        for document in documents:
            reports.append(
                await self.learn_document(
                    document, run_id=run_id, mode=mode, force=force, dry_run=dry_run
                )
            )
        return reports

    def _learn_committed(
        self,
        doc: SourceDocument,
        run: LearningRun,
        *,
        warnings: list[str],
        dry_run: bool,
        force: bool,
    ) -> LearningReport:
        statute_code = doc.metadata.statute_code
        statute_name = doc.metadata.statute_name or f"{statute_code} compendium"

        manifests = build_manifests(doc)
        parsed = parse_mapping_tables(doc, manifests)
        warnings.extend(parsed.warnings)
        mappings = parsed.mappings
        expected = sorted({m.new_section_number for m in mappings}) if mappings else None
        segmentation = segment_sections(doc.blocks, expected=expected)
        warnings.extend(segmentation.warnings)

        chapters = detect_chapters(doc.blocks)
        schedules = detect_schedules(doc.blocks)

        section_texts: dict[str, str] = {}
        lead_by_section: dict[str, str] = {}
        sub_units_by_section: dict[str, list[SubUnit]] = {}
        for span in segmentation.sections:
            text = span_text(
                doc.blocks,
                start_block=span.start_block,
                start_offset=span.start_offset,
                end_block=span.end_block,
                end_offset=span.end_offset,
            )
            if not text.strip():
                warnings.append(f"section {span.section_id}: empty span text")
                continue
            section_texts[span.section_id] = text
            lead, units = split_sub_units(text)
            lead_by_section[span.section_id] = lead
            sub_units_by_section[span.section_id] = units

        chapter_for_section = {
            span.section_id: _chapter_uid_for(chapters, span.start_block, statute_code)
            for span in segmentation.sections
        }

        graph = build_deterministic_graph(
            doc_id=doc.doc_id,
            statute_code=statute_code,
            statute_name=statute_name,
            statute_year=doc.metadata.year,
            status=doc.metadata.status,
            mapping_direction=doc.metadata.mapping_direction,
            mappings=mappings,
            chapter_titles=parsed.chapter_titles,
            sections=segmentation.sections,
            section_texts=section_texts,
            sub_units_by_section=sub_units_by_section,
            chapters=chapters,
            schedules=schedules,
            blocks=doc.blocks,
            run_id=run.run_id,
        )
        warnings.extend(graph.warnings)

        table_attachments = self._table_attachments(
            doc, parsed.manifests, segmentation.sections, warnings
        )
        chunks, chunk_warnings = build_chunks(
            doc=doc,
            statute_name=statute_name,
            sections=segmentation.sections,
            section_texts=section_texts,
            lead_by_section=lead_by_section,
            sub_units_by_section=sub_units_by_section,
            chapter_for_section=chapter_for_section,
            schedules=schedules,
            mapping_by_id={m.new_section_id: m for m in mappings},
            table_attachments=table_attachments,
        )
        warnings.extend(chunk_warnings)

        evidence_texts = dict(section_texts)
        for block in doc.blocks:
            if block.kind == "table" and block.table is not None:
                evidence_texts[block.block_id] = "\n".join(
                    f"row {index}: {' | '.join(row)}" for index, row in enumerate(block.table.grid)
                )
            elif block.text:
                evidence_texts[block.block_id] = block.text
        validation = validate_deterministic_commit(
            nodes=graph.nodes,
            edges=graph.edges,
            chunks=chunks,
            evidence_texts=evidence_texts,
        )
        rejected = validation.rejected

        counts = {
            "sections": len(segmentation.sections),
            "mappings": len(mappings),
            "chapters": len(chapters),
            "schedules": len(schedules),
            "sub_units": sum(len(units) for units in sub_units_by_section.values()),
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "chunks": len(chunks),
            "cross_references": sum(
                1 for edge in graph.edges if edge.edge_type == "CROSS_REFERENCES"
            ),
            "maps_from_edges": sum(1 for edge in graph.edges if edge.edge_type == "MAPS_FROM"),
            "degraded_tables": sum(
                1 for manifest in parsed.manifests if manifest.quality == "degraded"
            ),
        }

        if not dry_run:
            self._committer.commit(
                doc_id=doc.doc_id,
                nodes=graph.nodes,
                edges=graph.edges,
                chunks=chunks,
                force=force,
            )
            self._record_ledger_items(run.run_id, counts, rejected)

        return LearningReport(
            run_id=run.run_id,
            doc_id=doc.doc_id,
            status="dry_run" if dry_run else "completed",
            counts=counts,
            warnings=warnings,
            rejected=rejected,
        )

    def _table_attachments(
        self,
        doc: SourceDocument,
        manifests: list[TableManifest],
        sections: list[SectionSpan],
        warnings: list[str],
    ) -> dict[str, str]:
        """Render non-mapping body tables and attach them to enclosing sections."""
        excluded = {
            manifest.table_id
            for manifest in manifests
            if manifest.classification
            in ("comparative_mapping_table", "degraded_unreadable", "toc", "index")
        }
        attachments: dict[str, str] = {}
        blocks = doc.blocks
        section_starts = sorted((span.start_block, span.section_id) for span in sections)
        for index, block in enumerate(blocks):
            if block.kind != "table" or block.table is None or block.block_id in excluded:
                continue
            markdown = render_table_markdown(block.table.grid)
            if not markdown:
                continue
            section = _section_for_block(section_starts, index)
            if section is None:
                warnings.append(f"table {block.block_id}: no enclosing section for attachment")
                continue
            current = attachments.get(section, "")
            if len(current) + len(markdown) > 20000:
                warnings.append(f"table {block.block_id}: attachment size cap reached")
                continue
            attachments[section] = f"{current}\n\n{markdown}".strip() if current else markdown
        return attachments

    def _record_ledger_items(
        self, run_id: str, counts: dict[str, int], rejected: list[str]
    ) -> None:
        ledger = self._storage.ledger
        for stage, count in sorted(counts.items()):
            ledger.record_item(
                LearningItem(
                    run_id=run_id,
                    stage="deterministic",
                    item_id=f"summary-{stage}",
                    status="accepted",
                    payload={"count": count},
                )
            )
        for index, message in enumerate(rejected):
            ledger.record_item(
                LearningItem(
                    run_id=run_id,
                    stage="validation",
                    item_id=f"reject-{index}",
                    status="rejected",
                    reason=message,
                )
            )


def _chapter_uid_for(
    chapters: list[ChapterSpan], block_index: int, statute_code: str
) -> str | None:
    containing: ChapterSpan | None = None
    for chapter in chapters:
        if chapter.start_block <= block_index:
            containing = chapter
        else:
            break
    return make_uid(statute_code, "CH", containing.roman) if containing else None


def _load_bundle_documents(bundle_path: Path, statute_override: str | None) -> list[SourceDocument]:
    loader = SourceBundleLoader(statute_override=statute_override)
    if bundle_path.is_dir():
        return loader.load_directory(bundle_path)
    return [loader.load_file(bundle_path)]


def _section_for_block(section_starts: list[tuple[int, str]], block_index: int) -> str | None:
    found: str | None = None
    for start, section_id in section_starts:
        if start <= block_index:
            found = section_id
        else:
            break
    return found
