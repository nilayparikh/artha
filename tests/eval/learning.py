"""Evaluation of table classification heuristics and Learning Agent cost/safety."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tests.unit.learning.helpers import make_document, make_llm, table_block, text_block
from tests.unit.serving.helpers import make_lexical_embeddings, make_settings, make_storage
from virtual_ca.documents.tables import build_table_manifest
from virtual_ca.learning.agent import LearningAgent


@dataclass
class TableCase:
    case_id: str
    caption: str | None
    heading: str | None
    grid: list[list[str]]
    expected: str


@dataclass
class TableClassificationMetrics:
    total: int
    correct: int
    accuracy: float
    cases: list[dict[str, Any]] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return self.accuracy >= 0.90

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "gate_passed": self.gate_passed,
            "cases": self.cases,
        }


@dataclass
class LearningMetrics:
    status: str
    sections: int
    tables: int
    tables_classified: int
    sections_enriched: int
    memory_notes: int
    chunks: int
    llm_calls: int
    cache_hits: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    accepted_items: int
    rejected_items: int
    review_items: int
    proposal_safety_rate: float
    table_classification_accuracy: float
    warnings: int = 0

    @property
    def gate_passed(self) -> bool:
        return (
            self.status == "completed"
            and self.llm_calls > 0
            and self.rejected_items == 0
            and self.proposal_safety_rate >= 1.0
            and self.table_classification_accuracy >= 0.90
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "sections": self.sections,
            "tables": self.tables,
            "tables_classified": self.tables_classified,
            "sections_enriched": self.sections_enriched,
            "memory_notes": self.memory_notes,
            "chunks": self.chunks,
            "llm_calls": self.llm_calls,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "latency_ms": self.latency_ms,
            "accepted_items": self.accepted_items,
            "rejected_items": self.rejected_items,
            "review_items": self.review_items,
            "proposal_safety_rate": self.proposal_safety_rate,
            "table_classification_accuracy": self.table_classification_accuracy,
            "warnings": self.warnings,
            "gate_passed": self.gate_passed,
        }


def table_cases() -> list[TableCase]:
    """Labeled synthetic tables covering the taxonomy and heuristic edge cases."""
    return [
        TableCase(
            case_id="mapping-caption",
            caption="Comparative mapping table",
            heading=None,
            grid=[
                ["Section No.", "Heading", "Page", "Parallel Section"],
                ["15", "Salaries", "45", "17"],
                ["16", "Income from salary", "46", "17"],
            ],
            expected="comparative_mapping_table",
        ),
        TableCase(
            case_id="mapping-4col-shape",
            caption=None,
            heading=None,
            grid=[
                ["Section No.", "Chapter heading", "Page", "Parallel Section(s) of 1961 Act"],
                ["15", "Salaries", "45", "17"],
            ],
            expected="comparative_mapping_table",
        ),
        TableCase(
            case_id="degraded-rotated",
            caption=None,
            heading=None,
            grid=[
                ["Act, 1961 Parallel Sections of Income-tax Act, 1961", "Pg. No.", "10"],
                ["Income-tax Pg. No.", "", "", ""],
                ["10", "10(23AA)", "", ""],
            ],
            expected="degraded_unreadable",
        ),
        TableCase(
            case_id="rate-caption",
            caption="Rate slab for FY 2026-27",
            heading=None,
            grid=[["Slab (Rs.)", "Rate"], ["Up to 2,50,000", "Nil"], ["Above 5,00,000", "5%"]],
            expected="rate_or_slab_table",
        ),
        TableCase(
            case_id="rate-cells-only",
            caption=None,
            heading=None,
            grid=[["Slab (Rs.)", "Rate"], ["Up to 2,50,000", "Nil"], ["Above 5,00,000", "5%"]],
            expected="rate_or_slab_table",
        ),
        TableCase(
            case_id="compliance-caption",
            caption="Form 3CD particulars",
            heading=None,
            grid=[["Form No.", "Particulars", "Rule"], ["3CD", "Audit report", "10"]],
            expected="compliance_or_form_table",
        ),
        TableCase(
            case_id="compliance-cells-only",
            caption=None,
            heading=None,
            grid=[
                ["Form No.", "Particulars", "Due date"],
                ["3CD", "Audit report", "30 September"],
            ],
            expected="compliance_or_form_table",
        ),
        TableCase(
            case_id="toc",
            caption="Table of Contents",
            heading=None,
            grid=[["Chapter", "Title"], ["I", "Preliminary"]],
            expected="toc",
        ),
        TableCase(
            case_id="index",
            caption=None,
            heading="Index",
            grid=[["Item", "Entry"], ["A", "Agricultural income"]],
            expected="index",
        ),
        TableCase(
            case_id="other-prose",
            caption="Miscellaneous notes",
            heading="Miscellaneous notes",
            grid=[["Note", "Description"], ["1", "This table has no standard tax category"]],
            expected="other",
        ),
    ]


def evaluate_table_classification() -> TableClassificationMetrics:
    """Deterministic heuristic table-classification accuracy on labeled cases."""
    cases = table_cases()
    correct = 0
    details: list[dict[str, Any]] = []
    for case in cases:
        manifest = build_table_manifest(
            table_id=f"#/tables/{case.case_id}",
            doc_id="eval-learning",
            page_no=1,
            caption=case.caption,
            heading=case.heading,
            grid=case.grid,
        )
        prediction = manifest.classification or "other"
        is_correct = prediction == case.expected
        if is_correct:
            correct += 1
        details.append(
            {
                "case_id": case.case_id,
                "expected": case.expected,
                "predicted": prediction,
                "confidence": manifest.confidence,
                "correct": is_correct,
            }
        )
    total = len(cases)
    return TableClassificationMetrics(
        total=total,
        correct=correct,
        accuracy=(correct / total) if total else 0.0,
        cases=details,
    )


def _build_learning_doc() -> Any:
    mapping_grid = [
        ["Chapters & Sections of the Income-tax Act, 2025", "Heading", "Page", "Parallel"],
        ["Section No.", "Chapter heading and Section heading", "No.", "Section(s) of 1961 Act"],
        ["[10-16]", "CHAPTER XI TEST CHAPTER", "84", ""],
        ["10", "Incomes not included in total income.", "84", "10"],
        ["15", "Deductions.", "86", "15"],
    ]
    rate_grid = [
        ["Slab (Rs.)", "Rate"],
        ["Up to 2,50,000", "Nil"],
        ["2,50,000 to 5,00,000", "5%"],
    ]
    section_10 = (
        "Incomes not included in total income. 10. (1) Agricultural income shall be exempt "
        "from total income for an Individual or HUF. (2) The exemption applies to specified "
        "agricultural income only. Provided that the exemption is limited to specified "
        "agricultural income. Explanation.-Agricultural income includes income from farming."
    )
    section_15 = (
        "Deductions. 15. (1) An assessee shall be allowed a deduction in respect of payments "
        "made under the new regime. (2) The deduction shall be claimed in the prescribed form. "
        "Provided that no deduction shall be allowed unless the return is furnished within the "
        "prescribed time."
    )
    blocks = [
        text_block("#/texts/0", "Comparative mapping table", page=12, label="caption"),
        table_block("#/tables/0", mapping_grid, page=12),
        text_block("#/texts/1", "CHAPTER XI TEST CHAPTER", page=84),
        text_block("#/texts/2", section_10, page=84),
        text_block("#/texts/3", "Rate table", page=85, label="caption"),
        table_block("#/tables/1", rate_grid, page=85),
        text_block("#/texts/4", section_15, page=86),
    ]
    return make_document(blocks, doc_id="doc-eval-learning")


def _learning_handler(payload: dict[str, Any], prompt: str, data: dict[str, Any]) -> Any:
    del payload
    if prompt == "table_classifier_v1":
        tables = []
        for entry in data["tables"]:
            table_id = entry["table_id"]
            if table_id == "#/tables/1":
                classification = "rate_or_slab_table"
                confidence = 0.92
            else:
                classification = "comparative_mapping_table"
                confidence = 0.9
            tables.append(
                {
                    "table_id": table_id,
                    "classification": classification,
                    "confidence": confidence,
                    "column_roles": {
                        "new_col": 0,
                        "old_col": 3,
                        "title_col": 1,
                        "page_col": 2,
                        "remarks_col": None,
                    }
                    if table_id == "#/tables/0"
                    else {
                        "new_col": None,
                        "old_col": None,
                        "title_col": None,
                        "page_col": None,
                        "remarks_col": None,
                    },
                    "direction": "new_to_old" if table_id == "#/tables/0" else None,
                    "statute_hint": None,
                    "applicability_hint": None,
                    "notes": None,
                }
            )
        return {"tables": tables}
    if prompt == "table_facts_v1":
        return {"facts": []}
    if prompt == "section_enricher_v1":
        section_number = str(data["section_number"])
        text = str(data["section_text"])
        quote = text[:70].strip()
        return {
            "context_header": f"Section {section_number} of the Income-tax Act, 2025.",
            "applicability": {
                "statute_year": 2025,
                "assessment_year": None,
                "tax_year": None,
                "taxpayer_categories": [],
                "regime": "unspecified",
                "conditions": [],
            },
            "concepts": [{"name": "Tax provision", "aliases": []}],
            "implicit_links": [],
            "summary": f"Summary of section {section_number}.",
            "mapping_explanation": None,
            "evidence_quotes": [quote],
            "confidence": 0.9,
        }
    raise AssertionError(f"unexpected prompt {prompt}")


async def evaluate_learning(
    work_dir: Path,
    *,
    table_accuracy: float,
) -> LearningMetrics:
    """Run one scripted offline Learning Agent job and collect cost/safety metrics."""
    settings = make_settings(llm_cache_enabled=False)
    storage = make_storage(work_dir, "learning_eval")
    try:
        llm = make_llm(settings, _learning_handler, cache=None)
        embeddings = make_lexical_embeddings(settings)
        agent = LearningAgent(storage, settings=settings, llm=llm, embeddings=embeddings)
        started = time.perf_counter()
        report = await agent.learn_document(
            _build_learning_doc(), run_id="eval-learning", mode="auto"
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        items = storage.ledger.list_items(run_id="eval-learning")
        accepted = sum(1 for item in items if item.status == "accepted")
        rejected = sum(1 for item in items if item.status == "rejected")
        review = sum(1 for item in items if item.status == "review")
        decided = accepted + rejected
        safety_rate = (accepted / decided) if decided else 1.0
        metrics = LearningMetrics(
            status=report.status,
            sections=int(report.counts.get("sections", 0)),
            tables=2,
            tables_classified=int(report.counts.get("tables_classified", 0)),
            sections_enriched=int(report.counts.get("sections_enriched", 0)),
            memory_notes=int(report.counts.get("memory_notes", 0)),
            chunks=int(report.counts.get("chunks", 0)),
            llm_calls=report.llm_calls,
            cache_hits=report.llm_cache_hits,
            prompt_tokens=report.token_usage.prompt_tokens,
            completion_tokens=report.token_usage.completion_tokens,
            estimated_cost_usd=round(report.estimated_cost_usd, 6),
            latency_ms=round(latency_ms, 2),
            accepted_items=accepted,
            rejected_items=rejected,
            review_items=review,
            proposal_safety_rate=safety_rate,
            table_classification_accuracy=table_accuracy,
            warnings=len(report.warnings),
        )
        if report.rejected:
            metrics.warnings += len(report.rejected)
        return metrics
    finally:
        storage.close()
