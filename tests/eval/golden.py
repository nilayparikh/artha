"""Golden-eval data structures, dataset loader, and retrieval metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from virtual_ca.models import QueryResult

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent / "golden_queries.json"


@dataclass(frozen=True)
class GoldenCase:
    """One curated golden query with expected relevant UIDs."""

    id: str
    question: str
    expected_uids: tuple[str, ...]
    category: str = "lookup"
    statute_code: str | None = None
    top_k: int = 8

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenCase:
        expected = data.get("expected_uids", [])
        if not isinstance(expected, list) or not expected:
            raise ValueError(f"golden case {data.get('id')!r} needs non-empty expected_uids")
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            expected_uids=tuple(str(uid) for uid in expected),
            category=str(data.get("category", "lookup")),
            statute_code=data.get("statute_code"),
            top_k=int(data.get("top_k", 8)),
        )


@dataclass
class CaseResult:
    """Outcome of one golden retrieval query."""

    case_id: str
    category: str
    question: str
    expected_uids: tuple[str, ...]
    retrieved_uids: list[str] = field(default_factory=list)
    rank: int | None = None
    found_uid: str | None = None
    hit: bool = False


@dataclass
class EvalMetrics:
    """Aggregated retrieval metrics (Hit@k release gate: >= 0.90)."""

    hit_at_k: float
    mrr: float
    total: int
    hits: int
    k: int = 8
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)
    results: list[CaseResult] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return self.hit_at_k >= 0.90

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit_at_k": self.hit_at_k,
            "mrr": self.mrr,
            "total": self.total,
            "hits": self.hits,
            "k": self.k,
            "gate_passed": self.gate_passed,
            "per_category": self.per_category,
            "misses": [
                {
                    "id": result.case_id,
                    "question": result.question,
                    "expected": list(result.expected_uids),
                    "retrieved": result.retrieved_uids,
                }
                for result in self.results
                if not result.hit
            ],
        }


def load_golden_cases(path: Path | None = None) -> list[GoldenCase]:
    """Load golden cases from JSON (list of objects with ``cases`` or raw list)."""
    target = path if path is not None else DEFAULT_GOLDEN_PATH
    data: Any = json.loads(target.read_text(encoding="utf-8"))
    entries = data.get("cases", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("golden dataset must be a list or {'cases': [...]}")
    return [GoldenCase.from_dict(entry) for entry in entries]


async def evaluate_queries(
    agent: Any,
    cases: list[GoldenCase],
    *,
    top_k: int = 8,
) -> EvalMetrics:
    """Evaluate retrieval Hit@k / MRR using ``agent.query`` (no LLM).

    Retrieval relevance is measured on the score-ranked UID list exposed in
    ``QueryResult.trace["ranked_uids"]`` (relevance order); ``QueryResult.blocks``
    itself is authority-ordered for the prompt context as required by the
    serving contract. Falls back to block order when the trace key is absent.
    """
    results: list[CaseResult] = []
    category_totals: dict[str, dict[str, float]] = {}
    hits = 0
    reciprocal_sum = 0.0
    for case in cases:
        result: QueryResult = await agent.query(
            case.question,
            top_k=case.top_k or top_k,
            statute_code=case.statute_code,
        )
        cutoff = top_k
        ranked = result.trace.get("ranked_uids")
        if isinstance(ranked, list) and ranked:
            ordered_uids = [str(uid) for uid in ranked]
        else:
            ordered_uids = [block.uid for block in result.blocks]
        retrieved = ordered_uids[:cutoff]
        rank: int | None = None
        found_uid: str | None = None
        for index, uid in enumerate(retrieved, start=1):
            if uid in case.expected_uids:
                rank = index
                found_uid = uid
                break
        hit = rank is not None and rank <= cutoff
        results.append(
            CaseResult(
                case_id=case.id,
                category=case.category,
                question=case.question,
                expected_uids=case.expected_uids,
                retrieved_uids=retrieved,
                rank=rank,
                found_uid=found_uid,
                hit=hit,
            )
        )
        if hit:
            hits += 1
            reciprocal_sum += 1.0 / float(rank)
        bucket = category_totals.setdefault(case.category, {"total": 0.0, "hits": 0.0})
        bucket["total"] += 1.0
        if hit:
            bucket["hits"] += 1.0
    total = len(cases)
    per_category = {
        category: {
            "hit_rate": values["hits"] / values["total"],
            "total": values["total"],
            "hits": values["hits"],
        }
        for category, values in sorted(category_totals.items())
    }
    return EvalMetrics(
        hit_at_k=(hits / total) if total else 0.0,
        mrr=(reciprocal_sum / total) if total else 0.0,
        total=total,
        hits=hits,
        k=top_k,
        per_category=per_category,
        results=results,
    )
