"""Initial golden retrieval eval: release gate Hit@8 >= 0.90 (offline corpus)."""

from __future__ import annotations

from pathlib import Path

from tests.eval.corpus import build_eval_kb, make_eval_agent
from tests.eval.golden import evaluate_queries, load_golden_cases


async def test_golden_retrieval_hit_at_8_gate(tmp_path: Path) -> None:
    cases = load_golden_cases()
    assert 30 <= len(cases) <= 40
    categories = {case.category for case in cases}
    assert {
        "direct_lookup",
        "mapping",
        "rules_forms",
        "notes_applicability",
        "conceptual",
        "rates_thresholds",
    } <= categories
    storage, settings = await build_eval_kb(tmp_path)
    agent = make_eval_agent(storage, settings)
    try:
        metrics = await evaluate_queries(agent, cases, top_k=8)
    finally:
        await agent.close()
        storage.close()
    summary = metrics.to_dict()
    assert metrics.total == len(cases)
    assert metrics.hit_at_k >= 0.90, summary
    assert metrics.gate_passed is True
    assert metrics.mapping_pairs_total > 0
    assert metrics.mapping_pair_recall >= 0.90, summary
    assert metrics.query_p50_ms < 1000.0
    assert metrics.mrr >= 0.60, summary
    for category, values in metrics.per_category.items():
        assert values["total"] > 0, category
