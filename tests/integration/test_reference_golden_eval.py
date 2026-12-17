"""Reference-bundle golden retrieval gate (skipped when the git-ignored bundle is absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.eval.reference import (
    REFERENCE_BUNDLE,
    build_reference_kb,
    evaluate_reference,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not REFERENCE_BUNDLE.is_file(), reason="reference bundle not present"),
]


async def test_reference_bundle_golden_retrieval_gate(tmp_path: Path) -> None:
    storage, settings = await build_reference_kb(tmp_path)
    try:
        metrics = await evaluate_reference(storage, settings)
    finally:
        storage.close()
    summary = metrics.to_dict()
    assert metrics.total >= 25
    assert metrics.hit_at_k >= 0.90, summary
    assert metrics.gate_passed is True
    assert metrics.mapping_pairs_total >= 15
    assert metrics.mapping_pair_recall >= 0.90, summary
    assert metrics.mrr >= 0.80, summary
    assert metrics.query_p50_ms < 1000.0
    # Every mapping category (direct/split/merged/new) is represented and passes.
    for category in ("mapping_direct", "mapping_split", "mapping_merged", "mapping_new"):
        assert category in metrics.per_category, category
        assert metrics.per_category[category]["hit_rate"] >= 0.90, summary
