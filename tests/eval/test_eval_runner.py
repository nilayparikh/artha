"""Tests for the full Phase 6 evaluation runner (all offline thresholds)."""

from __future__ import annotations

import json
from pathlib import Path

from tests.eval.runner import format_report, main, run_evaluation


async def test_full_evaluation_report_meets_all_gates(tmp_path: Path) -> None:
    report = await run_evaluation(tmp_path)
    payload = report.to_dict()
    assert report.overall_passed is True, payload["gates"]
    assert all(report.gates.values()), payload["gates"]

    retrieval = payload["retrieval"]
    assert retrieval["hit_at_k"] >= 0.90
    assert retrieval["mapping_pair_recall"] >= 0.90
    assert retrieval["query_p50_ms"] < 1000.0

    dialogue = payload["dialogue"]
    assert dialogue["verification_pass_rate"] == 1.0
    assert dialogue["citation_resolution_rate"] == 1.0
    assert dialogue["unsupported_claim_rate"] == 0.0
    assert dialogue["mapping_flag_completeness"] == 1.0
    assert dialogue["stub_disclosure_accuracy"] == 1.0
    assert dialogue["stm_slot_accuracy"] >= 0.95
    assert dialogue["follow_up_resolution_accuracy"] >= 0.95
    assert dialogue["hot_path_within_budget_rate"] == 1.0
    assert dialogue["max_hot_path_llm_calls"] <= 2
    assert dialogue["total_repairs"] >= 1  # repair scenario covered

    tables = payload["table_classification"]
    assert tables["accuracy"] >= 0.90
    assert tables["total"] == 10

    learning = payload["learning"]
    assert learning["status"] == "completed"
    assert learning["llm_calls"] > 0
    assert learning["rejected_items"] == 0
    assert learning["proposal_safety_rate"] == 1.0
    assert learning["estimated_cost_usd"] >= 0.0
    assert learning["latency_ms"] >= 0.0
    assert learning["chunks"] >= learning["sections"]

    # JSON serializable report + human-readable summary.
    encoded = json.dumps(payload)
    assert "overall_passed" in encoded
    text = format_report(report)
    assert "Hit@8:" in text
    assert "stub disclosure accuracy" in text
    assert "[PASS]" in text


def test_eval_runner_cli_writes_report(tmp_path: Path, capsys: object) -> None:
    report_path = tmp_path / "eval_report.json"
    code = main(["--report", str(report_path), "--json"])
    assert code == 0
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["overall_passed"] is True
    assert all(saved["gates"].values())
    assert saved["metadata"]["golden_queries"] >= 30

    text_code = main([])
    assert text_code == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Golden Evaluation Report" in output
    assert "overall: PASS" in output
