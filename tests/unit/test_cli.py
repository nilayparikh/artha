"""Tests for the ``learn`` and ``review`` CLI commands against injected settings/storage."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import chromadb
import pytest

from tests.unit.learning.helpers import make_embeddings
from virtual_ca.cli import build_parser, run_learn_command, run_review_command
from virtual_ca.config import Settings
from virtual_ca.models import ReviewItem
from virtual_ca.storage.factory import Storage, create_local_storage

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DIM = 8


def make_storage(tmp_path: Path, name: str = "cli_learn") -> Storage:
    return create_local_storage(
        tmp_path / "kb",
        chroma_client=chromadb.EphemeralClient(),
        collection_name=name,
        embedding_dim=DIM,
    )


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"_env_file": None, "embedding_dim": DIM}
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_learn_parser_defaults() -> None:
    args = build_parser().parse_args(["learn", str(FIXTURES / "docling_hierarchy.json")])
    assert args.command == "learn"
    assert args.llm is None  # falls back to LEARN_LLM_MODE in the runner
    assert args.force is False
    assert args.dry_run is False
    assert args.statute is None
    assert args.limit_sections is None
    assert args.report is None


def test_learn_dry_run_via_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    storage = make_storage(tmp_path)
    args = build_parser().parse_args(
        ["learn", str(FIXTURES / "docling_hierarchy.json"), "--llm", "off", "--dry-run"]
    )
    settings = make_settings()
    code = asyncio.run(run_learn_command(args, settings, storage))
    assert code == 0
    assert storage.registry.count() == 0  # dry-run commits nothing
    assert storage.vector.count() == 0
    out = capsys.readouterr().out
    assert "status dry_run" in out
    assert "sections: 2" in out
    storage.close()


def test_learn_uses_settings_llm_mode_and_writes_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = make_storage(tmp_path, "cli_report")
    settings = make_settings(learn_llm_mode="off")
    report_path = tmp_path / "reports" / "learn_report.json"
    args = build_parser().parse_args(
        [
            "learn",
            str(FIXTURES / "docling_hierarchy.json"),
            "--report",
            str(report_path),
            "--limit-sections",
            "1",
        ]
    )
    embeddings = make_embeddings(settings)
    code = asyncio.run(run_learn_command(args, settings, storage, embeddings=embeddings))
    assert code == 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["status"] == "completed"
    assert data[0]["counts"]["sections"] == 2
    assert storage.registry.count() == 1
    assert "report written to" in capsys.readouterr().out
    storage.close()


def test_review_command_lists_pending_items(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = make_storage(tmp_path, "cli_review")
    storage.ledger.add_review_item(
        ReviewItem(
            run_id="run-1",
            doc_id="doc-1",
            stage="table_facts",
            item_id="#/tables/1-fact-1",
            reason="low confidence 0.40 < 0.60",
            payload={"title": "bad"},
        )
    )
    args = build_parser().parse_args(["review"])
    assert run_review_command(args, storage) == 0
    out = capsys.readouterr().out
    assert "pending" not in out  # printed as item line, not empty message
    assert "table_facts" in out
    assert "low confidence" in out

    json_args = build_parser().parse_args(["review", "--json"])
    assert run_review_command(json_args, storage) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["item_id"] == "#/tables/1-fact-1"
    storage.close()
