"""Tests for the ``learn`` CLI command against injected settings/storage."""

from __future__ import annotations

import asyncio
from pathlib import Path

import chromadb
import pytest

from virtual_ca.cli import build_parser, run_learn_command
from virtual_ca.config import Settings
from virtual_ca.storage.factory import Storage, create_local_storage

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_learn_parser_defaults() -> None:
    args = build_parser().parse_args(["learn", str(FIXTURES / "docling_hierarchy.json")])
    assert args.command == "learn"
    assert args.llm == "off"
    assert args.force is False
    assert args.dry_run is False
    assert args.statute is None


def test_learn_dry_run_via_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    storage: Storage = create_local_storage(
        tmp_path / "kb",
        chroma_client=chromadb.EphemeralClient(),
        collection_name="cli_learn",
    )
    args = build_parser().parse_args(
        ["learn", str(FIXTURES / "docling_hierarchy.json"), "--dry-run"]
    )
    settings = Settings(_env_file=None)
    code = asyncio.run(run_learn_command(args, settings, storage))
    assert code == 0
    assert storage.registry.count() == 0  # dry-run commits nothing
    out = capsys.readouterr().out
    assert "status dry_run" in out
    assert "sections: 2" in out
    storage.close()
