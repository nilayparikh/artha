"""Tests for the VirtualCA library facade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.serving.helpers import (
    DIM,
    make_lexical_embeddings,
    make_serving_llm,
    make_settings,
    make_storage,
)
from virtual_ca.app import VirtualCA

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _handler(payload: dict[str, Any], prompt: str, data: dict[str, Any]) -> Any:
    if prompt == "serving_agent_system_v1":
        return "Section 15 allows a deduction [ITA_2025:SEC:15]."
    if prompt == "session_updater_v1":
        return {}
    raise AssertionError(prompt)


async def test_virtual_ca_facade_learn_query_ask_session_stats(tmp_path: Path) -> None:
    settings = make_settings()
    storage = make_storage(tmp_path, "facade")
    embeddings = make_lexical_embeddings(settings)
    llm = make_serving_llm(settings, _handler)
    app = VirtualCA(settings, storage=storage, llm=llm, embeddings=embeddings)
    assert app.settings.embedding_dim == DIM

    # learn: dry-run against the hierarchy fixture.
    reports = await app.learn(FIXTURES / "docling_hierarchy.json", mode="off", dry_run=True)
    assert len(reports) == 1
    assert reports[0].status == "dry_run"
    assert storage.registry.count() == 0

    # Real learn (mode off) then query/ask/statistics.
    reports = await app.learn(FIXTURES / "docling_hierarchy.json", mode="off")
    assert reports[0].status == "completed"
    assert storage.registry.count() == 1

    query_result = await app.query("What does section 15 say?")
    assert "ITA_2025:SEC:15" in {block.uid for block in query_result.blocks}

    answer = await app.ask("What does section 15 allow?", session_id="facade-session")
    assert answer.verification.passed is True
    assert [citation.uid for citation in answer.citations] == ["ITA_2025:SEC:15"]

    session = app.session("facade-session")
    assert session.profile is not None
    assert app.session("fresh-session").session_id == "fresh-session"
    assert app.reset_session("fresh-session") is True
    assert app.reset_session("fresh-session") is False

    stats = app.stats()
    assert stats["documents"] == 1
    assert stats["sections"] >= 2
    assert stats["chunks"] >= 7
    await app.close()
    # Injected storage is not closed by the facade; close it explicitly.
    storage.close()
