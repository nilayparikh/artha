"""Serving tool schemas, argument validation, and has_full_text tests."""

from __future__ import annotations

from pathlib import Path

from tests.unit.serving.helpers import (
    build_serving_kb,
    make_lexical_embeddings,
)
from virtual_ca.serving.retrieval import RetrievalEngine
from virtual_ca.serving.tools import TOOL_SCHEMAS, ServingTools


async def test_tool_schemas_are_four_strict_tools() -> None:
    names = [entry["function"]["name"] for entry in TOOL_SCHEMAS]
    assert names == [
        "resolve_mapping",
        "get_section_neighborhood",
        "hybrid_search",
        "get_chunk",
    ]
    for entry in TOOL_SCHEMAS:
        params = entry["function"]["parameters"]
        assert params["additionalProperties"] is False
        assert params["required"]


async def test_tools_execute_and_expose_has_full_text(tmp_path: Path) -> None:
    storage, settings, _doc = await build_serving_kb(tmp_path, name="tools")
    engine = RetrievalEngine(storage, settings, embeddings=make_lexical_embeddings(settings))
    tools = ServingTools(engine, settings)

    chunk = await tools.execute("get_chunk", {"uid": "ITA_2025:PROV:15-2"})
    assert chunk.error is None
    assert chunk.payload["uid"] == "ITA_2025:PROV:15-2"
    assert "ITA_2025:SEC:15" in chunk.payload["hydrated_uids"]
    assert all("has_full_text" in entry for entry in chunk.payload["blocks"])
    assert all(block.has_full_text for block in chunk.blocks)

    mapping = await tools.execute(
        "resolve_mapping", {"section": "44", "from_act": "ITA_1961", "to_act": "ITA_2025"}
    )
    assert mapping.error is None
    assert mapping.payload["status"] == "merged"
    assert all("has_full_text" in entry for entry in mapping.payload["mappings"])

    neighborhood = await tools.execute(
        "get_section_neighborhood", {"uid": "ITA_2025:SEC:10", "hops": 1}
    )
    assert neighborhood.error is None
    assert all("has_full_text" in entry for entry in neighborhood.payload["blocks"])
    stub_entries = [
        entry for entry in neighborhood.payload["blocks"] if entry["uid"] == "ITA_1961:SEC:10"
    ]
    assert stub_entries
    assert stub_entries[0]["has_full_text"] is False
    assert stub_entries[0]["stub"] is True

    search = await tools.execute(
        "hybrid_search",
        {"query": "consolidated provision capital expenditure", "top_k": 3},
    )
    assert search.error is None
    assert search.payload["results"]
    assert all("has_full_text" in entry for entry in search.payload["results"])
    assert all("score" in entry for entry in search.payload["results"])
    await engine.close()
    storage.close()


async def test_tool_argument_validation_rejects_bad_filters_and_unknown_tools(
    tmp_path: Path,
) -> None:
    storage, settings, _doc = await build_serving_kb(tmp_path, name="toolerrors")
    engine = RetrievalEngine(storage, settings, embeddings=make_lexical_embeddings(settings))
    tools = ServingTools(engine, settings)

    bad_filter = await tools.execute(
        "hybrid_search", {"query": "deduction", "filters": {"regime": "new"}}
    )
    assert bad_filter.error is not None
    assert "deterministic" in bad_filter.error
    assert bad_filter.blocks == []

    bad_args = await tools.execute("resolve_mapping", {"section": "15"})
    assert bad_args.error is not None

    unknown = await tools.execute("shell", {"cmd": "dir"})
    assert unknown.error is not None
    assert "unknown tool" in unknown.error

    missing = await tools.execute("get_chunk", {"uid": "ITA_2025:SEC:999"})
    assert missing.error is not None
    assert missing.blocks == []

    invalid_include = await tools.execute(
        "get_section_neighborhood", {"uid": "ITA_2025:SEC:10", "include": ["bogus"]}
    )
    assert invalid_include.error is not None
    await engine.close()
    storage.close()
