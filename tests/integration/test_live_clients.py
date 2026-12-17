"""Live gateway smoke tests (configured embeddings + LLM endpoints).

Requires ``VIRTUAL_CA_LIVE=1`` and the repository ``.env`` (or equivalent env
vars). Never run in CI by default; callers are responsible for gateway usage.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from virtual_ca.clients.embeddings import EmbeddingsClient
from virtual_ca.clients.llm import LLMClient
from virtual_ca.config import Settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.live,
]

_requires_live = pytest.mark.skipif(
    os.environ.get("VIRTUAL_CA_LIVE") != "1",
    reason="live gateway smoke tests require VIRTUAL_CA_LIVE=1",
)


@_requires_live
async def test_live_embeddings_dimension() -> None:
    settings = Settings()
    client = EmbeddingsClient(settings)
    vectors = await client.embed_documents(["Deduction under section 80C of the 2025 Act."])
    assert len(vectors) == 1
    assert len(vectors[0]) == settings.embedding_dim
    assert all(isinstance(value, float) for value in vectors[0])


@_requires_live
async def test_live_llm_chat_json_mode() -> None:
    settings = Settings()
    client = LLMClient(settings, cache=None)
    response = await client.chat(
        [
            {
                "role": "system",
                "content": 'Reply with JSON: {"ok": true, "text": "short answer"}',
            },
            {"role": "user", "content": "Is section 80C of the 2025 Act in force from 1-Apr-2026?"},
        ],
        prompt_version="live_smoke_v1",
        json_mode=True,
        temperature=0.0,
        max_output_tokens=256,
    )
    assert response.content is not None
    parsed: Any = json.loads(response.content)
    assert isinstance(parsed, dict)
    assert parsed.get("ok") is True
    assert response.usage.prompt_tokens > 0
