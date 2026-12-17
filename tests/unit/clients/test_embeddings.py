"""Unit tests for the embeddings client."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from virtual_ca.clients.embeddings import (
    EmbeddingsClient,
    EmbeddingsHTTPStatusError,
    EmbeddingsResponseError,
    EmbeddingsTransportError,
)
from virtual_ca.config import Settings

BASIS = [0.5, 0.5, 0.5, 0.5]


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def make_client(settings: Settings, handler: Any, *, backoff_base: float = 0.0) -> EmbeddingsClient:
    transport = httpx.MockTransport(handler)
    return EmbeddingsClient(
        settings, client=httpx.AsyncClient(transport=transport), backoff_base=backoff_base
    )


def ok_handler(dim: int = 4) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        inputs = payload["input"]
        data = [{"embedding": [float(i + 1) for i in range(dim)]} for _ in inputs]
        return httpx.Response(200, json={"data": data, "model": payload["model"]})

    return handler


async def test_embed_documents_success_dimensions_and_auth() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer secret-key"
        payload = json.loads(request.content)
        assert payload == {"model": "qwen3-embedding-4b", "input": ["a", "b"]}
        data = [{"embedding": BASIS} for _ in range(2)]
        return httpx.Response(200, json={"data": data})

    settings = make_settings(embedding_dim=4, embedding_api_key="secret-key")
    client = make_client(settings, handler)
    vectors = await client.embed_documents(["a", "b"])
    assert vectors == [BASIS, BASIS]


async def test_embed_documents_batches_and_preserves_order() -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload["input"])
        data = [{"embedding": BASIS} for _ in payload["input"]]
        return httpx.Response(200, json={"data": data})

    settings = make_settings(embedding_dim=4, embedding_batch_size=2)
    client = make_client(settings, handler)
    vectors = await client.embed_documents(["1", "2", "3", "4", "5"])
    assert calls == [["1", "2"], ["3", "4"], ["5"]]
    assert len(vectors) == 5


async def test_embed_query_uses_instruction_format() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["input"] = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"embedding": BASIS}]})

    settings = make_settings(embedding_dim=4)
    client = make_client(settings, handler)
    await client.embed_query("80C deduction")
    assert captured["input"] == [
        f"Instruct: {settings.embedding_query_instruction}\nQuery: 80C deduction"
    ]


async def test_retry_on_retryable_status_then_success() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        return httpx.Response(200, json={"data": [{"embedding": BASIS}]})

    client = make_client(make_settings(embedding_dim=4, embedding_max_retries=2), handler)
    vectors = await client.embed_documents(["a"])
    assert vectors == [BASIS]
    assert calls == 2


async def test_retry_exhausted_raises_http_status_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": {"message": "down"}})

    client = make_client(make_settings(embedding_dim=4, embedding_max_retries=2), handler)
    with pytest.raises(EmbeddingsHTTPStatusError, match="HTTP 503"):
        await client.embed_documents(["a"])
    assert calls == 3


async def test_transport_error_after_retries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    client = make_client(make_settings(embedding_dim=4, embedding_max_retries=1), handler)
    with pytest.raises(EmbeddingsTransportError, match="2 attempt"):
        await client.embed_documents(["a"])


async def test_non_retryable_status_raises_immediately() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "bad input"}})

    client = make_client(make_settings(embedding_dim=4, embedding_max_retries=3), handler)
    with pytest.raises(EmbeddingsHTTPStatusError, match="bad input"):
        await client.embed_documents(["a"])
    assert calls == 1


async def test_dimension_mismatch_raises() -> None:
    client = make_client(make_settings(embedding_dim=4), ok_handler(dim=3))
    with pytest.raises(EmbeddingsResponseError, match="dimension 3"):
        await client.embed_documents(["a"])


async def test_count_mismatch_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": BASIS}]})

    client = make_client(make_settings(embedding_dim=4), handler)
    with pytest.raises(EmbeddingsResponseError, match="expected 2"):
        await client.embed_documents(["a", "b"])


async def test_non_numeric_embedding_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1, "x", 0.3, 0.4]}]})

    client = make_client(make_settings(embedding_dim=4), handler)
    with pytest.raises(EmbeddingsResponseError, match="non-numeric"):
        await client.embed_documents(["a"])


async def test_empty_input_returns_empty() -> None:
    client = make_client(make_settings(), ok_handler())
    assert await client.embed_documents([]) == []


async def test_blank_text_raises_value_error() -> None:
    client = make_client(make_settings(), ok_handler())
    with pytest.raises(ValueError, match="non-empty"):
        await client.embed_documents([""])


async def test_close_only_closes_owned_client() -> None:
    settings = make_settings()
    injected = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler()))
    injected_client = EmbeddingsClient(settings, client=injected, backoff_base=0.0)
    await injected_client.close()
    assert not injected.is_closed

    owned = EmbeddingsClient(settings, backoff_base=0.0)
    async with owned as client:
        assert client.dim == 2560
    assert owned._client.is_closed
    await injected.aclose()
