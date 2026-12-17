"""Backend-agnostic DocumentRegistry contract tests (every adapter must pass this suite)."""

from __future__ import annotations

from datetime import date

import pytest

from virtual_ca.models import DocumentRecord
from virtual_ca.storage.protocols import DocumentRegistry, DuplicateDocumentError

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _record(
    doc_id: str,
    sha256: str,
    *,
    statute_code: str = "ITA_2025",
    metadata: dict | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        sha256=sha256,
        filename=f"{doc_id}.json",
        statute_code=statute_code,
        effective_date=date(2026, 4, 1),
        source_path=f"data/{doc_id}",
        source_format="docling_json_raw",
        metadata=metadata if metadata is not None else {"edition": "2nd"},
    )


class DocumentRegistryContract:
    """Subclasses must provide :meth:`make_store` returning a fresh store."""

    def make_store(self) -> DocumentRegistry:
        raise NotImplementedError

    def test_upsert_get_roundtrip(self) -> None:
        store = self.make_store()
        record = _record("doc-1", SHA_A)
        store.upsert(record)
        loaded = store.get("doc-1")
        assert loaded is not None
        assert loaded.model_dump(mode="json") == record.model_dump(mode="json")
        assert store.get("missing") is None

    def test_get_by_sha256(self) -> None:
        store = self.make_store()
        store.upsert(_record("doc-1", SHA_A))
        assert store.get_by_sha256(SHA_A) is not None
        assert store.get_by_sha256(SHA_B) is None

    def test_duplicate_sha256_different_doc_rejected(self) -> None:
        store = self.make_store()
        store.upsert(_record("doc-1", SHA_A))
        with pytest.raises(DuplicateDocumentError):
            store.upsert(_record("doc-2", SHA_A))
        assert store.count() == 1

    def test_same_doc_id_update_replaces(self) -> None:
        store = self.make_store()
        store.upsert(_record("doc-1", SHA_A))
        updated = _record("doc-1", SHA_B, statute_code="ITR_2026", metadata={"edition": "3rd"})
        store.upsert(updated)
        assert store.count() == 1
        loaded = store.get("doc-1")
        assert loaded is not None
        assert loaded.sha256 == SHA_B
        assert loaded.statute_code == "ITR_2026"
        assert loaded.metadata == {"edition": "3rd"}

    def test_list_order_and_filter(self) -> None:
        store = self.make_store()
        store.upsert(_record("doc-b", SHA_B, statute_code="ITR_2026"))
        store.upsert(_record("doc-a", SHA_A))
        assert [record.doc_id for record in store.list()] == ["doc-a", "doc-b"]
        assert [record.doc_id for record in store.list(statute_code="ITR_2026")] == ["doc-b"]
        assert store.list(statute_code="nope") == []

    def test_delete_and_count(self) -> None:
        store = self.make_store()
        assert store.count() == 0
        store.upsert(_record("doc-1", SHA_A))
        assert store.count() == 1
        assert store.delete("missing") is False
        assert store.delete("doc-1") is True
        assert store.count() == 0
        assert store.get("doc-1") is None
