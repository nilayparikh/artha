"""Backend-agnostic VectorStore contract tests (every adapter must pass this suite)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tests.contracts.helpers import basis_vector, make_chunk
from virtual_ca.models import ChunkMetadata, HardFilters
from virtual_ca.storage.protocols import VectorStore


class VectorStoreContract:
    """Subclasses must provide :meth:`make_store` returning a fresh store."""

    def make_store(self) -> VectorStore:
        raise NotImplementedError

    def test_upsert_and_query_nearest_neighbour(self) -> None:
        store = self.make_store()
        store.upsert(
            [make_chunk("a"), make_chunk("b"), make_chunk("c")],
            [basis_vector(0), basis_vector(1), basis_vector(2)],
        )
        hits = store.search(basis_vector(1), top_k=2)
        assert hits[0].uid == "b"
        assert hits[0].score == pytest.approx(1.0, abs=1e-6)
        # a and c are equidistant from b; HNSW tie order is not guaranteed.
        assert hits[1].uid in {"a", "c"}
        assert hits[0].score >= hits[1].score

    def test_filters_single_and_combined(self) -> None:
        store = self.make_store()
        chunk_a = make_chunk("a", statute_code="ITA_2025", entity_type="section", doc_id="d1")
        chunk_b = make_chunk("b", statute_code="ITA_2025", entity_type="proviso", doc_id="d2")
        chunk_c = make_chunk("c", statute_code="ITA_1961", entity_type="section", doc_id="d1")
        store.upsert(
            [chunk_a, chunk_b, chunk_c],
            [basis_vector(0), basis_vector(1), basis_vector(2)],
        )
        query = basis_vector(1)
        assert [
            h.uid for h in store.search(query, filters=HardFilters(statute_code="ITA_2025"))
        ] == ["b", "a"]
        assert [h.uid for h in store.search(query, filters=HardFilters(entity_type="proviso"))] == [
            "b"
        ]
        assert [h.uid for h in store.search(query, filters=HardFilters(doc_id="d2"))] == ["b"]
        combined = store.search(
            query,
            filters=HardFilters(statute_code="ITA_2025", entity_type="section", doc_id="d1"),
        )
        assert [h.uid for h in combined] == ["a"]
        assert store.search(query, filters=HardFilters(doc_id="missing")) == []

    def test_unknown_filter_key_rejected(self) -> None:
        with pytest.raises(ValidationError):
            HardFilters.model_validate({"regime": "new"})

    def test_upsert_idempotent_replaces(self) -> None:
        store = self.make_store()
        metadata_v1 = ChunkMetadata(context_header="v1")
        store.upsert([make_chunk("a", metadata=metadata_v1)], [basis_vector(0)])
        assert store.count() == 1
        store.upsert([make_chunk("a", content="replaced text")], [basis_vector(1)])
        assert store.count() == 1
        assert store.get(["a"]) == ["a"]
        hits = store.search(basis_vector(1))
        assert hits[0].uid == "a"

    def test_duplicate_uid_last_wins_in_batch(self) -> None:
        store = self.make_store()
        store.upsert(
            [make_chunk("a", content="first"), make_chunk("a", content="second")],
            [basis_vector(0), basis_vector(1)],
        )
        assert store.count() == 1
        assert store.search(basis_vector(1))[0].uid == "a"

    def test_wrong_dimensions_raise(self) -> None:
        store = self.make_store()
        with pytest.raises(ValueError, match="dimension"):
            store.upsert([make_chunk("a")], [[1.0, 2.0, 3.0]])
        with pytest.raises(ValueError, match="dimension"):
            store.search([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="same length"):
            store.upsert([make_chunk("a"), make_chunk("b")], [basis_vector(0)])

    def test_empty_collection_search(self) -> None:
        store = self.make_store()
        assert store.search(basis_vector(0)) == []
        assert store.count() == 0

    def test_get_preserves_request_order_and_skips_unknown(self) -> None:
        store = self.make_store()
        store.upsert(
            [make_chunk("a"), make_chunk("b")],
            [basis_vector(0), basis_vector(1)],
        )
        assert store.get(["missing", "b", "a"]) == ["b", "a"]
        assert store.get([]) == []

    def test_delete_and_delete_by_doc(self) -> None:
        store = self.make_store()
        store.upsert(
            [
                make_chunk("a", doc_id="d1"),
                make_chunk("b", doc_id="d1"),
                make_chunk("c", doc_id="d2"),
            ],
            [basis_vector(0), basis_vector(1), basis_vector(2)],
        )
        store.delete(["a", "missing"])
        assert store.get(["a", "b", "c"]) == ["b", "c"]
        store.delete_by_doc("d1")
        assert store.get(["a", "b", "c"]) == ["c"]
        assert store.count() == 1

    def test_clear(self) -> None:
        store = self.make_store()
        store.upsert([make_chunk("a")], [basis_vector(0)])
        store.clear()
        assert store.count() == 0
        assert store.search(basis_vector(0)) == []
