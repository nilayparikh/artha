"""Concrete local ChromaDB adapter against the VectorStore contract."""

from __future__ import annotations

from uuid import uuid4

import chromadb

from tests.contracts.vector_contract import VectorStoreContract
from virtual_ca.storage.local.chroma import ChromaVectorStore
from virtual_ca.storage.protocols import VectorStore


class TestChromaVectorStoreContract(VectorStoreContract):
    def make_store(self) -> VectorStore:
        # EphemeralClient instances share one in-process system, so each store
        # gets a unique collection name for test isolation.
        name = f"contract_vectors_{uuid4().hex}"
        return ChromaVectorStore(chromadb.EphemeralClient(), name, 2560)
