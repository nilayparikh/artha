"""Concrete SQLite registry against the DocumentRegistry contract."""

from __future__ import annotations

from tests.contracts.registry_contract import DocumentRegistryContract
from virtual_ca.storage.local.registry import SQLiteDocumentRegistry
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase
from virtual_ca.storage.protocols import DocumentRegistry


class TestSQLiteDocumentRegistryContract(DocumentRegistryContract):
    def make_store(self) -> DocumentRegistry:
        self._db = SQLiteDatabase(":memory:")
        return SQLiteDocumentRegistry(self._db)
