"""Concrete SQLite FTS5 adapter against the FTSStore contract."""

from __future__ import annotations

from tests.contracts.fts_contract import FTSStoreContract
from virtual_ca.storage.local.fts import SQLiteFTSStore
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase
from virtual_ca.storage.protocols import FTSStore


class TestSQLiteFTSStoreContract(FTSStoreContract):
    def make_store(self) -> FTSStore:
        self._db = SQLiteDatabase(":memory:")
        return SQLiteFTSStore(self._db)
