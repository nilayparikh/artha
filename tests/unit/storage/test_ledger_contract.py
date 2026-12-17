"""Concrete SQLite ledger against the LearningLedger contract."""

from __future__ import annotations

from tests.contracts.ledger_contract import LearningLedgerContract
from virtual_ca.storage.local.ledger import SQLiteLearningLedger
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase
from virtual_ca.storage.protocols import LearningLedger


class TestSQLiteLearningLedgerContract(LearningLedgerContract):
    def make_store(self) -> LearningLedger:
        self._db = SQLiteDatabase(":memory:")
        return SQLiteLearningLedger(self._db)
