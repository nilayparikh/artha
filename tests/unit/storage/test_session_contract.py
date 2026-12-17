"""Session stores against the SessionStore contract."""

from __future__ import annotations

from tests.contracts.session_contract import SessionStoreContract
from virtual_ca.storage.local.sessions import InMemorySessionStore, SQLiteSessionStore
from virtual_ca.storage.protocols import SessionStore


class TestSQLiteSessionStoreContract(SessionStoreContract):
    def make_store(self) -> SessionStore:
        return SQLiteSessionStore(":memory:")


class TestInMemorySessionStoreContract(SessionStoreContract):
    def make_store(self) -> SessionStore:
        return InMemorySessionStore()
