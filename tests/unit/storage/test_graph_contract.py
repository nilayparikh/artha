"""Concrete in-memory NetworkX adapter against the GraphStore contract."""

from __future__ import annotations

from tests.contracts.graph_contract import GraphStoreContract
from virtual_ca.storage.local.networkx import NetworkXGraphStore
from virtual_ca.storage.protocols import GraphStore


class TestNetworkXGraphStoreContract(GraphStoreContract):
    def make_store(self) -> GraphStore:
        return NetworkXGraphStore()
