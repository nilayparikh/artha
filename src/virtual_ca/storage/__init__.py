"""Storage layer: Protocols, local backend adapters and the factory.

Callers build a :class:`Storage` bundle with :func:`create_storage` (or
:func:`create_local_storage` in tests) and use the Protocol-typed components.
"""

from virtual_ca.storage.factory import Storage, create_local_storage, create_storage
from virtual_ca.storage.protocols import (
    DocumentRegistry,
    DuplicateDocumentError,
    FTSHit,
    FTSStore,
    GraphStore,
    LearningLedger,
    LLMCache,
    SessionStore,
    VectorHit,
    VectorStore,
)

__all__ = [
    "DocumentRegistry",
    "DuplicateDocumentError",
    "FTSHit",
    "FTSStore",
    "GraphStore",
    "LLMCache",
    "LearningLedger",
    "SessionStore",
    "Storage",
    "VectorHit",
    "VectorStore",
    "create_local_storage",
    "create_storage",
]
