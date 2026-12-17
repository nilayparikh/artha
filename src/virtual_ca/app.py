"""High-level library facade: ``VirtualCA(config)``.

Wraps the local embedded storage, the Learning Agent, and the Serving Agent
for programmatic use: ``.learn()``, ``.query()``, ``.ask()``, ``.session()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from virtual_ca.clients.embeddings import EmbeddingsClient
from virtual_ca.clients.llm import LLMClient
from virtual_ca.config import Settings
from virtual_ca.learning.agent import LearningAgent, LearningReport
from virtual_ca.models import Answer, QueryResult, SessionState
from virtual_ca.serving.agent import ServingAgent
from virtual_ca.serving.stm import STMService
from virtual_ca.storage.factory import Storage, create_storage


class VirtualCA:
    """Facade combining Learning + Serving agents over one local KB directory."""

    def __init__(
        self,
        config: Settings | None = None,
        *,
        storage: Storage | None = None,
        llm: LLMClient | None = None,
        embeddings: EmbeddingsClient | None = None,
    ) -> None:
        self.settings = config if config is not None else Settings()
        self._owns_storage = storage is None
        self.storage = storage if storage is not None else create_storage(self.settings)
        self._llm = llm
        self._embeddings = embeddings
        self._serving: ServingAgent | None = None
        self._stm = STMService(self.storage.sessions, self.settings)

    def _serving_agent(self) -> ServingAgent:
        if self._serving is None:
            self._serving = ServingAgent(
                self.storage,
                settings=self.settings,
                llm=self._llm,
                embeddings=self._embeddings,
            )
        return self._serving

    async def learn(
        self,
        bundle: Path | str,
        *,
        statute_override: str | None = None,
        mode: str | None = None,
        force: bool = False,
        dry_run: bool = False,
        limit_sections: int | None = None,
        run_id: str | None = None,
    ) -> list[LearningReport]:
        """Learn an offline bundle into long-term memory."""
        learning = LearningAgent(
            self.storage,
            settings=self.settings,
            llm=self._llm,
            embeddings=self._embeddings,
        )
        effective_mode = mode if mode is not None else self.settings.learn_llm_mode
        return await learning.learn_bundle(
            bundle,
            statute_override=statute_override,
            run_id=run_id,
            mode=effective_mode,  # type: ignore[arg-type]
            force=force,
            dry_run=dry_run,
            limit_sections=limit_sections,
        )

    async def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        statute_code: str | None = None,
        session_id: str | None = None,
    ) -> QueryResult:
        """Deterministic context retrieval (no LLM)."""
        return await self._serving_agent().query(
            question,
            top_k=top_k,
            statute_code=statute_code,
            session_id=session_id,
        )

    async def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        statute_code: str | None = None,
        session_id: str | None = None,
    ) -> Answer:
        """Grounded answer with citations, verification and STM update."""
        return await self._serving_agent().ask(
            question,
            top_k=top_k,
            statute_code=statute_code,
            session_id=session_id,
        )

    def session(self, session_id: str | None = None) -> SessionState:
        """Return the persisted session state (creating a new empty one if absent)."""
        state, created = self._stm.load_or_create(session_id)
        if created:
            self._stm.save(state)
        return state

    def reset_session(self, session_id: str) -> bool:
        return self._stm.reset(session_id)

    def stats(self) -> dict[str, Any]:
        return collect_stats(self.storage)

    async def close(self) -> None:
        if self._serving is not None:
            await self._serving.close()
            self._serving = None
        if self._owns_storage:
            self.storage.close()

    async def __aenter__(self) -> VirtualCA:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


def collect_stats(storage: Storage) -> dict[str, Any]:
    """Collect local KB statistics from the storage Protocols/adapters."""
    graph_stats = storage.graph.stats()
    entity_counts: dict[str, int] = {}
    count_entities = getattr(storage.fts, "entity_type_counts", None)
    if callable(count_entities):
        entity_counts = {str(key): int(value) for key, value in count_entities().items()}
    label_counts: dict[str, int] = {}
    count_labels = getattr(storage.graph, "label_counts", None)
    if callable(count_labels):
        label_counts = {str(key): int(value) for key, value in count_labels().items()}
    memory_notes = entity_counts.get("memory_note", 0) + entity_counts.get("table_fact", 0)
    return {
        "documents": storage.registry.count(),
        "chunks": storage.fts.count(),
        "vectors": storage.vector.count(),
        "nodes": graph_stats.get("nodes", 0),
        "edges": graph_stats.get("edges", 0),
        "sections": entity_counts.get("section", label_counts.get("Section", 0)),
        "subsections": entity_counts.get("subsection", 0),
        "provisos": entity_counts.get("proviso", 0),
        "explanations": entity_counts.get("explanation", 0),
        "rules": entity_counts.get("rule", label_counts.get("Rule", 0)),
        "forms": entity_counts.get("form", label_counts.get("Form", 0)),
        "schedules": entity_counts.get("schedule", label_counts.get("Schedule", 0)),
        "circulars": entity_counts.get("circular", 0),
        "notifications": entity_counts.get("notification", 0),
        "table_facts": entity_counts.get("table_fact", 0),
        "memory_notes": memory_notes,
        "concepts": label_counts.get("Concept", 0),
        "entity_counts": entity_counts,
        "node_labels": label_counts,
    }


def stats_summary(stats: dict[str, Any]) -> list[tuple[str, int]]:
    """Ordered summary rows for CLI display."""
    keys: Sequence[str] = (
        "documents",
        "chunks",
        "vectors",
        "sections",
        "subsections",
        "provisos",
        "explanations",
        "rules",
        "forms",
        "schedules",
        "circulars",
        "notifications",
        "table_facts",
        "memory_notes",
        "concepts",
        "nodes",
        "edges",
    )
    return [(key, int(stats.get(key, 0))) for key in keys]
