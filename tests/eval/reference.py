"""Optional reference-bundle golden retrieval evaluation (ITA_2025 real bundle).

Uses the deterministic learning path (``--llm off``) with an offline lexical
embedder and evaluates the curated reference queries/mapping pairs. Skipped
when the git-ignored reference bundle is not present.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

from tests.eval.golden import EvalMetrics, GoldenCase, evaluate_queries
from tests.unit.serving.helpers import lexical_vector
from virtual_ca.config import Settings
from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.learning.agent import LearningAgent
from virtual_ca.serving.agent import ServingAgent
from virtual_ca.storage.factory import Storage, create_local_storage

REFERENCE_BUNDLE = Path("data/examples/income-tax-act-2025-india/Income-Tax-Act-2025.json")
REFERENCE_QUERIES_PATH = Path(__file__).resolve().parent / "reference_queries.json"
REFERENCE_DIM = 64


class OfflineLexicalEmbedder:
    """Offline deterministic bag-of-words embedder (no network)."""

    def __init__(self, dim: int = REFERENCE_DIM) -> None:
        self.dim = dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [lexical_vector(text, self.dim) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return lexical_vector(f"Query: {text}", self.dim)

    async def close(self) -> None:
        return None


def load_reference_cases(path: Path | None = None) -> list[GoldenCase]:
    target = path if path is not None else REFERENCE_QUERIES_PATH
    data: Any = json.loads(target.read_text(encoding="utf-8"))
    entries = data.get("cases", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("reference golden dataset must be a list or {'cases': [...]}")
    return [GoldenCase.from_dict(entry) for entry in entries]


async def build_reference_kb(
    work_dir: Path,
    *,
    bundle: Path | None = None,
) -> tuple[Storage, Settings]:
    """Load + deterministically learn the reference bundle into an ephemeral KB."""
    bundle_path = bundle if bundle is not None else REFERENCE_BUNDLE
    settings = Settings(_env_file=None, embedding_dim=REFERENCE_DIM)
    storage = create_local_storage(
        work_dir / "reference_kb",
        chroma_client=chromadb.EphemeralClient(),
        collection_name="reference_golden_eval",
        embedding_dim=REFERENCE_DIM,
    )
    doc = SourceBundleLoader().load_file(bundle_path)
    agent = LearningAgent(
        storage,
        settings=settings,
        embeddings=OfflineLexicalEmbedder(REFERENCE_DIM),  # type: ignore[arg-type]
    )
    report = await agent.learn_document(doc, run_id="reference-golden-eval", mode="off")
    if report.status != "completed":
        storage.close()
        raise AssertionError(f"reference deterministic learn failed: {report.status}")
    return storage, settings


async def evaluate_reference(
    storage: Storage,
    settings: Settings,
    *,
    cases: list[GoldenCase] | None = None,
) -> EvalMetrics:
    selected = cases if cases is not None else load_reference_cases()
    agent = ServingAgent(
        storage,
        settings=settings,
        embeddings=OfflineLexicalEmbedder(settings.embedding_dim),
    )
    try:
        return await evaluate_queries(agent, selected, top_k=8)
    finally:
        await agent.close()
