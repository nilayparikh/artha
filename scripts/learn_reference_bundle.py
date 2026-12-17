"""Deterministic learn over the reference bundle (local regression probe).

Loads the git-ignored reference bundle and runs the Phase 3 deterministic
pipeline in a throwaway knowledge base, printing the report plus idempotency
checks (unchanged skip, force = zero net change).
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import time
from pathlib import Path

from virtual_ca.config import Settings
from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.learning.agent import LearningAgent
from virtual_ca.storage.factory import create_storage

BUNDLE = Path("data/examples/income-tax-act-2025-india/Income-Tax-Act-2025.json")
KB = Path(".local_kb_learn_probe")


async def run() -> None:
    settings = Settings(_env_file=None, local_kb_dir=KB)
    storage = create_storage(settings)
    loader = SourceBundleLoader()

    start = time.time()
    doc = loader.load_file(BUNDLE)
    print(f"load: {time.time() - start:.1f}s")

    agent = LearningAgent(storage, settings=settings)
    start = time.time()
    report = await agent.learn_document(doc, run_id="probe-run-1", mode="off")
    print(f"learn: {time.time() - start:.1f}s  status={report.status}")
    for key, value in sorted(report.counts.items()):
        print(f"  {key}: {value}")
    print("warnings:", len(report.warnings), "| rejected:", len(report.rejected))

    again = await agent.learn_document(doc, run_id="probe-run-2", mode="off")
    print("second learn (unchanged?):", again.status)
    forced = await agent.learn_document(doc, run_id="probe-run-3", mode="off", force=True)
    print("forced learn:", forced.status, "| graph:", storage.graph.stats())
    storage.close()


if __name__ == "__main__":
    if not BUNDLE.is_file():
        print(f"reference bundle not present: {BUNDLE}")
        sys.exit(1)
    if KB.exists():
        shutil.rmtree(KB)
    asyncio.run(run())
