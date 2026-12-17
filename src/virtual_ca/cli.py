"""Console entry point for the ``virtual-ca`` command.

Subcommands: ``learn`` (deterministic learning; LLM enrichment in Phase 4),
``version``. Storage and settings come from ``Settings``/``create_storage``;
tests inject them through ``run_learn_command``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from virtual_ca import __version__
from virtual_ca.config import Settings, get_settings
from virtual_ca.learning.agent import LearningAgent
from virtual_ca.storage.factory import Storage, create_storage

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``virtual-ca`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.version or args.command == "version":
        print(f"virtual-ca {__version__}")
        return 0
    if args.command == "learn":
        settings = get_settings()
        storage = create_storage(settings)
        try:
            return asyncio.run(run_learn_command(args, settings, storage))
        finally:
            storage.close()
    parser.print_help(sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="virtual-ca", description="Virtual CA — Income Tax GraphRAG"
    )
    parser.add_argument("--version", action="store_true", help="print the package version")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("version", help="print the package version")
    learn = subparsers.add_parser(
        "learn", help="load an offline bundle and commit deterministic knowledge (Phase 3)"
    )
    learn.add_argument("bundle", type=Path, help="bundle directory or single .json/.md file")
    learn.add_argument("--statute", help="override the inferred statute code (e.g. ITA_2025)")
    learn.add_argument(
        "--llm",
        choices=["off", "auto", "full"],
        default="off",
        help="LLM enrichment mode (auto/full arrive in Phase 4; off is deterministic-only)",
    )
    learn.add_argument("--force", action="store_true", help="re-learn even when unchanged")
    learn.add_argument(
        "--dry-run", action="store_true", help="compute and validate without committing"
    )
    return parser


async def run_learn_command(args: argparse.Namespace, settings: Settings, storage: Storage) -> int:
    """Execute the ``learn`` subcommand against injected settings/storage."""
    agent = LearningAgent(storage, settings=settings)
    try:
        reports = await agent.learn_bundle(
            args.bundle,
            statute_override=args.statute,
            mode=args.llm,
            force=args.force,
            dry_run=args.dry_run,
        )
    except (NotImplementedError, ValueError) as exc:
        print(f"virtual-ca learn: error: {exc}", file=sys.stderr)
        return 2
    for report in reports:
        if report.status in ("completed", "dry_run"):
            print(f"learned {report.doc_id} (run {report.run_id}, status {report.status})")
            for key, value in sorted(report.counts.items()):
                print(f"  {key}: {value}")
        else:
            print(f"skipped/failed {report.doc_id}: {report.status}")
        for warning in report.warnings:
            print(f"  warning: {warning}")
        for rejected in report.rejected:
            print(f"  rejected: {rejected}", file=sys.stderr)
    return 0 if all(report.status != "failed" for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
