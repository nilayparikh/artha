"""Console entry point for the ``virtual-ca`` command (bootstrap stub)."""

from __future__ import annotations

import sys

from virtual_ca import __version__

_BOOTSTRAP_NOTICE = "virtual-ca: CLI commands are not implemented yet (project bootstrap)."


def main(argv: list[str] | None = None) -> int:
    """Run the ``virtual-ca`` CLI."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["-V"], ["--version"]):
        print(f"virtual-ca {__version__}")
        return 0
    print(_BOOTSTRAP_NOTICE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
