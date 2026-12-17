"""Bootstrap smoke tests verifying the package install and tooling contracts."""

from __future__ import annotations

from importlib.metadata import version

import pytest

import virtual_ca
from virtual_ca.cli import main


def test_package_version_matches_metadata() -> None:
    assert virtual_ca.__version__ == version("virtual-ca")


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"virtual-ca {virtual_ca.__version__}"


def test_cli_stub_returns_nonzero() -> None:
    assert main([]) == 2
