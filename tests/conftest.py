"""Shared pytest fixtures for the 3d-harness test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.factories import setup_isolated_workspace, write_dummy_studio_html


def apply_bambu_cli_isolation(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> bool:
    """Isolate host BambuStudio.app unless the test carries ``@pytest.mark.live_bambu``."""
    if request.node.get_closest_marker("live_bambu") is not None:
        return False
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudioCLI"))
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))
    return True


@pytest.fixture(autouse=True)
def _isolate_host_bambu_studio_cli(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Keep unit/integration tests isolated from host BambuStudio.app unless explicitly live."""
    apply_bambu_cli_isolation(monkeypatch, request, tmp_path)
    monkeypatch.setenv("HARNESS_PRINTER_MODE", "mock")
    monkeypatch.delenv("HARNESS_SPOOLMAN_URL", raising=False)
    monkeypatch.setenv("HARNESS_SPOOL_STORE_PATH", str(tmp_path / "inventory" / "spools.json"))


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> Path:
    """Create a self-contained temp repo with copied ``workshop/`` truth files."""
    return setup_isolated_workspace(tmp_path)


@pytest.fixture
def dummy_studio_html(tmp_path: Path) -> Path:
    """Write a minimal dummy ``studio/dist/index.html`` file inside ``tmp_path``."""
    return write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
