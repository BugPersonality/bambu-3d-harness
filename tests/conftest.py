"""Shared pytest fixtures for the 3d-harness test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.factories import setup_isolated_workspace, write_dummy_studio_html


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> Path:
    """Create a self-contained temp repo with copied ``workshop/`` truth files."""
    return setup_isolated_workspace(tmp_path)


@pytest.fixture
def dummy_studio_html(tmp_path: Path) -> Path:
    """Write a minimal dummy ``studio/dist/index.html`` file inside ``tmp_path``."""
    return write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
