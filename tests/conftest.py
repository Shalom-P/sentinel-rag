"""Shared fixtures + sys.path bootstrap so tests run with or without install."""

from __future__ import annotations

import pathlib
import sys

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sentinel.config import get_settings  # noqa: E402
from sentinel.pipeline import RAGPipeline  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def pipeline(settings):
    return RAGPipeline.build(settings)
