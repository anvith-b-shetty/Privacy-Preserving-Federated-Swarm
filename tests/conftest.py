"""Shared pytest fixtures for unit, integration, and security test suites."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONTRACT_SCHEMA_PATH = PROJECT_ROOT / "docs" / "dashboard-data-contract.json"
SAMPLE_TELEMETRY_PATH = PROJECT_ROOT / "dashboard" / "sample_data" / "sample_telemetry.json"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def contract_schema() -> dict[str, Any]:
    with CONTRACT_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture()
def sample_telemetry() -> dict[str, Any]:
    with SAMPLE_TELEMETRY_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture()
def tmp_telemetry_file(tmp_path: Path, sample_telemetry: dict[str, Any]) -> Path:
    path = tmp_path / "telemetry.json"
    path.write_text(json.dumps(sample_telemetry), encoding="utf-8")
    return path
