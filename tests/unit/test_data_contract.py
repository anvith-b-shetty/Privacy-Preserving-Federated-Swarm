"""Unit tests validating the shared dashboard telemetry JSON contract."""

from __future__ import annotations

from typing import Any

import jsonschema
import pytest

from dashboard.data_loader import validate_telemetry_payload


@pytest.mark.unit
def test_contract_schema_is_valid_draft_2020_12(contract_schema: dict[str, Any]) -> None:
    jsonschema.Draft202012Validator.check_schema(contract_schema)


@pytest.mark.unit
def test_sample_telemetry_conforms_to_contract(
    sample_telemetry: dict[str, Any],
    contract_schema: dict[str, Any],
) -> None:
    errors = validate_telemetry_payload(sample_telemetry, schema=contract_schema)
    assert errors == []


@pytest.mark.unit
def test_rejects_raw_data_exposure(
    sample_telemetry: dict[str, Any],
    contract_schema: dict[str, Any],
) -> None:
    polluted = dict(sample_telemetry)
    polluted["raw_data"] = [[1, 2, 3]]
    errors = validate_telemetry_payload(polluted, schema=contract_schema)
    assert any("raw_data" in msg for msg in errors)


@pytest.mark.unit
def test_rejects_missing_required_fields(contract_schema: dict[str, Any]) -> None:
    errors = validate_telemetry_payload({"schema_version": "1.0.0"}, schema=contract_schema)
    assert len(errors) >= 1


@pytest.mark.unit
def test_rejects_out_of_range_accuracy(
    sample_telemetry: dict[str, Any],
    contract_schema: dict[str, Any],
) -> None:
    invalid = dict(sample_telemetry)
    invalid["training_rounds"] = [dict(sample_telemetry["training_rounds"][0], global_accuracy=1.5)]
    errors = validate_telemetry_payload(invalid, schema=contract_schema)
    assert any("global_accuracy" in msg for msg in errors)
