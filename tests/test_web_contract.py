"""Tests for the boundary between a Flask route and the analysis service."""

from __future__ import annotations

from typing import Any

from app.analysis.errors import AnalysisInputError
from app.analysis.service import AnalysisService


def _web_entrypoint(
    body: Any,
    profile: str = "fast",
) -> tuple[dict[str, object], int]:
    """Emulate a minimal route without adding Flask to the analytics package."""

    services = {
        "fast": AnalysisService(),
        "quality": AnalysisService(profile="quality"),
    }
    if profile not in services:
        return {
            "error": {
                "code": "INVALID_PROFILE",
                "message": "profile must be either 'fast' or 'quality'",
            }
        }, 400

    try:
        payload = services[profile].analyze(
            body,
            include_data=False,
        )
    except AnalysisInputError as error:
        return error.to_dict(), 400

    return payload, 200


def _records() -> list[dict[str, object]]:
    return [
        {"timestamp": "2024-01-01 00:00", "value": 10.0},
        {"timestamp": "2024-01-01 01:00", "value": 10.5},
        {"timestamp": "2024-01-01 02:00", "value": 11.0},
    ]


def test_web_contract_returns_success_without_prepared_data() -> None:
    payload, status = _web_entrypoint(_records())

    assert status == 200
    assert "data" not in payload
    assert payload["metadata"]["profile"] == "fast"
    assert set(payload) == {"anomalies", "change_points", "metadata"}


def test_web_contract_forwards_explicit_quality_profile() -> None:
    payload, status = _web_entrypoint(_records(), profile="quality")

    assert status == 200
    assert payload["metadata"]["profile"] == "quality"
    assert payload["anomalies"]["method"] == "iqr"
    assert payload["change_points"]["method"] == "pelt_rbf"


def test_web_contract_returns_structured_input_error() -> None:
    payload, status = _web_entrypoint(
        [{"timestamp": "not-a-date", "value": 10.0}]
    )

    assert status == 400
    assert payload == {
        "error": {
            "code": "INVALID_TIMESTAMP",
            "message": "Timestamp column contains invalid or missing dates",
            "details": {
                "column": "timestamp",
                "invalid_count": 1,
                "invalid_positions": [0],
            },
        }
    }


def test_web_contract_rejects_unknown_profile_before_analysis() -> None:
    payload, status = _web_entrypoint(_records(), profile="unknown")

    assert status == 400
    assert payload == {
        "error": {
            "code": "INVALID_PROFILE",
            "message": "profile must be either 'fast' or 'quality'",
        }
    }
