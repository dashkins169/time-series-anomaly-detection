"""Tests for JSON serialization of analytical results."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.analysis.errors import AnalysisInputError
from app.analysis.models import (
    AnalysisResult,
    AnomalyResult,
    ChangePointResult,
)
from app.analysis.serialization import analysis_result_to_dict


def _build_result(
    timestamp_column: str = "timestamp",
    value_column: str = "value",
) -> AnalysisResult:
    timestamp = pd.Timestamp("2024-01-01 01:00")
    data = pd.DataFrame(
        {
            timestamp_column: pd.date_range("2024-01-01", periods=3, freq="h"),
            value_column: [1.0, float("nan"), 3.0],
        }
    )
    return AnalysisResult(
        data=data,
        anomalies=AnomalyResult(
            indices=(1,),
            timestamps=(timestamp,),
            values=(float("nan"),),
            scores=(4.0,),
            threshold=3.5,
            method="mad",
        ),
        change_points=ChangePointResult(
            indices=(2,),
            timestamps=(pd.Timestamp("2024-01-01 02:00"),),
            method="pelt",
            parameters={"model": "l2", "penalty": 5.0},
        ),
        metadata={
            "missing_timestamps": (timestamp,),
            "imputed_mask": (False, True, False),
            "imputed_indices": (1,),
            "imputed_count": 1,
            "is_regular": True,
            "frequency": None,
            "gap_count": 0,
            "largest_gap_seconds": 3600.0,
            "duplicate_details": (
                {
                    "timestamp": pd.Timestamp("2024-01-01T01:00:00"),
                    "count": 2,
                    "mean": 10.0,
                    "minimum": 0.0,
                    "maximum": 20.0,
                    "std": 14.1421356237,
                },
            ),
            "was_regularized": False,
            "invalid_metric": float("nan"),
        },
    )


def test_analysis_result_serializes_to_json_compatible_response() -> None:
    payload = analysis_result_to_dict(_build_result())

    json.dumps(payload, allow_nan=False)
    assert payload["data"] == [
        {
            "timestamp": "2024-01-01T00:00:00",
            "value": 1.0,
        },
        {
            "timestamp": "2024-01-01T01:00:00",
            "value": None,
        },
        {
            "timestamp": "2024-01-01T02:00:00",
            "value": 3.0,
        },
    ]
    assert payload["anomalies"] == {
        "items": [
            {
                "index": 1,
                "timestamp": "2024-01-01T01:00:00",
                "value": None,
                "score": 4.0,
            }
        ],
        "method": "mad",
        "threshold": 3.5,
    }
    assert payload["change_points"]["items"] == [
        {"index": 2, "timestamp": "2024-01-01T02:00:00"}
    ]
    assert payload["metadata"]["missing_timestamps"] == [
        "2024-01-01T01:00:00"
    ]
    assert payload["metadata"]["imputed_mask"] == [False, True, False]
    assert payload["metadata"]["imputed_indices"] == [1]
    assert payload["metadata"]["imputed_count"] == 1
    assert payload["metadata"]["is_regular"] is True
    assert payload["metadata"]["frequency"] is None
    assert payload["metadata"]["gap_count"] == 0
    assert payload["metadata"]["largest_gap_seconds"] == 3600.0
    assert payload["metadata"]["duplicate_details"] == [
        {
            "timestamp": "2024-01-01T01:00:00",
            "count": 2,
            "mean": 10.0,
            "minimum": 0.0,
            "maximum": 20.0,
            "std": pytest.approx(14.1421356237),
        }
    ]


def test_analysis_result_can_omit_prepared_data() -> None:
    payload = analysis_result_to_dict(_build_result(), include_data=False)

    assert "data" not in payload
    assert payload["change_points"]["method"] == "pelt"


def test_analysis_result_serializes_numpy_values_recursively() -> None:
    result = replace(
        _build_result(),
        metadata={
            "boolean": np.bool_(True),
            "integer": np.int64(7),
            "float": np.float32(1.25),
            "non_finite": np.array([np.nan, np.inf]),
            "values": np.array([[1, 2], [3, 4]], dtype=np.int64),
            "timestamp": np.datetime64("2024-01-01T12:30:00"),
            "timestamps": np.array(
                ["2024-01-01", "2024-01-02"],
                dtype="datetime64[D]",
            ),
        },
    )

    payload = analysis_result_to_dict(result, include_data=False)

    json.dumps(payload, allow_nan=False)
    assert payload["metadata"] == {
        "boolean": True,
        "integer": 7,
        "float": pytest.approx(1.25),
        "non_finite": [None, None],
        "values": [[1, 2], [3, 4]],
        "timestamp": "2024-01-01T12:30:00",
        "timestamps": [
            "2024-01-01T00:00:00",
            "2024-01-02T00:00:00",
        ],
    }


def test_analysis_result_serializes_pandas_missing_values_and_empty_events() -> None:
    result = replace(
        _build_result(),
        anomalies=AnomalyResult(
            indices=(),
            timestamps=(),
            values=(),
            scores=(),
            threshold=float("nan"),
            method="mad",
        ),
        change_points=ChangePointResult(
            indices=(),
            timestamps=(),
            method="pelt",
            parameters={"missing": pd.NA, "not_a_time": pd.NaT},
        ),
        metadata={"missing": [pd.NA, pd.NaT]},
    )

    payload = analysis_result_to_dict(result, include_data=False)

    json.dumps(payload, allow_nan=False)
    assert payload["anomalies"] == {
        "items": [],
        "method": "mad",
        "threshold": None,
    }
    assert payload["change_points"] == {
        "items": [],
        "method": "pelt",
        "parameters": {"missing": None, "not_a_time": None},
    }
    assert payload["metadata"] == {"missing": [None, None]}


def test_analysis_input_error_serializes_details_to_json_safe_values() -> None:
    error = AnalysisInputError(
        code="INVALID_VALUES",
        message="Invalid diagnostic details",
        details={
            "non_finite": [np.nan, np.inf, -np.inf],
            "timestamp": pd.Timestamp("2024-01-01 12:30"),
            "nested": {"value": np.float64(1.25)},
        },
    )

    payload = error.to_dict()

    json.dumps(payload, allow_nan=False)
    assert payload == {
        "error": {
            "code": "INVALID_VALUES",
            "message": "Invalid diagnostic details",
            "details": {
                "non_finite": [None, None, None],
                "timestamp": "2024-01-01T12:30:00",
                "nested": {"value": pytest.approx(1.25)},
            },
        }
    }


def test_analysis_result_supports_custom_column_names() -> None:
    payload = analysis_result_to_dict(
        _build_result("date", "metric"),
        timestamp_column="date",
        value_column="metric",
    )

    assert payload["data"][0] == {
        "timestamp": "2024-01-01T00:00:00",
        "value": 1.0,
    }


def test_analysis_result_rejects_missing_columns_when_data_is_included() -> None:
    with pytest.raises(ValueError, match="required columns"):
        analysis_result_to_dict(_build_result(), timestamp_column="date")
