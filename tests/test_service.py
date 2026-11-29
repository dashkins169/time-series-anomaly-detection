"""Tests for the application-facing analytical service."""

import json

import pandas as pd
import pytest

from app.analysis.errors import AnalysisErrorCode, AnalysisInputError
from app.analysis.pipeline import AnalysisPipeline
from app.analysis.preprocessing import TimeSeriesPreprocessor
from app.analysis.service import AnalysisService


def _records() -> list[dict[str, object]]:
    return [
        {"timestamp": f"2024-01-01 0{hour}:00", "value": value}
        for hour, value in enumerate([10.0, 10.5, 11.0, 11.5, 12.0, 12.5])
    ]


def test_service_accepts_records_and_returns_json_compatible_payload() -> None:
    payload = AnalysisService().analyze(_records())

    json.dumps(payload, allow_nan=False)
    assert set(payload) == {"data", "anomalies", "change_points", "metadata"}
    assert payload["data"][0] == {
        "timestamp": "2024-01-01T00:00:00",
        "value": 10.0,
    }


def test_service_supports_custom_column_names() -> None:
    records = [
        {"date": "2024-01-01", "metric": 1.0},
        {"date": "2024-01-02", "metric": 2.0},
        {"date": "2024-01-03", "metric": 3.0},
    ]

    payload = AnalysisService(
        timestamp_column="date",
        value_column="metric",
    ).analyze(records, include_data=False)

    assert "data" not in payload
    assert payload["metadata"]["anomaly_count"] == 0


def test_service_forwards_explicit_timestamp_format() -> None:
    records = [
        {"timestamp": "03.04.2024", "value": 1.0},
        {"timestamp": "04.04.2024", "value": 2.0},
    ]

    payload = AnalysisService(
        timestamp_format="%d.%m.%Y",
    ).analyze(records)

    assert payload["data"][0]["timestamp"] == "2024-04-03T00:00:00"


def test_service_forwards_explicit_timestamp_unit() -> None:
    records = [
        {"timestamp": "1712102400", "value": 1.0},
        {"timestamp": "1712102460", "value": 2.0},
    ]

    payload = AnalysisService(timestamp_unit="s").analyze(records)

    assert payload["data"][0]["timestamp"] == "2024-04-03T00:00:00"


def test_service_forwards_quality_profile_to_pipeline() -> None:
    payload = AnalysisService(profile="quality").analyze(
        _records(),
        include_data=False,
    )

    assert payload["anomalies"]["method"] == "iqr"
    assert payload["change_points"]["method"] == "pelt_rbf"
    assert payload["metadata"]["profile"] == "quality"
    assert payload["metadata"]["fill_method"] == "reject"


def test_quality_service_rejects_missing_values() -> None:
    records = [
        {"timestamp": "2024-01-01 00:00", "value": 10.0},
        {"timestamp": "2024-01-01 01:00", "value": None},
        {"timestamp": "2024-01-01 02:00", "value": 10.0},
    ]

    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService(profile="quality").analyze(records)

    assert error_info.value.code == AnalysisErrorCode.INVALID_VALUES.value
    assert error_info.value.details["fill_method"] == "reject"


def test_service_accepts_fill_none_without_missing_values() -> None:
    payload = AnalysisService(fill_method="none").analyze(
        _records(),
        include_data=False,
    )

    assert payload["metadata"]["fill_method"] == "none"


def test_service_reports_remaining_missing_values_as_json_safe_error() -> None:
    records = [
        {"timestamp": "2024-01-01 00:00", "value": 10.0},
        {"timestamp": "2024-01-01 01:00", "value": None},
        {"timestamp": "2024-01-01 02:00", "value": 10.0},
    ]

    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService(fill_method="none").analyze(records)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_VALUES.value
    assert error.details == {
        "column": "value",
        "fill_method": "none",
        "remaining_missing_count": 1,
        "missing_positions": [1],
    }
    json.dumps(error.to_dict(), allow_nan=False)


def test_quality_service_accepts_the_maximum_supported_length() -> None:
    records = [
        {
            "timestamp": f"2024-01-01 {hour // 60:02d}:{hour % 60:02d}",
            "value": float(hour % 10),
        }
        for hour in range(1200)
    ]

    payload = AnalysisService(profile="quality").analyze(
        records,
        include_data=False,
    )

    assert payload["metadata"]["profile"] == "quality"


def test_quality_service_rejects_rows_above_maximum_supported_length() -> None:
    records = [
        {
            "timestamp": f"2024-01-01 {hour // 60:02d}:{hour % 60:02d}",
            "value": float(hour % 10),
        }
        for hour in range(1201)
    ]

    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService(profile="quality").analyze(records)

    assert error_info.value.code == AnalysisErrorCode.INPUT_TOO_LONG.value
    assert error_info.value.details == {
        "profile": "quality",
        "max_observations": 1200,
        "observed_observations": 1201,
    }


def test_service_rejects_profile_with_custom_pipeline() -> None:
    with pytest.raises(ValueError, match="custom pipeline"):
        AnalysisService(pipeline=AnalysisPipeline(), profile="quality")

    with pytest.raises(ValueError, match="fill_method"):
        AnalysisService(pipeline=AnalysisPipeline(), fill_method="reject")


@pytest.mark.parametrize("include_data", [True, False])
def test_service_accepts_matching_custom_pipeline_columns(
    include_data: bool,
) -> None:
    records = [
        {"date": "2024-01-01", "metric": 1.0},
        {"date": "2024-01-02", "metric": 2.0},
        {"date": "2024-01-03", "metric": 3.0},
    ]
    pipeline = AnalysisPipeline(
        preprocessor=TimeSeriesPreprocessor(
            timestamp_column="date",
            value_column="metric",
        )
    )
    service = AnalysisService(
        pipeline=pipeline,
        timestamp_column="date",
        value_column="metric",
    )

    payload = service.analyze(records, include_data=include_data)

    assert payload["metadata"]["profile"] == "fast"
    if include_data:
        assert payload["data"][0] == {
            "timestamp": "2024-01-01T00:00:00",
            "value": 1.0,
        }
    else:
        assert "data" not in payload


@pytest.mark.parametrize(
    ("timestamp_column", "value_column"),
    [("timestamp", "metric"), ("date", "value")],
)
def test_service_rejects_mismatched_custom_pipeline_columns(
    timestamp_column: str,
    value_column: str,
) -> None:
    pipeline = AnalysisPipeline(
        preprocessor=TimeSeriesPreprocessor(
            timestamp_column="date",
            value_column="metric",
        )
    )

    with pytest.raises(ValueError, match="must match the custom pipeline"):
        AnalysisService(
            pipeline=pipeline,
            timestamp_column=timestamp_column,
            value_column=value_column,
        )


def test_service_wraps_invalid_time_series_as_domain_error() -> None:
    records = [
        {"timestamp": "2024-01-01", "value": "not-a-number"},
    ]

    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze(records)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_VALUES.value
    assert error.to_dict() == {
        "error": {
            "code": "INVALID_VALUES",
            "message": "Value column contains non-numeric values",
            "details": {
                "column": "value",
                "invalid_count": 1,
                "invalid_positions": [0],
            },
        }
    }


def test_service_rejects_non_finite_values_with_json_safe_error() -> None:
    records = [
        {"timestamp": "2024-01-01", "value": 1.0},
        {"timestamp": "2024-01-02", "value": float("inf")},
    ]

    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze(records)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_VALUES.value
    assert error.details == {
        "column": "value",
        "invalid_count": 1,
        "invalid_positions": [1],
    }
    json.dumps(error.to_dict(), allow_nan=False)


def test_service_rejects_timestamp_configuration_with_custom_pipeline() -> None:
    with pytest.raises(ValueError, match="timestamp_format"):
        AnalysisService(
            pipeline=AnalysisPipeline(),
            timestamp_format="%d.%m.%Y",
        )


@pytest.mark.parametrize(
    ("records", "expected_code"),
    [
        ([{"timestamp": None, "value": 1.0}], "INVALID_TIMESTAMP"),
        ([{"timestamp": "not-a-date", "value": 1.0}], "INVALID_TIMESTAMP"),
    ],
)
def test_service_reports_specific_preprocessing_error_codes(
    records: list[dict[str, object]],
    expected_code: str,
) -> None:
    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze(records)

    assert error_info.value.code == expected_code
    assert error_info.value.details["column"] == "timestamp"
    assert error_info.value.details["invalid_count"] == 1


def test_service_reports_missing_columns_code() -> None:
    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze([{"timestamp": "2024-01-01"}])

    assert error_info.value.code == AnalysisErrorCode.MISSING_COLUMNS.value
    assert error_info.value.details == {
        "required_columns": ["timestamp", "value"],
        "missing_columns": ["value"],
    }


def test_service_reports_details_for_invalid_record_container() -> None:
    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze([{"timestamp": "2024-01-01", "value": 1.0}, 5])

    assert error_info.value.details == {
        "invalid_positions": [1],
        "invalid_count": 1,
        "expected_record_type": "mapping",
    }


@pytest.mark.parametrize(
    ("records", "code"),
    [
        ([], "EMPTY_TIME_SERIES"),
        ([1, 2], "INVALID_RECORDS"),
    ],
)
def test_service_rejects_invalid_record_containers(
    records: object,
    code: str,
) -> None:
    with pytest.raises(AnalysisInputError) as error_info:
        AnalysisService().analyze(records)  # type: ignore[arg-type]

    assert error_info.value.code == code


def test_service_accepts_a_dataframe_without_mutating_it() -> None:
    data = pd.DataFrame(_records())
    original = data.copy(deep=True)

    AnalysisService().analyze(data, include_data=False)

    pd.testing.assert_frame_equal(data, original)
