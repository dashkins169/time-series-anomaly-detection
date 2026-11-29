"""Contract tests for the analytical layer."""

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app.analysis.anomaly_detector import AnomalyDetector
from app.analysis.baselines import IQRAnomalyDetector, RBFChangePointDetector
from app.analysis.change_point_detector import ChangePointDetector
from app.analysis.errors import AnalysisErrorCode
from app.analysis.metrics import evaluate_change_points
from app.analysis.models import (
    AnalysisResult,
    AnomalyResult,
    ChangePointResult,
    DuplicateTimestampSummary,
    PreprocessingResult,
)
from app.analysis.pipeline import AnalysisPipeline
from app.analysis.preprocessing import (
    TimeSeriesPreprocessingError,
    TimeSeriesPreprocessor,
)


def test_pipeline_contains_all_analysis_components() -> None:
    pipeline = AnalysisPipeline()

    assert pipeline.profile == "fast"
    assert isinstance(pipeline.preprocessor, TimeSeriesPreprocessor)
    assert isinstance(pipeline.anomaly_detector, AnomalyDetector)
    assert isinstance(pipeline.change_point_detector, ChangePointDetector)


def test_quality_profile_selects_quality_oriented_detectors() -> None:
    pipeline = AnalysisPipeline(profile="quality")

    assert pipeline.profile == "quality"
    assert isinstance(pipeline.anomaly_detector, IQRAnomalyDetector)
    assert isinstance(pipeline.change_point_detector, RBFChangePointDetector)
    assert pipeline.anomaly_detector.multiplier == 1.5
    assert pipeline.change_point_detector.penalty == 5.0
    assert pipeline.preprocessor.fill_method == "reject"


def test_pipeline_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="profile"):
        AnalysisPipeline(profile="balanced")  # type: ignore[arg-type]


def test_result_models_have_stable_contract() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [1.0, 2.0, 3.0],
        }
    )

    preprocessing = PreprocessingResult(data=data)
    anomalies = AnomalyResult(
        indices=(1,),
        timestamps=(data.loc[1, "timestamp"],),
        values=(2.0,),
        scores=(4.0,),
        threshold=3.5,
        method="mad",
    )
    change_points = ChangePointResult(
        indices=(2,),
        timestamps=(data.loc[2, "timestamp"],),
        method="pelt",
    )
    result = AnalysisResult(
        data=preprocessing.data,
        anomalies=anomalies,
        change_points=change_points,
    )

    assert result.data.equals(data)
    assert result.anomalies.indices == (1,)
    assert result.change_points.indices == (2,)


def test_preprocessor_sorts_converts_and_interpolates_values() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01 02:00",
                "2024-01-01 00:00",
                "2024-01-01 01:00",
            ],
            "value": [3, 1, None],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.data["timestamp"].tolist() == list(
        pd.date_range("2024-01-01", periods=3, freq="h")
    )
    assert result.data["value"].tolist() == [1.0, 2.0, 3.0]
    assert result.missing_timestamps == (pd.Timestamp("2024-01-01 01:00"),)
    assert result.imputed_mask == (False, True, False)
    assert result.was_regularized is False
    assert data.loc[0, "value"] == 3


def test_pipeline_exposes_imputation_metadata() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [1.0, None, 3.0],
        }
    )

    result = AnalysisPipeline().run(data)

    assert result.metadata["imputed_mask"] == (False, True, False)
    assert result.metadata["imputed_indices"] == (1,)
    assert result.metadata["imputed_count"] == 1


def test_preprocessor_rejects_missing_values_without_imputation() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [10.0, None, 10.0],
        }
    )

    with pytest.raises(TimeSeriesPreprocessingError) as error_info:
        TimeSeriesPreprocessor(fill_method="reject").preprocess(data)

    error = error_info.value
    assert error.code.value == "INVALID_VALUES"
    assert error.details == {
        "column": "value",
        "fill_method": "reject",
        "missing_count": 1,
        "missing_timestamps": ("2024-01-01T01:00:00",),
    }


def test_preprocessor_regularizes_irregular_step() -> None:
    data = pd.DataFrame(
        {
            "timestamp": ["2024-01-01", "2024-01-03"],
            "value": [10.0, 20.0],
        }
    )

    result = TimeSeriesPreprocessor(frequency="D").preprocess(data)

    assert result.was_regularized is True
    assert result.data["timestamp"].tolist() == list(
        pd.date_range("2024-01-01", periods=3, freq="D")
    )
    assert result.data["value"].tolist() == [10.0, 15.0, 20.0]
    assert result.missing_timestamps == (pd.Timestamp("2024-01-02"),)
    assert result.is_regular is True
    assert result.gap_count == 0
    assert result.largest_gap_seconds == pytest.approx(86_400.0)


def test_preprocessor_reports_irregular_elapsed_intervals() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01 00:00",
                "2024-01-01 01:00",
                "2024-01-01 03:00",
            ],
            "value": [1.0, 2.0, 3.0],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.is_regular is False
    assert result.gap_count == 1
    assert result.largest_gap_seconds == pytest.approx(7_200.0)


def test_preprocessor_preserves_off_grid_endpoints() -> None:
    data = pd.DataFrame(
        {
            "timestamp": ["2024-01-01 00:30", "2024-01-01 02:00"],
            "value": [1.0, 3.0],
        }
    )

    result = TimeSeriesPreprocessor(frequency="h").preprocess(data)

    assert result.data["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01 00:30"),
        pd.Timestamp("2024-01-01 01:30"),
        pd.Timestamp("2024-01-01 02:00"),
    ]
    assert result.data["value"].tolist() == pytest.approx(
        [1.0, 2.3333333333333335, 3.0]
    )
    assert result.missing_timestamps == (pd.Timestamp("2024-01-01 01:30"),)


def test_preprocessor_combines_duplicate_timestamps_by_mean() -> None:
    data = pd.DataFrame(
        {
            "timestamp": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "value": [2.0, 4.0, 8.0],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.data["value"].tolist() == [3.0, 8.0]
    assert result.duplicate_group_count == 1
    assert result.duplicate_row_count == 1
    assert result.duplicate_timestamps == (pd.Timestamp("2024-01-01"),)
    assert result.duplicate_details == (
        DuplicateTimestampSummary(
            timestamp=pd.Timestamp("2024-01-01"),
            count=2,
            mean=3.0,
            minimum=2.0,
            maximum=4.0,
            std=pytest.approx(2**0.5),
        ),
    )


def test_preprocessor_reports_multiple_duplicate_timestamp_groups() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-02",
            ],
            "value": [2.0, 4.0, 8.0, 10.0, 12.0],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.duplicate_group_count == 2
    assert result.duplicate_row_count == 3
    assert result.duplicate_timestamps == (
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    )
    assert [detail.count for detail in result.duplicate_details] == [2, 3]
    assert [detail.mean for detail in result.duplicate_details] == [3.0, 10.0]


def test_preprocessor_accepts_consistent_timezone_aware_timestamps() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01 01:00:00+03:00",
                "2024-01-01 00:00:00+03:00",
            ],
            "value": [2.0, 1.0],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.data["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01 00:00:00+03:00"),
        pd.Timestamp("2024-01-01 01:00:00+03:00"),
    ]


def test_preprocessor_accepts_datetime_and_timestamp_objects() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                datetime(2024, 1, 1, tzinfo=timezone.utc),
                pd.Timestamp("2024-01-01 01:00:00+00:00"),
            ],
            "value": [1.0, 2.0],
        }
    )

    result = TimeSeriesPreprocessor().preprocess(data)

    assert result.data["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01 00:00:00+00:00"),
        pd.Timestamp("2024-01-01 01:00:00+00:00"),
    ]


def test_preprocessor_rejects_ambiguous_date_without_explicit_format() -> None:
    data = pd.DataFrame({"timestamp": ["03.04.2024"], "value": [1.0]})

    with pytest.raises(TimeSeriesPreprocessingError) as error_info:
        TimeSeriesPreprocessor().preprocess(data)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_TIMESTAMP
    assert error.details["invalid_positions"] == [0]


def test_preprocessor_accepts_explicit_timestamp_format() -> None:
    data = pd.DataFrame({"timestamp": ["03.04.2024"], "value": [1.0]})

    result = TimeSeriesPreprocessor(
        timestamp_format="%d.%m.%Y",
    ).preprocess(data)

    assert result.data.loc[0, "timestamp"] == pd.Timestamp("2024-04-03")


@pytest.mark.parametrize(
    ("unit", "timestamp_value"),
    [("s", 1712102400), ("ms", 1712102400000)],
)
def test_preprocessor_accepts_unix_timestamp_with_explicit_unit(
    unit: str,
    timestamp_value: int,
) -> None:
    data = pd.DataFrame({"timestamp": [timestamp_value], "value": [1.0]})

    result = TimeSeriesPreprocessor(timestamp_unit=unit).preprocess(data)  # type: ignore[arg-type]

    assert result.data.loc[0, "timestamp"] == pd.Timestamp("2024-04-03")


def test_preprocessor_accepts_numeric_timestamp_string_with_explicit_unit() -> None:
    data = pd.DataFrame({"timestamp": ["1712102400"], "value": [1.0]})

    result = TimeSeriesPreprocessor(timestamp_unit="s").preprocess(data)

    assert result.data.loc[0, "timestamp"] == pd.Timestamp("2024-04-03")


@pytest.mark.parametrize("timestamp_value", [1712102400, "1712102400"])
def test_preprocessor_rejects_numeric_timestamp_without_unit(
    timestamp_value: object,
) -> None:
    data = pd.DataFrame({"timestamp": [timestamp_value], "value": [1.0]})

    with pytest.raises(TimeSeriesPreprocessingError) as error_info:
        TimeSeriesPreprocessor().preprocess(data)

    assert error_info.value.code == AnalysisErrorCode.INVALID_TIMESTAMP


def test_preprocessor_validates_timestamp_configuration() -> None:
    with pytest.raises(ValueError, match="timestamp_format"):
        TimeSeriesPreprocessor(timestamp_format="")
    with pytest.raises(ValueError, match="timestamp_unit"):
        TimeSeriesPreprocessor(timestamp_unit="us")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be combined"):
        TimeSeriesPreprocessor(
            timestamp_format="%d.%m.%Y",
            timestamp_unit="s",
        )


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), "inf", "-inf"])
def test_preprocessor_rejects_non_finite_values(value: object) -> None:
    data = pd.DataFrame(
        {
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "value": [1.0, value, 3.0],
        }
    )

    with pytest.raises(TimeSeriesPreprocessingError) as error_info:
        TimeSeriesPreprocessor().preprocess(data)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_VALUES
    assert error.details == {
        "column": "value",
        "invalid_count": 1,
        "invalid_positions": [1],
    }
    assert "inf" not in str(error)


@pytest.mark.parametrize(
    "timestamps",
    [
        ["2024-01-01 00:00:00", "2024-01-01 01:00:00+03:00"],
        ["2024-01-01 00:00:00+03:00", "2024-01-01 00:00:00+04:00"],
    ],
    ids=["naive-and-aware", "multiple-aware-timezones"],
)
def test_preprocessor_rejects_mixed_timezones(
    timestamps: list[str],
) -> None:
    data = pd.DataFrame({"timestamp": timestamps, "value": [1.0, 2.0]})

    with pytest.raises(
        TimeSeriesPreprocessingError,
        match="mixes timezone-naive and timezone-aware|multiple timezones",
    ) as error:
        TimeSeriesPreprocessor().preprocess(data)

    assert error.value.code.name == "INVALID_TIMESTAMP"


def test_preprocessor_rejects_invalid_input() -> None:
    with pytest.raises(TimeSeriesPreprocessingError, match="required columns"):
        TimeSeriesPreprocessor().preprocess(pd.DataFrame({"value": [1.0]}))

    with pytest.raises(TimeSeriesPreprocessingError, match="non-numeric"):
        TimeSeriesPreprocessor().preprocess(
            pd.DataFrame(
                {
                    "timestamp": ["2024-01-01"],
                    "value": ["not a number"],
                }
            )
        )


def test_anomaly_detector_finds_point_anomaly() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
            "value": [10.0, 10.0, 10.0, 50.0, 10.0],
        }
    )

    result = AnomalyDetector().detect(data)

    assert result.indices == (3,)
    assert len(result.score_series) == len(data)
    assert result.timestamps == (pd.Timestamp("2024-01-01 03:00"),)
    assert result.values == (50.0,)
    assert result.method == "mad"


def test_anomaly_detector_returns_empty_result_for_constant_series() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [2.0, 2.0, 2.0],
        }
    )

    result = AnomalyDetector().detect(data)

    assert result.indices == ()
    assert result.scores == ()


def test_anomaly_detector_rejects_invalid_values_and_threshold() -> None:
    with pytest.raises(ValueError, match="positive"):
        AnomalyDetector(threshold=0)

    with pytest.raises(ValueError, match="finite numbers"):
        AnomalyDetector().detect(
            pd.DataFrame(
                {
                    "timestamp": ["2024-01-01"],
                    "value": [float("nan")],
                }
            )
        )


def test_change_point_detector_finds_change_in_mean() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=20, freq="h"),
            "value": [1.0] * 10 + [10.0] * 10,
        }
    )

    result = ChangePointDetector(penalty=5.0).detect(data)

    assert result.indices == (10,)
    assert result.timestamps == (pd.Timestamp("2024-01-01 10:00"),)
    assert result.method == "pelt"
    assert result.parameters["model"] == "l2"
    assert result.parameters["penalty"] == 5.0


def test_change_point_detector_returns_empty_result_without_change() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=6, freq="h"),
            "value": [3.0] * 6,
        }
    )

    result = ChangePointDetector(penalty=2.0).detect(data)

    assert result.indices == ()
    assert result.timestamps == ()


def test_change_point_detector_reports_effective_default_penalty() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [3.0, 3.0, 3.0],
        }
    )

    result = ChangePointDetector().detect(data)

    assert result.parameters["penalty"] == pytest.approx(math.log(3))
    assert result.parameters["penalty_mode"] == "dynamic"
    assert result.parameters["penalty_lambda"] is None
    assert result.parameters["scale_source"] == "not_applicable"


def test_dynamic_l2_penalty_does_not_make_detection_scale_invariant() -> None:
    rng = np.random.default_rng(7)
    values = np.concatenate(
        [rng.normal(0.0, 1.0, 20), rng.normal(0.4, 1.0, 20)]
    )
    detector = ChangePointDetector(min_size=10)

    results = [
        detector.detect(
            pd.DataFrame(
                {
                    "timestamp": pd.date_range(
                        "2024-01-01", periods=len(values), freq="h"
                    ),
                    "value": values * scale,
                }
            )
        )
        for scale in (1.0, 10.0, 100.0)
    ]

    penalties = [result.parameters["penalty"] for result in results]
    assert penalties == pytest.approx([math.log(len(values))] * 3)
    assert results[0].indices != results[1].indices
    assert results[0].indices != results[2].indices


def _change_point_data(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=len(values), freq="h"),
            "value": values,
        }
    )


def test_robust_scale_penalty_is_invariant_to_value_scale() -> None:
    rng = np.random.default_rng(301)
    values = np.concatenate(
        [rng.normal(0.0, 0.5, 120), rng.normal(2.0, 0.5, 120)]
    )
    results = [
        ChangePointDetector(penalty_mode="robust_scale").detect(
            _change_point_data(values * scale)
        )
        for scale in (0.01, 1.0, 10.0, 100.0)
    ]

    assert [result.indices for result in results] == [(120,)] * 4
    assert [result.parameters["scale_source"] for result in results] == [
        "mad"
    ] * 4
    assert results[0].parameters["penalty"] == pytest.approx(
        results[1].parameters["penalty"] * 0.01**2
    )


def test_robust_scale_penalty_detects_one_and_two_mean_changes() -> None:
    rng = np.random.default_rng(302)
    one_change = np.concatenate(
        [rng.normal(0.0, 0.5, 120), rng.normal(2.0, 0.5, 120)]
    )
    two_changes = np.concatenate(
        [rng.normal(0.0, 0.5, 80), rng.normal(2.0, 0.5, 80), rng.normal(0.0, 0.5, 80)]
    )
    detector = ChangePointDetector(penalty_mode="robust_scale")

    one_result = detector.detect(_change_point_data(one_change))
    two_result = detector.detect(_change_point_data(two_changes))

    one_metrics = evaluate_change_points((120,), one_result.indices)
    two_metrics = evaluate_change_points((80, 160), two_result.indices)
    assert one_metrics.true_positive == 1
    assert one_metrics.false_positive == 0
    assert one_metrics.false_negative == 0
    assert two_metrics.true_positive == 2
    assert two_metrics.false_positive == 0
    assert two_metrics.false_negative == 0


def test_robust_scale_penalty_handles_stationary_series() -> None:
    rng = np.random.default_rng(303)
    result = ChangePointDetector(penalty_mode="robust_scale").detect(
        _change_point_data(rng.normal(0.0, 0.5, 240))
    )

    metrics = evaluate_change_points((), result.indices)
    assert metrics.true_positive == 0
    assert metrics.false_positive == 0
    assert metrics.f1 == 1.0


def test_robust_scale_penalty_uses_dynamic_fallback_for_constant_series() -> None:
    result = ChangePointDetector(penalty_mode="robust_scale").detect(
        _change_point_data(np.full(240, 3.0))
    )

    assert result.indices == ()
    assert result.parameters["scale_source"] == "dynamic_fallback"
    assert result.parameters["penalty"] == pytest.approx(math.log(240))
    assert math.isfinite(result.parameters["penalty"])
    assert result.parameters["penalty"] > 0


def test_robust_scale_penalty_uses_std_fallback_for_single_outlier() -> None:
    values = np.zeros(240)
    values[120] = 8.0

    result = ChangePointDetector(penalty_mode="robust_scale").detect(
        _change_point_data(values)
    )

    assert result.indices == (120, 125)
    assert result.parameters["scale_source"] == "std_fallback"
    assert math.isfinite(result.parameters["penalty"])
    assert result.parameters["penalty"] > 0


def test_change_point_detector_validates_penalty_mode_and_lambda() -> None:
    with pytest.raises(ValueError, match="penalty_mode"):
        ChangePointDetector(penalty_mode="unknown")
    with pytest.raises(ValueError, match="finite positive"):
        ChangePointDetector(penalty_mode="robust_scale", penalty_lambda=0)
    with pytest.raises(ValueError, match="finite positive"):
        ChangePointDetector(penalty_mode="robust_scale", penalty_lambda=float("inf"))
    with pytest.raises(ValueError, match="only supported in dynamic"):
        ChangePointDetector(penalty=2.0, penalty_mode="robust_scale")
    with pytest.raises(ValueError, match="only supported in robust_scale"):
        ChangePointDetector(penalty_lambda=2.0)


def test_robust_scale_parameters_report_effective_configuration() -> None:
    result = ChangePointDetector(
        penalty_mode="robust_scale", penalty_lambda=2.0
    ).detect(_change_point_data(np.arange(240, dtype=float)))

    assert result.parameters["model"] == "l2"
    assert result.parameters["penalty_mode"] == "robust_scale"
    assert result.parameters["penalty_lambda"] == 2.0
    assert result.parameters["scale_source"] == "mad"
    assert math.isfinite(result.parameters["penalty"])
    assert result.parameters["penalty"] > 0


def test_change_point_detector_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="positive"):
        ChangePointDetector(penalty=0)

    with pytest.raises(ValueError, match="at least 2"):
        ChangePointDetector(min_size=1)


def test_pipeline_runs_preprocessing_and_both_detectors() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=20, freq="h"),
            "value": [1.0] * 10 + [10.0] * 9 + [50.0],
        }
    )
    pipeline = AnalysisPipeline(
        change_point_detector=ChangePointDetector(penalty=5.0)
    )

    result = pipeline.run(data)

    assert result.data.equals(data)
    assert result.anomalies.indices == (19,)
    assert result.change_points.indices[0] == 10
    assert result.metadata["missing_timestamps"] == ()
    assert result.metadata["is_regular"] is True
    assert result.metadata["frequency"] is None
    assert result.metadata["gap_count"] == 0
    assert result.metadata["largest_gap_seconds"] == pytest.approx(3_600.0)
    assert result.metadata["was_regularized"] is False
    assert result.metadata["duplicate_group_count"] == 0
    assert result.metadata["duplicate_row_count"] == 0
    assert result.metadata["duplicate_timestamps"] == ()
    assert result.metadata["fill_method"] == "interpolate"
    assert result.metadata["anomaly_count"] == 1
    assert result.metadata["change_point_count"] == len(
        result.change_points.indices
    )
    assert result.metadata["profile"] == "fast"


def test_pipeline_rejects_remaining_missing_values_before_detectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h"),
            "value": [1.0, None, 3.0],
        }
    )
    pipeline = AnalysisPipeline(
        preprocessor=TimeSeriesPreprocessor(fill_method="none")
    )

    def fail_if_called(_: pd.DataFrame) -> None:
        pytest.fail("detectors must not run with missing values")

    monkeypatch.setattr(pipeline.anomaly_detector, "detect", fail_if_called)
    monkeypatch.setattr(pipeline.change_point_detector, "detect", fail_if_called)

    with pytest.raises(TimeSeriesPreprocessingError) as error_info:
        pipeline.run(data)

    error = error_info.value
    assert error.code == AnalysisErrorCode.INVALID_VALUES
    assert error.details == {
        "column": "value",
        "fill_method": "none",
        "remaining_missing_count": 1,
        "missing_positions": [1],
    }


def test_pipeline_exposes_duplicate_details_metadata() -> None:
    data = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01 00:00",
                "2024-01-01 01:00",
                "2024-01-01 01:00",
                "2024-01-01 02:00",
            ],
            "value": [9.0, 20.0, 0.0, 11.0],
        }
    )

    result = AnalysisPipeline().run(data)

    assert result.metadata["duplicate_details"] == (
        {
            "timestamp": pd.Timestamp("2024-01-01 01:00"),
            "count": 2,
            "mean": 10.0,
            "minimum": 0.0,
            "maximum": 20.0,
            "std": pytest.approx(14.1421356237),
        },
    )


def test_pipeline_supports_custom_column_names() -> None:
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20, freq="h"),
            "metric": [1.0] * 10 + [10.0] * 10,
        }
    )
    pipeline = AnalysisPipeline(
        preprocessor=TimeSeriesPreprocessor(
            timestamp_column="date",
            value_column="metric",
        )
    )

    result = pipeline.run(data)

    assert result.data.columns.tolist() == ["date", "metric"]
    assert result.change_points.timestamps == (pd.Timestamp("2024-01-01 10:00"),)
