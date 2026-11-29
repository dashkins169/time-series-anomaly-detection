"""Tests for baseline detectors used in algorithm comparisons."""

import pandas as pd
import pytest

from app.analysis.baselines import (
    BinarySegmentationChangePointDetector,
    IQRAnomalyDetector,
    RBFChangePointDetector,
    RollingMADAnomalyDetector,
    WindowChangePointDetector,
)


def _data(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=len(values), freq="h"),
            "value": values,
        }
    )


def test_iqr_detector_finds_global_outlier() -> None:
    result = IQRAnomalyDetector().detect(_data([1.0] * 5 + [20.0] + [1.0] * 5))

    assert result.indices == (5,)
    assert len(result.score_series) == 11
    assert result.method == "iqr"


def test_rolling_mad_detector_finds_local_outlier() -> None:
    result = RollingMADAnomalyDetector(window_size=5).detect(
        _data([10.0] * 5 + [50.0] + [10.0] * 5)
    )

    assert result.indices == (5,)
    assert len(result.score_series) == 11
    assert result.method == "rolling_mad"


@pytest.mark.parametrize(
    "detector",
    [
        BinarySegmentationChangePointDetector(penalty=2.0),
        WindowChangePointDetector(penalty=2.0, width=6),
    ],
)
def test_change_point_baselines_find_mean_shift(detector) -> None:
    result = detector.detect(_data([1.0] * 10 + [10.0] * 10))

    assert result.indices == (10,)
    assert result.method in {"binseg", "window"}


def test_rbf_change_point_detector_finds_variance_shift() -> None:
    values = [0.5, -0.5] * 10 + [2.0, -2.0] * 10

    result = RBFChangePointDetector(penalty=2.0, min_size=2).detect(
        _data(values)
    )

    assert result.indices == (20,)
    assert result.method == "pelt_rbf"
    assert result.parameters["model"] == "rbf"


def test_baselines_validate_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        IQRAnomalyDetector(multiplier=0)
    with pytest.raises(ValueError, match="odd"):
        RollingMADAnomalyDetector(window_size=4)
    with pytest.raises(ValueError, match="twice"):
        WindowChangePointDetector(width=3)
