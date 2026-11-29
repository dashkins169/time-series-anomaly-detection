"""Baseline detectors used for algorithm comparison experiments."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import ruptures as rpt

from .models import AnomalyResult, ChangePointResult

_MAD_NORMALIZATION = 0.6744897501960817


class IQRAnomalyDetector:
    """Detect global outliers using Tukey's interquartile rule."""

    def __init__(
        self,
        multiplier: float = 1.5,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("multiplier must be a finite positive number")
        _validate_column_names(timestamp_column, value_column)
        self.multiplier = multiplier
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> AnomalyResult:
        """Return observations outside the Tukey IQR fences."""

        values, timestamps = _validated_values_and_timestamps(
            data, self.timestamp_column, self.value_column
        )
        q1, q3 = np.quantile(values, [0.25, 0.75])
        iqr = float(q3 - q1)

        if iqr == 0:
            distances = np.abs(values - q1)
            anomaly_mask = distances > 0
            scores = np.where(anomaly_mask, np.inf, 0.0)
        else:
            lower = q1 - self.multiplier * iqr
            upper = q3 + self.multiplier * iqr
            anomaly_mask = (values < lower) | (values > upper)
            scores = np.maximum(
                np.maximum((q1 - values) / iqr, (values - q3) / iqr),
                0.0,
            )

        indices = np.flatnonzero(anomaly_mask)
        return AnomalyResult(
            indices=tuple(int(index) for index in indices),
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            values=tuple(float(values[index]) for index in indices),
            scores=tuple(float(scores[index]) for index in indices),
            threshold=self.multiplier,
            method="iqr",
            score_series=tuple(float(score) for score in scores),
        )


class RollingMADAnomalyDetector:
    """Detect local outliers using a centered rolling median and MAD."""

    def __init__(
        self,
        threshold: float = 3.5,
        window_size: int = 7,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be a finite positive number")
        if isinstance(window_size, bool) or window_size < 3 or window_size % 2 == 0:
            raise ValueError("window_size must be an odd integer at least 3")
        _validate_column_names(timestamp_column, value_column)
        self.threshold = threshold
        self.window_size = window_size
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> AnomalyResult:
        """Return observations whose local robust score exceeds the threshold."""

        values, timestamps = _validated_values_and_timestamps(
            data, self.timestamp_column, self.value_column
        )
        series = pd.Series(values, dtype=float)
        local_median = series.rolling(
            window=self.window_size,
            center=True,
            min_periods=1,
        ).median()
        local_deviations = (series - local_median).abs()
        local_mad = local_deviations.rolling(
            window=self.window_size,
            center=True,
            min_periods=1,
        ).median()

        global_median = float(np.median(values))
        global_mad = float(np.median(np.abs(values - global_median)))
        local_median = local_median.fillna(global_median)
        local_mad = local_mad.replace(0, np.nan).fillna(global_mad)

        if global_mad == 0:
            scores = np.where(
                np.abs(values - local_median.to_numpy()) > 0,
                np.inf,
                0.0,
            )
        else:
            scores = _MAD_NORMALIZATION * np.abs(
                values - local_median.to_numpy()
            ) / local_mad.to_numpy()

        anomaly_mask = scores >= self.threshold
        indices = np.flatnonzero(anomaly_mask)
        return AnomalyResult(
            indices=tuple(int(index) for index in indices),
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            values=tuple(float(values[index]) for index in indices),
            scores=tuple(float(scores[index]) for index in indices),
            threshold=self.threshold,
            method="rolling_mad",
            score_series=tuple(float(score) for score in scores),
        )


class BinarySegmentationChangePointDetector:
    """Detect structural changes with ruptures Binary Segmentation."""

    def __init__(
        self,
        penalty: float = 5.0,
        min_size: int = 2,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        _validate_change_point_parameters(
            penalty, min_size, timestamp_column, value_column
        )
        self.penalty = penalty
        self.min_size = min_size
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> ChangePointResult:
        """Return structural changes found by greedy binary segmentation."""

        values, timestamps = _validated_values_and_timestamps(
            data, self.timestamp_column, self.value_column
        )
        sample_count = len(values)
        parameters = {
            "model": "l2",
            "penalty": self.penalty,
            "min_size": self.min_size,
            "sample_count": sample_count,
        }
        if sample_count < 2 * self.min_size:
            return ChangePointResult((), (), "binseg", parameters)

        signal = values.reshape(-1, 1)
        breakpoints = rpt.Binseg(
            model="l2", min_size=self.min_size
        ).fit(signal).predict(pen=self.penalty)
        indices = tuple(
            breakpoint for breakpoint in breakpoints if breakpoint < sample_count
        )
        return ChangePointResult(
            indices=indices,
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            method="binseg",
            parameters=parameters,
        )


class WindowChangePointDetector:
    """Detect structural changes with ruptures' local Window method."""

    def __init__(
        self,
        penalty: float = 5.0,
        width: int = 20,
        min_size: int = 2,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        _validate_change_point_parameters(
            penalty, min_size, timestamp_column, value_column
        )
        if isinstance(width, bool) or width < 2 * min_size:
            raise ValueError("width must be at least twice min_size")
        self.penalty = penalty
        self.width = width
        self.min_size = min_size
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> ChangePointResult:
        """Return structural changes from local left/right discrepancies."""

        values, timestamps = _validated_values_and_timestamps(
            data, self.timestamp_column, self.value_column
        )
        sample_count = len(values)
        parameters = {
            "model": "l2",
            "penalty": self.penalty,
            "width": self.width,
            "min_size": self.min_size,
            "sample_count": sample_count,
        }
        if sample_count < max(2 * self.min_size, self.width):
            return ChangePointResult((), (), "window", parameters)

        signal = values.reshape(-1, 1)
        breakpoints = rpt.Window(
            width=self.width,
            model="l2",
            min_size=self.min_size,
        ).fit(signal).predict(pen=self.penalty)
        indices = tuple(
            breakpoint for breakpoint in breakpoints if breakpoint < sample_count
        )
        return ChangePointResult(
            indices=indices,
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            method="window",
            parameters=parameters,
        )


class RBFChangePointDetector:
    """Detect distributional changes with PELT and an RBF cost model.

    Unlike the ``l2`` model used by :class:`ChangePointDetector`, the RBF
    kernel cost is sensitive to changes in the distribution inside a segment,
    including changes in its variance.
    """

    def __init__(
        self,
        penalty: float = 5.0,
        min_size: int = 2,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        _validate_change_point_parameters(
            penalty, min_size, timestamp_column, value_column
        )
        self.penalty = penalty
        self.min_size = min_size
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> ChangePointResult:
        """Return distributional changes found by PELT with ``model='rbf'``."""

        values, timestamps = _validated_values_and_timestamps(
            data, self.timestamp_column, self.value_column
        )
        sample_count = len(values)
        parameters = {
            "model": "rbf",
            "penalty": self.penalty,
            "min_size": self.min_size,
            "sample_count": sample_count,
        }
        if sample_count < 2 * self.min_size:
            return ChangePointResult((), (), "pelt_rbf", parameters)

        signal = values.reshape(-1, 1)
        breakpoints = rpt.Pelt(
            model="rbf", min_size=self.min_size
        ).fit(signal).predict(pen=self.penalty)
        indices = tuple(
            breakpoint for breakpoint in breakpoints if breakpoint < sample_count
        )
        return ChangePointResult(
            indices=indices,
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            method="pelt_rbf",
            parameters=parameters,
        )


def _validated_values_and_timestamps(
    data: pd.DataFrame,
    timestamp_column: str,
    value_column: str,
) -> tuple[np.ndarray, pd.Series]:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("Input time series is empty")
    missing_columns = {
        column
        for column in (timestamp_column, value_column)
        if column not in data.columns
    }
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    values = pd.to_numeric(data[value_column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("value column must contain only finite numbers")
    timestamps = pd.to_datetime(data[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("timestamp column must contain valid dates")
    return values.to_numpy(dtype=float), timestamps


def _validate_column_names(timestamp_column: str, value_column: str) -> None:
    if not timestamp_column or not value_column:
        raise ValueError("Column names must not be empty")
    if timestamp_column == value_column:
        raise ValueError("Timestamp and value columns must be different")


def _validate_change_point_parameters(
    penalty: float,
    min_size: int,
    timestamp_column: str,
    value_column: str,
) -> None:
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be a finite positive number")
    if isinstance(min_size, bool) or min_size < 2:
        raise ValueError("min_size must be at least 2")
    _validate_column_names(timestamp_column, value_column)
