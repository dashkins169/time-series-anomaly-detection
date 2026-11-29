"""Point-anomaly detection component."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .models import AnomalyResult


class AnomalyDetector:
    """Detect isolated anomalous observations in a prepared time series."""

    def __init__(
        self,
        threshold: float = 3.5,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
    ) -> None:
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be a finite positive number")
        self._validate_column_names(timestamp_column, value_column)
        self.threshold = threshold
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> AnomalyResult:
        """Return detected anomalies using the modified MAD z-score.

        ``data`` must contain the configured timestamp and value columns.
        Indices in the result are positional indices in the supplied frame.
        """

        self._validate_input(data)

        values = pd.to_numeric(data[self.value_column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError("value column must contain only finite numbers")

        numeric_values = values.to_numpy(dtype=float)
        median = float(np.median(numeric_values))
        deviations = np.abs(numeric_values - median)
        mad = float(np.median(deviations))

        if mad == 0:
            scores = np.where(deviations == 0, 0.0, np.inf)
        else:
            scores = 0.6744897501960817 * (numeric_values - median) / mad
            scores = np.abs(scores)

        anomaly_indices = np.flatnonzero(scores >= self.threshold)
        timestamps = pd.to_datetime(data[self.timestamp_column], errors="coerce")
        if timestamps.isna().any():
            raise ValueError("timestamp column must contain valid dates")

        return AnomalyResult(
            indices=tuple(int(index) for index in anomaly_indices),
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in anomaly_indices
            ),
            values=tuple(float(numeric_values[index]) for index in anomaly_indices),
            scores=tuple(float(scores[index]) for index in anomaly_indices),
            threshold=self.threshold,
            method="mad",
            score_series=tuple(float(score) for score in scores),
        )

    def _validate_input(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if data.empty:
            raise ValueError("Input time series is empty")
        missing_columns = {
            column
            for column in (self.timestamp_column, self.value_column)
            if column not in data.columns
        }
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns: {missing}")

    @staticmethod
    def _validate_column_names(
        timestamp_column: str, value_column: str
    ) -> None:
        if not timestamp_column or not value_column:
            raise ValueError("Column names must not be empty")
        if timestamp_column == value_column:
            raise ValueError("Timestamp and value columns must be different")
