"""Structural-change detection component."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
import ruptures as rpt

from .models import ChangePointResult


class ChangePointDetector:
    """Detect changes in the statistical structure of a time series."""

    _PENALTY_MODES = {"dynamic", "robust_scale"}

    def __init__(
        self,
        penalty: float | None = None,
        min_size: int = 2,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
        *,
        penalty_mode: Literal["dynamic", "robust_scale"] = "dynamic",
        penalty_lambda: float | None = None,
    ) -> None:
        if not isinstance(penalty_mode, str) or penalty_mode not in self._PENALTY_MODES:
            raise ValueError("penalty_mode must be 'dynamic' or 'robust_scale'")
        if penalty is not None and (not math.isfinite(penalty) or penalty <= 0):
            raise ValueError("penalty must be a finite positive number")
        if penalty is not None and penalty_mode != "dynamic":
            raise ValueError("explicit penalty is only supported in dynamic mode")
        if penalty_lambda is not None and (
            not math.isfinite(penalty_lambda) or penalty_lambda <= 0
        ):
            raise ValueError("penalty_lambda must be a finite positive number")
        if penalty_mode == "dynamic" and penalty_lambda is not None:
            raise ValueError("penalty_lambda is only supported in robust_scale mode")
        if min_size < 2:
            raise ValueError("min_size must be at least 2")
        self._validate_column_names(timestamp_column, value_column)
        self.penalty = penalty
        self.penalty_mode = penalty_mode
        self.penalty_lambda = penalty_lambda
        self.min_size = min_size
        self.timestamp_column = timestamp_column
        self.value_column = value_column

    def detect(self, data: pd.DataFrame) -> ChangePointResult:
        """Return detected structural changes using the PELT algorithm.

        ``data`` must contain the configured timestamp and value columns.
        Returned indices are positional and point to the first observation of
        a new segment; the final observation is not considered a change point.
        """

        self._validate_input(data)

        values = pd.to_numeric(data[self.value_column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError("value column must contain only finite numbers")

        timestamps = pd.to_datetime(data[self.timestamp_column], errors="coerce")
        if timestamps.isna().any():
            raise ValueError("timestamp column must contain valid dates")

        sample_count = len(values)
        numeric_values = values.to_numpy(dtype=float)
        penalty, scale_source = self._effective_penalty(numeric_values)
        if sample_count < 2 * self.min_size:
            return ChangePointResult(
                indices=(),
                timestamps=(),
                method="pelt",
                parameters=self._parameters(sample_count, penalty, scale_source),
            )

        signal = numeric_values.reshape(-1, 1)
        breakpoints = rpt.Pelt(model="l2", min_size=self.min_size).fit(signal).predict(
            pen=penalty
        )
        indices = tuple(
            breakpoint_index
            for breakpoint_index in breakpoints
            if breakpoint_index < sample_count
        )

        return ChangePointResult(
            indices=indices,
            timestamps=tuple(
                pd.Timestamp(timestamps.iloc[index]) for index in indices
            ),
            method="pelt",
            parameters=self._parameters(sample_count, penalty, scale_source),
        )

    def _effective_penalty(self, values: np.ndarray) -> tuple[float, str]:
        sample_count = len(values)
        if self.penalty is not None:
            return self.penalty, "not_applicable"
        if self.penalty_mode == "dynamic":
            return max(math.log(sample_count), 1.0), "not_applicable"

        scale, scale_source = self._robust_scale(values)
        if scale is None:
            return max(math.log(sample_count), 1.0), scale_source

        penalty_lambda = self.penalty_lambda or 1.0
        penalty = penalty_lambda * scale**2 * max(math.log(sample_count), 1.0)
        if not math.isfinite(penalty) or penalty <= 0:
            return max(math.log(sample_count), 1.0), "dynamic_fallback"
        return penalty, scale_source

    @staticmethod
    def _robust_scale(values: np.ndarray) -> tuple[float | None, str]:
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = 1.4826 * mad
        if math.isfinite(scale) and scale > 0:
            return scale, "mad"

        if len(values) > 1:
            standard_deviation = float(np.std(values, ddof=1))
            if math.isfinite(standard_deviation) and standard_deviation > 0:
                return standard_deviation, "std_fallback"
        return None, "dynamic_fallback"

    def _parameters(
        self, sample_count: int, penalty: float, scale_source: str
    ) -> dict[str, object]:
        return {
            "model": "l2",
            "penalty": penalty,
            "penalty_mode": self.penalty_mode,
            "penalty_lambda": (
                self.penalty_lambda or 1.0
                if self.penalty_mode == "robust_scale"
                else None
            ),
            "scale_source": scale_source,
            "min_size": self.min_size,
            "sample_count": sample_count,
        }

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
