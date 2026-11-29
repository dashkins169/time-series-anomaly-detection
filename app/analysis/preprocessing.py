"""Input validation and preparation for time-series analysis."""

from __future__ import annotations

from datetime import date, datetime
from numbers import Real
import re
from typing import Literal

import numpy as np
import pandas as pd

from .errors import AnalysisErrorCode
from .models import DuplicateTimestampSummary, PreprocessingResult


TimestampUnit = Literal["s", "ms"]
_NUMERIC_TIMESTAMP_PATTERN = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


class TimeSeriesPreprocessingError(ValueError):
    """Raised when a time series cannot be prepared for analysis."""

    def __init__(
        self,
        message: str,
        code: AnalysisErrorCode = AnalysisErrorCode.INVALID_TIME_SERIES,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details) if details is not None else {}


class TimeSeriesPreprocessor:
    """Validate and prepare a DataFrame with timestamp and value columns.

    When ``frequency`` is provided, the input is reindexed to a regular
    timeline between its first and last timestamp. Original timestamps that
    do not fall on that grid are preserved as well, so observations are not
    silently discarded. Missing values are reported in the result and filled
    according to ``fill_method``. The ``reject`` method fails before detectors
    receive imputed data, while ``none`` leaves missing values untouched for
    callers that manage them separately.
    Duplicate timestamps are combined by taking the mean value.
    """

    def __init__(
        self,
        timestamp_column: str = "timestamp",
        value_column: str = "value",
        frequency: str | None = None,
        fill_method: str = "interpolate",
        timestamp_format: str | None = None,
        timestamp_unit: TimestampUnit | None = None,
    ) -> None:
        if not timestamp_column or not value_column:
            raise ValueError("Column names must not be empty")
        if timestamp_column == value_column:
            raise ValueError("Timestamp and value columns must be different")
        if fill_method not in {
            "interpolate",
            "ffill",
            "bfill",
            "none",
            "reject",
        }:
            raise ValueError(
                "fill_method must be one of: interpolate, ffill, bfill, none, reject"
            )
        if timestamp_format is not None and (
            not isinstance(timestamp_format, str) or not timestamp_format
        ):
            raise ValueError("timestamp_format must be a non-empty string")
        if timestamp_unit not in (None, "s", "ms"):
            raise ValueError("timestamp_unit must be one of: s, ms")
        if timestamp_format is not None and timestamp_unit is not None:
            raise ValueError(
                "timestamp_format and timestamp_unit cannot be combined"
            )

        self.timestamp_column = timestamp_column
        self.value_column = value_column
        self.frequency = frequency
        self.fill_method = fill_method
        self.timestamp_format = timestamp_format
        self.timestamp_unit = timestamp_unit

    def preprocess(self, data: pd.DataFrame) -> PreprocessingResult:
        """Validate and prepare *data* for downstream detectors.

        The returned frame contains the configured timestamp and value
        columns, sorted by timestamp. The input frame is never modified.
        """

        self._validate_input(data)

        prepared = data[[self.timestamp_column, self.value_column]].copy()
        parsed_timestamps = pd.Series(
            [
                self._parse_timestamp(value)
                for value in prepared[self.timestamp_column]
            ],
            index=prepared.index,
        )
        invalid_timestamps = parsed_timestamps.isna()
        if invalid_timestamps.any():
            invalid_positions = [
                position
                for position, is_invalid in enumerate(
                    invalid_timestamps.tolist()
                )
                if is_invalid
            ]
            raise TimeSeriesPreprocessingError(
                "Timestamp column contains invalid or missing dates",
                AnalysisErrorCode.INVALID_TIMESTAMP,
                {
                    "column": self.timestamp_column,
                    "invalid_count": len(invalid_positions),
                    "invalid_positions": invalid_positions[:10],
                },
            )
        self._validate_timezone_consistency(parsed_timestamps)
        prepared[self.timestamp_column] = parsed_timestamps

        numeric_values = pd.to_numeric(
            prepared[self.value_column], errors="coerce"
        )
        invalid_values = (
            prepared[self.value_column].notna() & numeric_values.isna()
        )
        if invalid_values.any():
            invalid_positions = [
                position
                for position, is_invalid in enumerate(invalid_values.tolist())
                if is_invalid
            ]
            raise TimeSeriesPreprocessingError(
                "Value column contains non-numeric values",
                AnalysisErrorCode.INVALID_VALUES,
                {
                    "column": self.value_column,
                    "invalid_count": len(invalid_positions),
                    "invalid_positions": invalid_positions[:10],
                },
            )
        non_finite_values = pd.Series(
            ~np.isfinite(
                numeric_values.to_numpy(dtype=float, na_value=np.nan)
            ),
            index=numeric_values.index,
        ) & numeric_values.notna()
        if non_finite_values.any():
            invalid_positions = [
                position
                for position, is_invalid in enumerate(
                    non_finite_values.tolist()
                )
                if is_invalid
            ]
            raise TimeSeriesPreprocessingError(
                "Value column contains non-finite values",
                AnalysisErrorCode.INVALID_VALUES,
                {
                    "column": self.value_column,
                    "invalid_count": len(invalid_positions),
                    "invalid_positions": invalid_positions[:10],
                },
            )
        prepared[self.value_column] = numeric_values

        prepared = prepared.sort_values(self.timestamp_column)
        duplicate_counts = prepared.groupby(
            self.timestamp_column,
            sort=True,
            dropna=False,
        ).size()
        duplicate_counts = duplicate_counts[duplicate_counts > 1]
        duplicate_timestamps = tuple(
            pd.Timestamp(timestamp) for timestamp in duplicate_counts.index
        )
        duplicate_group_count = len(duplicate_timestamps)
        duplicate_row_count = int((duplicate_counts - 1).sum())
        duplicate_details = tuple(
            DuplicateTimestampSummary(
                timestamp=pd.Timestamp(timestamp),
                count=int(len(values)),
                mean=_optional_float(values.mean()),
                minimum=_optional_float(values.min()),
                maximum=_optional_float(values.max()),
                std=_optional_float(values.std(ddof=1)),
            )
            for timestamp, values in prepared.groupby(
                self.timestamp_column,
                sort=True,
                dropna=False,
            )[self.value_column]
            if len(values) > 1
        )
        prepared = (
            prepared.groupby(
                self.timestamp_column,
                as_index=False,
                sort=True,
                dropna=False,
            )[self.value_column]
            .mean()
        )
        prepared = prepared.set_index(self.timestamp_column)

        if self.frequency is not None:
            try:
                regular_index = pd.date_range(
                    start=prepared.index.min(),
                    end=prepared.index.max(),
                    freq=self.frequency,
                )
            except (TypeError, ValueError) as error:
                raise TimeSeriesPreprocessingError(
                    f"Invalid frequency: {self.frequency!r}",
                    AnalysisErrorCode.INVALID_FREQUENCY,
                    {"frequency": str(self.frequency)},
                ) from error
            regular_index = regular_index.union(prepared.index).sort_values()
            prepared = prepared.reindex(regular_index)

        prepared.index.name = self.timestamp_column
        is_regular, gap_count, largest_gap_seconds = _summarize_time_regularity(
            prepared.index
        )
        missing_mask = prepared[self.value_column].isna()
        missing_timestamps = tuple(
            pd.Timestamp(timestamp)
            for timestamp in prepared.index[missing_mask]
        )
        imputed_mask = missing_mask & (self.fill_method != "none")

        if self.fill_method == "reject" and missing_mask.any():
            raise TimeSeriesPreprocessingError(
                "Missing values are not allowed when fill_method='reject'",
                AnalysisErrorCode.INVALID_VALUES,
                {
                    "column": self.value_column,
                    "fill_method": self.fill_method,
                    "missing_count": len(missing_timestamps),
                    "missing_timestamps": tuple(
                        timestamp.isoformat()
                        for timestamp in missing_timestamps
                    ),
                },
            )

        prepared[self.value_column] = self._fill_values(
            prepared[self.value_column]
        )
        if (
            self.fill_method != "none"
            and prepared[self.value_column].isna().any()
        ):
            remaining_positions = [
                position
                for position, is_missing in enumerate(
                    prepared[self.value_column].isna().tolist()
                )
                if is_missing
            ]
            raise TimeSeriesPreprocessingError(
                "Missing values remain after applying the selected fill method",
                AnalysisErrorCode.INVALID_VALUES,
                {
                    "column": self.value_column,
                    "fill_method": self.fill_method,
                    "remaining_missing_count": len(remaining_positions),
                    "missing_positions": remaining_positions[:10],
                },
            )

        return PreprocessingResult(
            data=prepared.reset_index(),
            missing_timestamps=missing_timestamps,
            imputed_mask=tuple(bool(value) for value in imputed_mask.to_numpy()),
            was_regularized=self.frequency is not None,
            duplicate_group_count=duplicate_group_count,
            duplicate_row_count=duplicate_row_count,
            duplicate_timestamps=duplicate_timestamps,
            duplicate_details=duplicate_details,
            is_regular=is_regular,
            gap_count=gap_count,
            largest_gap_seconds=largest_gap_seconds,
        )

    def _validate_input(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if data.empty:
            raise TimeSeriesPreprocessingError(
                "Input time series is empty",
                AnalysisErrorCode.EMPTY_TIME_SERIES,
                {"row_count": 0},
            )

        required_columns = {self.timestamp_column, self.value_column}
        missing_columns = required_columns.difference(data.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise TimeSeriesPreprocessingError(
                f"Missing required columns: {missing}",
                AnalysisErrorCode.MISSING_COLUMNS,
                {
                    "required_columns": sorted(required_columns),
                    "missing_columns": sorted(missing_columns),
                },
            )

    def _parse_timestamp(self, value: object) -> pd.Timestamp:
        if value is None or value is pd.NaT or value is pd.NA:
            return pd.NaT
        try:
            if bool(pd.isna(value)):
                return pd.NaT
        except (TypeError, ValueError):
            return pd.NaT

        if isinstance(value, (bool, np.bool_)):
            return pd.NaT
        if isinstance(value, Real):
            return self._parse_numeric_timestamp(value)
        if isinstance(value, str):
            stripped_value = value.strip()
            if _NUMERIC_TIMESTAMP_PATTERN.fullmatch(stripped_value):
                if self.timestamp_unit is None:
                    return pd.NaT
                return self._parse_numeric_timestamp(stripped_value)
            parse_format = self.timestamp_format or "ISO8601"
            try:
                return pd.Timestamp(
                    pd.to_datetime(
                        value,
                        format=parse_format,
                        errors="coerce",
                    )
                )
            except (TypeError, ValueError, OverflowError):
                return pd.NaT
        if isinstance(value, (date, datetime, pd.Timestamp)):
            try:
                return pd.Timestamp(value)
            except (TypeError, ValueError, OverflowError):
                return pd.NaT
        try:
            return pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            return pd.NaT

    def _parse_numeric_timestamp(self, value: object) -> pd.Timestamp:
        if self.timestamp_unit is None:
            return pd.NaT
        try:
            return pd.Timestamp(
                pd.to_datetime(
                    float(value),
                    unit=self.timestamp_unit,
                    errors="coerce",
                )
            )
        except (TypeError, ValueError, OverflowError):
            return pd.NaT

    def _validate_timezone_consistency(
        self,
        timestamps: pd.Series,
    ) -> None:
        timezone_names = {
            str(timestamp.tz)
            if timestamp.tz is not None
            else None
            for timestamp in timestamps
        }
        has_naive = None in timezone_names
        aware_timezones = sorted(
            timezone for timezone in timezone_names if timezone is not None
        )
        has_mixed_timezones = has_naive and bool(aware_timezones)
        has_multiple_aware_timezones = len(aware_timezones) > 1
        if not (has_mixed_timezones or has_multiple_aware_timezones):
            return
        raise TimeSeriesPreprocessingError(
            "Timestamp column mixes timezone-naive and timezone-aware values "
            "or contains multiple timezones",
            AnalysisErrorCode.INVALID_TIMESTAMP,
            {
                "column": self.timestamp_column,
                "timezones": aware_timezones,
                "contains_naive": has_naive,
            },
        )

    def _fill_values(self, values: pd.Series) -> pd.Series:
        if self.fill_method == "interpolate":
            return values.interpolate(method="time", limit_direction="both")
        if self.fill_method == "ffill":
            return values.ffill()
        if self.fill_method == "bfill":
            return values.bfill()
        return values


def _optional_float(value: object) -> float | None:
    """Convert a pandas statistic to an optional Python float."""

    if pd.isna(value):
        return None
    return float(value)


def _summarize_time_regularity(
    timestamps: pd.Index,
) -> tuple[bool, int, float]:
    """Summarize equality of elapsed timestamp intervals in seconds."""

    if len(timestamps) < 2:
        return True, 0, 0.0

    deltas = pd.Series(timestamps).diff().dropna()
    delta_seconds = deltas.dt.total_seconds()
    base_step = float(delta_seconds.min())
    gap_mask = delta_seconds > base_step
    return (
        not bool(gap_mask.any()),
        int(gap_mask.sum()),
        float(delta_seconds.max()),
    )
