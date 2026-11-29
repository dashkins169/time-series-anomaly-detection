"""Reproducible synthetic time-series data for experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

SUPPORTED_SCENARIOS = {
    "piecewise_constant",
    "trend",
    "seasonality",
    "variance_change",
}


@dataclass(frozen=True)
class SyntheticSeriesConfig:
    """Configuration of a piecewise-constant synthetic time series."""

    segment_lengths: tuple[int, ...] = (100, 100, 100)
    segment_means: tuple[float, ...] = (10.0, 20.0, 5.0)
    noise_std: float = 1.0
    anomaly_positions: tuple[int, ...] = ()
    anomaly_magnitudes: tuple[float, ...] = ()
    missing_value_rate: float = 0.0
    drop_timestamp_rate: float = 0.0
    seed: int = 42
    scenario: str = "piecewise_constant"
    trend_slopes: tuple[float, ...] = ()
    seasonal_amplitude: float = 0.0
    seasonal_period: int = 24
    segment_noise_stds: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SyntheticSeriesResult:
    """Generated observations together with their known ground truth."""

    data: pd.DataFrame
    true_change_points: tuple[int, ...]
    true_anomaly_indices: tuple[int, ...]
    true_change_point_timestamps: tuple[pd.Timestamp, ...]
    true_anomaly_timestamps: tuple[pd.Timestamp, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


class SyntheticSeriesGenerator:
    """Generate reproducible piecewise-constant time series."""

    def __init__(self, config: SyntheticSeriesConfig) -> None:
        self._validate_config(config)
        self.config = config

    def generate(
        self,
        start: str | pd.Timestamp = "2024-01-01",
        frequency: str = "h",
    ) -> SyntheticSeriesResult:
        """Generate observations and return their known ground truth."""

        rng = np.random.default_rng(self.config.seed)
        sample_count = sum(self.config.segment_lengths)
        timestamps = self._build_timestamps(start, frequency, sample_count)
        true_change_points = self._change_points()
        true_anomaly_indices = self.config.anomaly_positions

        segment_values = np.concatenate(
            [
                np.full(length, mean, dtype=float)
                for length, mean in zip(
                    self.config.segment_lengths,
                    self.config.segment_means,
                    strict=True,
                )
            ]
        )
        segment_ids = np.concatenate(
            [
                np.full(segment_length, segment_index, dtype=int)
                for segment_index, segment_length in enumerate(
                    self.config.segment_lengths
                )
            ]
        )
        local_positions = np.concatenate(
            [
                np.arange(segment_length, dtype=float)
                for segment_length in self.config.segment_lengths
            ]
        )
        slopes = self._effective_trend_slopes()
        values = segment_values + slopes[segment_ids] * local_positions
        if self.config.seasonal_amplitude:
            values += self.config.seasonal_amplitude * np.sin(
                2.0
                * np.pi
                * np.arange(sample_count)
                / self.config.seasonal_period
            )
        values += rng.normal(
            loc=0.0,
            scale=self._effective_noise_stds(),
            size=sample_count,
        )
        for position, magnitude in zip(
            self.config.anomaly_positions,
            self.config.anomaly_magnitudes,
            strict=True,
        ):
            values[position] += magnitude

        protected_positions = set(true_change_points) | set(true_anomaly_indices)
        missing_positions = self._sample_positions(
            rng,
            sample_count,
            self.config.missing_value_rate,
            protected_positions,
        )
        values[list(missing_positions)] = np.nan

        dropped_positions = self._sample_positions(
            rng,
            sample_count,
            self.config.drop_timestamp_rate,
            protected_positions | set(missing_positions),
        )
        keep_mask = np.ones(sample_count, dtype=bool)
        keep_mask[list(dropped_positions)] = False

        data = pd.DataFrame(
            {
                "timestamp": timestamps[keep_mask],
                "value": values[keep_mask],
            }
        ).reset_index(drop=True)

        return SyntheticSeriesResult(
            data=data,
            true_change_points=true_change_points,
            true_anomaly_indices=true_anomaly_indices,
            true_change_point_timestamps=tuple(
                pd.Timestamp(timestamps[position]) for position in true_change_points
            ),
            true_anomaly_timestamps=tuple(
                pd.Timestamp(timestamps[position])
                for position in true_anomaly_indices
            ),
            metadata={
                "seed": self.config.seed,
                "canonical_sample_count": sample_count,
                "noise_std": self.config.noise_std,
                "segment_lengths": self.config.segment_lengths,
                "segment_means": self.config.segment_means,
                "missing_value_rate": self.config.missing_value_rate,
                "drop_timestamp_rate": self.config.drop_timestamp_rate,
                "missing_value_positions": tuple(sorted(missing_positions)),
                "dropped_timestamp_positions": tuple(sorted(dropped_positions)),
                "frequency": frequency,
                "scenario": self.config.scenario,
                "trend_slopes": tuple(float(value) for value in slopes),
                "seasonal_amplitude": self.config.seasonal_amplitude,
                "seasonal_period": self.config.seasonal_period,
                "segment_noise_stds": tuple(
                    float(value) for value in self._effective_segment_noise_stds()
                ),
            },
        )

    def _effective_trend_slopes(self) -> np.ndarray:
        if not self.config.trend_slopes:
            return np.zeros(len(self.config.segment_lengths), dtype=float)
        return np.asarray(self.config.trend_slopes, dtype=float)

    def _effective_noise_stds(self) -> np.ndarray:
        segment_stds = self._effective_segment_noise_stds()
        segment_ids = np.concatenate(
            [
                np.full(segment_length, segment_index, dtype=int)
                for segment_index, segment_length in enumerate(
                    self.config.segment_lengths
                )
            ]
        )
        return segment_stds[segment_ids]

    def _effective_segment_noise_stds(self) -> np.ndarray:
        if self.config.segment_noise_stds is None:
            return np.full(
                len(self.config.segment_lengths),
                self.config.noise_std,
                dtype=float,
            )
        return np.asarray(self.config.segment_noise_stds, dtype=float)

    def _change_points(self) -> tuple[int, ...]:
        points: list[int] = []
        position = 0
        for length in self.config.segment_lengths[:-1]:
            position += length
            points.append(position)
        return tuple(points)

    @staticmethod
    def _build_timestamps(
        start: str | pd.Timestamp,
        frequency: str,
        sample_count: int,
    ) -> pd.DatetimeIndex:
        try:
            return pd.date_range(start=start, periods=sample_count, freq=frequency)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid start or frequency: {frequency!r}") from error

    @staticmethod
    def _sample_positions(
        rng: np.random.Generator,
        sample_count: int,
        rate: float,
        protected_positions: set[int],
    ) -> set[int]:
        candidates = sorted(set(range(sample_count)) - protected_positions)
        requested_count = int(sample_count * rate)
        if requested_count > len(candidates):
            raise ValueError("Requested removals exceed available positions")
        if requested_count == 0:
            return set()
        selected = rng.choice(candidates, size=requested_count, replace=False)
        return {int(position) for position in selected}

    @staticmethod
    def _validate_config(config: SyntheticSeriesConfig) -> None:
        if config.scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(
                "scenario must be one of: "
                + ", ".join(sorted(SUPPORTED_SCENARIOS))
            )
        if not config.segment_lengths:
            raise ValueError("At least one segment is required")
        if len(config.segment_lengths) != len(config.segment_means):
            raise ValueError(
                "segment_lengths and segment_means must have equal lengths"
            )
        if any(
            not isinstance(length, (int, np.integer)) or isinstance(length, bool)
            or length <= 0
            for length in config.segment_lengths
        ):
            raise ValueError("segment_lengths must contain positive integers")
        if any(not math.isfinite(mean) for mean in config.segment_means):
            raise ValueError("segment_means must contain finite numbers")
        if not math.isfinite(config.noise_std) or config.noise_std < 0:
            raise ValueError("noise_std must be a finite non-negative number")
        if config.trend_slopes and len(config.trend_slopes) != len(
            config.segment_lengths
        ):
            raise ValueError("trend_slopes must have one value per segment")
        if any(not math.isfinite(slope) for slope in config.trend_slopes):
            raise ValueError("trend_slopes must contain finite numbers")
        if not math.isfinite(config.seasonal_amplitude):
            raise ValueError("seasonal_amplitude must be finite")
        if (
            isinstance(config.seasonal_period, bool)
            or not isinstance(config.seasonal_period, (int, np.integer))
            or config.seasonal_period < 2
        ):
            raise ValueError("seasonal_period must be an integer at least 2")
        if config.segment_noise_stds is not None:
            if len(config.segment_noise_stds) != len(config.segment_lengths):
                raise ValueError(
                    "segment_noise_stds must have one value per segment"
                )
            if any(
                not math.isfinite(std) or std < 0
                for std in config.segment_noise_stds
            ):
                raise ValueError(
                    "segment_noise_stds must contain finite non-negative numbers"
                )
        if len(config.anomaly_positions) != len(config.anomaly_magnitudes):
            raise ValueError(
                "anomaly_positions and anomaly_magnitudes must have equal lengths"
            )

        sample_count = sum(config.segment_lengths)
        if len(set(config.anomaly_positions)) != len(config.anomaly_positions):
            raise ValueError("anomaly_positions must be unique")
        if any(
            not isinstance(position, (int, np.integer))
            or isinstance(position, bool)
            or position < 0
            or position >= sample_count
            for position in config.anomaly_positions
        ):
            raise ValueError("anomaly_positions must be valid sample positions")
        if any(
            not math.isfinite(magnitude)
            for magnitude in config.anomaly_magnitudes
        ):
            raise ValueError("anomaly_magnitudes must contain finite numbers")
        for name, rate in (
            ("missing_value_rate", config.missing_value_rate),
            ("drop_timestamp_rate", config.drop_timestamp_rate),
        ):
            if not math.isfinite(rate) or not 0 <= rate <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not isinstance(config.seed, (int, np.integer)) or isinstance(config.seed, bool):
            raise ValueError("seed must be an integer")
