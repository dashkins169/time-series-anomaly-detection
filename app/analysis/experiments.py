"""Reproducible experiments for evaluating the analytical pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real

import pandas as pd

from .anomaly_detector import AnomalyDetector
from .change_point_detector import ChangePointDetector
from .metrics import (
    DetectionMetrics,
    evaluate_anomalies,
    evaluate_change_points,
)
from .models import AnalysisResult
from .pipeline import AnalysisPipeline
from .synthetic_data import (
    SUPPORTED_SCENARIOS,
    SyntheticSeriesConfig,
    SyntheticSeriesGenerator,
)


@dataclass(frozen=True)
class SyntheticExperimentResult:
    """Pipeline output and metrics for one synthetic-series experiment."""

    generated_data: pd.DataFrame
    analyzed_data: pd.DataFrame
    analysis: AnalysisResult
    true_change_point_indices: tuple[int, ...]
    predicted_change_point_indices: tuple[int, ...]
    change_point_metrics: DetectionMetrics
    true_anomaly_indices: tuple[int, ...]
    predicted_anomaly_indices: tuple[int, ...]
    anomaly_metrics: DetectionMetrics


@dataclass(frozen=True)
class SyntheticBenchmarkConfig:
    """Parameter grid for the change-point benchmark."""

    noise_stds: tuple[float, ...] = (0.5, 1.0, 2.0)
    missing_value_rates: tuple[float, ...] = (0.0, 0.1, 0.2)
    drop_timestamp_rates: tuple[float, ...] = (0.0, 0.1, 0.2)
    penalties: tuple[float, ...] = (2.0, 5.0, 10.0)
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5)
    segment_lengths: tuple[int, ...] = (100, 100, 100)
    segment_means: tuple[float, ...] = (10.0, 20.0, 5.0)
    tolerance: int = 3
    tuning_seeds: tuple[int, ...] | None = None
    scenario_names: tuple[str, ...] = ("piecewise_constant",)

    def __post_init__(self) -> None:
        """Validate the benchmark grid before running experiments."""

        _validate_common_grid(
            noise_stds=self.noise_stds,
            missing_value_rates=self.missing_value_rates,
            drop_timestamp_rates=self.drop_timestamp_rates,
            seeds=self.seeds,
            tuning_seeds=self.tuning_seeds,
            segment_lengths=self.segment_lengths,
            segment_means=self.segment_means,
        )
        _validate_non_empty_grid(self.penalties, "penalties")
        _validate_positive_grid(self.penalties, "penalties")
        if isinstance(self.tolerance, bool) or not isinstance(
            self.tolerance, Integral
        ) or self.tolerance < 0:
            raise ValueError("tolerance must be a non-negative integer")
        _validate_scenario_names(self.scenario_names)


@dataclass(frozen=True)
class AnomalyBenchmarkConfig:
    """Parameter grid for the point-anomaly benchmark."""

    noise_stds: tuple[float, ...] = (0.5, 1.0, 2.0)
    missing_value_rates: tuple[float, ...] = (0.0, 0.1, 0.2)
    drop_timestamp_rates: tuple[float, ...] = (0.0, 0.1, 0.2)
    thresholds: tuple[float, ...] = (2.5, 3.5, 5.0)
    seeds: tuple[int, ...] = (1, 2, 3, 4, 5)
    segment_lengths: tuple[int, ...] = (100, 100, 100)
    segment_means: tuple[float, ...] = (10.0, 20.0, 5.0)
    anomaly_positions: tuple[int, ...] = (50, 150, 250)
    anomaly_magnitudes: tuple[float, ...] = (40.0, -40.0, 40.0)
    tuning_seeds: tuple[int, ...] | None = None
    scenario_names: tuple[str, ...] = ("piecewise_constant",)

    def __post_init__(self) -> None:
        """Validate the anomaly benchmark grid before running it."""

        _validate_common_grid(
            noise_stds=self.noise_stds,
            missing_value_rates=self.missing_value_rates,
            drop_timestamp_rates=self.drop_timestamp_rates,
            seeds=self.seeds,
            tuning_seeds=self.tuning_seeds,
            segment_lengths=self.segment_lengths,
            segment_means=self.segment_means,
        )
        _validate_non_empty_grid(self.thresholds, "thresholds")
        _validate_positive_grid(self.thresholds, "thresholds")
        if not self.anomaly_positions:
            raise ValueError("anomaly_positions must not be empty")
        if set(self.anomaly_positions) & set(
            _change_point_positions(self.segment_lengths)
        ):
            raise ValueError(
                "anomaly_positions must not coincide with change points"
            )
        SyntheticSeriesConfig(
            segment_lengths=tuple(self.segment_lengths),
            segment_means=tuple(self.segment_means),
            noise_std=float(self.noise_stds[0]),
            anomaly_positions=tuple(self.anomaly_positions),
            anomaly_magnitudes=tuple(self.anomaly_magnitudes),
            seed=int(self.seeds[0]),
        )
        _validate_scenario_names(self.scenario_names)


@dataclass(frozen=True)
class SyntheticBenchmarkResult:
    """Raw runs and aggregated metrics for a benchmark parameter grid."""

    runs: pd.DataFrame
    summary: pd.DataFrame
    tuning_runs: pd.DataFrame | None = None
    tuning_summary: pd.DataFrame | None = None
    selected_parameters: pd.DataFrame | None = None
    overall_summary: pd.DataFrame | None = None


def _validate_positive_grid(values: tuple[float, ...], name: str) -> None:
    """Ensure that a numeric grid contains only finite positive values."""

    if any(
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
        for value in values
    ):
        raise ValueError(f"{name} must contain positive numbers")


def _validate_common_grid(
    noise_stds: tuple[float, ...],
    missing_value_rates: tuple[float, ...],
    drop_timestamp_rates: tuple[float, ...],
    seeds: tuple[int, ...],
    tuning_seeds: tuple[int, ...] | None,
    segment_lengths: tuple[int, ...],
    segment_means: tuple[float, ...],
) -> None:
    """Validate parameters shared by both benchmark tracks."""

    _validate_non_empty_grid(noise_stds, "noise_stds")
    _validate_non_empty_grid(missing_value_rates, "missing_value_rates")
    _validate_non_empty_grid(drop_timestamp_rates, "drop_timestamp_rates")
    _validate_seed_grid(seeds, "seeds")
    if tuning_seeds is not None:
        _validate_seed_grid(tuning_seeds, "tuning_seeds")
        if set(seeds) & set(tuning_seeds):
            raise ValueError("seeds and tuning_seeds must be disjoint")
    if any(
        not isinstance(noise_std, Real)
        or isinstance(noise_std, bool)
        or not math.isfinite(noise_std)
        or noise_std < 0
        for noise_std in noise_stds
    ):
        raise ValueError("noise_stds must contain non-negative numbers")
    _validate_rates(missing_value_rates, "missing_value_rates")
    _validate_rates(drop_timestamp_rates, "drop_timestamp_rates")
    SyntheticSeriesConfig(
        segment_lengths=tuple(segment_lengths),
        segment_means=tuple(segment_means),
        noise_std=float(noise_stds[0]),
        seed=int(seeds[0]),
    )


def _validate_seed_grid(values: tuple[int, ...], name: str) -> None:
    """Ensure that a seed grid contains at least two unique integers."""

    if len(values) < 2:
        raise ValueError(f"{name} must contain at least two values")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")
    if any(
        isinstance(seed, bool) or not isinstance(seed, Integral)
        for seed in values
    ):
        raise ValueError(f"{name} must contain integers")


def _validate_scenario_names(values: tuple[str, ...]) -> None:
    """Ensure that the scenario grid contains supported unique names."""

    if not values:
        raise ValueError("scenario_names must not be empty")
    if len(set(values)) != len(values):
        raise ValueError("scenario_names must be unique")
    unknown = set(values).difference(SUPPORTED_SCENARIOS)
    if unknown:
        raise ValueError(
            "scenario_names contains unsupported values: "
            + ", ".join(sorted(unknown))
        )


def _change_point_positions(segment_lengths: tuple[int, ...]) -> tuple[int, ...]:
    """Return canonical boundaries between consecutive segments."""

    position = 0
    points: list[int] = []
    for length in segment_lengths[:-1]:
        position += length
        points.append(position)
    return tuple(points)


def run_synthetic_experiment(
    config: SyntheticSeriesConfig,
    pipeline: AnalysisPipeline | None = None,
    tolerance: int = 3,
    start: str | pd.Timestamp = "2024-01-01",
    frequency: str = "h",
) -> SyntheticExperimentResult:
    """Run the pipeline on synthetic data with known change points.

    Ground-truth timestamps are converted to positional indices after
    preprocessing. This keeps evaluation correct when preprocessing inserts,
    removes, or reorders observations.
    """

    generated = SyntheticSeriesGenerator(config).generate(
        start=start,
        frequency=frequency,
    )
    selected_pipeline = pipeline if pipeline is not None else AnalysisPipeline()
    analysis = selected_pipeline.run(generated.data)
    timestamp_column = selected_pipeline.preprocessor.timestamp_column
    true_indices = _timestamps_to_indices(
        analysis.data,
        generated.true_change_point_timestamps,
        timestamp_column,
    )
    predicted_indices = analysis.change_points.indices
    metrics = evaluate_change_points(
        true_points=true_indices,
        predicted_points=predicted_indices,
        tolerance=tolerance,
    )
    true_anomaly_indices = _timestamps_to_indices(
        analysis.data,
        generated.true_anomaly_timestamps,
        timestamp_column,
    )
    predicted_anomaly_indices = analysis.anomalies.indices
    anomaly_metrics = evaluate_anomalies(
        true_indices=true_anomaly_indices,
        predicted_indices=predicted_anomaly_indices,
    )

    return SyntheticExperimentResult(
        generated_data=generated.data,
        analyzed_data=analysis.data,
        analysis=analysis,
        true_change_point_indices=true_indices,
        predicted_change_point_indices=predicted_indices,
        change_point_metrics=metrics,
        true_anomaly_indices=true_anomaly_indices,
        predicted_anomaly_indices=predicted_anomaly_indices,
        anomaly_metrics=anomaly_metrics,
    )


def run_change_point_benchmark(
    config: SyntheticBenchmarkConfig | None = None,
) -> SyntheticBenchmarkResult:
    """Run a reproducible benchmark for structural change detection."""

    selected_config = (
        config if config is not None else SyntheticBenchmarkConfig()
    )
    rows: list[dict[str, float | int | None]] = []

    for noise_std, missing_rate, drop_rate, penalty, seed in product(
        selected_config.noise_stds,
        selected_config.missing_value_rates,
        selected_config.drop_timestamp_rates,
        selected_config.penalties,
        selected_config.seeds,
    ):
        series_config = SyntheticSeriesConfig(
            segment_lengths=selected_config.segment_lengths,
            segment_means=selected_config.segment_means,
            noise_std=noise_std,
            missing_value_rate=missing_rate,
            drop_timestamp_rate=drop_rate,
            seed=seed,
        )
        experiment = run_synthetic_experiment(
            config=series_config,
            pipeline=AnalysisPipeline(
                change_point_detector=ChangePointDetector(
                    penalty=penalty
                )
            ),
            tolerance=selected_config.tolerance,
        )
        metrics = experiment.change_point_metrics
        rows.append(
            {
                "noise_std": float(noise_std),
                "missing_value_rate": float(missing_rate),
                "drop_timestamp_rate": float(drop_rate),
                "penalty": float(penalty),
                "seed": int(seed),
                "true_positive": metrics.true_positive,
                "false_positive": metrics.false_positive,
                "false_negative": metrics.false_negative,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "mean_localization_error": metrics.mean_localization_error,
                "tolerance": metrics.tolerance,
            }
        )

    runs = pd.DataFrame(rows)
    summary = _summarize_benchmark(
        runs,
        group_columns=[
            "noise_std",
            "missing_value_rate",
            "drop_timestamp_rate",
            "penalty",
            "tolerance",
        ],
    )
    return SyntheticBenchmarkResult(runs=runs, summary=summary)


def run_synthetic_benchmark(
    config: SyntheticBenchmarkConfig | None = None,
) -> SyntheticBenchmarkResult:
    """Backward-compatible alias for :func:`run_change_point_benchmark`."""

    return run_change_point_benchmark(config)


def run_anomaly_benchmark(
    config: AnomalyBenchmarkConfig | None = None,
) -> SyntheticBenchmarkResult:
    """Run a reproducible benchmark for point-anomaly detection."""

    selected_config = (
        config if config is not None else AnomalyBenchmarkConfig()
    )
    rows: list[dict[str, float | int | None]] = []

    for noise_std, missing_rate, drop_rate, threshold, seed in product(
        selected_config.noise_stds,
        selected_config.missing_value_rates,
        selected_config.drop_timestamp_rates,
        selected_config.thresholds,
        selected_config.seeds,
    ):
        series_config = SyntheticSeriesConfig(
            segment_lengths=selected_config.segment_lengths,
            segment_means=selected_config.segment_means,
            noise_std=noise_std,
            anomaly_positions=selected_config.anomaly_positions,
            anomaly_magnitudes=selected_config.anomaly_magnitudes,
            missing_value_rate=missing_rate,
            drop_timestamp_rate=drop_rate,
            seed=seed,
        )
        experiment = run_synthetic_experiment(
            config=series_config,
            pipeline=AnalysisPipeline(
                anomaly_detector=AnomalyDetector(threshold=threshold)
            ),
        )
        metrics = experiment.anomaly_metrics
        rows.append(
            {
                "noise_std": float(noise_std),
                "missing_value_rate": float(missing_rate),
                "drop_timestamp_rate": float(drop_rate),
                "threshold": float(threshold),
                "seed": int(seed),
                "true_positive": metrics.true_positive,
                "false_positive": metrics.false_positive,
                "false_negative": metrics.false_negative,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "mean_localization_error": metrics.mean_localization_error,
                "tolerance": metrics.tolerance,
            }
        )

    runs = pd.DataFrame(rows)
    summary = _summarize_benchmark(
        runs,
        group_columns=[
            "noise_std",
            "missing_value_rate",
            "drop_timestamp_rate",
            "threshold",
        ],
    )
    return SyntheticBenchmarkResult(runs=runs, summary=summary)


def _timestamps_to_indices(
    data: pd.DataFrame,
    timestamps: tuple[pd.Timestamp, ...],
    timestamp_column: str,
) -> tuple[int, ...]:
    """Map known timestamps to their positions in the analyzed DataFrame."""

    if timestamp_column not in data.columns:
        raise ValueError(f"Missing timestamp column: {timestamp_column!r}")

    available_timestamps = pd.Index(data[timestamp_column])
    indices = available_timestamps.get_indexer(list(timestamps))
    if (indices < 0).any():
        missing = [
            timestamp
            for timestamp, index in zip(timestamps, indices, strict=True)
            if index < 0
        ]
        raise ValueError(
            "Ground-truth timestamps are missing from analyzed data: "
            f"{missing}"
        )
    return tuple(int(index) for index in indices)


def _summarize_benchmark(
    runs: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Aggregate metric means and sample standard deviations by configuration."""

    metric_columns = ["precision", "recall", "f1", "mean_localization_error"]
    aggregations = {
        f"{metric}_mean": (metric, "mean")
        for metric in metric_columns
    }
    aggregations.update(
        {
            f"{metric}_std": (metric, "std")
            for metric in metric_columns
        }
    )
    return (
        runs.groupby(group_columns, as_index=False, dropna=False)
        .agg(**aggregations)
        .sort_values(group_columns, ignore_index=True)
    )


def _validate_non_empty_grid(values: tuple[object, ...], name: str) -> None:
    """Ensure that a benchmark parameter grid is not empty."""

    if not values:
        raise ValueError(f"{name} must not be empty")


def _validate_rates(values: tuple[float, ...], name: str) -> None:
    """Ensure that all rates belong to the closed interval [0, 1]."""

    if any(
        not isinstance(rate, Real)
        or isinstance(rate, bool)
        or not math.isfinite(rate)
        or not 0 <= rate <= 1
        for rate in values
    ):
        raise ValueError(f"{name} must contain values between 0 and 1")
