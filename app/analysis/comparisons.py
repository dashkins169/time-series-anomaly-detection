"""Benchmark utilities for comparing analytical algorithms."""

from __future__ import annotations

import math
import time
from itertools import product
from numbers import Real

import pandas as pd

from .anomaly_detector import AnomalyDetector
from .baselines import (
    BinarySegmentationChangePointDetector,
    IQRAnomalyDetector,
    RBFChangePointDetector,
    RollingMADAnomalyDetector,
    WindowChangePointDetector,
)
from .change_point_detector import ChangePointDetector
from .confidence_intervals import bootstrap_mean_confidence_interval
from .experiments import (
    AnomalyBenchmarkConfig,
    SyntheticBenchmarkConfig,
    SyntheticBenchmarkResult,
    _timestamps_to_indices,
)
from .metrics import evaluate_anomalies, evaluate_change_points
from .preprocessing import TimeSeriesPreprocessor
from .synthetic_data import SyntheticSeriesConfig, SyntheticSeriesGenerator

DEFAULT_TUNING_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
DEVELOPMENT_EVALUATION_SEEDS: tuple[int, ...] = tuple(range(1, 21))
FINAL_EVALUATION_SEEDS: tuple[int, ...] = tuple(range(1, 31))
DEFAULT_SCENARIOS: tuple[str, ...] = (
    "piecewise_constant",
    "trend",
    "seasonality",
    "variance_change",
)

# Backward-compatible internal aliases used by the default comparison path.
_DEFAULT_TUNING_SEEDS = DEFAULT_TUNING_SEEDS
_DEFAULT_SCENARIOS = DEFAULT_SCENARIOS


def run_anomaly_comparison(
    config: AnomalyBenchmarkConfig | None = None,
    methods: tuple[str, ...] = ("mad", "iqr", "rolling_mad"),
    iqr_multipliers: tuple[float, ...] = (1.5, 3.0),
    rolling_window_sizes: tuple[int, ...] = (7,),
    *,
    bootstrap_resamples: int = 2_000,
    confidence_level: float = 0.95,
    bootstrap_random_state: int | None = 42,
) -> SyntheticBenchmarkResult:
    """Compare anomaly detectors with optional tuning/evaluation split."""

    selected_config = (
        config
        if config is not None
        else AnomalyBenchmarkConfig(
            tuning_seeds=_DEFAULT_TUNING_SEEDS,
            scenario_names=_DEFAULT_SCENARIOS,
        )
    )
    _validate_methods(methods, {"mad", "iqr", "rolling_mad"})
    _validate_bootstrap_options(
        bootstrap_resamples, confidence_level, bootstrap_random_state
    )
    _validate_positive_values(iqr_multipliers, "iqr_multipliers")
    _validate_rolling_windows(rolling_window_sizes)

    if selected_config.tuning_seeds is None:
        rows = _run_anomaly_grid(
            selected_config,
            selected_config.seeds,
            methods,
            iqr_multipliers,
            rolling_window_sizes,
        )
        return _comparison_result(
            rows,
            anomaly=True,
            bootstrap_resamples=bootstrap_resamples,
            confidence_level=confidence_level,
            bootstrap_random_state=bootstrap_random_state,
        )

    tuning_rows = _run_anomaly_grid(
        selected_config,
        selected_config.tuning_seeds,
        methods,
        iqr_multipliers,
        rolling_window_sizes,
    )
    tuning_runs = pd.DataFrame(tuning_rows)
    tuning_summary = _comparison_summary(
        tuning_runs,
        anomaly=True,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
    )
    selected_parameters = _select_parameters(tuning_summary, methods)
    evaluation_rows = _run_selected_anomaly_grid(
        selected_config,
        selected_config.seeds,
        selected_parameters,
    )
    return _comparison_result(
        evaluation_rows,
        anomaly=True,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
        tuning_runs=tuning_runs,
        tuning_summary=tuning_summary,
        selected_parameters=selected_parameters,
    )


def _run_anomaly_grid(
    config: AnomalyBenchmarkConfig,
    seeds: tuple[int, ...],
    methods: tuple[str, ...],
    iqr_multipliers: tuple[float, ...],
    rolling_window_sizes: tuple[int, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scenario, noise_std, missing_rate, drop_rate, seed in product(
        config.scenario_names,
        config.noise_stds,
        config.missing_value_rates,
        config.drop_timestamp_rates,
        seeds,
    ):
        series_config = _build_series_config(
            config=config,
            scenario=scenario,
            noise_std=noise_std,
            seed=seed,
            include_anomalies=True,
            missing_rate=missing_rate,
            drop_rate=drop_rate,
        )
        generated = SyntheticSeriesGenerator(series_config).generate()
        prepared = TimeSeriesPreprocessor().preprocess(generated.data).data
        true_indices = _timestamps_to_indices(
            prepared,
            generated.true_anomaly_timestamps,
            "timestamp",
        )

        for method in methods:
            for detector, parameter_name, parameter_value, window_size in (
                _anomaly_detectors(
                    method,
                    config.thresholds,
                    iqr_multipliers,
                    rolling_window_sizes,
                )
            ):
                rows.append(
                    _evaluate_detector(
                        prepared=prepared,
                        true_indices=true_indices,
                        scenario=scenario,
                        detector=detector,
                        noise_std=noise_std,
                        missing_rate=missing_rate,
                        drop_rate=drop_rate,
                        seed=seed,
                        method=method,
                        parameter_name=parameter_name,
                        parameter_value=parameter_value,
                        window_size=window_size,
                        anomaly=True,
                    )
                )
    return rows


def _run_selected_anomaly_grid(
    config: AnomalyBenchmarkConfig,
    seeds: tuple[int, ...],
    selected_parameters: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    detectors = tuple(_selected_anomaly_detectors(selected_parameters))
    for scenario, noise_std, missing_rate, drop_rate, seed in product(
        config.scenario_names,
        config.noise_stds,
        config.missing_value_rates,
        config.drop_timestamp_rates,
        seeds,
    ):
        series_config = _build_series_config(
            config=config,
            scenario=scenario,
            noise_std=noise_std,
            seed=seed,
            include_anomalies=True,
            missing_rate=missing_rate,
            drop_rate=drop_rate,
        )
        generated = SyntheticSeriesGenerator(series_config).generate()
        prepared = TimeSeriesPreprocessor().preprocess(generated.data).data
        true_indices = _timestamps_to_indices(
            prepared,
            generated.true_anomaly_timestamps,
            "timestamp",
        )

        for method, detector, parameter_name, parameter_value, window_size in detectors:
            rows.append(
                _evaluate_detector(
                    prepared=prepared,
                    true_indices=true_indices,
                    scenario=scenario,
                    detector=detector,
                    noise_std=noise_std,
                    missing_rate=missing_rate,
                    drop_rate=drop_rate,
                    seed=seed,
                    method=method,
                    parameter_name=parameter_name,
                    parameter_value=parameter_value,
                    window_size=window_size,
                    anomaly=True,
                )
            )
    return rows


def run_change_point_comparison(
    config: SyntheticBenchmarkConfig | None = None,
    methods: tuple[str, ...] = ("pelt", "pelt_rbf", "binseg", "window"),
    window_width: int = 20,
    *,
    bootstrap_resamples: int = 2_000,
    confidence_level: float = 0.95,
    bootstrap_random_state: int | None = 42,
) -> SyntheticBenchmarkResult:
    """Compare change-point detectors with optional tuning/evaluation split."""

    selected_config = (
        config
        if config is not None
        else SyntheticBenchmarkConfig(
            tuning_seeds=_DEFAULT_TUNING_SEEDS,
            scenario_names=_DEFAULT_SCENARIOS,
        )
    )
    _validate_methods(methods, {"pelt", "pelt_rbf", "binseg", "window"})
    _validate_bootstrap_options(
        bootstrap_resamples, confidence_level, bootstrap_random_state
    )
    if isinstance(window_width, bool) or window_width < 4:
        raise ValueError("window_width must be at least 4")

    if selected_config.tuning_seeds is None:
        rows = _run_change_point_grid(
            selected_config,
            selected_config.seeds,
            methods,
            window_width,
        )
        return _comparison_result(
            rows,
            anomaly=False,
            bootstrap_resamples=bootstrap_resamples,
            confidence_level=confidence_level,
            bootstrap_random_state=bootstrap_random_state,
        )

    tuning_rows = _run_change_point_grid(
        selected_config,
        selected_config.tuning_seeds,
        methods,
        window_width,
    )
    tuning_runs = pd.DataFrame(tuning_rows)
    tuning_summary = _comparison_summary(
        tuning_runs,
        anomaly=False,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
    )
    selected_parameters = _select_parameters(tuning_summary, methods)
    evaluation_rows = _run_selected_change_point_grid(
        selected_config,
        selected_config.seeds,
        selected_parameters,
        window_width,
    )
    return _comparison_result(
        evaluation_rows,
        anomaly=False,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
        tuning_runs=tuning_runs,
        tuning_summary=tuning_summary,
        selected_parameters=selected_parameters,
    )


def _run_change_point_grid(
    config: SyntheticBenchmarkConfig,
    seeds: tuple[int, ...],
    methods: tuple[str, ...],
    window_width: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for scenario, noise_std, missing_rate, drop_rate, seed, penalty in product(
        config.scenario_names,
        config.noise_stds,
        config.missing_value_rates,
        config.drop_timestamp_rates,
        seeds,
        config.penalties,
    ):
        series_config = _build_series_config(
            config=config,
            scenario=scenario,
            noise_std=noise_std,
            seed=seed,
            include_anomalies=False,
            missing_rate=missing_rate,
            drop_rate=drop_rate,
        )
        generated = SyntheticSeriesGenerator(series_config).generate()
        prepared = TimeSeriesPreprocessor().preprocess(generated.data).data
        true_indices = _timestamps_to_indices(
            prepared,
            generated.true_change_point_timestamps,
            "timestamp",
        )

        for method in methods:
            detector = _change_point_detector(method, penalty, window_width)
            rows.append(
                _evaluate_detector(
                    prepared=prepared,
                    true_indices=true_indices,
                    scenario=scenario,
                    detector=detector,
                    noise_std=noise_std,
                    missing_rate=missing_rate,
                    drop_rate=drop_rate,
                    seed=seed,
                    method=method,
                    parameter_name="penalty",
                    parameter_value=penalty,
                    window_size=window_width if method == "window" else None,
                    anomaly=False,
                    tolerance=config.tolerance,
                )
            )
    return rows


def _run_selected_change_point_grid(
    config: SyntheticBenchmarkConfig,
    seeds: tuple[int, ...],
    selected_parameters: pd.DataFrame,
    window_width: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    selected_penalties = {
        str(row["method"]): float(row["parameter_value"])
        for _, row in selected_parameters.iterrows()
    }
    for scenario, noise_std, missing_rate, drop_rate, seed in product(
        config.scenario_names,
        config.noise_stds,
        config.missing_value_rates,
        config.drop_timestamp_rates,
        seeds,
    ):
        series_config = _build_series_config(
            config=config,
            scenario=scenario,
            noise_std=noise_std,
            seed=seed,
            include_anomalies=False,
            missing_rate=missing_rate,
            drop_rate=drop_rate,
        )
        generated = SyntheticSeriesGenerator(series_config).generate()
        prepared = TimeSeriesPreprocessor().preprocess(generated.data).data
        true_indices = _timestamps_to_indices(
            prepared,
            generated.true_change_point_timestamps,
            "timestamp",
        )

        for method, penalty in selected_penalties.items():
            detector = _change_point_detector(method, penalty, window_width)
            rows.append(
                _evaluate_detector(
                    prepared=prepared,
                    true_indices=true_indices,
                    scenario=scenario,
                    detector=detector,
                    noise_std=noise_std,
                    missing_rate=missing_rate,
                    drop_rate=drop_rate,
                    seed=seed,
                    method=method,
                    parameter_name="penalty",
                    parameter_value=penalty,
                    window_size=window_width if method == "window" else None,
                    anomaly=False,
                    tolerance=config.tolerance,
                )
            )
    return rows


def _build_series_config(
    *,
    config: AnomalyBenchmarkConfig | SyntheticBenchmarkConfig,
    scenario: str,
    noise_std: float,
    seed: int,
    include_anomalies: bool,
    missing_rate: float,
    drop_rate: float,
) -> SyntheticSeriesConfig:
    """Create a scenario-specific generator configuration."""

    segment_count = len(config.segment_lengths)
    segment_means = tuple(config.segment_means)
    trend_slopes = ()
    seasonal_amplitude = 0.0
    segment_noise_stds = None

    if scenario == "trend":
        trend_slopes = tuple(
            0.04 if segment_index % 2 == 0 else -0.04
            for segment_index in range(segment_count)
        )
    elif scenario == "seasonality":
        seasonal_amplitude = 3.0
    elif scenario == "variance_change":
        segment_means = (segment_means[0],) * segment_count
        segment_noise_stds = tuple(
            noise_std * (0.5 if segment_index % 2 == 0 else 2.0)
            for segment_index in range(segment_count)
        )

    anomaly_positions = (
        tuple(config.anomaly_positions) if include_anomalies else ()
    )
    anomaly_magnitudes = (
        tuple(config.anomaly_magnitudes) if include_anomalies else ()
    )
    return SyntheticSeriesConfig(
        segment_lengths=config.segment_lengths,
        segment_means=segment_means,
        noise_std=noise_std,
        anomaly_positions=anomaly_positions,
        anomaly_magnitudes=anomaly_magnitudes,
        missing_value_rate=missing_rate,
        drop_timestamp_rate=drop_rate,
        seed=seed,
        scenario=scenario,
        trend_slopes=trend_slopes,
        seasonal_amplitude=seasonal_amplitude,
        segment_noise_stds=segment_noise_stds,
    )


def _evaluate_detector(
    *,
    prepared: pd.DataFrame,
    true_indices: tuple[int, ...],
    scenario: str,
    detector,
    noise_std: float,
    missing_rate: float,
    drop_rate: float,
    seed: int,
    method: str,
    parameter_name: str,
    parameter_value: float,
    window_size: int | None,
    anomaly: bool,
    tolerance: int = 0,
) -> dict[str, object]:
    started = time.perf_counter()
    detected = detector.detect(prepared)
    runtime_seconds = time.perf_counter() - started
    metrics = (
        evaluate_anomalies(
            true_indices=true_indices,
            predicted_indices=detected.indices,
        )
        if anomaly
        else evaluate_change_points(
            true_points=true_indices,
            predicted_points=detected.indices,
            tolerance=tolerance,
        )
    )
    return _metric_row(
        noise_std=noise_std,
        scenario=scenario,
        missing_value_rate=missing_rate,
        drop_timestamp_rate=drop_rate,
        seed=seed,
        method=method,
        parameter_name=parameter_name,
        parameter_value=parameter_value,
        window_size=window_size,
        runtime_seconds=runtime_seconds,
        metrics=metrics,
    )


def _anomaly_detectors(
    method: str,
    thresholds: tuple[float, ...],
    iqr_multipliers: tuple[float, ...],
    rolling_window_sizes: tuple[int, ...],
):
    if method == "mad":
        for threshold in thresholds:
            yield AnomalyDetector(threshold=threshold), "threshold", threshold, None
    elif method == "iqr":
        for multiplier in iqr_multipliers:
            yield IQRAnomalyDetector(multiplier=multiplier), "multiplier", multiplier, None
    else:
        for threshold, window_size in product(thresholds, rolling_window_sizes):
            yield (
                RollingMADAnomalyDetector(
                    threshold=threshold,
                    window_size=window_size,
                ),
                "threshold",
                threshold,
                window_size,
            )


def _selected_anomaly_detectors(selected_parameters: pd.DataFrame):
    for _, row in selected_parameters.iterrows():
        method = str(row["method"])
        parameter_value = float(row["parameter_value"])
        if method == "mad":
            detector = AnomalyDetector(threshold=parameter_value)
        elif method == "iqr":
            detector = IQRAnomalyDetector(multiplier=parameter_value)
        else:
            detector = RollingMADAnomalyDetector(
                threshold=parameter_value,
                window_size=int(row["window_size"]),
            )
        yield (
            method,
            detector,
            str(row["parameter_name"]),
            parameter_value,
            None if pd.isna(row["window_size"]) else int(row["window_size"]),
        )


def _change_point_detector(method: str, penalty: float, window_width: int):
    if method == "pelt":
        return ChangePointDetector(penalty=penalty)
    if method == "pelt_rbf":
        return RBFChangePointDetector(penalty=penalty)
    if method == "binseg":
        return BinarySegmentationChangePointDetector(penalty=penalty)
    return WindowChangePointDetector(penalty=penalty, width=window_width)


def _select_parameters(
    tuning_summary: pd.DataFrame,
    methods: tuple[str, ...],
) -> pd.DataFrame:
    """Select parameters using tuning metrics only.

    Metrics are first averaged across all tuning conditions for each method and
    parameter configuration. This prevents one unusually favorable scenario
    from determining the parameter used on every evaluation scenario.

    ``tuning_f1_std`` is the mean of the per-condition seed-level standard
    deviations already calculated in ``tuning_summary``. It describes typical
    variation between tuning seeds across conditions; it is reported for
    interpretation and is not used for parameter selection.

    Runtime is intentionally not a tie-breaker because a short timing
    measurement is sensitive to system load. It remains a reported metric.
    """

    candidates = tuning_summary[tuning_summary["method"].isin(methods)].copy()
    parameter_columns = [
        "method",
        "parameter_name",
        "parameter_value",
        "window_size",
    ]
    metric_columns = [
        "f1_mean",
        "f1_std",
        "precision_mean",
        "recall_mean",
        "runtime_seconds_mean",
    ]
    candidates = (
        candidates.groupby(parameter_columns, as_index=False, dropna=False)[
            metric_columns
        ]
        .mean()
    )
    candidates = candidates.sort_values(
        [
            "method",
            "f1_mean",
            "precision_mean",
            "parameter_value",
            "window_size",
        ],
        ascending=[True, False, False, True, True],
        na_position="last",
        ignore_index=True,
    )
    selected = candidates.drop_duplicates("method", keep="first").copy()
    return selected.rename(
        columns={
            "f1_mean": "tuning_f1_mean",
            "f1_std": "tuning_f1_std",
            "precision_mean": "tuning_precision_mean",
            "recall_mean": "tuning_recall_mean",
            "runtime_seconds_mean": "tuning_runtime_seconds_mean",
        }
    )


def _metric_row(
    *,
    noise_std: float,
    scenario: str,
    missing_value_rate: float,
    drop_timestamp_rate: float,
    seed: int,
    method: str,
    parameter_name: str,
    parameter_value: float,
    window_size: int | None,
    runtime_seconds: float,
    metrics,
) -> dict[str, object]:
    return {
        "noise_std": float(noise_std),
        "scenario": scenario,
        "missing_value_rate": float(missing_value_rate),
        "drop_timestamp_rate": float(drop_timestamp_rate),
        "seed": int(seed),
        "method": method,
        "parameter_name": parameter_name,
        "parameter_value": float(parameter_value),
        "window_size": window_size,
        "runtime_seconds": float(runtime_seconds),
        "true_positive": metrics.true_positive,
        "false_positive": metrics.false_positive,
        "false_negative": metrics.false_negative,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "mean_localization_error": metrics.mean_localization_error,
        "tolerance": metrics.tolerance,
    }


def _comparison_result(
    rows: list[dict[str, object]],
    anomaly: bool,
    *,
    bootstrap_resamples: int = 2_000,
    confidence_level: float = 0.95,
    bootstrap_random_state: int | None = 42,
    tuning_runs: pd.DataFrame | None = None,
    tuning_summary: pd.DataFrame | None = None,
    selected_parameters: pd.DataFrame | None = None,
) -> SyntheticBenchmarkResult:
    runs = pd.DataFrame(rows)
    summary = _comparison_summary(
        runs,
        anomaly=anomaly,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
    )
    overall_summary = _overall_comparison_summary(
        runs,
        anomaly=anomaly,
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
    )
    return SyntheticBenchmarkResult(
        runs=runs,
        summary=summary,
        overall_summary=overall_summary,
        tuning_runs=tuning_runs,
        tuning_summary=tuning_summary,
        selected_parameters=selected_parameters,
    )


def _comparison_summary(
    runs: pd.DataFrame,
    anomaly: bool,
    *,
    bootstrap_resamples: int = 2_000,
    confidence_level: float = 0.95,
    bootstrap_random_state: int | None = 42,
) -> pd.DataFrame:
    group_columns = [
        "scenario",
        "noise_std",
        "missing_value_rate",
        "drop_timestamp_rate",
        "method",
        "parameter_name",
        "parameter_value",
        "window_size",
    ]
    if not anomaly:
        group_columns.append("tolerance")
    metric_columns = [
        "precision",
        "recall",
        "f1",
        "mean_localization_error",
        "runtime_seconds",
    ]
    aggregations = {
        f"{metric}_mean": (metric, "mean") for metric in metric_columns
    }
    aggregations.update(
        {f"{metric}_std": (metric, "std") for metric in metric_columns}
    )
    summary = (
        runs.groupby(group_columns, as_index=False, dropna=False)
        .agg(**aggregations)
        .sort_values(group_columns, ignore_index=True)
    )
    intervals = _bootstrap_group_intervals(
        runs,
        group_columns=group_columns,
        confidence_label=_confidence_interval_label(confidence_level),
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        bootstrap_random_state=bootstrap_random_state,
    )
    return summary.merge(intervals, on=group_columns, how="left")


def _bootstrap_group_intervals(
    runs: pd.DataFrame,
    *,
    group_columns: list[str],
    confidence_label: str,
    bootstrap_resamples: int,
    confidence_level: float,
    bootstrap_random_state: int | None,
) -> pd.DataFrame:
    """Calculate quality intervals separately for every benchmark group."""

    rows: list[dict[str, object]] = []
    for group_key, group in runs.groupby(
        group_columns, dropna=False, sort=False
    ):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        row = dict(zip(group_columns, keys))
        seed_metrics = group.groupby("seed", as_index=False)[
            ["precision", "recall", "f1"]
        ].mean()
        row["seed_count"] = int(len(seed_metrics))
        for metric in ("precision", "recall", "f1"):
            lower, upper = bootstrap_mean_confidence_interval(
                seed_metrics[metric].tolist(),
                n_resamples=bootstrap_resamples,
                confidence_level=confidence_level,
                random_state=bootstrap_random_state,
            )
            row[f"{metric}_{confidence_label}_lower"] = lower
            row[f"{metric}_{confidence_label}_upper"] = upper
        rows.append(row)
    return pd.DataFrame(rows)


def _overall_comparison_summary(
    runs: pd.DataFrame,
    *,
    anomaly: bool,
    bootstrap_resamples: int,
    confidence_level: float,
    bootstrap_random_state: int | None,
) -> pd.DataFrame:
    """Summarize quality after averaging conditions within each seed."""

    group_columns = [
        "method",
        "parameter_name",
        "parameter_value",
        "window_size",
    ]
    if not anomaly:
        group_columns.append("tolerance")
    seed_group_columns = [*group_columns, "seed"]
    seed_metrics = (
        runs.groupby(seed_group_columns, as_index=False, dropna=False)[
            ["precision", "recall", "f1"]
        ]
        .mean()
    )
    confidence_label = _confidence_interval_label(confidence_level)

    rows: list[dict[str, object]] = []
    for group_key, group in seed_metrics.groupby(
        group_columns, dropna=False, sort=False
    ):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        row = dict(zip(group_columns, keys))
        row["seed_count"] = int(group["seed"].nunique())
        for metric in ("precision", "recall", "f1"):
            values = group[metric].tolist()
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std())
            lower, upper = bootstrap_mean_confidence_interval(
                values,
                n_resamples=bootstrap_resamples,
                confidence_level=confidence_level,
                random_state=bootstrap_random_state,
            )
            row[f"{metric}_{confidence_label}_lower"] = lower
            row[f"{metric}_{confidence_label}_upper"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns, ignore_index=True)


def _validate_bootstrap_options(
    bootstrap_resamples: int,
    confidence_level: float,
    bootstrap_random_state: int | None,
) -> None:
    """Validate options shared by both comparison tracks."""

    bootstrap_mean_confidence_interval(
        [0.0, 1.0],
        n_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        random_state=bootstrap_random_state,
    )


def _confidence_interval_label(confidence_level: float) -> str:
    """Return a stable column label such as ``ci95`` or ``ci90``."""

    percentage = confidence_level * 100
    formatted = f"{percentage:g}".replace(".", "_")
    return f"ci{formatted}"


def _validate_methods(methods: tuple[str, ...], available: set[str]) -> None:
    if not methods or not set(methods).issubset(available):
        raise ValueError(
            f"methods must contain only values from {sorted(available)}"
        )


def _validate_positive_values(values: tuple[float, ...], name: str) -> None:
    if any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
        for value in values
    ):
        raise ValueError(f"{name} must contain positive numbers")


def _validate_rolling_windows(values: tuple[int, ...]) -> None:
    if any(
        isinstance(value, bool) or value < 3 or value % 2 == 0
        for value in values
    ):
        raise ValueError("rolling_window_sizes must contain odd integers at least 3")
