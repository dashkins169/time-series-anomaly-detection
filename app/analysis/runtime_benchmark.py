"""Runtime benchmark for change-point detectors."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
from scipy.stats import linregress
from scipy.stats import t as student_t

from .baselines import (
    BinarySegmentationChangePointDetector,
    RBFChangePointDetector,
    WindowChangePointDetector,
)
from .change_point_detector import ChangePointDetector
from .confidence_intervals import bootstrap_mean_confidence_interval
from .real_data import DEFAULT_DESTINATION
from .real_data_adapters import load_nab_dataset, load_tcpd_dataset
from .real_experiments import (
    RealBenchmarkConfig,
    iter_nab_detectors,
    iter_tcpd_detectors,
    pilot_real_benchmark_config,
    prepare_external_data,
)
from .preprocessing import TimeSeriesPreprocessor
from .synthetic_data import SyntheticSeriesConfig, SyntheticSeriesGenerator

SUPPORTED_RUNTIME_METHODS = ("pelt", "pelt_rbf", "binseg", "window")


@dataclass(frozen=True)
class RuntimeBenchmarkConfig:
    """Configuration for measuring detector runtime as series length grows."""

    series_lengths: tuple[int, ...] = (100, 300, 600, 1200, 2400)
    seeds: tuple[int, ...] = (1, 2, 3)
    repetitions: int = 3
    methods: tuple[str, ...] = SUPPORTED_RUNTIME_METHODS
    noise_std: float = 1.0
    penalty: float = 2.0
    window_width: int = 20
    min_size: int = 2

    def __post_init__(self) -> None:
        """Validate runtime benchmark parameters."""

        if not isinstance(self.min_size, Integral) or isinstance(self.min_size, bool):
            raise ValueError("min_size must be an integer")
        if self.min_size < 2:
            raise ValueError("min_size must be at least 2")
        if not self.series_lengths:
            raise ValueError("series_lengths must not be empty")
        if any(
            isinstance(length, bool)
            or not isinstance(length, Integral)
            or length < 2 * self.min_size
            for length in self.series_lengths
        ):
            raise ValueError(
                "series_lengths must contain integers at least twice min_size"
            )
        if len(set(self.series_lengths)) != len(self.series_lengths):
            raise ValueError("series_lengths must be unique")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in self.seeds):
            raise ValueError("seeds must contain integers")
        if isinstance(self.repetitions, bool) or not isinstance(
            self.repetitions, Integral
        ) or self.repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("methods must be non-empty and unique")
        if not set(self.methods).issubset(SUPPORTED_RUNTIME_METHODS):
            raise ValueError(
                "methods must contain only values from "
                + str(SUPPORTED_RUNTIME_METHODS)
            )
        if not isinstance(self.window_width, Integral) or isinstance(
            self.window_width, bool
        ) or self.window_width < 2 * self.min_size:
            raise ValueError("window_width must be at least twice min_size")
        if not isinstance(self.penalty, Real) or isinstance(self.penalty, bool):
            raise ValueError("penalty must be a finite positive number")
        if not math.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("penalty must be a finite positive number")
        if not isinstance(self.noise_std, Real) or isinstance(self.noise_std, bool):
            raise ValueError("noise_std must be a finite non-negative number")
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be a finite non-negative number")


@dataclass(frozen=True)
class RuntimeBenchmarkResult:
    """Raw runtime measurements and their aggregate summary."""

    runs: pd.DataFrame
    summary: pd.DataFrame


@dataclass(frozen=True)
class RuntimeScalingResult:
    """Runtime measurements, summaries and empirical scaling estimates."""

    runs: pd.DataFrame
    summary: pd.DataFrame
    scaling: pd.DataFrame


@dataclass(frozen=True)
class RealRuntimeBenchmarkResult:
    """Raw and aggregated runtime measurements on external series."""

    runs: pd.DataFrame
    summary: pd.DataFrame


def run_runtime_benchmark(
    config: RuntimeBenchmarkConfig | None = None,
) -> RuntimeBenchmarkResult:
    """Measure detector-only runtime on equal preprocessed synthetic inputs.

    Data generation and preprocessing happen before the timer starts. Each
    method receives the same prepared data for a given length and seed.
    """

    selected_config = config or RuntimeBenchmarkConfig()
    rows: list[dict[str, object]] = []

    for series_length in selected_config.series_lengths:
        for seed in selected_config.seeds:
            prepared = _prepare_series(
                series_length=series_length,
                seed=seed,
                noise_std=selected_config.noise_std,
            )
            for method in selected_config.methods:
                detector = _build_detector(method, selected_config)
                for repetition in range(selected_config.repetitions):
                    started = time.perf_counter()
                    detector.detect(prepared)
                    runtime_seconds = time.perf_counter() - started
                    rows.append(
                        {
                            "series_length": int(series_length),
                            "method": method,
                            "seed": int(seed),
                            "repetition": repetition,
                            "runtime_seconds": float(runtime_seconds),
                        }
                    )

    runs = pd.DataFrame(rows)
    summary = _summarize_runtime(runs)
    return RuntimeBenchmarkResult(runs=runs, summary=summary)


def run_runtime_scaling_benchmark(
    config: RuntimeBenchmarkConfig | None = None,
) -> RuntimeScalingResult:
    """Run the synthetic runtime benchmark and estimate scaling by method."""

    benchmark = run_runtime_benchmark(config)
    scaling = estimate_runtime_scaling(benchmark.summary)
    return RuntimeScalingResult(
        runs=benchmark.runs,
        summary=benchmark.summary,
        scaling=scaling,
    )


def estimate_runtime_scaling(summary: pd.DataFrame) -> pd.DataFrame:
    """Estimate empirical log-log runtime growth for every detector method.

    For each method, the model is ``log(median_runtime) = a + b * log(n)``.
    The returned slope ``b`` describes the observed growth on the supplied
    lengths; it is not a formal proof of asymptotic complexity.
    """

    required_columns = {
        "series_length",
        "method",
        "runtime_seconds_median",
    }
    if not required_columns.issubset(summary.columns):
        missing = sorted(required_columns - set(summary.columns))
        raise ValueError(f"summary is missing columns: {missing}")
    if summary.empty:
        raise ValueError("summary must not be empty")

    rows: list[dict[str, object]] = []
    for method, group in summary.groupby("method", sort=True):
        lengths = group["series_length"].to_numpy(dtype=float)
        medians = group["runtime_seconds_median"].to_numpy(dtype=float)
        if len(lengths) < 2:
            raise ValueError("each method must have at least two series lengths")
        if (lengths <= 0).any() or (medians <= 0).any():
            raise ValueError("series lengths and runtime medians must be positive")
        regression = linregress(
            [math.log(length) for length in lengths],
            [math.log(runtime) for runtime in medians],
        )
        rows.append(
            {
                "method": method,
                "lengths": len(lengths),
                "min_series_length": int(lengths.min()),
                "max_series_length": int(lengths.max()),
                "log_log_slope": float(regression.slope),
                "log_log_intercept": float(regression.intercept),
                "r_squared": float(regression.rvalue**2),
            }
        )
    return pd.DataFrame(rows).sort_values("method", ignore_index=True)


def save_runtime_scaling_benchmark(
    result: RuntimeScalingResult,
    output_directory: Path,
) -> dict[str, Path]:
    """Save raw runtime, runtime summary and scaling tables as CSV files."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "runtime_scaling_runs": result.runs,
        "runtime_scaling_summary": result.summary,
        "runtime_scaling_estimates": result.scaling,
    }
    paths: dict[str, Path] = {}
    for name, table in tables.items():
        path = output_directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g")
        paths[name] = path
    return paths


def run_real_runtime_benchmark(
    destination: Path = DEFAULT_DESTINATION,
    config: RealBenchmarkConfig | None = None,
    *,
    repetitions: int = 15,
) -> RealRuntimeBenchmarkResult:
    """Measure detector-only runtime repeatedly on selected real series.

    The same prepared series is used for every repetition. Loading, label
    conversion and preprocessing are outside the timer. One warm-up call is
    made for each detector before recording measurements, reducing the impact
    of one-time initialization on the reported runtime.
    """

    _validate_repetitions(repetitions)
    selected = config or pilot_real_benchmark_config()
    destination = Path(destination)
    preprocessor = TimeSeriesPreprocessor()
    rows: list[dict[str, object]] = []

    for series_name in selected.nab_series:
        data_path = destination / "nab" / "realKnownCause" / f"{series_name}.csv"
        labels_path = destination / "nab" / "labels" / "combined_windows.json"
        dataset = load_nab_dataset(data_path, labels_path)
        prepared = prepare_external_data(preprocessor, dataset.data)
        for method, detector, parameter_value, window_size in iter_nab_detectors(selected):
            detector.detect(prepared)
            _record_real_runtime_runs(
                rows=rows,
                dataset_type="nab",
                dataset_name=dataset.name,
                method=method,
                parameter_value=parameter_value,
                window_size=window_size,
                n_observations=len(prepared),
                detector=detector,
                data=prepared,
                repetitions=repetitions,
            )

    for series_name in selected.tcpd_series:
        data_path = destination / "tcpd" / "datasets" / series_name / f"{series_name}.json"
        annotations_path = destination / "tcpd" / "annotations.json"
        dataset = load_tcpd_dataset(data_path, annotations_path)
        prepared = prepare_external_data(
            preprocessor,
            dataset.data,
            preserve_positions=True,
        )
        for method, detector, parameter_value, window_size in iter_tcpd_detectors(selected):
            detector.detect(prepared)
            _record_real_runtime_runs(
                rows=rows,
                dataset_type="tcpd",
                dataset_name=dataset.name,
                method=method,
                parameter_value=parameter_value,
                window_size=window_size,
                n_observations=len(prepared),
                detector=detector,
                data=prepared,
                repetitions=repetitions,
            )

    runs = pd.DataFrame(rows)
    summary = _summarize_runtime_groups(
        runs,
        [
            "dataset_type",
            "dataset",
            "method",
            "parameter_value",
            "window_size",
            "n_observations",
        ],
    )
    return RealRuntimeBenchmarkResult(runs=runs, summary=summary)


def save_real_runtime_benchmark(
    result: RealRuntimeBenchmarkResult,
    output_directory: Path,
) -> dict[str, Path]:
    """Save raw and aggregated real-data runtime tables as CSV files."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "real_runtime_runs": result.runs,
        "real_runtime_summary": result.summary,
    }
    paths: dict[str, Path] = {}
    for name, table in tables.items():
        path = output_directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g")
        paths[name] = path
    return paths


def _record_real_runtime_runs(
    *,
    rows: list[dict[str, object]],
    dataset_type: str,
    dataset_name: str,
    method: str,
    parameter_value: float,
    window_size: int | None,
    n_observations: int,
    detector: object,
    data: pd.DataFrame,
    repetitions: int,
) -> None:
    for repetition in range(repetitions):
        started = time.perf_counter()
        detector.detect(data)
        runtime_seconds = time.perf_counter() - started
        rows.append(
            {
                "dataset_type": dataset_type,
                "dataset": dataset_name,
                "method": method,
                "parameter_value": parameter_value,
                "window_size": window_size,
                "n_observations": n_observations,
                "repetition": repetition,
                "runtime_seconds": float(runtime_seconds),
            }
        )


def _prepare_series(
    *,
    series_length: int,
    seed: int,
    noise_std: float,
) -> pd.DataFrame:
    generated = SyntheticSeriesGenerator(
        SyntheticSeriesConfig(
            segment_lengths=(series_length,),
            segment_means=(10.0,),
            noise_std=noise_std,
            seed=seed,
        )
    ).generate()
    return TimeSeriesPreprocessor().preprocess(generated.data).data


def _build_detector(method: str, config: RuntimeBenchmarkConfig):
    if method == "pelt":
        return ChangePointDetector(
            penalty=config.penalty,
            min_size=config.min_size,
        )
    if method == "pelt_rbf":
        return RBFChangePointDetector(
            penalty=config.penalty,
            min_size=config.min_size,
        )
    if method == "binseg":
        return BinarySegmentationChangePointDetector(
            penalty=config.penalty,
            min_size=config.min_size,
        )
    return WindowChangePointDetector(
        penalty=config.penalty,
        width=config.window_width,
        min_size=config.min_size,
    )


def _summarize_runtime(runs: pd.DataFrame) -> pd.DataFrame:
    return _summarize_runtime_groups(runs, ["series_length", "method"])


def _summarize_runtime_groups(
    runs: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    summary = (
        runs.groupby(group_columns, as_index=False, dropna=False)
        .agg(
            runtime_seconds_mean=("runtime_seconds", "mean"),
            runtime_seconds_median=("runtime_seconds", "median"),
            runtime_seconds_std=("runtime_seconds", "std"),
            runtime_seconds_min=("runtime_seconds", "min"),
            runtime_seconds_max=("runtime_seconds", "max"),
            measurements=("runtime_seconds", "size"),
        )
        .sort_values(group_columns, ignore_index=True)
    )
    confidence_intervals = summary.apply(_runtime_confidence_interval, axis=1)
    summary["runtime_seconds_ci95_lower"] = confidence_intervals.map(
        lambda interval: interval[0]
    )
    summary["runtime_seconds_ci95_upper"] = confidence_intervals.map(
        lambda interval: interval[1]
    )
    bootstrap_intervals = summary.apply(
        lambda row: _runtime_bootstrap_confidence_interval(
            runs,
            group_columns,
            row,
        ),
        axis=1,
    )
    summary["runtime_seconds_bootstrap_ci95_lower"] = bootstrap_intervals.map(
        lambda interval: interval[0]
    )
    summary["runtime_seconds_bootstrap_ci95_upper"] = bootstrap_intervals.map(
        lambda interval: interval[1]
    )
    return summary


def _runtime_confidence_interval(row: pd.Series) -> tuple[float, float]:
    """Return a two-sided 95% Student t confidence interval for one group."""

    measurements = int(row["measurements"])
    if measurements < 2:
        return float("nan"), float("nan")
    standard_error = row["runtime_seconds_std"] / math.sqrt(measurements)
    critical_value = float(student_t.ppf(0.975, measurements - 1))
    margin = critical_value * standard_error
    mean = float(row["runtime_seconds_mean"])
    return mean - margin, mean + margin


def _runtime_bootstrap_confidence_interval(
    runs: pd.DataFrame,
    group_columns: list[str],
    row: pd.Series,
) -> tuple[float, float]:
    mask = pd.Series(True, index=runs.index)
    for column in group_columns:
        value = row[column]
        if pd.isna(value):
            mask &= runs[column].isna()
        else:
            mask &= runs[column].eq(value)
    values = runs.loc[mask, "runtime_seconds"].tolist()
    if len(values) < 2:
        return float("nan"), float("nan")
    return bootstrap_mean_confidence_interval(values)


def _validate_repetitions(repetitions: int) -> None:
    if isinstance(repetitions, bool) or not isinstance(repetitions, Integral) or repetitions < 2:
        raise ValueError("repetitions must be an integer of at least 2")
