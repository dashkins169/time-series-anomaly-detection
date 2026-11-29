"""Reproduce the stage 4V sensitivity and full-fast-service experiments."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.anomaly_detector import AnomalyDetector  # noqa: E402
from app.analysis.baselines import (  # noqa: E402
    IQRAnomalyDetector,
    RollingMADAnomalyDetector,
)
from app.analysis.metrics import evaluate_anomalies  # noqa: E402
from app.analysis.service import AnalysisService  # noqa: E402


CONFIGURATION_ID = "stage4v_v1"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data/results/stage4v_v1"

SENSITIVITY_SEEDS = tuple(range(4101, 4121))
SENSITIVITY_LENGTH = 300
SENSITIVITY_NOISE_STD = 1.0
SENSITIVITY_SCENARIOS = (
    "isolated_3sigma",
    "isolated_5sigma",
    "isolated_8sigma",
    "stationary",
    "close_5sigma",
    "trend",
    "seasonality",
)
ANOMALY_METHODS = ("mad", "iqr", "rolling_mad")

RUNTIME_LENGTHS = (300, 600, 1200, 2400)
RUNTIME_SCENARIOS = (
    "stationary",
    "one_shift",
    "multiple_shifts",
    "trend",
)
RUNTIME_WARMUPS = 1
RUNTIME_REPETITIONS = 10

EXPECTED_SENSITIVITY_RUNS = (
    len(SENSITIVITY_SEEDS) * len(SENSITIVITY_SCENARIOS) * len(ANOMALY_METHODS)
)
EXPECTED_SENSITIVITY_SUMMARY = len(SENSITIVITY_SCENARIOS) * len(ANOMALY_METHODS)
EXPECTED_RUNTIME_RUNS = (
    len(RUNTIME_LENGTHS) * len(RUNTIME_SCENARIOS) * RUNTIME_REPETITIONS
)
EXPECTED_RUNTIME_SUMMARY = len(RUNTIME_LENGTHS) * len(RUNTIME_SCENARIOS)


@dataclass(frozen=True)
class Stage4VResult:
    """Machine-readable tables and metadata produced by the experiment."""

    anomaly_sensitivity_runs: pd.DataFrame
    anomaly_sensitivity_summary: pd.DataFrame
    fast_service_runtime_runs: pd.DataFrame
    fast_service_runtime_summary: pd.DataFrame
    manifest: dict[str, object]


def build_anomaly_detectors() -> dict[str, object]:
    """Build the frozen detector configurations used in stage 4V."""

    return {
        "mad": AnomalyDetector(threshold=3.5),
        "iqr": IQRAnomalyDetector(multiplier=1.5),
        "rolling_mad": RollingMADAnomalyDetector(
            threshold=5.0,
            window_size=7,
        ),
    }


def generate_sensitivity_series(
    seed: int,
    scenario: str,
) -> tuple[pd.DataFrame, tuple[int, ...]]:
    """Generate one deterministic sensitivity-analysis input series."""

    if scenario not in SENSITIVITY_SCENARIOS:
        raise ValueError(f"Unsupported sensitivity scenario: {scenario}")

    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, SENSITIVITY_NOISE_STD, SENSITIVITY_LENGTH)
    true_indices: tuple[int, ...] = ()

    if scenario.startswith("isolated_"):
        amplitude = float(scenario.removeprefix("isolated_").removesuffix("sigma"))
        positions = (
            int(rng.integers(20, 80)),
            int(rng.integers(110, 180)),
            int(rng.integers(210, 280)),
        )
        signs = rng.choice((-1.0, 1.0), size=len(positions))
        values[list(positions)] += amplitude * signs
        true_indices = positions
    elif scenario == "close_5sigma":
        start = int(rng.integers(30, 260))
        positions = (start, start + 2, start + 4)
        sign = float(rng.choice((-1.0, 1.0)))
        values[list(positions)] += 5.0 * sign
        true_indices = positions
    elif scenario == "trend":
        values += np.linspace(-3.0, 3.0, SENSITIVITY_LENGTH)
    elif scenario == "seasonality":
        positions = np.arange(SENSITIVITY_LENGTH)
        values += 3.0 * np.sin(2.0 * np.pi * positions / 30.0)

    return (
        pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2024-01-01",
                    periods=SENSITIVITY_LENGTH,
                    freq="h",
                ),
                "value": values,
            }
        ),
        true_indices,
    )


def run_sensitivity_analysis(
    *,
    seeds: Sequence[int] = SENSITIVITY_SEEDS,
    scenarios: Sequence[str] = SENSITIVITY_SCENARIOS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the deterministic anomaly sensitivity experiment."""

    detectors = build_anomaly_detectors()
    rows: list[dict[str, object]] = []

    for scenario in scenarios:
        for seed in seeds:
            data, true_indices = generate_sensitivity_series(seed, scenario)
            for method, detector in detectors.items():
                result = detector.detect(data)
                metrics = evaluate_anomalies(true_indices, result.indices)
                rows.append(
                    {
                        "configuration_id": CONFIGURATION_ID,
                        "scenario": scenario,
                        "seed": int(seed),
                        "series_length": len(data),
                        "method": method,
                        "parameter_name": (
                            "multiplier" if method == "iqr" else "threshold"
                        ),
                        "parameter_value": float(result.threshold),
                        "window_size": 7 if method == "rolling_mad" else None,
                        "true_indices": json.dumps(list(true_indices)),
                        "predicted_indices": json.dumps(list(result.indices)),
                        "true_anomalies": len(true_indices),
                        "predicted_anomalies": len(result.indices),
                        "true_positive": metrics.true_positive,
                        "false_positive": metrics.false_positive,
                        "false_negative": metrics.false_negative,
                        "precision": metrics.precision,
                        "recall": metrics.recall,
                        "f1": metrics.f1,
                    }
                )

    runs = pd.DataFrame(rows)
    return runs, summarize_sensitivity_runs(runs)


def summarize_sensitivity_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize sensitivity runs using separate pooled and macro metrics."""

    rows: list[dict[str, object]] = []
    for (scenario, method), group in runs.groupby(
        ["scenario", "method"], sort=False
    ):
        true_positive = int(group["true_positive"].sum())
        false_positive = int(group["false_positive"].sum())
        false_negative = int(group["false_negative"].sum())
        pooled = _metrics_from_counts(
            true_positive,
            false_positive,
            false_negative,
        )
        rows.append(
            {
                "configuration_id": CONFIGURATION_ID,
                "scenario": scenario,
                "method": method,
                "runs": len(group),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "pooled_precision": pooled[0],
                "pooled_recall": pooled[1],
                "pooled_f1": pooled[2],
                "macro_precision": float(group["precision"].mean()),
                "macro_recall": float(group["recall"].mean()),
                "macro_f1": float(group["f1"].mean()),
                "mean_false_positives": float(group["false_positive"].mean()),
                "runs_without_false_positives": int(
                    group["false_positive"].eq(0).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _metrics_from_counts(
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> tuple[float, float, float]:
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 1.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 1.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, f1


def generate_runtime_records(
    scenario: str,
    series_length: int,
) -> tuple[list[dict[str, object]], int]:
    """Generate one deterministic full-service runtime input."""

    if scenario not in RUNTIME_SCENARIOS:
        raise ValueError(f"Unsupported runtime scenario: {scenario}")
    scenario_index = RUNTIME_SCENARIOS.index(scenario)
    seed = 5200 + scenario_index * 100 + series_length
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.0, series_length)

    if scenario == "one_shift":
        values[series_length // 2 :] += 3.0
    elif scenario == "multiple_shifts":
        first = series_length // 4
        second = series_length // 2
        third = 3 * series_length // 4
        values[first:second] += 3.0
        values[second:third] -= 2.0
        values[third:] += 4.0
    elif scenario == "trend":
        values += np.linspace(-3.0, 3.0, series_length)

    timestamps = pd.date_range("2024-01-01", periods=series_length, freq="h")
    records = [
        {"timestamp": timestamp.isoformat(), "value": float(value)}
        for timestamp, value in zip(timestamps, values, strict=True)
    ]
    return records, seed


def run_fast_service_runtime(
    *,
    series_lengths: Sequence[int] = RUNTIME_LENGTHS,
    scenarios: Sequence[str] = RUNTIME_SCENARIOS,
    warmups: int = RUNTIME_WARMUPS,
    repetitions: int = RUNTIME_REPETITIONS,
    service_factory: Callable[[], AnalysisService] = lambda: AnalysisService(
        profile="fast"
    ),
    timer: Callable[[], float] = time.perf_counter,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure the actual fast AnalysisService path with prepared records."""

    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for series_length in series_lengths:
            records, seed = generate_runtime_records(scenario, series_length)
            service = service_factory()
            for _ in range(warmups):
                service.analyze(records, include_data=True)

            for repetition in range(1, repetitions + 1):
                started = timer()
                payload = service.analyze(records, include_data=True)
                elapsed_seconds = timer() - started
                rows.append(
                    {
                        "configuration_id": CONFIGURATION_ID,
                        "scenario": scenario,
                        "series_length": int(series_length),
                        "seed": seed,
                        "repetition": repetition,
                        "runtime_seconds": elapsed_seconds,
                        "runtime_milliseconds": elapsed_seconds * 1000.0,
                        "anomaly_count": len(payload["anomalies"]["items"]),
                        "change_point_count": len(
                            payload["change_points"]["items"]
                        ),
                        "include_data": True,
                    }
                )

    runs = pd.DataFrame(rows)
    return runs, summarize_runtime_runs(runs)


def summarize_runtime_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Return median, p95 and maximum full-service runtime per condition."""

    rows: list[dict[str, object]] = []
    for (scenario, series_length), group in runs.groupby(
        ["scenario", "series_length"], sort=False
    ):
        runtime = group["runtime_milliseconds"]
        rows.append(
            {
                "configuration_id": CONFIGURATION_ID,
                "scenario": scenario,
                "series_length": int(series_length),
                "seed": int(group["seed"].iloc[0]),
                "measurements": len(group),
                "runtime_milliseconds_median": float(runtime.median()),
                "runtime_milliseconds_p95": float(runtime.quantile(0.95)),
                "runtime_milliseconds_max": float(runtime.max()),
                "anomaly_count": int(group["anomaly_count"].iloc[0]),
                "change_point_count": int(group["change_point_count"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def build_manifest(result_tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Build a self-contained description of the frozen experiment protocol."""

    return {
        "configuration_id": CONFIGURATION_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": (
            "Reproducible stage 4V anomaly sensitivity and full fast-service "
            "runtime measurements"
        ),
        "sensitivity": {
            "seeds": list(SENSITIVITY_SEEDS),
            "series_length": SENSITIVITY_LENGTH,
            "noise": "independent N(0, 1) observations",
            "detectors": {
                "mad": {"threshold": 3.5},
                "iqr": {"multiplier": 1.5},
                "rolling_mad": {"threshold": 5.0, "window_size": 7},
            },
            "scenarios": {
                "isolated_3sigma": (
                    "three additive anomalies of amplitude 3 with independently "
                    "sampled signs; one position from each half-open interval "
                    "[20,80), [110,180), [210,280)"
                ),
                "isolated_5sigma": "same generation with amplitude 5",
                "isolated_8sigma": "same generation with amplitude 8",
                "stationary": "noise only; no true anomalies",
                "close_5sigma": (
                    "start sampled from [30,260); anomalies at start, start+2, "
                    "start+4 with one shared sampled sign and amplitude 5"
                ),
                "trend": "noise plus a linear trend from -3 to 3; no true anomalies",
                "seasonality": (
                    "noise plus 3*sin(2*pi*t/30); no true anomalies"
                ),
            },
            "metric": (
                "app.analysis.metrics.evaluate_anomalies: exact one-to-one "
                "index matching (tolerance 0)"
            ),
            "aggregation": {
                "pooled": "sum TP/FP/FN first, then compute precision/recall/F1",
                "macro": "arithmetic mean of per-seed precision/recall/F1",
                "empty_truth": (
                    "project convention: precision/recall/F1 are 1 when truth "
                    "and predictions are both empty; recall is 1 and F1 is 0 "
                    "when truth is empty but predictions are present"
                ),
            },
            "determinism": (
                "Quality metrics are deterministic for fixed code, dependency "
                "versions and seeds"
            ),
        },
        "runtime": {
            "call": "AnalysisService(profile='fast').analyze(records, include_data=True)",
            "series_lengths": list(RUNTIME_LENGTHS),
            "scenarios": list(RUNTIME_SCENARIOS),
            "seed_policy": "5200 + scenario_index*100 + series_length",
            "scenario_generation": {
                "stationary": "N(0,1) noise",
                "one_shift": "N(0,1) noise; add 3 after n//2",
                "multiple_shifts": (
                    "N(0,1) noise with quarter levels 0, +3, -2, +4"
                ),
                "trend": "N(0,1) noise plus a linear trend from -3 to 3",
            },
            "warmups": RUNTIME_WARMUPS,
            "repetitions": RUNTIME_REPETITIONS,
            "timer": "time.perf_counter",
            "timed_scope": (
                "records-to-DataFrame conversion, preprocessing, default fast "
                "MAD and PELT detection, and Python response construction"
            ),
            "excluded_scope": (
                "record generation, JSON text encoding, Flask, HTTP, network, "
                "database access and concurrent load"
            ),
            "interpretation": (
                "Machine-dependent empirical measurements, not an SLA"
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "dependencies": {
                package: _package_version(package)
                for package in ("numpy", "pandas", "scipy", "ruptures")
            },
            "operating_system": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "platform": platform.platform(),
            "processor": platform.processor() or None,
        },
        "artifacts": {
            name: {"file": f"{name}.csv", "rows": len(table)}
            for name, table in result_tables.items()
        },
    }


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"


def run_stage4v() -> Stage4VResult:
    """Run both frozen stage 4V experiments in memory."""

    sensitivity_runs, sensitivity_summary = run_sensitivity_analysis()
    runtime_runs, runtime_summary = run_fast_service_runtime()
    tables = {
        "anomaly_sensitivity_runs": sensitivity_runs,
        "anomaly_sensitivity_summary": sensitivity_summary,
        "fast_service_runtime_runs": runtime_runs,
        "fast_service_runtime_summary": runtime_summary,
    }
    return Stage4VResult(
        anomaly_sensitivity_runs=sensitivity_runs,
        anomaly_sensitivity_summary=sensitivity_summary,
        fast_service_runtime_runs=runtime_runs,
        fast_service_runtime_summary=runtime_summary,
        manifest=build_manifest(tables),
    )


def save_stage4v_result(
    result: Stage4VResult,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Path]:
    """Save a new result set, refusing any existing target directory."""

    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing stage 4V results: {output_directory}"
        )
    output_directory.mkdir(parents=True)

    paths = {
        "anomaly_sensitivity_runs": output_directory
        / "anomaly_sensitivity_runs.csv",
        "anomaly_sensitivity_summary": output_directory
        / "anomaly_sensitivity_summary.csv",
        "fast_service_runtime_runs": output_directory
        / "fast_service_runtime_runs.csv",
        "fast_service_runtime_summary": output_directory
        / "fast_service_runtime_summary.csv",
        "manifest": output_directory / "manifest.json",
    }
    result.anomaly_sensitivity_runs.to_csv(
        paths["anomaly_sensitivity_runs"], index=False
    )
    result.anomaly_sensitivity_summary.to_csv(
        paths["anomaly_sensitivity_summary"], index=False
    )
    result.fast_service_runtime_runs.to_csv(
        paths["fast_service_runtime_runs"], index=False
    )
    result.fast_service_runtime_summary.to_csv(
        paths["fast_service_runtime_summary"], index=False
    )
    paths["manifest"].write_text(
        json.dumps(result.manifest, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run and save the frozen stage 4V anomaly sensitivity and full "
            "fast-service runtime experiments. Existing results are never "
            "overwritten."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="new output directory (must not already exist)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing stage 4V results: {args.output_dir}"
        )
    result = run_stage4v()
    paths = save_stage4v_result(result, args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
