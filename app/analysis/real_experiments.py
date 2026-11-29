"""Reproducible detector runs on the downloaded external datasets."""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import time
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Mapping, Sequence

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
from .real_data import (
    DEFAULT_DESTINATION,
    NAB_SERIES,
    PROJECT_ROOT,
    TCPD_SERIES,
)
from .real_data_adapters import load_nab_dataset, load_tcpd_dataset
from .real_metrics import (
    evaluate_nab_metrics,
    evaluate_nab_scores,
    evaluate_tcpd_metrics,
    nab_timestamp_windows_to_indices,
)
from .preprocessing import TimeSeriesPreprocessor


LEGACY_REAL_RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"
SYNTHETIC_SELECTED_RESULTS_DIRECTORY = (
    LEGACY_REAL_RESULTS_DIRECTORY / "real_synthetic_selected"
)
SYNTHETIC_ANOMALY_PARAMETER_SOURCE = (
    "data/results/synthetic_anomaly_selected_parameters.csv"
)
SYNTHETIC_CHANGE_POINT_PARAMETER_SOURCE = (
    "data/results/synthetic_change_point_selected_parameters.csv"
)
_MANIFEST_DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "ruptures",
    "matplotlib",
    "Flask",
    "pytest",
    "jupyter",
    "ipykernel",
)


@dataclass(frozen=True)
class RealBenchmarkConfig:
    """Frozen detector settings and selected external series."""

    nab_series: tuple[str, ...] = ("ambient_temperature_system_failure",)
    tcpd_series: tuple[str, ...] = ("bank", "brent_spot")
    mad_threshold: float = 3.5
    iqr_multiplier: float = 1.5
    rolling_threshold: float = 3.5
    rolling_window_size: int = 7
    change_point_penalty: float = 5.0
    window_width: int = 20
    change_point_tolerance: int = 5
    pelt_penalty: float | None = None
    pelt_rbf_penalty: float | None = None
    binseg_penalty: float | None = None
    window_penalty: float | None = None
    configuration_id: str = "real_original_fixed_v1"
    parameter_source: str = "frozen_real_benchmark_defaults"

    def __post_init__(self) -> None:
        if not self.nab_series and not self.tcpd_series:
            raise ValueError("at least one NAB or TCPD series is required")
        _validate_series_names(self.nab_series, "nab_series")
        _validate_series_names(self.tcpd_series, "tcpd_series")
        _validate_positive(self.mad_threshold, "mad_threshold")
        _validate_positive(self.iqr_multiplier, "iqr_multiplier")
        _validate_positive(self.rolling_threshold, "rolling_threshold")
        _validate_positive(self.change_point_penalty, "change_point_penalty")
        for value, name in (
            (self.pelt_penalty, "pelt_penalty"),
            (self.pelt_rbf_penalty, "pelt_rbf_penalty"),
            (self.binseg_penalty, "binseg_penalty"),
            (self.window_penalty, "window_penalty"),
        ):
            if value is not None:
                _validate_positive(value, name)
        if (
            isinstance(self.rolling_window_size, bool)
            or self.rolling_window_size < 3
            or self.rolling_window_size % 2 == 0
        ):
            raise ValueError("rolling_window_size must be odd and at least 3")
        if isinstance(self.window_width, bool) or self.window_width < 4:
            raise ValueError("window_width must be at least 4")
        if (
            isinstance(self.change_point_tolerance, bool)
            or not isinstance(self.change_point_tolerance, Integral)
            or self.change_point_tolerance < 0
        ):
            raise ValueError("change_point_tolerance must be non-negative")
        _validate_metadata_text(self.configuration_id, "configuration_id")
        _validate_metadata_text(self.parameter_source, "parameter_source")

    def penalty_for(self, method: str) -> float:
        """Return a method-specific penalty or the legacy shared fallback."""

        overrides = {
            "pelt": self.pelt_penalty,
            "pelt_rbf": self.pelt_rbf_penalty,
            "binseg": self.binseg_penalty,
            "window": self.window_penalty,
        }
        if method not in overrides:
            raise ValueError(f"unknown change-point method: {method}")
        return overrides[method] or self.change_point_penalty


@dataclass(frozen=True)
class RealBenchmarkResult:
    """Flat tables produced by one reproducible real-data run."""

    nab_runs: pd.DataFrame
    nab_summary: pd.DataFrame
    tcpd_runs: pd.DataFrame
    tcpd_annotator_runs: pd.DataFrame
    config: RealBenchmarkConfig | None = None


def save_real_benchmark(
    result: RealBenchmarkResult,
    output_directory: Path,
) -> dict[str, Path]:
    """Save all benchmark tables as reproducible CSV files.

    The returned mapping makes the generated artifacts explicit for callers
    such as a notebook, a report builder, or the web application's analytics
    layer.  DataFrame indices are not persisted because row identity is
    represented by the named columns in each table.
    """

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "nab_runs": result.nab_runs,
        "nab_summary": result.nab_summary,
        "tcpd_runs": result.tcpd_runs,
        "tcpd_annotator_runs": result.tcpd_annotator_runs,
    }
    paths: dict[str, Path] = {}
    for name, table in tables.items():
        path = output_directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g")
        paths[name] = path
    return paths


def save_reproducible_real_benchmark(
    result: RealBenchmarkResult,
    output_directory: Path = SYNTHETIC_SELECTED_RESULTS_DIRECTORY,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Save versioned real-data results without overwriting legacy CSV files."""

    if result.config is None:
        raise ValueError("result.config is required for reproducible export")
    output_directory = Path(output_directory)
    if output_directory.resolve() == LEGACY_REAL_RESULTS_DIRECTORY.resolve():
        raise ValueError("versioned real benchmark cannot use the legacy results directory")

    paths = {
        "nab_runs": output_directory / "nab_runs.csv",
        "nab_summary": output_directory / "nab_summary.csv",
        "tcpd_runs": output_directory / "tcpd_runs.csv",
        "tcpd_annotator_runs": output_directory / "tcpd_annotator_runs.csv",
        "manifest": output_directory / "manifest.json",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"result files already exist: {names}")

    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "nab_runs": result.nab_runs,
        "nab_summary": result.nab_summary,
        "tcpd_runs": result.tcpd_runs,
        "tcpd_annotator_runs": result.tcpd_annotator_runs,
    }
    for name, table in tables.items():
        table.to_csv(paths[name], index=False, float_format="%.10g")
    paths["manifest"].write_text(
        json.dumps(
            build_real_benchmark_manifest(result.config),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return paths


def pilot_real_benchmark_config() -> RealBenchmarkConfig:
    """Return the approved pilot profile: one NAB and two TCPD series."""

    return RealBenchmarkConfig()


def full_real_benchmark_config(
    nab_series: tuple[str, ...],
    tcpd_series: tuple[str, ...],
) -> RealBenchmarkConfig:
    """Build a full-profile config while keeping pilot parameters frozen."""

    normalized_nab_series = tuple(Path(name).stem for name in nab_series)
    return RealBenchmarkConfig(
        nab_series=normalized_nab_series,
        tcpd_series=tcpd_series,
    )


def real_synthetic_selected_v1(
    nab_series: tuple[str, ...] = tuple(Path(name).stem for name in NAB_SERIES),
    tcpd_series: tuple[str, ...] = TCPD_SERIES,
) -> RealBenchmarkConfig:
    """Return the frozen real-data profile selected only on synthetic tuning."""

    return RealBenchmarkConfig(
        nab_series=tuple(Path(name).stem for name in nab_series),
        tcpd_series=tcpd_series,
        mad_threshold=3.5,
        iqr_multiplier=1.5,
        rolling_threshold=5.0,
        rolling_window_size=7,
        change_point_penalty=5.0,
        pelt_penalty=10.0,
        pelt_rbf_penalty=5.0,
        binseg_penalty=10.0,
        window_penalty=10.0,
        window_width=20,
        change_point_tolerance=5,
        configuration_id="real_synthetic_selected_v1",
        parameter_source="synthetic_tuning_selected_parameters",
    )


def build_real_benchmark_manifest(config: RealBenchmarkConfig) -> dict[str, object]:
    """Describe the exact deterministic protocol used by a real-data run."""

    return {
        "configuration_id": config.configuration_id,
        "parameter_source": config.parameter_source,
        "parameter_source_files": [
            SYNTHETIC_ANOMALY_PARAMETER_SOURCE,
            SYNTHETIC_CHANGE_POINT_PARAMETER_SOURCE,
        ],
        "parameters": _detector_parameters(config),
        "datasets": {
            "nab": list(config.nab_series),
            "tcpd": list(config.tcpd_series),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "dependencies": _dependency_versions(),
        "data_processing": {
            "preprocessor": "TimeSeriesPreprocessor defaults",
            "duplicate_timestamps": "mean",
            "missing_values": "linear interpolation",
            "tcpd_position_policy": "preserve original observation positions",
        },
        "metrics": {
            "nab": ["index_f1", "event_f1", "normalized_nab_score"],
            "tcpd": ["per_annotator_f1", "aggregate_f1", "official_f1", "covering"],
        },
        "change_point_tolerance": config.change_point_tolerance,
        "seed_policy": "not_applicable: deterministic detectors on fixed real series",
    }


def run_real_benchmark(
    destination: Path = DEFAULT_DESTINATION,
    config: RealBenchmarkConfig | None = None,
) -> RealBenchmarkResult:
    """Run fixed-parameter detectors on selected NAB and TCPD files.

    Parameters are intentionally not tuned on these real series.  The output
    tables therefore measure transfer from the already established synthetic
    configuration rather than best-case performance on the same data.
    """

    selected = config or pilot_real_benchmark_config()
    destination = Path(destination)
    preprocessor = TimeSeriesPreprocessor()
    nab_rows: list[dict[str, object]] = []
    tcpd_rows: list[dict[str, object]] = []
    tcpd_annotator_rows: list[dict[str, object]] = []

    for series_name in selected.nab_series:
        data_path = destination / "nab" / "realKnownCause" / f"{series_name}.csv"
        labels_path = destination / "nab" / "labels" / "combined_windows.json"
        dataset = load_nab_dataset(data_path, labels_path)
        prepared = prepare_external_data(preprocessor, dataset.data)
        windows = nab_timestamp_windows_to_indices(
            prepared,
            dataset.anomaly_windows,
        )
        true_indices = tuple(
            index
            for start, end in windows
            for index in range(start, end + 1)
        )
        for method, detector, parameter_value, window_size in iter_nab_detectors(selected):
            started = time.perf_counter()
            detected = detector.detect(prepared)
            runtime = time.perf_counter() - started
            metrics = evaluate_nab_metrics(
                true_indices=true_indices,
                predicted_indices=detected.indices,
                anomaly_windows=windows,
                series_length=len(prepared),
            )
            score_metrics = evaluate_nab_scores(
                anomaly_scores=detected.score_series,
                anomaly_windows=windows,
                threshold=float(parameter_value),
            )
            official = metrics.official
            score_official = score_metrics.official
            nab_rows.append(
                {
                    **_run_metadata(selected, method),
                    "dataset": dataset.name,
                    "method": method,
                    "parameter_value": parameter_value,
                    "window_size": window_size,
                    "n_observations": len(prepared),
                    "n_true_windows": metrics.event_based.number_of_windows,
                    "n_true_anomaly_indices": len(true_indices),
                    "n_predicted_indices": len(detected.indices),
                    "n_predicted_events": metrics.event_based.number_of_predictions,
                    "index_precision": metrics.index_based.precision,
                    "index_recall": metrics.index_based.recall,
                    "index_f1": metrics.index_based.f1,
                    "event_precision": metrics.event_based.precision,
                    "event_recall": metrics.event_based.recall,
                    "event_f1": metrics.event_based.f1,
                    "nab_standard_raw_score": official.standard.raw_score,
                    "nab_standard_null_score": official.standard.null_score,
                    "nab_standard_perfect_score": official.standard.perfect_score,
                    "nab_standard_normalized_score": official.standard.normalized_score,
                    "nab_reward_low_fp_raw_score": official.reward_low_fp_rate.raw_score,
                    "nab_reward_low_fp_null_score": official.reward_low_fp_rate.null_score,
                    "nab_reward_low_fp_perfect_score": (
                        official.reward_low_fp_rate.perfect_score
                    ),
                    "nab_reward_low_fp_normalized_score": (
                        official.reward_low_fp_rate.normalized_score
                    ),
                    "nab_reward_low_fn_raw_score": official.reward_low_fn_rate.raw_score,
                    "nab_reward_low_fn_null_score": official.reward_low_fn_rate.null_score,
                    "nab_reward_low_fn_perfect_score": (
                        official.reward_low_fn_rate.perfect_score
                    ),
                    "nab_reward_low_fn_normalized_score": (
                        official.reward_low_fn_rate.normalized_score
                    ),
                    "nab_score_threshold": score_metrics.threshold,
                    "nab_score_standard_raw_score": score_official.standard.raw_score,
                    "nab_score_standard_null_score": score_official.standard.null_score,
                    "nab_score_standard_perfect_score": (
                        score_official.standard.perfect_score
                    ),
                    "nab_score_standard_normalized_score": (
                        score_official.standard.normalized_score
                    ),
                    "nab_score_reward_low_fp_raw_score": (
                        score_official.reward_low_fp_rate.raw_score
                    ),
                    "nab_score_reward_low_fp_null_score": (
                        score_official.reward_low_fp_rate.null_score
                    ),
                    "nab_score_reward_low_fp_perfect_score": (
                        score_official.reward_low_fp_rate.perfect_score
                    ),
                    "nab_score_reward_low_fp_normalized_score": (
                        score_official.reward_low_fp_rate.normalized_score
                    ),
                    "nab_score_reward_low_fn_raw_score": (
                        score_official.reward_low_fn_rate.raw_score
                    ),
                    "nab_score_reward_low_fn_null_score": (
                        score_official.reward_low_fn_rate.null_score
                    ),
                    "nab_score_reward_low_fn_perfect_score": (
                        score_official.reward_low_fn_rate.perfect_score
                    ),
                    "nab_score_reward_low_fn_normalized_score": (
                        score_official.reward_low_fn_rate.normalized_score
                    ),
                    "runtime_seconds": runtime,
                }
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
            started = time.perf_counter()
            detected = detector.detect(prepared)
            runtime = time.perf_counter() - started
            metrics = evaluate_tcpd_metrics(
                predicted_points=detected.indices,
                annotations=dataset.annotations,
                series_length=len(prepared),
                tolerance=selected.change_point_tolerance,
            )
            tcpd_rows.append(
                {
                    **_run_metadata(selected, method),
                    "dataset": dataset.name,
                    "method": method,
                    "parameter_value": parameter_value,
                    "window_size": window_size,
                    "n_observations": len(prepared),
                    "n_predicted_change_points": len(detected.indices),
                    "mean_precision": metrics.mean_precision,
                    "mean_recall": metrics.mean_recall,
                    "mean_f1": metrics.mean_f1,
                    "aggregate_precision": metrics.aggregate_precision,
                    "aggregate_recall": metrics.aggregate_recall,
                    "aggregate_f1": metrics.aggregate_f1,
                    "official_precision": metrics.official_precision,
                    "official_recall": metrics.official_recall,
                    "official_f1": metrics.official_f1,
                    "covering": metrics.covering,
                    "runtime_seconds": runtime,
                }
            )
            for annotator, annotator_metrics in metrics.per_annotator.items():
                tcpd_annotator_rows.append(
                    {
                        **_run_metadata(selected, method),
                        "dataset": dataset.name,
                        "method": method,
                        "parameter_value": parameter_value,
                        "window_size": window_size,
                        "annotator": annotator,
                        "precision": annotator_metrics.precision,
                        "recall": annotator_metrics.recall,
                        "f1": annotator_metrics.f1,
                        "mean_localization_error": annotator_metrics.mean_localization_error,
                    }
                )

    nab_runs = pd.DataFrame(nab_rows)
    return RealBenchmarkResult(
        nab_runs=nab_runs,
        nab_summary=summarize_nab_runs(nab_runs),
        tcpd_runs=pd.DataFrame(tcpd_rows),
        tcpd_annotator_runs=pd.DataFrame(tcpd_annotator_rows),
        config=selected,
    )


def summarize_nab_runs(nab_runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate official NAB scores at corpus level for each detector.

    NAB normalizes after summing raw, null, and perfect scores over all files.
    This is intentionally different from taking the arithmetic mean of the
    per-file normalized scores stored in ``nab_runs``.
    """

    required_columns = {
        "method",
        "dataset",
        "nab_standard_raw_score",
        "nab_standard_null_score",
        "nab_standard_perfect_score",
        "nab_reward_low_fp_raw_score",
        "nab_reward_low_fp_null_score",
        "nab_reward_low_fp_perfect_score",
        "nab_reward_low_fn_raw_score",
        "nab_reward_low_fn_null_score",
        "nab_reward_low_fn_perfect_score",
    }
    missing = required_columns.difference(nab_runs.columns)
    if missing:
        raise ValueError(f"nab_runs is missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for method, group in nab_runs.groupby("method", sort=True):
        row: dict[str, object] = {
            "method": method,
            "n_datasets": group["dataset"].nunique(),
        }
        for metadata_column in (
            "configuration_id",
            "parameter_source",
            "parameter_name",
        ):
            if metadata_column in group.columns:
                values = group[metadata_column].drop_duplicates()
                if len(values) != 1:
                    raise ValueError(
                        f"nab_runs has inconsistent {metadata_column} values"
                    )
                row[metadata_column] = values.iloc[0]
        for prefix in ("nab", "nab_score"):
            if not all(
                f"{prefix}_{profile}_{suffix}"
                in group.columns
                for profile in ("standard", "reward_low_fp", "reward_low_fn")
                for suffix in ("raw_score", "null_score", "perfect_score")
            ):
                continue
            for profile in ("standard", "reward_low_fp", "reward_low_fn"):
                raw_column = f"{prefix}_{profile}_raw_score"
                null_column = f"{prefix}_{profile}_null_score"
                perfect_column = f"{prefix}_{profile}_perfect_score"
                raw_score = float(group[raw_column].sum())
                null_score = float(group[null_column].sum())
                perfect_score = float(group[perfect_column].sum())
                denominator = perfect_score - null_score
                normalized_score = (
                    100.0 * (raw_score - null_score) / denominator
                    if denominator
                    else 0.0
                )
                row[raw_column] = raw_score
                row[null_column] = null_score
                row[perfect_column] = perfect_score
                row[f"{prefix}_{profile}_normalized_score"] = normalized_score
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_tcpd_runs_by_annotation_status(
    tcpd_runs: pd.DataFrame,
    annotations: Mapping[str, Mapping[str, Sequence[int]]],
) -> pd.DataFrame:
    """Summarize TCPD results separately for changed and unchanged series.

    A dataset is classified as ``with_change_points`` when at least one of its
    annotators marked a change point.  Aggregation is performed over
    ``tcpd_runs`` rows, so each dataset-method run contributes once; the five
    annotator rows are not treated as five independent datasets.

    The official TCPDBench metrics are intentionally left unchanged.  This
    report only prevents datasets with no annotated change points from being
    silently mixed with datasets that contain annotated changes.
    """

    required_columns = {"dataset", "method", "official_f1", "covering"}
    missing = required_columns.difference(tcpd_runs.columns)
    if missing:
        raise ValueError(f"tcpd_runs is missing columns: {sorted(missing)}")
    if not isinstance(annotations, Mapping):
        raise ValueError("annotations must be a mapping")

    dataset_status: dict[str, str] = {}
    for dataset, annotator_labels in annotations.items():
        if not isinstance(annotator_labels, Mapping):
            raise ValueError(f"annotations[{dataset!r}] must be a mapping")
        has_change_points = any(
            bool(points) for points in annotator_labels.values()
        )
        dataset_status[str(dataset)] = (
            "with_change_points" if has_change_points else "without_change_points"
        )

    unknown_datasets = set(tcpd_runs["dataset"]) - set(dataset_status)
    if unknown_datasets:
        raise ValueError(
            "annotations are missing datasets from tcpd_runs: "
            f"{sorted(unknown_datasets)}"
        )

    report = tcpd_runs.copy()
    report["annotation_status"] = report["dataset"].map(dataset_status)
    grouped = (
        report.groupby("annotation_status", sort=True)
        .agg(
            n_datasets=("dataset", "nunique"),
            n_runs=("method", "size"),
            mean_official_f1=("official_f1", "mean"),
            mean_covering=("covering", "mean"),
        )
        .reset_index()
    )
    return grouped


def iter_nab_detectors(config: RealBenchmarkConfig):
    """Yield the fixed anomaly detectors used by the real-data benchmark."""

    yield "mad", AnomalyDetector(threshold=config.mad_threshold), config.mad_threshold, None
    yield "iqr", IQRAnomalyDetector(multiplier=config.iqr_multiplier), config.iqr_multiplier, None
    yield (
        "rolling_mad",
        RollingMADAnomalyDetector(
            threshold=config.rolling_threshold,
            window_size=config.rolling_window_size,
        ),
        config.rolling_threshold,
        config.rolling_window_size,
    )


def iter_tcpd_detectors(config: RealBenchmarkConfig):
    """Yield the fixed change-point detectors used by the real-data benchmark."""

    pelt_penalty = config.penalty_for("pelt")
    yield "pelt", ChangePointDetector(penalty=pelt_penalty), pelt_penalty, None
    pelt_rbf_penalty = config.penalty_for("pelt_rbf")
    yield (
        "pelt_rbf",
        RBFChangePointDetector(penalty=pelt_rbf_penalty),
        pelt_rbf_penalty,
        None,
    )
    binseg_penalty = config.penalty_for("binseg")
    yield (
        "binseg",
        BinarySegmentationChangePointDetector(penalty=binseg_penalty),
        binseg_penalty,
        None,
    )
    window_penalty = config.penalty_for("window")
    yield (
        "window",
        WindowChangePointDetector(
            penalty=window_penalty,
            width=config.window_width,
        ),
        window_penalty,
        config.window_width,
    )


def prepare_external_data(
    preprocessor: TimeSeriesPreprocessor,
    data: pd.DataFrame,
    *,
    preserve_positions: bool = False,
) -> pd.DataFrame:
    result = preprocessor.preprocess(data)
    if preserve_positions and len(result.data) != len(data):
        raise ValueError(
            "external benchmark requires preprocessing to preserve row positions"
        )
    return result.data


def _validate_series_names(values: tuple[str, ...], name: str) -> None:
    if any(not isinstance(value, str) or not value or "/" in value for value in values):
        raise ValueError(f"{name} must contain simple non-empty series names")


def _validate_positive(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")


def _validate_metadata_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _run_metadata(config: RealBenchmarkConfig, method: str) -> dict[str, str]:
    parameter_names = {
        "mad": "threshold",
        "iqr": "multiplier",
        "rolling_mad": "threshold",
        "pelt": "penalty",
        "pelt_rbf": "penalty",
        "binseg": "penalty",
        "window": "penalty",
    }
    return {
        "configuration_id": config.configuration_id,
        "parameter_source": config.parameter_source,
        "parameter_name": parameter_names[method],
    }


def _detector_parameters(config: RealBenchmarkConfig) -> dict[str, object]:
    return {
        "mad": {"threshold": config.mad_threshold},
        "iqr": {"multiplier": config.iqr_multiplier},
        "rolling_mad": {
            "threshold": config.rolling_threshold,
            "window_size": config.rolling_window_size,
        },
        "pelt": {
            "model": "l2",
            "penalty": config.penalty_for("pelt"),
            "min_size": 2,
            "jump": 5,
        },
        "pelt_rbf": {
            "model": "rbf",
            "penalty": config.penalty_for("pelt_rbf"),
            "min_size": 2,
            "jump": 5,
        },
        "binseg": {
            "model": "l2",
            "penalty": config.penalty_for("binseg"),
            "min_size": 2,
            "jump": 5,
        },
        "window": {
            "model": "l2",
            "penalty": config.penalty_for("window"),
            "width": config.window_width,
            "min_size": 2,
            "jump": 5,
        },
    }


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in _MANIFEST_DEPENDENCIES:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions
