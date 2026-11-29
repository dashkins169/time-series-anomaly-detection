"""Static visualizations for the external benchmark results."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .baselines import (
    IQRAnomalyDetector,
    RBFChangePointDetector,
)
from .change_point_detector import ChangePointDetector
from .preprocessing import TimeSeriesPreprocessor
from .real_data import DEFAULT_DESTINATION, NAB_SERIES
from .real_data_adapters import load_nab_dataset, load_tcpd_dataset
from .real_experiments import RealBenchmarkConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIRECTORY = PROJECT_ROOT / "data" / "results" / "figures"


def plot_nab_series(
    data: pd.DataFrame,
    anomaly_windows: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
    predicted_indices: Sequence[int],
    title: str,
    output_path: Path,
) -> Path:
    """Plot a NAB series with true windows and predicted anomaly points."""

    _validate_data(data)
    timestamps = pd.to_datetime(data["timestamp"], errors="coerce")
    values = pd.to_numeric(data["value"], errors="coerce")
    if timestamps.isna().any() or values.isna().any():
        raise ValueError("data contains invalid timestamps or values")
    predictions = _validate_indices(predicted_indices, len(data))

    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.plot(timestamps, values, color="#24527a", linewidth=0.8, label="value")
    for window_index, (start, end) in enumerate(anomaly_windows):
        axis.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            color="#f4a261",
            alpha=0.25,
            label="true anomaly window" if window_index == 0 else None,
        )
    if predictions:
        axis.scatter(
            timestamps.iloc[list(predictions)],
            values.iloc[list(predictions)],
            color="#d62828",
            s=18,
            label="predicted anomaly",
            zorder=3,
        )
    axis.set_title(title)
    axis.set_xlabel("Timestamp")
    axis.set_ylabel("Value")
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.autofmt_xdate()
    return _save_figure(figure, output_path)


def plot_tcpd_series(
    data: pd.DataFrame,
    annotations: Mapping[str, Sequence[int]],
    predicted_indices: Sequence[int],
    title: str,
    output_path: Path,
) -> Path:
    """Plot a TCPD series with all annotator points and predictions."""

    _validate_data(data)
    values = pd.to_numeric(data["value"], errors="coerce")
    if values.isna().any():
        raise ValueError("data contains invalid values")
    predictions = _validate_indices(predicted_indices, len(data))

    figure, axis = plt.subplots(figsize=(12, 4.5))
    x_values = list(range(len(data)))
    axis.plot(x_values, values, color="#24527a", linewidth=0.9, label="value")
    colors = ("#e76f51", "#f4a261", "#2a9d8f", "#6a4c93", "#8ab17d")
    for color_index, (annotator, points) in enumerate(sorted(annotations.items())):
        checked_points = _validate_indices(points, len(data))
        axis.vlines(
            checked_points,
            ymin=float(values.min()),
            ymax=float(values.max()),
            color=colors[color_index % len(colors)],
            alpha=0.22,
            linewidth=1.0,
            label=f"annotator {annotator}" if color_index < len(colors) else None,
        )
    if predictions:
        axis.vlines(
            predictions,
            ymin=float(values.min()),
            ymax=float(values.max()),
            color="#d62828",
            linestyles="dashed",
            linewidth=1.2,
            label="predicted change point",
        )
    axis.set_title(title)
    axis.set_xlabel("Observation index")
    axis.set_ylabel("Value")
    axis.grid(alpha=0.2)
    axis.legend(loc="best", ncol=2)
    return _save_figure(figure, output_path)


def plot_runtime_scaling(
    summary: pd.DataFrame,
    title: str,
    output_path: Path,
) -> Path:
    """Plot median detector runtime against series length on log-log axes."""

    required_columns = {"series_length", "method", "runtime_seconds_median"}
    if not required_columns.issubset(summary.columns):
        raise ValueError("summary must contain series length, method and median runtime")
    if summary.empty:
        raise ValueError("summary must not be empty")
    if (
        summary["series_length"].le(0).any()
        or summary["runtime_seconds_median"].le(0).any()
    ):
        raise ValueError("series lengths and median runtimes must be positive")

    figure, axis = plt.subplots(figsize=(8, 5))
    for method, group in summary.groupby("method", sort=True):
        ordered = group.sort_values("series_length")
        axis.loglog(
            ordered["series_length"],
            ordered["runtime_seconds_median"],
            marker="o",
            linewidth=1.2,
            label=method,
        )
    axis.set_title(title)
    axis.set_xlabel("Series length (n)")
    axis.set_ylabel("Median runtime (seconds)")
    axis.grid(alpha=0.25, which="both")
    axis.legend(loc="best")
    return _save_figure(figure, output_path)


def generate_real_figures(
    destination: Path = DEFAULT_DESTINATION,
    output_directory: Path = DEFAULT_FIGURES_DIRECTORY,
    config: RealBenchmarkConfig | None = None,
    nab_series: Sequence[str] | None = None,
    tcpd_series: Sequence[str] = ("bank", "brent_spot", "well_log"),
    tcpd_methods_by_series: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Generate a compact, reproducible set of NAB and TCPD figures.

    The default set shows all three NAB series with IQR and three illustrative
    TCPD series.  Detector choices can be changed without modifying plotting
    code.
    """

    selected_config = config or RealBenchmarkConfig()
    selected_nab = (
        tuple(nab_series)
        if nab_series is not None
        else tuple(name.removesuffix(".csv") for name in NAB_SERIES)
    )
    selected_tcpd = tuple(tcpd_series)
    methods = dict(tcpd_methods_by_series or {})
    methods.setdefault("bank", "pelt")
    methods.setdefault("brent_spot", "pelt_rbf")
    methods.setdefault("well_log", "pelt_rbf")

    destination = Path(destination)
    output_directory = Path(output_directory)
    preprocessor = TimeSeriesPreprocessor()
    generated: list[Path] = []

    for series_name in selected_nab:
        dataset = load_nab_dataset(
            destination / "nab" / "realKnownCause" / f"{series_name}.csv",
            destination / "nab" / "labels" / "combined_windows.json",
        )
        prepared = preprocessor.preprocess(dataset.data).data
        detector = _nab_detector(selected_config)
        detected = detector.detect(prepared)
        output_path = output_directory / f"nab_{series_name}_iqr.png"
        generated.append(
            plot_nab_series(
                prepared,
                dataset.anomaly_windows,
                detected.indices,
                f"NAB: {series_name} (iqr)",
                output_path,
            )
        )

    for series_name in selected_tcpd:
        method = methods.get(series_name, "pelt_rbf")
        dataset = load_tcpd_dataset(
            destination / "tcpd" / "datasets" / series_name / f"{series_name}.json",
            destination / "tcpd" / "annotations.json",
        )
        prepared = preprocessor.preprocess(dataset.data).data
        if len(prepared) != len(dataset.data):
            raise ValueError("TCPD visualization requires stable row positions")
        detector = _tcpd_detector(selected_config, method)
        detected = detector.detect(prepared)
        output_path = output_directory / f"tcpd_{series_name}_{method}.png"
        generated.append(
            plot_tcpd_series(
                prepared,
                dataset.annotations,
                detected.indices,
                f"TCPD: {series_name} ({method})",
                output_path,
            )
        )

    return tuple(generated)


def _nab_detector(config: RealBenchmarkConfig) -> IQRAnomalyDetector:
    return IQRAnomalyDetector(multiplier=config.iqr_multiplier)


def _tcpd_detector(
    config: RealBenchmarkConfig,
    method: str,
) -> ChangePointDetector | RBFChangePointDetector:
    if method == "pelt":
        return ChangePointDetector(penalty=config.change_point_penalty)
    if method == "pelt_rbf":
        return RBFChangePointDetector(penalty=config.change_point_penalty)
    raise ValueError("visualization supports TCPD methods pelt and pelt_rbf")


def _validate_data(data: pd.DataFrame) -> None:
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty DataFrame")
    if not {"timestamp", "value"}.issubset(data.columns):
        raise ValueError("data must contain timestamp and value columns")


def _validate_indices(indices: Sequence[int], length: int) -> tuple[int, ...]:
    normalized = tuple(indices)
    if any(
        isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
        or index >= length
        for index in normalized
    ):
        raise ValueError("indices must be inside the data range")
    return normalized


def _save_figure(figure: plt.Figure, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path
