"""Tests for detector runtime benchmarking."""

from pathlib import Path

import pandas as pd
import pytest

from app.analysis.real_experiments import RealBenchmarkConfig
from app.analysis.runtime_benchmark import (
    RealRuntimeBenchmarkResult,
    RuntimeBenchmarkConfig,
    estimate_runtime_scaling,
    run_real_runtime_benchmark,
    run_runtime_benchmark,
    run_runtime_scaling_benchmark,
    save_real_runtime_benchmark,
    save_runtime_scaling_benchmark,
)

from test_real_experiments import _write_nab_fixture, _write_tcpd_fixture


def test_runtime_benchmark_runs_equal_measurements_for_all_methods() -> None:
    result = run_runtime_benchmark(
        RuntimeBenchmarkConfig(
            series_lengths=(20, 40),
            seeds=(1, 2),
            repetitions=2,
            window_width=10,
        )
    )

    assert len(result.runs) == 2 * 2 * 2 * 4
    assert set(result.runs["method"]) == {
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }
    assert result.runs["runtime_seconds"].ge(0).all()
    assert len(result.summary) == 2 * 4
    assert set(result.summary["measurements"]) == {4}
    assert {
        "runtime_seconds_ci95_lower",
        "runtime_seconds_ci95_upper",
        "runtime_seconds_bootstrap_ci95_lower",
        "runtime_seconds_bootstrap_ci95_upper",
    }.issubset(result.summary.columns)
    assert (
        result.summary["runtime_seconds_ci95_lower"]
        <= result.summary["runtime_seconds_mean"]
    ).all()
    assert (
        result.summary["runtime_seconds_mean"]
        <= result.summary["runtime_seconds_ci95_upper"]
    ).all()


def test_real_runtime_benchmark_repeats_each_detector_and_exports_tables(
    tmp_path,
) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])

    result = run_real_runtime_benchmark(
        tmp_path,
        config=RealBenchmarkConfig(nab_series=("demo",), tcpd_series=("first",)),
        repetitions=3,
    )

    assert isinstance(result, RealRuntimeBenchmarkResult)
    assert len(result.runs) == (3 + 4) * 3
    assert set(result.runs["dataset_type"]) == {"nab", "tcpd"}
    assert set(result.runs["repetition"]) == {0, 1, 2}
    assert set(result.summary["measurements"]) == {3}
    assert set(result.summary["method"]) == {
        "mad",
        "iqr",
        "rolling_mad",
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }
    assert {
        "runtime_seconds_median",
        "runtime_seconds_bootstrap_ci95_lower",
        "runtime_seconds_bootstrap_ci95_upper",
    }.issubset(result.summary.columns)

    paths = save_real_runtime_benchmark(result, tmp_path / "results")
    assert set(paths) == {"real_runtime_runs", "real_runtime_summary"}
    assert all(path.is_file() for path in paths.values())
    assert len(pd.read_csv(paths["real_runtime_runs"])) == len(result.runs)


def test_real_runtime_benchmark_uses_method_specific_penalties(tmp_path: Path) -> None:
    _write_nab_fixture(tmp_path)
    _write_tcpd_fixture(tmp_path, "first", [3])
    config = RealBenchmarkConfig(
        nab_series=("demo",),
        tcpd_series=("first",),
        pelt_penalty=10.0,
        pelt_rbf_penalty=5.0,
        binseg_penalty=10.0,
        window_penalty=10.0,
    )

    result = run_real_runtime_benchmark(
        tmp_path,
        config=config,
        repetitions=2,
    )

    tcpd_parameters = (
        result.runs.loc[result.runs["dataset_type"] == "tcpd"]
        .groupby("method")["parameter_value"]
        .first()
        .to_dict()
    )
    assert tcpd_parameters == {
        "pelt": 10.0,
        "pelt_rbf": 5.0,
        "binseg": 10.0,
        "window": 10.0,
    }


def test_real_runtime_benchmark_requires_at_least_two_repetitions(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        run_real_runtime_benchmark(tmp_path, repetitions=1)


def test_runtime_scaling_estimates_one_curve_per_method(tmp_path: Path) -> None:
    result = run_runtime_scaling_benchmark(
        RuntimeBenchmarkConfig(
            series_lengths=(20, 40, 80),
            seeds=(1,),
            repetitions=2,
            window_width=10,
        )
    )

    assert len(result.runs) == 3 * 1 * 2 * 4
    assert len(result.scaling) == 4
    assert set(result.scaling["method"]) == {
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }
    assert result.scaling["lengths"].eq(3).all()
    assert result.scaling["log_log_slope"].notna().all()
    assert result.scaling["r_squared"].between(0, 1).all()

    paths = save_runtime_scaling_benchmark(result, tmp_path / "results")
    assert set(paths) == {
        "runtime_scaling_runs",
        "runtime_scaling_summary",
        "runtime_scaling_estimates",
    }
    assert all(path.is_file() for path in paths.values())


def test_runtime_scaling_requires_at_least_two_lengths() -> None:
    with pytest.raises(ValueError, match="at least two"):
        estimate_runtime_scaling(
            pd.DataFrame(
                {
                    "series_length": [20],
                    "method": ["window"],
                    "runtime_seconds_median": [0.001],
                }
            )
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"series_lengths": (1,)},
        {"series_lengths": (20, 20)},
        {"repetitions": 0},
        {"methods": ("unknown",)},
        {"seeds": (1, 1)},
        {"min_size": 1},
    ],
)
def test_runtime_benchmark_rejects_invalid_configuration(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        RuntimeBenchmarkConfig(**kwargs)
