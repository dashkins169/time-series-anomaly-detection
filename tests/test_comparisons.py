"""Tests for multi-algorithm comparison benchmarks."""

import pandas as pd
import pytest

from app.analysis.comparisons import (
    DEFAULT_SCENARIOS,
    DEFAULT_TUNING_SEEDS,
    DEVELOPMENT_EVALUATION_SEEDS,
    FINAL_EVALUATION_SEEDS,
    _select_parameters,
    run_anomaly_comparison,
    run_change_point_comparison,
)
from app.analysis.experiments import (
    AnomalyBenchmarkConfig,
    SyntheticBenchmarkConfig,
)


def test_evaluation_seed_profiles_are_explicit_and_disjoint() -> None:
    assert len(DEVELOPMENT_EVALUATION_SEEDS) == 20
    assert len(FINAL_EVALUATION_SEEDS) == 30
    assert len(DEFAULT_TUNING_SEEDS) == 5
    assert set(DEFAULT_TUNING_SEEDS).isdisjoint(DEVELOPMENT_EVALUATION_SEEDS)
    assert set(DEFAULT_TUNING_SEEDS).isdisjoint(FINAL_EVALUATION_SEEDS)
    assert DEFAULT_SCENARIOS == (
        "piecewise_constant",
        "trend",
        "seasonality",
        "variance_change",
    )


def test_anomaly_comparison_runs_all_selected_methods() -> None:
    config = AnomalyBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        thresholds=(3.5,),
        seeds=(1, 2),
        segment_lengths=(20,),
        segment_means=(1.0,),
        anomaly_positions=(7,),
        anomaly_magnitudes=(20.0,),
    )

    result = run_anomaly_comparison(
        config,
        iqr_multipliers=(1.5,),
        rolling_window_sizes=(5,),
    )

    assert len(result.runs) == 6
    assert set(result.runs["method"]) == {"mad", "iqr", "rolling_mad"}
    assert (result.runs["runtime_seconds"] >= 0).all()
    assert "runtime_seconds_mean" in result.summary
    assert result.overall_summary is not None
    assert "f1_ci95_lower" in result.summary
    assert "f1_ci95_upper" in result.overall_summary


def test_change_point_comparison_runs_all_selected_methods() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0,),
        seeds=(1, 2),
        segment_lengths=(20, 20),
        segment_means=(1.0, 10.0),
        tolerance=0,
    )

    result = run_change_point_comparison(config, window_width=10)

    assert len(result.runs) == 8
    assert set(result.runs["method"]) == {
        "pelt",
        "pelt_rbf",
        "binseg",
        "window",
    }
    assert (result.runs["runtime_seconds"] >= 0).all()
    assert result.summary["f1_mean"].notna().all()
    assert result.overall_summary is not None
    assert result.overall_summary["seed_count"].eq(2).all()
    assert (
        result.overall_summary["f1_ci95_lower"]
        <= result.overall_summary["f1_mean"]
    ).all()
    assert (
        result.overall_summary["f1_mean"]
        <= result.overall_summary["f1_ci95_upper"]
    ).all()


def test_comparison_labels_intervals_with_configured_confidence_level() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0,),
        seeds=(1, 2),
        segment_lengths=(20, 20),
        segment_means=(1.0, 10.0),
        tolerance=0,
    )

    result = run_change_point_comparison(
        config,
        window_width=10,
        bootstrap_resamples=100,
        confidence_level=0.90,
    )

    assert "f1_ci90_lower" in result.summary.columns
    assert "f1_ci90_upper" in result.overall_summary.columns


def test_anomaly_comparison_keeps_tuning_and_evaluation_seeds_separate() -> None:
    config = AnomalyBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        thresholds=(2.5, 3.5),
        seeds=(101, 102),
        tuning_seeds=(1, 2),
        segment_lengths=(20,),
        segment_means=(1.0,),
        anomaly_positions=(7,),
        anomaly_magnitudes=(20.0,),
    )

    result = run_anomaly_comparison(
        config,
        iqr_multipliers=(1.5,),
        rolling_window_sizes=(5,),
    )

    assert result.tuning_runs is not None
    assert result.tuning_summary is not None
    assert result.selected_parameters is not None
    assert set(result.tuning_runs["seed"]) == {1, 2}
    assert set(result.runs["seed"]) == {101, 102}
    assert set(result.runs["parameter_value"]) == set(
        result.selected_parameters["parameter_value"]
    )
    assert len(result.runs) == 6


def test_change_point_comparison_selects_parameters_only_on_tuning_data() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0, 5.0),
        seeds=(101, 102),
        tuning_seeds=(1, 2),
        segment_lengths=(20, 20),
        segment_means=(1.0, 10.0),
        tolerance=0,
    )

    result = run_change_point_comparison(config, window_width=10)

    assert result.tuning_runs is not None
    assert result.selected_parameters is not None
    assert set(result.tuning_runs["seed"]) == {1, 2}
    assert set(result.runs["seed"]) == {101, 102}
    assert set(result.runs["parameter_value"]) == set(
        result.selected_parameters["parameter_value"]
    )
    assert set(result.selected_parameters["parameter_value"]) == {2.0}
    assert len(result.runs) == 8


def test_comparison_reports_configured_scenarios() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(1.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0,),
        seeds=(101, 102),
        tuning_seeds=(1, 2),
        segment_lengths=(20, 20),
        segment_means=(1.0, 10.0),
        scenario_names=("piecewise_constant", "variance_change"),
        tolerance=0,
    )

    result = run_change_point_comparison(config, window_width=10)

    assert set(result.tuning_runs["scenario"]) == {
        "piecewise_constant",
        "variance_change",
    }
    assert set(result.runs["scenario"]) == {
        "piecewise_constant",
        "variance_change",
    }
    assert "scenario" in result.summary.columns


def test_parameter_selection_averages_all_tuning_conditions() -> None:
    tuning_summary = pd.DataFrame(
        [
            {
                "method": "pelt",
                "parameter_name": "penalty",
                "parameter_value": 2.0,
                "window_size": None,
                "f1_mean": 0.95,
                "f1_std": 0.10,
                "precision_mean": 0.95,
                "recall_mean": 0.95,
                "runtime_seconds_mean": 1.0,
                "scenario": "easy",
            },
            {
                "method": "pelt",
                "parameter_name": "penalty",
                "parameter_value": 2.0,
                "window_size": None,
                "f1_mean": 0.10,
                "f1_std": 0.20,
                "precision_mean": 0.10,
                "recall_mean": 0.10,
                "runtime_seconds_mean": 1.0,
                "scenario": "hard",
            },
            {
                "method": "pelt",
                "parameter_name": "penalty",
                "parameter_value": 5.0,
                "window_size": None,
                "f1_mean": 0.70,
                "f1_std": 0.30,
                "precision_mean": 0.70,
                "recall_mean": 0.70,
                "runtime_seconds_mean": 1.0,
                "scenario": "easy",
            },
            {
                "method": "pelt",
                "parameter_name": "penalty",
                "parameter_value": 5.0,
                "window_size": None,
                "f1_mean": 0.70,
                "f1_std": 0.40,
                "precision_mean": 0.70,
                "recall_mean": 0.70,
                "runtime_seconds_mean": 1.0,
                "scenario": "hard",
            },
        ]
    )

    selected = _select_parameters(tuning_summary, ("pelt",))

    assert selected.loc[0, "parameter_value"] == 5.0
    assert selected.loc[0, "tuning_f1_mean"] == pytest.approx(0.70)
    assert selected.loc[0, "tuning_f1_std"] == pytest.approx(0.35)
