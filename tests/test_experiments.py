"""проверки экспериментов на синтетических данных"""

import pandas as pd
import pytest

from app.analysis.change_point_detector import ChangePointDetector
from app.analysis.experiments import (
    AnomalyBenchmarkConfig,
    SyntheticBenchmarkConfig,
    SyntheticBenchmarkResult,
    SyntheticExperimentResult,
    run_anomaly_benchmark,
    run_change_point_benchmark,
    run_synthetic_benchmark,
    run_synthetic_experiment,
)
from app.analysis.pipeline import AnalysisPipeline
from app.analysis.synthetic_data import SyntheticSeriesConfig


def test_synthetic_experiment_returns_pipeline_output_and_metrics() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(10, 10),
        segment_means=(1.0, 10.0),
        noise_std=0.0,
    )

    result = run_synthetic_experiment(
        config,
        pipeline=AnalysisPipeline(
            change_point_detector=ChangePointDetector(penalty=2.0)
        ),
        tolerance=0,
    )

    assert isinstance(result, SyntheticExperimentResult)
    assert result.true_change_point_indices == (10,)
    assert result.change_point_metrics.true_positive == 1
    assert result.change_point_metrics.false_positive == 0
    assert result.change_point_metrics.false_negative == 0
    assert result.change_point_metrics.f1 == 1.0
    assert result.anomaly_metrics.f1 == 1.0


def test_synthetic_experiment_evaluates_anomaly_detection() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(20,),
        segment_means=(1.0,),
        noise_std=0.0,
        anomaly_positions=(7,),
        anomaly_magnitudes=(20.0,),
    )

    result = run_synthetic_experiment(config)

    assert result.true_anomaly_indices == (7,)
    assert result.predicted_anomaly_indices == (7,)
    assert result.anomaly_metrics.true_positive == 1
    assert result.anomaly_metrics.false_positive == 0
    assert result.anomaly_metrics.false_negative == 0
    assert result.anomaly_metrics.f1 == 1.0


def test_synthetic_experiment_aligns_truth_after_dropped_timestamps() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(5, 5),
        segment_means=(1.0, 10.0),
        noise_std=0.0,
        drop_timestamp_rate=0.2,
        seed=7,
    )

    result = run_synthetic_experiment(
        config,
        pipeline=AnalysisPipeline(
            change_point_detector=ChangePointDetector(penalty=2.0)
        ),
        tolerance=0,
    )

    truth_timestamp = pd.Timestamp("2024-01-01 05:00")
    assert result.generated_data["timestamp"].eq(truth_timestamp).any()
    analyzed_timestamp = result.analyzed_data.loc[
        result.true_change_point_indices[0], "timestamp"
    ]
    assert analyzed_timestamp == truth_timestamp
    assert result.true_change_point_indices[0] != 5


def test_synthetic_benchmark_returns_runs_and_summary() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0,),
        seeds=(1, 2),
        segment_lengths=(10, 10),
        segment_means=(1.0, 10.0),
        tolerance=0,
    )

    result = run_synthetic_benchmark(config)

    assert isinstance(result, SyntheticBenchmarkResult)
    assert len(result.runs) == 2
    assert len(result.summary) == 1
    assert result.runs["seed"].tolist() == [1, 2]
    assert result.summary.loc[0, "f1_mean"] == 1.0
    assert result.summary.loc[0, "f1_std"] == 0.0


def test_change_point_benchmark_has_explicit_name_and_legacy_alias() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0,),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0,),
        seeds=(1, 2),
        segment_lengths=(10, 10),
        segment_means=(1.0, 10.0),
        tolerance=0,
    )

    named_result = run_change_point_benchmark(config)
    legacy_result = run_synthetic_benchmark(config)

    assert named_result.summary.equals(legacy_result.summary)
    assert "penalty" in named_result.summary.columns
    assert "threshold" not in named_result.summary.columns


def test_anomaly_benchmark_returns_anomaly_metrics() -> None:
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

    result = run_anomaly_benchmark(config)

    assert isinstance(result, SyntheticBenchmarkResult)
    assert len(result.runs) == 2
    assert len(result.summary) == 1
    assert "threshold" in result.summary.columns
    assert "penalty" not in result.summary.columns
    assert result.summary.loc[0, "f1_mean"] == 1.0
    assert result.summary.loc[0, "f1_std"] == 0.0


def test_synthetic_benchmark_runs_cartesian_product_of_parameters() -> None:
    config = SyntheticBenchmarkConfig(
        noise_stds=(0.0, 1.0),
        missing_value_rates=(0.0,),
        drop_timestamp_rates=(0.0,),
        penalties=(2.0, 5.0),
        seeds=(1, 2),
        segment_lengths=(10, 10),
        segment_means=(1.0, 10.0),
    )

    result = run_synthetic_benchmark(config)

    assert len(result.runs) == 8
    assert len(result.summary) == 4


def test_synthetic_benchmark_requires_multiple_unique_seeds() -> None:
    with pytest.raises(ValueError, match="at least two"):
        SyntheticBenchmarkConfig(seeds=(1,))

    with pytest.raises(ValueError, match="unique"):
        SyntheticBenchmarkConfig(seeds=(1, 1))
