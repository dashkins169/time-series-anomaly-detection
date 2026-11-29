"""Tests for reproducible synthetic time-series generation."""

import pandas as pd
import pytest

from app.analysis.synthetic_data import (
    SyntheticSeriesConfig,
    SyntheticSeriesGenerator,
)


def test_generator_returns_reproducible_series_and_ground_truth() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(3, 4, 2),
        segment_means=(10.0, 20.0, 5.0),
        noise_std=0.0,
        anomaly_positions=(4,),
        anomaly_magnitudes=(7.0,),
        seed=123,
    )

    first = SyntheticSeriesGenerator(config).generate()
    second = SyntheticSeriesGenerator(config).generate()

    assert first.data.equals(second.data)
    assert first.true_change_points == (3, 7)
    assert first.true_anomaly_indices == (4,)
    assert first.true_change_point_timestamps == (
        pd.Timestamp("2024-01-01 03:00"),
        pd.Timestamp("2024-01-01 07:00"),
    )
    assert first.true_anomaly_timestamps == (
        pd.Timestamp("2024-01-01 04:00"),
    )
    assert first.data["value"].tolist() == [
        10.0,
        10.0,
        10.0,
        20.0,
        27.0,
        20.0,
        20.0,
        5.0,
        5.0,
    ]


def test_generator_preserves_truth_positions_when_inserting_missingness() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(5, 5),
        segment_means=(10.0, 20.0),
        noise_std=0.0,
        anomaly_positions=(7,),
        anomaly_magnitudes=(10.0,),
        missing_value_rate=0.2,
        drop_timestamp_rate=0.2,
        seed=7,
    )

    result = SyntheticSeriesGenerator(config).generate()

    assert result.data["value"].isna().sum() == 2
    assert len(result.data) == 8
    assert result.true_change_points == (5,)
    assert result.true_anomaly_indices == (7,)
    assert set(result.true_change_point_timestamps).issubset(
        set(result.data["timestamp"])
    )
    assert set(result.true_anomaly_timestamps).issubset(
        set(result.data["timestamp"])
    )


def test_generator_supports_trend_scenario() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(4, 4),
        segment_means=(0.0, 10.0),
        noise_std=0.0,
        scenario="trend",
        trend_slopes=(1.0, -1.0),
    )

    result = SyntheticSeriesGenerator(config).generate()

    assert result.data["value"].tolist() == [0.0, 1.0, 2.0, 3.0, 10.0, 9.0, 8.0, 7.0]
    assert result.metadata["scenario"] == "trend"


def test_generator_supports_seasonality_scenario() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(4,),
        segment_means=(10.0,),
        noise_std=0.0,
        scenario="seasonality",
        seasonal_amplitude=2.0,
        seasonal_period=4,
    )

    result = SyntheticSeriesGenerator(config).generate()

    assert result.data["value"].tolist() == pytest.approx(
        [10.0, 12.0, 10.0, 8.0]
    )


def test_generator_supports_segment_specific_variance() -> None:
    config = SyntheticSeriesConfig(
        segment_lengths=(4, 4),
        segment_means=(10.0, 10.0),
        noise_std=1.0,
        scenario="variance_change",
        segment_noise_stds=(0.0, 2.0),
        seed=3,
    )

    result = SyntheticSeriesGenerator(config).generate()

    assert result.metadata["scenario"] == "variance_change"
    assert result.metadata["segment_noise_stds"] == (0.0, 2.0)
    assert result.data["value"].iloc[:4].tolist() == [10.0] * 4
    assert result.data["value"].iloc[4:].nunique() > 1


@pytest.mark.parametrize(
    "config",
    [
        SyntheticSeriesConfig(
            segment_lengths=(3,),
            segment_means=(10.0, 20.0),
        ),
        SyntheticSeriesConfig(
            segment_lengths=(3,),
            segment_means=(10.0,),
            noise_std=-1.0,
        ),
        SyntheticSeriesConfig(
            segment_lengths=(3,),
            segment_means=(10.0,),
            anomaly_positions=(3,),
            anomaly_magnitudes=(1.0,),
        ),
        SyntheticSeriesConfig(
            segment_lengths=(3,),
            segment_means=(10.0,),
            missing_value_rate=1.1,
        ),
    ],
)
def test_generator_rejects_invalid_configuration(
    config: SyntheticSeriesConfig,
) -> None:
    with pytest.raises(ValueError):
        SyntheticSeriesGenerator(config)
