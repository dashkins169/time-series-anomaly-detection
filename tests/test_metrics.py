"""Tests for change point evaluation metrics."""

import pytest

from app.analysis.metrics import (
    DetectionMetrics,
    evaluate_anomalies,
    evaluate_change_points,
)


def test_anomaly_metrics_require_exact_matches() -> None:
    result = evaluate_anomalies(
        true_indices=[2, 5],
        predicted_indices=[2, 6],
    )

    assert result.true_positive == 1
    assert result.false_positive == 1
    assert result.false_negative == 1
    assert result.mean_localization_error == 0.0
    assert result.tolerance == 0


def test_change_point_metrics_count_matches_and_localization_error() -> None:
    result = evaluate_change_points(
        true_points=[10, 30],
        predicted_points=[11, 50],
        tolerance=2,
    )

    assert result == DetectionMetrics(
        true_positive=1,
        false_positive=1,
        false_negative=1,
        precision=0.5,
        recall=0.5,
        f1=0.5,
        mean_localization_error=1.0,
        tolerance=2,
    )


def test_change_point_metrics_use_optimal_one_to_one_matching() -> None:
    result = evaluate_change_points(
        true_points=[2, 4],
        predicted_points=[1, 3],
        tolerance=2,
    )

    assert result.true_positive == 2
    assert result.false_positive == 0
    assert result.false_negative == 0
    assert result.mean_localization_error == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("true_points", "predicted_points", "expected"),
    [
        ([], [], (1.0, 1.0, 1.0, None)),
        ([5], [], (1.0, 0.0, 0.0, None)),
        ([], [5], (0.0, 1.0, 0.0, None)),
    ],
)
def test_change_point_metrics_handle_empty_inputs(
    true_points: list[int],
    predicted_points: list[int],
    expected: tuple[float, float, float, float | None],
) -> None:
    result = evaluate_change_points(true_points, predicted_points)

    assert (result.precision, result.recall, result.f1, result.mean_localization_error) == expected


def test_change_point_metrics_validate_tolerance_and_indices() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        evaluate_change_points([], [], tolerance=-1)

    with pytest.raises(ValueError, match="non-negative integers"):
        evaluate_change_points([1, -2], [])

    with pytest.raises(ValueError, match="non-negative integers"):
        evaluate_change_points([], [1.5])
