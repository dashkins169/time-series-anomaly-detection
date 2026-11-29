"""Evaluation metrics for structural change point detection."""

from dataclasses import dataclass
from numbers import Integral
from typing import Sequence


@dataclass(frozen=True)
class DetectionMetrics:
    """Summary of a one-to-one comparison of detected change points."""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    mean_localization_error: float | None
    tolerance: int


def evaluate_change_points(
    true_points: Sequence[int],
    predicted_points: Sequence[int],
    tolerance: int = 3,
) -> DetectionMetrics:
    """Evaluate predicted change points against reference point indices.

    A reference point and a predicted point are considered a match when their
    absolute distance is no greater than ``tolerance``. Matching is one-to-one.
    The matching maximizes the number of matches first and minimizes the total
    localization error second.

    Empty-input conventions are explicit: when both collections are empty,
    precision, recall, and F1 are 1.0. When only one collection is empty, F1
    is 0.0. The mean localization error is ``None`` when there are no matches.
    """

    if isinstance(tolerance, bool) or not isinstance(tolerance, Integral):
        raise ValueError("tolerance must be a non-negative integer")
    if tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")

    references = _validate_points(true_points, "true_points")
    predictions = _validate_points(predicted_points, "predicted_points")
    matches, total_error = _optimal_matching(
        sorted(references), sorted(predictions), int(tolerance)
    )

    true_positive = matches
    false_positive = len(predictions) - true_positive
    false_negative = len(references) - true_positive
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
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return DetectionMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_localization_error=total_error / true_positive
        if true_positive
        else None,
        tolerance=int(tolerance),
    )


def evaluate_anomalies(
    true_indices: Sequence[int],
    predicted_indices: Sequence[int],
) -> DetectionMetrics:
    """Evaluate point anomalies using exact one-to-one index matching.

    Unlike change points, a point anomaly belongs to one specific observation,
    so an offset prediction is not considered a match. The returned metrics
    therefore always have ``tolerance=0``.
    """

    return evaluate_change_points(
        true_points=true_indices,
        predicted_points=predicted_indices,
        tolerance=0,
    )


def _optimal_matching(
    references: list[int], predictions: list[int], tolerance: int
) -> tuple[int, float]:
    """Return the best one-to-one matching for sorted points.

    For points on a line, an optimal matching can be chosen order-preserving:
    crossing pairs can be uncrossed without increasing their total distance.
    This reduces the problem to a dynamic program over prefixes of both lists.
    """

    table: list[list[tuple[int, float]]] = [
        [(0, 0.0) for _ in range(len(predictions) + 1)]
        for _ in range(len(references) + 1)
    ]

    for reference_index, reference in enumerate(references, start=1):
        for prediction_index, prediction in enumerate(predictions, start=1):
            best = _better_state(
                table[reference_index - 1][prediction_index],
                table[reference_index][prediction_index - 1],
            )
            distance = abs(reference - prediction)
            if distance <= tolerance:
                matched = table[reference_index - 1][prediction_index - 1]
                matched = (matched[0] + 1, matched[1] + distance)
                best = _better_state(best, matched)
            table[reference_index][prediction_index] = best

    return table[-1][-1]


def _better_state(
    first: tuple[int, float], second: tuple[int, float]
) -> tuple[int, float]:
    """Choose more matches, then the smaller total distance."""

    if first[0] != second[0]:
        return first if first[0] > second[0] else second
    return first if first[1] <= second[1] else second


def _validate_points(points: Sequence[int], name: str) -> tuple[int, ...]:
    """Validate and normalize a collection of non-negative point indices."""

    try:
        normalized = tuple(points)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of integers") from error

    if any(
        isinstance(point, bool)
        or not isinstance(point, Integral)
        or point < 0
        for point in normalized
    ):
        raise ValueError(f"{name} must contain non-negative integers")
    return tuple(int(point) for point in normalized)
