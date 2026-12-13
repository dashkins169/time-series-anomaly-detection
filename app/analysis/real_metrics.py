"""метрики для внешних данных NAB и TCPD

они отделены от основных метрик: оценка отдельных точек и событий различается, а TCPD содержит несколько экспертных разметок
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Iterable, Literal, Mapping, Sequence

import pandas as pd

from app.analysis.metrics import DetectionMetrics, evaluate_anomalies, evaluate_change_points


@dataclass(frozen=True)
class NABEventMetrics:
    """метрики событий после объединения соседних найденных точек"""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    number_of_windows: int
    number_of_predictions: int


@dataclass(frozen=True)
class NABProfileMetrics:
    """исходная и нормализованная оценка для одного профиля NAB"""

    raw_score: float
    null_score: float
    perfect_score: float
    normalized_score: float


@dataclass(frozen=True)
class NABOfficialMetrics:
    """официальные оценки NAB для трех профилей"""

    standard: NABProfileMetrics
    reward_low_fp_rate: NABProfileMetrics
    reward_low_fn_rate: NABProfileMetrics


@dataclass(frozen=True)
class NABScoreMetrics:
    """метрики NAB для ряда оценок при заданном пороге"""

    threshold: float
    predicted_indices: tuple[int, ...]
    official: NABOfficialMetrics


@dataclass(frozen=True)
class NABMetrics:
    """результаты оценки NAB по правилам проекта и официальному протоколу"""

    index_based: DetectionMetrics
    event_based: NABEventMetrics
    official: NABOfficialMetrics


@dataclass(frozen=True)
class TCPDMetrics:
    """метрики TCPD для одного ряда"""

    per_annotator: Mapping[str, DetectionMetrics]
    mean_precision: float
    mean_recall: float
    mean_f1: float
    aggregate_precision: float
    aggregate_recall: float
    aggregate_f1: float
    official_precision: float
    official_recall: float
    official_f1: float
    covering: float
    tolerance: int


def evaluate_nab_metrics(
    true_indices: Sequence[int],
    predicted_indices: Sequence[int],
    anomaly_windows: Sequence[tuple[int, int]] | None = None,
    series_length: int | None = None,
    probationary_percent: float = 0.15,
) -> NABMetrics:
    """оценивает предсказания NAB по протоколам проекта и NAB

    окна включают обе границы; соседние предсказанные индексы объединяются в события
    если окна не переданы, они восстанавливаются из соседних истинных индексов
    """

    true_points = _validate_points(true_indices, "true_indices")
    predicted_points = _validate_points(predicted_indices, "predicted_indices")
    windows = (
        _validate_windows(anomaly_windows, "anomaly_windows")
        if anomaly_windows is not None
        else _indices_to_windows(true_points)
    )
    length = _resolve_series_length(
        series_length,
        true_points=true_points,
        predicted_points=predicted_points,
        windows=windows,
    )
    if any(point >= length for point in true_points + predicted_points):
        raise ValueError("NAB point must be inside the series")
    if any(end >= length for _, end in windows):
        raise ValueError("NAB window must be inside the series")
    _validate_probationary_percent(probationary_percent)

    return NABMetrics(
        index_based=evaluate_anomalies(true_points, predicted_points),
        event_based=_evaluate_events(windows, predicted_points),
        official=_evaluate_nab_official(
            windows=windows,
            predictions=predicted_points,
            series_length=length,
            probationary_percent=probationary_percent,
        ),
    )


def evaluate_nab_scores(
    anomaly_scores: Sequence[float],
    anomaly_windows: Sequence[tuple[int, int]],
    threshold: float,
    *,
    probationary_percent: float = 0.15,
) -> NABScoreMetrics:
    """оценивает ряд оценок аномальности при заданном пороге

    порог должен выбираться отдельно на данных подбора, а не на итоговой разметке
    """

    scores = _validate_score_series(anomaly_scores)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or math.isnan(float(threshold))
        or threshold < 0
    ):
        raise ValueError("threshold must be a non-negative number")
    windows = _validate_windows(anomaly_windows, "anomaly_windows")
    length = len(scores)
    if any(end >= length for _, end in windows):
        raise ValueError("NAB window must be inside the score series")
    _validate_probationary_percent(probationary_percent)
    predictions = tuple(
        index for index, score in enumerate(scores) if score >= float(threshold)
    )
    return NABScoreMetrics(
        threshold=float(threshold),
        predicted_indices=predictions,
        official=_evaluate_nab_official(
            windows=windows,
            predictions=predictions,
            series_length=length,
            probationary_percent=probationary_percent,
        ),
    )


def select_nab_threshold(
    anomaly_scores: Sequence[float],
    anomaly_windows: Sequence[tuple[int, int]],
    *,
    profile: Literal[
        "standard", "reward_low_fp_rate", "reward_low_fn_rate"
    ] = "standard",
    probationary_percent: float = 0.15,
) -> float:
    """выбирает порог на размеченном ряду для подбора

    перебираются различные оценки и порог выше максимума; при равной метрике выбирается больший порог с меньшим числом тревог
    """

    scores = _validate_score_series(anomaly_scores)
    windows = _validate_windows(anomaly_windows, "anomaly_windows")
    if profile not in {
        "standard",
        "reward_low_fp_rate",
        "reward_low_fn_rate",
    }:
        raise ValueError("unknown NAB profile")
    _validate_probationary_percent(probationary_percent)
    if any(end >= len(scores) for _, end in windows):
        raise ValueError("NAB window must be inside the score series")

    maximum = max(scores, default=0.0)
    thresholds = set(scores)
    thresholds.add(math.nextafter(maximum, math.inf))
    candidates: list[tuple[float, float]] = []
    for threshold in thresholds:
        predictions = tuple(
            index for index, score in enumerate(scores) if score >= threshold
        )
        official = _evaluate_nab_official(
            windows=windows,
            predictions=predictions,
            series_length=len(scores),
            probationary_percent=probationary_percent,
        )
        normalized_score = getattr(official, profile).normalized_score
        candidates.append((normalized_score, threshold))
    return max(candidates, key=lambda item: (item[0], item[1]))[1]


def evaluate_tcpd_metrics(
    predicted_points: Sequence[int],
    annotations: Mapping[str, Sequence[int]],
    series_length: int,
    tolerance: int = 5,
) -> TCPDMetrics:
    """оценивает точки изменений по всем экспертным разметкам TCPD

    mean содержит средние метрики экспертов, aggregate использует объединение точек и средний recall
    official следует TCPDBench с технической границей 0 и сопоставлением ближайших точек
    covering сравнивает разбиения ряда на сегменты
    """

    length = _validate_series_length(series_length)
    predictions = _validate_points(predicted_points, "predicted_points")
    if any(point >= length for point in predictions):
        raise ValueError("predicted point must be inside the series")
    predictions = tuple(point for point in predictions if 0 < point < length - 1)
    normalized_annotations = _validate_annotations(annotations, length)

    per_annotator = {
        annotator: evaluate_change_points(
            true_points=points,
            predicted_points=predictions,
            tolerance=tolerance,
        )
        for annotator, points in normalized_annotations.items()
    }

    if not per_annotator:
        raise ValueError("annotations must contain at least one annotator")

    mean_precision = _mean(metric.precision for metric in per_annotator.values())
    mean_recall = _mean(metric.recall for metric in per_annotator.values())
    mean_f1 = _mean(metric.f1 for metric in per_annotator.values())

    union_points = tuple(
        sorted({point for points in normalized_annotations.values() for point in points})
    )
    union_precision_metrics = evaluate_change_points(
        true_points=union_points,
        predicted_points=predictions,
        tolerance=tolerance,
    )
    aggregate_precision = union_precision_metrics.precision
    aggregate_recall = mean_recall
    aggregate_f1 = _f1(aggregate_precision, aggregate_recall)
    official_precision, official_recall, official_f1 = _tcpd_official_f_measure(
        normalized_annotations,
        predictions,
        tolerance,
    )
    covering = _mean(
        _covering(points, predictions, length)
        for points in normalized_annotations.values()
    )

    return TCPDMetrics(
        per_annotator=per_annotator,
        mean_precision=mean_precision,
        mean_recall=mean_recall,
        mean_f1=mean_f1,
        aggregate_precision=aggregate_precision,
        aggregate_recall=aggregate_recall,
        aggregate_f1=aggregate_f1,
        official_precision=official_precision,
        official_recall=official_recall,
        official_f1=official_f1,
        covering=covering,
        tolerance=int(tolerance),
    )


def nab_timestamp_windows_to_indices(
    data: pd.DataFrame,
    anomaly_windows: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
) -> tuple[tuple[int, int], ...]:
    """преобразует временные окна в интервалы индексов с включенными границами"""

    if "timestamp" not in data.columns:
        raise ValueError("data must contain a timestamp column")
    timestamps = pd.to_datetime(data["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("data contains invalid timestamps")

    converted: list[tuple[int, int]] = []
    for start, end in anomaly_windows:
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        if start > end:
            raise ValueError("anomaly windows must be ordered")
        mask = timestamps.between(start, end, inclusive="both")
        indices = tuple(int(index) for index in mask.to_numpy().nonzero()[0])
        if not indices:
            raise ValueError("anomaly window does not contain a data row")
        converted.append((min(indices), max(indices)))
    return tuple(converted)


def _evaluate_events(
    windows: Sequence[tuple[int, int]],
    predictions: Sequence[int],
) -> NABEventMetrics:
    """сопоставляет каждому окну не более одного найденного события

    соседние индексы объединяются в событие, сопоставление взаимно однозначно
    """

    predicted_events = _indices_to_windows(predictions)
    matched = _maximum_interval_matching(windows, predicted_events)

    true_positive = matched
    false_negative = len(windows) - true_positive
    false_positive = len(predicted_events) - true_positive
    precision = (
        true_positive / len(predicted_events) if predicted_events else 1.0
    )
    recall = true_positive / len(windows) if windows else (1.0 if not predictions else 0.0)
    return NABEventMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        number_of_windows=len(windows),
        number_of_predictions=len(predicted_events),
    )


def _evaluate_nab_official(
    windows: Sequence[tuple[int, int]],
    predictions: Sequence[int],
    series_length: int,
    probationary_percent: float,
) -> NABOfficialMetrics:
    profiles = (
        ("standard", 1.0, 1.0, 0.11),
        ("reward_low_fp_rate", 1.0, 1.0, 0.22),
        ("reward_low_fn_rate", 1.0, 2.0, 0.11),
    )
    evaluated: dict[str, NABProfileMetrics] = {}
    for name, tp_weight, fn_weight, fp_weight in profiles:
        raw_score = _nab_raw_score(
            windows=windows,
            predictions=predictions,
            series_length=series_length,
            probationary_percent=probationary_percent,
            tp_weight=tp_weight,
            fn_weight=fn_weight,
            fp_weight=fp_weight,
        )
        null_score = _nab_raw_score(
            windows=windows,
            predictions=(),
            series_length=series_length,
            probationary_percent=probationary_percent,
            tp_weight=tp_weight,
            fn_weight=fn_weight,
            fp_weight=fp_weight,
        )
        perfect_score = len(windows) * tp_weight
        denominator = perfect_score - null_score
        normalized_score = (
            100.0 * (raw_score - null_score) / denominator
            if denominator
            else 0.0
        )
        evaluated[name] = NABProfileMetrics(
            raw_score=raw_score,
            null_score=null_score,
            perfect_score=perfect_score,
            normalized_score=normalized_score,
        )

    return NABOfficialMetrics(
        standard=evaluated["standard"],
        reward_low_fp_rate=evaluated["reward_low_fp_rate"],
        reward_low_fn_rate=evaluated["reward_low_fn_rate"],
    )


def _nab_raw_score(
    windows: Sequence[tuple[int, int]],
    predictions: Sequence[int],
    series_length: int,
    probationary_percent: float,
    tp_weight: float,
    fn_weight: float,
    fp_weight: float,
) -> float:
    """рассчитывает исходную оценку NAB для бинарных предсказаний

    в каждом окне сохраняется максимальный вклад, а штрафы за ложные срабатывания накапливаются
    """

    probationary_length = min(
        int(probationary_percent * series_length), probationary_percent * 5000
    )
    max_true_positive = _nab_scaled_sigmoid(-1.0)
    predicted = set(predictions)
    window_scores = {
        index: -fn_weight
        for index, (_, end) in enumerate(windows)
        if end >= probationary_length
    }
    false_positive_score = 0.0
    previous_window: tuple[int, int] | None = None

    for index in range(series_length):
        current_window_index = _window_containing_index(windows, index)
        if current_window_index is not None:
            start, end = windows[current_window_index]
            width = float(end - start + 1)
            relative_position = -(end - index + 1) / width
            point_score = (
                _nab_scaled_sigmoid(relative_position)
                * tp_weight
                / max_true_positive
            )
            if index in predicted and index >= probationary_length:
                window_scores[current_window_index] = max(
                    window_scores[current_window_index], point_score
                )
        elif index in predicted and index >= probationary_length:
            if previous_window is None:
                relative_position = float("inf")
            else:
                _, previous_end = previous_window
                previous_width = previous_window[1] - previous_window[0] + 1
                denominator = previous_width - 1
                relative_position = (
                    abs(previous_end - index) / denominator
                    if denominator
                    else float("inf")
                )
            false_positive_score += (
                _nab_scaled_sigmoid(relative_position) * fp_weight
            )

        if current_window_index is not None and index == windows[current_window_index][1]:
            previous_window = windows[current_window_index]

    return sum(window_scores.values()) + false_positive_score


def _nab_scaled_sigmoid(relative_position: float) -> float:
    if relative_position > 3.0:
        return -1.0
    return 2.0 / (1.0 + math.exp(5.0 * relative_position)) - 1.0


def _window_containing_index(
    windows: Sequence[tuple[int, int]], index: int
) -> int | None:
    for window_index, (start, end) in enumerate(windows):
        if start <= index <= end:
            return window_index
        if index < start:
            break
    return None


def _maximum_interval_matching(
    true_windows: Sequence[tuple[int, int]],
    predicted_windows: Sequence[tuple[int, int]],
) -> int:
    """возвращает максимальное число взаимно однозначных совпадений интервалов"""

    matched_true: dict[int, int] = {}

    def visit(predicted_index: int, visited: set[int]) -> bool:
        predicted_start, predicted_end = predicted_windows[predicted_index]
        for true_index, (true_start, true_end) in enumerate(true_windows):
            overlaps = predicted_start <= true_end and predicted_end >= true_start
            if not overlaps or true_index in visited:
                continue
            visited.add(true_index)
            previous_prediction = matched_true.get(true_index)
            if previous_prediction is None or visit(previous_prediction, visited):
                matched_true[true_index] = predicted_index
                return True
        return False

    for predicted_index in range(len(predicted_windows)):
        visit(predicted_index, set())
    return len(matched_true)


def _covering(
    true_points: Sequence[int],
    predicted_points: Sequence[int],
    series_length: int,
) -> float:
    true_segments = _segments(true_points, series_length)
    predicted_segments = _segments(predicted_points, series_length)
    total = 0.0
    for true_start, true_end in true_segments:
        best_jaccard = max(
            _jaccard((true_start, true_end), predicted_segment)
            for predicted_segment in predicted_segments
        )
        total += (true_end - true_start) * best_jaccard
    return total / series_length


def _tcpd_official_f_measure(
    annotations: Mapping[str, Sequence[int]],
    predictions: Sequence[int],
    tolerance: int,
) -> tuple[float, float, float]:
    """рассчитывает precision, recall и F1 по протоколу TCPDBench"""

    annotated_points = {
        annotator: set(points)
        for annotator, points in annotations.items()
    }
    for points in annotated_points.values():
        points.add(0)
    predicted_points = set(predictions)
    predicted_points.add(0)
    union_points: set[int] = set()
    for points in annotated_points.values():
        union_points.update(points)

    precision_matches = _tcpd_true_positive_count(
        union_points,
        predicted_points,
        tolerance,
    )
    precision = precision_matches / len(predicted_points)
    recall = _mean(
        _tcpd_true_positive_count(points, predicted_points, tolerance)
        / len(points)
        for points in annotated_points.values()
    )
    return precision, recall, _f1(precision, recall)


def _tcpd_true_positive_count(
    true_points: Iterable[int],
    predicted_points: Iterable[int],
    tolerance: int,
) -> int:
    """сопоставляет точки жадным методом TCPDBench"""

    available = set(list(predicted_points))
    matched = 0
    for true_point in true_points:
        close = sorted(
            (abs(true_point - predicted_point), predicted_point)
            for predicted_point in available
            if abs(true_point - predicted_point) <= tolerance
        )
        if not close:
            continue
        available.remove(close[0][1])
        matched += 1
    return matched


def _segments(points: Sequence[int], series_length: int) -> tuple[tuple[int, int], ...]:
    boundaries = [0, *sorted(set(points)), series_length]
    boundaries = sorted(set(boundaries))
    return tuple(
        (start, end)
        for start, end in zip(boundaries, boundaries[1:])
        if start < end
    )


def _jaccard(first: tuple[int, int], second: tuple[int, int]) -> float:
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(first[1], second[1]) - min(first[0], second[0])
    return intersection / union if union else 0.0


def _indices_to_windows(points: Sequence[int]) -> tuple[tuple[int, int], ...]:
    if not points:
        return ()
    unique_points = sorted(set(points))
    windows: list[tuple[int, int]] = []
    start = previous = unique_points[0]
    for point in unique_points[1:]:
        if point != previous + 1:
            windows.append((start, previous))
            start = point
        previous = point
    windows.append((start, previous))
    return tuple(windows)


def _validate_points(points: Sequence[int], name: str) -> tuple[int, ...]:
    try:
        normalized = tuple(points)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of non-negative integers") from error
    if any(
        isinstance(point, bool)
        or not isinstance(point, Integral)
        or point < 0
        for point in normalized
    ):
        raise ValueError(f"{name} must contain non-negative integers")
    return tuple(int(point) for point in normalized)


def _validate_score_series(scores: Sequence[float]) -> tuple[float, ...]:
    try:
        normalized = tuple(float(score) for score in scores)
    except (TypeError, ValueError) as error:
        raise ValueError("anomaly_scores must contain numbers") from error
    if any(math.isnan(score) or score < 0 for score in normalized):
        raise ValueError("anomaly_scores must contain non-negative numbers")
    # при нулевом mad оценка может быть бесконечной
    # заменяем ее только при расчете метрики, чтобы перебрать пороги
    maximum = float("1.7976931348623157e+308")
    return tuple(maximum if math.isinf(score) else score for score in normalized)


def _validate_windows(
    windows: Sequence[tuple[int, int]], name: str
) -> tuple[tuple[int, int], ...]:
    try:
        normalized = tuple(windows)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of index intervals") from error
    result: list[tuple[int, int]] = []
    for window in normalized:
        if (
            not isinstance(window, (tuple, list))
            or len(window) != 2
            or any(
                isinstance(point, bool)
                or not isinstance(point, Integral)
                or point < 0
                for point in window
            )
            or window[0] > window[1]
        ):
            raise ValueError(f"{name} must contain ordered non-negative intervals")
        start, end = int(window[0]), int(window[1])
        if result:
            previous_start, previous_end = result[-1]
            if start < previous_start:
                raise ValueError(f"{name} must be sorted by start index")
            if start <= previous_end:
                raise ValueError(f"{name} must contain non-overlapping intervals")
        result.append((start, end))
    return tuple(result)


def _resolve_series_length(
    series_length: int | None,
    *,
    true_points: Sequence[int],
    predicted_points: Sequence[int],
    windows: Sequence[tuple[int, int]],
) -> int:
    if series_length is not None:
        return _validate_series_length(series_length)
    candidates = [
        *true_points,
        *predicted_points,
        *(end for _, end in windows),
    ]
    return max(candidates, default=0) + 1


def _validate_probationary_percent(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value < 1.0
    ):
        raise ValueError("probationary_percent must be finite and in [0, 1)")


def _validate_annotations(
    annotations: Mapping[str, Sequence[int]], series_length: int
) -> dict[str, tuple[int, ...]]:
    if not isinstance(annotations, Mapping):
        raise ValueError("annotations must be a mapping")
    normalized: dict[str, tuple[int, ...]] = {}
    for annotator, points in annotations.items():
        if not isinstance(annotator, str) or not annotator:
            raise ValueError("annotator names must be non-empty strings")
        checked = _validate_points(points, f"annotations[{annotator!r}]")
        if any(point >= series_length for point in checked):
            raise ValueError("annotation point must be inside the series")
        normalized[annotator] = tuple(sorted(set(checked)))
    return normalized


def _validate_series_length(series_length: int) -> int:
    if (
        isinstance(series_length, bool)
        or not isinstance(series_length, Integral)
        or series_length <= 0
    ):
        raise ValueError("series_length must be a positive integer")
    return int(series_length)


def _mean(values: Sequence[float]) -> float:
    values = tuple(values)
    return sum(values) / len(values) if values else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
