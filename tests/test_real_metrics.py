import math

import pandas as pd
import pytest

from app.analysis.real_metrics import (
    evaluate_nab_metrics,
    evaluate_nab_scores,
    evaluate_tcpd_metrics,
    nab_timestamp_windows_to_indices,
    select_nab_threshold,
)


def test_nab_metrics_report_index_and_event_protocols() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=(1, 2, 5),
        predicted_indices=(2, 3, 5),
        anomaly_windows=((1, 2), (5, 5)),
    )

    assert metrics.index_based.true_positive == 2
    assert metrics.index_based.false_positive == 1
    assert metrics.index_based.false_negative == 1
    assert metrics.event_based.true_positive == 2
    assert metrics.event_based.false_positive == 0
    assert metrics.event_based.false_negative == 0
    assert metrics.event_based.precision == 1.0
    assert metrics.event_based.recall == 1.0


def test_nab_event_metric_groups_adjacent_predictions_into_one_event() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=(1, 2),
        predicted_indices=(1, 2),
        anomaly_windows=((1, 2),),
    )

    assert metrics.event_based.true_positive == 1
    assert metrics.event_based.false_positive == 0
    assert metrics.event_based.false_negative == 0
    assert metrics.event_based.f1 == 1.0


def test_official_nab_score_is_100_for_earliest_detection() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=tuple(range(20, 25)),
        predicted_indices=(20,),
        anomaly_windows=((20, 24),),
        series_length=100,
    )

    assert metrics.official.standard.normalized_score == pytest.approx(100.0)
    assert metrics.official.reward_low_fp_rate.normalized_score == pytest.approx(100.0)
    assert metrics.official.reward_low_fn_rate.normalized_score == pytest.approx(100.0)


def test_official_nab_null_detector_is_zero() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=tuple(range(20, 25)),
        predicted_indices=(),
        anomaly_windows=((20, 24),),
        series_length=100,
    )

    assert metrics.official.standard.normalized_score == pytest.approx(0.0)
    assert metrics.official.reward_low_fp_rate.normalized_score == pytest.approx(0.0)
    assert metrics.official.reward_low_fn_rate.normalized_score == pytest.approx(0.0)


def test_official_nab_rewards_earlier_detection_inside_window() -> None:
    early = evaluate_nab_metrics(
        true_indices=tuple(range(20, 30)),
        predicted_indices=(20,),
        anomaly_windows=((20, 29),),
        series_length=100,
    )
    late = evaluate_nab_metrics(
        true_indices=tuple(range(20, 30)),
        predicted_indices=(29,),
        anomaly_windows=((20, 29),),
        series_length=100,
    )

    assert (
        early.official.standard.normalized_score
        > late.official.standard.normalized_score
    )


def test_official_nab_penalizes_false_positive_and_low_fp_profile_more() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=tuple(range(20, 25)),
        predicted_indices=(20, 90),
        anomaly_windows=((20, 24),),
        series_length=100,
    )

    assert metrics.official.standard.normalized_score < 100.0
    assert (
        metrics.official.reward_low_fp_rate.normalized_score
        < metrics.official.standard.normalized_score
    )


def test_official_nab_ignores_probationary_prefix() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=tuple(range(2, 5)),
        predicted_indices=(2,),
        anomaly_windows=((2, 4),),
        series_length=100,
    )

    assert metrics.official.standard.raw_score == pytest.approx(0.0)
    assert metrics.official.standard.normalized_score == pytest.approx(0.0)


def test_score_based_nab_evaluation_uses_all_score_positions() -> None:
    metrics = evaluate_nab_scores(
        anomaly_scores=(0.1, 2.0, 0.4, 3.0),
        anomaly_windows=((3, 3),),
        threshold=1.0,
        probationary_percent=0.0,
    )

    assert metrics.predicted_indices == (1, 3)
    assert metrics.official.standard.normalized_score < 100.0


def test_score_based_nab_with_scores_above_one_matches_binary_protocol() -> None:
    scores = (0.1, 2.0, 0.4, 3.0)
    windows = ((3, 3),)

    score_based = evaluate_nab_scores(
        anomaly_scores=scores,
        anomaly_windows=windows,
        threshold=1.0,
        probationary_percent=0.0,
    )
    binary = evaluate_nab_metrics(
        true_indices=(3,),
        predicted_indices=(1, 3),
        anomaly_windows=windows,
        series_length=len(scores),
        probationary_percent=0.0,
    )

    assert score_based.predicted_indices == (1, 3)
    assert score_based.official == binary.official


def test_score_based_nab_applies_threshold_above_one() -> None:
    metrics = evaluate_nab_scores(
        anomaly_scores=(0.1, 2.0, 0.4, 3.0),
        anomaly_windows=((3, 3),),
        threshold=2.5,
        probationary_percent=0.0,
    )

    assert metrics.predicted_indices == (3,)


def test_nab_threshold_selection_is_separate_tuning_operation() -> None:
    threshold = select_nab_threshold(
        anomaly_scores=(0.1, 0.2, 0.9, 0.3),
        anomaly_windows=((2, 2),),
        probationary_percent=0.0,
    )

    assert threshold == pytest.approx(0.9)


def test_nab_windows_can_be_reconstructed_from_contiguous_indices() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=(2, 3, 7),
        predicted_indices=(3, 7),
    )

    assert metrics.event_based.number_of_windows == 2
    assert metrics.event_based.true_positive == 2


@pytest.mark.parametrize(
    ("windows", "message"),
    (
        (((3, 3), (1, 1)), "sorted by start index"),
        (((1, 3), (3, 5)), "non-overlapping intervals"),
    ),
)
def test_nab_windows_must_be_sorted_and_non_overlapping(
    windows: tuple[tuple[int, int], ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_nab_metrics(
            true_indices=(1, 3),
            predicted_indices=(),
            anomaly_windows=windows,
            series_length=10,
            probationary_percent=0.0,
        )


def test_nab_adjacent_windows_are_allowed() -> None:
    metrics = evaluate_nab_metrics(
        true_indices=(1, 3),
        predicted_indices=(),
        anomaly_windows=((1, 2), (3, 4)),
        series_length=10,
        probationary_percent=0.0,
    )

    assert metrics.event_based.number_of_windows == 2


def test_nab_timestamp_windows_are_mapped_to_inclusive_index_windows() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"]
            ),
            "value": [1.0, 2.0, 3.0],
        }
    )

    result = nab_timestamp_windows_to_indices(
        data,
        ((pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")),),
    )

    assert result == ((1, 2),)


def test_nab_timestamp_windows_use_positions_not_dataframe_labels() -> None:
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "value": [1.0, 2.0],
        },
        index=[10, 11],
    )

    result = nab_timestamp_windows_to_indices(
        data,
        ((pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")),),
    )

    assert result == ((0, 1),)


def test_tcpd_metrics_include_per_annotator_and_aggregated_results() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(10,),
        annotations={
            "6": (10,),
            "7": (11,),
            "8": (12,),
        },
        series_length=20,
        tolerance=0,
    )

    assert set(metrics.per_annotator) == {"6", "7", "8"}
    assert [metric.true_positive for metric in metrics.per_annotator.values()] == [1, 0, 0]
    assert metrics.mean_recall == pytest.approx(1 / 3)
    assert metrics.aggregate_precision == 1.0
    assert metrics.aggregate_recall == pytest.approx(1 / 3)
    assert metrics.aggregate_f1 == pytest.approx(0.5)
    assert metrics.official_precision == 1.0
    assert metrics.official_recall == pytest.approx(2 / 3)
    assert metrics.official_f1 == pytest.approx(0.8)
    assert metrics.tolerance == 0


def test_tcpd_metrics_support_full_five_annotator_contract() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(10,),
        annotations={
            "6": (10,),
            "7": (11,),
            "8": (12,),
            "9": (),
            "10": (10,),
        },
        series_length=20,
        tolerance=0,
    )

    assert set(metrics.per_annotator) == {"6", "7", "8", "9", "10"}
    assert len(metrics.per_annotator) == 5
    assert metrics.mean_precision == pytest.approx(0.4)
    assert metrics.mean_recall == pytest.approx(0.6)
    assert metrics.mean_f1 == pytest.approx(0.4)
    assert metrics.aggregate_precision == 1.0
    assert metrics.aggregate_recall == pytest.approx(0.6)
    assert metrics.aggregate_f1 == pytest.approx(0.75)
    assert metrics.official_precision == 1.0
    assert metrics.official_recall == pytest.approx(0.8)
    assert metrics.official_f1 == pytest.approx(8 / 9)


def test_tcpd_official_metric_adds_boundary_point() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(10,),
        annotations={
            "a": (),
            "b": (),
            "c": (),
            "d": (),
            "e": (),
        },
        series_length=20,
        tolerance=5,
    )

    assert metrics.aggregate_f1 == 0.0
    assert metrics.official_precision == pytest.approx(0.5)
    assert metrics.official_recall == 1.0
    assert metrics.official_f1 == pytest.approx(2 / 3)


def test_tcpd_metrics_ignore_technical_prediction_boundaries() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(0, 19),
        annotations={
            "a": (),
            "b": (),
            "c": (),
            "d": (),
            "e": (),
        },
        series_length=20,
        tolerance=0,
    )

    assert metrics.mean_f1 == 1.0
    assert metrics.aggregate_f1 == 1.0
    assert metrics.official_f1 == 1.0
    assert metrics.covering == 1.0


def test_tcpd_metrics_use_perfect_baseline_for_no_changes() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(),
        annotations={
            "a": (),
            "b": (),
            "c": (),
            "d": (),
            "e": (),
        },
        series_length=20,
        tolerance=0,
    )

    assert metrics.mean_f1 == 1.0
    assert metrics.aggregate_f1 == 1.0
    assert metrics.official_f1 == 1.0
    assert metrics.covering == 1.0


def test_tcpd_official_metrics_match_set_based_reference_order() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(11, 14, 20),
        annotations={
            "0": (4, 21),
            "1": (7, 9, 16),
            "2": (20, 23),
            "3": (),
            "4": (4, 8, 14, 21),
        },
        series_length=30,
        tolerance=5,
    )

    assert metrics.official_precision == pytest.approx(1.0)
    assert metrics.official_recall == pytest.approx(0.7766666666666667)
    assert metrics.official_f1 == pytest.approx(0.874296435272045)


def test_tcpd_covering_is_one_for_equal_partitions() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(4,),
        annotations={"a": (4,), "b": (4,)},
        series_length=10,
    )

    assert metrics.covering == 1.0


def test_tcpd_covering_penalizes_shifted_boundary() -> None:
    metrics = evaluate_tcpd_metrics(
        predicted_points=(3,),
        annotations={"a": (2,)},
        series_length=5,
    )

    expected = 2 / 3
    assert math.isclose(metrics.covering, expected)


def test_metrics_validate_points_inside_tcpd_series() -> None:
    with pytest.raises(ValueError, match="inside the series"):
        evaluate_tcpd_metrics(
            predicted_points=(10,),
            annotations={"a": (2,)},
            series_length=5,
        )
