"""проверки доверительных интервалов bootstrap"""

import pytest

from app.analysis.confidence_intervals import (
    bootstrap_mean_confidence_interval,
)


def test_bootstrap_interval_is_reproducible_and_contains_sample_mean() -> None:
    values = [0.2, 0.4, 0.6, 0.8]

    first = bootstrap_mean_confidence_interval(
        values,
        n_resamples=1_000,
        random_state=7,
    )
    second = bootstrap_mean_confidence_interval(
        values,
        n_resamples=1_000,
        random_state=7,
    )

    assert first == second
    assert first[0] <= sum(values) / len(values) <= first[1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"values": [1.0]}, "at least two"),
        ({"values": [1.0, float("nan")]}, "finite"),
        ({"values": [1.0, 2.0], "n_resamples": 0}, "positive integer"),
        ({"values": [1.0, 2.0], "confidence_level": 1.0}, "between 0 and 1"),
    ],
)
def test_bootstrap_interval_validates_input(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_mean_confidence_interval(**kwargs)
