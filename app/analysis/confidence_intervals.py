"""доверительные интервалы метрик с помощью bootstrap"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Sequence

import numpy as np


def bootstrap_mean_confidence_interval(
    values: Sequence[float],
    *,
    n_resamples: int = 2_000,
    confidence_level: float = 0.95,
    random_state: int | None = 42,
) -> tuple[float, float]:
    """рассчитывает процентильный bootstrap-интервал среднего

    наблюдения считаются независимыми; здесь одно наблюдение соответствует одному seed, а не отдельному условию эксперимента
    """

    normalized = np.asarray(tuple(values), dtype=float)
    if normalized.ndim != 1 or normalized.size < 2:
        raise ValueError("values must contain at least two observations")
    if not np.isfinite(normalized).all():
        raise ValueError("values must contain only finite numbers")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, Integral)
        or n_resamples < 1
    ):
        raise ValueError("n_resamples must be a positive integer")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, Real)
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("confidence_level must be between 0 and 1")
    if random_state is not None and (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
    ):
        raise ValueError("random_state must be an integer or None")

    generator = np.random.default_rng(random_state)
    indices = generator.integers(
        0,
        normalized.size,
        size=(int(n_resamples), normalized.size),
    )
    bootstrap_means = normalized[indices].mean(axis=1)
    alpha = (1.0 - float(confidence_level)) / 2.0
    lower, upper = np.quantile(bootstrap_means, (alpha, 1.0 - alpha))
    return float(lower), float(upper)
