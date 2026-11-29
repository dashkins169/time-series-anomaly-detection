"""Paired statistical comparisons for final benchmark results."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from .confidence_intervals import bootstrap_mean_confidence_interval

SUPPORTED_COMPARISON_METRICS: tuple[str, ...] = (
    "precision",
    "recall",
    "f1",
)
_CONDITION_COLUMNS: tuple[str, ...] = (
    "scenario",
    "noise_std",
    "missing_value_rate",
    "drop_timestamp_rate",
    "tolerance",
)
def compare_methods(
    runs: pd.DataFrame,
    *,
    metric: str = "f1",
    bootstrap_resamples: int = 2_000,
    confidence_level: float = 0.95,
    random_state: int | None = 42,
) -> pd.DataFrame:
    """Compare every method pair using paired seed-level differences.

    For each scenario and for the overall result, conditions are first
    averaged inside every seed. The paired difference is then
    ``metric(method_a) - metric(method_b)`` for the same seed. This prevents
    the comparison from treating identical synthetic series as independent
    observations.
    """

    seed_metrics, methods = _prepare_seed_metrics(runs, metric)
    _validate_bootstrap_options(
        bootstrap_resamples, confidence_level, random_state
    )
    confidence_label = _confidence_interval_label(confidence_level)
    rows: list[dict[str, object]] = []

    for method_a, method_b in combinations(methods, 2):
        for scope, scenario, group in _comparison_groups(seed_metrics):
            paired = _paired_seed_values(group, method_a, method_b, metric)
            differences = paired[method_a] - paired[method_b]
            lower, upper = bootstrap_mean_confidence_interval(
                differences.tolist(),
                n_resamples=bootstrap_resamples,
                confidence_level=confidence_level,
                random_state=random_state,
            )
            tie_count = (differences == 0).sum()
            rows.append(
                {
                    "scope": scope,
                    "scenario": scenario,
                    "method_a": method_a,
                    "method_b": method_b,
                    "metric": metric,
                    "paired_seed_count": int(len(differences)),
                    "difference_mean": float(differences.mean()),
                    f"difference_{confidence_label}_lower": lower,
                    f"difference_{confidence_label}_upper": upper,
                    "method_a_win_rate": float(
                        ((differences > 0).sum() + 0.5 * tie_count)
                        / len(differences)
                    ),
                    "method_b_win_rate": float(
                        ((differences < 0).sum() + 0.5 * tie_count)
                        / len(differences)
                    ),
                }
            )

    return pd.DataFrame(rows).sort_values(
        ["scope", "scenario", "method_a", "method_b"],
        ignore_index=True,
    )


def method_rank_stability(
    runs: pd.DataFrame,
    *,
    metric: str = "f1",
) -> pd.DataFrame:
    """Measure how often each method wins across evaluation seeds.

    Ties receive fractional credit. For example, if two methods share the
    highest F1 on one seed, each receives 0.5 win for that seed.
    """

    seed_metrics, methods = _prepare_seed_metrics(runs, metric)
    rows: list[dict[str, object]] = []
    for scope, scenario, group in _comparison_groups(seed_metrics):
        pivot = _method_seed_pivot(group, methods, metric)
        winners = pivot.eq(pivot.max(axis=1), axis=0)
        fractional_wins = winners.div(winners.sum(axis=1), axis=0)
        ranks = pivot.rank(axis=1, method="average", ascending=False)
        for method in methods:
            rows.append(
                {
                    "scope": scope,
                    "scenario": scenario,
                    "method": method,
                    "metric": metric,
                    "seed_count": int(len(pivot)),
                    "win_rate": float(fractional_wins[method].mean()),
                    "mean_rank": float(ranks[method].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["scope", "scenario", "win_rate", "method"],
        ascending=[True, True, False, True],
        ignore_index=True,
    )


def _prepare_seed_metrics(
    runs: pd.DataFrame,
    metric: str,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    if metric not in SUPPORTED_COMPARISON_METRICS:
        raise ValueError(
            f"metric must be one of {SUPPORTED_COMPARISON_METRICS}"
        )
    required = {"scenario", "seed", "method", metric}
    missing = required.difference(runs.columns)
    if missing:
        raise ValueError(
            "runs is missing required columns: " + ", ".join(sorted(missing))
        )
    if runs.empty:
        raise ValueError("runs must not be empty")
    if runs[metric].isna().any():
        raise ValueError(f"runs[{metric!r}] must not contain missing values")

    methods = tuple(sorted(str(method) for method in runs["method"].unique()))
    if len(methods) < 2:
        raise ValueError("runs must contain at least two methods")
    if runs["seed"].nunique() < 2:
        raise ValueError("runs must contain at least two evaluation seeds")

    available_conditions = [
        column for column in _CONDITION_COLUMNS if column in runs.columns
    ]
    _validate_comparison_matrix(runs, available_conditions, methods)
    group_columns = [*available_conditions, "seed", "method"]
    seed_metrics = (
        runs.groupby(group_columns, as_index=False, dropna=False)[[metric]]
        .mean()
    )
    return seed_metrics, methods


def _validate_comparison_matrix(
    runs: pd.DataFrame,
    condition_columns: list[str],
    methods: tuple[str, ...],
) -> None:
    """Reject duplicate or unbalanced method/condition/seed observations."""

    observation_columns = [*condition_columns, "seed", "method"]
    if runs.duplicated(observation_columns).any():
        raise ValueError(
            "runs must contain at most one row per condition, seed, and method"
        )

    condition_seed_columns = [*condition_columns, "seed"]
    observed_methods = (
        runs[observation_columns]
        .drop_duplicates()
        .groupby(condition_seed_columns, dropna=False)["method"]
        .agg(lambda values: set(values))
    )
    expected_methods = set(methods)
    if observed_methods.map(lambda values: values != expected_methods).any():
        raise ValueError(
            "runs must contain the same methods for every condition and seed"
        )


def _comparison_groups(
    seed_metrics: pd.DataFrame,
):
    yield "overall", "all", seed_metrics
    for scenario, group in seed_metrics.groupby("scenario", sort=True):
        yield "scenario", str(scenario), group


def _paired_seed_values(
    group: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric: str,
) -> pd.DataFrame:
    pivot = _method_seed_pivot(group, (method_a, method_b), metric)
    return pivot.dropna(subset=[method_a, method_b])


def _method_seed_pivot(
    group: pd.DataFrame,
    methods: tuple[str, ...],
    metric: str,
) -> pd.DataFrame:
    pivot = group.pivot_table(
        index="seed",
        columns="method",
        values=metric,
        aggfunc="mean",
    )
    missing = set(methods).difference(pivot.columns)
    if missing:
        raise ValueError(
            "every comparison group must contain all methods: "
            + ", ".join(sorted(missing))
        )
    return pivot.loc[:, list(methods)].dropna()


def _validate_bootstrap_options(
    bootstrap_resamples: int,
    confidence_level: float,
    random_state: int | None,
) -> None:
    bootstrap_mean_confidence_interval(
        [0.0, 1.0],
        n_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
    )


def _confidence_interval_label(confidence_level: float) -> str:
    percentage = confidence_level * 100
    return f"ci{percentage:g}".replace(".", "_")
