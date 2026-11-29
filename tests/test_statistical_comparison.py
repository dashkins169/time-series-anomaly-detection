"""Tests for paired benchmark comparisons and rank stability."""

import pandas as pd
import pytest

from app.analysis.statistical_comparison import (
    compare_methods,
    method_rank_stability,
)


def _runs() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    values = {
        "scenario_a": {
            1: {"alpha": 0.8, "beta": 0.5},
            2: {"alpha": 0.7, "beta": 0.6},
            3: {"alpha": 0.9, "beta": 0.4},
        },
        "scenario_b": {
            1: {"alpha": 0.5, "beta": 0.5},
            2: {"alpha": 0.4, "beta": 0.6},
            3: {"alpha": 0.6, "beta": 0.4},
        },
    }
    for scenario, scenario_values in values.items():
        for seed, method_values in scenario_values.items():
            for method, f1 in method_values.items():
                rows.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "method": method,
                        "f1": f1,
                    }
                )
    return pd.DataFrame(rows)


def test_paired_comparison_uses_same_seed_and_reports_ci() -> None:
    result = compare_methods(_runs(), bootstrap_resamples=500)

    overall = result.query("scope == 'overall'").iloc[0]
    assert overall["method_a"] == "alpha"
    assert overall["method_b"] == "beta"
    assert overall["paired_seed_count"] == 3
    assert overall["difference_mean"] == pytest.approx(0.15)
    assert overall["difference_ci95_lower"] <= overall["difference_mean"]
    assert overall["difference_mean"] <= overall["difference_ci95_upper"]


def test_rank_stability_gives_fractional_credit_for_ties() -> None:
    result = method_rank_stability(_runs())

    overall = result.query("scope == 'overall'").set_index("method")
    assert overall.loc["alpha", "seed_count"] == 3
    assert overall.loc["alpha", "win_rate"] == pytest.approx(2.0 / 3.0)
    assert overall.loc["beta", "win_rate"] == pytest.approx(1.0 / 3.0)


def test_statistical_comparison_validates_metric_and_seed_count() -> None:
    with pytest.raises(ValueError, match="metric must be"):
        compare_methods(_runs(), metric="runtime")

    with pytest.raises(ValueError, match="at least two evaluation seeds"):
        compare_methods(_runs().query("seed == 1"))


def test_statistical_comparison_rejects_duplicate_observations() -> None:
    duplicated = pd.concat([_runs(), _runs().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="at most one row"):
        compare_methods(duplicated)


def test_statistical_comparison_rejects_unbalanced_condition_matrix() -> None:
    incomplete = _runs().query(
        "not (scenario == 'scenario_b' and seed == 3 and method == 'beta')"
    )

    with pytest.raises(ValueError, match="same methods"):
        compare_methods(incomplete)
