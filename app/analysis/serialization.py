"""JSON-compatible representations of analytical results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from .models import AnalysisResult


def analysis_result_to_dict(
    result: AnalysisResult,
    timestamp_column: str = "timestamp",
    value_column: str = "value",
    include_data: bool = True,
) -> dict[str, object]:
    """Convert an analysis result into a JSON-compatible dictionary.

    The output uses stable ``timestamp`` and ``value`` keys even when the
    source DataFrame uses custom column names. ``NaN`` and pandas missing
    values become ``None``. Set ``include_data=False`` to return only detected
    events and metadata.
    """

    response: dict[str, object] = {
        "anomalies": {
            "items": _serialize_anomalies(result),
            "method": result.anomalies.method,
            "threshold": _json_safe(result.anomalies.threshold),
        },
        "change_points": {
            "items": _serialize_change_points(result),
            "method": result.change_points.method,
            "parameters": _json_safe(result.change_points.parameters),
        },
        "metadata": _json_safe(result.metadata),
    }
    if include_data:
        response["data"] = _serialize_data(
            result.data,
            timestamp_column=timestamp_column,
            value_column=value_column,
        )
    return response


def _serialize_data(
    data: pd.DataFrame,
    timestamp_column: str,
    value_column: str,
) -> list[dict[str, object]]:
    """Serialize the prepared time series as a list of records."""

    missing_columns = {
        column
        for column in (timestamp_column, value_column)
        if column not in data.columns
    }
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    return [
        {
            "timestamp": _json_safe(timestamp),
            "value": _json_safe(value),
        }
        for timestamp, value in data[
            [timestamp_column, value_column]
        ].itertuples(index=False, name=None)
    ]


def _serialize_anomalies(result: AnalysisResult) -> list[dict[str, object]]:
    """Serialize point anomalies as self-contained records."""

    anomalies = result.anomalies
    return [
        {
            "index": int(index),
            "timestamp": _json_safe(timestamp),
            "value": _json_safe(value),
            "score": _json_safe(score),
        }
        for index, timestamp, value, score in zip(
            anomalies.indices,
            anomalies.timestamps,
            anomalies.values,
            anomalies.scores,
            strict=True,
        )
    ]


def _serialize_change_points(
    result: AnalysisResult,
) -> list[dict[str, object]]:
    """Serialize structural changes as self-contained records."""

    change_points = result.change_points
    return [
        {
            "index": int(index),
            "timestamp": _json_safe(timestamp),
        }
        for index, timestamp in zip(
            change_points.indices,
            change_points.timestamps,
            strict=True,
        )
    ]


def _json_safe(value: Any) -> Any:
    """Convert supported pandas and numeric values to JSON-safe values."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.datetime64):
            value = value.astype("datetime64[us]").astype(object)
        return _json_safe(value.tolist())
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    raise TypeError(f"Unsupported value for JSON serialization: {type(value)!r}")
