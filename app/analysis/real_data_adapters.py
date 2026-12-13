"""преобразование файлов NAB и TCPD в форматы проекта"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd


@dataclass(frozen=True)
class NABAnomalyDataset:
    """ряд NAB с разметкой в индексах исходных строк

    anomaly_indices относятся к таблице до подготовки; при изменении числа или порядка строк нужно заново сопоставить anomaly_windows с подготовленным рядом
    """

    name: str
    data: pd.DataFrame
    anomaly_windows: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]
    anomaly_indices: tuple[int, ...]


@dataclass(frozen=True)
class TCPDChangePointDataset:
    """ряд TCPD с разметкой точек изменений от всех экспертов"""

    name: str
    data: pd.DataFrame
    time_indices: tuple[int, ...]
    annotations: Mapping[str, tuple[int, ...]]


def load_nab_dataset(
    data_path: Path,
    labels_path: Path,
    *,
    series_key: str | None = None,
) -> NABAnomalyDataset:
    """загружает CSV NAB и переводит окна аномалий в индексы строк

    границы окон включены; индексы относятся к отсортированной таблице с сохраненными дубликатами и могут измениться после подготовки
    """

    data_path = Path(data_path)
    labels_path = Path(labels_path)
    data = pd.read_csv(data_path)
    required_columns = {"timestamp", "value"}
    if not required_columns.issubset(data.columns):
        raise ValueError("NAB data must contain timestamp and value columns")

    data = data[["timestamp", "value"]].copy()
    data["timestamp"] = _parse_nab_timestamps(data["timestamp"])
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    if data["timestamp"].isna().any() or data["value"].isna().any():
        raise ValueError("NAB data contains invalid timestamps or values")
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)

    with labels_path.open(encoding="utf-8") as stream:
        labels = json.load(stream)
    if not isinstance(labels, dict):
        raise ValueError("NAB labels must be a JSON object")

    resolved_key = series_key or f"realKnownCause/{data_path.name}"
    raw_windows = labels.get(resolved_key)
    if raw_windows is None:
        raise ValueError(f"NAB labels do not contain {resolved_key!r}")

    windows = _parse_nab_windows(raw_windows)
    anomaly_mask = pd.Series(False, index=data.index)
    for start, end in windows:
        anomaly_mask |= data["timestamp"].between(
            start,
            end,
            inclusive="both",
        )

    return NABAnomalyDataset(
        name=data_path.stem,
        data=data,
        anomaly_windows=windows,
        anomaly_indices=tuple(anomaly_mask[anomaly_mask].index.astype(int)),
    )


def load_tcpd_dataset(
    data_path: Path,
    annotations_path: Path,
) -> TCPDChangePointDataset:
    """загружает ряд TCPD и сохраняет пять вариантов экспертной разметки

    индексы начинаются с нуля; технические границы 0 и n_obs - 1 исключаются из точек изменений
    искусственные даты нужны для общего формата таблицы и не означают реальные календарные даты
    """

    data_path = Path(data_path)
    annotations_path = Path(annotations_path)
    with data_path.open(encoding="utf-8") as stream:
        dataset = json.load(stream)
    with annotations_path.open(encoding="utf-8") as stream:
        all_annotations = json.load(stream)

    if dataset.get("n_dim") != 1:
        raise ValueError("TCPD adapter supports univariate series only")

    name = dataset.get("name")
    n_obs = dataset.get("n_obs")
    raw_time_indices = dataset.get("time", {}).get("index")
    raw_series = dataset.get("series")
    if not isinstance(name, str) or not name:
        raise ValueError("TCPD dataset name must be a non-empty string")
    if not isinstance(n_obs, int) or n_obs <= 0:
        raise ValueError("TCPD n_obs must be a positive integer")
    if not isinstance(raw_time_indices, list) or len(raw_time_indices) != n_obs:
        raise ValueError("TCPD time index length does not match n_obs")
    if not all(
        isinstance(index, int) and not isinstance(index, bool)
        for index in raw_time_indices
    ):
        raise ValueError("TCPD time indices must be integers")
    if any(
        current >= following
        for current, following in zip(raw_time_indices, raw_time_indices[1:])
    ):
        raise ValueError("TCPD time indices must be strictly increasing and unique")
    if not isinstance(raw_series, list) or len(raw_series) != 1:
        raise ValueError("TCPD dataset must contain one series")

    values = raw_series[0].get("raw")
    if not isinstance(values, list) or len(values) != n_obs:
        raise ValueError("TCPD value length does not match n_obs")
    numeric_values = pd.to_numeric(pd.Series(values), errors="coerce")
    if numeric_values.isna().any():
        raise ValueError("TCPD series contains non-numeric values")

    if not isinstance(all_annotations, dict):
        raise ValueError("TCPD annotations must be a JSON object")
    raw_annotations = all_annotations.get(name)
    if not isinstance(raw_annotations, dict) or len(raw_annotations) != 5:
        raise ValueError(f"TCPD series {name!r} must have five annotators")

    annotations: dict[str, tuple[int, ...]] = {}
    for annotator, points in raw_annotations.items():
        if not isinstance(annotator, str) or not isinstance(points, list):
            raise ValueError("TCPD annotations have an invalid structure")
        normalized_points = tuple(sorted(set(points)))
        if any(
            isinstance(point, bool)
            or not isinstance(point, int)
            or point < 0
            or point >= n_obs
            for point in normalized_points
        ):
            raise ValueError(f"TCPD annotator {annotator!r} has invalid indices")
        annotations[annotator] = tuple(
            point for point in normalized_points if 0 < point < n_obs - 1
        )

    time_indices = tuple(raw_time_indices)
    timestamps = pd.Timestamp("1970-01-01") + pd.to_timedelta(
        time_indices,
        unit="D",
    )
    data = pd.DataFrame(
        {
            "timestamp": timestamps,
            "value": numeric_values.astype(float).to_numpy(),
        }
    )
    return TCPDChangePointDataset(
        name=name,
        data=data,
        time_indices=time_indices,
        annotations=annotations,
    )


def _parse_nab_windows(
    raw_windows: object,
) -> tuple[tuple[pd.Timestamp, pd.Timestamp], ...]:
    if not isinstance(raw_windows, list):
        raise ValueError("NAB anomaly windows must be a list")

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for raw_window in raw_windows:
        if not isinstance(raw_window, list) or len(raw_window) != 2:
            raise ValueError("Each NAB anomaly window must contain two timestamps")
        try:
            parsed_window = [
                pd.to_datetime(value, errors="coerce") for value in raw_window
            ]
            start, end = (pd.Timestamp(value) for value in parsed_window)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "NAB anomaly windows contain mixed timezones; "
                "the strict adapter policy rejects them"
            ) from error
        if pd.isna(start) or pd.isna(end):
            raise ValueError("NAB anomaly windows must contain valid ordered dates")
        _validate_nab_timezone_consistency(
            (start, end),
            "NAB anomaly windows contain mixed timezones; "
            "the strict adapter policy rejects them",
        )
        if start > end:
            raise ValueError("NAB anomaly windows must contain valid ordered dates")
        windows.append((pd.Timestamp(start), pd.Timestamp(end)))
    return tuple(windows)


def _parse_nab_timestamps(values: pd.Series) -> pd.Series:
    """разбирает даты NAB без неявного преобразования, зависящего от версии pandas"""

    parsed: list[pd.Timestamp] = []
    for value in values:
        timestamp = pd.to_datetime(value, errors="coerce")
        parsed.append(pd.NaT if pd.isna(timestamp) else pd.Timestamp(timestamp))

    if any(pd.isna(timestamp) for timestamp in parsed):
        raise ValueError("NAB data contains invalid timestamps or values")
    _validate_nab_timezone_consistency(
        parsed,
        "NAB data contains mixed timezone timestamps; "
        "the strict adapter policy rejects them",
    )
    return pd.Series(parsed, index=values.index)


def _validate_nab_timezone_consistency(
    timestamps: Sequence[pd.Timestamp],
    error_message: str,
) -> None:
    timezone_names = {
        str(timestamp.tz) if timestamp.tz is not None else None
        for timestamp in timestamps
    }
    if len(timezone_names) > 1:
        raise ValueError(error_message)
