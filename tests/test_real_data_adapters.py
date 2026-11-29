import json
from pathlib import Path

import pandas as pd
import pytest

from app.analysis.real_data_adapters import (
    load_nab_dataset,
    load_tcpd_dataset,
)


def test_load_nab_dataset_maps_inclusive_windows_to_indices(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "example.csv"
    data_path.write_text(
        "timestamp,value\n"
        "2024-01-01 00:00:00,1\n"
        "2024-01-01 01:00:00,2\n"
        "2024-01-01 02:00:00,3\n"
        "2024-01-01 03:00:00,4\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "demo/example.csv": [
                    ["2024-01-01 01:00:00", "2024-01-01 02:00:00"]
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_nab_dataset(
        data_path,
        labels_path,
        series_key="demo/example.csv",
    )

    assert loaded.name == "example"
    assert list(loaded.data.columns) == ["timestamp", "value"]
    assert loaded.anomaly_indices == (1, 2)
    assert loaded.anomaly_windows == (
        (pd.Timestamp("2024-01-01 01:00:00"), pd.Timestamp("2024-01-01 02:00:00")),
    )


def test_load_nab_dataset_requires_labels_for_selected_series(tmp_path: Path) -> None:
    data_path = tmp_path / "example.csv"
    data_path.write_text(
        "timestamp,value\n2024-01-01 00:00:00,1\n", encoding="utf-8"
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps({}), encoding="utf-8")

    with pytest.raises(ValueError, match="do not contain"):
        load_nab_dataset(data_path, labels_path, series_key="missing/example.csv")


def test_load_nab_dataset_indices_are_in_raw_row_space_with_duplicates(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "example.csv"
    data_path.write_text(
        "timestamp,value\n"
        "2024-01-01 00:00:00,1\n"
        "2024-01-01 00:00:00,2\n"
        "2024-01-01 01:00:00,1\n"
        "2024-01-01 02:00:00,20\n"
        "2024-01-01 03:00:00,1\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "demo/example.csv": [
                    ["2024-01-01 00:00:00", "2024-01-01 01:00:00"]
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_nab_dataset(
        data_path,
        labels_path,
        series_key="demo/example.csv",
    )

    assert len(loaded.data) == 5
    assert loaded.anomaly_indices == (0, 1, 2)


def test_load_nab_dataset_rejects_mixed_timezone_data(tmp_path: Path) -> None:
    data_path = tmp_path / "example.csv"
    data_path.write_text(
        "timestamp,value\n"
        "2024-01-01 00:00:00+03:00,1\n"
        "2023-12-31 23:00:00+02:00,2\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "demo/example.csv": [
                    ["2024-01-01 00:00:00+03:00", "2024-01-01 00:00:00+03:00"]
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="mixed timezone"):
        load_nab_dataset(data_path, labels_path, series_key="demo/example.csv")


def test_load_nab_dataset_rejects_mixed_timezone_windows(tmp_path: Path) -> None:
    data_path = tmp_path / "example.csv"
    data_path.write_text(
        "timestamp,value\n2024-01-01 00:00:00,1\n",
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "demo/example.csv": [
                    [
                        "2024-01-01 00:00:00+03:00",
                        "2023-12-31 23:00:00+02:00",
                    ]
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="mixed timezones"):
        load_nab_dataset(data_path, labels_path, series_key="demo/example.csv")


def test_load_tcpd_dataset_preserves_zero_based_five_annotator_labels(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "demo.json"
    data_path.write_text(
        json.dumps(
            {
                "name": "demo",
                "n_obs": 4,
                "n_dim": 1,
                "time": {"index": [0, 1, 2, 3]},
                "series": [{"label": "V1", "type": "float", "raw": [1, 2, 3, 4]}],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "demo": {
                    "6": [2, 1],
                    "7": [],
                    "8": [2],
                    "9": [1],
                    "10": [3],
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_tcpd_dataset(data_path, annotations_path)

    assert loaded.name == "demo"
    assert loaded.time_indices == (0, 1, 2, 3)
    assert loaded.annotations == {
        "6": (1, 2),
        "7": (),
        "8": (2,),
        "9": (1,),
        "10": (),
    }
    assert loaded.data["timestamp"].iloc[0] == pd.Timestamp("1970-01-01")
    assert loaded.data["value"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_load_tcpd_dataset_rejects_annotation_outside_series(tmp_path: Path) -> None:
    data_path = tmp_path / "demo.json"
    data_path.write_text(
        json.dumps(
            {
                "name": "demo",
                "n_obs": 2,
                "n_dim": 1,
                "time": {"index": [0, 1]},
                "series": [{"raw": [1, 2]}],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "demo": {
                    "6": [2],
                    "7": [],
                    "8": [],
                    "9": [],
                    "10": [],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid indices"):
        load_tcpd_dataset(data_path, annotations_path)


@pytest.mark.parametrize("time_indices", ([0, 2, 1], [0, 1, 1]))
def test_load_tcpd_dataset_rejects_non_monotonic_or_duplicate_time_indices(
    tmp_path: Path,
    time_indices: list[int],
) -> None:
    data_path = tmp_path / "demo.json"
    data_path.write_text(
        json.dumps(
            {
                "name": "demo",
                "n_obs": 3,
                "n_dim": 1,
                "time": {"index": time_indices},
                "series": [{"raw": [1, 2, 3]}],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "demo": {
                    "6": [],
                    "7": [],
                    "8": [],
                    "9": [],
                    "10": [],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        load_tcpd_dataset(data_path, annotations_path)


def test_load_tcpd_dataset_removes_tcpd_endpoint_annotations(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "demo.json"
    data_path.write_text(
        json.dumps(
            {
                "name": "demo",
                "n_obs": 4,
                "n_dim": 1,
                "time": {"index": [0, 1, 2, 3]},
                "series": [{"raw": [1, 2, 3, 4]}],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "demo": {
                    "6": [0, 1, 3],
                    "7": [0, 3],
                    "8": [],
                    "9": [2],
                    "10": [0, 2, 3],
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_tcpd_dataset(data_path, annotations_path)

    assert loaded.annotations == {
        "6": (1,),
        "7": (),
        "8": (),
        "9": (2,),
        "10": (2,),
    }
