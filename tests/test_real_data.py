from pathlib import Path

import pytest

from app.analysis.real_data import (
    TCPD_SERIES,
    DownloadSpec,
    _validate_tcpd_annotations,
    _validate_tcpd_series,
    build_download_plan,
    validate_download,
)


def test_minimal_download_plan_contains_selected_sources() -> None:
    plan = build_download_plan(Path("data/external"))

    nab_files = [item for item in plan if item.source == "NAB"]
    tcpd_files = [item for item in plan if item.source == "TCPD"]

    assert len(nab_files) == 4  # Three series and one labels file.
    assert len(tcpd_files) == 11  # Ten series and one annotations file.
    assert {item.relative_path for item in tcpd_files} >= {
        "tcpd/annotations.json",
        *{f"tcpd/datasets/{name}/{name}.json" for name in TCPD_SERIES},
    }


def test_tcpd_series_validator_accepts_univariate_payload(tmp_path: Path) -> None:
    path = tmp_path / "series.json"
    path.write_text(
        '{"n_obs": 2, "n_dim": 1, "time": {"index": [0, 1]}, '
        '"series": [{"raw": [1.0, 2.0]}]}',
        encoding="utf-8",
    )

    _validate_tcpd_series(path)


def test_tcpd_series_validator_rejects_multivariate_payload(tmp_path: Path) -> None:
    path = tmp_path / "series.json"
    path.write_text(
        '{"n_obs": 2, "n_dim": 2, "time": {"index": [0, 1]}, '
        '"series": [{"raw": [1.0, 2.0]}]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="univariate"):
        _validate_tcpd_series(path)


def test_tcpd_annotations_require_five_annotators(tmp_path: Path) -> None:
    path = tmp_path / "annotations.json"
    annotations = {
        name: {str(index): [] for index in range(5)} for name in TCPD_SERIES
    }
    path.write_text(__import__("json").dumps(annotations), encoding="utf-8")

    _validate_tcpd_annotations(path)

    annotations[TCPD_SERIES[0]].pop("0")
    path.write_text(__import__("json").dumps(annotations), encoding="utf-8")
    with pytest.raises(ValueError, match="five annotators"):
        _validate_tcpd_annotations(path)


def test_download_spec_is_immutable() -> None:
    spec = DownloadSpec("TCPD", "series.json", "https://example.test/series.json")

    with pytest.raises(AttributeError):
        spec.source = "NAB"  # type: ignore[misc]


def test_nab_csv_validation_uses_spec_path_not_temporary_suffix(
    tmp_path: Path,
) -> None:
    path = tmp_path / ".temporary-file-without-extension"
    path.write_text("timestamp,value\n2024-01-01T00:00:00,1.0\n", encoding="utf-8")
    spec = DownloadSpec(
        "NAB",
        "nab/realKnownCause/example.csv",
        "https://example.test/example.csv",
    )

    validate_download(path, spec)


def test_tcpd_annotations_validation_uses_spec_path_not_temporary_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / ".temporary-annotations-file"
    annotations = {
        name: {str(index): [] for index in range(5)} for name in TCPD_SERIES
    }
    path.write_text(__import__("json").dumps(annotations), encoding="utf-8")
    spec = DownloadSpec(
        "TCPD",
        "tcpd/annotations.json",
        "https://example.test/annotations.json",
    )

    validate_download(path, spec)
