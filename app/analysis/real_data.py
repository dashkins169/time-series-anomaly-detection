"""Download and validate the small real-data benchmark profile.

The module deliberately keeps data acquisition separate from detectors.  The
downloaded files are external inputs; the analysis code should only consume
validated files from ``data/external``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "external"

NAB_BASE_URL = "https://raw.githubusercontent.com/numenta/NAB/master"
TCPD_BASE_URL = "https://raw.githubusercontent.com/alan-turing-institute/TCPD/master"

NAB_SERIES = (
    "ambient_temperature_system_failure.csv",
    "machine_temperature_system_failure.csv",
    "ec2_request_latency_system_failure.csv",
)

TCPD_SERIES = (
    "bank",
    "jfk_passengers",
    "brent_spot",
    "centralia",
    "co2_canada",
    "construction",
    "gdp_argentina",
    "gdp_croatia",
    "nile",
    "well_log",
)


@dataclass(frozen=True)
class DownloadSpec:
    """Describe one externally downloaded file."""

    source: str
    relative_path: str
    url: str


def build_download_plan(destination: Path = DEFAULT_DESTINATION) -> tuple[DownloadSpec, ...]:
    """Return the selected minimal-profile files.

    ``destination`` is used to construct local paths only; URLs remain fixed
    official raw-file URLs so that the experiment is reproducible.
    """

    del destination  # The relative paths are intentionally independent of it.

    plan = [
        DownloadSpec(
            source="NAB",
            relative_path="nab/labels/combined_windows.json",
            url=f"{NAB_BASE_URL}/labels/combined_windows.json",
        )
    ]
    plan.extend(
        DownloadSpec(
            source="NAB",
            relative_path=f"nab/realKnownCause/{filename}",
            url=f"{NAB_BASE_URL}/data/realKnownCause/{filename}",
        )
        for filename in NAB_SERIES
    )
    plan.append(
        DownloadSpec(
            source="TCPD",
            relative_path="tcpd/annotations.json",
            url=f"{TCPD_BASE_URL}/annotations.json",
        )
    )
    plan.extend(
        DownloadSpec(
            source="TCPD",
            relative_path=f"tcpd/datasets/{name}/{name}.json",
            url=f"{TCPD_BASE_URL}/datasets/{name}/{name}.json",
        )
        for name in TCPD_SERIES
    )
    return tuple(plan)


def download_datasets(
    destination: Path = DEFAULT_DESTINATION,
    *,
    overwrite: bool = False,
    timeout: int = 60,
) -> tuple[Path, ...]:
    """Download and validate the selected files.

    Files are first written to a temporary file in the target directory and
    moved into place only after the download finishes.  This prevents a
    network interruption from leaving a partial dataset that looks complete.
    Existing files are reused unless ``overwrite=True`` is requested.
    """

    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")

    destination = Path(destination)
    downloaded: list[Path] = []
    for spec in build_download_plan(destination):
        target = destination / spec.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)

        if not overwrite and target.exists():
            validate_download(target, spec)
            downloaded.append(target)
            continue

        with urlopen(spec.url, timeout=timeout) as response:
            payload = response.read()

        with NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)

        try:
            validate_download(temporary_path, spec)
            temporary_path.replace(target)
        finally:
            temporary_path.unlink(missing_ok=True)
        downloaded.append(target)

    return tuple(downloaded)


def validate_download(path: Path, spec: DownloadSpec) -> None:
    """Validate one downloaded file against its expected source format."""

    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Downloaded file is empty or missing: {path}")

    if spec.source == "NAB":
        if spec.relative_path.endswith(".csv"):
            _validate_nab_csv(path)
        else:
            _validate_nab_labels(path)
        return

    if spec.source == "TCPD":
        if Path(spec.relative_path).name == "annotations.json":
            _validate_tcpd_annotations(path)
        else:
            _validate_tcpd_series(path)
        return

    raise ValueError(f"Unknown data source: {spec.source}")


def _validate_nab_csv(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != ["timestamp", "value"]:
            raise ValueError(f"Unexpected NAB CSV header in {path}: {header}")
        if next(reader, None) is None:
            raise ValueError(f"NAB CSV contains no observations: {path}")


def _validate_nab_labels(path: Path) -> None:
    with path.open(encoding="utf-8") as stream:
        labels = json.load(stream)
    if not isinstance(labels, dict):
        raise ValueError("NAB labels must be a JSON object")


def _validate_tcpd_annotations(path: Path) -> None:
    with path.open(encoding="utf-8") as stream:
        annotations = json.load(stream)
    if not isinstance(annotations, dict):
        raise ValueError("TCPD annotations must be a JSON object")

    selected = set(TCPD_SERIES)
    missing = selected.difference(annotations)
    if missing:
        raise ValueError(f"TCPD annotations miss selected series: {sorted(missing)}")
    for series_name in selected:
        annotators = annotations[series_name]
        if not isinstance(annotators, dict) or len(annotators) != 5:
            raise ValueError(
                f"TCPD series {series_name!r} must have five annotators"
            )


def _validate_tcpd_series(path: Path) -> None:
    with path.open(encoding="utf-8") as stream:
        dataset = json.load(stream)

    if dataset.get("n_dim") != 1:
        raise ValueError(f"TCPD series must be univariate: {path}")

    n_obs = dataset.get("n_obs")
    time_index = dataset.get("time", {}).get("index")
    series = dataset.get("series")
    if not isinstance(n_obs, int) or n_obs <= 0:
        raise ValueError(f"Invalid TCPD observation count: {path}")
    if not isinstance(time_index, list) or len(time_index) != n_obs:
        raise ValueError(f"TCPD time index length mismatch: {path}")
    if not isinstance(series, list) or len(series) != 1:
        raise ValueError(f"TCPD series payload must contain one variable: {path}")
    values = series[0].get("raw")
    if not isinstance(values, list) or len(values) != n_obs:
        raise ValueError(f"TCPD value length mismatch: {path}")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the minimal real-data benchmark profile."
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help="Directory where external datasets will be stored.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload files that already exist.",
    )
    parser.add_argument("--timeout", type=int, default=60)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line downloader."""

    arguments = _parse_args(sys.argv[1:] if argv is None else argv)
    paths = download_datasets(
        arguments.destination,
        overwrite=arguments.overwrite,
        timeout=arguments.timeout,
    )
    print(f"Validated {len(paths)} files in {arguments.destination}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI usage.
    raise SystemExit(main())
