"""запуск эксперимента на реальных данных с параметрами, выбранными на синтетических"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.real_experiments import (  # noqa: E402
    SYNTHETIC_SELECTED_RESULTS_DIRECTORY,
    real_synthetic_selected_v1,
    run_real_benchmark,
    save_reproducible_real_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the deterministic 3-NAB/10-TCPD benchmark with parameters "
            "selected only on synthetic tuning data."
        )
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace only the versioned real_synthetic_selected result files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = real_synthetic_selected_v1()
    result = run_real_benchmark(config=config)
    paths = save_reproducible_real_benchmark(
        result,
        SYNTHETIC_SELECTED_RESULTS_DIRECTORY,
        overwrite=args.overwrite,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
