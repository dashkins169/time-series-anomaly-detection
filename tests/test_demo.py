"""проверки воспроизводимой демонстрации в терминале"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_demo_script_runs_and_shows_success_and_structured_error() -> None:
    """демонстрация должна показывать результат и формат ошибки"""

    completed = subprocess.run(
        [sys.executable, "scripts/run_demo.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "=== Analysis result ===" in completed.stdout
    assert "=== Analysis result (quality) ===" in completed.stdout
    assert "=== Profile comparison ===" in completed.stdout
    assert '"same_input": true' in completed.stdout
    assert '"profile": "fast"' in completed.stdout
    assert '"profile": "quality"' in completed.stdout
    assert '"change_points"' in completed.stdout
    assert "=== Quality missing-value error ===" in completed.stdout
    assert '"code": "INVALID_VALUES"' in completed.stdout
    assert "=== Structured input error ===" in completed.stdout
    assert '"code": "INVALID_TIMESTAMP"' in completed.stdout
