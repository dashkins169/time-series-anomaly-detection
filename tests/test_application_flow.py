from io import BytesIO
from pathlib import Path
import sqlite3

import pytest

from app.main import app
from scripts.process_incoming import process_incoming_file


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "root_path", str(tmp_path))
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def test_upload_and_history(client):
    csv = Path("data/demo/mixed.csv").read_bytes()
    response = client.post("/upload", data={"file": (BytesIO(csv), "mixed.csv")})
    assert response.status_code == 200
    result = response.get_json()
    assert {"data", "anomalies", "change_points", "metadata"} <= result.keys()
    history = client.get("/history").get_json()
    assert len(history) == 1 and history[0][2] == "mixed.csv"
    assert client.get(f"/history/{history[0][0]}").get_json() == result
    assert client.get("/history/999").status_code == 404


def test_invalid_upload_does_not_save(client):
    response = client.post("/upload", data={"file": (BytesIO(b"date,value\n2024-01-01,3\n"), "invalid.csv")})
    assert response.status_code == 400
    assert client.get("/history").get_json() == []


def test_incoming_duplicate_and_bad_file(tmp_path):
    archive = tmp_path / "processed"
    archive.mkdir()
    database = tmp_path / "history.db"
    content = Path("data/demo/mixed.csv").read_bytes()
    first = tmp_path / "first.csv"
    first.write_bytes(content)
    assert process_incoming_file(first, database, archive)
    duplicate = tmp_path / "second.csv"
    duplicate.write_bytes(content)
    assert process_incoming_file(duplicate, database, archive)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM analysis_runs").fetchone()[0] == 1
    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"")
    assert not process_incoming_file(broken, database, archive)
    assert broken.exists()


def test_upload_size_limit(client):
    response = client.post("/upload", data={"file": (BytesIO(b"x" * (10 * 1024 * 1024 + 1)), "large.csv")})
    assert response.status_code == 413
    assert "10" in response.get_data(as_text=True)
