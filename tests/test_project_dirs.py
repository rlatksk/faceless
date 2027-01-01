"""Render directory collisions must never overwrite paid work."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import app


def test_same_second_keeps_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "PROJECTS_DIR", str(tmp_path))
    timestamp = "2026-09-19_215216"
    first_id, first_dir = app._create_project_dir(timestamp)
    assert first_id == timestamp
    manifest = Path(first_dir) / "project.json"
    manifest.write_text('{"status": "completed"}')
    (tmp_path / f"{timestamp}_0001").mkdir()

    next_id, next_dir = app._create_project_dir(timestamp)
    assert next_id == f"{timestamp}_0002"
    assert Path(next_dir) == tmp_path / next_id
    assert not list(Path(next_dir).iterdir())
    assert manifest.read_text() == '{"status": "completed"}'


def test_simultaneous_renders_get_distinct_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "PROJECTS_DIR", str(tmp_path))
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(app._create_project_dir, ["2026-09-19_215216"] * 16))

    assert len({project_id for project_id, _ in runs}) == 16
    for project_id, directory in runs:
        assert Path(directory) == tmp_path / project_id
        assert Path(directory).is_dir()
