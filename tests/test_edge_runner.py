"""Tests for edge extraction runner."""
from pathlib import Path
import sys
import pytest
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.edge.runner import EdgeExtractionRunner


@pytest.fixture
def runner():
    tmpdir = tempfile.mkdtemp()
    r = EdgeExtractionRunner(data_dir=tmpdir)
    yield r


def test_edge_runner_imports():
    assert EdgeExtractionRunner is not None


def test_init_db(runner):
    db_path = runner.data_dir / "edge_store.db"
    assert db_path.exists()


def test_queue_document(runner):
    runner.queue_document("/path/to/doc.pdf")
    cursor = runner.conn.execute(
        "SELECT COUNT(*) FROM extraction_queue"
    )
    assert cursor.fetchone()[0] == 1


def test_process_queue_success(runner):
    runner.queue_document("/fake/doc.pdf")

    def fake_extract(path):
        return {"pages": 5, "text": "hello"}

    results = runner.process_queue(fake_extract)
    assert len(results) == 1
    assert results[0]["status"] == "completed"
    assert results[0]["result"]["pages"] == 5


def test_process_queue_failure(runner):
    runner.queue_document("/fake/doc.pdf")

    def fake_extract(path):
        raise ValueError("extraction failed")

    results = runner.process_queue(fake_extract)
    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert "extraction failed" in results[0]["error"]


def test_get_unsynced_results(runner):
    runner.queue_document("/fake/doc.pdf")

    def fake_extract(path):
        return {"text": "data"}

    runner.process_queue(fake_extract)
    unsynced = runner.get_unsynced_results()
    assert len(unsynced) == 1
    assert unsynced[0]["result"]["text"] == "data"


def test_mark_synced(runner):
    runner.queue_document("/fake/doc.pdf")

    def fake_extract(path):
        return {"text": "data"}

    runner.process_queue(fake_extract)
    unsynced = runner.get_unsynced_results()
    runner.mark_synced([unsynced[0]["id"]])
    remaining = runner.get_unsynced_results()
    assert len(remaining) == 0
