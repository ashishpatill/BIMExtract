"""FastAPI server tests for BIMExtract pipeline + research endpoints."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from server import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health_includes_system_checks(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "bimextract"
    assert "system" in body
    assert "poppler_available" in body["system"]
    assert "runtime" in body
    assert body["runtime"]["pipeline_mode"] in {"ultra", "skills"}


def test_metrics_prometheus(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "pipeline_uptime_seconds" in response.text


def test_skills_list(client: TestClient) -> None:
    response = client.get("/skills")
    assert response.status_code == 200
    skills = response.json()["skills"]
    names = {skill["name"] for skill in skills}
    assert "vlm_ingestion" in names


@patch("src.pipeline.ingest_runner.index_chunks")
def test_ingest_pipeline_includes_kv_cache(mock_index, client: TestClient) -> None:
    mock_index.return_value = {"status": "ok", "indexed": 1, "backend": "tantivy"}

    trigger = client.post(
        "/pipeline/ingest",
        json={"text_content": "Single chunk document for KV cache test."},
    )
    job_id = trigger.json()["job_id"]

    status = None
    for _ in range(30):
        poll = client.get(f"/pipeline/ingest/{job_id}/status")
        status = poll.json()
        if status["status"] in {"ready", "failed"}:
            break

    assert status["status"] == "ready"
    kv = (status.get("result") or {}).get("kv_cache") or {}
    assert len(kv.get("cached_states", [])) >= 1


@patch("src.pipeline.ingest_runner.index_chunks")
def test_ingest_pipeline_indexes_chunks(mock_index, client: TestClient) -> None:
    mock_index.return_value = {"status": "ok", "indexed": 2, "backend": "tantivy"}

    trigger = client.post(
        "/pipeline/ingest",
        json={
            "text_content": "Revenue grew in 2024.\nMargins improved significantly.",
            "index_to_bimindex": True,
        },
    )
    assert trigger.status_code == 200
    job_id = trigger.json()["job_id"]

    status = None
    for _ in range(30):
        poll = client.get(f"/pipeline/ingest/{job_id}/status")
        assert poll.status_code == 200
        status = poll.json()
        if status["status"] in {"ready", "completed", "failed", "error"}:
            break

    assert status is not None
    assert status["status"] == "ready"
    assert status["chunk_count"] >= 1
    mock_index.assert_called_once()


def test_ingest_accepts_file_url_alias(client: TestClient) -> None:
    with patch("server.run_ingest_pipeline") as mock_run:
        mock_run.return_value = {
            "chunks": [{"id": "n0", "content": "hello"}],
            "chunk_count": 1,
            "indexed": 0,
        }

        response = client.post(
            "/pipeline/ingest",
            json={"file_url": "https://example.com/report.pdf", "text_content": ""},
        )
        assert response.status_code == 200
        job_id = response.json()["job_id"]

        for _ in range(20):
            poll = client.get(f"/pipeline/ingest/{job_id}/status")
            if poll.json()["status"] in {"ready", "failed"}:
                break

        mock_run.assert_called_once()
        assert mock_run.call_args.kwargs["doc_path"] == "https://example.com/report.pdf"


def test_page_index_pipeline_completes(client: TestClient) -> None:
    trigger = client.post(
        "/pipeline/page-index",
        json={"text_content": "Alpha\nBeta\nGamma"},
    )
    job_id = trigger.json()["job_id"]

    status = None
    for _ in range(20):
        poll = client.get(f"/pipeline/page-index/{job_id}/status")
        status = poll.json()
        if status["status"] in {"completed", "failed"}:
            break

    assert status["status"] == "completed"
    assert status["chunk_count"] is None or status["chunk_count"] >= 0


def test_pipeline_status_404_for_unknown_job(client: TestClient) -> None:
    response = client.get("/pipeline/ingest/does-not-exist/status")
    assert response.status_code == 404


def test_slt_parser_endpoint(client: TestClient) -> None:
    response = client.post(
        "/parsers/parse",
        json={"text": 'document "report.pdf"\n  section level=1 "Intro"\n    text "Revenue grew."'},
    )
    assert response.status_code == 200
    assert response.json()["format"] == "slt"
