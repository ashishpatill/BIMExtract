"""Tests for quality monitoring pipeline metrics."""
from pathlib import Path
import sys
import time
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.monitoring.metrics import PipelineMetrics


def test_metrics_import():
    assert PipelineMetrics is not None


def test_metrics_init():
    m = PipelineMetrics()
    assert m.throughput == 0.0
    assert m.snapshot()["documents_processed"] == 0
    assert m.snapshot()["total_errors"] == 0


def test_increment_counter():
    m = PipelineMetrics()
    m.increment_counter("documents_processed", 5)
    assert m.snapshot()["documents_processed"] == 5


def test_throughput():
    m = PipelineMetrics()
    m.increment_counter("documents_processed", 10)
    tp = m.throughput
    assert tp > 0
    assert isinstance(tp, float)


def test_record_latency():
    m = PipelineMetrics()
    m.record_latency("extract", 0.5)
    m.record_latency("extract", 1.0)
    m.record_latency("extract", 2.0)
    p = m.get_latency_percentiles("extract")
    assert p["p50"] == 1.0
    assert p["p95"] == 2.0
    assert p["p99"] == 2.0


def test_latency_empty_stage():
    m = PipelineMetrics()
    p = m.get_latency_percentiles("nonexistent")
    assert p == {"p50": 0, "p95": 0, "p99": 0}


def test_record_embedding_quality():
    m = PipelineMetrics()
    m.record_embedding_quality(0.85)
    m.record_embedding_quality(0.92)
    snap = m.snapshot()
    assert snap["embedding_quality"]["count"] == 2
    assert snap["embedding_quality"]["mean"] == pytest.approx(0.885)


def test_record_error():
    m = PipelineMetrics()
    m.record_error("extract", "timeout")
    snap = m.snapshot()
    assert snap["total_errors"] == 1
    assert snap["error_rate"] > 0


def test_to_prometheus():
    m = PipelineMetrics()
    m.increment_counter("documents_processed", 100)
    m.record_latency("extract", 0.3)
    m.record_latency("extract", 0.7)
    m.record_error("extract", "timeout")
    output = m.to_prometheus()
    assert "# HELP pipeline_uptime_seconds" in output
    assert "# HELP pipeline_throughput" in output
    assert "# HELP pipeline_documents_processed_total" in output
    assert "# HELP pipeline_errors_total" in output
    assert "# HELP pipeline_error_rate" in output
    assert "pipeline_documents_processed_total 100" in output
    assert "pipeline_extract_latency_p50" in output
    assert "pipeline_extract_latency_p95" in output
    assert "pipeline_extract_latency_p99" in output
    assert "pipeline_errors_total 1" in output


def test_snapshot_structure():
    m = PipelineMetrics()
    snap = m.snapshot()
    assert "uptime_seconds" in snap
    assert "throughput_docs_per_sec" in snap
    assert "documents_processed" in snap
    assert "total_errors" in snap
    assert "error_rate" in snap
    assert "latency" in snap
    assert "embedding_quality" in snap
