"""Quality monitoring metrics for extraction pipeline."""

import time
import json
from pathlib import Path
from collections import defaultdict
from typing import Optional


class PipelineMetrics:
    """Collects and exposes pipeline performance metrics."""

    def __init__(self):
        self._metrics = defaultdict(list)
        self._counters = defaultdict(int)
        self._start_time = time.time()

    def record_latency(self, stage: str, seconds: float):
        self._metrics[f"{stage}_latency"].append(seconds)

    def increment_counter(self, name: str, value: int = 1):
        self._counters[name] += value

    def record_embedding_quality(self, score: float):
        self._metrics["embedding_quality"].append(score)

    def record_error(self, stage: str, error_type: str):
        self._metrics["errors"].append({
            "stage": stage,
            "type": error_type,
            "timestamp": time.time(),
        })
        self.increment_counter(f"{stage}_errors")

    @property
    def throughput(self) -> float:
        """Documents processed per second."""
        elapsed = time.time() - self._start_time
        if elapsed == 0:
            return 0.0
        return self._counters.get("documents_processed", 0) / elapsed

    def get_latency_percentiles(self, stage: str) -> dict:
        """Get P50/P95/P99 latency for a stage."""
        values = sorted(self._metrics.get(f"{stage}_latency", []))
        if not values:
            return {"p50": 0, "p95": 0, "p99": 0}
        n = len(values)
        return {
            "p50": values[int(n * 0.50)],
            "p95": values[int(n * 0.95)],
            "p99": values[int(n * 0.99)],
        }

    def snapshot(self) -> dict:
        """Get current metrics snapshot."""
        stages = set()
        for key in self._metrics:
            if key.endswith("_latency"):
                stages.add(key.replace("_latency", ""))
        errors_list = self._metrics.get("errors", [])

        return {
            "uptime_seconds": time.time() - self._start_time,
            "throughput_docs_per_sec": self.throughput,
            "documents_processed": self._counters.get("documents_processed", 0),
            "total_errors": len(errors_list),
            "error_rate": len(errors_list) / max(self._counters.get("documents_processed", 1), 1),
            "latency": {s: self.get_latency_percentiles(s) for s in stages},
            "embedding_quality": {
                "mean": sum(self._metrics.get("embedding_quality", [0])) / max(len(self._metrics.get("embedding_quality", [])), 1),
                "count": len(self._metrics.get("embedding_quality", [])),
            },
        }

    def to_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        snap = self.snapshot()
        lines = [
            "# HELP pipeline_uptime_seconds Pipeline uptime",
            f"pipeline_uptime_seconds {snap['uptime_seconds']}",
            "# HELP pipeline_throughput Documents processed per second",
            f"pipeline_throughput {snap['throughput_docs_per_sec']}",
            "# HELP pipeline_documents_processed_total Total documents processed",
            f"pipeline_documents_processed_total {snap['documents_processed']}",
            "# HELP pipeline_errors_total Total pipeline errors",
            f"pipeline_errors_total {snap['total_errors']}",
            "# HELP pipeline_error_rate Error rate",
            f"pipeline_error_rate {snap['error_rate']}",
        ]
        for stage, latencies in snap.get("latency", {}).items():
            for percentile, value in latencies.items():
                lines.append(f"# HELP pipeline_{stage}_latency_{percentile} {stage} latency {percentile}")
                lines.append(f"pipeline_{stage}_latency_{percentile} {value}")
        return "\n".join(lines)
