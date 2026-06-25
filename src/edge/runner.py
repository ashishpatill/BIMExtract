"""Edge computing support for running extraction on resource-constrained devices."""

import json
import sqlite3
from pathlib import Path
from typing import Optional


class EdgeExtractionRunner:
    """Runs extraction on edge devices with offline support."""

    def __init__(self, data_dir: str = "./edge_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        self.conn = sqlite3.connect(
            str(self.data_dir / "edge_store.db")
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS extraction_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_path TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                result TEXT,
                synced INTEGER DEFAULT 0
            )
        """
        )
        self.conn.commit()

    def queue_document(self, doc_path: str):
        """Add document to extraction queue (works offline)."""
        self.conn.execute(
            "INSERT INTO extraction_queue (doc_path) VALUES (?)",
            (doc_path,),
        )
        self.conn.commit()

    def process_queue(self, extract_fn) -> list[dict]:
        """Process all pending extraction jobs."""
        cursor = self.conn.execute(
            "SELECT id, doc_path FROM extraction_queue WHERE status = 'pending'"
        )
        results = []
        for row in cursor.fetchall():
            job_id, doc_path = row
            try:
                result = extract_fn(doc_path)
                self.conn.execute(
                    "UPDATE extraction_queue SET status = 'completed', result = ? WHERE id = ?",
                    (json.dumps(result), job_id),
                )
                results.append(
                    {
                        "id": job_id,
                        "doc_path": doc_path,
                        "status": "completed",
                        "result": result,
                    }
                )
            except Exception as e:
                self.conn.execute(
                    "UPDATE extraction_queue SET status = 'failed' WHERE id = ?",
                    (job_id,),
                )
                results.append(
                    {
                        "id": job_id,
                        "doc_path": doc_path,
                        "status": "failed",
                        "error": str(e),
                    }
                )
        self.conn.commit()
        return results

    def get_unsynced_results(self) -> list[dict]:
        """Get completed results that haven't been synced to cloud."""
        cursor = self.conn.execute(
            "SELECT id, doc_path, result FROM extraction_queue WHERE synced = 0 AND status = 'completed'"
        )
        return [
            {"id": r[0], "doc_path": r[1], "result": json.loads(r[2])}
            for r in cursor.fetchall()
        ]

    def mark_synced(self, job_ids: list[int]):
        """Mark jobs as synced to cloud."""
        for jid in job_ids:
            self.conn.execute(
                "UPDATE extraction_queue SET synced = 1 WHERE id = ?",
                (jid,),
            )
        self.conn.commit()
