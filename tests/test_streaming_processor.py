"""Tests for streaming processor."""
from pathlib import Path
import sys
import pytest
import tempfile
import asyncio

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.streaming.processor import (
    StreamingProcessor,
    WebSocketNotifier,
    ProcessingEvent,
)


def test_processing_event():
    event = ProcessingEvent(
        event_type="received",
        document_id="test",
        page_number=1,
        progress=0.1,
        data={"key": "val"},
        timestamp=100.0,
    )
    assert event.event_type == "received"
    assert event.document_id == "test"
    assert event.page_number == 1
    assert event.progress == 0.1
    assert event.data == {"key": "val"}
    assert event.timestamp == 100.0


def test_websocket_notifier_register():
    notifier = WebSocketNotifier()
    async def fake_cb(event):
        pass
    notifier.register(fake_cb)
    assert len(notifier._clients) == 1


def test_websocket_notifier_unregister():
    notifier = WebSocketNotifier()
    async def fake_cb(event):
        pass
    notifier.register(fake_cb)
    notifier.unregister(fake_cb)
    assert len(notifier._clients) == 0


@pytest.mark.asyncio
async def test_streaming_processor_process():
    tmpdir = tempfile.mkdtemp()

    # Create a fake document
    doc_path = Path(tmpdir) / "test_doc.pdf"
    doc_path.write_text("fake pdf content")

    output_dir = Path(tmpdir) / "output"

    events = []

    async def collector(event):
        events.append(event)

    notifier = WebSocketNotifier()
    notifier.register(collector)

    processor = StreamingProcessor(notifier=notifier)

    async def extract_page(doc_path, page_num):
        await asyncio.sleep(0.01)
        return {"page": page_num, "text": f"content of page {page_num}"}

    result = await processor.process_document(
        str(doc_path), extract_page, str(output_dir)
    )

    assert result["document_id"] == "test_doc"
    assert result["total_pages"] == 10
    assert len(result["pages"]) == 10
    assert result["pages"][0]["page"] == 1

    # Check output file
    result_file = output_dir / "test_doc_result.json"
    assert result_file.exists()

    # Check events
    assert len(events) == 12  # 1 received + 10 page_done + 1 completed
    assert events[0].event_type == "received"
    assert events[-1].event_type == "completed"


@pytest.mark.asyncio
async def test_streaming_processor_failure():
    tmpdir = tempfile.mkdtemp()
    doc_path = Path(tmpdir) / "fail_doc.pdf"
    doc_path.write_text("fake")

    output_dir = Path(tmpdir) / "output"
    notifier = WebSocketNotifier()
    processor = StreamingProcessor(notifier=notifier)

    async def failing_extract(doc_path, page_num):
        if page_num == 3:
            raise ValueError("page 3 error")
        await asyncio.sleep(0.01)
        return {"page": page_num, "text": "ok"}

    result = await processor.process_document(
        str(doc_path), failing_extract, str(output_dir)
    )

    assert result["status"] == "failed"
    assert "page 3 error" in result["error"]
