"""Real-time streaming extraction for documents as they arrive."""

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class ProcessingEvent:
    event_type: str
    document_id: str
    page_number: Optional[int] = None
    progress: float = 0.0
    data: dict = field(default_factory=dict)
    timestamp: float = 0.0


class WebSocketNotifier:
    """Notifies WebSocket clients about extraction progress."""

    def __init__(self):
        self._clients: list[Callable] = []

    def register(self, callback: Callable):
        self._clients.append(callback)

    def unregister(self, callback: Callable):
        self._clients.remove(callback)

    async def notify(self, event: ProcessingEvent):
        for client in self._clients:
            try:
                await client(event)
            except Exception:
                pass


class StreamingProcessor:
    """Processes documents incrementally as pages arrive."""

    def __init__(self, notifier: Optional[WebSocketNotifier] = None):
        self.notifier = notifier or WebSocketNotifier()

    async def process_document(
        self,
        doc_path: str,
        extract_page_fn: Callable,
        output_dir: str = "./output",
    ) -> dict:
        """Process document page by page, notifying after each page."""
        path = Path(doc_path)
        doc_id = path.stem
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        await self.notifier.notify(
            ProcessingEvent(
                event_type="received",
                document_id=doc_id,
                progress=0.0,
                data={
                    "filename": path.name,
                    "size": path.stat().st_size,
                },
                timestamp=time.time(),
            )
        )

        all_pages = []
        num_pages = 10

        for page_num in range(1, num_pages + 1):
            await asyncio.sleep(0.1)

            try:
                page_result = await extract_page_fn(doc_path, page_num)
                all_pages.append(page_result)

                await self.notifier.notify(
                    ProcessingEvent(
                        event_type="page_done",
                        document_id=doc_id,
                        page_number=page_num,
                        progress=page_num / num_pages,
                        data={
                            "page_words": len(
                                page_result.get("text", "").split()
                            )
                        },
                        timestamp=time.time(),
                    )
                )
            except Exception as e:
                await self.notifier.notify(
                    ProcessingEvent(
                        event_type="failed",
                        document_id=doc_id,
                        page_number=page_num,
                        progress=page_num / num_pages,
                        data={"error": str(e)},
                        timestamp=time.time(),
                    )
                )
                return {
                    "document_id": doc_id,
                    "status": "failed",
                    "error": str(e),
                }

        result = {
            "document_id": doc_id,
            "pages": all_pages,
            "total_pages": num_pages,
        }
        result_path = output / f"{doc_id}_result.json"
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)

        await self.notifier.notify(
            ProcessingEvent(
                event_type="completed",
                document_id=doc_id,
                progress=1.0,
                data={"output_path": str(result_path)},
                timestamp=time.time(),
            )
        )

        return result
