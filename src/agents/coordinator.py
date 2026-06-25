"""MDocAgent coordinator.

Decomposes a query into typed subtasks, dispatches each to the matching worker
agent over a :class:`MessageBus`, and fuses the worker results into a final
answer with a full transcript.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agents.messages import AgentMessage, MessageBus
from src.agents.workers import WorkerAgent, WorkerResult, default_workers

_TASK_TYPE_TO_WORKER = {
    "summarize": "summarizer",
    "compare": "comparer",
    "extract": "extractor",
}


@dataclass
class Subtask:
    """A unit of work decomposed from a user query."""

    id: str
    description: str
    task_type: str  # summarize | compare | extract
    query: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "task_type": self.task_type,
            "query": self.query,
        }


class MDocCoordinator:
    """Decompose -> dispatch (via message bus) -> fuse."""

    def __init__(self, workers: list[WorkerAgent] | None = None):
        self.workers = workers or default_workers()
        self.bus = MessageBus()
        for worker in self.workers:
            self.bus.register(worker.name, worker.as_bus_handler())

    # --- decomposition ---

    def decompose(self, query: str) -> list[Subtask]:
        """Split ``query`` into typed subtasks based on intent heuristics."""
        q = (query or "").strip().lower()
        subtasks: list[Subtask] = []

        if any(w in q for w in ("compare", "versus", " vs ", "difference between")):
            subtasks.append(Subtask("st_1", "Extract relevant facts", "extract", query))
            subtasks.append(Subtask("st_2", "Identify comparison points", "compare", query))
            subtasks.append(Subtask("st_3", "Summarise the comparison", "summarize", query))
        elif any(w in q for w in ("summarize", "summary", "overview", "describe", "explain")):
            subtasks.append(Subtask("st_1", "Summarise the context", "summarize", query))
        elif q.startswith(("what", "when", "who", "where", "which", "how many", "how much")):
            subtasks.append(Subtask("st_1", "Extract the specific fact", "extract", query))
        else:
            # complex/default: extract then summarise
            subtasks.append(Subtask("st_1", "Extract relevant facts", "extract", query))
            subtasks.append(Subtask("st_2", "Summarise findings", "summarize", query))

        return subtasks

    # --- dispatch ---

    def dispatch(
        self,
        subtasks: list[Subtask],
        context: str | list[dict[str, Any]],
    ) -> list[WorkerResult]:
        """Route each subtask to its worker over the message bus and collect results."""
        results: list[WorkerResult] = []
        for subtask in subtasks:
            worker_name = _TASK_TYPE_TO_WORKER.get(subtask.task_type)
            if worker_name is None or worker_name not in {w.name for w in self.workers}:
                results.append(
                    WorkerResult(
                        worker_name="coordinator",
                        subtask_id=subtask.id,
                        task_type=subtask.task_type,
                        content=f"No worker registered for task type '{subtask.task_type}'.",
                        confidence=0.0,
                    )
                )
                continue
            reply = self.bus.send(
                AgentMessage(
                    sender="coordinator",
                    receiver=worker_name,
                    content={"subtask": subtask.to_dict(), "context": context},
                    msg_type="query",
                    subtask_id=subtask.id,
                )
            )
            if reply is None or not isinstance(reply.content, dict):
                results.append(
                    WorkerResult(
                        worker_name=worker_name,
                        subtask_id=subtask.id,
                        task_type=subtask.task_type,
                        content="Worker returned no result.",
                        confidence=0.0,
                    )
                )
                continue
            results.append(WorkerResult(**reply.content))
        return results

    # --- fusion ---

    def fuse(self, results: list[WorkerResult], query: str) -> str:
        """Merge worker results into a single grounded answer string."""
        if not results:
            return "No answer could be synthesized."
        parts: list[str] = []
        for result in results:
            label = result.task_type.upper()
            parts.append(f"[{label}] {result.content}")
        return "\n".join(parts)

    # --- full pipeline ---

    def run(
        self,
        query: str,
        context: str | list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute the full decompose -> dispatch -> fuse pipeline."""
        subtasks = self.decompose(query)
        results = self.dispatch(subtasks, context)
        answer = self.fuse(results, query)
        return {
            "query": query,
            "subtasks": [s.to_dict() for s in subtasks],
            "results": [r.to_dict() for r in results],
            "answer": answer,
            "transcript": self.bus.transcript(),
            "avg_confidence": (
                sum(r.confidence for r in results) / len(results) if results else 0.0
            ),
        }
