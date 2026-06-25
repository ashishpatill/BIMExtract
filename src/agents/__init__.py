"""MDocAgent: multi-agent document QA with a coordinator and 3 worker agents.

The coordinator decomposes a query into subtasks, dispatches each to the
matching worker (summarizer / comparer / extractor) over a message bus, and
fuses the worker results into a final answer.
"""

from src.agents.coordinator import MDocCoordinator, Subtask
from src.agents.messages import AgentMessage, MessageBus
from src.agents.workers import (
    ComparerWorker,
    ExtractorWorker,
    SummarizerWorker,
    WorkerAgent,
    WorkerResult,
    default_workers,
)

__all__ = [
    "AgentMessage",
    "MessageBus",
    "Subtask",
    "WorkerAgent",
    "WorkerResult",
    "SummarizerWorker",
    "ComparerWorker",
    "ExtractorWorker",
    "default_workers",
    "MDocCoordinator",
]
