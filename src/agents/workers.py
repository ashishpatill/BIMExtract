"""Worker agents for MDocAgent.

Three specialised workers operate over retrieved context:

- :class:`SummarizerWorker`  -- extractive summary by query-keyword density.
- :class:`ComparerWorker`    -- surfaces comparison/contrast points.
- :class:`ExtractorWorker`   -- pulls sentences matching a factoid subtask.

Each worker returns a :class:`WorkerResult` consumed by the coordinator's
fusion step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.agents.messages import AgentMessage

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_COMPARISON_WORDS = {"than", "versus", "vs", "higher", "lower", "more", "less", "greater", "smaller", "compared", "whereas", "while", "but"}


@dataclass
class WorkerResult:
    """The output of a single worker handling one subtask."""

    worker_name: str
    subtask_id: str
    task_type: str
    content: str
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_name": self.worker_name,
            "subtask_id": self.subtask_id,
            "task_type": self.task_type,
            "content": self.content,
            "confidence": self.confidence,
            "sources": list(self.sources),
        }


class WorkerAgent:
    """Base class for MDocAgent workers."""

    name: str = "worker"
    task_type: str = "generic"

    def handle(self, subtask: dict[str, Any], context: str | list[dict[str, Any]]) -> WorkerResult:
        raise NotImplementedError

    def as_bus_handler(self):
        """Adapt this worker to a :class:`MessageBus` handler."""

        def handler(message: AgentMessage) -> AgentMessage | None:
            if message.msg_type != "query":
                return None
            payload = message.content or {}
            result = self.handle(payload.get("subtask", {}), payload.get("context", ""))
            return AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content=result.to_dict(),
                msg_type="result",
                subtask_id=result.subtask_id,
            )

        return handler


def _as_text(context: str | list[dict[str, Any]]) -> str:
    if isinstance(context, str):
        return context
    if isinstance(context, list):
        return " ".join(
            item.get("content", "") if isinstance(item, dict) else str(item) for item in context
        )
    return str(context)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _keyword_density(sentence: str, terms: list[str]) -> float:
    if not terms or not sentence:
        return 0.0
    s_lower = sentence.lower()
    return sum(1 for t in terms if t.lower() in s_lower) / max(len(terms), 1)


class SummarizerWorker(WorkerAgent):
    """Produces an extractive summary of the context, biased toward query terms."""

    name = "summarizer"
    task_type = "summarize"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def handle(self, subtask: dict[str, Any], context: str | list[dict[str, Any]]) -> WorkerResult:
        text = _as_text(context)
        sentences = _sentences(text)
        terms = [w for w in (subtask.get("query", "") or "").split() if w]
        ranked = sorted(
            enumerate(sentences),
            key=lambda pair: _keyword_density(pair[1], terms),
            reverse=True,
        )
        top = sorted(idx for idx, _ in ranked[: self.max_sentences])
        summary = " ".join(sentences[idx] for idx in top)
        confidence = min(1.0, len(top) / max(self.max_sentences, 1)) if top else 0.0
        return WorkerResult(
            worker_name=self.name,
            subtask_id=subtask.get("id", ""),
            task_type=self.task_type,
            content=summary,
            confidence=confidence,
            sources=[sentences[idx][:60] for idx in top],
        )


class ComparerWorker(WorkerAgent):
    """Surfaces sentences expressing comparison/contrast relationships."""

    name = "comparer"
    task_type = "compare"

    def handle(self, subtask: dict[str, Any], context: str | list[dict[str, Any]]) -> WorkerResult:
        text = _as_text(context)
        sentences = _sentences(text)
        terms = [w for w in (subtask.get("query", "") or "").split() if w]
        comparison_points: list[str] = []
        for sentence in sentences:
            s_lower = sentence.lower()
            has_comparison = any(w in s_lower for w in _COMPARISON_WORDS)
            relevant = _keyword_density(sentence, terms) > 0
            if has_comparison and (relevant or not terms):
                comparison_points.append(sentence)
        content = " | ".join(comparison_points) if comparison_points else "No direct comparison found in context."
        confidence = min(1.0, len(comparison_points) / 3.0)
        return WorkerResult(
            worker_name=self.name,
            subtask_id=subtask.get("id", ""),
            task_type=self.task_type,
            content=content,
            confidence=confidence,
            sources=comparison_points[:3],
        )


class ExtractorWorker(WorkerAgent):
    """Extracts sentences that directly match a factoid subtask's terms."""

    name = "extractor"
    task_type = "extract"

    def handle(self, subtask: dict[str, Any], context: str | list[dict[str, Any]]) -> WorkerResult:
        text = _as_text(context)
        sentences = _sentences(text)
        terms = [w for w in (subtask.get("query", "") or "").split() if w]
        matches = [s for s in sentences if _keyword_density(s, terms) > 0] if terms else sentences[:1]
        content = " ".join(matches) if matches else "No matching facts found in context."
        confidence = min(1.0, len(matches) / max(len(terms), 1)) if terms else 0.0
        return WorkerResult(
            worker_name=self.name,
            subtask_id=subtask.get("id", ""),
            task_type=self.task_type,
            content=content,
            confidence=confidence,
            sources=matches[:3],
        )


def default_workers() -> list[WorkerAgent]:
    """Return the standard 3-worker team."""
    return [SummarizerWorker(), ComparerWorker(), ExtractorWorker()]
