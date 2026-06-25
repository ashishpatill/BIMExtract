"""Self-evaluator for Auto-RAG.

Scores whether retrieved context is sufficient to answer a query using keyword
coverage and query-term density. Used by the orchestrator to decide when to
fall back to the next strategy.
"""

from __future__ import annotations

import re
from typing import Any

_STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and", "or",
    "what", "why", "how", "who", "when", "where", "which", "with", "that",
    "this", "it", "as", "by", "at", "be", "was", "were", "do", "does", "did",
    "can", "could", "would", "should", "i", "you", "me", "my", "your",
}


def _terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOPWORDS and len(w) > 1]


class SelfEvaluator:
    """Evaluates whether retrieved context sufficiently answers a query."""

    def __init__(self, sufficient_threshold: float = 0.5):
        self.sufficient_threshold = sufficient_threshold

    def evaluate(self, query: str, retrieved_context: str | list[dict[str, Any]]) -> float:
        """Return a coverage score in [0, 1].

        ``retrieved_context`` may be a plain string or a list of chunk dicts
        with a ``content`` key. The score is the fraction of query content terms
        present in the context, weighted slightly toward distinct term coverage.
        """
        context_text = self._as_text(retrieved_context)
        query_terms = _terms(query)
        if not query_terms:
            return 0.0
        context_lower = context_text.lower()
        hit = sum(1 for t in query_terms if t in context_lower)
        return hit / len(query_terms)

    def is_sufficient(self, query: str, retrieved_context: str | list[dict[str, Any]]) -> bool:
        return self.evaluate(query, retrieved_context) >= self.sufficient_threshold

    @staticmethod
    def _as_text(retrieved_context: str | list[dict[str, Any]]) -> str:
        if isinstance(retrieved_context, str):
            return retrieved_context
        if isinstance(retrieved_context, list):
            parts = []
            for item in retrieved_context:
                if isinstance(item, dict):
                    parts.append(item.get("content", ""))
                else:
                    parts.append(str(item))
            return " ".join(parts)
        return str(retrieved_context)
