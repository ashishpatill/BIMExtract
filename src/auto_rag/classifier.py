"""Query classifier for Auto-RAG.

Heuristically classifies a query as factoid, complex, or exploratory so the
strategy selector can route it to the right extraction pipeline.
"""

from __future__ import annotations

import re
from enum import Enum


class QueryType(str, Enum):
    FACTOID = "factoid"
    COMPLEX = "complex"
    EXPLORATORY = "exploratory"


_FACTOID_PHRASES = {"how many", "how much"}
_FACTOID_WH = {"what", "when", "who", "where", "which"}
_COMPLEX_WORDS = {"why", "how", "compare", "versus", "vs", "difference", "relate", "impact", "cause"}
_COMPLEX_CONJ = {" and ", " or ", " whereas ", " while ", " but "}
_EXPLORATORY_WORDS = {"summarize", "summary", "overview", "explore", "discuss", "explain", "describe", "tell me about", "elaborate"}

_CLAUSE_SPLIT_RE = re.compile(r"[,;.]")


class QueryClassifier:
    """Classify free-text queries into a :class:`QueryType`."""

    def __init__(self, factoid_word_limit: int = 8):
        self.factoid_word_limit = factoid_word_limit

    def classify(self, query: str) -> QueryType:
        q = (query or "").strip().lower()
        if not q:
            return QueryType.EXPLORATORY

        words = q.split()
        word_count = len(words)

        # Exploratory: explicit open-ended verbs, or very long multi-clause queries.
        if any(w in q for w in _EXPLORATORY_WORDS):
            return QueryType.EXPLORATORY
        if len(_CLAUSE_SPLIT_RE.findall(q)) >= 2 and word_count > 12:
            return QueryType.EXPLORATORY

        # Factoid: unambiguous factoid signals checked before complex so that
        # "how many"/"how much" and short wh-questions are not captured by "how".
        if any(phrase in q for phrase in _FACTOID_PHRASES):
            return QueryType.FACTOID
        if word_count <= self.factoid_word_limit and any(
            q.startswith(w) or f" {w}" in q for w in _FACTOID_WH
        ):
            return QueryType.FACTOID

        # Complex: comparison/reasoning words or multiple conjunctions/clauses.
        if any(w in q for w in _COMPLEX_WORDS):
            return QueryType.COMPLEX
        conjunction_hits = sum(1 for c in _COMPLEX_CONJ if c in q)
        if conjunction_hits >= 1 or len(_CLAUSE_SPLIT_RE.findall(q)) >= 1:
            return QueryType.COMPLEX

        # Default: short -> factoid, long -> exploratory.
        if word_count <= self.factoid_word_limit:
            return QueryType.FACTOID
        return QueryType.EXPLORATORY
