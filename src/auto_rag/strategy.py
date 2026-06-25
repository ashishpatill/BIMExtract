"""Strategy selector for Auto-RAG.

Maps a :class:`QueryType` to an extraction pipeline (an ordered list of skill
names plus config) and exposes a fallback chain used by the orchestrator when a
strategy's self-evaluation score is insufficient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.auto_rag.classifier import QueryType


@dataclass
class Strategy:
    """An extraction pipeline configuration for a query type."""

    name: str
    query_type: QueryType
    skills: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    top_k: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "query_type": self.query_type.value,
            "skills": list(self.skills),
            "config": dict(self.config),
            "top_k": self.top_k,
        }


class StrategySelector:
    """Selects a :class:`Strategy` for a query type and provides fallback chains."""

    def __init__(self, strategies: dict[QueryType, Strategy] | None = None):
        self._strategies = strategies if strategies is not None else self._default_strategies()

    @staticmethod
    def _default_strategies() -> dict[QueryType, Strategy]:
        return {
            QueryType.FACTOID: Strategy(
                name="direct_lookup",
                query_type=QueryType.FACTOID,
                skills=["kv_cache_materialization", "page_index_navigation"],
                config={"mode": "exact"},
                top_k=3,
            ),
            QueryType.COMPLEX: Strategy(
                name="multi_step_reasoning",
                query_type=QueryType.COMPLEX,
                skills=["page_index_navigation", "contextual_enrichment", "inverse_hyde"],
                config={"mode": "multi_hop", "fuse": True},
                top_k=8,
            ),
            QueryType.EXPLORATORY: Strategy(
                name="broad_synthesis",
                query_type=QueryType.EXPLORATORY,
                skills=["vlm_ingestion", "contextual_enrichment", "inverse_hyde"],
                config={"mode": "broad", "summarize": True},
                top_k=12,
            ),
        }

    def select(self, query_type: QueryType) -> Strategy:
        if query_type not in self._strategies:
            raise KeyError(f"No strategy registered for query type: {query_type}")
        return self._strategies[query_type]

    def register(self, strategy: Strategy) -> None:
        self._strategies[strategy.query_type] = strategy

    def fallback_chain(self, query_type: QueryType) -> list[Strategy]:
        """Return the primary strategy followed by progressively broader fallbacks.

        Order: primary -> next-broader -> exploratory (broadest).
        """
        order = {
            QueryType.FACTOID: [QueryType.FACTOID, QueryType.COMPLEX, QueryType.EXPLORATORY],
            QueryType.COMPLEX: [QueryType.COMPLEX, QueryType.EXPLORATORY, QueryType.FACTOID],
            QueryType.EXPLORATORY: [QueryType.EXPLORATORY, QueryType.COMPLEX, QueryType.FACTOID],
        }[query_type]
        seen: set[QueryType] = set()
        chain: list[Strategy] = []
        for qt in order:
            if qt in seen or qt not in self._strategies:
                continue
            chain.append(self._strategies[qt])
            seen.add(qt)
        return chain
