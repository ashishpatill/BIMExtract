"""Auto-RAG orchestrator.

Classifies a query, selects a strategy, executes it via a caller-supplied
function, self-evaluates the result, and walks the fallback chain until the
self-evaluation score clears the sufficiency threshold (or the chain is
exhausted). Returns the best result plus a trace of strategies tried.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.auto_rag.classifier import QueryClassifier
from src.auto_rag.evaluator import SelfEvaluator
from src.auto_rag.strategy import Strategy, StrategySelector

# A strategy executor: given a Strategy, returns retrieved context
# (a string or a list of chunk dicts with a ``content`` key).
StrategyExecutor = Callable[[Strategy], Any]


@dataclass
class StrategyAttempt:
    """Record of a single strategy execution within a fallback chain."""

    strategy: str
    query_type: str
    score: float
    sufficient: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "query_type": self.query_type,
            "score": self.score,
            "sufficient": self.sufficient,
            "error": self.error,
        }


@dataclass
class AutoRAGResult:
    """Final outcome of an Auto-RAG run."""

    query: str
    query_type: str
    best_strategy: str | None
    best_score: float
    sufficient: bool
    context: Any
    attempts: list[StrategyAttempt] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return len(self.attempts) > 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "query_type": self.query_type,
            "best_strategy": self.best_strategy,
            "best_score": self.best_score,
            "sufficient": self.sufficient,
            "context": self.context,
            "attempts": [a.to_dict() for a in self.attempts],
            "fell_back": self.fell_back,
        }


class AutoRAGOrchestrator:
    """Coordinates classification -> strategy -> execution -> self-eval -> fallback."""

    def __init__(
        self,
        classifier: QueryClassifier | None = None,
        selector: StrategySelector | None = None,
        evaluator: SelfEvaluator | None = None,
    ):
        self.classifier = classifier or QueryClassifier()
        self.selector = selector or StrategySelector()
        self.evaluator = evaluator or SelfEvaluator()

    def run(self, query: str, execute: StrategyExecutor) -> AutoRAGResult:
        """Run the full Auto-RAG loop for ``query`` using the supplied executor."""
        query_type = self.classifier.classify(query)
        chain = self.selector.fallback_chain(query_type)

        attempts: list[StrategyAttempt] = []
        best: tuple[Strategy, Any, float] | None = None

        for strategy in chain:
            attempt = self._try_strategy(query, strategy, execute)
            attempts.append(attempt)
            if attempt.error is None and (best is None or attempt.score > best[2]):
                best = (strategy, getattr(attempt, "_context", None), attempt.score)
            if attempt.sufficient:
                break

        if best is None:
            return AutoRAGResult(
                query=query,
                query_type=query_type.value,
                best_strategy=None,
                best_score=0.0,
                sufficient=False,
                context=None,
                attempts=attempts,
            )

        strategy, context, score = best
        return AutoRAGResult(
            query=query,
            query_type=query_type.value,
            best_strategy=strategy.name,
            best_score=score,
            sufficient=self.evaluator.is_sufficient(query, context),
            context=context,
            attempts=attempts,
        )

    def _try_strategy(
        self,
        query: str,
        strategy: Strategy,
        execute: StrategyExecutor,
    ) -> StrategyAttempt:
        try:
            context = execute(strategy)
        except Exception as exc:  # noqa: BLE001 - intentional broad capture for fallback
            return StrategyAttempt(
                strategy=strategy.name,
                query_type=strategy.query_type.value,
                score=0.0,
                sufficient=False,
                error=str(exc),
            )
        score = self.evaluator.evaluate(query, context)
        sufficient = score >= self.evaluator.sufficient_threshold
        attempt = StrategyAttempt(
            strategy=strategy.name,
            query_type=strategy.query_type.value,
            score=score,
            sufficient=sufficient,
        )
        # stash context on the instance for the orchestrator to retrieve
        setattr(attempt, "_context", context)
        return attempt
