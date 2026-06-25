"""Auto-RAG: autonomous query classification, strategy selection, and self-evaluated fallback.

Classifies a query (factoid / complex / exploratory), selects a matching
extraction pipeline, runs it, self-evaluates whether the retrieved context
answers the query, and falls back to the next strategy in the chain if not.
"""

from src.auto_rag.classifier import QueryClassifier, QueryType
from src.auto_rag.evaluator import SelfEvaluator
from src.auto_rag.orchestrator import AutoRAGOrchestrator, AutoRAGResult
from src.auto_rag.strategy import Strategy, StrategySelector

__all__ = [
    "QueryType",
    "QueryClassifier",
    "Strategy",
    "StrategySelector",
    "SelfEvaluator",
    "AutoRAGOrchestrator",
    "AutoRAGResult",
]
