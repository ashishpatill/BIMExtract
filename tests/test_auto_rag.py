"""Tests for Auto-RAG: classifier, strategy selector, evaluator, orchestrator."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.auto_rag import (
    AutoRAGOrchestrator,
    AutoRAGResult,
    QueryClassifier,
    QueryType,
    SelfEvaluator,
    Strategy,
    StrategySelector,
)


# --- classifier ---


def test_classifier_imports():
    assert QueryClassifier is not None
    assert QueryType is not None


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is the revenue?", QueryType.FACTOID),
        ("Who wrote the report?", QueryType.FACTOID),
        ("How many pages?", QueryType.FACTOID),
        ("Compare revenue in 2023 versus 2024", QueryType.COMPLEX),
        ("Why did growth slow down and how can we fix it", QueryType.COMPLEX),
        ("Summarize the financial overview", QueryType.EXPLORATORY),
        ("Discuss the market trends, competitive landscape, and risks", QueryType.EXPLORATORY),
    ],
)
def test_classifier_categories(query, expected):
    assert QueryClassifier().classify(query) is expected


def test_classifier_empty_defaults_exploratory():
    assert QueryClassifier().classify("") is QueryType.EXPLORATORY


# --- strategy selector ---


def test_strategy_selector_imports():
    assert Strategy is not None
    assert StrategySelector is not None


def test_strategy_selector_maps_each_type():
    sel = StrategySelector()
    assert sel.select(QueryType.FACTOID).name == "direct_lookup"
    assert sel.select(QueryType.COMPLEX).name == "multi_step_reasoning"
    assert sel.select(QueryType.EXPLORATORY).name == "broad_synthesis"


def test_strategy_selector_unknown_type_raises():
    empty = StrategySelector(strategies={})
    with pytest.raises(KeyError):
        empty.select(QueryType.FACTOID)


def test_strategy_selector_register_custom():
    sel = StrategySelector()
    custom = Strategy(name="custom", query_type=QueryType.FACTOID, skills=["x"], top_k=1)
    sel.register(custom)
    assert sel.select(QueryType.FACTOID).name == "custom"


def test_fallback_chain_starts_with_primary():
    sel = StrategySelector()
    chain = sel.fallback_chain(QueryType.FACTOID)
    assert chain[0].query_type is QueryType.FACTOID
    assert len(chain) == 3
    assert chain[-1].query_type is QueryType.EXPLORATORY


# --- evaluator ---


def test_evaluator_imports():
    assert SelfEvaluator is not None


def test_evaluator_full_coverage():
    ev = SelfEvaluator()
    assert ev.evaluate("revenue growth", "The revenue growth was strong") == 1.0


def test_evaluator_partial_coverage():
    ev = SelfEvaluator()
    score = ev.evaluate("revenue growth margins", "revenue increased significantly")
    assert 0.0 < score < 1.0


def test_evaluator_no_coverage():
    ev = SelfEvaluator()
    assert ev.evaluate("revenue growth", "unrelated text here") == 0.0


def test_evaluator_accepts_chunk_list():
    ev = SelfEvaluator()
    chunks = [{"content": "revenue grew"}, {"content": "other text"}]
    assert ev.evaluate("revenue", chunks) == 1.0


def test_evaluator_is_sufficient_threshold():
    ev = SelfEvaluator(sufficient_threshold=0.6)
    assert ev.is_sufficient("revenue growth", "revenue growth detail") is True
    assert ev.is_sufficient("revenue growth margins", "revenue only") is False


# --- orchestrator ---


def test_orchestrator_imports():
    assert AutoRAGOrchestrator is not None
    assert AutoRAGResult is not None


def test_orchestrator_sufficient_first_strategy_no_fallback():
    orch = AutoRAGOrchestrator()

    def execute(strategy):
        return "The revenue grew significantly in 2024."

    result = orch.run("revenue grew", execute)
    assert result.query_type == "factoid"
    assert result.sufficient is True
    assert result.best_strategy == "direct_lookup"
    assert result.fell_back is False
    assert len(result.attempts) == 1


def test_orchestrator_falls_back_when_insufficient():
    call_count = {"n": 0}

    def execute(strategy):
        call_count["n"] += 1
        # first strategy returns poor context, later strategies return good context
        if strategy.name == "direct_lookup":
            return "completely unrelated boilerplate"
        return "revenue grew and growth was strong"

    result = AutoRAGOrchestrator().run("revenue growth", execute)
    assert result.sufficient is True
    assert result.fell_back is True
    assert len(result.attempts) >= 2
    assert result.best_strategy != "direct_lookup"
    assert call_count["n"] >= 2


def test_orchestrator_handles_strategy_error_and_falls_back():
    def execute(strategy):
        if strategy.name == "direct_lookup":
            raise RuntimeError("skill unavailable")
        return "revenue grew"

    result = AutoRAGOrchestrator().run("revenue", execute)
    assert result.sufficient is True
    assert any(a.error for a in result.attempts)
    assert result.best_strategy != "direct_lookup"


def test_orchestrator_all_fail_returns_insufficient():
    def execute(strategy):
        return "no relevant terms at all"

    result = AutoRAGOrchestrator().run("revenue growth margins", execute)
    assert result.sufficient is False
    assert len(result.attempts) == 3  # exhausted full fallback chain
    assert result.best_strategy is not None  # still picks the best (lowest non-zero) or last


def test_orchestrator_result_serializable():
    orch = AutoRAGOrchestrator()

    def execute(strategy):
        return "revenue grew"

    result = orch.run("revenue", execute)
    data = result.to_dict()
    assert data["query"] == "revenue"
    assert isinstance(data["attempts"], list)
    assert "fell_back" in data
