"""Tests for MDocAgent: coordinator, workers, and message bus."""
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import (
    AgentMessage,
    ComparerWorker,
    ExtractorWorker,
    MDocCoordinator,
    MessageBus,
    Subtask,
    SummarizerWorker,
    WorkerResult,
    default_workers,
)

CONTEXT = (
    "Revenue grew to 10 million in 2024 compared to 6 million in 2023. "
    "Growth was driven by enterprise sales. The chart shows revenue trends. "
    "Costs remained flat whereas revenue increased. "
    "Margins improved significantly."
)
CHUNK_CONTEXT = [
    {"content": "Revenue grew to 10 million in 2024."},
    {"content": "Revenue was 6 million in 2023, lower than 2024."},
    {"content": "Growth was driven by enterprise sales."},
]


# --- message bus ---


def test_message_bus_imports():
    assert MessageBus is not None
    assert AgentMessage is not None


def test_message_bus_send_and_reply():
    bus = MessageBus()

    def handler(msg):
        return AgentMessage("worker", "coordinator", "ok", msg_type="result")

    bus.register("worker", handler)
    reply = bus.send(AgentMessage("coordinator", "worker", "do work", msg_type="query"))
    assert reply is not None
    assert reply.content == "ok"
    assert len(bus.history) == 2  # original + reply


def test_message_bus_send_unknown_receiver_returns_none():
    bus = MessageBus()
    assert bus.send(AgentMessage("coordinator", "ghost", "hi")) is None


def test_message_bus_broadcast_skips_sender():
    bus = MessageBus()
    bus.register("a", lambda m: AgentMessage("a", "b", "ack", msg_type="result"))
    bus.register("b", lambda m: AgentMessage("b", "a", "ack", msg_type="result"))
    replies = bus.broadcast(AgentMessage("coordinator", "coordinator", "hello"))
    assert len(replies) == 2
    names = {r.sender for r in replies}
    assert names == {"a", "b"}


def test_message_bus_transcript_serializable():
    bus = MessageBus()
    bus.register("w", lambda m: AgentMessage("w", "c", "ok", msg_type="result"))
    bus.send(AgentMessage("c", "w", "hi"))
    transcript = bus.transcript()
    assert isinstance(transcript, list)
    assert transcript[0]["sender"] == "c"


# --- workers ---


def test_workers_imports():
    assert SummarizerWorker is not None
    assert ComparerWorker is not None
    assert ExtractorWorker is not None
    assert default_workers is not None


def test_default_workers_are_three():
    workers = default_workers()
    assert len(workers) == 3
    names = {w.name for w in workers}
    assert names == {"summarizer", "comparer", "extractor"}


def test_summarizer_returns_extractive_summary():
    result = SummarizerWorker().handle({"id": "st_1", "query": "revenue"}, CONTEXT)
    assert isinstance(result, WorkerResult)
    assert result.task_type == "summarize"
    assert result.content
    assert "revenue" in result.content.lower()


def test_comparer_finds_comparison_points():
    result = ComparerWorker().handle({"id": "st_2", "query": "revenue"}, CONTEXT)
    assert result.task_type == "compare"
    # the context contains explicit comparison words (compared to, whereas)
    assert "compared" in result.content.lower() or "whereas" in result.content.lower()


def test_extractor_pulls_matching_sentences():
    result = ExtractorWorker().handle({"id": "st_3", "query": "margins"}, CONTEXT)
    assert result.task_type == "extract"
    assert "margins" in result.content.lower()


def test_workers_accept_chunk_list_context():
    result = SummarizerWorker().handle({"id": "st_1", "query": "revenue"}, CHUNK_CONTEXT)
    assert "revenue" in result.content.lower()


def test_worker_bus_handler_round_trip():
    worker = ExtractorWorker()
    handler = worker.as_bus_handler()
    reply = handler(
        AgentMessage(
            "coordinator",
            "extractor",
            {"subtask": {"id": "st_1", "query": "revenue"}, "context": CONTEXT},
            msg_type="query",
        )
    )
    assert reply is not None
    assert reply.msg_type == "result"
    assert reply.content["task_type"] == "extract"


def test_worker_bus_handler_ignores_non_query():
    worker = SummarizerWorker()
    handler = worker.as_bus_handler()
    assert handler(AgentMessage("c", "summarizer", "x", msg_type="control")) is None


# --- coordinator ---


def test_coordinator_imports():
    assert MDocCoordinator is not None
    assert Subtask is not None


def test_decompose_compare_query():
    coord = MDocCoordinator()
    subtasks = coord.decompose("Compare revenue in 2023 versus 2024")
    types = [s.task_type for s in subtasks]
    assert types == ["extract", "compare", "summarize"]


def test_decompose_summarize_query():
    subtasks = MDocCoordinator().decompose("Summarize the financial overview")
    assert [s.task_type for s in subtasks] == ["summarize"]


def test_decompose_factoid_query():
    subtasks = MDocCoordinator().decompose("What is the revenue?")
    assert [s.task_type for s in subtasks] == ["extract"]


def test_decompose_complex_default():
    subtasks = MDocCoordinator().decompose("Analyze the growth drivers")
    assert [s.task_type for s in subtasks] == ["extract", "summarize"]


def test_dispatch_routes_to_correct_workers():
    coord = MDocCoordinator()
    subtasks = [
        Subtask("s1", "extract facts", "extract", "revenue"),
        Subtask("s2", "summarise", "summarize", "revenue"),
    ]
    results = coord.dispatch(subtasks, CONTEXT)
    assert len(results) == 2
    assert results[0].worker_name == "extractor"
    assert results[1].worker_name == "summarizer"
    assert all(r.subtask_id for r in results)


def test_dispatch_unknown_task_type():
    coord = MDocCoordinator()
    subtasks = [Subtask("s1", "unknown", "translate", "revenue")]
    results = coord.dispatch(subtasks, CONTEXT)
    assert results[0].worker_name == "coordinator"
    assert results[0].confidence == 0.0


def test_fuse_merges_results_with_labels():
    coord = MDocCoordinator()
    results = [
        WorkerResult("extractor", "s1", "extract", "Revenue grew."),
        WorkerResult("summarizer", "s2", "summarize", "Growth summary."),
    ]
    answer = coord.fuse(results, "revenue")
    assert "[EXTRACT]" in answer
    assert "[SUMMARIZE]" in answer
    assert "Revenue grew." in answer


def test_fuse_empty_results():
    assert MDocCoordinator().fuse([], "q") == "No answer could be synthesized."


def test_run_full_pipeline():
    coord = MDocCoordinator()
    output = coord.run("Compare revenue in 2023 versus 2024", CONTEXT)
    assert output["query"] == "Compare revenue in 2023 versus 2024"
    assert len(output["subtasks"]) == 3
    assert len(output["results"]) == 3
    assert output["answer"]
    assert isinstance(output["transcript"], list)
    assert output["avg_confidence"] >= 0.0


def test_run_with_chunk_context():
    coord = MDocCoordinator()
    output = coord.run("Summarize revenue", CHUNK_CONTEXT)
    assert len(output["results"]) == 1
    assert "revenue" in output["answer"].lower()


def test_run_transcript_records_inter_agent_messages():
    coord = MDocCoordinator()
    output = coord.run("What is the revenue?", CONTEXT)
    # at least one query to extractor and one result back
    assert any(m["msg_type"] == "query" for m in output["transcript"])
    assert any(m["msg_type"] == "result" for m in output["transcript"])
