"""Tests for SuperRAG graph builder and searcher."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph import (
    SuperRAGBuilder,
    SuperRAGEdge,
    SuperRAGGraph,
    SuperRAGNode,
    SuperRAGSearcher,
)
from src.parsers.slt_parser import SLTParser

SLT_SAMPLE = '''document "report.pdf"
  section level=1 "Introduction"
    paragraph
      text "Revenue grew significantly in 2024."
    heading level=2 "Background"
  section level=1 "Financials"
    paragraph
      text "The revenue chart shows growth."
'''

PAGE_INDEX_TREE = {
    "root": "document",
    "metadata": {"source": "report.pdf"},
    "children": [
        {"type": "node", "id": "node_0", "content": "Revenue grew in 2024"},
        {"type": "node", "id": "node_1", "content": "The chart shows growth"},
        {"type": "node", "id": "node_2", "content": "Unrelated boilerplate text"},
    ],
}


# --- graph dataclasses ---


def test_superrag_imports():
    assert SuperRAGNode is not None
    assert SuperRAGGraph is not None
    assert SuperRAGBuilder is not None
    assert SuperRAGSearcher is not None


def test_node_matches_keyword_overlap():
    node = SuperRAGNode(id="n1", content="Revenue grew in 2024", attention=0.9)
    assert node.matches(["revenue"]) == 1.0
    assert node.matches(["revenue", "2024"]) == 1.0
    assert node.matches(["revenue", "missing"]) == 0.5
    assert node.matches([]) == 0.0


def test_graph_add_edge_ensures_endpoints():
    g = SuperRAGGraph()
    g.add_edge(SuperRAGEdge("a", "b", 0.7, "contains"))
    assert "a" in g.nodes and "b" in g.nodes
    assert g.neighbours("a") == [("b", 0.7, "contains")]


# --- builder: page index ---


def test_build_from_page_index_nodes_and_contains_edges():
    graph = SuperRAGBuilder().build_from_page_index(PAGE_INDEX_TREE)
    assert len(graph.nodes) == 4  # root + 3 children
    contains_edges = [e for e in graph.edges if e.relation == "contains"]
    assert len(contains_edges) == 3
    read_after = [e for e in graph.edges if e.relation == "read-after"]
    assert len(read_after) == 2  # between consecutive siblings


def test_build_from_page_index_preserves_content():
    graph = SuperRAGBuilder().build_from_page_index(PAGE_INDEX_TREE)
    contents = {n.content for n in graph.nodes.values()}
    assert "Revenue grew in 2024" in contents


# --- builder: SLT ---


def test_build_from_slt_nodes():
    ast = SLTParser().parse(SLT_SAMPLE)
    graph = SuperRAGBuilder().build_from_slt(ast)
    types = {n.type for n in graph.nodes.values()}
    assert {"document", "section", "paragraph", "text", "heading"} <= types
    text_nodes = [n for n in graph.nodes.values() if n.type == "text"]
    assert any("Revenue" in n.content for n in text_nodes)


def test_build_from_slt_hierarchy_edges():
    ast = SLTParser().parse(SLT_SAMPLE)
    graph = SuperRAGBuilder().build_from_slt(ast)
    contains = [e for e in graph.edges if e.relation == "contains"]
    # document -> 2 sections, each section -> paragraph/heading, paragraph -> text
    assert len(contains) >= 5
    read_after = [e for e in graph.edges if e.relation == "read-after"]
    assert len(read_after) >= 1


# --- searcher ---


def test_search_ranks_by_match_and_attention():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="Revenue grew in 2024", attention=0.9))
    graph.add_node(SuperRAGNode(id="b", content="Revenue chart shows growth", attention=0.5))
    graph.add_node(SuperRAGNode(id="c", content="Unrelated text", attention=1.0))
    results = SuperRAGSearcher().search("revenue", graph, k=3, expand_context=False)
    assert len(results) == 2
    assert results[0]["node_id"] == "a"  # higher attention wins
    assert results[0]["score"] > results[1]["score"]


def test_search_expand_context_includes_neighbours():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="Revenue grew", attention=0.9))
    graph.add_node(SuperRAGNode(id="b", content="chart shows growth", attention=0.4))
    graph.add_edge(SuperRAGEdge("a", "b", 0.8, "read-after"))
    results = SuperRAGSearcher().search("revenue", graph, k=1, expand_context=True, context_depth=1)
    assert results[0]["node_id"] == "a"
    ctx_ids = [c["node_id"] for c in results[0]["context"]]
    assert "b" in ctx_ids


def test_search_no_matches_returns_empty():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="hello world", attention=1.0))
    assert SuperRAGSearcher().search("nomatch", graph) == []


def test_bfs_layout_aware_orders_by_weight():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a"))
    graph.add_node(SuperRAGNode(id="b"))
    graph.add_node(SuperRAGNode(id="c"))
    graph.add_edge(SuperRAGEdge("a", "c", 0.2, "contains"))
    graph.add_edge(SuperRAGEdge("a", "b", 0.9, "read-after"))
    order = SuperRAGSearcher().bfs_layout_aware(graph, ["a"], max_depth=1)
    assert order == ["b", "c"]  # higher weight visited first


def test_attention_weighted_traversal_returns_ranked_chain():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="Revenue grew", attention=0.9))
    graph.add_node(SuperRAGNode(id="b", content="more revenue detail", attention=0.6))
    graph.add_node(SuperRAGNode(id="c", content="unrelated", attention=1.0))
    graph.add_edge(SuperRAGEdge("a", "b", 0.8, "read-after"))
    graph.add_edge(SuperRAGEdge("b", "c", 0.1, "read-after"))
    results = SuperRAGSearcher().attention_weighted_traversal(graph, "revenue", k=3, max_depth=2)
    ids = [r["node_id"] for r in results]
    assert ids[0] == "a"
    assert "b" in ids


# --- serialization ---


def test_graph_to_from_dict_roundtrip():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="hi", attention=0.7, page=1))
    graph.add_edge(SuperRAGEdge("a", "b", 0.5, "contains"))
    data = graph.to_dict()
    restored = SuperRAGGraph.from_dict(data)
    assert "a" in restored.nodes
    assert restored.nodes["a"].content == "hi"
    assert restored.nodes["a"].attention == pytest.approx(0.7)
    assert len(restored.edges) == 1


def test_graph_json_roundtrip():
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="hi", attention=0.7))
    graph.add_edge(SuperRAGEdge("a", "b", 0.5, "contains"))
    text = graph.to_json()
    restored = SuperRAGGraph.from_json(text)
    assert restored.nodes["a"].content == "hi"
    assert len(restored.edges) == 1


def test_graph_save_load(tmp_path):
    graph = SuperRAGGraph()
    graph.add_node(SuperRAGNode(id="a", content="hi"))
    p = tmp_path / "graph.json"
    graph.save(p)
    assert p.exists()
    restored = SuperRAGGraph.load(p)
    assert restored.nodes["a"].content == "hi"


def test_build_then_search_end_to_end():
    ast = SLTParser().parse(SLT_SAMPLE)
    graph = SuperRAGBuilder().build_from_slt(ast)
    results = SuperRAGSearcher().search("revenue", graph, k=2, expand_context=False)
    assert results
    assert "Revenue" in results[0]["content"]
