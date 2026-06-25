"""SuperRAG: layout-aware, attention-weighted retrieval graph.

Consumes a PageIndex tree (as produced by the ``page_index_navigation`` skill)
or an SLT AST (from :mod:`src.parsers.slt_parser`) and builds a retrieval graph
where nodes are layout elements and edges encode containment / read-order
relationships weighted by layout attention. Search ranks nodes by keyword
overlap scaled by attention, expanding context via layout-aware BFS.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.parsers.slt_parser import SLTNode


@dataclass
class SuperRAGNode:
    """A layout element in the SuperRAG graph."""

    id: str
    content: str = ""
    type: str = "node"
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    attributes: dict[str, str] = field(default_factory=dict)
    attention: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "type": self.type,
            "page": self.page,
            "bbox": list(self.bbox) if self.bbox else None,
            "attributes": dict(self.attributes),
            "attention": self.attention,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SuperRAGNode":
        bbox = data.get("bbox")
        return cls(
            id=data["id"],
            content=data.get("content", ""),
            type=data.get("type", "node"),
            page=data.get("page"),
            bbox=tuple(bbox) if bbox else None,
            attributes=dict(data.get("attributes") or {}),
            attention=float(data.get("attention", 1.0)),
        )

    def matches(self, terms: list[str]) -> float:
        """Return a keyword-overlap score in [0, 1] for the given terms."""
        if not terms or not self.content:
            return 0.0
        content_lower = self.content.lower()
        hit = sum(1 for t in terms if t.lower() in content_lower)
        return hit / len(terms)


@dataclass
class SuperRAGEdge:
    """A directed, weighted edge encoding a layout relationship."""

    source: str
    target: str
    weight: float = 1.0
    relation: str = "contains"  # contains | read-after | references

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "weight": self.weight,
            "relation": self.relation,
        }


@dataclass
class SuperRAGGraph:
    """In-memory SuperRAG retrieval graph."""

    nodes: dict[str, SuperRAGNode] = field(default_factory=dict)
    edges: list[SuperRAGEdge] = field(default_factory=list)

    @property
    def adjacency(self) -> dict[str, list[tuple[str, float, str]]]:
        adj: dict[str, list[tuple[str, float, str]]] = {nid: [] for nid in self.nodes}
        for edge in self.edges:
            adj.setdefault(edge.source, []).append((edge.target, edge.weight, edge.relation))
        return adj

    def add_node(self, node: SuperRAGNode) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: SuperRAGEdge) -> None:
        self.edges.append(edge)
        self.nodes.setdefault(edge.source, SuperRAGNode(id=edge.source))
        self.nodes.setdefault(edge.target, SuperRAGNode(id=edge.target))

    def neighbours(self, node_id: str) -> list[tuple[str, float, str]]:
        return self.adjacency.get(node_id, [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SuperRAGGraph":
        graph = cls()
        for node_data in data.get("nodes", []):
            graph.add_node(SuperRAGNode.from_dict(node_data))
        for edge_data in data.get("edges", []):
            graph.add_edge(
                SuperRAGEdge(
                    source=edge_data["source"],
                    target=edge_data["target"],
                    weight=float(edge_data.get("weight", 1.0)),
                    relation=edge_data.get("relation", "contains"),
                )
            )
        return graph

    @classmethod
    def from_json(cls, text: str) -> "SuperRAGGraph":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SuperRAGGraph":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class SuperRAGBuilder:
    """Constructs a :class:`SuperRAGGraph` from PageIndex trees or SLT ASTs."""

    def build_from_page_index(self, tree: dict[str, Any]) -> SuperRAGGraph:
        """Build a graph from a PageIndex tree dict (``page_index_navigation`` output)."""
        graph = SuperRAGGraph()
        root_id = self._stable_id("root", tree.get("metadata", {}).get("source", "document"))
        root = SuperRAGNode(
            id=root_id,
            content=tree.get("root", "document"),
            type=tree.get("root", "document"),
            attributes={"source": str(tree.get("metadata", {}).get("source", ""))},
        )
        graph.add_node(root)

        prev_child_id: str | None = None
        for child in tree.get("children", []):
            child_id = child.get("id") or self._stable_id("node", child.get("content", ""))
            node = SuperRAGNode(
                id=child_id,
                content=child.get("content", ""),
                type=child.get("type", "node"),
                attributes=dict(child.get("attributes") or {}),
            )
            graph.add_node(node)
            graph.add_edge(SuperRAGEdge(root_id, child_id, weight=1.0, relation="contains"))
            # layout read-order between consecutive siblings
            if prev_child_id is not None:
                graph.add_edge(SuperRAGEdge(prev_child_id, child_id, weight=0.5, relation="read-after"))
            self._wire_subtree(graph, child, child_id)
            prev_child_id = child_id
        return graph

    def build_from_slt(self, ast: SLTNode) -> SuperRAGGraph:
        """Build a graph from a parsed SLT AST."""
        graph = SuperRAGGraph()
        self._add_slt_node(graph, ast, parent_id=None)
        return graph

    def _add_slt_node(
        self,
        graph: SuperRAGGraph,
        slt_node: SLTNode,
        parent_id: str | None,
    ) -> str:
        node_id = slt_node.id or self._stable_id(slt_node.type, slt_node.text or "")
        node = SuperRAGNode(
            id=node_id,
            content=slt_node.text or "",
            type=slt_node.type,
            attributes=dict(slt_node.attributes),
        )
        graph.add_node(node)
        if parent_id is not None:
            graph.add_edge(SuperRAGEdge(parent_id, node_id, weight=1.0, relation="contains"))
        prev_sibling: str | None = None
        for child in slt_node.children:
            child_id = self._add_slt_node(graph, child, node_id)
            if prev_sibling is not None:
                graph.add_edge(SuperRAGEdge(prev_sibling, child_id, weight=0.5, relation="read-after"))
            prev_sibling = child_id
        return node_id

    def _wire_subtree(self, graph: SuperRAGGraph, parent: dict[str, Any], parent_id: str) -> None:
        children = parent.get("children", [])
        prev: str | None = None
        for child in children:
            child_id = child.get("id") or self._stable_id("node", child.get("content", ""))
            graph.add_node(
                SuperRAGNode(
                    id=child_id,
                    content=child.get("content", ""),
                    type=child.get("type", "node"),
                    attributes=dict(child.get("attributes") or {}),
                )
            )
            graph.add_edge(SuperRAGEdge(parent_id, child_id, weight=1.0, relation="contains"))
            if prev is not None:
                graph.add_edge(SuperRAGEdge(prev, child_id, weight=0.5, relation="read-after"))
            self._wire_subtree(graph, child, child_id)
            prev = child_id

    @staticmethod
    def _stable_id(prefix: str, seed: str) -> str:
        digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]
        return f"{prefix}_{digest}"


class SuperRAGSearcher:
    """Attention-weighted, layout-aware search over a :class:`SuperRAGGraph`."""

    def __init__(self, default_attention_floor: float = 0.1):
        self.default_attention_floor = default_attention_floor

    def search(
        self,
        query: str,
        graph: SuperRAGGraph,
        k: int = 5,
        expand_context: bool = True,
        context_depth: int = 1,
    ) -> list[dict[str, Any]]:
        """Return the top-``k`` nodes ranked by ``match_score * attention``.

        When ``expand_context`` is set, neighbours reached via layout-aware BFS
        (up to ``context_depth``) are folded into each result so callers receive
        surrounding layout context.
        """
        terms = [t for t in query.split() if t]
        scored: list[tuple[float, SuperRAGNode]] = []
        for node in graph.nodes.values():
            match = node.matches(terms)
            if match <= 0:
                continue
            score = match * max(node.attention, self.default_attention_floor)
            scored.append((score, node))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:k]

        results: list[dict[str, Any]] = []
        for score, node in top:
            entry: dict[str, Any] = {
                "node_id": node.id,
                "content": node.content,
                "type": node.type,
                "score": score,
                "match": node.matches(terms),
                "attention": node.attention,
            }
            if expand_context:
                entry["context"] = [
                    {"node_id": nid, "content": graph.nodes[nid].content, "type": graph.nodes[nid].type}
                    for nid in self.bfs_layout_aware(graph, [node.id], max_depth=context_depth)
                    if nid != node.id
                ]
            results.append(entry)
        return results

    def bfs_layout_aware(
        self,
        graph: SuperRAGGraph,
        start_ids: list[str],
        max_depth: int = 1,
    ) -> list[str]:
        """Breadth-first traversal that follows edges in descending weight order.

        Returns visited node ids (excluding the start ids) in traversal order,
        so callers can stitch layout context around a hit.
        """
        visited: set[str] = set(start_ids)
        ordered: list[str] = []
        frontier = list(start_ids)
        for _depth in range(max_depth):
            next_frontier: list[str] = []
            for nid in frontier:
                neighbours = sorted(
                    graph.neighbours(nid),
                    key=lambda nb: nb[1],
                    reverse=True,
                )
                for target, _weight, _relation in neighbours:
                    if target in visited:
                        continue
                    visited.add(target)
                    ordered.append(target)
                    next_frontier.append(target)
            frontier = next_frontier
            if not frontier:
                break
        return ordered

    def attention_weighted_traversal(
        self,
        graph: SuperRAGGraph,
        query: str,
        k: int = 5,
        max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Greedy traversal: seed from best-matching node, expand by attention weight."""
        terms = [t for t in query.split() if t]
        if not terms:
            return []
        seeded = sorted(
            graph.nodes.values(),
            key=lambda n: n.matches(terms) * max(n.attention, self.default_attention_floor),
            reverse=True,
        )
        if not seeded:
            return []
        seed = seeded[0]
        visited = self.bfs_layout_aware(graph, [seed.id], max_depth=max_depth)
        ranked: list[dict[str, Any]] = [
            {
                "node_id": seed.id,
                "content": seed.content,
                "type": seed.type,
                "score": seed.matches(terms) * max(seed.attention, self.default_attention_floor),
            }
        ]
        for nid in visited:
            node = graph.nodes[nid]
            ranked.append(
                {
                    "node_id": nid,
                    "content": node.content,
                    "type": node.type,
                    "score": node.matches(terms) * max(node.attention, self.default_attention_floor),
                }
            )
        return ranked[:k]
