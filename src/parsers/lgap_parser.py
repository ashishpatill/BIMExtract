"""LGAP (Layout Graph Attention Pattern) parser.

LGAP serialises a document's layout as an attention-weighted graph. The format
has two sections, ``nodes`` and ``edges``::

    nodes
      n1 type=section bbox=0,0,100,50 attention=0.9
      n2 type=paragraph bbox=0,50,100,120 attention=0.6
    edges
      n1 n2 weight=0.8 relation=contains
      n2 n1 weight=0.3 relation=read-after

The parser produces a :class:`LGAPGraph` with an adjacency list and attention
weights suitable for attention-weighted retrieval (used by SuperRAG).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_KV_RE = re.compile(r'(\w+)=(?:(?:"([^"]*)")|(\S+))')


@dataclass
class LGAPNode:
    """A node in the LGAP attention graph."""

    id: str
    type: str = "node"
    attributes: dict[str, str] = field(default_factory=dict)
    attention: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "attention": self.attention,
            "attributes": dict(self.attributes),
        }


@dataclass
class LGAPEdge:
    """A directed, weighted edge in the attention graph."""

    source: str
    target: str
    weight: float = 1.0
    relation: str = "related"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "weight": self.weight,
            "relation": self.relation,
        }


@dataclass
class LGAPGraph:
    """In-memory representation of a parsed LGAP document."""

    nodes: dict[str, LGAPNode] = field(default_factory=dict)
    edges: list[LGAPEdge] = field(default_factory=list)

    @property
    def adjacency(self) -> dict[str, list[tuple[str, float, str]]]:
        """Adjacency list mapping ``node_id -> [(target, weight, relation), ...]``."""
        adj: dict[str, list[tuple[str, float, str]]] = {nid: [] for nid in self.nodes}
        for edge in self.edges:
            adj.setdefault(edge.source, []).append(
                (edge.target, edge.weight, edge.relation)
            )
        return adj

    def add_node(self, node: LGAPNode) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: LGAPEdge) -> None:
        self.edges.append(edge)
        # ensure endpoints exist so adjacency is well formed
        self.nodes.setdefault(edge.source, LGAPNode(id=edge.source))
        self.nodes.setdefault(edge.target, LGAPNode(id=edge.target))

    def neighbours(self, node_id: str) -> list[tuple[str, float, str]]:
        return self.adjacency.get(node_id, [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }


class LGAPParseError(ValueError):
    """Raised when the LGAP input is malformed."""


class LGAPParser:
    """Parse LGAP markup into a :class:`LGAPGraph`."""

    _SECTION_HEADERS = {"nodes", "edges"}

    def parse(self, text: str) -> LGAPGraph:
        graph = LGAPGraph()
        section: str | None = None

        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() in self._SECTION_HEADERS:
                section = line.lower()
                continue
            if section is None:
                raise LGAPParseError(
                    f"Line outside any section header: {raw!r}"
                )
            if section == "nodes":
                graph.add_node(self._parse_node(line))
            elif section == "edges":
                graph.add_edge(self._parse_edge(line))

        return graph

    def parse_file(self, path: str | Path) -> LGAPGraph:
        path = Path(path)
        return self.parse(path.read_text(encoding="utf-8"))

    def _parse_node(self, line: str) -> LGAPNode:
        attributes: dict[str, str] = {}
        for key, quoted_val, bare_val in _KV_RE.findall(line):
            attributes[key] = quoted_val if quoted_val != "" else bare_val

        remaining = _KV_RE.sub("", line).strip()
        tokens = remaining.split()
        if not tokens:
            raise LGAPParseError(f"Node line missing id: {line!r}")
        node_id = tokens[0]
        node_type = attributes.pop("type", tokens[1] if len(tokens) > 1 else "node")

        attention = float(attributes.pop("attention", 1.0))
        return LGAPNode(
            id=node_id,
            type=node_type,
            attributes=attributes,
            attention=attention,
        )

    def _parse_edge(self, line: str) -> LGAPEdge:
        attributes: dict[str, str] = {}
        for key, quoted_val, bare_val in _KV_RE.findall(line):
            attributes[key] = quoted_val if quoted_val != "" else bare_val

        remaining = _KV_RE.sub("", line).strip()
        tokens = remaining.split()
        if len(tokens) < 2:
            raise LGAPParseError(f"Edge line needs source and target: {line!r}")
        source, target = tokens[0], tokens[1]
        weight = float(attributes.pop("weight", 1.0))
        relation = attributes.pop("relation", "related")
        return LGAPEdge(source=source, target=target, weight=weight, relation=relation)
