"""SLT (Semantic Layout Tree) parser.

SLT is an indentation-sensitive, line-based markup that serialises a document's
layout into a hierarchical AST. Each line describes a layout node:

    <type> [id=<id>] [key=value ...] ["quoted text"]

Indentation (2 spaces per level by default) defines parent/child relationships.

Example
-------
::

    document "report.pdf"
      section level=1 "Introduction"
        paragraph
          text "This is the introduction."
        heading level=2 "Background"
        table id=t1 rows=3 cols=2
          cell r=0 c=0 "Year"
          cell r=0 c=1 "Revenue"
      figure id=f1 caption="Revenue chart"

The parser produces an :class:`SLTNode` tree mirroring this structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_INDENT = "  "  # two spaces per nesting level
_TOKEN_RE = re.compile(r"""(\S+?)(?=(?:=|\s|$))""")  # bare tokens up to '=' or space
_KV_RE = re.compile(r'(\w+)=(?:(?:"([^"]*)")|(\S+))')
_QUOTED_RE = re.compile(r'"([^"]*)"')


@dataclass
class SLTNode:
    """A single node in the Semantic Layout Tree AST."""

    type: str
    attributes: dict[str, str] = field(default_factory=dict)
    text: str | None = None
    id: str | None = None
    children: list["SLTNode"] = field(default_factory=list)
    depth: int = 0
    parent: "SLTNode | None" = None

    def add_child(self, child: "SLTNode") -> "SLTNode":
        child.parent = self
        child.depth = self.depth + 1
        self.children.append(child)
        return child

    def walk(self):
        """Depth-first traversal yielding every node including self."""
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, node_type: str) -> list["SLTNode"]:
        """Return all descendant nodes (and self) matching ``node_type``."""
        return [n for n in self.walk() if n.type == node_type]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "id": self.id,
            "attributes": dict(self.attributes),
            "text": self.text,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], parent: "SLTNode | None" = None) -> "SLTNode":
        node = cls(
            type=data["type"],
            attributes=dict(data.get("attributes") or {}),
            text=data.get("text"),
            id=data.get("id"),
        )
        node.parent = parent
        node.depth = 0 if parent is None else parent.depth + 1
        for child_data in data.get("children") or []:
            child = cls.from_dict(child_data, node)
            node.children.append(child)
        return node


class SLTParseError(ValueError):
    """Raised when the SLT input is malformed."""


class SLTParser:
    """Parse SLT markup into an :class:`SLTNode` tree.

    Parameters
    ----------
    indent:
        String used for one indentation level. Defaults to two spaces.
    """

    def __init__(self, indent: str = _INDENT):
        self.indent = indent

    def parse(self, text: str) -> SLTNode:
        """Parse an SLT string into the root :class:`SLTNode`."""
        lines = self._normalise(text)
        if not lines:
            raise SLTParseError("Empty SLT input")

        root_depth, root_line = lines[0]
        if root_depth != 0:
            raise SLTParseError(
                f"First line must be at depth 0, got depth {root_depth}: {root_line!r}"
            )

        root = self._parse_node(root_line, depth=0)
        stack: list[tuple[int, SLTNode]] = [(0, root)]

        for depth, raw in lines[1:]:
            node = self._parse_node(raw, depth=depth)
            while stack and stack[-1][0] >= depth:
                stack.pop()
            if not stack:
                raise SLTParseError(f"Unindent underflow at line: {raw!r}")
            parent_depth, parent = stack[-1]
            parent.add_child(node)
            stack.append((depth, node))

        return root

    def parse_file(self, path: str | Path) -> SLTNode:
        path = Path(path)
        return self.parse(path.read_text(encoding="utf-8"))

    def _normalise(self, text: str) -> list[tuple[int, str]]:
        """Strip comments/blank lines and compute (depth, content) per line."""
        out: list[tuple[int, str]] = []
        for raw in text.splitlines():
            stripped = raw.rstrip()
            if not stripped.lstrip():
                continue
            if stripped.lstrip().startswith("#"):
                continue
            depth, content = self._split_indent(stripped)
            out.append((depth, content))
        return out

    def _split_indent(self, line: str) -> tuple[int, str]:
        depth = 0
        while line.startswith(self.indent):
            depth += 1
            line = line[len(self.indent):]
        # tolerate trailing inline indentation from mixed whitespace by stripping leading spaces
        extra = len(line) - len(line.lstrip(" "))
        if extra:
            # partial indent: count as additional depth only if it equals a full unit
            if line[:extra] == self.indent * (extra // len(self.indent)):
                depth += extra // len(self.indent)
            line = line.lstrip(" ")
        return depth, line

    def _parse_node(self, line: str, depth: int) -> SLTNode:
        # 1. Extract key=value pairs first (value may be "quoted" or bare).
        #    A quoted string that is a kv value must NOT be treated as node text.
        attributes: dict[str, str] = {}
        for key, quoted_val, bare_val in _KV_RE.findall(line):
            attributes[key] = quoted_val if quoted_val != "" else bare_val

        # 2. Strip kv pairs to isolate the type token and any standalone quoted text.
        line_no_kv = _KV_RE.sub("", line).strip()
        quoted = _QUOTED_RE.findall(line_no_kv)
        text_value = quoted[0] if quoted else None
        line_no_text = _QUOTED_RE.sub("", line_no_kv).strip()

        tokens = line_no_text.split()
        if not tokens:
            raise SLTParseError(f"No node type found in line: {line!r}")
        node_type = tokens[0]
        node_id = attributes.pop("id", None)

        return SLTNode(
            type=node_type,
            attributes=attributes,
            text=text_value,
            id=node_id,
            depth=depth,
        )
