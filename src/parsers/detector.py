"""Format detection and auto-routing for SLT/LGAP inputs.

Sniffs whether a blob of text is SLT (Semantic Layout Tree) or LGAP
(Layout Graph Attention Pattern) and dispatches to the matching parser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.parsers.lgap_parser import LGAPGraph, LGAPParser
from src.parsers.slt_parser import SLTNode, SLTParser

Format = Literal["slt", "lgap", "unknown"]


def detect_format(text: str) -> Format:
    """Heuristically classify ``text`` as ``"slt"``, ``"lgap"`` or ``"unknown"``."""
    stripped = "\n".join(
        line.rstrip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )
    if not stripped:
        return "unknown"

    lines = [ln.strip() for ln in stripped.splitlines()]
    lower_headers = {ln.lower() for ln in lines[:3]}
    if "nodes" in lower_headers or "edges" in lower_headers:
        return "lgap"

    has_indentation = any(line.startswith("  ") for line in text.splitlines() if line.strip())
    has_quoted_text = any('"' in line for line in lines)
    first_token = lines[0].split()[0] if lines[0].split() else ""

    known_slt_roots = {
        "document", "section", "paragraph", "heading", "table", "figure",
        "cell", "text", "list", "image",
    }
    if has_indentation or has_quoted_text or first_token in known_slt_roots:
        return "slt"

    return "unknown"


def auto_route(text: str) -> SLTNode | LGAPGraph:
    """Detect the format and parse with the appropriate parser.

    Raises ``ValueError`` if the format cannot be determined.
    """
    fmt = detect_format(text)
    if fmt == "slt":
        return SLTParser().parse(text)
    if fmt == "lgap":
        return LGAPParser().parse(text)
    raise ValueError(f"Could not detect SLT/LGAP format for input: {text[:60]!r}")


def auto_route_file(path: str | Path) -> SLTNode | LGAPGraph:
    path = Path(path)
    return auto_route(path.read_text(encoding="utf-8"))
