"""Document layout parsers: SLT (Semantic Layout Tree) and LGAP (Layout Graph Attention Pattern).

Provides format auto-detection and parsing into AST / attention-graph structures
that downstream consumers (e.g. SuperRAG graph builder) can traverse.
"""

from src.parsers.detector import auto_route, auto_route_file, detect_format
from src.parsers.lgap_parser import LGAPGraph, LGAPNode, LGAPParser
from src.parsers.slt_parser import SLTNode, SLTParser

__all__ = [
    "SLTNode",
    "SLTParser",
    "LGAPNode",
    "LGAPParser",
    "LGAPGraph",
    "detect_format",
    "auto_route",
    "auto_route_file",
]
