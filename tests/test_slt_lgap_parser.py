"""Tests for SLT/LGAP parsers and format auto-detection."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.parsers import (
    LGAPGraph,
    LGAPParser,
    SLTNode,
    SLTParser,
    auto_route,
    auto_route_file,
    detect_format,
)
from src.parsers.lgap_parser import LGAPEdge
from src.parsers.slt_parser import SLTParseError
from src.parsers.lgap_parser import LGAPParseError

SLT_SAMPLE = '''document "report.pdf"
  section level=1 "Introduction"
    paragraph
      text "This is the introduction."
    heading level=2 "Background"
    table id=t1 rows=3 cols=2
      cell r=0 c=0 "Year"
      cell r=0 c=1 "Revenue"
  figure id=f1 caption="Revenue chart"
'''

LGAP_SAMPLE = '''nodes
  n1 type=section bbox=0,0,100,50 attention=0.9
  n2 type=paragraph bbox=0,50,100,120 attention=0.6
edges
  n1 n2 weight=0.8 relation=contains
  n2 n1 weight=0.3 relation=read-after
'''


# --- SLT parser ---


def test_slt_parser_imports():
    assert SLTNode is not None
    assert SLTParser is not None


def test_slt_parse_root_type_and_text():
    root = SLTParser().parse(SLT_SAMPLE)
    assert root.type == "document"
    assert root.text == "report.pdf"
    assert root.id is None


def test_slt_parse_hierarchy_depths():
    root = SLTParser().parse(SLT_SAMPLE)
    section = root.children[0]
    assert section.type == "section"
    assert section.depth == 1
    assert section.attributes["level"] == "1"
    assert section.text == "Introduction"
    # paragraph + heading + table are children of section
    child_types = [c.type for c in section.children]
    assert child_types == ["paragraph", "heading", "table"]
    # text node is child of paragraph
    paragraph = section.children[0]
    assert paragraph.children[0].type == "text"
    assert paragraph.children[0].depth == 3
    assert paragraph.children[0].text == "This is the introduction."


def test_slt_parse_table_cells_and_ids():
    root = SLTParser().parse(SLT_SAMPLE)
    table = root.children[0].children[2]
    assert table.type == "table"
    assert table.id == "t1"
    assert table.attributes["rows"] == "3"
    assert table.attributes["cols"] == "2"
    cells = table.children
    assert [c.type for c in cells] == ["cell", "cell"]
    assert cells[0].attributes["r"] == "0"
    assert cells[0].attributes["c"] == "0"
    assert cells[0].text == "Year"


def test_slt_parse_figure_with_caption():
    root = SLTParser().parse(SLT_SAMPLE)
    figure = root.children[1]
    assert figure.type == "figure"
    assert figure.id == "f1"
    assert figure.attributes["caption"] == "Revenue chart"


def test_slt_walk_and_find():
    root = SLTParser().parse(SLT_SAMPLE)
    all_nodes = list(root.walk())
    assert len(all_nodes) >= 8
    cells = root.find("cell")
    assert len(cells) == 2
    texts = root.find("text")
    assert len(texts) == 1


def test_slt_to_dict_roundtrip():
    root = SLTParser().parse(SLT_SAMPLE)
    data = root.to_dict()
    assert data["type"] == "document"
    restored = SLTNode.from_dict(data)
    assert restored.type == "document"
    assert [c.type for c in restored.children] == ["section", "figure"]


def test_slt_empty_raises():
    with pytest.raises(SLTParseError):
        SLTParser().parse("")


def test_slt_indented_first_line_raises():
    with pytest.raises(SLTParseError):
        SLTParser().parse('  document "x"')


def test_slt_comments_and_blanks_ignored():
    text = '# a comment\n\ndocument "x"\n  paragraph\n    text "hi"\n'
    root = SLTParser().parse(text)
    assert root.type == "document"
    assert root.children[0].children[0].text == "hi"


def test_slt_parse_file(tmp_path):
    p = tmp_path / "sample.slt"
    p.write_text(SLT_SAMPLE, encoding="utf-8")
    root = SLTParser().parse_file(p)
    assert root.type == "document"


# --- LGAP parser ---


def test_lgap_parser_imports():
    assert LGAPGraph is not None
    assert LGAPParser is not None


def test_lgap_parse_nodes():
    graph = LGAPParser().parse(LGAP_SAMPLE)
    assert set(graph.nodes) == {"n1", "n2"}
    assert graph.nodes["n1"].type == "section"
    assert graph.nodes["n1"].attention == pytest.approx(0.9)
    assert graph.nodes["n1"].attributes["bbox"] == "0,0,100,50"
    assert graph.nodes["n2"].type == "paragraph"


def test_lgap_parse_edges_and_adjacency():
    graph = LGAPParser().parse(LGAP_SAMPLE)
    assert len(graph.edges) == 2
    e = graph.edges[0]
    assert e.source == "n1"
    assert e.target == "n2"
    assert e.weight == pytest.approx(0.8)
    assert e.relation == "contains"
    adj = graph.adjacency
    targets = [t for (t, _w, _r) in adj["n1"]]
    assert "n2" in targets


def test_lgap_add_edge_ensures_node_endpoints():
    graph = LGAPGraph()
    graph.add_edge(LGAPEdge(source="a", target="b", weight=0.5, relation="x"))
    assert "a" in graph.nodes and "b" in graph.nodes
    assert graph.neighbours("a") == [("b", 0.5, "x")]


def test_lgap_to_dict_roundtrip():
    graph = LGAPParser().parse(LGAP_SAMPLE)
    data = graph.to_dict()
    assert len(data["nodes"]) == 2
    assert len(data["edges"]) == 2


def test_lgap_line_outside_section_raises():
    with pytest.raises(LGAPParseError):
        LGAPParser().parse("n1 type=section\n")


def test_lgap_edge_missing_target_raises():
    with pytest.raises(LGAPParseError):
        LGAPParser().parse("edges\n  n1\n")


def test_lgap_parse_file(tmp_path):
    p = tmp_path / "sample.lgap"
    p.write_text(LGAP_SAMPLE, encoding="utf-8")
    graph = LGAPParser().parse_file(p)
    assert "n1" in graph.nodes


# --- format detection + auto-routing ---


def test_detect_format_slt():
    assert detect_format(SLT_SAMPLE) == "slt"


def test_detect_format_lgap():
    assert detect_format(LGAP_SAMPLE) == "lgap"


def test_detect_format_unknown_empty():
    assert detect_format("") == "unknown"
    assert detect_format("   \n  \n") == "unknown"


def test_auto_route_slt():
    result = auto_route(SLT_SAMPLE)
    assert isinstance(result, SLTNode)
    assert result.type == "document"


def test_auto_route_lgap():
    result = auto_route(LGAP_SAMPLE)
    assert isinstance(result, LGAPGraph)
    assert "n1" in result.nodes


def test_auto_route_file(tmp_path):
    p = tmp_path / "sample.slt"
    p.write_text(SLT_SAMPLE, encoding="utf-8")
    result = auto_route_file(p)
    assert isinstance(result, SLTNode)


def test_auto_route_unknown_raises():
    with pytest.raises(ValueError):
        auto_route("??? not a real format ???")
