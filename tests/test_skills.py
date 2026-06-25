import pytest

from skills import SkillRegistry
from skills.base import BaseSkill


@pytest.fixture
def registry() -> SkillRegistry:
    r = SkillRegistry()
    r._skills.clear()
    r.discover()
    return r


def test_all_five_skills_registered(registry: SkillRegistry) -> None:
    expected = {
        "vlm_ingestion",
        "page_index_navigation",
        "contextual_enrichment",
        "inverse_hyde",
        "kv_cache_materialization",
    }
    registered = {s["name"] for s in registry.list_skills()}
    assert registered == expected, f"Missing: {expected - registered}"


def test_each_skill_is_baseskill_instance(registry: SkillRegistry) -> None:
    for entry in registry.list_skills():
        skill = registry.get(entry["name"])
        assert isinstance(skill, BaseSkill)
        assert skill.name == entry["name"]


def test_skill_listing_format(registry: SkillRegistry) -> None:
    skills = registry.list_skills()
    assert isinstance(skills, list)
    for s in skills:
        assert "name" in s
        assert "description" in s
        assert isinstance(s["name"], str)
        assert isinstance(s["description"], str)


def test_register_duplicate_overwrites(registry: SkillRegistry) -> None:
    from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

    class FakeSkill(BaseSkill):
        @property
        def name(self) -> str:
            return "vlm_ingestion"

        @property
        def description(self) -> str:
            return "Overridden"

        @property
        def input_schema(self) -> type[BaseSkillInput]:
            return BaseSkillInput

        @property
        def output_schema(self) -> type[BaseSkillOutput]:
            return BaseSkillOutput

        def execute(self, input_data: BaseSkillInput) -> BaseSkillOutput:
            return BaseSkillOutput()

    registry.register(FakeSkill())
    skill = registry.get("vlm_ingestion")
    assert skill.description == "Overridden"


def test_get_nonexistent_raises_keyerror(registry: SkillRegistry) -> None:
    with pytest.raises(KeyError):
        registry.get("nonexistent_skill")


# --- Per-skill execute tests ---


def test_vlm_ingestion_execute(registry: SkillRegistry) -> None:
    skill = registry.get("vlm_ingestion")
    result = skill.run({"doc_path": "/tmp/test.pdf", "output_dir": "/tmp"})
    assert result["text_content"] == "Extracted text content from test.pdf"
    assert isinstance(result["latex_formulas"], list)
    assert isinstance(result["tables"], list)
    assert isinstance(result["layout_info"], dict)
    assert isinstance(result["metadata"], dict)
    assert result["metadata"]["source"] == "/tmp/test.pdf"


def test_page_index_navigation_execute(registry: SkillRegistry) -> None:
    skill = registry.get("page_index_navigation")
    ingested = {
        "text_content": "line1\nline2\nline3",
        "metadata": {"source": "test.pdf"},
    }
    result = skill.run({"ingested_data": ingested})
    tree = result["tree"]
    assert tree["root"] == "document"
    assert tree["metadata"] == {"source": "test.pdf"}
    assert len(tree["children"]) > 0
    assert tree["children"][0]["type"] == "node"


def test_contextual_enrichment_execute(registry: SkillRegistry) -> None:
    skill = registry.get("contextual_enrichment")
    tree_data = {
        "root": "document",
        "metadata": {"source": "test.pdf"},
        "children": [
            {"id": "node_0", "content": "Hello world"},
        ],
    }
    result = skill.run({"tree_data": tree_data})
    chunks = result["enriched_chunks"]
    assert len(chunks) == 1
    assert "[Source: test.pdf]" in chunks[0]["content"]
    assert chunks[0]["original_content"] == "Hello world"


def test_inverse_hyde_execute(registry: SkillRegistry) -> None:
    skill = registry.get("inverse_hyde")
    chunks = [
        {
            "id": "node_0",
            "content": "[Source: test.pdf] Hello world",
            "original_content": "Hello world",
        },
    ]
    result = skill.run({"chunks": chunks})
    queries = result["synthetic_queries"]
    assert len(queries) == 1
    assert queries[0]["chunk_id"] == "node_0"
    assert "Hello world" in queries[0]["synthetic_query"]


def test_kv_cache_materialization_execute(registry: SkillRegistry) -> None:
    skill = registry.get("kv_cache_materialization")
    queries = [
        {
            "chunk_id": "node_0",
            "synthetic_query": "What is Hello world?",
            "chunk_content": "[Source: test.pdf] Hello world",
        },
    ]
    result = skill.run({"queries": queries})
    states = result["cached_states"]
    assert len(states) == 1
    assert states[0]["chunk_id"] == "node_0"
    assert states[0]["status"] == "materialized"
    assert isinstance(states[0]["kv_cache_key"], str)


def test_input_validation_extra_fields_rejected(registry: SkillRegistry) -> None:
    skill = registry.get("vlm_ingestion")
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        skill.run({"doc_path": "/tmp/test.pdf", "unknown_field": "bad"})


def test_input_validation_missing_required(registry: SkillRegistry) -> None:
    skill = registry.get("vlm_ingestion")
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        skill.run({})
