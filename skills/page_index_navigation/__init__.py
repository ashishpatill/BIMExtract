import logging
from typing import Any

from pydantic import Field

from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

logger = logging.getLogger(__name__)


class PageIndexInput(BaseSkillInput):
    ingested_data: dict[str, Any] = Field(..., description="Output from VLM ingestion")


class PageIndexOutput(BaseSkillOutput):
    tree: dict[str, Any]


class PageIndexNavigationSkill(BaseSkill):
    @property
    def name(self) -> str:
        return "page_index_navigation"

    @property
    def description(self) -> str:
        return "Builds deterministic tree structures for documents to preserve layout and allow exact matching during retrieval."

    @property
    def input_schema(self) -> type[BaseSkillInput]:
        return PageIndexInput

    @property
    def output_schema(self) -> type[BaseSkillOutput]:
        return PageIndexOutput

    def execute(self, input_data: PageIndexInput) -> PageIndexOutput:
        logger.info("Building PageIndex tree from ingested data")

        from skills.page_index_navigation.scripts.build_tree import build_tree

        tree = build_tree(input_data.ingested_data)
        return PageIndexOutput(tree=tree)
