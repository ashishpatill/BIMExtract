import logging
from typing import Any

from pydantic import Field

from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

logger = logging.getLogger(__name__)


class EnrichmentInput(BaseSkillInput):
    tree_data: dict[str, Any] = Field(..., description="Output from PageIndex navigation (tree)")


class EnrichmentOutput(BaseSkillOutput):
    enriched_chunks: list[dict[str, Any]]


class ContextualEnrichmentSkill(BaseSkill):
    @property
    def name(self) -> str:
        return "contextual_enrichment"

    @property
    def description(self) -> str:
        return "Appends document-level context to individual chunks to mitigate context loss during retrieval."

    @property
    def input_schema(self) -> type[BaseSkillInput]:
        return EnrichmentInput

    @property
    def output_schema(self) -> type[BaseSkillOutput]:
        return EnrichmentOutput

    def execute(self, input_data: EnrichmentInput) -> EnrichmentOutput:
        logger.info("Enriching chunks with document context")

        from skills.contextual_enrichment.scripts.enrich import enrich_chunks

        chunks = enrich_chunks(input_data.tree_data)
        return EnrichmentOutput(enriched_chunks=chunks)
