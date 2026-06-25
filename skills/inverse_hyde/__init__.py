import logging
from typing import Any

from pydantic import Field

from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

logger = logging.getLogger(__name__)


class InverseHyDEInput(BaseSkillInput):
    chunks: list[dict[str, Any]] = Field(..., description="Enriched chunks from contextual enrichment")


class InverseHyDEOutput(BaseSkillOutput):
    synthetic_queries: list[dict[str, Any]]


class InverseHyDESkill(BaseSkill):
    @property
    def name(self) -> str:
        return "inverse_hyde"

    @property
    def description(self) -> str:
        return "Pre-computes synthetic user queries for each chunk to accelerate test-time retrieval."

    @property
    def input_schema(self) -> type[BaseSkillInput]:
        return InverseHyDEInput

    @property
    def output_schema(self) -> type[BaseSkillOutput]:
        return InverseHyDEOutput

    def execute(self, input_data: InverseHyDEInput) -> InverseHyDEOutput:
        logger.info("Generating synthetic queries for %d chunks", len(input_data.chunks))

        from skills.inverse_hyde.scripts.generate import generate_synthetic_queries
        import asyncio

        queries = asyncio.run(generate_synthetic_queries(input_data.chunks))
        return InverseHyDEOutput(synthetic_queries=queries)
