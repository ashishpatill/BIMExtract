import logging
from typing import Any

from pydantic import Field

from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

logger = logging.getLogger(__name__)


class KVCacheInput(BaseSkillInput):
    queries: list[dict[str, Any]] = Field(..., description="Synthetic queries from Inverse-HyDE")


class KVCacheOutput(BaseSkillOutput):
    cached_states: list[dict[str, Any]]


class KVCacheMaterializationSkill(BaseSkill):
    @property
    def name(self) -> str:
        return "kv_cache_materialization"

    @property
    def description(self) -> str:
        return "Pre-computes and caches KV states for high-frequency nodes to improve inference speeds."

    @property
    def input_schema(self) -> type[BaseSkillInput]:
        return KVCacheInput

    @property
    def output_schema(self) -> type[BaseSkillOutput]:
        return KVCacheOutput

    def execute(self, input_data: KVCacheInput) -> KVCacheOutput:
        logger.info("Materializing KV cache for %d items", len(input_data.queries))

        from skills.kv_cache_materialization.scripts.materialize import materialize_kv_cache

        states = materialize_kv_cache(input_data.queries)
        return KVCacheOutput(cached_states=states)
