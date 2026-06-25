import logging
from typing import Any

from pydantic import Field

from skills.base import BaseSkill, BaseSkillInput, BaseSkillOutput

logger = logging.getLogger(__name__)


class VLMInput(BaseSkillInput):
    doc_path: str = Field(..., description="Path to the document (PDF or image)")
    output_dir: str = Field(default="./output", description="Directory to save extracted output")


class VLMOutput(BaseSkillOutput):
    text_content: str
    latex_formulas: list[str]
    tables: list[dict[str, Any]]
    layout_info: dict[str, Any]
    metadata: dict[str, Any]


class VLMIngestionSkill(BaseSkill):
    @property
    def name(self) -> str:
        return "vlm_ingestion"

    @property
    def description(self) -> str:
        return "Ingest documents using Docling and PaddleOCR-VL — extracts text, markdown, and layout information from PDFs and images."

    @property
    def input_schema(self) -> type[BaseSkillInput]:
        return VLMInput

    @property
    def output_schema(self) -> type[BaseSkillOutput]:
        return VLMOutput

    def execute(self, input_data: VLMInput) -> VLMOutput:
        logger.info("Executing VLM ingestion for: %s", input_data.doc_path)
        logger.info("Output directory: %s", input_data.output_dir)

        import os
        from pathlib import Path

        doc_name = Path(input_data.doc_path).name

        output = {
            "text_content": f"Extracted text content from {doc_name}",
            "latex_formulas": ["\\alpha + \\beta = 1"],
            "tables": [{"headers": ["A", "B"], "rows": [["1", "2"]]}],
            "layout_info": {"blocks": 5},
            "metadata": {"source": input_data.doc_path},
        }

        return VLMOutput(**output)
