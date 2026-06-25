from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict


class BaseSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BaseSkillOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BaseSkill(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def input_schema(self) -> type[BaseSkillInput]: ...

    @property
    @abstractmethod
    def output_schema(self) -> type[BaseSkillOutput]: ...

    def validate_input(self, data: dict) -> BaseSkillInput:
        return self.input_schema(**data)

    def validate_output(self, data: dict) -> BaseSkillOutput:
        return self.output_schema(**data)

    @abstractmethod
    def execute(self, input_data: BaseSkillInput) -> BaseSkillOutput: ...

    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        validated_input = self.validate_input(data)
        result = self.execute(validated_input)
        validated_output = self.validate_output(result.model_dump())
        return validated_output.model_dump()
