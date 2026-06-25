import importlib
import logging
import pkgutil
from pathlib import Path
from typing import Any

from skills.base import BaseSkill

logger = logging.getLogger(__name__)


class SkillRegistry:
    _instance: "SkillRegistry | None" = None
    _skills: dict[str, BaseSkill] = {}

    def __new__(cls) -> "SkillRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, skill: BaseSkill) -> None:
        if skill.name in self._skills:
            logger.warning("Overwriting skill: %s", skill.name)
        self._skills[skill.name] = skill
        logger.info("Registered skill: %s", skill.name)

    def get(self, name: str) -> BaseSkill:
        if name not in self._skills:
            raise KeyError(f"Skill '{name}' not found. Available: {list(self._skills)}")
        return self._skills[name]

    def list_skills(self) -> list[dict[str, Any]]:
        return [
            {
                "name": skill.name,
                "description": skill.description,
            }
            for skill in self._skills.values()
        ]

    def discover(self, package_path: str | None = None) -> None:
        if package_path is None:
            package_path = str(Path(__file__).parent)
        package_name = Path(package_path).name

        for mod_info in pkgutil.iter_modules([package_path]):
            if mod_info.name == "base" or mod_info.name.startswith("_"):
                continue
            try:
                module = importlib.import_module(f"skills.{mod_info.name}")
            except Exception:
                logger.exception("Failed to import skill module: %s", mod_info.name)
                continue

            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, BaseSkill)
                    and attr is not BaseSkill
                ):
                    try:
                        instance = attr()
                        self.register(instance)
                    except Exception:
                        logger.exception(
                            "Failed to instantiate skill: %s.%s",
                            mod_info.name,
                            attr_name,
                        )


registry = SkillRegistry()
registry.discover()
