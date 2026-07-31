from __future__ import annotations

from eviscale.contracts import SkillBankArtifact
from skill_builders.base import BuildContext
from skill_builders.registry import register_builder

from .builder import BuildSettings, build


class Task2SimpleKimiBuilder:
    builder_id = "task2.simple_kimi_v1"
    builder_version = "simple_kimi_v1"
    task = "task2"

    def build(self, context: BuildContext) -> SkillBankArtifact:
        return build(BuildSettings.from_payload(context.config))


register_builder(Task2SimpleKimiBuilder())
