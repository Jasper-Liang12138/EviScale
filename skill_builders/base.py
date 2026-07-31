from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Protocol

from eviscale.contracts import SkillBankArtifact


@dataclass(frozen=True)
class BuildContext:
    config_path: Path
    config: Dict[str, Any]


class SkillBankBuilder(Protocol):
    builder_id: str
    builder_version: str
    task: str

    def build(self, context: BuildContext) -> SkillBankArtifact:
        ...
