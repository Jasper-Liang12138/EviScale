from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

from pcb_aha.contracts import SkillBankArtifact
from skill_builders.base import BuildContext
from skill_builders.registry import register_builder

from . import runner


_PATH_FIELDS = {
    "manifest", "training_signature_cache", "baseline_raw_cache", "out",
    "trace_out", "legacy_bank", "image_root",
}


class Task2V42Builder:
    builder_id = "task2.v42"
    builder_version = "v4.2"
    task = "task2"

    def build(self, context: BuildContext) -> SkillBankArtifact:
        values: Dict[str, Any] = dict(context.config)
        for field in _PATH_FIELDS:
            if field in values and values[field] is not None:
                values[field] = Path(values[field])
        payload = runner.run(SimpleNamespace(**values))
        manifest = Path(values["manifest"])
        artifact = SkillBankArtifact(
            schema_version="1.0",
            builder_id=self.builder_id,
            builder_version=self.builder_version,
            task=self.task,
            source_manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            build_config={key: str(value) if isinstance(value, Path) else value for key, value in values.items()},
            skills=list(payload.get("skills", [])),
            validation_summary=dict(payload.get("build_summary", {})),
            provenance={"config_path": str(context.config_path), "trace_path": str(values["trace_out"])},
        )
        Path(values["out"]).write_text(
            json.dumps(artifact.to_payload(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return artifact


register_builder(Task2V42Builder())
