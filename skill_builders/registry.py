from __future__ import annotations

from typing import Dict

from .base import SkillBankBuilder


_BUILDERS: Dict[str, SkillBankBuilder] = {}


def register_builder(builder: SkillBankBuilder) -> None:
    if builder.builder_id in _BUILDERS:
        raise ValueError(f"duplicate Skill Builder: {builder.builder_id}")
    _BUILDERS[builder.builder_id] = builder


def get_builder(builder_id: str) -> SkillBankBuilder:
    if builder_id not in _BUILDERS:
        available = ", ".join(sorted(_BUILDERS)) or "none"
        raise KeyError(f"unknown Skill Builder {builder_id!r}; available: {available}")
    return _BUILDERS[builder_id]


def builder_ids() -> tuple[str, ...]:
    return tuple(sorted(_BUILDERS))
