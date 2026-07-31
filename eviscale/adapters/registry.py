from __future__ import annotations

from typing import Callable, Dict

from eviscale.ports import TaskAdapter


AdapterFactory = Callable[[], TaskAdapter]
_REGISTRY: Dict[str, AdapterFactory] = {}


def register_adapter(identity: str, factory: AdapterFactory) -> None:
    key = str(identity).strip()
    if not key:
        raise ValueError("adapter identity must not be empty")
    _REGISTRY[key] = factory


def create_adapter(identity: str) -> TaskAdapter:
    if not _REGISTRY:
        from eviscale.adapters.reference_text_qa import ReferenceTextQAAdapter
        from eviscale.adapters.task2 import Task2Adapter

        register_adapter(ReferenceTextQAAdapter.identity, ReferenceTextQAAdapter)
        register_adapter(Task2Adapter.identity, Task2Adapter)
        register_adapter("task2", Task2Adapter)
    try:
        return _REGISTRY[identity]()
    except KeyError as exc:
        raise KeyError(f"unknown task adapter: {identity}") from exc
