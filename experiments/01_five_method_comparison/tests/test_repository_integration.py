from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_eviscale.py"
SPEC = importlib.util.spec_from_file_location("five_method_run_eviscale", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_eviscale_wrapper_resolves_the_repository_core() -> None:
    assert MODULE.REPOSITORY_ROOT == Path(__file__).resolve().parents[3]
    assert MODULE.CORE_RUNNER.is_file()
