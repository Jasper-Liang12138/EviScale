#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.json"


def main() -> int:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    checked = 0
    for module in payload["modules"]:
        for relative in module["required_files"]:
            path = ROOT / module["name"] / relative
            if not path.is_file():
                errors.append(f"missing: {path.relative_to(ROOT)}")
            else:
                checked += 1
    if errors:
        print("\n".join(errors))
        return 1
    print(
        f"validated {len(payload['modules'])} modules "
        f"and {checked} required files"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
