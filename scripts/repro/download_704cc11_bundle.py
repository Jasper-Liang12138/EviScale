#!/usr/bin/env python3
from __future__ import annotations

import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.repro.bundle import RELEASE_MANIFEST, download_release


def main() -> int:
    destination = ROOT / "repro_data"
    cache_directory = destination / ".downloads"
    release_manifest = json.loads(
        (ROOT / RELEASE_MANIFEST).read_text(encoding="utf-8")
    )
    expected_sha256 = str(release_manifest.get("sha256") or "").strip().lower()
    if len(expected_sha256) != 64:
        raise RuntimeError(
            "The reproduction Release has not been published and pinned yet."
        )
    release_url = os.environ.get("PCB_AHA_REPRO_RELEASE_URL")
    kwargs = {
        "destination": destination,
        "cache_directory": cache_directory,
        "expected_sha256": expected_sha256,
    }
    if release_url:
        kwargs["release_base_url"] = release_url
    metadata = download_release(**kwargs)
    print(
        "Reproduction bundle ready: "
        f"{metadata['selection']['sample_count']} samples, "
        f"{metadata['selection']['asset_count']} assets."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
