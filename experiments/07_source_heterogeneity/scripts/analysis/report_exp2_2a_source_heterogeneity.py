from __future__ import annotations

import sys

from scripts.analysis.exp2_2a_source_heterogeneity import main


if __name__ == "__main__":
    raise SystemExit(main(["report", *sys.argv[1:]]))
