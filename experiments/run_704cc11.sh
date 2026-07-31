#!/usr/bin/env bash
set -euo pipefail
CORE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${CORE}/scripts/repro/reproduce_704cc11.sh" "$@"
