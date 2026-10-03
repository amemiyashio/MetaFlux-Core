#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$root"
nix develop . --ignore-environment --keep HOME --keep USER \
  --command python3 -B agent/repo_entry/repo_adapterctl.py \
  --adapter "${AGENT_HARNESS_ADAPTER:-generic}" \
  --root "$root"
