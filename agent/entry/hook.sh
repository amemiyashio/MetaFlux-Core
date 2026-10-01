#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$root"
nix develop . --ignore-environment --keep HOME --keep USER \
  --command python3 -B agent/entry/agentctl.py --json inspect
