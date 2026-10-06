#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$root"
exec python3 -B agent/repo_entry/repo_write_hook.py -- \
  nix develop . --ignore-environment --keep HOME --keep USER \
  --keep TMPDIR --keep TMP --keep TEMP --keep XDG_CACHE_HOME \
  --command python3 -B agent/repo_entry/repo_adapterctl.py \
  --adapter "${AGENT_HARNESS_ADAPTER:-generic}" \
  --root "$root"
