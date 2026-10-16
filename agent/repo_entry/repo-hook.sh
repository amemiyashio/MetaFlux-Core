#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
# Preserve the invoking directory until the shared project-scope check runs.
exec python3 -B "$root/agent/repo_entry/repo_write_hook.py" --repo-lifecycle
