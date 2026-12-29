#!/usr/bin/env bash
# Thin CLI entrypoint forwarding to the project-scoped metaflux-nix-gc plugin script.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec /usr/bin/env bash "$SCRIPT_DIR/../.agents/plugins/metaflux-nix-gc/scripts/nix-gc.sh" "$@"
