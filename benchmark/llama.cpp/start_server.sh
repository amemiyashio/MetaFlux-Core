#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-12}"

DEFAULT_MODEL="$REPO_ROOT/benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
if [[ "${1:-}" == -* ]] || [ -z "${1:-}" ]; then
    MODEL_FILE="$DEFAULT_MODEL"
else
    MODEL_FILE="$1"
    shift || true
fi

# Find llama-server binary
LLAMA_SERVER="/nix/store/5m3hrzv6gsh3wijbrm0145s1rp8c38rh-llama-cpp-0.4.1/bin/llama-server"
if [ ! -f "$LLAMA_SERVER" ]; then
    LLAMA_SERVER="$(find /nix/store -maxdepth 3 -name llama-server -type f 2>/dev/null | head -n 1)"
fi

if [ -z "$LLAMA_SERVER" ] || [ ! -x "$LLAMA_SERVER" ]; then
    echo "ERROR: llama-server binary not found!"
    exit 1
fi

ACCEL_LIB="$SCRIPT_DIR/libmetaflux_accel.so"
if [ ! -f "$ACCEL_LIB" ]; then
    echo "Acceleration library missing. Compiling..."
    "$SCRIPT_DIR/build_accel.sh"
fi

echo "================================================================================"
echo ">>> Starting MetaFlux-Accelerated llama.cpp Web & API Server <<<"
echo "  Hardware Target : AMD Radeon 780M APU (gfx1103)"
echo "  MMIO Doorbell   : Direct /dev/kfd (0 Syscalls)"
echo "  Acceleration Lib: $ACCEL_LIB"
echo "  Model           : $MODEL_FILE"
echo "  Local Web UI    : http://localhost:$PORT/"
echo "  LAN Web UI      : http://192.168.30.180:$PORT/"
echo "  Context Size    : $CTX | Threads: $THREADS"
echo "================================================================================"

export LD_PRELOAD="$ACCEL_LIB"
export GGML_NO_IQ_PANEL=1
export LLAMA_ARG_REPACK=0
exec "$LLAMA_SERVER" \
  -m "$MODEL_FILE" \
  --host "$HOST" \
  --port "$PORT" \
  -c "$CTX" \
  -t "$THREADS" \
  --parallel 1 \
  --no-repack \
  --chat-template chatml
