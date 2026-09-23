#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="$SCRIPT_DIR/models/qwen2.5-7b"
MODEL_FILE="$MODEL_DIR/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
PORT="${PORT:-8080}"
THREADS="${THREADS:-12}"
CTX="${CTX:-4096}"

LLAMA_SERVER="/nix/store/5m3hrzv6gsh3wijbrm0145s1rp8c38rh-llama-cpp-0.4.1/bin/llama-server"

# Ensure direct native ABI provider libraries are linked without transitional hooks
export LD_LIBRARY_PATH="$WORKSPACE_ROOT/tmp/build/dev/plugins/compat/cuda/abi/driver:$WORKSPACE_ROOT/tmp/build/dev/plugins/compat/cuda/libraries/cublas:${LD_LIBRARY_PATH:-}"

echo "================================================================="
echo "  Starting llama.cpp Server with Qwen2.5-7B-Instruct (4-bit)"
echo "  Model: $MODEL_FILE"
echo "  Listening: http://0.0.0.0:$PORT/"
echo "  Context Size: $CTX | Threads: $THREADS (Zen 4 AVX-512)"
echo "  Native CUDA/cuBLAS Provider: $WORKSPACE_ROOT/tmp/build/dev/plugins/compat/cuda"
echo "================================================================="

exec "$LLAMA_SERVER" \
  -m "$MODEL_FILE" \
  --host 0.0.0.0 \
  --port "$PORT" \
  -c "$CTX" \
  -t "$THREADS" \
  --parallel 1 \
  --chat-template chatml
