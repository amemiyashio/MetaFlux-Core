#!/usr/bin/env bash
# Build only the manifest-pinned stock client in this repository's tmp/.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
[[ -n "${IN_NIX_SHELL:-}" ]] || { echo 'build requires the rocm Nix shell' >&2; exit 2; }
SOURCE="${REPO_ROOT}/tmp/build/llama.cpp-source"
CLIENT="${REPO_ROOT}/tmp/build/llama.cpp-client"

# Reuse only the exact client package and telemetry recipe, never an old baseline hash.
if python3 -B "${REPO_ROOT}/plugins/compat/llama_cpp/materialize_client_headers.py" --cache-valid \
    "${REPO_ROOT}/toolchains/llama-cpp-client-1.json" "${CLIENT}"; then
  if [[ "${1:-}" == --client-only ]]; then exit 0; fi
else
mkdir -p "${REPO_ROOT}/tmp/build/llama_cpp-backend"
python3 "${REPO_ROOT}/plugins/compat/llama_cpp/materialize_client_headers.py" --extract-all \
  "${REPO_ROOT}/toolchains/llama-cpp-client-1.json" "${REPO_ROOT}/tmp/build/llama_cpp-backend" "${SOURCE}"
# Remove generated UI assets so upstream never embeds stale or latest downloads.
cmake -E rm -rf "${CLIENT}/tools/ui"
cmake -S "${SOURCE}" -B "${CLIENT}" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DGGML_BACKEND_DL=ON -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "${CLIENT}" --target llama-cli llama-server llama --parallel 2
python3 -B "${REPO_ROOT}/plugins/compat/llama_cpp/materialize_client_headers.py" --record-cache \
    "${REPO_ROOT}/toolchains/llama-cpp-client-1.json" "${CLIENT}"
fi
if [[ "${1:-}" == --client-only ]]; then exit 0; fi
cmake --preset release -DMETAFLUX_BUILD_LLAMA_BACKEND=ON \
  -DMETAFLUX_LLAMA_CPP_SOURCE="${SOURCE}" -DMETAFLUX_LLAMA_CPP_LIBRARY="${CLIENT}/bin/libggml-base.so"
cmake --build --preset release --target metaflux_ggml_backend metaflux_ggml_w4a16_parity metaflux_serving_quality metaflux_serving_selection --parallel 2
