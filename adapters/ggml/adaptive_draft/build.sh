#!/usr/bin/env bash
# Build an isolated opt-in server from the same source pin as the stock client.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(cd "${HERE}/../../.." && pwd)"
COMMON="$(git -C "${WORK}" rev-parse --path-format=absolute --git-common-dir)"
ROOT="$(dirname "${COMMON}")"
STAGE="${ROOT}/tmp/build/llama.cpp-adaptive-draft"
SOURCE="${STAGE}/source"
SERVER="${SOURCE}/tools/server"
MANIFEST="${WORK}/toolchains/llama-cpp-client-1.json"

[[ -n "${IN_NIX_SHELL:-}" ]] || { echo 'build requires the rocm Nix shell' >&2; exit 2; }
[[ $# == 0 ]] || { echo 'usage: build.sh' >&2; exit 2; }
mkdir -p "${STAGE}"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror "${HERE}/policy_test.cpp" -o "${STAGE}/policy-test"
"${STAGE}/policy-test"
PIN="$(sha256sum "${MANIFEST}" | cut -d ' ' -f 1)"
if [[ ! -f "${STAGE}/manifest.sha256" || "$(cat "${STAGE}/manifest.sha256")" != "${PIN}" ]]; then
    cmake -E rm -rf "${SOURCE}" "${STAGE}/client"
    python3 -B "${WORK}/adapters/ggml/materialize_client_headers.py" --extract-all \
        "${MANIFEST}" "${ROOT}/tmp/build/llama_cpp-backend" "${SOURCE}"
    cp "${SERVER}/server-context.cpp" "${STAGE}/server-context.stock.cpp"
    printf '%s\n' "${PIN}" > "${STAGE}/manifest.sha256"
fi

patch --silent --batch --forward --output "${STAGE}/server-context.patched.cpp" \
    "${STAGE}/server-context.stock.cpp" "${HERE}/server-context.patch"
if ! cmp -s "${STAGE}/server-context.patched.cpp" "${SERVER}/server-context.cpp"; then
    cp "${STAGE}/server-context.patched.cpp" "${SERVER}/server-context.cpp"
fi
cmake -E copy_if_different "${HERE}/metaflux-adaptive-draft.h" "${SERVER}/metaflux-adaptive-draft.h"

cmake -S "${SOURCE}" -B "${STAGE}/client" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DGGML_BACKEND_DL=ON -DGGML_CCACHE=OFF \
    -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "${STAGE}/client" --target llama-server --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
