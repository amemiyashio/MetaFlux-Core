#!/usr/bin/env bash
# Build only the manifest-pinned stock client in this repository's tmp/.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
[[ -n "${IN_NIX_SHELL:-}" ]] || { echo 'build requires the rocm Nix shell' >&2; exit 2; }
SOURCE="${REPO_ROOT}/tmp/build/llama.cpp-source"
CLIENT="${REPO_ROOT}/tmp/build/llama.cpp-client"

# Check if baseline client binary already exists and matches the baseline digest
BASELINE_MANIFEST="${REPO_ROOT}/agent/agent_tmp/serving-baseline/repo-baseline.json"
EXPECTED_DIGEST=""
if [[ -f "${BASELINE_MANIFEST}" ]]; then
    EXPECTED_DIGEST="$(python3 -c "import json; print(json.load(open('${BASELINE_MANIFEST}'))['repo_input_identity'].get('repo_client_digest', ''))" 2>/dev/null || true)"
fi

ACTUAL_DIGEST=""
if [[ -f "${CLIENT}/bin/llama-cli" ]]; then
    ACTUAL_DIGEST="$(sha256sum "${CLIENT}/bin/llama-cli" 2>/dev/null | awk '{print $1}')"
fi

if [[ -n "${EXPECTED_DIGEST}" && "${ACTUAL_DIGEST}" != "${EXPECTED_DIGEST}" ]]; then
    COMMON_GIT="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    if [[ -n "${COMMON_GIT}" ]]; then
        PRIMARY_ROOT="$(dirname "${COMMON_GIT}")"
        if [[ -f "${PRIMARY_ROOT}/tmp/build/llama.cpp-client/bin/llama-cli" ]]; then
            PRIMARY_DIGEST="$(sha256sum "${PRIMARY_ROOT}/tmp/build/llama.cpp-client/bin/llama-cli" 2>/dev/null | awk '{print $1}')"
            if [[ "${PRIMARY_DIGEST}" == "${EXPECTED_DIGEST}" ]]; then
                mkdir -p "${CLIENT}/bin"
                cp -a -f "${PRIMARY_ROOT}/tmp/build/llama.cpp-client/bin"/* "${CLIENT}/bin/" 2>/dev/null || true
                ACTUAL_DIGEST="${PRIMARY_DIGEST}"
            fi
        fi
    fi
fi

if [[ "${1:-}" == --client-only && -x "${CLIENT}/bin/llama-cli" && -f "${CLIENT}/bin/libggml-base.so" ]]; then
    if [[ -z "${EXPECTED_DIGEST}" || "${ACTUAL_DIGEST}" == "${EXPECTED_DIGEST}" ]]; then
        exit 0
    fi
fi

mkdir -p "${REPO_ROOT}/tmp/build/llama_cpp-backend"
python3 "${REPO_ROOT}/plugins/compat/llama_cpp/materialize_client_headers.py" --extract-all \
  "${REPO_ROOT}/toolchains/llama-cpp-client-1.json" "${REPO_ROOT}/tmp/build/llama_cpp-backend" "${SOURCE}"
cmake -S "${SOURCE}" -B "${CLIENT}" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DGGML_BACKEND_DL=ON -DGGML_CCACHE=OFF
cmake --build "${CLIENT}" --target llama-cli llama --parallel 2
if [[ "${1:-}" == --client-only ]]; then exit 0; fi
cmake --preset release -DMETAFLUX_BUILD_LLAMA_BACKEND=ON \
  -DMETAFLUX_LLAMA_CPP_SOURCE="${SOURCE}" -DMETAFLUX_LLAMA_CPP_LIBRARY="${CLIENT}/bin/libggml-base.so"
cmake --build --preset release --target metaflux_ggml_backend metaflux_ggml_w4a16_parity metaflux_serving_quality --parallel 2
