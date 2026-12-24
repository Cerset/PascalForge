#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-click Linux / Bash build helper for PascalForge v0.1.4 (llama.cpp b13681, sm_61).

set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_REL="patches/pascalforge-b13681-v0.1.4.patch"
PATCH_PATH="${REPO_ROOT}/${PATCH_REL}"
MANIFEST_PATH="${REPO_ROOT}/SHA256SUMS.txt"
BASE_COMMIT="1d113fe07aaf9ab8cd2348b386df10c6df711374"

LLAMA_DIR="${REPO_ROOT}/../llama.cpp"
BUILD_DIR="build"
JOBS="$(command -v nproc >/dev/null 2>&1 && nproc || echo 7)"
ARCH="61-real"
WITH_TESTS=0
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-dir)  LLAMA_DIR="$2"; shift 2 ;;
        --build-dir)  BUILD_DIR="$2"; shift 2 ;;
        --jobs|-j)    JOBS="$2"; shift 2 ;;
        --arch)       ARCH="$2"; shift 2 ;;
        --with-tests) WITH_TESTS=1; shift ;;
        --check-only) CHECK_ONLY=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--llama-dir DIR] [--build-dir DIR] [--jobs N] [--arch 61-real] [--with-tests] [--check-only]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ! -f "${PATCH_PATH}" ]]; then
    echo "Error: patch file not found: ${PATCH_PATH}" >&2
    exit 1
fi

if [[ -f "${MANIFEST_PATH}" ]]; then
    expected="$(awk -v f="${PATCH_REL}" '$2 == f { print tolower($1); exit }' "${MANIFEST_PATH}")"
    if [[ -z "${expected}" ]]; then
        echo "Error: manifest missing entry for ${PATCH_REL}" >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "${PATCH_PATH}" | awk '{ print tolower($1) }')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "${PATCH_PATH}" | awk '{ print tolower($1) }')"
    else
        echo "Error: neither sha256sum nor shasum found." >&2
        exit 1
    fi
    if [[ "${actual}" != "${expected}" ]]; then
        echo "Error: SHA-256 mismatch for ${PATCH_REL} (expected ${expected}, got ${actual})" >&2
        exit 1
    fi
    echo "[OK] Patch SHA-256 verified: ${actual}"
fi

for tool in git cmake nvcc; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "Error: required tool '${tool}' not found on PATH." >&2
        exit 1
    fi
done

if ! nvcc --version | grep -q 'release 12\.'; then
    echo "[WARN] CUDA 12.x is required for Pascal (sm_61). CUDA 13+ removed Pascal offline compilation." >&2
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    if [[ -d "${LLAMA_DIR}/.git" ]]; then
        if git -C "${LLAMA_DIR}" apply --check "${PATCH_PATH}" 2>/dev/null; then
            echo "[OK] CheckOnly: patch applies cleanly to ${LLAMA_DIR}."
        elif git -C "${LLAMA_DIR}" apply --reverse --check "${PATCH_PATH}" 2>/dev/null; then
            echo "[OK] CheckOnly: patch is already applied in ${LLAMA_DIR}."
        else
            echo "Error: ${LLAMA_DIR} does not match clean b13681 or applied v0.1.4." >&2
            exit 1
        fi
    else
        echo "[OK] CheckOnly: prerequisites and patch checksum verified (llama.cpp not yet cloned)."
    fi
    exit 0
fi

if [[ ! -d "${LLAMA_DIR}" ]]; then
    echo "[STEP] Cloning llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

cd "${LLAMA_DIR}"

if [[ "$(git rev-parse HEAD)" != "${BASE_COMMIT}" ]]; then
    echo "[STEP] Checking out b13681 (${BASE_COMMIT})..."
    git checkout "${BASE_COMMIT}"
fi

if git apply --reverse --check "${PATCH_PATH}" 2>/dev/null; then
    echo "[OK] PascalForge v0.1.4 patch is already applied."
else
    git apply --check "${PATCH_PATH}"
    echo "[STEP] Applying PascalForge v0.1.4 patch..."
    git apply "${PATCH_PATH}"
fi

CMAKE_ARGS=(
    -S .
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_CUDA=ON
    "-DCMAKE_CUDA_ARCHITECTURES=${ARCH}"
    -DGGML_CUDA_FORCE_MMQ=ON
    -DGGML_CUDA_NO_VMM=ON
    -DGGML_CUDA_GRAPHS=ON
    -DGGML_CUDA_FA=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_UI=OFF
)

if [[ "${WITH_TESTS}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DLLAMA_BUILD_TESTS=ON)
else
    CMAKE_ARGS+=(-DLLAMA_BUILD_TESTS=OFF)
fi

if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS=(-G Ninja "${CMAKE_ARGS[@]}")
fi

echo "[STEP] Configuring CMake..."
cmake "${CMAKE_ARGS[@]}"

TARGETS=(ggml-cuda llama-server llama-cli llama-bench)
if [[ "${WITH_TESTS}" -eq 1 ]]; then
    TARGETS+=(test-backend-ops llama-perplexity)
fi

echo "[STEP] Building targets: ${TARGETS[*]}..."
cmake --build "${BUILD_DIR}" --parallel "${JOBS}" --target "${TARGETS[@]}"

echo "[DONE] Build succeeded. Binaries are in: $(pwd)/${BUILD_DIR}/bin"
