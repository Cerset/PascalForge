#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# PascalForge One-Line Linux x64 Installer (v0.1.4, llama.cpp b13681, sm_61)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/install.sh | bash
# Options:
#   curl -fsSL ... | bash -s -- --dir ~/pascalforge-runtime --cn-mirror

set -euo pipefail

INSTALL_DIR="${PWD}/pascalforge-runtime"
VERSION="v0.1.4"
LLAMA_TAG="b13681"
CN_MIRROR=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)       INSTALL_DIR="$2"; shift 2 ;;
        --version)   VERSION="$2"; shift 2 ;;
        --cn-mirror) CN_MIRROR=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--dir INSTALL_DIR] [--version v0.1.4] [--cn-mirror]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

FULL_TGZ="PascalForge-${VERSION}-${LLAMA_TAG}-linux-x64-cuda12.6-sm61-full.tar.gz"
PLUG_TGZ="PascalForge-${VERSION}-${LLAMA_TAG}-linux-x64-cuda12.6-sm61-libggml-cuda.tar.gz"
HOST_TGZ="llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
REL_BASE="https://github.com/Cerset/PascalForge/releases/download/${VERSION}"
UP_BASE="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}"
RAW_BASE="https://raw.githubusercontent.com/Cerset/PascalForge/${VERSION}/scripts"

echo "============================================================"
echo "  PascalForge ${VERSION} (${LLAMA_TAG}) Linux x64 One-Click Installer"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[GPU] Detected:"
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader | sed 's/^/  /'
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader | grep -q '6\.1'; then
        echo "[WARN] No sm_61 (Compute Capability 6.1) Pascal GPU detected. This build targets Pascal GP10x only." >&2
    fi
else
    echo "[WARN] nvidia-smi not found. Ensure an NVIDIA R580-branch (or Pascal-compatible) driver is installed." >&2
fi

mkdir -p "${INSTALL_DIR}"
INSTALL_DIR="$(cd "${INSTALL_DIR}" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[STEP] Downloading ${FULL_TGZ}..."
if curl -fL --retry 3 -o "${TMP_DIR}/${FULL_TGZ}" "${REL_BASE}/${FULL_TGZ}" 2>/dev/null; then
    echo "[STEP] Extracting all-in-one bundle into ${INSTALL_DIR}..."
    tar -xzf "${TMP_DIR}/${FULL_TGZ}" -C "${INSTALL_DIR}"
else
    echo "[INFO] Full bundle not found; combining official ${HOST_TGZ} + ${PLUG_TGZ}..."
    curl -fL --retry 3 -o "${TMP_DIR}/${HOST_TGZ}" "${UP_BASE}/${HOST_TGZ}"
    curl -fL --retry 3 -o "${TMP_DIR}/${PLUG_TGZ}" "${REL_BASE}/${PLUG_TGZ}"
    mkdir -p "${TMP_DIR}/host" "${TMP_DIR}/plug"
    tar -xzf "${TMP_DIR}/${HOST_TGZ}" -C "${TMP_DIR}/host"
    tar -xzf "${TMP_DIR}/${PLUG_TGZ}" -C "${TMP_DIR}/plug"
    HOST_BIN_DIR="$(dirname "$(find "${TMP_DIR}/host" -name llama-server -type f | head -n1)")"
    cp -a "${HOST_BIN_DIR}/." "${INSTALL_DIR}/"
    PLUG_SO="$(find "${TMP_DIR}/plug" -name 'libggml-cuda.so*' -type f | head -n1)"
    cp -f "${PLUG_SO}" "${INSTALL_DIR}/libggml-cuda.so"
fi

if [[ ! -f "${INSTALL_DIR}/setup-cuda-runtime.sh" ]]; then
    curl -fL --retry 3 -o "${INSTALL_DIR}/setup-cuda-runtime.sh" "${RAW_BASE}/setup-cuda-runtime.sh"
fi
chmod +x "${INSTALL_DIR}/setup-cuda-runtime.sh"

EXTRA_ARGS=()
if [[ "${CN_MIRROR}" -eq 1 ]]; then
    EXTRA_ARGS+=(--cn-mirror)
fi
"${INSTALL_DIR}/setup-cuda-runtime.sh" --dir "${INSTALL_DIR}" "${EXTRA_ARGS[@]}"

echo ""
echo "============================================================"
echo "  Installation Complete! -> ${INSTALL_DIR}"
echo "  Use llama-server / llama-cli as usual (set CUDA_DEVICE_ORDER=PCI_BUS_ID)."
echo "  Recommended for Gemma 2/3/4: -fa on -ctk q8_0 -ctv q8_0"
echo "============================================================"
