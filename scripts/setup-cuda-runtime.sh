#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# PascalForge Linux x64 CUDA 12.6 Runtime Helper
# Checks for CUDA 12.6-12.9 runtime libraries (libcudart.so.12, libcublas.so.12, libcublasLt.so.12).
# If missing, downloads official NVIDIA PyPI CUDA 12.6 manylinux wheels (SHA-256 verified)
# and extracts ONLY those 3 shared libraries into <target_dir>/ — no CUDA Toolkit required.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}"
FORCE_DOWNLOAD=0
CN_MIRROR="${PASCALFORGE_CN_MIRROR:-0}"
PROXY="${PASCALFORGE_PROXY:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)            TARGET_DIR="$2"; shift 2 ;;
        --force-download) FORCE_DOWNLOAD=1; shift ;;
        --cn-mirror)      CN_MIRROR=1; shift ;;
        --proxy)          PROXY="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--dir TARGET_DIR] [--force-download] [--cn-mirror] [--proxy URL]"
            echo "Env:   PASCALFORGE_CN_MIRROR=1, PASCALFORGE_PROXY=http://host:port"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${TARGET_DIR}"
LIB_DIR="${TARGET_DIR}"

RT_NAME="nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl"
RT_URL="https://files.pythonhosted.org/packages/f0/62/65c05e161eeddbafeca24dc461f47de550d9fa8a7e04eb213e32b55cfd99/${RT_NAME}"
RT_CN="https://pypi.tuna.tsinghua.edu.cn/packages/f0/62/65c05e161eeddbafeca24dc461f47de550d9fa8a7e04eb213e32b55cfd99/${RT_NAME}"
RT_SHA="a84d15d5e1da416dd4774cb42edf5e954a3e60cc945698dc1d5be02321c44dc8"

BL_NAME="nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
BL_URL="https://files.pythonhosted.org/packages/af/eb/ff4b8c503fa1f1796679dce648854d58751982426e4e4b37d6fce49d259c/${BL_NAME}"
BL_CN="https://pypi.tuna.tsinghua.edu.cn/packages/af/eb/ff4b8c503fa1f1796679dce648854d58751982426e4e4b37d6fce49d259c/${BL_NAME}"
BL_SHA="08ed2686e9875d01b58e3cb379c6896df8e76c75e0d4a7f7dace3d7b6d9ef8eb"

has_cuda126_in_dir() {
    local d="$1"
    [[ -f "${d}/libcudart.so.12" && -f "${d}/libcublas.so.12" && -f "${d}/libcublasLt.so.12" ]] || return 1
    # Check realpath/soname or versioned file for 12.6-12.9
    if ls "${d}"/libcudart.so.12.[6-9]* >/dev/null 2>&1; then
        return 0
    fi
    if [[ "${d}" == "${LIB_DIR}" && -f "${LIB_DIR}/.cuda126_ok" ]]; then
        return 0
    fi
    return 1
}

find_system_cuda126() {
    local candidates=("${LIB_DIR}")
    for v in 12.9 12.8 12.7 12.6; do
        candidates+=("/usr/local/cuda-${v}/lib64" "/usr/local/cuda-${v}/targets/x86_64-linux/lib")
    done
    candidates+=("/usr/local/cuda/lib64" "/usr/lib/x86_64-linux-gnu")
    for d in "${candidates[@]}"; do
        if [[ -d "${d}" ]] && has_cuda126_in_dir "${d}"; then
            echo "${d}"
            return 0
        fi
    done
    return 1
}

extract_so_from_whl() {
    local whl="$1"
    shift
    if command -v unzip >/dev/null 2>&1; then
        for so in "$@"; do
            unzip -ojq "${whl}" "*/${so}" -d "${LIB_DIR}"
        done
    elif command -v python3 >/dev/null 2>&1; then
        python3 - "${whl}" "${LIB_DIR}" "$@" <<'PY'
import os, sys, zipfile
whl, out_dir, targets = sys.argv[1], sys.argv[2], set(sys.argv[3:])
with zipfile.ZipFile(whl) as zf:
    for info in zf.infolist():
        name = os.path.basename(info.filename)
        if name in targets:
            with zf.open(info) as src, open(os.path.join(out_dir, name), 'wb') as dst:
                dst.write(src.read())
PY
    else
        echo "Error: need either 'unzip' or 'python3' to extract CUDA runtime libraries." >&2
        exit 1
    fi
}

echo "=== PascalForge Linux CUDA 12.6 Runtime Setup ==="
NEED_DL=1
if [[ "${FORCE_DOWNLOAD}" -eq 0 ]]; then
    if FOUND_DIR="$(find_system_cuda126)"; then
        echo "[OK] Found CUDA 12.6-12.9 runtime libraries in: ${FOUND_DIR}"
        NEED_DL=0
    fi
fi

if [[ "${NEED_DL}" -eq 1 ]]; then
    echo "[INFO] No CUDA 12.6-12.9 runtime found on system. Downloading official NVIDIA PyPI CUDA 12.6 wheels (~376 MB, one-time)..."
    mkdir -p "${LIB_DIR}"
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT

    dl_and_verify() {
        local url="$1" out="$2" expected="$3"
        echo "[STEP] Downloading $(basename "${out}")..."
        if [[ -n "${PROXY}" ]]; then
            curl -fL --retry 3 -x "${PROXY}" -o "${out}" "${url}"
        else
            curl -fL --retry 3 -o "${out}" "${url}"
        fi
        local actual
        actual="$(sha256sum "${out}" | awk '{print tolower($1)}')"
        if [[ "${actual}" != "${expected}" ]]; then
            echo "Error: SHA-256 mismatch for ${out} (expected ${expected}, got ${actual})" >&2
            exit 1
        fi
        echo "[OK] Verified SHA-256: ${actual:0:16}..."
    }

    if [[ "${CN_MIRROR}" -eq 1 ]]; then
        dl_and_verify "${RT_CN}" "${TMP_DIR}/${RT_NAME}" "${RT_SHA}"
        dl_and_verify "${BL_CN}" "${TMP_DIR}/${BL_NAME}" "${BL_SHA}"
    else
        dl_and_verify "${RT_URL}" "${TMP_DIR}/${RT_NAME}" "${RT_SHA}"
        dl_and_verify "${BL_URL}" "${TMP_DIR}/${BL_NAME}" "${BL_SHA}"
    fi

    mkdir -p "${TMP_DIR}/cuda-stage"
    local_extract_to_stage() {
        local orig_lib="${LIB_DIR}"
        LIB_DIR="${TMP_DIR}/cuda-stage"
        extract_so_from_whl "$@"
        LIB_DIR="${orig_lib}"
    }
    local_extract_to_stage "${TMP_DIR}/${RT_NAME}" libcudart.so.12
    local_extract_to_stage "${TMP_DIR}/${BL_NAME}" libcublas.so.12 libcublasLt.so.12
    cp -f "${TMP_DIR}/cuda-stage/libcudart.so.12" "${TMP_DIR}/cuda-stage/libcublas.so.12" "${TMP_DIR}/cuda-stage/libcublasLt.so.12" "${LIB_DIR}/"
    touch "${LIB_DIR}/.cuda126_ok"
    echo "[OK] Installed libcudart.so.12, libcublas.so.12, libcublasLt.so.12 into ${LIB_DIR}"
fi

if [[ -x "${TARGET_DIR}/llama-server" ]]; then
    echo "[STEP] Verifying Pascal CUDA device detection..."
    CUDA_DEVICE_ORDER=PCI_BUS_ID "${TARGET_DIR}/llama-server" --list-devices
fi
