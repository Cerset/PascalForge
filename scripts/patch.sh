#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# PascalForge One-Line In-Place Patcher for Linux x64 (v0.2.0 / llama.cpp b13707, sm_61)
# Verified ABI-compatible with official llama.cpp Stable v1.2.0 (b13368) through Nightly b13727.
#
# Usage inside an existing llama.cpp directory:
#   curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.sh | bash
#
# Optional env vars:
#   PASCALFORGE_CN_MIRROR=1          # Use Tsinghua PyPI mirror for CUDA 12.6 runtime libs
#   PASCALFORGE_VERSION=v0.2.0       # Override release tag
#   PASCALFORGE_LOCAL_ARCHIVE=/path  # Use a local .tar.gz instead of downloading

set -euo pipefail

VERSION="${PASCALFORGE_VERSION:-v0.2.0}"
if [[ -n "${PASCALFORGE_LLAMA_TAG:-}" ]]; then
    LLAMA_TAG="${PASCALFORGE_LLAMA_TAG}"
elif [[ "${VERSION}" == "v0.1.4" ]]; then
    LLAMA_TAG="b13681"
else
    LLAMA_TAG="b13707"
fi
CN_MIRROR="${PASCALFORGE_CN_MIRROR:-0}"
LOCAL_ARCHIVE="${PASCALFORGE_LOCAL_ARCHIVE:-}"
TARGET_DIR="${PWD}"
VERIFIED_MIN_BUILD=13368
VERIFIED_MAX_BUILD=13727

PLUG_TGZ="PascalForge-${VERSION}-${LLAMA_TAG}-linux-x64-cuda12.6-sm61-libggml-cuda.tar.gz"
FULL_TGZ="PascalForge-${VERSION}-${LLAMA_TAG}-linux-x64-cuda12.6-sm61-full.tar.gz"
REL_BASE="https://github.com/Cerset/PascalForge/releases/download/${VERSION}"

RT_NAME="nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.whl"
RT_URL="https://files.pythonhosted.org/packages/f0/62/65c05e161eeddbafeca24dc461f47de550d9fa8a7e04eb213e32b55cfd99/${RT_NAME}"
RT_CN="https://pypi.tuna.tsinghua.edu.cn/packages/f0/62/65c05e161eeddbafeca24dc461f47de550d9fa8a7e04eb213e32b55cfd99/${RT_NAME}"
RT_SHA="a84d15d5e1da416dd4774cb42edf5e954a3e60cc945698dc1d5be02321c44dc8"

BL_NAME="nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
BL_URL="https://files.pythonhosted.org/packages/af/eb/ff4b8c503fa1f1796679dce648854d58751982426e4e4b37d6fce49d259c/${BL_NAME}"
BL_CN="https://pypi.tuna.tsinghua.edu.cn/packages/af/eb/ff4b8c503fa1f1796679dce648854d58751982426e4e4b37d6fce49d259c/${BL_NAME}"
BL_SHA="08ed2686e9875d01b58e3cb379c6896df8e76c75e0d4a7f7dace3d7b6d9ef8eb"

echo "============================================================"
echo "  PascalForge ${VERSION} (${LLAMA_TAG}, sm_61) Linux Patcher"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[GPU] $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | tr '\n' ' ')"
    if ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader | grep -q '6\.1'; then
        echo "[WARN] No sm_61 (Compute Capability 6.1) Pascal GPU detected." >&2
    fi
fi

MODE="patch"
if [[ ! -f "${TARGET_DIR}/llama-server" && ! -f "${TARGET_DIR}/llama-cli" && ! -f "${TARGET_DIR}/libggml-base.so" ]]; then
    if [[ -z "$(ls -A "${TARGET_DIR}")" ]]; then
        MODE="full"
        echo "[MODE] Empty directory -> installing full llama.cpp ${LLAMA_TAG} + PascalForge ${VERSION}"
    else
        MODE="full"
        TARGET_DIR="${TARGET_DIR}/PascalForge-${VERSION}-${LLAMA_TAG}"
        mkdir -p "${TARGET_DIR}"
        echo "[MODE] No llama.cpp in current dir -> installing full bundle into ${TARGET_DIR}"
    fi
else
    echo "[MODE] Existing llama.cpp detected in ${TARGET_DIR} -> patching in place"
    if [[ -x "${TARGET_DIR}/llama-server" ]]; then
        VER_LINE="$("${TARGET_DIR}/llama-server" --version 2>&1 | grep -m1 'version:' || true)"
        if [[ -n "${VER_LINE}" ]]; then
            echo "[INFO] Host ${VER_LINE}"
            HOST_BUILD="$(echo "${VER_LINE}" | sed -nE 's/.*build[[:space:]]+([0-9]+).*/\1/p')"
            if [[ -z "${HOST_BUILD}" ]]; then
                HOST_BUILD="$(echo "${VER_LINE}" | sed -nE 's/.*version:[[:space:]]*([0-9]+)([^.0-9]|$).*/\1/p')"
            fi
            if [[ -n "${HOST_BUILD}" && "${HOST_BUILD}" -ge "${VERIFIED_MIN_BUILD}" && "${HOST_BUILD}" -le "${VERIFIED_MAX_BUILD}" ]]; then
                echo "[OK] Host build b${HOST_BUILD} is within verified ABI range (Stable v1.2.0/b${VERIFIED_MIN_BUILD} .. Nightly b${VERIFIED_MAX_BUILD})."
            else
                echo "[WARN] Host build differs from verified range (b${VERIFIED_MIN_BUILD}..b${VERIFIED_MAX_BUILD}); will verify load and auto-rollback on ABI mismatch." >&2
            fi
        fi
    fi
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

BAK_SO=""
HAD_OLD_SO=0
if [[ "${MODE}" == "patch" && -f "${TARGET_DIR}/libggml-cuda.so" ]]; then
    HAD_OLD_SO=1
    BAK_SO="${TARGET_DIR}/libggml-cuda.so.bak"
    cp -f "${TARGET_DIR}/libggml-cuda.so" "${BAK_SO}"
    echo "[BACKUP] Saved previous libggml-cuda.so -> libggml-cuda.so.bak"
fi

if [[ -n "${LOCAL_ARCHIVE}" ]]; then
    PKG_PATH="${LOCAL_ARCHIVE}"
    echo "[STEP] Using local archive: ${PKG_PATH}"
elif [[ "${MODE}" == "full" ]]; then
    PKG_PATH="${TMP_DIR}/${FULL_TGZ}"
    echo "[STEP] Downloading ${FULL_TGZ}..."
    curl -fL --retry 3 -o "${PKG_PATH}" "${REL_BASE}/${FULL_TGZ}"
else
    PKG_PATH="${TMP_DIR}/${PLUG_TGZ}"
    echo "[STEP] Downloading ${PLUG_TGZ}..."
    curl -fL --retry 3 -o "${PKG_PATH}" "${REL_BASE}/${PLUG_TGZ}"
fi

mkdir -p "${TMP_DIR}/extract"
tar -xzf "${PKG_PATH}" -C "${TMP_DIR}/extract"

SUMS_FILE="${TMP_DIR}/extract/SHA256SUMS.txt"
if [[ ! -f "${SUMS_FILE}" ]]; then
    echo "[ERROR] Archive missing SHA256SUMS.txt; refusing unverified libggml-cuda.so." >&2
    exit 1
fi
EXPECTED_SO_SHA="$(awk '$2 == "libggml-cuda.so" { print tolower($1); exit }' "${SUMS_FILE}")"
if [[ -z "${EXPECTED_SO_SHA}" ]]; then
    echo "[ERROR] SHA256SUMS.txt missing libggml-cuda.so entry." >&2
    exit 1
fi

SO_SRC="$(find "${TMP_DIR}/extract" -name 'libggml-cuda.so*' -type f | head -n1)"
ACTUAL_SO_SHA="$(sha256sum "${SO_SRC}" | awk '{ print tolower($1) }')"
if [[ "${ACTUAL_SO_SHA}" != "${EXPECTED_SO_SHA}" ]]; then
    echo "[ERROR] libggml-cuda.so SHA-256 mismatch (expected ${EXPECTED_SO_SHA}, got ${ACTUAL_SO_SHA})." >&2
    exit 1
fi

if [[ "${MODE}" == "full" ]]; then
    cp -a "${TMP_DIR}/extract/." "${TARGET_DIR}/"
else
    cp -f "${SO_SRC}" "${TARGET_DIR}/libggml-cuda.so"
fi
echo "[OK] Installed & verified libggml-cuda.so (SHA-256: ${ACTUAL_SO_SHA:0:16}...)"

# Ensure CUDA 12.6-12.9 runtime libs
has_cuda126() {
    local d="$1"
    [[ -f "${d}/libcudart.so.12" && -f "${d}/libcublas.so.12" && -f "${d}/libcublasLt.so.12" ]] || return 1
    ls "${d}"/libcudart.so.12.[6-9]* >/dev/null 2>&1 && return 0
    [[ "${d}" == "${TARGET_DIR}" && -f "${TARGET_DIR}/.cuda126_ok" ]] && return 0
    return 1
}

CUDA_OK=0
for d in "${TARGET_DIR}" /usr/local/cuda-12.9/lib64 /usr/local/cuda-12.8/lib64 /usr/local/cuda-12.7/lib64 /usr/local/cuda-12.6/lib64 /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu; do
    if [[ -d "${d}" ]] && has_cuda126 "${d}"; then
        echo "[OK] Found CUDA 12.6-12.9 runtime in: ${d}"
        CUDA_OK=1
        break
    fi
done

if [[ "${CUDA_OK}" -eq 0 ]]; then
    echo "[INFO] Downloading official NVIDIA PyPI CUDA 12.6 runtime wheels (~376 MB, one-time)..."
    dl_verify() {
        local url="$1" out="$2" exp="$3"
        curl -fL --retry 3 -o "${out}" "${url}"
        local act
        act="$(sha256sum "${out}" | awk '{print tolower($1)}')"
        test "${act}" = "${exp}"
    }
    if [[ "${CN_MIRROR}" -eq 1 ]]; then
        dl_verify "${RT_CN}" "${TMP_DIR}/${RT_NAME}" "${RT_SHA}"
        dl_verify "${BL_CN}" "${TMP_DIR}/${BL_NAME}" "${BL_SHA}"
    else
        dl_verify "${RT_URL}" "${TMP_DIR}/${RT_NAME}" "${RT_SHA}"
        dl_verify "${BL_URL}" "${TMP_DIR}/${BL_NAME}" "${BL_SHA}"
    fi
    if command -v unzip >/dev/null 2>&1; then
        unzip -ojq "${TMP_DIR}/${RT_NAME}" "*/libcudart.so.12" -d "${TARGET_DIR}"
        unzip -ojq "${TMP_DIR}/${BL_NAME}" "*/libcublas.so.12" "*/libcublasLt.so.12" -d "${TARGET_DIR}"
    else
        python3 - "${TMP_DIR}/${RT_NAME}" "${TMP_DIR}/${BL_NAME}" "${TARGET_DIR}" <<'PY'
import os, sys, zipfile
for whl in sys.argv[1:3]:
    with zipfile.ZipFile(whl) as zf:
        for info in zf.infolist():
            name = os.path.basename(info.filename)
            if name in {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"}:
                with zf.open(info) as s, open(os.path.join(sys.argv[3], name), "wb") as d:
                    d.write(s.read())
PY
    fi
    touch "${TARGET_DIR}/.cuda126_ok"
    echo "[OK] Extracted libcudart.so.12, libcublas.so.12, libcublasLt.so.12 into ${TARGET_DIR}"
fi

if [[ -x "${TARGET_DIR}/llama-server" ]]; then
    echo "[STEP] Running ./llama-server --list-devices..."
    OUT="$(CUDA_DEVICE_ORDER=PCI_BUS_ID "${TARGET_DIR}/llama-server" --list-devices 2>&1 || true)"
    echo "${OUT}" | sed 's/^/  /'
    if echo "${OUT}" | grep -q 'CUDA0:'; then
        echo ""
        echo "[SUCCESS] PascalForge ${VERSION} is active in ${TARGET_DIR}!"
        echo "Use ./llama-server / ./llama-cli as usual (Gemma 2/3/4 default: -fa on -ctk q8_0 -ctv q8_0; optional VRAM-saving: -ctv q4_0)."
    else
        echo "[WARN] CUDA0 not detected (likely libggml-base.so ABI mismatch with your llama.cpp version)." >&2
        if [[ "${MODE}" == "patch" ]]; then
            if [[ -n "${BAK_SO}" && -f "${BAK_SO}" ]]; then
                cp -f "${BAK_SO}" "${TARGET_DIR}/libggml-cuda.so"
                echo "[ROLLBACK] Restored previous libggml-cuda.so." >&2
            elif [[ "${HAD_OLD_SO}" -eq 0 ]]; then
                rm -f "${TARGET_DIR}/libggml-cuda.so"
            fi
        fi
        exit 1
    fi
fi
