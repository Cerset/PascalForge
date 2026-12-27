#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# PascalForge One-Line In-Place Patcher for Linux x64 (v0.2.0 / llama.cpp b13707, sm_61)
# Linux CI checks dynamic linking on b13368 and b13707. Verify CUDA on the target machine.
#
# Usage inside an existing llama.cpp directory:
#   curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/v0.2.0/scripts/patch.sh | bash
#
# Optional env vars:
#   PASCALFORGE_CN_MIRROR=1            # Use Tsinghua PyPI mirror for CUDA 12.6 runtime libs
#   PASCALFORGE_PROXY=http://127.0.0.1:7890 # Optional HTTP proxy (curl also honors HTTPS_PROXY)
#   PASCALFORGE_VERSION=v0.2.0         # Override release tag
#   PASCALFORGE_LOCAL_ARCHIVE=/path    # Use a local .tar.gz instead of downloading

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
PROXY="${PASCALFORGE_PROXY:-}"
LOCAL_ARCHIVE="${PASCALFORGE_LOCAL_ARCHIVE:-}"
TARGET_DIR="${PWD}"

curl_dl() {
    local url="$1" out="$2"
    if [[ -n "${PROXY}" ]]; then
        curl -fL --retry 3 -x "${PROXY}" -o "${out}" "${url}"
    else
        curl -fL --retry 3 -o "${out}" "${url}"
    fi
}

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
CREATE_TARGET_ON_COMMIT=0
if [[ ! -f "${TARGET_DIR}/llama-server" && ! -f "${TARGET_DIR}/llama-cli" && ! -f "${TARGET_DIR}/libggml-base.so" ]]; then
    if [[ -z "$(ls -A "${TARGET_DIR}")" ]]; then
        MODE="full"
        echo "[MODE] Empty directory -> installing full llama.cpp ${LLAMA_TAG} + PascalForge ${VERSION}"
    else
        MODE="full"
        TARGET_DIR="${TARGET_DIR}/PascalForge-${VERSION}-${LLAMA_TAG}"
        if [[ -e "${TARGET_DIR}" ]]; then
            if [[ ! -d "${TARGET_DIR}" ]]; then
                echo "[ERROR] Target path '${TARGET_DIR}' already exists as a file. Refusing to overwrite existing files." >&2
                exit 1
            fi
            if [[ -n "$(ls -A "${TARGET_DIR}")" ]]; then
                echo "[ERROR] Target folder '${TARGET_DIR}' already exists and is not empty. Refusing to overwrite existing files." >&2
                echo "        To update an existing install in place, cd into '${TARGET_DIR}' first; otherwise rename/remove it or run from another directory." >&2
                exit 1
            fi
        else
            CREATE_TARGET_ON_COMMIT=1
        fi
        echo "[MODE] No llama.cpp in current dir -> installing full bundle into ${TARGET_DIR}"
    fi
else
    echo "[MODE] Existing llama.cpp detected in ${TARGET_DIR} -> patching in place"
    if [[ -x "${TARGET_DIR}/llama-server" ]]; then
        VER_LINE="$("${TARGET_DIR}/llama-server" --version 2>&1 | grep -m1 'version:' || true)"
        if [[ -n "${VER_LINE}" ]]; then
            echo "[INFO] Host ${VER_LINE}"
            echo "[INFO] Will check CUDA device detection after installation."
        fi
    fi
fi

TMP_DIR="$(mktemp -d)"
mkdir -p "${TMP_DIR}/extract" "${TMP_DIR}/cuda-stage"

BAK_SO=""
HAD_OLD_SO=0
SO_MODIFIED=0
INSTALLED_CUDA_LIBS=0
declare -a CUDA_RESTORE_LIST=()
declare -a CUDA_ADDED_LIST=()

rollback_patch() {
    if [[ "${MODE}" != "patch" ]]; then
        return 0
    fi
    if [[ "${SO_MODIFIED}" -eq 1 ]]; then
        if [[ -n "${BAK_SO}" && -f "${BAK_SO}" ]]; then
            cp -f "${BAK_SO}" "${TARGET_DIR}/libggml-cuda.so"
            echo "[ROLLBACK] Restored previous libggml-cuda.so." >&2
        elif [[ "${HAD_OLD_SO}" -eq 0 ]]; then
            rm -f "${TARGET_DIR}/libggml-cuda.so"
            echo "[ROLLBACK] Removed newly installed libggml-cuda.so." >&2
        fi
    fi
    if [[ "${INSTALLED_CUDA_LIBS}" -eq 1 ]]; then
        local f
        for f in ${CUDA_ADDED_LIST[@]+"${CUDA_ADDED_LIST[@]}"}; do
            rm -f "${TARGET_DIR}/${f}"
        done
        for f in ${CUDA_RESTORE_LIST[@]+"${CUDA_RESTORE_LIST[@]}"}; do
            if [[ -f "${TARGET_DIR}/${f}.cuda_old.bak" ]]; then
                mv -f "${TARGET_DIR}/${f}.cuda_old.bak" "${TARGET_DIR}/${f}"
                echo "[ROLLBACK] Restored previous ${f}." >&2
            fi
        done
    fi
}

cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# 1. Download, extract, and verify plugin/full archive in TMP_DIR BEFORE touching TARGET_DIR
if [[ -n "${LOCAL_ARCHIVE}" ]]; then
    PKG_PATH="${LOCAL_ARCHIVE}"
    echo "[STEP] Using local archive: ${PKG_PATH}"
elif [[ "${MODE}" == "full" ]]; then
    PKG_PATH="${TMP_DIR}/${FULL_TGZ}"
    echo "[STEP] Downloading ${FULL_TGZ}..."
    curl_dl "${REL_BASE}/${FULL_TGZ}" "${PKG_PATH}"
else
    PKG_PATH="${TMP_DIR}/${PLUG_TGZ}"
    echo "[STEP] Downloading ${PLUG_TGZ}..."
    curl_dl "${REL_BASE}/${PLUG_TGZ}" "${PKG_PATH}"
fi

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
echo "[OK] Verified staged libggml-cuda.so (SHA-256: ${ACTUAL_SO_SHA:0:16}...)"

# 2. Download, verify, and stage CUDA 12.6-12.9 runtime libs in TMP_DIR BEFORE touching TARGET_DIR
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

NEED_INSTALL_CUDA=0
if [[ "${CUDA_OK}" -eq 0 ]]; then
    echo "[INFO] Downloading official NVIDIA PyPI CUDA 12.6 runtime wheels (~376 MB, one-time)..."
    dl_verify() {
        local url="$1" out="$2" exp="$3"
        curl_dl "${url}" "${out}"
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
        unzip -ojq "${TMP_DIR}/${RT_NAME}" "*/libcudart.so.12" -d "${TMP_DIR}/cuda-stage"
        unzip -ojq "${TMP_DIR}/${BL_NAME}" "*/libcublas.so.12" "*/libcublasLt.so.12" -d "${TMP_DIR}/cuda-stage"
    else
        python3 - "${TMP_DIR}/${RT_NAME}" "${TMP_DIR}/${BL_NAME}" "${TMP_DIR}/cuda-stage" <<'PY'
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
    NEED_INSTALL_CUDA=1
    echo "[OK] Staged libcudart.so.12, libcublas.so.12, libcublasLt.so.12"
fi

# 3. Commit staged files into TARGET_DIR (with rollback on error)
trap 'rollback_patch; cleanup' ERR

if [[ "${MODE}" == "full" ]]; then
    if [[ "${CREATE_TARGET_ON_COMMIT}" -eq 1 ]]; then
        mkdir -p "${TARGET_DIR}"
    fi
    cp -a "${TMP_DIR}/extract/." "${TARGET_DIR}/"
else
    if [[ -f "${TARGET_DIR}/libggml-cuda.so" ]]; then
        HAD_OLD_SO=1
        BAK_SO="${TARGET_DIR}/libggml-cuda.so.bak"
        cp -f "${TARGET_DIR}/libggml-cuda.so" "${BAK_SO}"
        echo "[BACKUP] Saved previous libggml-cuda.so -> libggml-cuda.so.bak"
    fi
    cp -f "${SO_SRC}" "${TARGET_DIR}/libggml-cuda.so"
    SO_MODIFIED=1
fi
echo "[OK] Installed libggml-cuda.so (SHA-256: ${ACTUAL_SO_SHA:0:16}...)"

if [[ "${NEED_INSTALL_CUDA}" -eq 1 ]]; then
    INSTALLED_CUDA_LIBS=1
    for f in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
        if [[ "${MODE}" == "patch" && -f "${TARGET_DIR}/${f}" ]]; then
            mv -f "${TARGET_DIR}/${f}" "${TARGET_DIR}/${f}.cuda_old.bak"
            CUDA_RESTORE_LIST+=("${f}")
        else
            CUDA_ADDED_LIST+=("${f}")
        fi
        cp -f "${TMP_DIR}/cuda-stage/${f}" "${TARGET_DIR}/${f}"
    done
    if [[ ! -f "${TARGET_DIR}/.cuda126_ok" ]]; then
        CUDA_ADDED_LIST+=(".cuda126_ok")
    fi
    touch "${TARGET_DIR}/.cuda126_ok"
    echo "[OK] Installed libcudart.so.12, libcublas.so.12, libcublasLt.so.12 into ${TARGET_DIR}"
fi

trap - ERR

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
        rollback_patch
        exit 1
    fi
fi
