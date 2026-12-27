# PascalForge

English | [简体中文](README.zh-CN.md)

CUDA optimization patches and prebuilt binaries for [llama.cpp](https://github.com/ggml-org/llama.cpp) on **NVIDIA Pascal (`sm_61`)** GPUs (GTX 1050–1080 Ti, P104-100, P106-100, P4/P40, Titan Xp; not for P100 `sm_60` or Turing+).

**`v0.2.0`** targets [`llama.cpp b13707`](https://github.com/ggml-org/llama.cpp/commit/6db905fd7330a1684474c418282effaf8f418a6a), is **verified ABI-compatible with official Stable `v1.2.0` (`b13368`) through Nightly `b13727`** (Windows x64 drop-in tested on `b13368`, `b13707`, and `b13727`), and passes **25,630 / 25,630** unfiltered `CUDA0` backend tests plus **4,805 / 4,805** `HP=1` FlashAttention tests (experimental; runtime-tested on Windows x64 dual P104-100 with CUDA 12.6 only).

---

## Quick Start (No Build, No 3 GB CUDA Toolkit Required)

Requires an R580-branch or Pascal-compatible NVIDIA driver. If CUDA 12.6–12.9 runtime libraries are missing, the helper scripts fetch only the 3 required libraries (`cudart` / `cublas` / `cublasLt`) from official NVIDIA PyPI wheels (SHA-256 verified, no Python needed).

### Option A: Already have official `llama.cpp` (Stable `v1.2.0` / `b13368` or Nightly `b13707`–`b13727`)?

**Windows (PowerShell, inside your `llama.cpp` folder):**
```powershell
irm https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.ps1 | iex
```

**Linux x64 (Ubuntu 22.04+ / glibc 2.35+, inside your `llama.cpp` folder):**
```bash
curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.sh | bash
```

> Backs up existing `ggml-cuda`, verifies the plugin SHA-256, handles stale CUDA 12.4 DLLs, runs `--list-devices`, and auto-rolls back on ABI mismatch. In an empty folder, installs the full `b13707` bundle automatically. Mainland China mirror: prefix with `$env:PASCALFORGE_CN_MIRROR='1'; ` (Windows) or `PASCALFORGE_CN_MIRROR=1 ` (Linux).

### Option B: Download a prebuilt all-in-one bundle

Grab the ready-to-run archive from [**`v0.2.0` Release**](https://github.com/Cerset/PascalForge/releases/tag/v0.2.0) (lightweight plugin-only archives are also attached there):
- **Windows x64**: `PascalForge-v0.2.0-b13707-win-x64-cuda12.6-sm61-full.zip` (65.0 MiB) — double-click `setup-cuda-runtime.bat` if you lack CUDA 12.6+ Toolkit
- **Linux x64**: `PascalForge-v0.2.0-b13707-linux-x64-cuda12.6-sm61-full.tar.gz` — run `./setup-cuda-runtime.sh` if you lack CUDA 12.6+ runtime

### Verify & Recommended Flags
Run `.\llama-server.exe --list-devices` (Linux: `./llama-server --list-devices`) to confirm `CUDA0: NVIDIA ...` appears, then run `llama-server` / `llama-cli` / `llama-bench` as usual:
- **Recommended default KV cache** (Gemma 2/3/4, Qwen, Llama): `-fa on -ctk q8_0 -ctv q8_0` (`K8V8`)
- **Optional VRAM-saving KV cache**: `-fa on -ctk q8_0 -ctv q4_0` (`K8V4` — saves ~25% KV VRAM; see quality trade-off below)

---

## Measured Gains (Windows x64 · Dual P104-100 · CUDA 12.6)

| Workload | Baseline | **PascalForge v0.2.0** | Delta |
|---|---:|---:|---:|
| **Gemma 4 26B QAT `-sm tensor` `K8V4` `pp512`** (`0K` / `32K`)¹ | `490.7` / `310.0 t/s` | **`600.4` / `352.2 t/s`** | **+22.36% / +13.63%** |
| **Gemma 4 26B QAT `-sm tensor` `K8V4` `tg128`** (`0K` / `32K`)¹ | `58.25` / `50.47 t/s` | **`58.31` / `50.47 t/s`** | **+0.10% / -0.01%** |
| **Gemma 4 26B QAT `-sm layer` `K8V4` `tg128`** (`0K` / `32K` / `64K`)¹ | `61.64` / `50.34` / `43.86` | **`61.71` / `50.60` / `44.11 t/s`** | **+0.11% / +0.50% / +0.57%** |
| **`Qwen3-0.6B` (`Q4_K_M`, `K8V8`, GPU 0)** `pp512` / `pp2048` / `tg128` (`0K–16K`)¹ | `9` test points | **9/9 points positive** | **+0.13% to +2.86%** |
| **K-quant / IQ4 / Q8 `MMVQ`** (`m=4096, k=14336`, `n=1`)¹ | `Q4_K`/`IQ4_NL`/`IQ4_XS`/`Q5_K`/`Q8_0`/`Q6_K` | Multi-row `rpb=4` | **1.15×–1.24×** |
| **Gemma 4 26B `-sm layer` `F16` KV `tg128`** (`16K` / `32K`)² | `50.45` / `43.95 t/s` | **`51.58` / `45.90 t/s`** | **+2.24% / +4.42%** |
| **Operator microbenches** (`CONV_2D` · `FA` `D=64/256`/odd-GQA/`F16` dec · `MoE`)² | `39` `CONV_2D` shapes | `0/39` `CONV_2D` regressions | **up to 2.01× · 4.03× · 1.89×** |
| **Historical vs vanilla upstream** (Gemma 4 26B 4K prompt / decode)³ | `5,848 ms` / `35.89 t/s` | `3,643 ms` / `57.78 t/s` | **-37.7% / +61.0%** |

> ¹ Measured on the final shipped `v0.2.0` DLL (`e37b7fe`, `ed2c6e16…`) against the pre-Wave-2 `b13707` hardening snapshot (`be3c4e0`). ² Measured on internal snapshot `5cf5a7a` vs `be3c4e0` (identical `F16` FA / `CONV_2D` / `MoE` paths to `e37b7fe`). ³ Historical `b13171` A/B against unmodified upstream `llama.cpp`.
>
> **KV Cache Quality Note** (Gemma 4 26B 3-chunk KLD vs historical `b13603` F16 reference, `HP=0`, summary-identical to `be3c4e0`): `F16` (`PPL 58.921`, Mean KLD `0.1020`, Top-1 `88.24%`), **`K8V8` default** (`60.734`, `0.1178`, `87.26%`), `K8V4` optional (`61.161`, `0.1964`, `82.63%`). Full methodology and logs: [CHANGELOG.md](CHANGELOG.md) and [RELIABILITY.md](benchmarks/RELIABILITY.md).

---

## What's New in `v0.2.0` (confined to `ggml/src/ggml-cuda/` + `ggml/` CMake)

1. **Multi-GPU Tensor-Parallel (`-sm tensor`) AllReduce (`allreduce.cu`)**: Native 16-byte `int4` staging, 4 MiB chunks, 4-slot ring, WDDM `cudaEventQuery` pre-flush, and auto-detected kernel-only **direct P2P** (`1.15 GB/s` sustained vs `0.77 GB/s` host-staged, saving 32 MiB VRAM/GPU; verified `126/126` identical in both direct P2P and `GGML_CUDA_AR_NO_P2P=1`).
2. **Expanded Native `sm_61` FlashAttention (`fattn-tile-dp4a-sm61.cuh`)**: `K8V8` / `K8V4` / `K4V4` across `D=64/128/256/512`, odd GQA (`3/5/7/...` — Qwen2.5, Phi-4), `mask == nullptr` & ragged `n_kv`, `D=256/512` native `F16`-KV decode, `D=256 HP=1` 2-block/SM occupancy (`<= 23 KiB` SMEM), and `0` spills across all `788` custom kernels.
3. **K-quant / IQ4 / Q8 Multi-Row `MMVQ` & 7-Type MoE `group_tiles`**: `rpb=4` with `full_rows` bounds elimination for unfused large matrices (`m >= 4096`) and MoE `n <= 4`, plus `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`/`IQ4_XS` MoE width-grouped MMQ tiles.
4. **Vision / Multimodal & Edge-Case Hardening**: Pascal FP32 `cublasSgemm` path in `conv2d.cu` (`1×1` pointwise + thresholded `im2col`), `sm_61` BF16 cuBLAS threshold lowered (`128 → 8`), `mmvf` F32 warp-rows (`sm_61`-gated), `fastdiv` `INT32_MAX` bounds hardening, and startup warning if a `sm_61` GPU runs a build lacking `sm_61` codegen.

## Runtime Switches

| Environment variable | Effect |
|---|---|
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | Recommended on multi-GPU hosts to keep device order fixed |
| `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` | High-precision 2-term residual DP4A FA prefill (default `0` is fastest) |
| `GGML_CUDA_AR_NO_P2P=1` | Force host-staged AllReduce instead of auto-detected direct P2P |
| `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` | Disable CUDA Graphs or MoE width-grouped tile dispatch |

<details>
<summary>Build from source & patch files (Windows / Linux, CUDA 12.x)</summary>

Requires Git, CMake 3.18+, a C++17 compiler, and **CUDA 12.x** (CUDA 13+ removed Pascal offline compilation). Note: clean NVCC builds emit `#550-D` (`tmp` set-but-unused in inline PTX) on `lop3-sm61.cuh:77` (0 warnings in all other modified/added files).

```powershell
# Windows (x64 Developer PowerShell for VS 2022)
git clone --branch v0.2.0 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1                # add -AllowUnsupportedCompiler for CUDA 12.6 + MSVC 19.44
```

```bash
# Linux / Bash
git clone --branch v0.2.0 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

- Standalone `v0.2.0` patch (base `b13707` `6db905fd7`): [`patches/pascalforge-b13707-v0.2.0.patch`](patches/pascalforge-b13707-v0.2.0.patch)
- Historical `b13681` split PR patches (`v0.1.4`): [`patches/upstream-pr-split/`](patches/upstream-pr-split/)
- Verify checksums: `sha256sum -c SHA256SUMS.txt`

</details>

---

## Credits & License

Maintained by **Cers** (dual P104-100 validation), developed with assistance from Gemini 4 Neon and GPT-6.3 Astra; built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Kenneth Perry's `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations). Licensed under [MIT](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
