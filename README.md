# PascalForge

English | [简体中文](README.zh-CN.md)

CUDA optimization patches and prebuilt binaries for [llama.cpp](https://github.com/ggml-org/llama.cpp) on **NVIDIA Pascal (`sm_61`)** GPUs (GTX 1050–1080 Ti, P104-100, P106-100, P4/P40, Titan Xp; not for P100 `sm_60` or Turing+).

**`v0.1.4`** targets [`llama.cpp b13681`](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374), is **verified ABI-compatible with stable `v1.2.0 (b13368)` through `b13681`**, and passes **25,561 / 25,561** unfiltered `CUDA0` backend tests (experimental; runtime-tested on dual P104-100 only).

---

## Quick Start (No Build, No 3 GB CUDA Toolkit Required)

Requires an R580-branch or Pascal-compatible NVIDIA driver. If CUDA 12.6–12.9 runtime libraries are missing, the helper scripts automatically fetch only the 3 required libraries (`cudart` / `cublas` / `cublasLt`) from official NVIDIA PyPI wheels (SHA-256 verified, no Python needed).

### Option A: Already have `llama.cpp`? Paste one line in your `llama.cpp` folder

**Windows (PowerShell, inside your `llama.cpp` folder):**
```powershell
irm https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.ps1 | iex
```

**Linux x64 (Ubuntu 22.04+ / glibc 2.35+, inside your `llama.cpp` folder):**
```bash
curl -fsSL https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/patch.sh | bash
```

> Backs up existing `ggml-cuda`, patches in place, handles stale CUDA 12.4 DLLs, verifies `--list-devices`, and auto-rolls back on ABI mismatch. If run in an empty folder, installs the full `b13681` bundle automatically. Mainland China mirror: prefix with `$env:PASCALFORGE_CN_MIRROR='1'; ` (Windows) or `PASCALFORGE_CN_MIRROR=1 ` (Linux).

### Option B: Download a prebuilt all-in-one bundle

Grab the ready-to-run archive from [**`v0.1.4` Release**](https://github.com/Cerset/PascalForge/releases/tag/v0.1.4) (lightweight plugin-only archives are also attached there):
- **Windows x64**: `PascalForge-v0.1.4-b13681-win-x64-cuda12.6-sm61-full.zip` (54 MiB) — double-click `setup-cuda-runtime.bat` if you lack CUDA 12.6+ Toolkit
- **Linux x64**: `PascalForge-v0.1.4-b13681-linux-x64-cuda12.6-sm61-full.tar.gz` (52 MiB) — run `./setup-cuda-runtime.sh` if you lack CUDA 12.6+ runtime

### Verify & Run
Run `.\llama-server.exe --list-devices` (Linux: `./llama-server --list-devices`) to confirm `CUDA0: NVIDIA ...` appears, then use `llama-server` / `llama-cli` / `llama-bench` exactly like upstream `llama.cpp`. For Gemma 2/3/4, pass `-fa on -ctk q8_0 -ctv q8_0` to enable native `Q8_0` FlashAttention.

---

## Measured Speedup (Dual P104-100 · Gemma 4 26B QAT Q4_K_XL · Q8_0 KV)

| Workload | Upstream | **PascalForge** | Gain |
|---|---:|---:|---:|
| **`b13681` `pp2048` / `tg128` (`d=0`)** | — | **1,349 t/s · 61.3 t/s** | — |
| **`b13681` long-context `pp2048` / `tg128` (`d=16K`)** | — | **826 t/s · 52.1 t/s** | — |
| **4,039 tok prompt time** (historical `b13171` A/B) | 5,848 ms | **3,643 ms** | **-37.7%** |
| **4,039 tok decode speed** (historical `b13171` A/B) | 35.89 t/s | **57.78 t/s** | **+61.0%** |
| **2-slot concurrent wall time** (historical `b13171` A/B) | 6,446 ms | **4,775 ms** | **-25.9%** |

Full benchmarks, 25,561-op regression logs, and KLD accuracy studies: [RELIABILITY.md](benchmarks/RELIABILITY.md), [BENCHMARK-REPORT.md](benchmarks/BENCHMARK-REPORT.md), and [CHANGELOG.md](CHANGELOG.md).

---

## What's Inside (confined to `ggml/src/ggml-cuda/`)

1. **Native `Q8_0` FlashAttention (`D=256/512`, Gemma 2/3/4)**: Reads `Q8_0` KV directly without per-layer `Q8_0 → F16` scratch buffers; exact FP32 `Q` decode + DP4A prefill (opt-in 2-term residual high-precision mode via `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` cuts single-op RMS error ~250×).
2. **Pascal `sm_61` CUDA Graphs**: Unlocks graph replay while keeping all upstream compatibility checks.
3. **`Q4_0` MMQ / MoE & MMVQ tuning**: Adapted to `b13681`'s packed `Q4_0` SRAM layout (0 spill), MoE tile-width grouping, and single-loop `B3` MMVQ tail-row bounds fix.
4. **`v3` Pascal baseline**: Includes [Kenneth Perry's `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) optimizations with multi-arch safety guards.

## Runtime Switches

| Environment variable | Effect |
|---|---|
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | Recommended on multi-GPU hosts to keep device order fixed |
| `GGML_CUDA_SM61_FA_HIGH_PRECISION=1` | High-precision 2-term residual `Q8_0` FA prefill (recommended for dense `D=256/512` models; default `0` is fastest) |
| `GGML_CUDA_DISABLE_GRAPHS=1` / `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` | Disable CUDA Graphs or MoE width-grouped tile dispatch |

<details>
<summary>Build from source & patch files (Windows / Linux, any CUDA 12.x)</summary>

Requires Git, CMake 3.18+, a C++17 compiler, and **CUDA 12.x** (CUDA 13+ removed Pascal offline compilation).

```powershell
# Windows (x64 Developer PowerShell for VS 2022)
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1                # add -AllowUnsupportedCompiler for CUDA 12.6 + MSVC 19.44
```

```bash
# Linux / Bash
git clone --branch v0.1.4 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

- Standalone patch (base `b13681` `1d113fe0`): [`patches/pascalforge-b13681-v0.1.4.patch`](patches/pascalforge-b13681-v0.1.4.patch)
- 4 independent zero-`v3` split patches: [`patches/upstream-pr-split/`](patches/upstream-pr-split/)
- Verify checksums: `sha256sum -c SHA256SUMS.txt`

</details>

---

## Credits & License

Maintained by **Cers** (dual P104-100 validation), developed with assistance from Gemini 4 Neon and GPT-6.3 Astra; built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Kenneth Perry's `v3`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations). Licensed under [MIT](LICENSE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
