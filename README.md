# PascalForge

English | [简体中文](README.zh-CN.md)

> [!WARNING]
> **Experimental.** Runtime testing covers NVIDIA P104-100 only (primary test model: `unsloth/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`).

**PascalForge v0.1** is a CUDA optimization patch set for [llama.cpp](https://github.com/ggml-org/llama.cpp) on NVIDIA Pascal (`sm_61`) — developed and validated on [`b13171`](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa) (nearby upstream revisions may also work from source when `ggml-cuda` applies cleanly) — improving prefill and decode speed through native `Q8_0` FlashAttention, CUDA Graphs enablement, and `Q4_0` matrix kernel tuning. The current release is **`v0.1.3`**; see [RELIABILITY.md](benchmarks/RELIABILITY.md) for full validation and ablations, and [CHANGELOG.md](CHANGELOG.md) for the version map and `v0.1.1` tag history.

PascalForge builds on [Kenneth Perry's Pascal work](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations). Other `sm_61` devices are potential targets, including GTX 1050 / 1050 Ti / 1060 / 1070 / 1080 / 1080 Ti, Titan X (Pascal), Titan Xp, Tesla P4 / P40 and P106-100. P100 (`sm_60`) and Jetson TX2 (`sm_62`) are outside the targeted `sm_61` path. Some MMVQ tuning is shared with `sm_62`.

## Historical Gemma results on two P104-100 GPUs

The **PascalForge `v0.1`** column below reflects the **internal benchmark build** (labeled `v5` in the raw logs). The public `v0.1.1` patch added offset-view alignment and architecture guards and matched 42/42 fixed logit snapshots (`v0.1.2` repackaged those same patches). The current **`v0.1.3`** release fixes MMVQ partial-block row bounds and passes all 23,562 `CUDA0` backend tests, with aligned `Q4_0` microbenchmark timings within `−0.14%` to `+0.41%` of `v0.1.1`/`v0.1.2` (see [RELIABILITY.md](benchmarks/RELIABILITY.md)).

The server ran Gemma 4 26B A4B IT QAT UD-Q4_K_XL with Q8_0 KV, 32K context and two slots. Runs alternated in palindrome order.

| Metric | Vanilla `b13171` | `v3` | **PascalForge `v0.1`** | **`v0.1` vs Vanilla** | **`v0.1` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| **4,039 tok prompt (`prompt_ms`)** | 5,848.5 ms | 5,817.0 ms | **3,643.1 ms** | **-37.7%** (-2.21 s) | **-37.4%** (-2.17 s) |
| **4,039 tok decode speed** | 35.89 t/s | 39.88 t/s | **57.78 t/s** | **+61.0%** | **+44.9%** |
| **4,039 tok total wall time** | 6.715 s | 6.598 s | **4.183 s** | **-37.7%** (-2.53 s) | **-36.6%** (-2.42 s) |
| **SSE TTFT (444 / 1,843 / 5,869 tok)** | 1.24 / 2.50 / 7.59 s | 1.22 / 2.49 / 7.56 s | **0.77 / 1.98 / 5.06 s** | **-38% / -21% / -33%** | **-37% / -21% / -33%** |
| **2-slot concurrent wall time (2 × 1,843 tok)** | 6,445.8 ms | 6,414.2 ms | **4,774.7 ms** | **-25.9%** | **-25.6%** |
| **Min free VRAM (GPU0 / GPU1)** | 373 / 830 MiB | 371 / 828 MiB | **454 / 912 MiB** | **+81 / +82 MiB free** | **+83 / +84 MiB free** |

The separate KLD comparison used the same weights with FlashAttention off and F16 KV as the reference. Each decode row covers one chunk. Prefill covers three.

| Batch | Scored positions | Vanilla mean KLD | `v3` | **PascalForge `v0.1`** | **`v0.1` minus vanilla** |
|---|---:|---:|---:|---:|---:|
| `M=1` | 1,023 | 0.06333 | 0.04666 | 0.04695 | −0.01638 |
| `M=2` | 1,023 | 0.04294 | 0.05135 | 0.05129 | +0.00834 |
| `M=256` | 3,069 | 0.10129 | 0.10129 | 0.10674 | +0.00545 |

At M=1, mean PPL rose from 235.47 to 237.32. At M=256, the 99.9th percentile KLD rose from 3.190 to 4.232 and the maximum from 4.353 to 10.945. These small samples do not establish general model quality. See the [historical report](benchmarks/BENCHMARK-REPORT.md) and [v0.1.3 validation and ablations](benchmarks/RELIABILITY.md).

## What's Inside

All changes are confined to `ggml/src/ggml-cuda/` (15 files total in the full patch; 13 files over `v3`):

1. **Pascal `sm_61` CUDA Graphs Enablement (`ggml-cuda.cu`)** — *available on eligible `sm_61` graphs*
   - Unlocks CUDA Graph replay on Pascal GP10x (`sm_61`) when compiled with `sm_61` SASS, preserving all upstream per-op compatibility checks, synchronous MoE fallbacks, and graph rebuild logic.
   - Replay can reduce launch overhead on stable graphs. The historical build comparison changed MoE dispatch as well.
   - Set `GGML_CUDA_DISABLE_GRAPHS=1` to disable at runtime.

2. **Native `Q8_0` FlashAttention for Pascal (`fattn-tile-dp4a-sm61.cuh`, `fattn.cu`)** — *`D=256` (`GQA % 2 == 0`) & `D=512` (`GQA % 8 == 0`), `Q8_0` KV cache*
   - Sets `need_f16_K = false; need_f16_V = false;` — eliminates upstream `flash_attn_tile`'s per-layer `Q8_0 → F16` dequantization scratch buffer and DRAM round-trip. The historical offline peak changed by −90 MiB on GPU0 and +4 MiB on GPU1. These timings compare Q8_0 paths only.
   - **Offset views** on `sm_61` use aligned temporary buffers when necessary, including on the fallback path. Aligned inputs keep their existing fast path.
   - **Prefill** uses quantized Q with a lane-owns-row `__dp4a` kernel (`D=256`) + 2-warp D-split 35.1 KiB smem kernel (`D=512`), with pre-load `-inf` mask tile skipping (**2.15×–3.40×** faster than vanilla, **2.19×–3.29×** faster than `v3`).
   - **Decode (`nq = 1, 2`)** keeps `Q` in **exact FP32** in registers while reading native `Q8_0` K/V directly + 4-row butterfly reduction on `D=512` (**2.21×–4.27×** faster than vanilla, `rel_l2 <= 2e-6` vs FP32 reference at the verified shapes).

3. **`Q4_0` MMQ / MoE & MMVQ Optimizations (`mmq.cuh`, `mmq-vec-dot.cuh`, `mmq-config-pascal-dp4a.cuh`, `mmq.cu`, `mmvq.cu`)**
   - `rows_innermost` MoE tile traversal on `sm_61` to preserve 2 MiB L2 hot expert activations.
   - Vectorized `int4` `tile_y` / `y1_prefetch` (`J >= 16`) and zero-spill two-regime `Q4_0` DP4A register blocking + `occupancy = 3` on `sm_61` (`J = 8, 16, 24`). The `sm_62` compilation target keeps the upstream MMQ launch bounds.
   - `K`-aware MoE tile widening (`ne02 >= 32 && ne00 >= 1408`) + GPU-side width-grouped 8/16/24/32 MoE dispatch for Gemma 4 26B `Q4_0` experts (disable via `GGML_CUDA_DISABLE_SM61_MOE_TILES=1`).
   - `MMVQ_PARAMETERS_PASCAL_DP4A` `Q4_0` `rows_per_block = 8` (`ncols_dst = 1` & `mul_mat_vec_q_moe`) and `4` (`ncols_dst = 2`), selected by the Pascal DP4A parameter table, which also covers `sm_62`. `v0.1.3` uses the actual matrix height for partial blocks, including skipped experts, gates and biases.

4. **`v3` Pascal Baseline (`fattn-dp4a-sm61.cuh`, `lop3-sm61.cuh`, `mmq-few.cu`, `fusion.cu`, `mmq-load-tiles.cuh`, `vecdotq.cuh`)**
   - Included in the full patch with added multi-architecture fatbin host/device safety guards (`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DP4A` and `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`).

---

## Patch Files

Choose **one** patch set depending on your base tree:

| File | Base | Description |
|---|---|---|
| [`patches/pascalforge-b13171-v0.1.3.patch`](patches/pascalforge-b13171-v0.1.3.patch) | Clean upstream `llama.cpp b13171` (`88405c1`) | Standalone patch including the v0.1.3 MMVQ fix |
| [`patches/pascalforge-v0.1.3-over-v3.patch`](patches/pascalforge-v0.1.3-over-v3.patch) | PascalForge's local adaptation of [Kenneth Perry's `v3` patches](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d/patches) to `b13171` | For reviewing PascalForge changes over `v3`. Use the standalone patch above for a clean checkout. |
| [`patches/upstream-pr-split/`](patches/upstream-pr-split/) | Clean upstream `llama.cpp b13171` (`88405c1`) | 4 independent, stackable patches (`01` CUDA Graphs, `02` `Q4_0` MMVQ, `03` `Q4_0` MMQ/MoE, `04` native `Q8_0` FA) with zero `v3` dependency |

To verify the files, run `sha256sum -c SHA256SUMS.txt` from the `PascalForge` root.

---

## Quick start

### Option 1: Windows plug-and-play (no build required, ~47 MiB total)

Turn the official lightweight CPU build into a Pascal CUDA runtime (requires Windows x64, a Pascal-compatible NVIDIA driver, and CUDA 12.6–12.9 runtime libraries):

1. **Get host binaries**: Download `llama-b13171-bin-win-cpu-x64.zip` (24.5 MiB) from [llama.cpp `b13171`](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and extract it.
2. **Drop in the plugin**: Download `PascalForge-v0.1.3-b13171-win-x64-cuda12.6-sm61-ggml-cuda.zip` (22.7 MiB) from the [`v0.1.3` Release](https://github.com/Cerset/PascalForge/releases/tag/v0.1.3) and place `ggml-cuda.dll` into the same folder.
3. **Verify installation** (PowerShell):

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
(Get-FileHash .\ggml-cuda.dll -Algorithm SHA256).Hash   # should start with AD2B4697 (PascalForge v0.1.3 plugin)
.\llama-server.exe --list-devices                       # confirm your Pascal CUDA device appears (not 'none')
```

If the hash matches and `CUDA0: NVIDIA ...` appears, the plugin is active (the official CPU package ships no CUDA backend). Then run `llama-server.exe` or `llama-cli.exe` as usual; for Gemma 2/3/4, pass `-fa on -ctk q8_0 -ctv q8_0` to enable native `Q8_0` FlashAttention.

> [!NOTE]
> - Requires CUDA 12.6+ runtime DLLs (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`) on `PATH` or in the same folder (**do not** pair with the older upstream CUDA 12.4 `cudart` archive); installing CUDA 12.6–12.9 Toolkit usually puts these on `PATH` automatically.
> - Built with `GGML_BACKEND_DL`, so official dynamic-loading CPU/CUDA builds pick it up automatically. Match `b13171` for guaranteed `ggml-base.dll` ABI compatibility (very close builds like `b13132` also worked in testing; older builds with symbol changes like `b12793` do not load). For Linux or CUDA 12.0–12.4, use Option 2 below.

### Option 2: One-click build from source (Windows / Linux, any CUDA 12.x)

**Windows (x64 Developer PowerShell for Visual Studio 2022):**

```powershell
git clone --branch v0.1.3 https://github.com/Cerset/PascalForge.git
cd PascalForge
.\scripts\build.ps1
```

*Add `-AllowUnsupportedCompiler` for CUDA 12.6 + MSVC 19.44, `-WithTests` to also build `test-backend-ops` and `llama-perplexity`, or `-CheckOnly` for a dry-run check.*

**Linux / Bash:**

```bash
git clone --branch v0.1.3 https://github.com/Cerset/PascalForge.git
cd PascalForge
./scripts/build.sh
```

*Add `--with-tests` to also build the test suite, or `--check-only` for a dry-run check.*

Both scripts verify the patch SHA-256, check out `llama.cpp b13171`, apply `v0.1.3`, and build `ggml-cuda`, `llama-server`, `llama-cli`, and `llama-bench` into `../llama.cpp/build/bin`.

<details>
<summary>Expand: prerequisites & manual step-by-step build commands (Windows PowerShell / Bash)</summary>

Use Git, CMake 3.18 or newer, a C++17 compiler and CUDA 12.x. CUDA 12.6.77 was tested. [NVIDIA's compatibility guidance](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/) identifies R580 as the last driver branch supporting Pascal and CUDA 13.0 as the first toolkit without offline compilation for Pascal. The test host used driver 582.99. In b13171, `GGML_CUDA_FA` defaults to ON and the default `GGML_CUDA_FA_QUANTS` includes `q8_0-q8_0`.

#### Windows (manual)

Use x64 Developer PowerShell for Visual Studio 2022 with C++ Build Tools, Ninja, CMake and CUDA on PATH. The test host used MSVC 19.44.35228 and CMake 3.31.6. Ensure `nvcc --version` selects CUDA 12.x and `nvml.h` is on the include path. If using a separate NVML developer archive, prepend its `include` directory to `$env:INCLUDE`.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
Get-Content SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) {
        throw "Checksum mismatch for $file"
    }
}
$pf = (Get-Location).Path
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location ..\llama.cpp
git checkout 88405c1afe4557e6e90e078650d94d61a3a568aa
if ($LASTEXITCODE) { throw 'Checkout failed' }
$patch = "$pf\patches\pascalforge-b13171-v0.1.3.patch"
git apply --check $patch
if ($LASTEXITCODE) { throw 'Wrong base or conflicting changes' }
git apply $patch
if ($LASTEXITCODE) { throw 'Apply failed' }
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real `
    -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_NO_VMM=ON `
    -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TESTS=ON `
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF
if ($LASTEXITCODE) { throw 'Configure failed' }
cmake --build build --parallel 7 --target ggml-cuda llama-server llama-cli test-backend-ops llama-perplexity llama-bench
if ($LASTEXITCODE) { throw 'Build failed' }
```

Prefer a host compiler supported by your toolkit. The specific 12.6 / MSVC 19.44 pairing above used these additional configure arguments to bypass version checks. Using them can introduce compiler compatibility risks.

```powershell
'-DCMAKE_CUDA_FLAGS=--use-local-env -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/utf-8 -diag-suppress=177,221'
'-DCMAKE_CXX_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8 /EHsc /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'
'-DCMAKE_C_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8'
```

#### Bash (manual)

```bash
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID
sha256sum -c SHA256SUMS.txt
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
patch="$PWD/patches/pascalforge-b13171-v0.1.3.patch"
cd ../llama.cpp
git checkout 88405c1afe4557e6e90e078650d94d61a3a568aa
git apply --check "$patch"
git apply "$patch"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DGGML_CUDA=ON -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF
cmake --build build --parallel 7 --target ggml-cuda llama-server llama-cli test-backend-ops llama-perplexity llama-bench
```

</details>

See [validation instructions](benchmarks/RELIABILITY.md) for the standalone test and CUDA0 suite.

### Runtime switches

Both disable switches test for presence. A value of `0` still disables the feature. Remove the variable and start a fresh process to restore the default.

- `GGML_CUDA_DISABLE_GRAPHS=1` — disable CUDA Graphs replay (standard upstream switch).
- `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` — disable the `sm_61` width-grouped MoE tile dispatcher and fall back to the `v0.1.0` MMQ MoE path.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` — recommended on multi-GPU hosts.

---

## Scope, Limitations & Roadmap

- Performance depends on the model, quantization, batch size and hardware. The measured gains apply to the workload above.
- **Currently `D=256 / 512` (`Q8_0` KV)**: `fattn-tile-dp4a-sm61.cuh` currently instantiates `D=256` and `D=512` (Gemma 2/3/4). Adding `D=128` for Llama 3 / Qwen 2.5 & 3 / Mistral is future work.
- **MoE width-grouped dispatcher (`mmq.cu`)**: Currently conservatively whitelisted to `Q4_0`, 128-expert top-8, `ubatch=256`, and Gemma 4 26B expert matrix shapes; generalizing to arbitrary MoE shapes is left for follow-up.
- **Native `Q8_0` FA prefill KLD outlier**: Controlled ablations in [RELIABILITY.md](benchmarks/RELIABILITY.md) isolate the Gemma 4 26B `M=256` single-position `10.945` KLD peak to the native `Q8_0` FA prefill path; `v0.1.3` keeps this path unchanged to preserve prefill speed.
- Tested on dual NVIDIA P104-100 GPUs (`sm_61`, CUDA 12.6, Windows). Concurrent sampling can yield different text across runs.

## Credits & Acknowledgments

**Cers** maintains `Cerset/PascalForge` and directs development and testing on a dual P104-100 system.

Two AI assistants helped develop and validate the patches.

- **Gemini 4 Neon** worked on `v0.1.0`'s native `Q8_0` FlashAttention and matrix kernels, ran the multi-build comparison benchmarks, and prepared the release patch set.
- **GPT-6.3 Astra** worked on `v0.1.1`'s CUDA Graphs and MoE optimizations, tested long contexts and concurrent requests, and validated offset-view alignment and release builds.

PascalForge builds on [Kenneth Perry's `v3` Pascal optimizations](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d) and the CUDA backend developed by [the ggml authors](https://github.com/ggml-org/llama.cpp). We adapted the `v3` patches to `b13171` before developing `v0.1.0`, `v0.1.1`, and `v0.1.3`.

## License & Attribution

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution to `ggml-org/llama.cpp` and `s1mply-parad0x1cal/llama-cpp-sm61-optimizations`.
