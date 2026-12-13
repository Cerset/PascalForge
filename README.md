# PascalForge

**`Cerset/PascalForge`** is an independent CUDA optimization project for NVIDIA **Pascal GP10x (`sm_61`)** GPUs (GTX 1060 / 1070 / 1080 / 1080 Ti, Titan Xp, Tesla P4 / P40, P104-100 / P106-100). Release **`v0.1.2`** targets [`llama.cpp b13171`](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa).

Built on top of [`s1mply-parad0x1cal/llama-cpp-sm61-optimizations`](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations) (`v3`), PascalForge adds native **`Q8_0` DP4A/FP32-Q FlashAttention**, **`Q4_0` MMQ/MMVQ & MoE tuning** (`v0.1.0`), **Pascal CUDA Graphs & width-grouped MoE dispatch** (`v0.1.1`), and **multi-architecture fatbin & offset-view alignment safety guards**.

---

> **v0.1.2** updates the package names, installation instructions and checksums. All six patches are byte-for-byte identical to [v0.1.1](https://github.com/Cerset/PascalForge/releases/tag/v0.1.1). If you already applied that release, you can keep your build.
>
> **Validation** — The v0.1.1 release patch matched all 42 full-vocabulary logit snapshots from the benchmarked build on two P104-100 GPUs. See the [regression results](benchmarks/BENCHMARK-REPORT.md#6-v011-release-validation) for offset views, repeated graph execution and fallback dispatch.

## v0.1.1 Benchmark Results (Dual P104-100, Gemma 4 26B A4B IT QAT UD-Q4_K_XL, `Q8_0` KV Cache, 32K ctx)

Measured via strict **palindrome interleaving** with `llama-server` (`--ctx-size 32768 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on -ts 51,49 --batch-size 1024 --ubatch-size 256 --backend-sampling`):

| Metric | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | **`v0.1.1` vs Vanilla** | **`v0.1.1` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| **4,039 tok prompt (`prompt_ms`)** | 5,848.5 ms | 5,817.0 ms | **3,643.1 ms** | **-37.7%** (-2.21 s) | **-37.4%** (-2.17 s) |
| **4,039 tok decode speed** | 35.89 t/s | 39.88 t/s | **57.78 t/s** | **+61.0%** | **+44.9%** |
| **4,039 tok total wall time** | 6.715 s | 6.598 s | **4.183 s** | **-37.7%** (-2.53 s) | **-36.6%** (-2.42 s) |
| **SSE TTFT (444 / 1,843 / 5,869 tok)** | 1.24 / 2.50 / 7.59 s | 1.22 / 2.49 / 7.56 s | **0.77 / 1.98 / 5.06 s** | **-38% / -21% / -33%** | **-37% / -21% / -33%** |
| **2-slot concurrent wall time (2 × 1,843 tok)** | 6,445.8 ms | 6,414.2 ms | **4,774.7 ms** | **-25.9%** | **-25.6%** |
| **Min free VRAM (GPU0 / GPU1)** | 373 / 830 MiB | 371 / 828 MiB | **454 / 912 MiB** | **+81 / +82 MiB free** | **+83 / +84 MiB free** |
| **Decode `M=1` Mean KLD vs `-fa off -ctk f16` GT** | `0.06333` | `0.04666` | **`0.04695`** | **25.9% lower mean KLD** | `+0.00029` (tied) |

See the [benchmark report](benchmarks/BENCHMARK-REPORT.md) for methodology, offline probe results, single-operator timings and raw logs. Mean KLD improved at M=1 and increased slightly at M=2 and M=256 relative to vanilla. This release omits the probe executable and evaluation corpus.

---

## What's Inside

All changes are confined to `ggml/src/ggml-cuda/` (15 files total in the full patch; 13 files over `v3`):

1. **Pascal `sm_61` CUDA Graphs Enablement (`ggml-cuda.cu`)** — *available on eligible `sm_61` graphs*
   - Unlocks CUDA Graph replay on Pascal GP10x (`sm_61`) when compiled with `sm_61` SASS, preserving all upstream per-op compatibility checks, synchronous MoE fallbacks, and graph rebuild logic.
   - Cuts host launch overhead dramatically on multi-layer / MoE / PCIe-constrained setups (+21%–22% decode speed alone).
   - Escape hatch: set `GGML_CUDA_DISABLE_GRAPHS=1` to disable at runtime.

2. **Native `Q8_0` FlashAttention for Pascal (`fattn-tile-dp4a-sm61.cuh`, `fattn.cu`)** — *`D=256` (`GQA % 2 == 0`) & `D=512` (`GQA % 8 == 0`), `Q8_0` KV cache*
   - Sets `need_f16_K = false; need_f16_V = false;` — eliminates upstream `flash_attn_tile`'s per-layer `Q8_0 → F16` dequantization scratch buffer and DRAM round-trip (saving ~90 MiB/GPU and making `Q8_0` KV faster than `F16` on Pascal).
   - **Offset views** on `sm_61` use aligned temporary buffers when necessary, including on the fallback path. Aligned inputs keep their existing fast path.
   - **Prefill**: Zero-bank-conflict lane-owns-row `__dp4a` kernel (`D=256`) + 2-warp D-split 35.1 KiB smem kernel (`D=512`), with pre-load `-inf` mask tile skipping (**2.15×–3.40×** faster than vanilla, **2.19×–3.29×** faster than `v3`).
   - **Decode (`nq = 1, 2`)**: Keeps `Q` in **exact FP32** in registers while reading native `Q8_0` K/V directly + 4-row butterfly reduction on `D=512` (**2.21×–4.27×** faster than vanilla, `rel_l2 <= 2e-6` vs FP32 reference, and **25.9%** lower mean KLD at `M=1` than vanilla).

3. **`Q4_0` MMQ / MoE & MMVQ Optimizations (`mmq.cuh`, `mmq-vec-dot.cuh`, `mmq-config-pascal-dp4a.cuh`, `mmq.cu`, `mmvq.cu`)**
   - `rows_innermost` MoE tile traversal on `sm_61` to preserve 2 MiB L2 hot expert activations.
   - Vectorized `int4` `tile_y` / `y1_prefetch` (`J >= 16`) and zero-spill two-regime `Q4_0` DP4A register blocking + `occupancy = 3` on `sm_61` (`J = 8, 16, 24`). The `sm_62` compilation target keeps the upstream MMQ launch bounds.
   - `K`-aware MoE tile widening (`ne02 >= 32 && ne00 >= 1408`) + GPU-side width-grouped 8/16/24/32 MoE dispatch for Gemma 4 26B `Q4_0` experts (disable via `GGML_CUDA_DISABLE_SM61_MOE_TILES=1`).
   - `MMVQ_PARAMETERS_PASCAL_DP4A` `Q4_0` `rows_per_block = 8` (`ncols_dst = 1` & `mul_mat_vec_q_moe`) and `4` (`ncols_dst = 2`), selected by the Pascal DP4A parameter table, which also covers `sm_62`.

4. **`v3` Pascal Baseline (`fattn-dp4a-sm61.cuh`, `lop3-sm61.cuh`, `mmq-few.cu`, `fusion.cu`, `mmq-load-tiles.cuh`, `vecdotq.cuh`)**
   - Included in the full patch with added multi-architecture fatbin host/device safety guards (`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DP4A` and `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)`).

---

## Patch Files

Choose **one** patch set depending on your base tree:

| File | Base | Description |
|---|---|---|
| [`patches/pascalforge-b13171-v0.1.2.patch`](patches/pascalforge-b13171-v0.1.2.patch) | Clean upstream `llama.cpp b13171` (`88405c1`) | **Recommended standalone patch** (`v3` baseline + PascalForge `v0.1.0` / `v0.1.1` + multi-arch & alignment hardening) |
| [`patches/pascalforge-v0.1.2-over-v3.patch`](patches/pascalforge-v0.1.2-over-v3.patch) | PascalForge's local adaptation of [Kenneth Perry's `v3` patches](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d/patches) to `b13171` | For reviewing PascalForge changes over `v3`. Use the standalone patch above for a clean checkout. |
| [`patches/upstream-pr-split/`](patches/upstream-pr-split/) | Clean upstream `llama.cpp b13171` (`88405c1`) | 4 independent, stackable patches (`01` CUDA Graphs, `02` `Q4_0` MMVQ, `03` `Q4_0` MMQ/MoE, `04` native `Q8_0` FA) with zero `v3` dependency |

To verify the files, run `sha256sum -c SHA256SUMS.txt` from the `PascalForge` root.

---

## Quick Start (Apply & Build)

Use a CUDA 12.x toolkit that targets Pascal. We tested CUDA 12.6 with MSVC on Windows. The following example uses Bash, Git, CMake and a compatible C++ compiler.

```bash
set -e
git clone --branch v0.1.2 https://github.com/Cerset/PascalForge.git
(cd PascalForge && sha256sum -c SHA256SUMS.txt)
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 88405c1afe4557e6e90e078650d94d61a3a568aa

git apply --check ../PascalForge/patches/pascalforge-b13171-v0.1.2.patch
git apply ../PascalForge/patches/pascalforge-b13171-v0.1.2.patch

cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="61-real" \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA=ON

cmake --build build --config Release -j
```

We also compiled the updated attention and MMQ files for `60;61;75;86` and `60;75`. Only `sm_61` received GPU runtime testing.

### Runtime Environment Switches
- `GGML_CUDA_DISABLE_GRAPHS=1` — disable CUDA Graphs replay (standard upstream switch).
- `GGML_CUDA_DISABLE_SM61_MOE_TILES=1` — disable the `sm_61` width-grouped MoE tile dispatcher and fall back to the `v0.1.0` MMQ MoE path.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` — recommended on multi-GPU hosts.

---

## Scope, Limitations & Roadmap

- Performance depends on the model, quantization, batch size and hardware. The measured gains apply to the workload above.
- **Currently `D=256 / 512` (`Q8_0` KV)**: `fattn-tile-dp4a-sm61.cuh` currently instantiates `D=256` and `D=512` (Gemma 2/3/4). Adding `D=128` for Llama 3 / Qwen 2.5 & 3 / Mistral is straightforward future work.
- **MoE width-grouped dispatcher (`mmq.cu`)**: Currently conservatively whitelisted to `Q4_0`, 128-expert top-8, `ubatch=256`, and Gemma 4 26B expert matrix shapes; generalizing to arbitrary MoE shapes is left for follow-up.
- `v0.1.1` was tested on dual NVIDIA P104-100 GPUs (`sm_61`, CUDA 12.6, Windows). Concurrent sampling can yield different text across runs.

## Credits & Acknowledgments

**Cers** maintains `Cerset/PascalForge` and directs development and testing on a dual P104-100 system.

Two AI assistants helped develop and validate the patches.

- **Neon** worked on `v0.1.0`'s native `Q8_0` FlashAttention and matrix kernels, ran the multi-build comparison benchmarks, and prepared the release patch set.
- **Astra** worked on `v0.1.1`'s CUDA Graphs and MoE optimizations, tested long contexts and concurrent requests, and validated offset-view alignment and release builds.

PascalForge builds on [Kenneth Perry's `v3` Pascal optimizations](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d) and the CUDA backend developed by [the ggml authors](https://github.com/ggml-org/llama.cpp). We adapted the `v3` patches to `b13171` before developing `v0.1.0` and `v0.1.1`.

## License & Attribution

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution to `ggml-org/llama.cpp` and `s1mply-parad0x1cal/llama-cpp-sm61-optimizations`.
