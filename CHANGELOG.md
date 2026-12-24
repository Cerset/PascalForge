# Changelog

`v0.1.4` targets [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374). `v0.1.0`–`v0.1.3` targeted [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). Historical logs use internal names.

| Version | Name in logs | Status and scope |
|---|---|---|
| `v3` | `v3` | Kenneth Perry's Pascal baseline, adapted locally for b13171. |
| `v0.1.0` | `v4` | Internal build. Native Q8_0 attention, Q4_0 MMQ and MMVQ tuning. No public tag. |
| `v0.1.1` | `v5` | Benchmarked build added CUDA Graphs and grouped MoE tiles. The public patch also included offset-view handling and architecture guards. |
| `v0.1.2` | Same code as the public `v0.1.1` | Documentation, file names and checksums. All six patch contents stayed identical. |
| `v0.1.3` | `v0.1.3` (logs use `candidate`) | MMVQ partial-block row bounds fix, standalone regression tests, full `CUDA0` backend pass (23,562/23,562) and [validation results](benchmarks/RELIABILITY.md). |
| `v0.1.4` | `v0.1.4` (`b13681`) | Rebased onto `llama.cpp b13681` (`1d113fe0`). Replaces duplicated MMVQ K-loop with single-loop `max_row` tail clamping (`B3`), adapts `Q4_0` MMQ register blocking to `b13681`'s packed `GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0` layout, keeps fast single-level INT8 native `Q8_0` FA as default, and adds opt-in 2-term fixed-ratio residual DP4A prefill via `GGML_CUDA_SM61_FA_HIGH_PRECISION=1`. Unified `GGML_BACKEND_DL` DLL (`297dfd63…`) passed **25,561 / 25,561** unfiltered `CUDA0` tests and dropped directly into official `llama-b13681-bin-win-cpu-x64.zip`. |

## v0.1.4

- **Upstream rebase onto `llama.cpp b13681` (`1d113fe07aaf9ab8cd2348b386df10c6df711374`)**:
  - Adapted `Q4_0` register-blocked MMQ loop and `sm_61` 3-block occupancy (`J=8/16/24`) to `b13681`'s packed `GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0` (`sram_stride` + `QI8_1`, **33/33 `Q4_0` MMQ kernels 0 spill**).
  - Updated `mmvq.cu` `full_rows` template parameter to interoperate cleanly with `b13681`'s variadic `typename... group_t` MMVQ groups and moved `unpack_scales_q3_K` `sm_61` `lop3` helper to `quantize-unpack.cuh`.
  - Updated standalone `patches/pascalforge-b13681-v0.1.4.patch` (`17` files in `ggml/src/ggml-cuda/`) and all 4 zero-`v3`-dependency split patches (`01`–`04`) in `patches/upstream-pr-split/` (verified individually and stacked forward/reverse on clean `b13681`).
- **Single-loop MMVQ tail clamping (`B3`, enabled by default)**: Replaced the duplicated K-loop accumulation (`accumulate(false/true)`) in `mul_mat_vec_q` and `mul_mat_vec_q_moe` with a single-loop `max_row = nrows_dst - uint32_t(row0) - 1` tail-lane clamp, preserving the compile-time `full_rows` fast path for aligned `Q4_0` (`rpb=8`/`4`/`moe8`).
- **Optional high-precision native `Q8_0` FlashAttention prefill (`GGML_CUDA_SM61_FA_HIGH_PRECISION=1`)**: Added compile-time templated 2-term fixed-ratio residual DP4A `Q` quantization (`d_lo = d_hi / 254`, `2×8` D-split for `D=512`, **20/20 `sm_61` FA kernels 0 stack / 0 spill**). Unset or `0` keeps the fast single-level INT8 default; `1` reduces single-op RMS error vs FP64 by `252×–255×` on both `D=256` and `D=512`. `M=1/2` exact-FP32-`Q` decode kernels are shared and unchanged.
- **Unified `GGML_BACKEND_DL` validation on `b13681` (`297dfd63…`, dual P104-100, `61-real`, CUDA 12.6, MSVC 19.44)**:
  - The exact shipped dual-export DLL (`ggml_backend_init` + `ggml_backend_cuda_init`, `110,028,800` B) passed `tests/test-mmvq-tail.cpp` **80/80**, `test-backend-ops -b CUDA0` `MUL_MAT` (**3,684/3,684**), `MUL_MAT_ID` (**1,761/1,761**), `MUL_MAT_FUSION` (**2,080/2,080**), `FLASH_ATTN_EXT` in both modes (`=0`: **4,740/4,740**; `=1`: **4,740/4,740**), and unfiltered **`all` (25,561/25,561)** with 0 failures.
  - Dropped directly into official `llama-b13681-bin-win-cpu-x64.zip`: `--list-devices` recognized both P104-100 GPUs; Gemma 4 26B QAT `llama-bench` (`-ts 51/49 -fa 1 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256`) reached **`pp512 1,115.5` / `pp2048 1,349.2` / `tg128 61.34 t/s`** (`d=0`) and **`pp2048 826.0` / `tg128 52.09 t/s`** (`d=16384`) at `HP=0` (`pp2048 1,319.9 / 741.4` and `tg128 61.30 / 52.10` at `HP=1`); 3-chunk KLD matched `b13171` to 6 decimal digits (`Max 10.944731` at `HP=0`, `8.594252` at `HP=1`); and isolated 64K unified KV / 3-slot concurrent `llama-server` smoke tests passed `3/3` HTTP 200 in both modes (`7,837 / 7,458 MiB` VRAM).
- **Pre-rebase `b13171` dense + MoE mechanism studies** (Gemma 4 E4B dense 11-chunk KLD & Gemma 4 26B 11-chunk held-out KLD + MoE routing replay) are preserved in [RELIABILITY.md](benchmarks/RELIABILITY.md).

## v0.1.3

- Pass the real number of rows in each matrix through the MMVQ launch chain. With single-token `MUL_MAT_ID`, the destination column stride spans multiple experts. Using it as a row bound could corrupt another expert or overrun the output, including when clearing a skipped expert.
- Guard partial blocks before reading weights and gates in both MMVQ kernels. Bound bias reads and writes by the matrix height. Complete blocks use a separate unrolled accumulation loop without per-row checks, with compile-time `full_rows` specialization for aligned `Q4_0` matrices. The bounds change applies to shared MMVQ code across quantizations and architectures.
- Verified on P104-100 (`61-real`, CUDA 12.6): standalone `tests/test-mmvq-tail.cpp` 80/80 passed (vs 68/80 on `v0.1.1`/`v0.1.2`); upstream `test-backend-ops -b CUDA0` passed `MUL_MAT` (2,884/2,884), `MUL_MAT_ID` (1,518/1,518), `FLASH_ATTN_EXT` (4,518/4,518) and full `all` (23,562/23,562) with zero failures; `mmvq.cu` compiled cleanly across `sm_60;61;62;75;86;87`.
- Added aligned `Q4_0` microbenchmarks (−0.14% to +0.41%, largest observed increase +0.36 µs on two-token `704×2816`), CUDA Graphs `llama-bench` ablations (`Qwen3-0.6B-Q4_K_M` tg128 +39.15%, `Gemma 4 26B` tg128 +21.76%), `Qwen3-0.6B-Q4_K_M` 20-chunk KLD control (5,100/5,100 matching vanilla), and four-way `Gemma 4 26B` `M=256` KLD ablation isolating the `10.945` single-position peak to native `Q8_0` FA prefill (unchanged in `v0.1.3`).
- Added bilingual documentation (`README.md` / `README.zh-CN.md`), one-click build scripts (`scripts/build.ps1`, `scripts/build.sh`), and a prebuilt Windows `sm_61` `ggml-cuda.dll` Release archive built with `GGML_BACKEND_DL` (`SHA-256 ad2b4697…`, verified as a drop-in for official `llama-b13171-bin-win-cpu-x64.zip` and 80/80 `test-mmvq-tail`).
- Update the standalone patch, the incremental patch and split patch 02 together. Start from a clean base. Applying the new standalone patch over an older release is unsupported.

## v0.1.2

[Release](https://github.com/Cerset/PascalForge/releases/tag/v0.1.2) at `e037160`. The standalone patch SHA-256 was `e84e5f32fa9cb9c883eb72b132f3b4789cd27f950bdf872589ea0bf99bd7a34b`. Its MMVQ code has the same partial-block issue as v0.1.1. The release notes now flag this limitation.

## v0.1.1 tag history

The published `v0.1.1` tag was moved from [0eb0bd0](https://github.com/Cerset/PascalForge/commit/0eb0bd0735d84b16fd1b2ad056ea9e184cc16761) (tag object `c7e9f81`) to [512c591](https://github.com/Cerset/PascalForge/commit/512c591d949cbbc133886ca2ee2c7510935c0458) (tag object `a24b879`). Both snapshots have the same standalone CUDA patch. File names, documentation, checksums and the set of supporting files differ. Identify an old checkout with `git rev-parse HEAD` and use the manifest from that commit.

Future corrections use a new version. Published tags stay fixed.
