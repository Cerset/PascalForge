# Changelog

`v0.2.0` targets [llama.cpp b13707](https://github.com/ggml-org/llama.cpp/commit/6db905fd7330a1684474c418282effaf8f418a6a). `v0.1.4` targeted [llama.cpp b13681](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374). `v0.1.0`–`v0.1.3` targeted [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). Historical logs use internal names.

| Version | Name in logs | Status and scope |
|---|---|---|
| `v3` | `v3` | Kenneth Perry's Pascal baseline, adapted locally for b13171. |
| `v0.1.0` | `v4` | Internal build. Native Q8_0 attention, Q4_0 MMQ and MMVQ tuning. No public tag. |
| `v0.1.1` | `v5` | Benchmarked build added CUDA Graphs and grouped MoE tiles. The public patch also included offset-view handling and architecture guards. |
| `v0.1.2` | Same code as the public `v0.1.1` | Documentation, file names and checksums. All six patch contents stayed identical. |
| `v0.1.3` | `v0.1.3` (logs use `candidate`) | MMVQ partial-block row bounds fix, standalone regression tests, full `CUDA0` backend pass (23,562/23,562) and [validation results](benchmarks/RELIABILITY.md). |
| `v0.1.4` | `v0.1.4` (`b13681`) | Rebased onto `llama.cpp b13681` (`1d113fe0`). Single-loop `B3` MMVQ tail clamping, packed `Q4_0` MMQ adaptation, opt-in `HP=1` native `Q8_0` FA prefill. Passed 25,561/25,561 unfiltered `CUDA0` tests. |
| `v0.2.0` | `v0.2.0` (`b13707`, `e37b7fe`) | Rebased onto `llama.cpp b13707` (`6db905fd7`). Adds native `sm_61` direct-P2P/16B/4 MiB AllReduce, expanded native FA (`K8V8`/`K8V4`/`K4V4`, `D=64/128/256/512`, odd GQA, `mask==nullptr`, ragged `n_kv`, `D=256/512` F16 decode), multi-row K-quant/IQ4/Q8 `MMVQ` + 7-type MoE `group_tiles`, Pascal FP32 `conv2d` `cublasSgemm`, and edge-case hardening. Unified `GGML_BACKEND_DL` DLL (`ed2c6e16…`) passed **25,630/25,630** unfiltered `CUDA0`, **4,805/4,805** `HP=1` FA, **126/126 × 2** AllReduce, and verified drop-in compatibility from **Stable `v1.2.0` (`b13368`) through Nightly `b13727`**. |

## v0.2.0

- **Upstream rebase onto `llama.cpp b13707` (`6db905fd7330a1684474c418282effaf8f418a6a`)**:
  - Unified standalone patch `patches/pascalforge-b13707-v0.2.0.patch` (`34` files in `ggml/`, `456,071 B`, pure LF, SHA-256 `deba56c4…`, forward/reverse `--whitespace=error` verified on clean `b13707`).
  - Shipped Windows x64 dual-export DLL (`ggml_backend_init` + `ggml_backend_cuda_init`, commit `e37b7fe`, SHA-256 `ed2c6e1692a85e83977ac3f53b7b7f1b356fa4eb5cbd72c08e0a1506112a8667`) verified drop-in compatible across official Windows x64 CPU hosts: **Stable `v1.2.0` (`b13368`)**, **`b13707`**, and **Nightly `b13727`** (`--list-devices`, `llama-bench` `K8V8`/`F16`, and greedy `llama-completion` char-exact across all 3 hosts).
- **Pascal `sm_61` Multi-GPU AllReduce (`allreduce.cu`)**:
  - Native 16-byte (`int4`) loads/stores on `sm_61`, 4 MiB default chunked-kernel staging/threshold, 4-slot ring (`GGML_CUDA_AR_POOL_SIZE=4`), and `#if !defined(GGML_USE_HIP)` WDDM `cudaEventQuery` pre-pass before `cudaEventSynchronize`.
  - Auto-detected bidirectional **kernel-only direct P2P** (`cudaDeviceCanAccessPeer`/`cudaDeviceEnablePeerAccess`, saves 32 MiB VRAM/GPU by skipping `dev_tmp`, avoids dual-P104 `cudaMemcpyPeerAsync` silent-loss hazard, with `GGML_CUDA_AR_NO_P2P=1` host-staged fallback).
  - Verified `126/126` (`81` default + `36` 4 MiB edge + `9` FP32 edge, `ranks=identical`) in BOTH direct P2P (`1.15 GB/s` sustained) and host-staged (`0.76–0.78 GB/s`).
  - Gemma 4 26B QAT `-sm tensor` `K8V4` (`-ts 51/49 -b 1024 -ub 256 -fa 1`, `e37b7fe` vs pre-Wave-2 hardening snapshot `be3c4e0`): **`pp512@0K` `+22.36%`** (`490.7 → 600.4 t/s`), **`pp512@32K` `+13.63%`** (`310.0 → 352.2 t/s`), `tg128` `+0.10%` (`58.25 → 58.31 t/s`) / `-0.01%` (`50.47 → 50.47 t/s`).
- **Expanded Native `sm_61` FlashAttention (`fattn-tile-dp4a-sm61.cuh`, `fattn.cu`)**:
  - Added native `D=64` DP4A FA (`K8V8`/`K8V4`/`K4V4`, `HP=0/1`, decode & prefill), odd-GQA head-bounds padding (`gqa_ratio = 3, 5, 7, ...`), `mask == nullptr` & ragged `n_kv` (`n_kv % 32 != 0`) support, `D=256` `GQA=4/8` tiles, `D=256 HP=1` SMEM reduction (`<= 23.0 KiB` for 2 blocks/SM), and native `sm_61` `F16`-KV decode for `D=256/512` (with stock `fattn-tile`/`fattn-vec` kept for `F16` prefill and `D=64/128` `F16` decode).
  - Restored `REG:80` footprint on `D=128 ncols2=2` `decode_fp32q` (`Qwen3-0.6B K8V8` **9/9 points positive `+0.13%..+2.86%`** on `e37b7fe` vs `be3c4e0`) and register softmax in `d512_ncols8`.
  - Measured on internal snapshot `5cf5a7a` vs `be3c4e0`: Gemma 4 26B `F16 -sm layer` `tg128` **`+2.24%` @16K / `+4.42%` @32K** (`pp512` `-0.32%..+0.25%`); `fa_swa_f16` `1.000×–1.544×`; `fa_d64_f16_odd` up to **`4.027×`** (`D=64` decode **`1.39×–1.56×`**, `D=512 F16` decode `1.23×`; 2 minor `D=64` quantized `nb=512` prefill cases `0.967×–0.976×`).
- **K-quant / IQ4 / Q8 Multi-Row `MMVQ` (`mmvq.cu`), 7-Type MoE `group_tiles` (`mmq.cu`), BF16 cuBLAS (`mm.cu`), FP32 `conv2d` (`conv2d.cu`)**:
  - Enabled `rpb=4` + `full_rows` bounds elimination for `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`/`IQ4_XS` on unfused large grids (`m >= 4096`, single & grouped MMVQ) and unfused MoE `n <= 4`: **`1.150×–1.235×`** at `n=1` (`Q4_K 1.235×`, `IQ4_NL 1.222×`, `IQ4_XS 1.218×`, `Q5_K 1.206×`, `Q8_0 1.196×`, `Q6_K 1.150×`) and **`1.081×–1.206×`** at `n=2` (`e37b7fe` vs `be3c4e0`); MoE up to **`1.888×`** (`5cf5a7a` vs `be3c4e0`, 4 minor `n=8` cases `0.955×–0.975×`).
  - Unlocked `mmq_group_sm61_tiles` for all 7 validated types (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`) and lowered NVIDIA `sm_61` BF16→F32 cuBLAS threshold from `128` to `8`.
  - Added thresholded FP32 `cublasSgemm` (`1×1` pointwise + chunked `im2col`) on `sm_61` in `conv2d.cu` (`0/39` regressions, **`0.996×–2.007×`** measured on `5cf5a7a` vs `be3c4e0`).
- **Hardening & Diagnostics**:
  - `mmvf.cu`: Gated `mul_mat_vec_f_f32_warp_rows` strictly to `sm_61`, guarded thin matrices (`!(nrows <= 8 && ncols >= 4096)`), removed `__restrict__` on `x_bias`, switched to `GGML_CUDA_RESTRICT` + PDL sync/lc.
  - Tightened 32-bit `fastdiv` bounds `UINT32_MAX → INT32_MAX` (`unary.cu`, `set-rows.cu`); added F32 `dst` guard/assert in `mmq-few.cu`; guarded 2-term residual `inv_d_lo` with `d_lo >= FLT_MIN` (`fattn-tile-dp4a-sm61.cuh`); fixed `static inline` `-Wunused-function`, `GGML_CUDA_ASSUME`, odd-GQA `dp4a_sm61_prefer_vec`, `GGML_CUDA_DISABLE_SM61_MOE_TILES` `atoi != 0`, and startup `GGML_LOG_WARN` if a `sm_61` GPU runs a build lacking `sm_61` codegen.
- **Verification Summary on Shipped DLL (`e37b7fe` / `ed2c6e16…`, Windows x64, dual P104-100, CUDA 12.6)**:
  - `cuobjdump --dump-resource-usage`: **788/788** custom `sm_61` kernels **0 spills** (`STACK:0 LOCAL:0`, `max_SMEM = 46,080 B <= 48 KiB`), 0 new/worse spills across all 6,992 functions. Note: clean NVCC builds emit `#550-D` on `lop3-sm61.cuh:77` (`tmp` set-but-unused in inline PTX); 0 warnings in all other modified/added files.
  - `test-backend-ops -b CUDA0`: **25,630 / 25,630 PASS** (unfiltered `HP=0`) and **4,805 / 4,805 PASS** (`FLASH_ATTN_EXT HP=1`); **6/6** FP64 FA probes `0/45 FAILED`; `test-mmvq-tail` **80/80 PASS**.
  - Independent targeted checks: K8V4 `67/67 × 4` (`CUDA0`/`CUDA1` × `HP=0/1`), AllReduce `126/126 × 2`, grouped MMVQ `72/72`, K8V4 offset-view `40/40 × 2`, and 3-slot Gemma 4 26B QAT 64K unified KV server stress (concurrent cancel + 32,169-tok recall).
  - Gemma 4 26B 3-chunk KLD (vs historical `b13603` F16 reference, `c=2048, b=1024, ub=256, HP=0`, summary-identical to `be3c4e0`): `F16` `58.921263 / 0.102034 / 88.237%`, `K8V8` (default) `60.734425 / 0.117779 / 87.260%`, `K8V4` (optional VRAM-saving) `61.161384 / 0.196370 / 82.633%`.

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
