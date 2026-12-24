# v0.1.3 validation

These measurements cover two P104-100 cards, CUDA 12.6.77, driver 582.99, MSVC 19.44 and a Release build for `61-real`. The [build instructions](../README.md#quick-start) use upstream `b13171` (`88405c1afe4557e6e90e078650d94d61a3a568aa`). The v0.1.3 build (labeled `candidate` in raw logs) and vanilla build shared the same compiler options, including `LLAMA_BUILD_TESTS=ON`, `GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_NO_VMM=ON`, `GGML_CUDA_GRAPHS=ON` and `GGML_CUDA_FA=ON`.

| Input | SHA-256 |
|---|---|
| Historical `v0.1.3` standalone patch | `0bb6f44a2d38dba13c009457420c101b619fa98df66f2afdbdff5ceba420fce1` |
| v0.1.3 CUDA DLL used for tests | `61b080bf01ae5b061190d3cb6e37f19fd0c83dbd3d207671f0f09bc7847630a7` |
| v0.1.3 Release drop-in DLL (`GGML_BACKEND_DL`) | `ad2b4697c6f9632322ab3366a306202b90c4bf176d170f0cd2de72cb1e3426f8` |
| Vanilla CUDA DLL | `ca9c4abffab1ab1b75a5eb3f1823ee13fcaa3aeee78217d8e0725d336b0283f2` |
| Public v0.1.1 / v0.1.2 control DLL | `e000aaea48db8bb23738d4b99db4631034c9273c5a4675ba3f58fc1d0ea4f753` |
| Diagnostic DLL with native FA prefill disabled | `70ea9018ce8462abc8d1de6bba84b22565dc91380d76f29db11b335956dc3893` |

The standalone and incremental paths produced matching sources for all 15 affected files. Each split patch applied and reversed individually and in sequence. The distributed patches use LF. After normalizing line endings their output matched the Windows build inputs. In addition, the modified `mmvq.cu` compiled cleanly with CUDA 12.6 across `sm_60;61;62;75;86;87` (compile-only check; runtime testing remains P104-100 only). The prebuilt Release DLL links the same 152 kernel object files with `ggml-cuda.cu` recompiled with `-DGGML_BACKEND_DL` to export `ggml_backend_init`; it passed 80/80 `test-mmvq-tail` and loaded cleanly into official `llama-b13171-bin-win-cpu-x64.zip` (`llama-server --list-devices` and `llama-bench` with `-fa 1 -ctk q8_0 -ctv q8_0`).

## Tail rows

[The standalone test](../tests/test-mmvq-tail.cpp) compares every output with an analytical result, including skipped experts and neighboring outputs. It fills both sides of the output with canaries. It uses exactly representable constant Q4_0 rows and Q8_1 activation scales, so plain matmuls require exact agreement. A dense SwiGLU graph with two biases uses a tolerance of `2e-5 × (1 + |expected|)`. Pascal dispatch keeps MoE fusion off.

For each of 1, 7, 13, 32, 33, 34, 36 and 40 rows, the test uses K=160 and 2,848. Each K covers dense and 3-of-5 expert products at one and two tokens, plus the single-token dense SwiGLU graph. The expert cases rotate IDs across eight evaluations, including negative IDs in each slot.

| Build | Passing cases | Observation |
|---|---:|---|
| Public v0.1.1 / v0.1.2 code | 68/80 | Both K sizes failed single-token `MUL_MAT_ID` at each of the six partial heights. Valid outputs and trailing canaries changed. |
| v0.1.3 | 80/80 | All outputs and canaries matched. |

The test detects incorrect values and writes. It cannot detect an unused out-of-bounds read. No Compute Sanitizer result is claimed. The source guards weight and gate reads before issuing dot products, including the explicit prefetch path. The output stride is still used for addressing. The row bound comes from the matrix height.

## Reproduction on Windows

Continue in the llama.cpp checkout from the README with `$pf` pointing at PascalForge. Complete all builds before timing. Use an idle GPU and keep each build's executable and libraries together. The previous-release test should only run in isolation because it deliberately exercises a known out-of-bounds write.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
foreach ($name in 'test-mmvq-tail','bench-mmvq') {
    cl.exe /nologo /O2 /EHsc /std:c++17 /utf-8 /Iggml\include "$pf\tests\$name.cpp" `
        "/Fe:build\bin\$name.exe" /link /LIBPATH:build\ggml\src `
        ggml.lib ggml-base.lib build\ggml\src\ggml-cuda\ggml-cuda.lib
    if ($LASTEXITCODE) { throw "Build failed for $name" }
}
.\build\bin\test-mmvq-tail.exe
if ($LASTEXITCODE) { throw 'Tail test failed' }
foreach ($op in 'MUL_MAT','MUL_MAT_ID','FLASH_ATTN_EXT','all') {
    $filter = @()
    if ($op -ne 'all') { $filter = @('-o', $op) }
    .\build\bin\test-backend-ops.exe -b CUDA0 @filter
    if ($LASTEXITCODE) { throw "Failure in $op" }
}
.\build\bin\bench-mmvq.exe
```

## CUDA0 backend regression

Each row comes from a separate invocation. The full run includes the three operation groups. Counts exclude unsupported cases. CUDA1 and CPU were skipped as test targets by `-b CUDA0`. The test program used the CPU backend for reference. The linked gzip logs retain the case lists, with terminal color codes and trailing whitespace removed and newlines normalized. [Tail log](v0.1.3/tail.log) includes the old control.

| Selection | Passed / run | Unsupported |
|---|---:|---:|
| [MUL_MAT](v0.1.3/MUL_MAT.log.gz) | 2,884 / 2,884 | 521 |
| [MUL_MAT_ID](v0.1.3/MUL_MAT_ID.log.gz) | 1,518 / 1,518 | 8 |
| [FLASH_ATTN_EXT](v0.1.3/FLASH_ATTN_EXT.log.gz) | 4,518 / 4,518 | 1,631 |
| [all](v0.1.3/all.log.gz) | 23,562 / 23,562 | 7,186 |

## Aligned Q4_0 timings

[bench-mmvq.cpp](../tests/bench-mmvq.cpp) times CUDA0 graphs including activation quantization. Inputs and weights are zero-filled. The MoE cases use 128 experts, eight selected per token and fixed IDs. Each process warms up with 40 submissions and reports the median of nine groups of 200 synchronized-at-end submissions. The table takes the median across four processes per DLL, in order A B B A B A A B. A is the public `v0.1.1`/`v0.1.2` control (`previous`), B is `v0.1.3` (`candidate`). See the [per-process log](v0.1.3/aligned.log).

| Operation | K × rows | Tokens | A, µs | B, µs | Time change |
|---|---|---:|---:|---:|---:|
| Dense | 2816 × 65536 | 1 | 417.961 | 417.791 | −0.04% |
| Experts | 2816 × 1408 | 1 | 79.610 | 79.514 | −0.12% |
| Experts | 704 × 2816 | 1 | 46.806 | 46.741 | −0.14% |
| Dense | 2816 × 65536 | 2 | 483.351 | 483.588 | +0.05% |
| Experts | 2816 × 1408 | 2 | 153.513 | 153.338 | −0.11% |
| Experts | 704 × 2816 | 2 | 86.569 | 86.924 | +0.41% |

The host selects kernels with compile-time row bounds elimination for aligned Q4_0 matrices. CUDA 12.6 `cuobjdump --dump-resource-usage` showed zero stack and local bytes for these specializations. The largest observed increase was about 0.36 µs on the two-token down projection. These timings do not establish zero regression on every shape.

## CUDA Graphs ablation

These are separate `llama-bench` throughput tests with Q8_0 KV. Each process ran three repetitions of pp256 and tg128. The table gives the median of six samples from two processes per setting. In the [Qwen log](v0.1.3/graphs-qwen.log) the order is v0.1.3 on (`candidate`), off, off, on. The [Gemma log](v0.1.3/graphs-gemma.log) adds a public control (`previous`) at each end. Only the v0.1.3 on/off pair isolates the runtime switch. A positive change means higher tokens per second with replay enabled.

| Model and workload | Public control | v0.1.3 off | v0.1.3 on | On vs off |
|---|---:|---:|---:|---:|
| Qwen pp256 | — | 4,766.28 | 5,173.79 | +8.55% |
| Qwen tg128 | — | 123.35 | 171.64 | +39.15% |
| Gemma pp256 | 870.45 | 831.08 | 869.81 | +4.66% |
| Gemma tg128 | 60.87 | 49.97 | 60.84 | +21.76% |

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$opts = @('-m',$model,'-ngl',999,'-t',12,'-p',256,'-n',128,'-b',1024,'-ub',256,
          '-fa','on','-ctk','q8_0','-ctv','q8_0','-r',3,'-o','jsonl')
$device = @('-dev','CUDA0')  # Qwen
# $device = @('-ts','51/49')  # Gemma
Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS,Env:GGML_CUDA_DISABLE_SM61_MOE_TILES -ErrorAction SilentlyContinue
& $bench @opts @device
try {
    $env:GGML_CUDA_DISABLE_GRAPHS = '1'
    & $bench @opts @device
} finally {
    Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
}
```

Repeat in reverse order. The benchmark uses a new process for each setting and synthetic input. The values do not predict server throughput with arbitrary prompt lengths, concurrency or sampling.

## Model checks

Both models used `eval_long.txt` (73,322 bytes, SHA-256 `808228199fb37cd388f9b6f9678fb1b38e5ce2acbea1a720b69a2c97e657f124`). This historical evaluation corpus is unavailable in the repository. The table identifies the tested files.

| GGUF | SHA-256 |
|---|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` | `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891` |

Use the same model, input and device options in every comparison for that model. Generate the reference once with the vanilla DLL. The settings below are PowerShell examples. Set `$model` and `$corpus` to the corresponding paths. Each executable path should resolve to the build named by the variable, with that build's own DLLs in the same directory.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS,Env:GGML_CUDA_DISABLE_SM61_MOE_TILES -ErrorAction SilentlyContinue
$common = @('-m',$model,'-f',$corpus,'-ngl',999,'-t',12,'-b',256,'-ub',256)
# Qwen
$eval = $common + @('-dev','CUDA0','-c',512,'--chunks',20,'--kl-divergence-base','qwen.kld')
# For Gemma replace the previous assignment with the following
# $eval = $common + @('-ts','51,49','-c',2048,'--chunks',3,'--kl-divergence-base','gemma.kld')
& $vanilla @eval -fa off -ctk f16 -ctv f16
if ($LASTEXITCODE) { throw 'Reference generation failed' }
$compare = $eval + @('-fa','on','-ctk','q8_0','-ctv','q8_0','--kl-divergence')
& $vanilla @compare
& $v013 @compare
# Gemma only
& $fallback @compare
try {
    $env:GGML_CUDA_DISABLE_SM61_MOE_TILES = '1'
    & $v013 @compare
    & $fallback @compare
} finally {
    Remove-Item Env:GGML_CUDA_DISABLE_SM61_MOE_TILES -ErrorAction SilentlyContinue
}
```

The fallback DLL is a diagnostic rebuild. In `ggml/src/ggml-cuda/fattn.cu`, change the eligibility test at the return of `BEST_FATTN_KERNEL_DP4A_SM61_Q8` to the following condition and rebuild `ggml-cuda` separately.

```cpp
if (Q->ne[1] <= 2 && ggml_cuda_flash_attn_tile_dp4a_sm61_q8_eligible(cc, dst)) {
    return BEST_FATTN_KERNEL_DP4A_SM61_Q8;
}
```

This preserves the dedicated one- and two-query kernels and lets larger queries continue through the existing selector. The v0.1.3 patch contains no diagnostic change. To locate per-chunk peaks, the diagnostic `llama-perplexity` build logged the `kld_values` array immediately before sorting in `tools/perplexity/perplexity.cpp`. The calculation and saved reference format were unchanged. Each chunk has `n_ctx - 1 - n_ctx/2` scored positions. For a zero-based index `i` within it, the logit position is `n_ctx/2 + i` and the predicted token is the next position.

### Qwen3-0.6B Q4_K_M

This dense single-GPU control uses 20 chunks of 512 tokens with batch and microbatch 256. Each comparison scored 5,100 positions. The [KLD excerpts](v0.1.3/qwen-kld.log) and [position data](v0.1.3/qwen-positions.csv) agree across all 5,100 recorded KLD values at eight significant digits.

| Build | Mean KLD | Maximum | Mean PPL | Same top-1 |
|---|---:|---:|---:|---:|
| Vanilla | 0.002201 ± 0.000062 | 0.124774 | 9.515748 | 98.373% |
| v0.1.3 | 0.002201 ± 0.000062 | 0.124774 | 9.515748 | 98.373% |

This checks one dense model and one batch size. It does not exercise the Gemma-specific MoE dispatcher or establish equivalence for other Q4_K_M models.

### Gemma 4 26B prefill at M=256

The original three-chunk workload reproduced the historical peak. [Per-position KLD](v0.1.3/gemma-positions.csv) and [log excerpts](v0.1.3/gemma-kld.log) cover 3,069 scored positions per run. The last column compares the **same position** in every run.

| Native prefill | Grouped MoE tiles | Mean KLD | 99.9% | Maximum | Chunk 2, logit 1770 |
|---|---|---:|---:|---:|---:|
| Vanilla | Vanilla | 0.101292 | 3.189528 | 4.353353 | 0.031828 |
| On | On | 0.106737 | 4.231726 | 10.944731 | 10.944731 |
| On | Off | 0.106737 | 4.231726 | 10.944731 | 10.944731 |
| Off | On | 0.101292 | 3.189528 | 4.353353 | 0.031828 |
| Off | Off | 0.101292 | 3.189528 | 4.353353 | 0.031828 |

The peak is in the third chunk, at zero-based logit position 1770 predicting token 1771. It is away from 32- and 256-position boundaries. With native prefill disabled the maximum occurs at logit position 1913 in that chunk, as in vanilla. Toggling grouped tiles left all recorded KLD values unchanged in both prefill modes. Disabling native prefill restored all 3,069 vanilla KLD values at logged precision. This isolates the difference to the native attention prefill path on this workload. It does not distinguish query quantization, reduction order or downstream amplification. The MMVQ fix does not remove this outlier.

---

## v0.1.4: Rebase onto `llama.cpp b13681` + Single-Loop MMVQ (`B3`) + Dual-Mode Native `Q8_0` FA

`v0.1.4` rebases PascalForge onto upstream [`llama.cpp b13681`](https://github.com/ggml-org/llama.cpp/commit/1d113fe07aaf9ab8cd2348b386df10c6df711374) and combines three upgrades on top of `v0.1.3`:
1. **`b13681` upstream compatibility & packed-SRAM `Q4_0` MMQ**: adapts our `sm_61` register-blocked `Q4_0` MMQ loop (`occupancy = 3` at `J=8/16/24`) to `b13681`'s packed `GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0`, adapts `mmvq.cu` `full_rows` to `b13681`'s variadic `group_t...`, and moves `unpack_scales_q3_K` `sm_61` helper into `quantize-unpack.cuh`.
2. **Single-loop MMVQ tail clamping (`B3`, default)**: replaces the duplicated K-loop accumulation (`accumulate(false/true)`) in `mul_mat_vec_q` and `mul_mat_vec_q_moe` with a single-loop `max_row = nrows_dst - uint32_t(row0) - 1` tail-lane clamp, keeping the compile-time `full_rows` fast path for aligned `Q4_0` (`rpb=8`/`4`/`moe8`).
3. **Optional high-precision native `Q8_0` FA prefill (`GGML_CUDA_SM61_FA_HIGH_PRECISION=1`)**: adds compile-time templated 2-term fixed-ratio residual DP4A `Q` quantization (`d_lo = d_hi / 254`, `2×8` D-split for `D=512`) while preserving the fast single-level INT8 path as the default (`unset` or `=0`). `M=1/2` exact-FP32-`Q` decode kernels are shared and untouched.

### Tested `b13681` Artifacts & Resource Summary (`sm_61`, CUDA 12.6, MSVC 19.44)

| Artifact / Input | SHA-256 |
|---|---|
| [Standalone `v0.1.4` (`b13681`) patch](../patches/pascalforge-b13681-v0.1.4.patch) | `d599cfb30bb18d53e9fef8176756171399b7b757b12452d0dd4954e324a66249` |
| Unified `v0.1.4` `GGML_BACKEND_DL` `ggml-cuda.dll` (tested & shipped in Release ZIP) | `297dfd63b558eff195b2d6c880a9678aa99bdc771508d27c77b796b86275f24d` |
| Official host package `llama-b13681-bin-win-cpu-x64.zip` | `786bab26212902096b83a302f2cc6b80e45ebde00129965084f0624902338d33` |
| `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (128-expert MoE) | `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891` |
| `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` (42-layer dense, pre-rebase `b13171` study) | `df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3` |

- Standalone `pascalforge-b13681-v0.1.4.patch` and all 4 zero-`v3`-dependency split patches (`01`–`04`) pass forward and reverse `git apply --check --whitespace=error` on clean `b13681` (`1d113fe07aaf9ab8cd2348b386df10c6df711374`), individually and stacked in sequence.
- The exact shipped unified `GGML_BACKEND_DL` DLL (`297dfd63…`, `110,028,800` B, exporting both `ggml_backend_init` and `ggml_backend_cuda_init`) ran **all** `b13681` regressions and official CPU-package model tests below.
- `cuobjdump --dump-resource-usage` (`61-real`, CUDA 12.6):
  - **20/20** `sm_61` native FA kernels (`D=256 (16×2)` default `127` regs / `18,048` B smem, HP `128` regs / `26,240` B; `D=512 (4×8)` default `216` regs / `35,968` B; `D=512 (2×8)` HP `209` regs / `34,944` B): **0 stack / 0 local spills**.
  - **33/33** `Q4_0` MMQ kernels (`mmq-instance-q4_0.cu.obj`): **0 stack / 0 local spills**.

### `b13681` Correctness, Runtime Switch & Official CPU Package Smoke (`CUDA0` / Dual P104-100)

All runs below executed directly on the shipped unified `b13681` DLL (`297dfd63…`):
- [tail.log](v0.1.4/tail.log): `tests/test-mmvq-tail.cpp` **80 / 80 PASS**
- [MUL_MAT.log.gz](v0.1.4/MUL_MAT.log.gz): `test-backend-ops -b CUDA0 -o MUL_MAT` **3,684 / 3,684 PASS**
- [MUL_MAT_ID.log.gz](v0.1.4/MUL_MAT_ID.log.gz): `test-backend-ops -b CUDA0 -o MUL_MAT_ID` **1,761 / 1,761 PASS**
- [MUL_MAT_FUSION.log.gz](v0.1.4/MUL_MAT_FUSION.log.gz): `test-backend-ops -b CUDA0 -o MUL_MAT_FUSION` **2,080 / 2,080 PASS**
- [FLASH_ATTN_EXT-hp0.log.gz](v0.1.4/FLASH_ATTN_EXT-hp0.log.gz): `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` (`HP=0`) **4,740 / 4,740 PASS**
- [FLASH_ATTN_EXT-hp1.log.gz](v0.1.4/FLASH_ATTN_EXT-hp1.log.gz): `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` (`HP=1`) **4,740 / 4,740 PASS**
- [all.log.gz](v0.1.4/all.log.gz): unfiltered `test-backend-ops -b CUDA0` **25,561 / 25,561 PASS** (0 failures)
- [fp64-probe.log](v0.1.4/fp64-probe.log): Synthetic single-op FP64 reference probe (`D=256` & `D=512`, normal & outlier `Q`): `unset` and `=0` are bit-identical (`normQ RMS = 3.839e-4 / 3.767e-4`, `outlierQ RMS = 1.994e-2 / 2.017e-2`, `nan=0`); `=1` cuts RMS by **252×–255×** (`normQ RMS = 1.508e-6 / 1.486e-6`, `outlierQ RMS = 7.827e-5 / 7.998e-5`, `nan=0`).
- [g26b-b13681-bench.log](v0.1.4/g26b-b13681-bench.log) & [g26b-b13681-kld.log](v0.1.4/g26b-b13681-kld.log): Dropped directly into official `llama-b13681-bin-win-cpu-x64.zip` (`--list-devices` recognized both P104-100 GPUs):
  - `llama-bench` (`-ts 51/49 -fa 1 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256 -r 2`):
    - **`HP=0` (default)**: `d=0` `pp512 1,115.49` / `pp2048 1,349.21` / `tg128 61.34 t/s`; `d=16384` `pp512 618.16` / `pp2048 825.98` / `tg128 52.09 t/s`
    - **`HP=1` (E3 2B residual)**: `d=0` `pp512 1,095.22` / `pp2048 1,319.93` / `tg128 61.30 t/s`; `d=16384` `pp512 562.27` / `pp2048 741.41` / `tg128 52.10 t/s`
  - 3-chunk KLD (`-c 2048 --chunks 3 -b 256 -ub 256` vs `-fa off F16 KV`): `HP=0` Mean KLD `0.106737`, Max `10.944731`, 99.9% `4.231726`; `HP=1` Mean KLD `0.110275`, Max `8.594252`, 99.9% `3.821767` (matching `b13171` to 6 decimal digits).
- [prod-smoke.log](v0.1.4/prod-smoke.log): Isolated production-profile `llama-server` smoke test inside official `llama-b13681-bin-win-cpu-x64.zip` (`65536` unified KV, `3` slots, `Q8_0` KV, FA on, `mmproj` CPU-offloaded): both `HP=0` (`1.783 s` wall) and `HP=1` (`1.454 s` wall) passed `3/3` simultaneous HTTP 200 requests with identical VRAM footprint (`7,837 / 7,458 MiB`).

### Pre-Rebase `b13171` Mechanism & Model Ablations (Aligned `B3`, Dense E4B, 11-Chunk MoE)

The deeper ablation tables below were measured on the pre-rebase `b13171` `v0.1.4` DLL (`5c002480…`, identical `B3` + E3 algorithms) and are preserved here as mechanism evidence (extended multi-quant tail check [upstream.log](v0.1.4/upstream.log): 116/116 PASS).

Interleaved A-B-A-B [aligned-ab.log](v0.1.4/aligned-ab.log) (`tests/bench-mmvq.cpp`, `v0.1.3` vs `B3`, 2 rounds each):

| Operation | `v0.1.3` avg (µs) | `v0.1.4` (`B3`) avg (µs) | Delta |
|---|---:|---:|---:|
| `MUL_MAT K=2816 rows=65536 n=1` | 420.43 | 420.32 | −0.03% |
| `MUL_MAT_ID K=2816 rows=1408 n=1` | 81.50 | 81.70 | +0.24% |
| `MUL_MAT_ID K=704 rows=2816 n=1` | 49.57 | 49.44 | −0.28% |
| `MUL_MAT K=2816 rows=65536 n=2` | 485.38 | 485.47 | +0.02% |
| `MUL_MAT_ID K=2816 rows=1408 n=2` | 155.65 | 155.73 | +0.05% |
| `MUL_MAT_ID K=704 rows=2816 n=2` | 89.49 | 89.46 | −0.03% |

### Dense Model Verification: Gemma 4 E4B QAT UD-Q4_K_XL (Single P104-100)

`gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf` is a 42-layer dense model (`n_head=8, n_head_kv=2`, `GQA=4`): all **35 sliding layers (`D=256`, `GQA % 2 == 0`)** hit our native `sm_61` `Q8_0` FA kernel directly, while the 7 global layers (`D=512`, `GQA % 8 != 0`) fall back to upstream `fattn-tile`. Note that the `R_vanilla_fa` control disables native `sm_61` FA while sharing the same PascalForge MMVQ/MMQ base objects.

Full 11-chunk paired KLD (`eval_long.txt`, `-c 2048 -b 256 -ub 256`, `n=11,253` positions; [e4b-kld-summary.log](v0.1.4/e4b-kld-summary.log)):

| Reference baseline / Config (`Q8_0` KV unless noted) | Mean KLD ± SE ↓ | Median ↓ | P99 ↓ | P99.9 ↓ | Max ↓ | PPL(Q) ↓ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **vs `-fa off F16 KV` (`PPL(b)=6.1771`)** | | | | | | | |
| `R_f16_fa_on` (`F16 KV, FA on`) | 0.000902 ± 0.000090 | 0.000109 | 0.00711 | 0.04748 | 0.7701 | 6.2453 | 99.094% |
| `R_vanilla_fa` (upstream tile) | 0.000874 ± 0.000086 | 0.000117 | 0.00763 | 0.04161 | 0.9223 | 6.2437 | 99.147% |
| `v0.1.4` `HP=0` (default INT8) | 0.000881 ± 0.000072 | 0.000120 | 0.00793 | 0.03855 | 0.7287 | 6.2450 | 99.102% |
| `v0.1.4` `HP=1` (E3 2B residual) | 0.000915 ± 0.000087 | 0.000114 | 0.00782 | 0.04442 | 0.8891 | 6.2507 | 99.067% |
| **vs `-fa on F16 KV` (`PPL(b)=6.1732`, isolates `Q8_0` FA)** | | | | | | | |
| `R_vanilla_fa` (upstream tile) | 0.000886 ± 0.000059 | 0.000116 | 0.00762 | 0.04454 | 0.4918 | 6.2437 | 99.076% |
| `v0.1.4` `HP=0` (default INT8) | 0.000994 ± 0.000075 | 0.000122 | 0.00871 | 0.04063 | 0.4498 | 6.2450 | 98.943% |
| `v0.1.4` `HP=1` (E3 2B residual) | **0.000891 ± 0.000052** | **0.000116** | **0.00768** | **0.03941** | **0.3060** | 6.2507 | **99.111%** |

Against `-fa off F16 KV`, all four runs sit at the `~0.0009` FA-off vs FA-on floor (~110× lower than MoE 26B). Against `-fa on F16 KV` (isolating `Q8_0` attention fidelity), default `HP=0` adds a small `+0.000109 ± 0.000046` (`t=+2.38`, 3/11 chunk wins vs `R`) penalty from single-level INT8 `Q` quantization, and **`HP=1` brings measured KLD close to upstream `fattn-tile`** (`HP1 − R = +0.000005 ± 0.000042, t=+0.13`, 6/11 chunk wins vs `R`; `HP1 − HP0 = −0.000103`, winning 9/11 chunks, lowering Max KLD from `0.450` to `0.306`, and lifting Top-1 from `98.943%` to `99.111%`).

Single-GPU `llama-bench` (`-sm none -mg 0 -fa 1 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256`; [e4b-bench.log](v0.1.4/e4b-bench.log)):

| Depth | Workload | `R_vanilla_fa` (t/s) | `v0.1.4 HP=0` (t/s) | `v0.1.4 HP=1` (t/s) | `HP=1 vs HP=0` | `HP=1 vs R` |
|---|---|---:|---:|---:|---:|---:|
| `d=0` | `pp512` / `pp2048` / `tg128` | 1574.7 / 1464.6 / 49.48 | 1631.0 / 1506.1 / 49.59 | 1622.2 / 1501.0 / 49.60 | −0.54% / −0.34% / +0.02% | +3.0% / +2.5% / +0.2% |
| `d=4096` | `pp2048` / `tg128` | 1108.9 / 45.13 | 1139.6 / 45.21 | 1129.0 / 45.20 | −0.93% / −0.02% | +1.8% / +0.2% |
| `d=8192` | `pp2048` / `tg128` | 900.4 / 42.05 | 922.5 / 42.11 | 907.8 / 42.13 | −1.59% / +0.05% | +0.8% / +0.2% |
| `d=16384` | `pp2048` / `tg128` | 651.3 / 36.99 | 663.8 / 37.03 | 658.0 / 37.03 | −0.87% / 0.00% | +1.0% / +0.1% |

### MoE Verification: Gemma 4 26B A4B QAT UD-Q4_K_XL (Dual P104-100)

Full 11-chunk paired KLD (`eval_long.txt`, `-c 2048 -b 256 -ub 256`, `11,253` positions, separating 8 unseen held-out chunks `3..10`; determinism check `max|ΔKLD| = 0.000e+00`, `0/11,253` top-1 diff; unified `v0.1.4` DLL `5c002480…` verified per-position via `PF_KLD_CSV` across all 3,069 positions of chunks `0..2`: `max|ΔKLD| = 0.000000e+00`, `max|ΔNLL| = 0.000000e+00`, `0` top-1 diffs against standalone `A_base` for `HP=0` and standalone `E3` for `HP=1`):

| Scope / Config | Mean KLD ± SE ↓ | Median ↓ | P99 ↓ | P99.9 ↓ | Max ↓ | PPL(Q) ↓ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All 11 chunks (`n=11,253, PPL(b)=53.2268`)** | | | | | | | |
| `R_f16_fa_on` (`F16 KV, FA on`) | 0.086515 ± 0.002353 | 0.018227 | 1.1244 | 2.8256 | 7.6576 | 55.3593 | 88.945% |
| `R_vanilla_fa` (upstream tile) | 0.095649 ± 0.002593 | 0.020225 | 1.2662 | 3.3753 | 8.7647 (c3) | 55.0169 | 88.234% |
| `v0.1.4 HP=0` (default INT8) | 0.097441 ± 0.002686 | 0.021039 | 1.3224 | 3.2088 | 10.9447 (c2) | 55.5073 | 88.625% |
| `v0.1.4 HP=1` (E3 2B residual) | 0.099221 ± 0.002639 | 0.021066 | 1.3536 | 3.2388 | 8.5943 (c2) | 55.6516 | 88.679% |
| **Held-out 8 chunks (`c3..c10, n=8,184, PPL(b)=51.5720`)** | | | | | | | |
| `R_vanilla_fa` (upstream tile) | 0.093534 ± 0.003029 | 0.019667 | 1.2359 | 3.3880 | 8.7647 | 53.5920 | 88.306% |
| `v0.1.4 HP=0` (default INT8) | 0.093955 ± 0.002833 | 0.020509 | 1.3203 | 3.0760 | 4.2436 | 54.0284 | 88.746% |
| `v0.1.4 HP=1` (E3 2B residual) | 0.095075 ± 0.002841 | 0.020190 | 1.2907 | 2.9005 | 4.6973 | 53.6194 | 89.040% |

- On held-out chunks `3..10`, `R`, `HP=0`, and `HP=1` show no statistically significant difference in Mean KLD (`HP1 − HP0 = +0.001120 ± 0.002377, t=+0.47`; `HP1 − R = +0.001542 ± 0.002683, t=+0.57`). Both `R_vanilla_fa` (`Max=8.76` on c3) and `R_f16_fa_on` (`Max=7.66` on c1) exhibit similar single-position MoE spikes.
- **MoE routing attribution (chunk 2, with `cb_eval` caveat)**: `HP=1` halved Layer-0 top-8 expert flips (`32 → 17`), but because 8th–9th router margins drop as low as `3.97e-6` (probability), flips avalanche across 30 layers to `~34.7%` in both modes. Attaching `cb_eval` unfuses `topk-moe` (shifting `R`'s chunk-2 Mean KLD from `0.1415` to `0.1538`), so the causal fixed-expert replay is paired against `R_dump` under that unfused-MoE path (`R_lock_self` verified `0.000000e+00` self-consistency across all 3,069 positions): locking reference expert IDs cut chunk-2 `Mean|KLD − KLD(R_dump)|` by `63.1%` (`HP=0`) and `52.1%` (`HP=1`) (`64–76%` on P90/P99), while residual non-routing spikes remain (e.g., `pos=1122` under `lock_id_w`).

Dual-GPU `llama-bench` (`-ts 51/49 -fa 1 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256`; [g26b-bench.log](v0.1.4/g26b-bench.log)):

| Depth | Workload | `R_vanilla_fa` (t/s) | `HP=0` (t/s) | `HP=1` (t/s) | `HP=1 vs HP=0` | `HP=1 vs R` |
|---|---|---:|---:|---:|---:|---:|
| `d=0` | `pp512` / `pp2048` / `tg128` | 1018.0 / 1170.1 / 60.08 | 1068.8 / 1295.6 / 60.75 | 1055.3 / 1270.9 / 60.77 | −1.27% / −1.91% / +0.03% | +3.7% / +8.6% / +1.1% |
| `d=4096` | `pp512` / `pp2048` | 690.7 / 905.9 | 862.6 / 1123.0 | 828.2 / 1074.3 | −3.99% / −4.34% | +19.9% / +18.6% |
| `d=8192` | `pp512` / `pp2048` | 555.4 / 726.1 | 761.2 / 1010.4 | 715.8 / 951.1 | −5.97% / −5.87% | +28.9% / +31.0% |
| `d=16384` | `pp512` / `pp2048` / `tg128` | 392.8 / 504.8 / 41.23 | 605.0 / 809.8 / 51.67 | 550.7 / 729.1 / 51.67 | **−8.98% / −9.97% / 0.00%** | **+40.2% / +44.4% / +25.3%** |
| `d=32768` | `pp512` / `pp2048` / `tg128` | — | 424.9 / 560.1 / 46.41 | 375.3 / 489.4 / 46.44 | **−11.69% / −12.61% / +0.06%** | — |

*(Table `d=0` and `d=16384` values come directly from the unified `v0.1.4` DLL `5c002480…`; `d=4096`, `d=8192`, and `d=32768` come from the identical standalone `A_base`/`E3` builds in the same log.)*
