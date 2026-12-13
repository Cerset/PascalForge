# v0.1.3 validation

These measurements cover two P104-100 cards, CUDA 12.6.77, driver 582.99, MSVC 19.44 and a Release build for `61-real`. The [build instructions](../README.md#quick-start) use upstream `b13171` (`88405c1afe4557e6e90e078650d94d61a3a568aa`). The v0.1.3 build (labeled `candidate` in raw logs) and vanilla build shared the same compiler options, including `LLAMA_BUILD_TESTS=ON`, `GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_NO_VMM=ON`, `GGML_CUDA_GRAPHS=ON` and `GGML_CUDA_FA=ON`.

| Input | SHA-256 |
|---|---|
| [Standalone patch](../patches/pascalforge-b13171-v0.1.3.patch) | `0bb6f44a2d38dba13c009457420c101b619fa98df66f2afdbdff5ceba420fce1` |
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
