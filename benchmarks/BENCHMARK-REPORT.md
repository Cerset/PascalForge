# Historical benchmarks on two NVIDIA P104-100 GPUs

The `v5` rows in sections 1–5 describe the internal build used to benchmark Gemma 4 26B. Section 6 covers the public v0.1.1 patch, also packaged as v0.1.2. See [v0.1.3 validation](RELIABILITY.md) for the MMVQ fix, backend tests, Qwen regression and controlled ablations.

The main server and offline throughput measurements were collected on identical hardware, driver, CUDA toolkit, compiler flags, power limit, and model configuration using **strict palindrome interleaving** to reduce thermal drift and run-order bias.

## 1. Testbed & Methodology

- **Hardware**: Dual NVIDIA P104-100 (Pascal `sm_61`, 8,192 MiB GDDR5X × 2, 15 SMs, 2 MiB L2, 5,005 MHz memory clock / `P0`, PCIe Gen1 ×4, 180 W power limit per GPU, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
- **Software**: `llama.cpp b13171` (`88405c1afe4557e6e90e078650d94d61a3a568aa`), CUDA 12.6, NVIDIA Driver 582.99, MSVC Release build (`CMAKE_CUDA_ARCHITECTURES=61-real`, `GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_NO_VMM=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`).
- **Model**: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (100% `Q4_0` linear weights & 262,144-vocab `lm_head`; 25 SWA layers with `D=256`, 5 Global layers with `D=512`) + `mmproj-F16.gguf` (CPU offloaded).
- **Server parameters**: `--ctx-size 32768 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on -ts 51,49 --batch-size 1024 --ubatch-size 256 --backend-sampling --cache-ram 0 --no-mmproj-offload`.
- The eight runs followed vanilla, v3, v4, v5, v5, v4, v3, vanilla. The [version map](../CHANGELOG.md) distinguishes the internal v4 and v5 builds from public releases. Several changes landed together. This comparison alone cannot measure the effect of CUDA Graphs.
- [Probe records](probe_palindrome.csv), [server log](server_palindrome.log), [operator log](op_bench.log) and [KLD excerpts](kld_quality.log). The KLD file combines selected output lines. It contains no separate v4 run.

---

## 2. `llama-server` End-to-End Palindrome Results

Two rounds per build × 5 synthetic requests per length (`seed=62`, `cache_prompt=false`, `max_tokens=32`). Numbers are the mean of round-1 and round-2 medians (`10/10` identical response SHA-256 across rounds for every build, and `10/10` bit-identical between `v4` and `v5`):

| Workload / Metric | Vanilla `b13171` | `v3` | **Internal `v5`** | **`v5` vs Vanilla** | **`v5` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| **1,164 tok prompt (`n=95`) — `prompt_ms`** | 1,999.9 ms | 1,986.1 ms | **1,457.5 ms** | **-27.1%** (-542 ms) | **-26.6%** (-529 ms) |
| **1,164 tok prompt (`n=95`) — Decode speed** | 38.93 t/s | 43.78 t/s | **60.00 t/s** | **+54.1%** | **+37.0%** |
| **1,164 tok prompt (`n=95`) — Wall time** | 2.798 s | 2.696 s | **1.977 s** | **-29.4%** | **-26.7%** |
| **4,039 tok prompt (`n=320`) — `prompt_ms`** | 5,848.5 ms | 5,817.0 ms | **3,643.1 ms** | **-37.7%** (-2.21 s) | **-37.4%** (-2.17 s) |
| **4,039 tok prompt (`n=320`) — Decode speed** | 35.89 t/s | 39.88 t/s | **57.78 t/s** | **+61.0%** | **+44.9%** |
| **4,039 tok prompt (`n=320`) — Wall time** | 6.715 s | 6.598 s | **4.183 s** | **-37.7%** (-2.53 s) | **-36.6%** (-2.42 s) |

### Extended Real-World Server Scenarios (Round-1 Head-to-Head)

| Scenario | Vanilla `b13171` | `v3` | **Internal `v5`** | **`v5` vs Vanilla** | **`v5` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| SSE TTFT · 444 tok (decode) | 1,238.7 ms (37.0 t/s) | 1,224.4 ms (41.6 t/s) | **767.5 ms (60.6 t/s)** | **-38.0% / +64.0% tok/s** | **-37.3% / +45.7% tok/s** |
| SSE TTFT · 1,843 tok (decode) | 2,501.4 ms (38.8 t/s) | 2,489.8 ms (43.3 t/s) | **1,975.1 ms (59.2 t/s)** | **-21.0% / +52.7% tok/s** | **-20.7% / +36.7% tok/s** |
| SSE TTFT · 5,869 tok (decode) | 7,589.3 ms (36.0 t/s) | 7,561.5 ms (40.0 t/s) | **5,061.7 ms (57.6 t/s)** | **-33.3% / +60.1% tok/s** | **-33.1% / +44.0% tok/s** |
| Prefix cache · cold 1,548 tok / hit +26 tok | 3,259 / 517 ms | 3,230 / 505 ms | **2,046 / 461 ms** | **-37.2% / -10.9%** | **-36.7% / -8.7%** |
| 2-slot concurrency (2 × 1,843 tok parallel) | 6,445.8 ms | 6,414.2 ms | **4,774.7 ms** | **-25.9%** | **-25.6%** |
| Synthetic vision (32×32 PNG, CPU mmproj) | 3,867 ms (pass) | 3,852 ms (pass) | **3,672 ms (pass)** | Pass | Pass |
| Tool calling (`get_weather`) | 596 ms (pass) | 624 ms (pass) | **539 ms (pass)** | Pass | Pass |
| Min free VRAM across all tests (GPU0 / GPU1) | 373 / 830 MiB | 371 / 828 MiB | **454 / 912 MiB** | **+81 / +82 MiB free** | **+83 / +84 MiB free** |
| Peak GPU temperature (GPU0 / GPU1) | 53 / 56 °C | 52 / 56 °C | **53 / 56 °C** | Same peak | Same peak |

---

## 3. Offline `probe.exe` Palindrome Results (Pure Model Inference)

Two-round palindrome means. Every build achieved **42/42 `maxerr=0.0, KL=0.0`** self-determinism across rounds, and `v4` vs `v5` achieved **42/42 `maxerr=0.0, KL=0.0`** full-vocabulary FP32 logit identity (262,144 logits × 42 checkpoints):

| Context | Metric | Vanilla `b13171` | `v3` | **Internal `v5`** | **`v5` vs Vanilla** | **`v5` vs `v3`** |
|---|---|---:|---:|---:|---:|---:|
| **256** | Prefill (t/s) | 747.90 | 746.95 | **845.67** | **+13.1%** | **+13.2%** |
| **256** | Decode (t/s) | 44.63 | 46.67 | **59.90** | **+34.2%** | **+28.3%** |
| **2,048** | Prefill (t/s) | 976.39 | 972.57 | **1,195.61** | **+22.5%** | **+22.9%** |
| **2,048** | Decode (t/s) | 37.73 | 42.26 | **57.01** | **+51.1%** | **+34.9%** |
| **6,144** | Prefill (t/s) | 802.12 | 802.92 | **1,096.77** | **+36.7%** | **+36.6%** |
| **6,144** | Decode (t/s) | 35.54 | 39.54 | **55.31** | **+55.6%** | **+39.9%** |
| — | Peak VRAM GPU0 / GPU1 | 7,747 / 7,394 MiB | 7,747 / 7,394 MiB | **7,657 / 7,398 MiB** | −90 / +4 MiB | −90 / +4 MiB |

Offline peak usage fell by 90 MiB on GPU0 and rose by 4 MiB on GPU1. The server table records a different metric, minimum available memory. Neither table compares Q8_0 and F16 KV throughput.

Additional stress validation on `v5` follows.
- **Dual-sequence probe (`twin.cpp`)**: Two 1,671-token sequences + 32 forced decode steps (both orders), 132 full-vocab logit dumps bit-identical between `v4` and `v5`.
- **2-slot & near-32K stability**: 12 alternating 2-slot rounds (24 requests) stabilized at `390 / 846 MiB` free VRAM; `31,318`-token near-limit prompt + follow-up short prompt + streaming cancellation slot release all passed.

---

## 4. Quality Audit (`llama-perplexity` KLD / PPL vs F16 KV Reference)

The 73,322-byte synthetic and public evaluation text (`eval_long.txt`) has SHA-256 `808228199fb37cd388f9b6f9678fb1b38e5ce2acbea1a720b69a2c97e657f124`. It is not distributed here. The same quantized Gemma weights were used throughout. Each row compares a Q8_0 KV run against a batch-matched vanilla run with F16 KV and FlashAttention off.

| Batch | Positions | Vanilla mean KLD | `v3` mean KLD | `v5` mean KLD |
|---|---:|---:|---:|---:|
| M=1 | 1,023 | 0.063330 ± 0.006122 | 0.046662 ± 0.004816 | 0.046949 ± 0.005116 |
| M=2 | 1,023 | 0.042943 ± 0.003550 | 0.051350 ± 0.004621 | 0.051286 ± 0.004580 |
| M=256 | 3,069 | 0.101292 ± 0.005014 | 0.101292 ± 0.005014 | 0.106737 ± 0.006317 |

| Batch | Metric | Vanilla | `v3` | `v5` |
|---|---|---:|---:|---:|
| M=1 | Mean PPL | 235.47 | 229.47 | 237.32 |
| M=1 | Median / 95% / 99% KLD | 0.0178 / 0.232 / 0.775 | 0.0131 / 0.173 / 0.535 | 0.0120 / 0.170 / 0.523 |
| M=1 | Same top-1 | 89.54% | 91.50% | 90.42% |
| M=2 | Mean PPL | 226.81 | 229.53 | 225.63 |
| M=2 | Same top-1 | 90.52% | 90.71% | 90.91% |
| M=256 | Mean PPL | 59.00 | 59.00 | 59.65 |
| M=256 | Same top-1 | 88.04% | 88.04% | 88.30% |
| M=256 | 99% / 99.9% / maximum KLD | 1.333 / 3.190 / 4.353 | 1.333 / 3.190 / 4.353 | 1.320 / 4.232 / 10.945 |

Mean KLD fell at M=1 and rose at M=2 and M=256. The maximum at M=256 comes from one position. The tool's reported uncertainties describe the scored positions. They do not capture variation across corpora or establish how often such outliers occur in use. See the [ablation](RELIABILITY.md) for what changes at the peak.

The original commands below use Bash notation. Set `MODEL` and `CORPUS` to the Gemma GGUF and text file. Point `VANILLA`, `V3` and `V5` to the corresponding binaries in separate directories with their own libraries.

```bash
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for m in 1 2 256
do
    chunks=1
    if [ "$m" = 256 ]
    then
        chunks=3
    fi
    args=(-m "$MODEL" -f "$CORPUS" -ngl 999 -ts 51,49 -t 12 -c 2048 -b "$m" -ub "$m" --chunks "$chunks" --kl-divergence-base "base-$m.kld")
    "$VANILLA" "${args[@]}" -fa off -ctk f16 -ctv f16
    for exe in "$VANILLA" "$V3" "$V5"
    do
        "$exe" "${args[@]}" -fa on -ctk q8_0 -ctv q8_0 --kl-divergence
    done
done
```

The [b13171 implementation](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/perplexity/perplexity.cpp) computes `Final estimate` from the original target logits. It clips saved logits at the row maximum minus 16 and quantizes them to 16 bits. The comparison reconstructs `Mean PPL(base)` from those saved values and includes reference log probabilities above −16 in the KLD sum. The two PPL estimates can differ, especially for unlikely targets. At M=256 they were 59.7561 and 57.9040. The excerpts alone cannot quantify each source of error.

## 5. Single-Operator Microbenchmarks & Pure-FP32 Accuracy (`op_bench --verify`, GPU1)

| Operator (Gemma 4 real shapes) | Vanilla `b13171` | `v3` | **Internal `v5`** | **`v5` vs Vanilla** | **`v5` vs `v3`** | `v5` FP32 `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|
| `dense_q_2816x4096_m256` | 0.576 ms | 0.573 ms | **0.494 ms** | **-14.2%** | **-13.8%** | `0.000729` (same as vanilla) |
| `moe_gu_2816x1408_m256` (128E top-8) | 3.751 ms | 3.723 ms | **3.055 ms** | **-18.6%** | **-17.9%** | `0.000486` (same as vanilla) |
| `fa_swa_D256_nkv2304_m256` | 5.067 ms | 4.896 ms | **1.489 ms** | **3.40×** | **3.29×** | `0.000692` |
| `fa_glb_D512_nkv6144_m256` | 34.253 ms | 34.812 ms | **15.929 ms** | **2.15×** | **2.19×** | — |
| `fa_swa_D256_nkv2304_m1` | 0.205 ms | 0.096 ms | **0.048 ms** | **4.27×** | **2.00×** | **`0.000000`** (vanilla `0.000600`) |
| `fa_swa_D256_nkv2304_m2` | 0.300 ms | 0.096 ms | **0.077 ms** | **3.90×** | **1.25×** | **`0.000001`** (vanilla `0.000706`) |
| `fa_glb_D512_nkv6144_m1` | 0.498 ms | 0.499 ms | **0.193 ms** | **2.58×** | **2.59×** | — |
| `fa_glb_D512_nkv6144_m2` | 0.592 ms | 0.592 ms | **0.268 ms** | **2.21×** | **2.21×** | **`0.000002`** (vanilla `0.000211`) |
| `mmvq_lmh_2816x65536_m1` | 0.485 ms | 0.485 ms | **0.421 ms** | **-13.2%** | **-13.2%** | — |
| `mmvq_moe_gu / dn m1` | 0.096 / 0.064 ms | 0.096 / 0.064 ms | **0.082 / 0.050 ms** | **-14.6% / -21.9%** | **-14.6% / -21.9%** | — |

A dash means the log has no FP32 check for that exact shape. At `D=512`, the checks for M=256 and M=1 used 2,048 KV entries. The measured `v5` relative L2 errors were 0.000374 and 0.000000 (rounded), respectively. The 6,144-entry rows above report timings for the larger workload.

## 6. `v0.1.1` Release Validation

We applied the v0.1.1 standalone patch (also distributed in [v0.1.2](https://github.com/Cerset/PascalForge/releases/tag/v0.1.2)) to clean `b13171` (resulting Git tree `a66254846710aed1b1fdc6bfa45afc085434c52a`) and verified the CUDA source files against the build inputs. We built and linked `ggml-cuda.dll` for `61-real` with CUDA 12.6 and MSVC. The following checks ran on P104-100 hardware:

| Check | Result |
|---|---|
| Offset views, default dispatch | 16/16 passed |
| Offset views, diagnostic build forcing fallback | 16/16 passed |
| Repeated graph execution with changing query and mask values | 8 cases per dispatch path × 8 evaluations, all 128 passed |
| Single-operator accuracy on GPU 1 | All 10 verification records matched the benchmarked `v0.1.1` build at logged precision, with zero NaNs |
| Dual-GPU Gemma 4 26B probe | 42/42 snapshots matched the benchmarked `v0.1.1` build byte for byte |

The synthetic attention checks used Q8_0 K/V, 512 KV entries, head dimensions 256 and 512, and query lengths from 1 to 1,024. They exercised Q offsets of 0, 4, 8 and 16 bytes, mask offsets of 0, 2 and 4 bytes, and combinations of these offsets. The repeated tests also covered misaligned output and odd mask width. The absolute error limit was 0.003. The fallback control disabled only the dedicated native Q8_0 dispatch in a separate diagnostic build.

The model probe used synthetic prompts of 256, 2,048 and 6,144 tokens with 14 snapshots per prompt. Each snapshot contains 262,144 FP32 logits. Both output files had SHA-256 `892b5c5953898081306760913b61c181aaab1925a7c4aa86804a51b4b40d4389`. This checks fixed inputs and forced decoding. It does not guarantee identical sampled conversations.

For the Q4_0 MMQ compilation unit, CUDA 12.6 reported zero spilling instances on `sm_61`. On `sm_62`, PascalForge `v0.1.1` and unmodified upstream each had four spilling instances at J=64. The two additional J=24 spills seen during development were eliminated. We compiled the attention dispatcher, MMQ dispatcher and Q4_0 MMQ instance for both `60;61;75;86` and `60;75`. Other GPU architectures have no runtime results here.
