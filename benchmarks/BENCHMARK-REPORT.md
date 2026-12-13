# Benchmark Report: Dual NVIDIA P104-100 (`sm_61`) — Vanilla `b13171` vs `v3` vs PascalForge `v0.1.1`

> **Package note** — v0.1.2 ships the same CUDA patches as v0.1.1 under updated filenames. The measurements and GPU validation below were performed for v0.1.1.

The main server and offline throughput measurements were collected on identical hardware, driver, CUDA toolkit, compiler flags, power limit, and model configuration using **strict palindrome interleaving** to reduce thermal drift and run-order bias.

## 1. Testbed & Methodology

- **Hardware**: Dual NVIDIA P104-100 (Pascal `sm_61`, 8,192 MiB GDDR5X × 2, 15 SMs, 2 MiB L2, 5,005 MHz memory clock / `P0`, PCIe Gen1 ×4, 180 W power limit per GPU, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
- **Software**: `llama.cpp b13171` (`88405c1afe4557e6e90e078650d94d61a3a568aa`), CUDA 12.6, NVIDIA Driver 582.99, MSVC Release build (`CMAKE_CUDA_ARCHITECTURES=61-real`, `GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_NO_VMM=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`).
- **Model**: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (100% `Q4_0` linear weights & 262,144-vocab `lm_head`; 25 SWA layers with `D=256`, 5 Global layers with `D=512`) + `mmproj-F16.gguf` (CPU offloaded).
- **Server parameters**: `--ctx-size 32768 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on -ts 51,49 --batch-size 1024 --ubatch-size 256 --backend-sampling --cache-ram 0 --no-mmproj-offload`.
- **Versioning & Raw Logs**: The tables below compare upstream **Vanilla `b13171`**, Kenneth Perry's **`v3`**, and **PascalForge `v0.1.1`**. The unmodified raw benchmark logs retain the original 8-round palindrome labels (`v4` = PascalForge `v0.1.0`, `v5` = PascalForge `v0.1.1`). The v0.1.1 release patch ([`pascalforge-b13171-v0.1.2.patch`](../patches/pascalforge-b13171-v0.1.2.patch)) adds offset-view alignment handling, multi-architecture guards, and `sm_62` launch-bound scoping on top of the benchmarked `v0.1.1` build; Section 6 reports its standalone verification.
- **Raw logs**: [probe_palindrome.csv](probe_palindrome.csv) · [server_palindrome.log](server_palindrome.log) · [op_bench.log](op_bench.log) · [kld_quality.log](kld_quality.log).

---

## 2. `llama-server` End-to-End Palindrome Results

Two rounds per build × 5 synthetic requests per length (`seed=62`, `cache_prompt=false`, `max_tokens=32`). Numbers are the mean of round-1 and round-2 medians (`10/10` identical response SHA-256 across rounds for every build, and `10/10` bit-identical between `v0.1.0` and `v0.1.1`):

| Workload / Metric | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | **`v0.1.1` vs Vanilla** | **`v0.1.1` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| **1,164 tok prompt (`n=95`) — `prompt_ms`** | 1,999.9 ms | 1,986.1 ms | **1,457.5 ms** | **-27.1%** (-542 ms) | **-26.6%** (-529 ms) |
| **1,164 tok prompt (`n=95`) — Decode speed** | 38.93 t/s | 43.78 t/s | **60.00 t/s** | **+54.1%** | **+37.0%** |
| **1,164 tok prompt (`n=95`) — Wall time** | 2.798 s | 2.696 s | **1.977 s** | **-29.4%** | **-26.7%** |
| **4,039 tok prompt (`n=320`) — `prompt_ms`** | 5,848.5 ms | 5,817.0 ms | **3,643.1 ms** | **-37.7%** (-2.21 s) | **-37.4%** (-2.17 s) |
| **4,039 tok prompt (`n=320`) — Decode speed** | 35.89 t/s | 39.88 t/s | **57.78 t/s** | **+61.0%** | **+44.9%** |
| **4,039 tok prompt (`n=320`) — Wall time** | 6.715 s | 6.598 s | **4.183 s** | **-37.7%** (-2.53 s) | **-36.6%** (-2.42 s) |

### Extended Real-World Server Scenarios (Round-1 Head-to-Head)

| Scenario | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | **`v0.1.1` vs Vanilla** | **`v0.1.1` vs `v3`** |
|---|---:|---:|---:|---:|---:|
| SSE TTFT · 444 tok (decode) | 1,238.7 ms (37.0 t/s) | 1,224.4 ms (41.6 t/s) | **767.5 ms (60.6 t/s)** | **-38.0% / +64.0% tok/s** | **-37.3% / +45.7% tok/s** |
| SSE TTFT · 1,843 tok (decode) | 2,501.4 ms (38.8 t/s) | 2,489.8 ms (43.3 t/s) | **1,975.1 ms (59.2 t/s)** | **-21.0% / +52.7% tok/s** | **-20.7% / +36.7% tok/s** |
| SSE TTFT · 5,869 tok (decode) | 7,589.3 ms (36.0 t/s) | 7,561.5 ms (40.0 t/s) | **5,061.7 ms (57.6 t/s)** | **-33.3% / +60.1% tok/s** | **-33.1% / +44.0% tok/s** |
| Prefix cache · cold 1,548 tok / hit +26 tok | 3,259 / 517 ms | 3,230 / 505 ms | **2,046 / 461 ms** | **-37.2% / -10.9%** | **-36.7% / -8.7%** |
| 2-slot concurrency (2 × 1,843 tok parallel) | 6,445.8 ms | 6,414.2 ms | **4,774.7 ms** | **-25.9%** | **-25.6%** |
| Synthetic vision (32×32 PNG, CPU mmproj) | 3,867 ms (pass) | 3,852 ms (pass) | **3,672 ms (pass)** | Pass | Pass |
| Tool calling (`get_weather`) | 596 ms (pass) | 624 ms (pass) | **539 ms (pass)** | Pass | Pass |
| Min free VRAM across all tests (GPU0 / GPU1) | 373 / 830 MiB | 371 / 828 MiB | **454 / 912 MiB** | **+81 / +82 MiB free** | **+83 / +84 MiB free** |
| Peak GPU temperature (GPU0 / GPU1) | 53 / 56 °C | 52 / 56 °C | **53 / 56 °C** | No thermal penalty | No thermal penalty |

---

## 3. Offline `probe.exe` Palindrome Results (Pure Model Inference)

Two-round palindrome means. Every build achieved **42/42 `maxerr=0.0, KL=0.0`** self-determinism across rounds, and `v0.1.0` vs `v0.1.1` achieved **42/42 `maxerr=0.0, KL=0.0`** full-vocabulary FP32 logit identity (262,144 logits × 42 checkpoints):

| Context | Metric | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | **`v0.1.1` vs Vanilla** | **`v0.1.1` vs `v3`** |
|---|---|---:|---:|---:|---:|---:|
| **256** | Prefill (t/s) | 747.90 | 746.95 | **845.67** | **+13.1%** | **+13.2%** |
| **256** | Decode (t/s) | 44.63 | 46.67 | **59.90** | **+34.2%** | **+28.3%** |
| **2,048** | Prefill (t/s) | 976.39 | 972.57 | **1,195.61** | **+22.5%** | **+22.9%** |
| **2,048** | Decode (t/s) | 37.73 | 42.26 | **57.01** | **+51.1%** | **+34.9%** |
| **6,144** | Prefill (t/s) | 802.12 | 802.92 | **1,096.77** | **+36.7%** | **+36.6%** |
| **6,144** | Decode (t/s) | 35.54 | 39.54 | **55.31** | **+55.6%** | **+39.9%** |
| — | Peak VRAM GPU0 / GPU1 | 7,747 / 7,394 MiB | 7,747 / 7,394 MiB | **7,657 / 7,398 MiB** | **-90 MiB** | **-90 MiB** |

Additional stress validation on `v0.1.1`:
- **Dual-sequence probe (`twin.cpp`)**: Two 1,671-token sequences + 32 forced decode steps (both orders), 132 full-vocab logit dumps bit-identical between `v0.1.0` and `v0.1.1`.
- **2-slot & near-32K stability**: 12 alternating 2-slot rounds (24 requests) stabilized at `390 / 846 MiB` free VRAM; `31,318`-token near-limit prompt + follow-up short prompt + streaming cancellation slot release all passed.

---

## 4. Quality Audit (`llama-perplexity` KLD / PPL vs F16 KV Reference)

Measured on a 73 KB multi-domain evaluation corpus. Both runs use the same quantized model weights. The reference (GT) uses `-fa off -ctk f16 -ctv f16`. Candidates use `-fa on -ctk q8_0 -ctv q8_0`.

| Path | Metric (closer to GT is better) | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | Takeaway |
|---|---|---:|---:|---:|---|
| **Decode `M=1`**<br>(`c=2048, b=1`, 1,023 tok) | Mean KLD | `0.06333 ± 0.00612` | `0.04666 ± 0.00482` | **`0.04695 ± 0.00512`** | **`v0.1.1` is 25.9% lower KLD than vanilla** |
| | Median / 95% / 99% KLD | `0.0178 / 0.232 / 0.775` | `0.0131 / 0.173 / 0.535` | **`0.0120 / 0.170 / 0.523`** | **Best across all quantiles** |
| | RMS Δp / Same top-1 | `4.67%` / `89.54%` | `4.28%` / `91.50%` | **`4.08%`** / `90.42%` | **Lowest RMS Δp** |
| **Decode `M=2`**<br>(`c=2048, b=2`, 1,023 tok) | Mean PPL (`GT=213.38`) | `226.81 ± 35.37` | `229.53 ± 35.85` | **`225.63 ± 35.21`** | **Closest to GT** |
| | Mean ln(PPL(Q)/PPL(GT)) | `0.06104 ± 0.01717` | `0.07294 ± 0.01741` | **`0.05579 ± 0.01692`** | **Lowest PPL drift** |
| | Mean KLD / Same top-1 | `0.04294` / `90.52%` | `0.05135` / `90.71%` | `0.05129` / **`90.91%`** | **Highest top-1 agreement** |
| **Prefill `M=256`**<br>(`c=2048, b=256`, 3,069 tok) | Cor(ln PPL) / Same top-1 | `98.24%` / `88.04%` | `98.24%` / `88.04%` | **`98.36%` / `88.30%`** | **Highest correlation & top-1** |
| | Mean KLD / 99% KLD / RMS Δp | `0.1013` / `1.333` / `7.56%` | `0.1013` / `1.333` / `7.56%` | `0.1067` / **`1.320` / `7.51%`** | Higher mean KLD, lower 99th percentile |

---

The upper tail at M=256 deserves a separate look. Across 3,069 positions, the 99.9th percentile KLD increased from 3.190 to 4.232 and the maximum rose from 4.353 to 10.945. At M=1, mean PPL rose from 235.47 to 237.32. These measurements do not isolate the cause or establish a change in perceived chat quality. See the [raw measurements](kld_quality.log).

## 5. Single-Operator Microbenchmarks & Pure-FP32 Accuracy (`op_bench --verify`, GPU1)

| Operator (Gemma 4 real shapes) | Vanilla `b13171` | `v3` | **PascalForge `v0.1.1`** | **`v0.1.1` vs Vanilla** | **`v0.1.1` vs `v3`** | `v0.1.1` FP32 `rel_l2` |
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

A dash means the log has no FP32 check for that exact shape. At `D=512`, the checks for M=256 and M=1 used 2,048 KV entries. The measured `v0.1.1` relative L2 errors were 0.000374 and 0.000000 (rounded), respectively. The 6,144-entry rows above report timings for the larger workload.

## 6. `v0.1.1` Release Validation

We applied the v0.1.1 standalone patch (now packaged as `patches/pascalforge-b13171-v0.1.2.patch`) to clean `b13171` (resulting Git tree `a66254846710aed1b1fdc6bfa45afc085434c52a`) and verified the CUDA source files against the build inputs. We built and linked `ggml-cuda.dll` for `61-real` with CUDA 12.6 and MSVC. The following checks ran on P104-100 hardware:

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
