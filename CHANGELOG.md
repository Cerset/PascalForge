# Changelog

All entries target [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). Historical logs use internal names.

| Version | Name in logs | Status and scope |
|---|---|---|
| `v3` | `v3` | Kenneth Perry's Pascal baseline, adapted locally for b13171. |
| `v0.1.0` | `v4` | Internal build. Native Q8_0 attention, Q4_0 MMQ and MMVQ tuning. No public tag. |
| `v0.1.1` | `v5` | Benchmarked build added CUDA Graphs and grouped MoE tiles. The public patch also included offset-view handling and architecture guards. |
| `v0.1.2` | Same code as the public `v0.1.1` | Documentation, file names and checksums. All six patch contents stayed identical. |
| `v0.1.3` | `v0.1.3` (logs use `candidate`) | MMVQ partial-block row bounds fix, standalone regression tests, full `CUDA0` backend pass (23,562/23,562) and [validation results](benchmarks/RELIABILITY.md). |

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
