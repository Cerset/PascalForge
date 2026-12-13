# Third-Party Notices & Attribution

`Cerset/PascalForge` is distributed under the **MIT License** and builds on two upstream MIT-licensed projects:

## 1. `ggml-org/llama.cpp`
- **Repository**: https://github.com/ggml-org/llama.cpp
- **Target baseline**: Tag `b13171` (commit `88405c1afe4557e6e90e078650d94d61a3a568aa`)
- **License**: MIT License (`Copyright (c) 2023-2026 The ggml authors`)
- **Scope**: Base CUDA backend (`ggml/src/ggml-cuda/`), FlashAttention launcher, MMQ/MMVQ infrastructure, and CUDA Graphs machinery.

## 2. `s1mply-parad0x1cal/llama-cpp-sm61-optimizations`
- **Repository**: https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations
- Kenneth Perry published the [`v3` patch set](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d/patches) as a diff from `ee46715` to `e5e44bf`. PascalForge adapted it locally to `b13171`.
- [MIT License](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/blob/8d93cdca719dcb7637766148a8468ff03b262e5d/LICENSE) · Copyright (c) 2026 Kenneth Perry · Copyright (c) 2023-2026 The ggml authors
- **Scope included in `patches/pascalforge-b13171-v0.1.3.patch`**:
  - `ggml/src/ggml-cuda/fattn-dp4a-sm61.cuh` and its routing hooks in `fattn-vec.cuh` / `fattn.cu`
  - `ggml/src/ggml-cuda/lop3-sm61.cuh` and its unpacking hooks in `mmq-load-tiles.cuh` / `vecdotq.cuh`
  - `ggml/src/ggml-cuda/mmq-few.cu` Pascal DP4A few-row MMQ path
  - `ggml/src/ggml-cuda/fusion.cu` dense `sm_61` `MUL_MAT` fusion enablement
  - Original `sm_61` `y1_prefetch` concept in `ggml/src/ggml-cuda/mmq.cuh` (subsequently vectorized to `int4` and extended to `J >= 16` in PascalForge `v0.1.0`)
- **Note**: `patches/pascalforge-v0.1.3-over-v3.patch` isolates PascalForge's incremental changes on top of the `v3` baseline; `patches/upstream-pr-split/` contains four independent patches diffed directly against upstream `llama.cpp b13171` without requiring the `v3` files.
- The independent [MMQ/MoE patch](patches/upstream-pr-split/03-sm61-q4_0-mmq-moe.patch) develops Kenneth Perry's original `y1_prefetch` approach in `mmq.cuh`. It applies directly to upstream `b13171`.
