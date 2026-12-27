# Third-party notices and attribution

PascalForge v0.2.0 is distributed under the MIT License. The full MIT terms and
copyright notices for Cerset, Kenneth Perry and the ggml authors are included
in `LICENSE` (`LICENSE-PascalForge.txt` in the Windows full package).

## llama.cpp

Copyright (c) 2023-2026 The ggml authors

PascalForge v0.2.0 targets [llama.cpp b13707](https://github.com/ggml-org/llama.cpp/commit/6db905fd7330a1684474c418282effaf8f418a6a)
under the [MIT License](https://github.com/ggml-org/llama.cpp/blob/6db905fd7330a1684474c418282effaf8f418a6a/LICENSE).
The combined patch `patches/pascalforge-b13707-v0.2.0.patch` modifies the upstream
build configuration and CUDA backend, including CUDA Graphs, MMQ, MMVQ,
FlashAttention, AllReduce and convolution. The plugin contains the modified
backend. Full packages also include upstream llama.cpp programs and libraries.

## Kenneth Perry's llama-cpp-sm61-optimizations

Copyright (c) 2026 Kenneth Perry

Copyright (c) 2023-2026 The ggml authors

PascalForge builds on Kenneth Perry's [v3 patches](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/tree/8d93cdca719dcb7637766148a8468ff03b262e5d/patches)
([MIT License](https://github.com/s1mply-parad0x1cal/llama-cpp-sm61-optimizations/blob/8d93cdca719dcb7637766148a8468ff03b262e5d/LICENSE)).
The original patch set spans `ee46715` to `e5e44bf`. PascalForge first adapted
it to b13171 (v0.1.0 through v0.1.3), then carried the work forward to b13681
(v0.1.4) and b13707 (v0.2.0).

The following features include or build on that work in `ggml/src/ggml-cuda/`:

- DP4A attention in `fattn-dp4a-sm61.cuh` and its dispatch in `fattn-vec.cuh` and `fattn.cu`.
- LOP3 unpacking in `lop3-sm61.cuh`, `mmq-load-tiles.cuh` and `vecdotq.cuh`.
- The few-row DP4A path in `mmq-few.cu` and dense `MUL_MAT` fusion for `sm_61` in `fusion.cu`.
- The `y1_prefetch` approach in `mmq.cuh`, later extended by PascalForge with
  vectorized `int4` loads and support for `J >= 16`.

This attribution applies to the combined patch, the corresponding code in
`patches/upstream-pr-split/` and binaries built from that code.

## Runtime components

The Windows full package includes the LLVM OpenMP license in `LICENSE-LLVM-OpenMP`.
NVIDIA CUDA runtime libraries obtained separately through the setup scripts
remain subject to NVIDIA's own license terms.
