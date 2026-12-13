// SPDX-License-Identifier: MIT
// Aligned Q4_0 ggml graph timings (including activation quantization).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

static void measure(ggml_backend_t backend, int k, int rows, int n, bool moe) {
    auto * ctx = ggml_init({2 << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, rows, moe ? 128 : 1);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, moe ? 1 : n, moe ? n : 1);
    auto * ids = moe ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, n) : nullptr;
    auto * y = moe ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    ggml_build_forward_expand(graph, y);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_clear(buffer, 0);
    if (moe) {
        int index[16];
        for (int i = 0; i < 8*n; ++i) {
            index[i] = (i * 17) % 128;
        }
        ggml_backend_tensor_set(ids, index, 0, ggml_nbytes(ids));
    }
    auto sample = [&](int repeats) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
    };
    sample(40);
    std::vector<double> times;
    for (int i = 0; i < 9; ++i) {
        times.push_back(sample(200));
    }
    std::sort(times.begin(), times.end());
    std::printf("%s K=%d rows=%d n=%d median_us=%.3f\n", moe ? "MUL_MAT_ID" : "MUL_MAT", k, rows, n, times[4]);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    for (int n : {1, 2}) {
        measure(backend, 2816, 65536, n, false);
        measure(backend, 2816, 1408, n, true);
        measure(backend, 704, 2816, n, true);
    }
    ggml_backend_free(backend);
}
