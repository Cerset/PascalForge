// SPDX-License-Identifier: MIT
// Standalone ggml regression test. See benchmarks/RELIABILITY.md.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static bool check(ggml_backend_t backend, int k, int rows, int tokens, bool moe, bool glu) {
    const int experts = moe ? 5 : 1;
    const int used = moe ? 3 : 1;
    const int count = rows * tokens * used;
    auto * ctx = ggml_init({ 2 << 20, nullptr, true });
    auto * graph = ggml_new_graph(ctx);
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, rows, experts);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, moe ? used : tokens, moe ? tokens : 1);
    auto * ids = moe ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens) : nullptr;
    auto * out = moe ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    auto * gate = glu ? ggml_dup_tensor(ctx, w) : nullptr;
    auto * bias = glu ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows) : nullptr;
    auto * gate_bias = glu ? ggml_dup_tensor(ctx, bias) : nullptr;
    if (glu) {
        auto * g = ggml_add(ctx, ggml_mul_mat(ctx, gate, x), gate_bias);
        out = ggml_swiglu_split(ctx, g, ggml_add(ctx, out, bias));
    }
    ggml_build_forward_expand(graph, out);

    // Put red zones immediately next to the actual output, even when the allocator pads it.
    constexpr int pad = 128;
    constexpr float canary = -1234567.0f;
    auto * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count + 2 * pad);
    auto * buf = ggml_backend_alloc_buffer(backend, ggml_nbytes(storage));
    auto * base = static_cast<float *>(ggml_backend_buffer_get_base(buf));
    GGML_ASSERT(ggml_backend_tensor_alloc(buf, storage, base) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_tensor_alloc(buf, out, base + pad) == GGML_STATUS_SUCCESS);
    auto * inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs && ggml_nelements(out) == count);

    // Constant rows quantize exactly to Q4_0. The activation scale is a binary fraction.
    auto weight = [](int i) { return float(i + 1) / 1024; };
    auto activation = [](int j) { return 127.0f * (j + 1) / 128; };
    auto upload = [&](ggml_tensor * dst, bool is_gate) {
        std::vector<float> data(k * rows * experts);
        for (int i = 0; i < rows * experts; ++i) {
            std::fill_n(data.data() + i*k, k, is_gate ? weight(rows - 1 - i) : weight(i));
        }
        std::vector<unsigned char> q(ggml_nbytes(dst));
        GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q4_0, data.data(), q.data(), 0, rows*experts, k, nullptr) == q.size());
        ggml_backend_tensor_set(dst, q.data(), 0, q.size());
    };
    upload(w, false);
    std::vector<float> b(rows), gb(rows);
    if (glu) {
        upload(gate, true);
        for (int i = 0; i < rows; ++i) {
            b[i] = 0.25f + i;
            gb[i] = -0.125f * (i + 1);
        }
        ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
        ggml_backend_tensor_set(gate_bias, gb.data(), 0, ggml_nbytes(gate_bias));
    }
    std::vector<float> y(k * used * tokens);
    for (int j = 0; j < used * tokens; ++j) {
        std::fill_n(y.data() + k*j, k, activation(j));
    }
    ggml_backend_tensor_set(x, y.data(), 0, ggml_nbytes(x));
    bool ok = true;
    for (int round = 0; round < (moe ? 8 : 1); ++round) {
        std::vector<int> route(used * tokens, 0);
        if (moe) {
            for (int j = 0; j < used * tokens; ++j) {
                route[j] = (4 + round + 2*j) % experts;
                if (round % 4 == j % used) {
                    route[j] = -1;
                }
            }
            ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
        }
        std::vector<float> result(count + 2*pad, canary);
        ggml_backend_tensor_set(storage, result.data(), 0, ggml_nbytes(storage));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(storage, result.data(), 0, ggml_nbytes(storage));
        for (int i = -pad; i < count + pad; ++i) {
            float expected = canary;
            if (i >= 0 && i < count) {
                const int j = i / rows, row = i % rows, id = route[j];
                expected = id < 0 ? 0 : k * activation(j) * weight(id * rows + row);
                if (glu) {
                    const float g = k * activation(j) * weight(rows - 1 - row) + gb[row];
                    expected = (expected + b[row]) * g / (1 + std::exp(-g));
                }
            }
            const float actual = result[i+pad];
            const float tol = glu && i >= 0 && i < count ? 2e-5f * (1 + std::abs(expected)) : 0;
            if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
                std::printf("FAIL k=%d rows=%d tokens=%d moe=%d glu=%d round=%d index=%d got=%g expected=%g\n",
                            k, rows, tokens, moe, glu, round, i, actual, expected);
                ok = false;
                break;
            }
        }
    }
    ggml_backend_buffer_free(inputs);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) {
        return 2;
    }
    int total = 0, passed = 0;
    for (int rows : {1, 7, 13, 32, 33, 34, 36, 40}) {
        // Nonmultiples of 256 keep the few-row MMQ dispatcher out of this test.
        for (int k : {160, 2816 + 32}) {
            for (int n : {1, 2}) {
                for (bool moe : {false, true}) {
                    passed += check(backend, k, rows, n, moe, false);
                    ++total;
                }
            }
            passed += check(backend, k, rows, 1, false, true);
            ++total;
        }
        std::printf("rows=%d cumulative=%d/%d\n", rows, passed, total);
    }
    ggml_backend_free(backend);
    return passed == total ? 0 : 1;
}
