#pragma once

// CUDA correctness and cold-L2 hooks for composed shared-prefix/split DSA.
// Include at global scope from tests/test_kernels.cu immediately before main().
#include "nc_kernels.cuh"
#include "nc_rdma.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace nc;

constexpr int DSA_SS_GPU_TOPK = 2048;
constexpr int DSA_SS_GPU_H = 8;
constexpr int DSA_SS_GPU_D = 128;
constexpr int DSA_SS_GPU_B = 4;
constexpr int DSA_SS_GPU_R = 2;
constexpr int DSA_SS_GPU_ROWS = DSA_SS_GPU_B * DSA_SS_GPU_R;
constexpr int DSA_SS_GPU_POS0 = 32768;
constexpr int DSA_SS_GPU_POS1 = 33000;
constexpr int DSA_SS_GPU_SCORE_STRIDE = 33024;
constexpr int DSA_SS_GPU_MAX_LEN = 33024;
constexpr int DSA_SS_GPU_TABLE_STR =
    (((DSA_SS_GPU_MAX_LEN + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS + 2 + 3) / 4) * 4;
constexpr int DSA_SS_GPU_PAGE_CAP = 320;
constexpr int DSA_SS_GPU_COMMON_PAGES = 9;
constexpr uint32_t DSA_SS_GPU_SENTINEL = 0xA5A5A5A5u;

static_assert(sizeof(DsaSharedSplitSlot) == 4112,
              "DSA shared-split hook requires the exact 4,112-byte combined slot");
static_assert(offsetof(DsaSharedSplitSlot, shared) == 0,
              "DSA shared-split hook shared offset");
static_assert(offsetof(DsaSharedSplitSlot, split) == 3856,
              "DSA shared-split hook split offset");
static_assert(offsetof(DsaSharedSplitSlot, hints) == 3952,
              "DSA shared-split hook hints offset");

// Write complete 128-byte lines.  The allocation size comes from
// cudaDevAttrL2CacheSize at runtime; this is a test-only flush buffer, not a
// production arena.  Full-line writes make the cache-eviction intent explicit.
__global__ void dsa_shared_split_gpu_l2_flush_kernel(uint8_t* ptr, size_t bytes, uint8_t value) {
    const size_t lines = (bytes + 127u) >> 7;
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const unsigned int word = static_cast<unsigned int>(value) * 0x01010101u;
    for (size_t line = first; line < lines; line += stride) {
        const size_t off = line << 7;
        for (int b = 0; b < 128; b += 16) {
            if (off + static_cast<size_t>(b) + 16u <= bytes) {
                *reinterpret_cast<uint4*>(ptr + off + b) =
                    make_uint4(word, word, word, word);
            } else {
                for (int tail = b; tail < 128 && off + static_cast<size_t>(tail) < bytes; ++tail) {
                    ptr[off + tail] = value;
                }
            }
        }
    }
}

int dsa_shared_split_gpu_min_l() {
    const char* e = std::getenv("NC_DECODE_DSA_SPLIT_MIN_L");
    return e ? std::atoi(e) : 32768;
}

bool dsa_shared_split_gpu_host_build(const SmqaLaneBatch& batch, int rank, int host_ok,
                                     int min_l, DsaSharedSplitSlot& out) {
    std::memset(&out, 0xA5, sizeof(out));
    return nc::dsa_shared_split_build(
        &batch, &out.split, &out.shared, &out.hints, rank, DSA_SS_GPU_TOPK,
        min_l, host_ok, KV_PAGE_TOKENS, 0, 1, DsaSharedPlan8::MAX_SPANS);
}

int dsa_shared_split_gpu_slot_diffs(const DsaSharedSplitSlot& a, const DsaSharedSplitSlot& b) {
    const auto* aa = reinterpret_cast<const uint8_t*>(&a);
    const auto* bb = reinterpret_cast<const uint8_t*>(&b);
    if (std::memcmp(aa, bb, sizeof(DsaSharedSplitSlot)) == 0) return 0;
    int diffs = 0;
    for (size_t i = 0; i < sizeof(DsaSharedSplitSlot); ++i) {
        if (aa[i] != bb[i]) {
            if (diffs == 0) {
                std::printf("    first combined-slot mismatch at byte %zu: %02x != %02x\n",
                            i, static_cast<unsigned>(aa[i]), static_cast<unsigned>(bb[i]));
            }
            ++diffs;
        }
    }
    return diffs;
}

bool dsa_shared_split_gpu_zero_bytes(const void* ptr, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < bytes; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

void test_dsa_shared_split_gpu(cudaStream_t stream, bool run_bench) {
    std::printf("\n[DSA shared-split GPU] composed shared8 + split correctness and timing\n");

    const int min_l = dsa_shared_split_gpu_min_l();
    const char* wide_env = std::getenv("NC_DECODE_DSA_WIDE");
    const bool wide_enabled = !wide_env || std::atoi(wide_env) != 0;
    const bool shared_enabled = nc::dsa_shared_prefix_enabled();
    const bool composed_enabled = nc::dsa_shared_split_compose_enabled();
    const bool shape_ok = min_l >= 0 && DSA_SS_GPU_POS0 + DSA_SS_GPU_R > DSA_SS_GPU_TOPK &&
        DSA_SS_GPU_POS0 + DSA_SS_GPU_R >= min_l &&
        DSA_SS_GPU_POS1 + DSA_SS_GPU_R <= DSA_SS_GPU_SCORE_STRIDE;
    const bool preconditions_ok = composed_enabled && shared_enabled && wide_enabled && shape_ok;
    check_pass("DSA shared-split GPU preconditions (composition/shared/wide enabled, valid shape)",
               preconditions_ok, preconditions_ok ? 0.0 : 1.0, "errors");
    if (!preconditions_ok) {
        std::printf("  DSA shared-split hook not run: use NC_DSA_SHARED_SPLIT=1, "
                    "NC_DSA_SHARED_PREFIX=1, NC_DECODE_DSA_WIDE=1, "
                    "and a split min_l <= %d.\n",
                    DSA_SS_GPU_POS0 + DSA_SS_GPU_R);
        return;
    }

    constexpr size_t IDX_BYTES = static_cast<size_t>(DSA_SS_GPU_PAGE_CAP) * INDEXER_PAGE_BYTES;
    constexpr size_t SCORE_BYTES =
        static_cast<size_t>(DSA_SS_GPU_ROWS) * DSA_SS_GPU_SCORE_STRIDE * sizeof(float);
    constexpr size_t TOPK_BYTES =
        static_cast<size_t>(DSA_SS_GPU_ROWS) * DSA_SS_GPU_TOPK * sizeof(int32_t);

    uint8_t* d_idx = nullptr;
    uint8_t* d_q = nullptr;
    float* d_w = nullptr;
    float* d_sc_ref = nullptr;
    float* d_sc_test = nullptr;
    int32_t* d_tk_ref = nullptr;
    int32_t* d_tk_test = nullptr;
    SmqaLaneBatch* d_sb = nullptr;
    DsaSharedSplitSlot* d_plan = nullptr;
    uint32_t* pt = nullptr; // managed: identical host/device pointer values

    NC_CUDA_CHECK(cudaMalloc(&d_idx, IDX_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_q, DSA_SS_GPU_ROWS * DSA_SS_GPU_H * DSA_SS_GPU_D));
    NC_CUDA_CHECK(cudaMalloc(&d_w, DSA_SS_GPU_ROWS * DSA_SS_GPU_H * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&d_sc_ref, SCORE_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_sc_test, SCORE_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_tk_ref, TOPK_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_tk_test, TOPK_BYTES));
    NC_CUDA_CHECK(cudaMalloc(&d_sb, sizeof(SmqaLaneBatch)));
    NC_CUDA_CHECK(cudaMalloc(&d_plan, sizeof(DsaSharedSplitSlot)));
    NC_CUDA_CHECK(cudaMallocManaged(&pt, static_cast<size_t>(DSA_SS_GPU_B) *
                                    DSA_SS_GPU_TABLE_STR * sizeof(uint32_t),
                                    cudaMemAttachGlobal));

    // This is the same deterministic FP8 fixture style as the existing
    // shared8/split tests, but with independent physical pages for COW tails.
    std::mt19937 rng(20270101);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> h_idx(IDX_BYTES);
    for (int p = 0; p < DSA_SS_GPU_PAGE_CAP; ++p) {
        uint8_t* page = h_idx.data() + static_cast<size_t>(p) * INDEXER_PAGE_BYTES;
        float* scales = reinterpret_cast<float*>(page + INDEXER_PAGE_K_BYTES);
        for (int t = 0; t < KV_PAGE_TOKENS; ++t) {
            uint8_t* key = page + static_cast<size_t>(t) * DSA_SS_GPU_D;
            for (int d = 0; d < DSA_SS_GPU_D; ++d) {
                key[d] = __nv_fp8_e4m3(nd(rng)).__x;
            }
            scales[t] = 0.25f + 0.01f * static_cast<float>(t & 31);
        }
    }
    std::vector<uint8_t> h_q(DSA_SS_GPU_ROWS * DSA_SS_GPU_H * DSA_SS_GPU_D);
    std::vector<float> h_w(DSA_SS_GPU_ROWS * DSA_SS_GPU_H);
    for (auto& q : h_q) q = __nv_fp8_e4m3(nd(rng)).__x;
    for (auto& w : h_w) w = 0.25f * nd(rng);
    NC_CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), IDX_BYTES, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    h_idx.clear();
    h_idx.shrink_to_fit();

    SmqaLaneBatch baseline{};
    baseline.num_lanes = DSA_SS_GPU_B;
    baseline.max_rows = DSA_SS_GPU_R;
    baseline.total_rows = DSA_SS_GPU_ROWS;
    baseline.score_stride = DSA_SS_GPU_SCORE_STRIDE;
    baseline.kv_layer_stride_rows = DSA_SS_GPU_PAGE_CAP * KV_PAGE_TOKENS;
    for (int l = 0; l < DSA_SS_GPU_B; ++l) {
        baseline.row0[l] = l * DSA_SS_GPU_R;
        baseline.rows[l] = DSA_SS_GPU_R;
        baseline.start_pos[l] = DSA_SS_GPU_POS0;
        baseline.kv_cache[l] = d_idx;
        baseline.idx_cache[l] = d_idx;
        baseline.page_table[l] = pt + l * DSA_SS_GPU_TABLE_STR;
    }

    // Common pages 0..8 form a real shared prefix.  Every other page is
    // lane-private; the largest physical ID is 267, below PAGE_CAP=320.
    // TABLE_STR is rounded to four uint32s so every lane table is 16B aligned.
    auto set_pages = [&](bool common) {
        for (int l = 0; l < DSA_SS_GPU_B; ++l) {
            for (int p = 0; p < DSA_SS_GPU_TABLE_STR; ++p) {
                pt[l * DSA_SS_GPU_TABLE_STR + p] =
                    (common && p < DSA_SS_GPU_COMMON_PAGES)
                        ? static_cast<uint32_t>(p)
                        : static_cast<uint32_t>(16 + l * 40 + p);
            }
        }
        // Managed host writes must be published before a device builder or a
        // captured replay reads them.  This lambda is never called in capture.
        NC_CUDA_CHECK(cudaDeviceSynchronize());
    };
    set_pages(true);

    auto prepare_eager = [&](const SmqaLaneBatch& batch, int rank, bool long_ctx) {
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &batch, sizeof(batch), cudaMemcpyHostToDevice));
        return launch_dsa_shared_split_prepare(
            d_sb, d_plan, batch.num_lanes, batch.max_rows, batch.total_rows,
            long_ctx, DSA_SS_GPU_H, rank, DSA_SS_GPU_TOPK, stream);
    };
    auto copy_plan = [&]() {
        DsaSharedSplitSlot out{};
        NC_CUDA_CHECK(cudaMemcpy(&out, d_plan, sizeof(out), cudaMemcpyDeviceToHost));
        return out;
    };
    auto launch_score = [&](const SmqaLaneBatch& batch, int rank,
                            float* scores, int32_t* topk, bool composed) {
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q, d_w, d_sb, batch.num_lanes, batch.max_rows, 0, true,
            scores, topk, DSA_SS_GPU_TOPK, stream, batch.total_rows,
            nullptr, DSA_SS_GPU_H,
            composed ? &d_plan->shared : nullptr,
            &d_plan->split, rank,
            /*plans_prebuilt=*/true, composed);
    };

    // Compare every byte, not just semantic fields.  Managed page tables make
    // the emitted page_table pointers identical on host and device.
    auto slot_parity = [&](const SmqaLaneBatch& batch, int rank,
                           bool host_ok, bool long_ctx,
                           bool expect_split, bool expect_shared,
                           const char* label) {
        NC_CUDA_CHECK(cudaMemsetAsync(d_plan, 0xA5, sizeof(DsaSharedSplitSlot), stream));
        const bool device_host_ok = prepare_eager(batch, rank, long_ctx);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot device = copy_plan();
        DsaSharedSplitSlot host{};
        const bool host_shared = dsa_shared_split_gpu_host_build(batch, rank, host_ok ? 1 : 0,
                                                    min_l, host);
        const int diffs = dsa_shared_split_gpu_slot_diffs(device, host);
        bool ok = diffs == 0 && device.split.rank == rank &&
            device.split.valid == (expect_split ? 1 : 0) &&
            device.shared.use_shared == (expect_shared ? 1 : 0) &&
            device_host_ok == host_ok && host_shared == expect_shared;
        if (expect_shared) {
            ok = ok && device.hints.mode ==
                (expect_split ? DSA_SHARED8_HINT_MODE_OWNED
                              : DSA_SHARED8_HINT_MODE_REPLICATED);
        } else {
            ok = ok && dsa_shared_split_gpu_zero_bytes(&device.shared, sizeof(device.shared)) &&
                dsa_shared_split_gpu_zero_bytes(&device.hints, sizeof(device.hints));
        }
        check_pass(label, ok, static_cast<double>(diffs), "byte_diffs");
    };

    // (1) Exact device/host slot parity for both ranks and replicated fallback.
    slot_parity(baseline, 0, true, true, true, true,
                "DSA shared-split slot bytes: rank 0 valid owned shared plan");
    slot_parity(baseline, 1, true, true, true, true,
                "DSA shared-split slot bytes: rank 1 valid owned shared plan");
    slot_parity(baseline, 0, false, false, false, true,
                "DSA shared-split slot bytes: rank 0 replicated fallback");
    slot_parity(baseline, 1, false, false, false, true,
                "DSA shared-split slot bytes: rank 1 replicated fallback");

    auto lane_for_row = [&](const SmqaLaneBatch& batch, int row) {
        for (int l = 0; l < batch.num_lanes; ++l) {
            if (row >= batch.row0[l] && row < batch.row0[l] + batch.rows[l]) return l;
        }
        return -1;
    };

    // (2)/(3) Score and Top-K parity.  The reference is the wide owner path
    // with the same prebuilt split; the test is the composed shared8 path.
    auto score_parity = [&](const SmqaLaneBatch& batch, int rank,
                            bool expect_shared, const char* label) {
        NC_CUDA_CHECK(cudaMemsetAsync(d_plan, 0xA5, sizeof(DsaSharedSplitSlot), stream));
        const bool host_ok = prepare_eager(batch, rank, true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot plan = copy_plan();
        int errs = (host_ok && plan.split.valid == 1 &&
                    plan.shared.use_shared == (expect_shared ? 1 : 0)) ? 0 : 1;
        if (!expect_shared) {
            if (!dsa_shared_split_gpu_zero_bytes(&plan.shared, sizeof(plan.shared)) ||
                !dsa_shared_split_gpu_zero_bytes(&plan.hints, sizeof(plan.hints))) ++errs;
        }

        const size_t rows = static_cast<size_t>(batch.total_rows);
        const size_t score_count = rows * DSA_SS_GPU_SCORE_STRIDE;
        const size_t topk_count = rows * DSA_SS_GPU_TOPK;
        NC_CUDA_CHECK(cudaMemsetAsync(d_sc_ref, 0xA5, score_count * sizeof(float), stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_tk_ref, 0xA5, topk_count * sizeof(int32_t), stream));
        launch_score(batch, rank, d_sc_ref, d_tk_ref, false);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> ref_sc(score_count), test_sc(score_count);
        std::vector<int32_t> ref_tk(topk_count), test_tk(topk_count);
        NC_CUDA_CHECK(cudaMemcpy(ref_sc.data(), d_sc_ref, score_count * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ref_tk.data(), d_tk_ref, topk_count * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost));

        NC_CUDA_CHECK(cudaMemsetAsync(d_sc_test, 0xA5, score_count * sizeof(float), stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_tk_test, 0xA5, topk_count * sizeof(int32_t), stream));
        launch_score(batch, rank, d_sc_test, d_tk_test, true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(test_sc.data(), d_sc_test, score_count * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(test_tk.data(), d_tk_test, topk_count * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost));

        // No emitted shared span may contain a non-owned row.  Validate the
        // counts before using them so a malformed device plan fails closed.
        if (plan.shared.num_spans < 0 || plan.shared.num_spans > DsaSharedPlan8::MAX_SPANS) {
            ++errs;
        } else {
            for (int s = 0; s < plan.shared.num_spans; ++s) {
                const DsaSharedSpan8& span = plan.shared.spans[s];
                if (span.n_q < 0 || span.n_q > DSA_SHARED8_MAX_Q) {
                    ++errs;
                    continue;
                }
                for (int q = 0; q < span.n_q; ++q) {
                    const int l = lane_for_row(batch, span.q_row[q]);
                    if (l < 0 || static_cast<int>((plan.split.owner_mask >> l) & 1u) != rank) ++errs;
                }
            }
        }
        if (expect_shared) {
            uint16_t expected_mask = 0;
            for (int l = 0; l < batch.num_lanes; ++l) {
                if (static_cast<int>((plan.split.owner_mask >> l) & 1u) == rank) {
                    expected_mask = static_cast<uint16_t>(expected_mask | (1u << l));
                }
            }
            if (plan.hints.valid_mask != expected_mask) ++errs;
        }

        for (int row = 0; row < batch.total_rows; ++row) {
            const int l = lane_for_row(batch, row);
            if (l < 0) {
                ++errs;
                continue;
            }
            const int t = row - batch.row0[l];
            const int owner = static_cast<int>((plan.split.owner_mask >> l) & 1u);
            const size_t row_sc = static_cast<size_t>(row) * DSA_SS_GPU_SCORE_STRIDE;
            const size_t row_tk = static_cast<size_t>(row) * DSA_SS_GPU_TOPK;
            if (owner != rank) {
                // Both paths must leave non-owned scores and Top-K untouched;
                // in particular, shared8 must not duplicate the owner's work.
                for (int j = 0; j < DSA_SS_GPU_SCORE_STRIDE; ++j) {
                    if (ref_sc[row_sc + j] != DSA_SS_GPU_SENTINEL ||
                        test_sc[row_sc + j] != DSA_SS_GPU_SENTINEL) ++errs;
                }
                for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                    if (ref_tk[row_tk + k] != static_cast<int32_t>(DSA_SS_GPU_SENTINEL) ||
                        test_tk[row_tk + k] != static_cast<int32_t>(DSA_SS_GPU_SENTINEL)) ++errs;
                }
                continue;
            }

            // Full-row bit parity includes the invalid tail, which must remain
            // the same sentinel in both paths.
            for (int j = 0; j < DSA_SS_GPU_SCORE_STRIDE; ++j) {
                if (ref_sc[row_sc + j] != test_sc[row_sc + j]) ++errs;
            }
            const int valid = batch.start_pos[l] + t + 1;
            const int expected_n = std::max(0, std::min(DSA_SS_GPU_TOPK, valid));
            std::vector<int32_t> a;
            std::vector<int32_t> b;
            a.reserve(expected_n);
            b.reserve(expected_n);
            std::vector<uint8_t> seen_a(std::max(0, valid), 0);
            std::vector<uint8_t> seen_b(std::max(0, valid), 0);
            for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                const int32_t x = ref_tk[row_tk + k];
                const int32_t y = test_tk[row_tk + k];
                if (k >= expected_n) {
                    if (x != -1 || y != -1) ++errs;
                    continue;
                }
                if (x < 0 || x >= valid || y < 0 || y >= valid) {
                    ++errs;
                    continue;
                }
                if (seen_a[x] || seen_b[y]) ++errs;
                seen_a[x] = 1;
                seen_b[y] = 1;
                a.push_back(x);
                b.push_back(y);
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b) ++errs;
        }
        check_pass(label, errs == 0, static_cast<double>(errs), "errors");
    };

    score_parity(baseline, 0, true,
                 "DSA shared-split rank 0 shared8 score/Top-K vs wide owner");
    score_parity(baseline, 1, true,
                 "DSA shared-split rank 1 shared8 score/Top-K vs wide owner");

    // A B=2 valid split gives each rank one lane, so no rank-local pair can
    // share.  The split remains valid while shared/hints must be cleared.
    SmqaLaneBatch no_share = baseline;
    no_share.num_lanes = 2;
    no_share.max_rows = 1;
    no_share.total_rows = 2;
    no_share.row0[0] = 0;
    no_share.row0[1] = 1;
    no_share.rows[0] = 1;
    no_share.rows[1] = 1;
    no_share.start_pos[0] = DSA_SS_GPU_POS0;
    no_share.start_pos[1] = DSA_SS_GPU_POS0;
    set_pages(false);
    slot_parity(no_share, 0, true, true, true, false,
                "DSA shared-split no-sharing fallback preserves valid rank 0 split");
    slot_parity(no_share, 1, true, true, true, false,
                "DSA shared-split no-sharing fallback preserves valid rank 1 split");
    score_parity(no_share, 0, false,
                 "DSA shared-split no-sharing rank 0 wide-owner fallback parity");
    score_parity(no_share, 1, false,
                 "DSA shared-split no-sharing rank 1 wide-owner fallback parity");

    // (4) Capture prepare + composed score once.  Replay mutates only device
    // batch/page-table contents; the combined slot is deliberately not reset
    // between replays so stale-byte clearing is observable.
    SmqaLaneBatch graph_batch = baseline;
    set_pages(true);
    NC_CUDA_CHECK(cudaMemcpy(d_sb, &graph_batch, sizeof(graph_batch), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemset(d_plan, 0xA5, sizeof(DsaSharedSplitSlot)));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_dsa_shared_split_prepare(
        d_sb, d_plan, DSA_SS_GPU_B, DSA_SS_GPU_R, DSA_SS_GPU_ROWS, true,
        DSA_SS_GPU_H, 0, DSA_SS_GPU_TOPK, stream);
    launch_score(graph_batch, 0, d_sc_test, d_tk_test, true);
    NC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    NC_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    NC_CUDA_CHECK(cudaGraphDestroy(graph));

    uint32_t first_mask = 0;
    bool ownership_changed = false;
    bool clean_no_share = false;
    bool clean_invalid = false;
    for (int step = 0; step < 4; ++step) {
        if (step == 1) {
            // Equal baseline lengths choose mask 3; this length pattern chooses
            // mask 5, changing rank-local ownership without recapture.
            graph_batch.start_pos[0] = DSA_SS_GPU_POS0;
            graph_batch.start_pos[1] = DSA_SS_GPU_POS0;
            graph_batch.start_pos[2] = DSA_SS_GPU_POS1;
            graph_batch.start_pos[3] = DSA_SS_GPU_POS1;
        } else if (step == 2) {
            set_pages(false); // valid split, but no physical-page sharing
        } else if (step == 3) {
            graph_batch.start_pos[0] = 100; // invalid split; clear all stale bytes
            set_pages(false);
        }
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &graph_batch, sizeof(graph_batch), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaDeviceSynchronize()); // publish managed page-table edits
        NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot device = copy_plan();
        DsaSharedSplitSlot expected{};
        const bool expected_shared = dsa_shared_split_gpu_host_build(graph_batch, 0, 1, min_l, expected);
        (void)expected_shared;
        const int diffs = dsa_shared_split_gpu_slot_diffs(device, expected);
        if (step == 0) first_mask = device.split.owner_mask;
        if (step == 1 && device.split.owner_mask != first_mask) ownership_changed = true;
        if (step == 2 && device.split.valid == 1 &&
            dsa_shared_split_gpu_zero_bytes(&device.shared, sizeof(device.shared)) &&
            dsa_shared_split_gpu_zero_bytes(&device.hints, sizeof(device.hints))) clean_no_share = true;
        if (step == 3 && device.split.valid == 0 &&
            dsa_shared_split_gpu_zero_bytes(&device.shared, sizeof(device.shared)) &&
            dsa_shared_split_gpu_zero_bytes(&device.hints, sizeof(device.hints))) clean_invalid = true;
        const std::string label = "DSA shared-split graph replay combined-slot rebuild step " +
            std::to_string(step);
        check_pass(label.c_str(), diffs == 0, static_cast<double>(diffs), "byte_diffs");
    }
    check_pass("DSA shared-split graph replay changes ownership and clears stale fallback bytes",
               ownership_changed && clean_no_share && clean_invalid,
               (ownership_changed && clean_no_share && clean_invalid) ? 0.0 : 1.0,
               "errors");
    NC_CUDA_CHECK(cudaGraphExecDestroy(exec));

    // (5) Build an invalid split, then run prepare -> score -> pack/wait/unpack.
    // Sequence, barriers, flags, staging, and input canaries must remain unchanged.
    SmqaLaneBatch invalid = graph_batch;
    invalid.start_pos[0] = 100;
    set_pages(false);
    NC_CUDA_CHECK(cudaMemcpy(d_sb, &invalid, sizeof(invalid), cudaMemcpyHostToDevice));
    const bool invalid_host_ok = prepare_eager(invalid, 0, true);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    const DsaSharedSplitSlot invalid_plan = copy_plan();

    constexpr size_t ROW_BYTES = static_cast<size_t>(DSA_SS_GPU_TOPK) * sizeof(int32_t);
    constexpr size_t STAGE_BYTES = 32 * ROW_BYTES + 32;
    constexpr int RDMA_ROW_CAP = 8;
    static_assert(RDMA_ROW_CAP <= DSA_SS_GPU_ROWS,
                  "DSA RDMA fixture must cover eight input rows");
    constexpr int IDX_INTS = 4 + RDMA_ROW_CAP * DSA_SS_GPU_TOPK;
    int32_t* d_rdma_store = nullptr;
    int32_t* d_rdma_topk = nullptr;
    unsigned long long* d_seq = nullptr;
    unsigned long long* d_ready = nullptr;
    unsigned int* d_arrive = nullptr;
    unsigned int* d_depart = nullptr;
    uint8_t* d_local_store[RDMA_SLOTS] = {};
    uint8_t* d_peer_store[RDMA_SLOTS] = {};
    uint8_t* d_fallback_peer_store[RDMA_SLOTS] = {};
    uint8_t* d_push_store[RDMA_SLOTS] = {};
    RdmaFlag* d_post[RDMA_SLOTS] = {};
    RdmaFlag* d_wait[RDMA_SLOTS][2][2] = {};
    RdmaFlag* d_peer_wait[RDMA_SLOTS][2] = {};
    NC_CUDA_CHECK(cudaMalloc(&d_rdma_store, IDX_INTS * sizeof(int32_t)));
    d_rdma_topk = d_rdma_store + 4;
    NC_CUDA_CHECK(cudaMalloc(&d_seq, sizeof(unsigned long long)));
    NC_CUDA_CHECK(cudaMalloc(&d_ready, sizeof(unsigned long long)));
    NC_CUDA_CHECK(cudaMalloc(&d_arrive, sizeof(unsigned int)));
    NC_CUDA_CHECK(cudaMalloc(&d_depart, sizeof(unsigned int)));
    std::vector<int32_t> rdma_initial(IDX_INTS, static_cast<int32_t>(DSA_SS_GPU_SENTINEL));
    NC_CUDA_CHECK(cudaMemcpy(d_rdma_store, rdma_initial.data(),
                             IDX_INTS * sizeof(int32_t), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemset(d_seq, 0, sizeof(unsigned long long)));
    NC_CUDA_CHECK(cudaMemset(d_ready, 0, sizeof(unsigned long long)));
    NC_CUDA_CHECK(cudaMemset(d_arrive, 0, sizeof(unsigned int)));
    NC_CUDA_CHECK(cudaMemset(d_depart, 0, sizeof(unsigned int)));

    RdmaDevChannel ch{};
    ch.rank = 0;
    ch.world = 2;
    ch.num_rails = 1;
    ch.cap = RDMA_SLOT_CAP;
    ch.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
    ch.seq = d_seq;
    ch.ready = d_ready;
    ch.arrive = d_arrive;
    ch.depart = d_depart;
    for (int sl = 0; sl < RDMA_SLOTS; ++sl) {
        NC_CUDA_CHECK(cudaMalloc(&d_local_store[sl], STAGE_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_peer_store[sl], STAGE_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_fallback_peer_store[sl], STAGE_BYTES));
        NC_CUDA_CHECK(cudaMalloc(&d_push_store[sl], STAGE_BYTES));
        NC_CUDA_CHECK(cudaMemset(d_local_store[sl], 0xA5, STAGE_BYTES));
        NC_CUDA_CHECK(cudaMemset(d_peer_store[sl], 0xA5, STAGE_BYTES));
        NC_CUDA_CHECK(cudaMemset(d_fallback_peer_store[sl], 0xA5, STAGE_BYTES));
        NC_CUDA_CHECK(cudaMemset(d_push_store[sl], 0xA5, STAGE_BYTES));
        ch.src[sl][0] = d_local_store[sl] + 16;
        ch.src[sl][1] = d_fallback_peer_store[sl] + 16;
        ch.p2p_peer_rx[sl] = d_push_store[sl] + 16;
        ch.p2p_rx[sl] = d_peer_store[sl] + 16;
        NC_CUDA_CHECK(cudaMalloc(&d_post[sl], sizeof(RdmaFlag)));
        NC_CUDA_CHECK(cudaMemset(d_post[sl], 0, sizeof(RdmaFlag)));
        ch.post[sl] = d_post[sl];
        for (int r = 0; r < 2; ++r) {
            NC_CUDA_CHECK(cudaMalloc(&d_peer_wait[sl][r], sizeof(RdmaFlag)));
            NC_CUDA_CHECK(cudaMemset(d_peer_wait[sl][r], 0, sizeof(RdmaFlag)));
            ch.peer_wait[sl][r] = d_peer_wait[sl][r];
            for (int rail = 0; rail < 2; ++rail) {
                NC_CUDA_CHECK(cudaMalloc(&d_wait[sl][r][rail], sizeof(RdmaFlag)));
                NC_CUDA_CHECK(cudaMemset(d_wait[sl][r][rail], 0, sizeof(RdmaFlag)));
                ch.wait[sl][r][rail] = d_wait[sl][r][rail];
            }
        }
    }

    auto reset_rdma = [&]() {
        ch.p2p_direct = 0;
        ch.num_rails = 1;
        NC_CUDA_CHECK(cudaMemcpy(d_rdma_store, rdma_initial.data(),
                                 IDX_INTS * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(d_seq, 0, sizeof(unsigned long long)));
        NC_CUDA_CHECK(cudaMemset(d_ready, 0, sizeof(unsigned long long)));
        NC_CUDA_CHECK(cudaMemset(d_arrive, 0, sizeof(unsigned int)));
        NC_CUDA_CHECK(cudaMemset(d_depart, 0, sizeof(unsigned int)));
        for (int sl = 0; sl < RDMA_SLOTS; ++sl) {
            NC_CUDA_CHECK(cudaMemset(d_local_store[sl], 0xA5, STAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_peer_store[sl], 0xA5, STAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_fallback_peer_store[sl], 0xA5, STAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_push_store[sl], 0xA5, STAGE_BYTES));
            NC_CUDA_CHECK(cudaMemset(d_post[sl], 0, sizeof(RdmaFlag)));
            for (int r = 0; r < 2; ++r) {
                NC_CUDA_CHECK(cudaMemset(d_peer_wait[sl][r], 0, sizeof(RdmaFlag)));
                for (int rail = 0; rail < 2; ++rail) {
                    NC_CUDA_CHECK(cudaMemset(d_wait[sl][r][rail], 0, sizeof(RdmaFlag)));
                }
            }
        }
    };
    auto rdma_input_ok = [&]() {
        std::vector<int32_t> now(IDX_INTS);
        NC_CUDA_CHECK(cudaMemcpy(now.data(), d_rdma_store,
                                 IDX_INTS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return now == rdma_initial;
    };
    auto rdma_state_ok = [&]() {
        unsigned long long seq = 1;
        unsigned long long ready = 1;
        unsigned int arrive = 1;
        unsigned int depart = 1;
        NC_CUDA_CHECK(cudaMemcpy(&seq, d_seq, sizeof(seq), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&ready, d_ready, sizeof(ready), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&arrive, d_arrive, sizeof(arrive), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&depart, d_depart, sizeof(depart), cudaMemcpyDeviceToHost));
        bool ok = seq == 0 && ready == 0 && arrive == 0 && depart == 0;
        for (int sl = 0; sl < RDMA_SLOTS; ++sl) {
            RdmaFlag flag{};
            NC_CUDA_CHECK(cudaMemcpy(&flag, d_post[sl], sizeof(flag), cudaMemcpyDeviceToHost));
            if (!dsa_shared_split_gpu_zero_bytes(&flag, sizeof(flag))) ok = false;
            for (int r = 0; r < 2; ++r) {
                NC_CUDA_CHECK(cudaMemcpy(&flag, d_peer_wait[sl][r], sizeof(flag),
                                         cudaMemcpyDeviceToHost));
                if (!dsa_shared_split_gpu_zero_bytes(&flag, sizeof(flag))) ok = false;
                for (int rail = 0; rail < 2; ++rail) {
                    NC_CUDA_CHECK(cudaMemcpy(&flag, d_wait[sl][r][rail], sizeof(flag),
                                             cudaMemcpyDeviceToHost));
                    if (!dsa_shared_split_gpu_zero_bytes(&flag, sizeof(flag))) ok = false;
                }
            }
            std::vector<uint8_t> local(STAGE_BYTES), peer(STAGE_BYTES);
            std::vector<uint8_t> fallback_peer(STAGE_BYTES), push(STAGE_BYTES);
            NC_CUDA_CHECK(cudaMemcpy(local.data(), d_local_store[sl], STAGE_BYTES,
                                     cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(peer.data(), d_peer_store[sl], STAGE_BYTES,
                                     cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(fallback_peer.data(), d_fallback_peer_store[sl], STAGE_BYTES,
                                     cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(push.data(), d_push_store[sl], STAGE_BYTES,
                                     cudaMemcpyDeviceToHost));
            const auto unchanged = [](uint8_t byte) { return byte == 0xA5; };
            if (!std::all_of(local.begin(), local.end(), unchanged) ||
                !std::all_of(peer.begin(), peer.end(), unchanged) ||
                !std::all_of(fallback_peer.begin(), fallback_peer.end(), unchanged) ||
                !std::all_of(push.begin(), push.end(), unchanged)) {
                ok = false;
            }
        }
        return ok;
    };

    // Install one valid, nonzero composed plan, then restore its bytes directly
    // for each early exit.  Neither early exit nor its followers may reprepare.
    set_pages(true);
    const bool stale_host_ok = prepare_eager(baseline, 0, true);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    const DsaSharedSplitSlot stale_plan = copy_plan();
    const bool stale_fixture_ok = stale_host_ok && stale_plan.split.valid == 1 &&
        stale_plan.shared.use_shared == 1 &&
        !dsa_shared_split_gpu_zero_bytes(&stale_plan, sizeof(stale_plan));
    check_pass("DSA shared-split early-invalidation fixture starts with a valid nonzero slot",
               stale_fixture_ok, stale_fixture_ok ? 0.0 : 1.0, "errors");

    auto run_early_invalidation = [&](bool short_context,
                                      const char* invalidation_label,
                                      const char* replay_label) {
        reset_rdma();
        ch.p2p_direct = 1;
        SmqaLaneBatch call_batch{};
        if (short_context) call_batch = baseline;
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &call_batch, sizeof(call_batch), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_plan, &stale_plan, sizeof(stale_plan), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemsetAsync(d_tk_ref, 0xA5, TOPK_BYTES, stream));
        const bool long_ctx = !short_context;
        launch_dsa_indexer_score_topk_lanes_dev(
            d_q, d_w, d_sb, call_batch.num_lanes, call_batch.max_rows, 0, long_ctx,
            d_sc_ref, d_tk_ref, DSA_SS_GPU_TOPK, stream, call_batch.total_rows,
            nullptr, DSA_SS_GPU_H, &d_plan->shared, &d_plan->split, 0,
            /*plans_prebuilt=*/true, /*shared_split_composed=*/true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        const DsaSharedSplitSlot cleared = copy_plan();
        bool invalidation_ok =
            dsa_shared_split_gpu_zero_bytes(&cleared.split, sizeof(cleared.split)) &&
            dsa_shared_split_gpu_zero_bytes(&cleared.shared, sizeof(cleared.shared)) &&
            dsa_shared_split_gpu_zero_bytes(&cleared.hints, sizeof(cleared.hints));

        // The causal-fill output is independent of the RDMA input canary.  The
        // zero-shape case must not fill or otherwise modify its output canary.
        std::vector<int32_t> early_topk(DSA_SS_GPU_ROWS * DSA_SS_GPU_TOPK);
        NC_CUDA_CHECK(cudaMemcpy(early_topk.data(), d_tk_ref, TOPK_BYTES,
                                 cudaMemcpyDeviceToHost));
        if (short_context) {
            for (int l = 0; l < baseline.num_lanes; ++l) {
                for (int t = 0; t < baseline.rows[l]; ++t) {
                    const int row = baseline.row0[l] + t;
                    const int valid = baseline.start_pos[l] + t + 1;
                    for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                        const int32_t expected = k < valid ? k : -1;
                        if (early_topk[static_cast<size_t>(row) * DSA_SS_GPU_TOPK + k] !=
                            expected) {
                            invalidation_ok = false;
                        }
                    }
                }
            }
        } else {
            for (int32_t value : early_topk) {
                if (value != static_cast<int32_t>(DSA_SS_GPU_SENTINEL)) {
                    invalidation_ok = false;
                }
            }
        }

        // Avoid a wait hang if invalidation regresses; with the production fix
        // this launch always executes and must consume no sequence or payload.
        if (invalidation_ok) {
            launch_rdma_dsa_lane_topk_allgather(ch, d_sb, &d_plan->split,
                                                d_rdma_topk, DSA_SS_GPU_TOPK, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const DsaSharedSplitSlot after_rdma = copy_plan();
        invalidation_ok = invalidation_ok &&
            dsa_shared_split_gpu_zero_bytes(&after_rdma, sizeof(after_rdma)) &&
            rdma_state_ok() && rdma_input_ok();
        check_pass(invalidation_label, invalidation_ok,
                   invalidation_ok ? 0.0 : 1.0, "errors");

        // Restore only the batch.  The combined slot remains cleared: no
        // prepare_eager/build is called before this no-reprepare replay check.
        NC_CUDA_CHECK(cudaMemcpy(d_sb, &baseline, sizeof(baseline), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemsetAsync(d_sc_ref, 0xA5, SCORE_BYTES, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_tk_ref, 0xA5, TOPK_BYTES, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_sc_test, 0xA5, SCORE_BYTES, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(d_tk_test, 0xA5, TOPK_BYTES, stream));
        launch_score(baseline, 0, d_sc_test, d_tk_test, true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot composed_cleared = copy_plan();
        bool replay_ok =
            dsa_shared_split_gpu_zero_bytes(&composed_cleared, sizeof(composed_cleared)) &&
            composed_cleared.shared.use_shared == 0;

        // Noncomposed wide fallback sees the same cleared invalid split and
        // independent canary-initialized score/Top-K allocations.
        launch_score(baseline, 0, d_sc_ref, d_tk_ref, false);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot fallback_cleared = copy_plan();
        replay_ok = replay_ok &&
            dsa_shared_split_gpu_zero_bytes(&fallback_cleared, sizeof(fallback_cleared));

        const size_t score_count = static_cast<size_t>(baseline.total_rows) *
            DSA_SS_GPU_SCORE_STRIDE;
        const size_t topk_count = static_cast<size_t>(baseline.total_rows) *
            DSA_SS_GPU_TOPK;
        std::vector<uint32_t> fallback_scores(score_count), composed_scores(score_count);
        std::vector<int32_t> fallback_topk(topk_count), composed_topk(topk_count);
        NC_CUDA_CHECK(cudaMemcpy(fallback_scores.data(), d_sc_ref,
                                 score_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(composed_scores.data(), d_sc_test,
                                 score_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(fallback_topk.data(), d_tk_ref,
                                 topk_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(composed_topk.data(), d_tk_test,
                                 topk_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int coverage_errs = 0;
        for (int l = 0; l < baseline.num_lanes; ++l) {
            for (int t = 0; t < baseline.rows[l]; ++t) {
                const int row = baseline.row0[l] + t;
                const int valid = baseline.start_pos[l] + t + 1;
                for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                    const size_t off = static_cast<size_t>(row) * DSA_SS_GPU_TOPK + k;
                    const int32_t a = fallback_topk[off];
                    const int32_t b = composed_topk[off];
                    const bool valid_a = k < valid ? (a >= 0 && a < valid) : (a == -1);
                    const bool valid_b = k < valid ? (b >= 0 && b < valid) : (b == -1);
                    if (!valid_a || !valid_b) ++coverage_errs;
                }
            }
        }
        int topk_errs = 0;
        for (int row = 0; row < baseline.total_rows; ++row) {
            std::vector<int32_t> a(DSA_SS_GPU_TOPK), b(DSA_SS_GPU_TOPK);
            const size_t base = static_cast<size_t>(row) * DSA_SS_GPU_TOPK;
            for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                a[k] = fallback_topk[base + k];
                b[k] = composed_topk[base + k];
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b) ++topk_errs;
        }
        replay_ok = replay_ok && fallback_scores == composed_scores &&
            topk_errs == 0 && coverage_errs == 0;
        check_pass(replay_label, replay_ok,
                   static_cast<double>(coverage_errs + topk_errs + (replay_ok ? 0 : 1)), "errors");
    };

    run_early_invalidation(
        true,
        "DSA shared-split !long_ctx early exit clears all 4112 bytes; RDMA is a no-op",
        "DSA shared-split !long_ctx cleared-slot long_ctx replay needs no reprepare");
    run_early_invalidation(
        false,
        "DSA shared-split zero-shape early exit clears all 4112 bytes; RDMA is a no-op",
        "DSA shared-split zero-shape cleared-slot long_ctx replay needs no reprepare");
    NC_CUDA_CHECK(cudaMemcpy(d_sb, &baseline, sizeof(baseline), cudaMemcpyHostToDevice));

    auto make_direct_batch = [&](int r0, int r1) {
        SmqaLaneBatch batch = baseline;
        batch.num_lanes = 2;
        batch.max_rows = std::max(r0, r1);
        batch.total_rows = r0 + r1;
        batch.row0[0] = 0;
        batch.row0[1] = r0;
        batch.rows[0] = r0;
        batch.rows[1] = r1;
        // Equal lane lengths select owner_mask=1: rank 0 owns lane 1.
        batch.start_pos[0] = batch.score_stride - r0;
        batch.start_pos[1] = batch.score_stride - r1;
        return batch;
    };

    auto run_direct_p2p = [&](const SmqaLaneBatch& batch, int rails,
                              int want_count0, int want_count1, int want_xfer,
                              bool want_dual, const char* label) {
        reset_rdma();
        set_pages(false);
        ch.num_rails = rails;
        ch.p2p_direct = 1;
        const bool device_host_ok = prepare_eager(batch, ch.rank, true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot expected = copy_plan();
        DsaSharedSplitSlot host{};
        const bool host_shared = dsa_shared_split_gpu_host_build(
            batch, ch.rank, 1, min_l, host);
        const int plan_diffs = dsa_shared_split_gpu_slot_diffs(expected, host);

        // Validate the complete device plan before preloading waits or launching
        // AllGather, so a malformed plan fails the test instead of hanging.
        int plan_errs = 0;
        auto require_plan = [&](bool condition) {
            if (!condition) ++plan_errs;
        };
        require_plan(device_host_ok && !host_shared && plan_diffs == 0);
        require_plan(expected.split.valid == 1 && expected.split.rank == ch.rank);
        require_plan(expected.split.num_lanes == batch.num_lanes &&
                     expected.split.total_rows == batch.total_rows);
        require_plan(expected.split.count[0] == want_count0 &&
                     expected.split.count[1] == want_count1 &&
                     expected.split.xfer_rows == want_xfer);
        require_plan(want_count0 < want_xfer && want_count1 == want_xfer);
        require_plan(expected.split.count[0] < expected.split.xfer_rows &&
                     expected.split.count[1] == expected.split.xfer_rows);
        require_plan(dsa_shared_split_gpu_zero_bytes(&expected.shared,
                                                     sizeof(expected.shared)) &&
                     dsa_shared_split_gpu_zero_bytes(&expected.hints,
                                                     sizeof(expected.hints)));
        const bool counts_ok =
            expected.split.count[0] >= 0 && expected.split.count[0] <= 32 &&
            expected.split.count[1] >= 0 && expected.split.count[1] <= 32 &&
            expected.split.count[0] + expected.split.count[1] == batch.total_rows &&
            expected.split.xfer_rows ==
                std::max(expected.split.count[0], expected.split.count[1]) &&
            expected.split.xfer_rows > 0 && expected.split.xfer_rows <= 32 &&
            batch.total_rows > 0 && batch.total_rows <= RDMA_ROW_CAP;
        require_plan(counts_ok);
        if (counts_ok) {
            for (int rank = 0; rank < 2; ++rank) {
                for (int i = 0; i < expected.split.count[rank]; ++i) {
                    const int row = expected.split.rows[rank][i];
                    const int lane = lane_for_row(batch, row);
                    require_plan(lane >= 0);
                    if (lane >= 0) {
                        require_plan(static_cast<int>(
                            (expected.split.owner_mask >> lane) & 1u) == rank);
                    }
                }
            }
        }

        unsigned long long base_seq = 0;
        NC_CUDA_CHECK(cudaMemcpy(&base_seq, d_seq, sizeof(base_seq),
                                 cudaMemcpyDeviceToHost));
        const uint64_t seq = static_cast<uint64_t>(base_seq) + 1ULL;
        const int slot = static_cast<int>(seq % RDMA_SLOTS);
        const int peer = 1 - ch.rank;
        uint32_t nbytes = 0;
        bool dual = false;
        if (counts_ok) {
            nbytes = static_cast<uint32_t>(
                static_cast<size_t>(expected.split.xfer_rows) * ROW_BYTES);
            dual = ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes;
        }
        require_plan(dual == want_dual && nbytes <= RDMA_P2P_PUSH_CAP);
        require_plan(ch.src[slot][ch.rank] != nullptr &&
                     ch.p2p_peer_rx[slot] != nullptr && ch.p2p_rx[slot] != nullptr &&
                     ch.p2p_rx[slot] != ch.src[slot][peer] &&
                     ch.post[slot] != nullptr && ch.peer_wait[slot][peer] != nullptr &&
                     ch.wait[slot][peer][0] != nullptr &&
                     (!dual || ch.wait[slot][peer][1] != nullptr));
        if (plan_errs != 0) {
            check_pass(label, false, static_cast<double>(plan_errs), "errors");
            return;
        }

        std::vector<int32_t> full(RDMA_ROW_CAP * DSA_SS_GPU_TOPK);
        for (int row = 0; row < RDMA_ROW_CAP; ++row) {
            for (int k = 0; k < DSA_SS_GPU_TOPK; ++k) {
                full[static_cast<size_t>(row) * DSA_SS_GPU_TOPK + k] =
                    70000 + row * 1000003 + k * 17;
            }
        }
        auto put_input_row = [&](std::vector<int32_t>& dst, int row) {
            std::memcpy(dst.data() + 4 + static_cast<size_t>(row) * DSA_SS_GPU_TOPK,
                        full.data() + static_cast<size_t>(row) * DSA_SS_GPU_TOPK,
                        ROW_BYTES);
        };
        auto put_stage_row = [&](std::vector<uint8_t>& dst, int compact_row,
                                 int global_row) {
            int32_t* out = reinterpret_cast<int32_t*>(
                dst.data() + 16 + static_cast<size_t>(compact_row) * ROW_BYTES);
            if (global_row >= 0) {
                std::memcpy(out, full.data() +
                    static_cast<size_t>(global_row) * DSA_SS_GPU_TOPK, ROW_BYTES);
            } else {
                std::fill_n(out, DSA_SS_GPU_TOPK, -1);
            }
        };

        const int32_t sentinel = static_cast<int32_t>(DSA_SS_GPU_SENTINEL);
        std::vector<int32_t> input(IDX_INTS, sentinel);
        for (int i = 0; i < expected.split.count[0]; ++i) {
            put_input_row(input, expected.split.rows[0][i]);
        }
        std::vector<int32_t> input_expected = input;
        for (int i = 0; i < expected.split.count[1]; ++i) {
            put_input_row(input_expected, expected.split.rows[1][i]);
        }

        std::vector<uint8_t> local_initial(STAGE_BYTES, 0xA5);
        std::vector<uint8_t> local_expected = local_initial;
        std::vector<uint8_t> peer_expected(STAGE_BYTES, 0xA5);
        const std::vector<uint8_t> fallback_expected(STAGE_BYTES, 0xA5);
        const std::vector<uint8_t> push_initial(STAGE_BYTES, 0xA5);
        for (int r = 0; r < expected.split.xfer_rows; ++r) {
            // Rank 0 has two real rows in both cases; all remaining outgoing
            // rows are pack padding.  Peer count==xfer, so every incoming row
            // is a real native-int32 row (not unpack padding).
            put_stage_row(local_expected, r,
                          r < expected.split.count[0] ? expected.split.rows[0][r] : -1);
            put_stage_row(peer_expected, r,
                          r < expected.split.count[1] ? expected.split.rows[1][r] : -1);
        }
        const std::vector<uint8_t> push_expected = local_expected;

        NC_CUDA_CHECK(cudaMemcpy(d_rdma_store, input.data(),
                                 IDX_INTS * sizeof(int32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_local_store[slot], local_initial.data(), STAGE_BYTES,
                                 cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_peer_store[slot], peer_expected.data(), STAGE_BYTES,
                                 cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_fallback_peer_store[slot], fallback_expected.data(),
                                 STAGE_BYTES, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(d_push_store[slot], push_initial.data(), STAGE_BYTES,
                                 cudaMemcpyHostToDevice));

        RdmaFlag wait_flag{};
        std::memset(&wait_flag, 0, sizeof(wait_flag));
        wait_flag.seq = seq;
        NC_CUDA_CHECK(cudaMemcpy(ch.wait[slot][peer][0], &wait_flag, sizeof(wait_flag),
                                 cudaMemcpyHostToDevice));
        wait_flag.seq = dual ? seq : ~0ULL;
        NC_CUDA_CHECK(cudaMemcpy(ch.wait[slot][peer][1], &wait_flag, sizeof(wait_flag),
                                 cudaMemcpyHostToDevice));

        launch_rdma_dsa_lane_topk_allgather(ch, d_sb, &d_plan->split,
                                            d_rdma_topk, DSA_SS_GPU_TOPK, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        DsaSharedSplitSlot actual_plan{};
        std::vector<int32_t> actual_input(IDX_INTS);
        std::vector<uint8_t> actual_local(STAGE_BYTES), actual_peer(STAGE_BYTES);
        std::vector<uint8_t> actual_fallback(STAGE_BYTES), actual_push(STAGE_BYTES);
        NC_CUDA_CHECK(cudaMemcpy(&actual_plan, d_plan, sizeof(actual_plan),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(actual_input.data(), d_rdma_store,
                                 IDX_INTS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(actual_local.data(), d_local_store[slot], STAGE_BYTES,
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(actual_peer.data(), d_peer_store[slot], STAGE_BYTES,
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(actual_fallback.data(), d_fallback_peer_store[slot],
                                 STAGE_BYTES, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(actual_push.data(), d_push_store[slot], STAGE_BYTES,
                                 cudaMemcpyDeviceToHost));
        unsigned long long actual_seq = 0;
        unsigned int actual_arrive = 1, actual_depart = 1;
        RdmaFlag actual_post{}, actual_peer_wait{};
        NC_CUDA_CHECK(cudaMemcpy(&actual_seq, d_seq, sizeof(actual_seq),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&actual_arrive, d_arrive, sizeof(actual_arrive),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&actual_depart, d_depart, sizeof(actual_depart),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&actual_post, d_post[slot], sizeof(actual_post),
                                 cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(&actual_peer_wait, d_peer_wait[slot][peer],
                                 sizeof(actual_peer_wait), cudaMemcpyDeviceToHost));

        int errs = actual_seq == seq && actual_arrive == 0 && actual_depart == 0 ? 0 : 1;
        if (dsa_shared_split_gpu_slot_diffs(actual_plan, expected) != 0) ++errs;
        if (actual_input != input_expected) ++errs;
        if (actual_local != local_expected) ++errs;
        if (actual_push != push_expected) ++errs;
        if (actual_peer != peer_expected) ++errs;
        if (actual_fallback != fallback_expected) ++errs;
        RdmaFlag direct_flag{};
        std::memset(&direct_flag, 0, sizeof(direct_flag));
        direct_flag.seq = seq;
        if (std::memcmp(&actual_post, &direct_flag, sizeof(actual_post)) != 0 ||
            actual_post.nbytes != 0 || actual_post.op != 0) ++errs;
        if (std::memcmp(&actual_peer_wait, &direct_flag, sizeof(actual_peer_wait)) != 0 ||
            actual_peer_wait.seq != seq) ++errs;
        check_pass(label, errs == 0, static_cast<double>(errs), "errors");
    };

    run_direct_p2p(make_direct_batch(3, 2), 1, 2, 3, 3, false,
                   "DSA shared-split direct P2P single-rail rows(3,2): one pack pad row");
    run_direct_p2p(make_direct_batch(5, 2), 2, 2, 5, 5, true,
                   "DSA shared-split direct P2P dual-rail rows(5,2): three pack pad rows");

    // Restore the original invalid fixture's private pages and publish the
    // managed writes before rebuilding the pre-existing production sequence.
    set_pages(false);
    // Rebuild immediately before the exact production-style sequence.
    reset_rdma();
    const bool sequence_host_ok = prepare_eager(invalid, 0, true);
    NC_CUDA_CHECK(cudaMemsetAsync(d_sc_test, 0xA5, SCORE_BYTES, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(d_tk_test, 0xA5, TOPK_BYTES, stream));
    launch_score(invalid, 0, d_sc_test, d_tk_test, true);
    launch_rdma_dsa_lane_topk_allgather(ch, d_sb, &d_plan->split,
                                        d_rdma_topk, DSA_SS_GPU_TOPK, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    const DsaSharedSplitSlot sequence_plan = copy_plan();
    const bool sequence_ok = sequence_host_ok && invalid_host_ok &&
        invalid_plan.split.valid == 0 && sequence_plan.split.valid == 0 &&
        dsa_shared_split_gpu_zero_bytes(&sequence_plan.shared, sizeof(sequence_plan.shared)) &&
        dsa_shared_split_gpu_zero_bytes(&sequence_plan.hints, sizeof(sequence_plan.hints)) &&
        rdma_state_ok() && rdma_input_ok();
    check_pass("DSA shared-split invalid split prepare/score/RDMA sequence is a safe no-op",
               sequence_ok, sequence_ok ? 0.0 : 1.0, "errors");

    cudaFree(d_rdma_store);
    cudaFree(d_seq);
    cudaFree(d_ready);
    cudaFree(d_arrive);
    cudaFree(d_depart);
    for (int sl = 0; sl < RDMA_SLOTS; ++sl) {
        cudaFree(d_local_store[sl]);
        cudaFree(d_peer_store[sl]);
        cudaFree(d_fallback_peer_store[sl]);
        cudaFree(d_push_store[sl]);
        cudaFree(d_post[sl]);
        for (int r = 0; r < 2; ++r) {
            cudaFree(d_peer_wait[sl][r]);
            for (int rail = 0; rail < 2; ++rail) cudaFree(d_wait[sl][r][rail]);
        }
    }

    // (6) Optional measurements only.  A = wide owner, B = composed shared8.
    // Every sample is preceded by a device-reported-L2-sized full-line write;
    // the flush is outside the event interval.  No ratio or throughput is
    // computed or printed.
    if (run_bench) {
        SmqaLaneBatch bench_batch = baseline;
        set_pages(true);
        const bool bench_host_ok = prepare_eager(bench_batch, 0, true);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        const DsaSharedSplitSlot bench_plan = copy_plan();
        const bool bench_plan_ok = bench_host_ok && bench_plan.split.valid == 1 &&
            bench_plan.shared.use_shared == 1;
        check_pass("DSA shared-split timing fixture has a valid composed shared plan",
                   bench_plan_ok, bench_plan_ok ? 0.0 : 1.0, "errors");
        if (bench_plan_ok) {
            int dev = 0;
            int l2_bytes = 0;
            NC_CUDA_CHECK(cudaGetDevice(&dev));
            NC_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
            const bool l2_ok = l2_bytes > 0;
            check_pass("DSA shared-split device-reported L2 flush size is available",
                       l2_ok, static_cast<double>(l2_bytes), "bytes");
            if (l2_ok) {
                const size_t flush_bytes = static_cast<size_t>(l2_bytes);
                uint8_t* d_flush = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
                cudaEvent_t begin = nullptr;
                cudaEvent_t end = nullptr;
                NC_CUDA_CHECK(cudaEventCreate(&begin));
                NC_CUDA_CHECK(cudaEventCreate(&end));
                const size_t lines = (flush_bytes + 127u) >> 7;
                int blocks = static_cast<int>(std::min<size_t>(4096, (lines + 255u) / 256u));
                if (blocks < 1) blocks = 1;
                std::printf("  [DSA shared-split cold-L2] device_reported_l2=%d bytes "
                            "flush_bytes=%zu order=A,B,B,A "
                            "A=wide-owner B=shared8-composed\n",
                            l2_bytes, flush_bytes);
                bool timing_ok = true;
                for (int sample = 0; sample < 4; ++sample) {
                    const bool composed = sample == 1 || sample == 2;
                    dsa_shared_split_gpu_l2_flush_kernel<<<blocks, 256, 0, stream>>>(
                        d_flush, flush_bytes, static_cast<uint8_t>(0x31 + sample));
                    NC_CUDA_CHECK(cudaEventRecord(begin, stream));
                    if (composed) {
                        launch_score(bench_batch, 0, d_sc_test, d_tk_test, true);
                    } else {
                        launch_score(bench_batch, 0, d_sc_ref, d_tk_ref, false);
                    }
                    NC_CUDA_CHECK(cudaEventRecord(end, stream));
                    NC_CUDA_CHECK(cudaEventSynchronize(end));
                    float ms = 0.0f;
                    NC_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
                    timing_ok = timing_ok && std::isfinite(ms) && ms >= 0.0f;
                    std::printf("  [DSA shared-split cold-L2 sample] index=%d path=%c ms=%.6f\n",
                                sample, composed ? 'B' : 'A', ms);
                }
                check_pass("DSA shared-split cold-L2 A/B/B/A measurements captured",
                           timing_ok, timing_ok ? 0.0 : 1.0, "timing_errors");
                NC_CUDA_CHECK(cudaEventDestroy(begin));
                NC_CUDA_CHECK(cudaEventDestroy(end));
                cudaFree(d_flush);
            }
        }
    }

    cudaFree(d_idx);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_sc_ref);
    cudaFree(d_sc_test);
    cudaFree(d_tk_ref);
    cudaFree(d_tk_test);
    cudaFree(d_sb);
    cudaFree(d_plan);
    cudaFree(pt);
}

} // namespace
