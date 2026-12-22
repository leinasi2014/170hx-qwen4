#include "core/host/convert.h"
#include "core/host/perf.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "l0_common.h"
#include "models/common/dflash2.h"
#include "dflash2_oracle.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;
using namespace seppia::test::l0;

std::vector<double> to_f64(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

void test_grouped_conv(GpuContext& ctx) {
    Rng rng(101);
    const int tokens = 8;
    const int hidden = 2304;
    const int block_size = 8;
    const int taps = 2;
    const int group_size = 16;
    const int num_groups = hidden / group_size;
    const int delta_stride = 2 * taps * num_groups;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.25);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> d_dev(to_bf16(d_f));
    DeviceArray<uint16_t> b_dev(to_bf16(b_f));
    DeviceArray<uint16_t> out_dev(tokens * hidden);

    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
                          reinterpret_cast<__nv_bfloat16*>(out_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, 0, false, ctx.stream.get());
    ctx.sync();

    const auto x_d = to_f64(x_f);
    const auto d_d = to_f64(d_f);
    const auto b0_d = to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden));
    const auto ref0 = grouped_conv_ref(x_d, d_d, b0_d, tokens, hidden, block_size, taps, group_size,
                                       delta_stride, 0);
    OracleCheck chk0{"dflash2_grouped_conv_side0", 1e-2, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk0(bf16_download(out_dev), ref0));

    DeviceArray<uint16_t> res_dev(to_bf16(res_f));
    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()) +
                              static_cast<std::size_t>(taps) * hidden,
                          reinterpret_cast<__nv_bfloat16*>(res_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, taps * num_groups, true,
                          ctx.stream.get());
    ctx.sync();

    const auto b1_d = to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end()));
    auto ref1 = grouped_conv_ref(x_d, d_d, b1_d, tokens, hidden, block_size, taps, group_size,
                                 delta_stride, taps * num_groups);
    for (std::size_t i = 0; i < ref1.size(); ++i) {
        ref1[i] = static_cast<double>(res_f[i]) + ref1[i];
    }
    OracleCheck chk1{"dflash2_grouped_conv_side1_add", 1.5e-2, 1.5e-2, 1.0};
    SEPPIA_TEST_CHECK(chk1(bf16_download(res_dev), ref1));
}

void run_block_attn_case(GpuContext& ctx, int q_heads, int kv_heads, int head_dim,
                         int64_t prefix_len, int ring_slots, int sliding_window, bool is_causal,
                         uint64_t seed, const char* label, double max_abs_tol = 1.5e-2) {
    Rng rng(seed);
    const int block_size = 8;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;

    const auto q_f = randn_bf16(rng, block_size * q_dim, 0.35);
    const auto kb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto vb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto kr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);
    const auto vr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);

    DeviceArray<uint16_t> q_dev(to_bf16(q_f));
    DeviceArray<uint16_t> kb_dev(to_bf16(kb_f));
    DeviceArray<uint16_t> vb_dev(to_bf16(vb_f));
    DeviceArray<uint16_t> kr_dev(to_bf16(kr_f));
    DeviceArray<uint16_t> vr_dev(to_bf16(vr_f));
    DeviceArray<uint16_t> out_dev(block_size * q_dim);
    DeviceArray<int64_t> pos_dev(std::vector<int64_t>{prefix_len});

    dflash2::kernels::block_attention(
        reinterpret_cast<const __nv_bfloat16*>(q_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kr_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vr_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(out_dev.get()), block_size, q_heads, kv_heads, head_dim,
        pos_dev.get(), 0, ring_slots, sliding_window, is_causal, ctx.stream.get());
    ctx.sync();

    const auto ref =
        block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), to_f64(kr_f), to_f64(vr_f),
                            block_size, q_heads, kv_heads, head_dim, prefix_len, ring_slots,
                            sliding_window, is_causal);
    const auto got = bf16_download(out_dev);
    OracleCheck chk{label, max_abs_tol, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk(got, ref));
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    SEPPIA_TEST_CHECK(max_abs < max_abs_tol);
}

void test_block_attention(GpuContext& ctx) {
    run_block_attn_case(ctx, 32, 8, 128, 0, 256, 256, false, 201, "dflash2_attn_d128_empty");
    run_block_attn_case(ctx, 32, 8, 128, 73, 256, 256, false, 202, "dflash2_attn_d128_mid");
    run_block_attn_case(ctx, 32, 8, 128, 619, 256, 256, false, 203, "dflash2_attn_d128_wrap");
    run_block_attn_case(ctx, 32, 8, 64, 150, 128, 128, false, 204, "dflash2_attn_d64_wrap");
    run_block_attn_case(ctx, 32, 8, 128, 0, 256, 256, true, 205, "dflash2_attn_d128_causal_empty");
    run_block_attn_case(ctx, 32, 8, 128, 619, 256, 256, true, 206, "dflash2_attn_d128_causal_wrap");
    run_block_attn_case(ctx, 16, 2, 128, 0, 2048, 2048, false, 207, "dflash2_attn_q16kv2_w2048_p0",
                        1e-2);
    run_block_attn_case(ctx, 16, 2, 128, 256, 2048, 2048, false, 208,
                        "dflash2_attn_q16kv2_w2048_p256", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 2048, 2048, 2048, false, 209,
                        "dflash2_attn_q16kv2_w2048_p2048", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 4096, 2048, 2048, false, 210,
                        "dflash2_attn_q16kv2_w2048_p4096", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 2048, 2048, 2048, true, 211,
                        "dflash2_attn_q16kv2_w2048_causal", 1e-3);
}

void test_topk_candidates(GpuContext& ctx) {
    Rng rng(301);
    const int rows = 7;
    const int valid_vocab = 200058;
    const int row_stride = 200064;
    const int top_k = 16;

    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < valid_vocab; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] =
                static_cast<float>(rng.normal() * 4.0);
        }
        logits[static_cast<std::size_t>(r) * row_stride + 100] = 25.0f;
        logits[static_cast<std::size_t>(r) * row_stride + 50000] = 25.0f;
        for (int c = valid_vocab; c < row_stride; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] = 1e6f;
        }
    }

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(rows) * top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(rows) * top_k);

    dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f, 0.0f,
                             stage_vals.get(), stage_ids.get(), cand_ids.get(), unary_logits.get(),
                             ctx.stream.get());
    ctx.sync();

    const auto got_ids = cand_ids.download();
    const auto got_vals = unary_logits.download();

    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row_p = logits.data() + static_cast<std::size_t>(r) * row_stride;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [row_p](int32_t a, int32_t b) {
                              if (row_p[a] != row_p[b]) return row_p[a] > row_p[b];
                              return a < b;
                          });
        for (int k = 0; k < top_k; ++k) {
            const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
            SEPPIA_TEST_CHECK(got_ids[idx] < valid_vocab);
            SEPPIA_TEST_EQ(got_ids[idx], order[static_cast<std::size_t>(k)]);
            SEPPIA_TEST_NEAR(got_vals[idx], row_p[order[static_cast<std::size_t>(k)]], 1e-6);
        }
    }
}

void test_topk_nan_safety(GpuContext& ctx) {
    Rng rng(309);
    const int rows = 3;
    const int valid_vocab = 4096;
    const int row_stride = 4096;
    const int top_k = 16;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int c = 0; c < valid_vocab; ++c) {
        logits[static_cast<std::size_t>(c)] = static_cast<float>(rng.normal() * 3.0);
    }
    logits[0] = qnan;
    logits[1] = qnan;
    logits[256] = qnan;
    logits[1024] = qnan;
    logits[17] = 50.0f;
    logits[1025] = 50.0f;

    std::fill(logits.begin() + row_stride, logits.begin() + 2 * row_stride, qnan);

    float* row2 = logits.data() + static_cast<std::size_t>(2) * row_stride;
    std::fill(row2, row2 + valid_vocab, ninf);
    row2[0] = qnan;
    row2[10] = -0.0f;
    row2[20] = +0.0f;
    row2[30] = pinf;
    row2[40] = -0.0f;

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(rows) * top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(rows) * top_k);

    dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f,
                                      0.0f, stage_vals.get(), stage_ids.get(), cand_ids.get(),
                                      unary_logits.get(), ctx.stream.get());
    ctx.sync();

    const auto got_ids = cand_ids.download();
    const auto got_vals = unary_logits.download();

    {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row0 = logits.data();
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [row0, ninf](int32_t a, int32_t b) {
                              const float va = std::isnan(row0[a]) ? ninf : row0[a];
                              const float vb = std::isnan(row0[b]) ? ninf : row0[b];
                              if (va != vb) return va > vb;
                              return a < b;
                          });
        for (int k = 0; k < top_k; ++k) {
            SEPPIA_TEST_CHECK(got_ids[k] >= 0 && got_ids[k] < valid_vocab);
            SEPPIA_TEST_EQ(got_ids[k], order[static_cast<std::size_t>(k)]);
            SEPPIA_TEST_CHECK(!std::isnan(got_vals[k]));
        }
    }

    for (int k = 0; k < top_k; ++k) {
        const std::size_t idx = static_cast<std::size_t>(top_k + k);
        SEPPIA_TEST_EQ(got_ids[idx], k);
        SEPPIA_TEST_CHECK(!std::isnan(got_vals[idx]));
    }

    {
        const std::size_t base = static_cast<std::size_t>(2 * top_k);
        SEPPIA_TEST_EQ(got_ids[base + 0], 30);
        SEPPIA_TEST_EQ(got_ids[base + 1], 10);
        SEPPIA_TEST_EQ(got_ids[base + 2], 20);
        SEPPIA_TEST_EQ(got_ids[base + 3], 40);
        for (int k = 0; k < top_k; ++k) {
            SEPPIA_TEST_CHECK(got_ids[base + k] >= 0 && got_ids[base + k] < valid_vocab);
            SEPPIA_TEST_CHECK(!std::isnan(got_vals[base + k]));
        }
    }
}

void run_gemv_topk_case(GpuContext& ctx, const DeviceArray<uint16_t>& x_dev,
                        const weights::Dense& w, int m, int k, int valid_vocab, int top_k,
                        float output_multiplier, float pre_softcap) {
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
    DeviceArray<float> fused_stage_vals(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_stage_ids(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> fused_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w, valid_vocab, top_k,
                                      fused_stage_vals.get(), fused_stage_ids.get(), ctx.facts,
                                      ctx.paths, ctx.stream.get());
    dflash2::kernels::topk_merge(fused_stage_vals.get(), fused_stage_ids.get(), m, n_blocks, top_k,
                                 output_multiplier, pre_softcap, fused_ids.get(), fused_vals.get(),
                                 ctx.stream.get());

    DeviceArray<float> logits_dev(static_cast<std::size_t>(m) * w.rows);
    DeviceArray<float> ref_stage_vals(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_stage_ids(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> ref_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv(x_dev.get(), m, k, w, logits_dev.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
    dflash2::kernels::topk_candidates(logits_dev.get(), m, valid_vocab, w.rows, top_k,
                                      output_multiplier, pre_softcap, ref_stage_vals.get(),
                                      ref_stage_ids.get(), ref_ids.get(), ref_vals.get(),
                                      ctx.stream.get());
    ctx.sync();

    const auto got_ids = fused_ids.download();
    const auto exp_ids = ref_ids.download();
    const auto got_vals = fused_vals.download();
    const auto exp_vals = ref_vals.download();
    for (std::size_t i = 0; i < got_ids.size(); ++i) {
        SEPPIA_TEST_CHECK(got_ids[i] >= 0 && got_ids[i] < valid_vocab);
        SEPPIA_TEST_EQ(got_ids[i], exp_ids[i]);
        SEPPIA_TEST_NEAR(got_vals[i], exp_vals[i], 1e-4);
    }
}

void test_gemv_topk(GpuContext& ctx) {
    Rng rng(351);
    const int m = 7;
    const int k = 2304;
    const int padded_vocab = 4224;
    const int valid_vocab = 4150;
    const int top_k = 16;

    const auto x_f = randn_bf16(rng, m * k, 0.3);
    auto w_f = randn_bf16(rng, padded_vocab * k, 0.25);
    for (int r = valid_vocab; r < padded_vocab; ++r) {
        for (int c = 0; c < k; ++c) {
            w_f[static_cast<std::size_t>(r) * k + c] = (r % 2 == 0) ? 8.0f : -8.0f;
        }
    }

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    const weights::Dense w_bf16{w_bf16_dev.get(), nullptr, nullptr, nullptr, padded_vocab, k, 0,
                                weights::DenseFormat::bf16};

    DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_i8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), padded_vocab, k, w_i8_q.get(),
                                               w_i8_s.get(), ctx.stream.get());
    const weights::Dense w_i8{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                              weights::DenseFormat::int8};

    DeviceArray<uint8_t> w_fp8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_fp8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_fp8_rows(w_bf16_dev.get(), padded_vocab, k, w_fp8_q.get(),
                                              w_fp8_s.get(), ctx.stream.get());
    const weights::Dense w_fp8{w_fp8_q.get(), w_fp8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                               weights::DenseFormat::fp8};

    for (float cap : {0.0f, 30.0f}) {
        run_gemv_topk_case(ctx, x_dev, w_bf16, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_i8, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_fp8, m, k, valid_vocab, top_k, 1.0f, cap);
    }
}

void test_gemv_topk_q8_split(GpuContext& ctx) {
    Rng rng(359);
    const int k = 2048;
    const int nblocks = k / 32;
    const int padded_vocab = 4224;
    const int valid_vocab = 4150;

    std::vector<uint8_t> h_qs(static_cast<std::size_t>(padded_vocab) * k);
    std::vector<uint16_t> h_ds(static_cast<std::size_t>(padded_vocab) * nblocks);
    for (int r = 0; r < padded_vocab; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const float scale =
                (r >= valid_vocab) ? 0.5f : static_cast<float>(0.01 + 0.03 * rng.uniform());
            h_ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(scale);
            for (int j = 0; j < 32; ++j) {
                const int q =
                    (r >= valid_vocab)
                        ? ((r % 2 == 0) ? 120 : -120)
                        : std::clamp(static_cast<int>(std::nearbyint(40.0 * rng.normal())), -127,
                                     127);
                h_qs[static_cast<std::size_t>(r) * k + b * 32 + j] =
                    static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    DeviceArray<uint8_t> d_qs(h_qs);
    DeviceArray<uint16_t> d_ds(h_ds);
    const weights::Dense w_q8{d_qs.get(), d_ds.get(), nullptr, nullptr, padded_vocab, k, 32,
                              weights::DenseFormat::q8_0};
    weights::Dense w_packed = w_q8;
    w_packed.scales = nullptr;
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_q8, 7, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_q8, 1, 1));
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_packed, 7, 16));

    for (const int m : {1, 4, 7, 8}) {
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(m) * k, 0.35);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        for (const int top_k : {1, 16}) {
            run_gemv_topk_case(ctx, x_dev, w_q8, m, k, valid_vocab, top_k, 1.0f, 0.0f);
        }

        const int32_t row_off = 75968;
        std::vector<uint32_t> pen_state(static_cast<std::size_t>(valid_vocab), 0u);
        for (int v = 0; v < valid_vocab; v += 3) pen_state[static_cast<std::size_t>(v)] = 0x80000000u;
        for (int v = 0; v < valid_vocab; v += 7) pen_state[static_cast<std::size_t>(v)] |= 2u;
        std::vector<int32_t> draft_toks(static_cast<std::size_t>(std::max(1, m - 1)), -1);
        for (int i = 0; i < m - 1; ++i) draft_toks[static_cast<std::size_t>(i)] = row_off + (i * 19 + 5);
        const float rep = 1.3f;
        const float inv_rep = 1.0f / rep;
        const float freq = 0.25f;
        const float pres = 0.4f;
        const std::vector<float> pen_cfg{rep, inv_rep, freq, pres};

        DeviceArray<uint32_t> d_pen_state(pen_state);
        DeviceArray<int32_t> d_draft(draft_toks);
        DeviceArray<float> d_pen_cfg(pen_cfg);

        const int nb = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
        DeviceArray<float> sv(static_cast<std::size_t>(m) * nb);
        DeviceArray<int32_t> si(static_cast<std::size_t>(m) * nb);
        DeviceArray<int32_t> got_id(static_cast<std::size_t>(m));
        DeviceArray<float> got_val(static_cast<std::size_t>(m));

        seppia::kernels::dense::GemvTopkPenalty pen{};
        pen.state = d_pen_state.get();
        pen.draft_tokens = (m > 1) ? d_draft.get() : nullptr;
        pen.params_dev = d_pen_cfg.get();
        seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w_q8, valid_vocab, 1, sv.get(),
                                          si.get(), ctx.facts, ctx.paths, ctx.stream.get(), row_off,
                                          &pen);
        dflash2::kernels::topk_merge(sv.get(), si.get(), m, nb, 1, 1.0f, 0.0f, got_id.get(),
                                     got_val.get(), ctx.stream.get());

        DeviceArray<float> logits_dev(static_cast<std::size_t>(m) * padded_vocab);
        seppia::kernels::dense::gemv(x_dev.get(), m, k, w_q8, logits_dev.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto h_logits = logits_dev.download();
        const auto h_got_id = got_id.download();
        const auto h_got_val = got_val.download();
        for (int r = 0; r < m; ++r) {
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_id = 0x7FFFFFFF;
            for (int lv = 0; lv < valid_vocab; ++lv) {
                const int32_t gv = row_off + lv;
                float x = h_logits[static_cast<std::size_t>(r) * padded_vocab + lv];
                const uint32_t st = pen_state[static_cast<std::size_t>(lv)];
                const bool in_p = (st & 0x80000000u) != 0u;
                uint32_t gc = st & 0x7FFFFFFFu;
                for (int j = 0; j < r; ++j) {
                    if (draft_toks[static_cast<std::size_t>(j)] == gv) ++gc;
                }
                if (in_p || gc > 0u) {
                    x = (x > 0.0f) ? (x * inv_rep) : (x * rep);
                    if (gc > 0u) x -= pres + freq * static_cast<float>(gc);
                }
                if (x > best_v || (x == best_v && gv < best_id)) {
                    best_v = x;
                    best_id = gv;
                }
            }
            SEPPIA_TEST_EQ(h_got_id[static_cast<std::size_t>(r)], best_id);
            SEPPIA_TEST_NEAR(h_got_val[static_cast<std::size_t>(r)], best_v, 1e-5);
        }
    }
}

void test_topk_partial_valid_lt_k(GpuContext& ctx) {
    constexpr int k_rows = 4;
    constexpr int k_valid = 3;
    constexpr int k_top_k = 16;
    constexpr int k_stride = 64;

    std::vector<float> logits(static_cast<std::size_t>(k_rows) * k_stride, 1e6f);
    const std::array<std::array<float, k_valid>, k_rows> row_vals = {{
        {{-2.5f, 4.25f, 1.0f}},
        {{3.5f, -1.0f, 3.5f}},
        {{-100.0f, -50.0f, -25.0f}},
        {{0.0f, 12.5f, -0.5f}},
    }};
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_valid; ++c) {
            logits[static_cast<std::size_t>(r) * k_stride + c] =
                row_vals[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
        }
    }

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(k_rows) * k_topk_chunks * k_top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(k_rows) * k_topk_chunks * k_top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(k_rows) * k_top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(k_rows) * k_top_k);

    for (const float cap : {0.0f, 30.0f}) {
        dflash2::kernels::topk_candidates(logits_dev.get(), k_rows, k_valid, k_stride, k_top_k,
                                          1.0f, cap, stage_vals.get(), stage_ids.get(),
                                          cand_ids.get(), unary_logits.get(), ctx.stream.get());
        ctx.sync();
        const auto got_ids = cand_ids.download();
        const auto got_vals = unary_logits.download();
        for (int r = 0; r < k_rows; ++r) {
            std::array<int32_t, k_valid> order = {0, 1, 2};
            const float* row_p = logits.data() + static_cast<std::size_t>(r) * k_stride;
            std::sort(order.begin(), order.end(), [row_p](int32_t a, int32_t b) {
                if (row_p[a] != row_p[b]) return row_p[a] > row_p[b];
                return a < b;
            });
            for (int k = 0; k < k_valid; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * k_top_k + k;
                const int32_t id = order[static_cast<std::size_t>(k)];
                const float exp_v =
                    (cap > 0.0f) ? (cap * std::tanh(row_p[id] / cap)) : row_p[id];
                SEPPIA_TEST_EQ(got_ids[idx], id);
                SEPPIA_TEST_NEAR(got_vals[idx], exp_v, 1e-4);
            }
            for (int k = k_valid; k < k_top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * k_top_k + k;
                SEPPIA_TEST_EQ(got_ids[idx], 0x7FFFFFFF);
                SEPPIA_TEST_CHECK(std::isinf(got_vals[idx]) && got_vals[idx] < 0.0f);
            }
        }
    }

    Rng rng(367);
    constexpr int k_cols = 2048;
    constexpr int k_padded = 64;
    constexpr int32_t k_row_off = 4096;
    const auto x_f = randn_bf16(rng, k_rows * k_cols, 0.35);
    DeviceArray<uint16_t> x_dev(to_bf16(x_f));

    auto check_partial_gemv_topk = [&](const weights::Dense& w) {
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w, k_rows, k_top_k));
        const int nb = seppia::kernels::dense::gemv_topk_blocks(k_valid);
        SEPPIA_TEST_EQ(nb, 1);
        DeviceArray<float> sv(static_cast<std::size_t>(k_rows) * nb * k_top_k);
        DeviceArray<int32_t> si(static_cast<std::size_t>(k_rows) * nb * k_top_k);
        DeviceArray<int32_t> cids(static_cast<std::size_t>(k_rows) * k_top_k);
        DeviceArray<float> cvals(static_cast<std::size_t>(k_rows) * k_top_k);
        DeviceArray<float> ref_dev(static_cast<std::size_t>(k_rows) * w.rows);

        seppia::kernels::dense::gemv_topk(x_dev.get(), k_rows, k_cols, w, k_valid, k_top_k,
                                          sv.get(), si.get(), ctx.facts, ctx.paths,
                                          ctx.stream.get(), k_row_off, nullptr);
        dflash2::kernels::topk_merge(sv.get(), si.get(), k_rows, nb, k_top_k, 1.0f, 0.0f,
                                     cids.get(), cvals.get(), ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), k_rows, k_cols, w, ref_dev.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto h_sv = sv.download();
        const auto h_si = si.download();
        const auto h_ids = cids.download();
        const auto h_vals = cvals.download();
        const auto h_ref = ref_dev.download();
        for (int r = 0; r < k_rows; ++r) {
            std::array<int32_t, k_valid> order = {0, 1, 2};
            const float* ref_row = h_ref.data() + static_cast<std::size_t>(r) * w.rows;
            std::sort(order.begin(), order.end(), [ref_row](int32_t a, int32_t b) {
                if (ref_row[a] != ref_row[b]) return ref_row[a] > ref_row[b];
                return a < b;
            });
            for (int k = 0; k < k_valid; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * k_top_k + k;
                const int32_t exp_id = k_row_off + order[static_cast<std::size_t>(k)];
                const float exp_v = ref_row[order[static_cast<std::size_t>(k)]];
                SEPPIA_TEST_EQ(h_si[idx], exp_id);
                SEPPIA_TEST_NEAR(h_sv[idx], exp_v, 1e-4);
                SEPPIA_TEST_EQ(h_ids[idx], exp_id);
                SEPPIA_TEST_NEAR(h_vals[idx], exp_v, 1e-4);
            }
            for (int k = k_valid; k < k_top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * k_top_k + k;
                SEPPIA_TEST_EQ(h_si[idx], 0x7FFFFFFF);
                SEPPIA_TEST_CHECK(std::isinf(h_sv[idx]) && h_sv[idx] < 0.0f);
                SEPPIA_TEST_EQ(h_ids[idx], 0x7FFFFFFF);
                SEPPIA_TEST_CHECK(std::isinf(h_vals[idx]) && h_vals[idx] < 0.0f);
            }
        }
    };

    auto w_f = randn_bf16(rng, k_padded * k_cols, 0.25);
    const std::array<float, k_valid> row_scale = {0.25f, 0.7f, 1.3f};
    for (int r = 0; r < k_valid; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            w_f[static_cast<std::size_t>(r) * k_cols + c] *=
                row_scale[static_cast<std::size_t>(r)];
        }
    }
    for (int r = k_valid; r < k_padded; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            w_f[static_cast<std::size_t>(r) * k_cols + c] = (r % 2 == 0) ? 8.0f : -8.0f;
        }
    }

    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    const weights::Dense w_bf16{w_bf16_dev.get(), nullptr, nullptr, nullptr, k_padded, k_cols, 0,
                                weights::DenseFormat::bf16};
    check_partial_gemv_topk(w_bf16);

    DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(k_padded) * k_cols);
    DeviceArray<float> w_i8_s(static_cast<std::size_t>(k_padded));
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), k_padded, k_cols, w_i8_q.get(),
                                               w_i8_s.get(), ctx.stream.get());
    const weights::Dense w_i8{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, k_padded, k_cols, 0,
                              weights::DenseFormat::int8};
    check_partial_gemv_topk(w_i8);

    const int nblocks = k_cols / 32;
    std::vector<uint8_t> h_qs(static_cast<std::size_t>(k_padded) * k_cols);
    std::vector<uint16_t> h_ds(static_cast<std::size_t>(k_padded) * nblocks);
    const std::array<float, k_valid> q8_scales = {0.015f, 0.035f, 0.065f};
    for (int r = 0; r < k_padded; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const float sc = (r < k_valid) ? q8_scales[static_cast<std::size_t>(r)] : 0.5f;
            h_ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(sc);
            for (int j = 0; j < 32; ++j) {
                const int q =
                    (r < k_valid)
                        ? std::clamp(static_cast<int>(std::nearbyint(40.0 * rng.normal())), -127,
                                     127)
                        : ((r % 2 == 0) ? 120 : -120);
                h_qs[static_cast<std::size_t>(r) * k_cols + b * 32 + j] =
                    static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    DeviceArray<uint8_t> d_qs(h_qs);
    DeviceArray<uint16_t> d_ds(h_ds);
    const weights::Dense w_q8{d_qs.get(), d_ds.get(), nullptr, nullptr, k_padded, k_cols, 32,
                              weights::DenseFormat::q8_0};
    check_partial_gemv_topk(w_q8);
}

void test_gemv_dflash2_shapes(GpuContext& ctx) {
    Rng rng(361);
    const int m = 8;
    const int n = 256;
    for (int k : {4096, 6912}) {
        const auto x_f = randn_bf16(rng, m * k, 0.25);
        const auto w_f = randn_bf16(rng, n * k, 0.25);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<float> out_bf16(static_cast<std::size_t>(m) * n);
        const weights::Dense wb{w_dev.get(), nullptr, nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::bf16};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wb, out_bf16.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());

        DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(n) * k);
        DeviceArray<float> w_i8_s(static_cast<std::size_t>(n));
        DeviceArray<float> out_i8(static_cast<std::size_t>(m) * n);
        seppia::kernels::dense::quantize_int8_rows(w_dev.get(), n, k, w_i8_q.get(), w_i8_s.get(),
                                                   ctx.stream.get());
        const weights::Dense wi{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::int8};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wi, out_i8.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());
        ctx.sync();

        std::vector<double> ref(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        DeviceArray<uint16_t> w_i8_deq(static_cast<std::size_t>(n) * k);
        seppia::kernels::dense::dequant_rows(wi, w_i8_deq.get(), ctx.stream.get());
        ctx.sync();
        const auto w_i8_h = w_i8_deq.download();
        std::vector<float> w_i8_f(w_i8_h.size());
        for (std::size_t i = 0; i < w_i8_h.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(w_i8_h[i]) << 16;
            std::memcpy(&w_i8_f[i], &bits, sizeof(float));
        }
        std::vector<double> ref_i8(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_i8_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref_i8[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        OracleCheck chk_bf16{"dflash2_gemv_bf16", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_bf16(out_bf16.download(), ref));
        OracleCheck chk_i8{"dflash2_gemv_int8", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_i8(out_i8.download(), ref_i8));
    }
}

void test_selector_walk(GpuContext& ctx) {
    Rng rng(401);
    const int slots = 7;
    const int top_k = 16;
    const int rank = 256;
    const int vocab = 2048;
    const int32_t anchor = 42;

    std::vector<int32_t> cand_ids(static_cast<std::size_t>(slots) * top_k);
    for (int i = 0; i < slots * top_k; ++i) {
        cand_ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng.next() % vocab);
    }
    const auto unary_f = randn(rng, slots * top_k, 3.0);
    const auto h_f = randn_bf16(rng, slots * rank, 0.3);
    const auto pred_f = randn_bf16(rng, vocab * rank, 0.3);
    const auto succ_f = randn_bf16(rng, vocab * rank, 0.3);

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> unary_dev(unary_f);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_dev(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_dev(to_bf16(succ_f));
    DeviceArray<int32_t> out_toks(slots);
    DeviceArray<int32_t> out_cnt(1);
    DeviceArray<float> out_conf(slots);

    weights::Dense pred_bf16{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};
    weights::Dense succ_bf16{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f,
                           ctx.stream.get());
    ctx.sync();

    const auto ref_greedy = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f),
                                              to_f64(pred_f), to_f64(succ_f), anchor, slots, top_k,
                                              rank, 30.0, 0.0, 0);
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
    const auto conf_t0 = out_conf.download();
    for (int s = 0; s < slots; ++s) {
        double max_sc = ref_greedy.scores[static_cast<std::size_t>(s) * top_k];
        for (int c = 1; c < top_k; ++c) {
            max_sc = std::max(max_sc, ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c]);
        }
        double sum_p = 0.0;
        for (int c = 0; c < top_k; ++c) {
            sum_p += std::exp(ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c] - max_sc);
        }
        SEPPIA_TEST_NEAR(conf_t0[static_cast<std::size_t>(s)], 1.0 / sum_p, 1e-3);
    }

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.7f, nullptr, 1337, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f,
                           ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
    const auto conf_t07 = out_conf.download();
    for (int s = 0; s < slots; ++s) {
        double max_sc = ref_greedy.scores[static_cast<std::size_t>(s) * top_k];
        for (int c = 1; c < top_k; ++c) {
            max_sc = std::max(max_sc, ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c]);
        }
        double sum_p = 0.0;
        for (int c = 0; c < top_k; ++c) {
            sum_p += std::exp((ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c] - max_sc) / 0.7);
        }
        SEPPIA_TEST_NEAR(conf_t07[static_cast<std::size_t>(s)], 1.0 / sum_p, 1e-3);
    }

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.35f,
                           ctx.stream.get());
    ctx.sync();
    const auto conf_th = out_conf.download();
    {
        float cum = 1.0f;
        bool open = true;
        int want_cnt = 0;
        for (int s = 0; s < slots; ++s) {
            cum *= conf_t0[static_cast<std::size_t>(s)];
            const bool pass = open && (cum >= 0.35f);
            if (pass) {
                want_cnt = s + 1;
            } else {
                open = false;
            }
            const float want = (pass || s == 0) ? 1.0f : 0.0f;
            SEPPIA_TEST_EQ(conf_th[static_cast<std::size_t>(s)], want);
        }
        SEPPIA_TEST_EQ(out_cnt.download()[0], std::max(1, want_cnt));
    }

    {
        const DeviceArray<uint16_t> h_zero_dev(static_cast<std::size_t>(slots) * rank);
        const float logit_p75 = std::log(3.0f);
        std::vector<float> cum_unary(static_cast<std::size_t>(slots) * top_k, -100.0f);
        for (int s = 0; s < slots; ++s) {
            cum_unary[static_cast<std::size_t>(s) * top_k + 0] = logit_p75;
            cum_unary[static_cast<std::size_t>(s) * top_k + 1] = 0.0f;
        }
        const DeviceArray<float> cum_unary_dev(cum_unary);

        dflash2::kernels::selector_walk(cand_dev.get(), cum_unary_dev.get(),
                               reinterpret_cast<const __nv_bfloat16*>(h_zero_dev.get()), pred_bf16,
                               succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                               rank, 0.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.5f,
                               ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], 2);
        const auto cum_c0 = out_conf.download();
        for (int s = 0; s < slots; ++s) {
            SEPPIA_TEST_EQ(cum_c0[static_cast<std::size_t>(s)], s < 2 ? 1.0f : 0.0f);
        }

        dflash2::kernels::selector_walk(cand_dev.get(), cum_unary_dev.get(),
                               reinterpret_cast<const __nv_bfloat16*>(h_zero_dev.get()), pred_bf16,
                               succ_bf16, nullptr, anchor, nullptr, 0.5f, nullptr, 0, slots, top_k,
                               rank, 0.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.5f,
                               ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], 6);
        const auto cum_c05 = out_conf.download();
        for (int s = 0; s < slots; ++s) {
            SEPPIA_TEST_EQ(cum_c05[static_cast<std::size_t>(s)], s < 6 ? 1.0f : 0.0f);
        }

        dflash2::kernels::selector_walk(cand_dev.get(), cum_unary_dev.get(),
                               reinterpret_cast<const __nv_bfloat16*>(h_zero_dev.get()), pred_bf16,
                               succ_bf16, nullptr, anchor, nullptr, 2.0f, nullptr, 0, slots, top_k,
                               rank, 0.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.5f,
                               ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], 1);
        const auto cum_c2 = out_conf.download();
        for (int s = 0; s < slots; ++s) {
            SEPPIA_TEST_EQ(cum_c2[static_cast<std::size_t>(s)], s == 0 ? 1.0f : 0.0f);
        }

        std::vector<float> floor_unary(static_cast<std::size_t>(slots) * top_k, -100.0f);
        for (int c = 0; c < 4; ++c) floor_unary[static_cast<std::size_t>(c)] = 0.0f;
        for (int s = 1; s < slots; ++s) {
            floor_unary[static_cast<std::size_t>(s) * top_k + 0] = 20.0f;
        }
        const DeviceArray<float> floor_unary_dev(floor_unary);
        dflash2::kernels::selector_walk(cand_dev.get(), floor_unary_dev.get(),
                               reinterpret_cast<const __nv_bfloat16*>(h_zero_dev.get()), pred_bf16,
                               succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                               rank, 0.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.5f,
                               ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], 1);
        const auto floor_c = out_conf.download();
        for (int s = 0; s < slots; ++s) {
            SEPPIA_TEST_EQ(floor_c[static_cast<std::size_t>(s)], s == 0 ? 1.0f : 0.0f);
        }
    }

    DeviceArray<uint8_t> pred_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> pred_s(static_cast<std::size_t>(vocab));
    DeviceArray<uint8_t> succ_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> succ_s(static_cast<std::size_t>(vocab));
    seppia::kernels::dense::quantize_int8_rows(pred_dev.get(), vocab, rank, pred_q.get(), pred_s.get(),
                                       ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_dev.get(), vocab, rank, succ_q.get(), succ_s.get(),
                                       ctx.stream.get());
    weights::Dense pred_i8{pred_q.get(), pred_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    weights::Dense succ_i8{succ_q.get(), succ_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    const std::vector<float> zero_unary(static_cast<std::size_t>(slots) * top_k, 0.0f);
    DeviceArray<float> zero_unary_dev(zero_unary);
    const auto ref_sel_only = selector_walk_ref(cand_ids, to_f64(zero_unary), to_f64(h_f),
                                                to_f64(pred_f), to_f64(succ_f), anchor, slots,
                                                top_k, rank, 30.0, 0.0, 0);
    dflash2::kernels::selector_walk(cand_dev.get(), zero_unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_i8, succ_i8,
                           nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k, rank, 30.0f,
                           out_toks.get(), out_cnt.get(), nullptr, 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_sel_only.tokens);

    DeviceArray<uint32_t> pred_q4(static_cast<std::size_t>(vocab) * (rank / 8));
    DeviceArray<uint16_t> pred_s4(static_cast<std::size_t>(vocab) * (rank / 128));
    DeviceArray<uint32_t> succ_q4(static_cast<std::size_t>(vocab) * (rank / 8));
    DeviceArray<uint16_t> succ_s4(static_cast<std::size_t>(vocab) * (rank / 128));
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(pred_dev.get()),
                                         vocab, rank, pred_q4.get(), pred_s4.get(), ctx.stream.get());
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(succ_dev.get()),
                                         vocab, rank, succ_q4.get(), succ_s4.get(), ctx.stream.get());
    weights::Dense pred_i4{pred_q4.get(), pred_s4.get(), nullptr, nullptr, vocab, rank, 128,
                           weights::DenseFormat::int4};
    weights::Dense succ_i4{succ_q4.get(), succ_s4.get(), nullptr, nullptr, vocab, rank, 128,
                           weights::DenseFormat::int4};
    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_i4, succ_i4,
                           nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k, rank, 30.0f,
                           out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
}

void test_int4_quant_and_gemv(GpuContext& ctx) {
    Rng rng(501);
    struct Shape { int m; int rows; int cols; bool add; const char* label; };
    const Shape shapes[] = {
        {8, 2048, 2048, false, "dflash2_int4_2048x2048_m8"},
        {8, 2048, 2048, true,  "dflash2_int4_2048x2048_m8_add"},
        {7, 512,  2048, false, "dflash2_int4_512x2048_m7_sk8"},
        {8, 2304, 6912, false, "dflash2_int4_2304x6912_m8"},
        {1, 2048, 10240, false, "dflash2_int4_2048x10240_m1"},
        {3, 256,  2304, true,  "dflash2_int4_256x2304_m3_sk8_add"},
    };
    for (const Shape& sh : shapes) {
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.cols, 0.3);
        const auto w_f = randn_bf16(rng, static_cast<std::size_t>(sh.rows) * sh.cols, 0.25);
        const auto init_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.rows, 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<uint32_t> q_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 8));
        DeviceArray<uint16_t> s_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 128));
        dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(w_dev.get()),
                                             sh.rows, sh.cols, q_dev.get(), s_dev.get(),
                                             ctx.stream.get());
        weights::Dense w_i4{q_dev.get(), s_dev.get(), nullptr, nullptr, sh.rows, sh.cols, 128,
                            weights::DenseFormat::int4};
        DeviceArray<uint16_t> w_dq_dev(static_cast<std::size_t>(sh.rows) * sh.cols);
        seppia::kernels::dense::dequant_rows(w_i4, w_dq_dev.get(), ctx.stream.get());
        DeviceArray<uint16_t> out_dev(to_bf16(init_f));
        dflash2::kernels::int4_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                                         sh.m, w_i4,
                                         reinterpret_cast<__nv_bfloat16*>(out_dev.get()), sh.add,
                                         ctx.stream.get());
        ctx.sync();
        const auto q_h = q_dev.download();
        const auto s_h = s_dev.download();
        const auto w_dq = bf16_download(w_dq_dev);
        const int ng = sh.cols / 128;
        std::vector<double> w_exact(static_cast<std::size_t>(sh.rows) * sh.cols, 0.0);
        for (int r = 0; r < sh.rows; ++r) {
            for (int c = 0; c < sh.cols; ++c) {
                const uint32_t qw = q_h[static_cast<std::size_t>(r) * (sh.cols / 8) + (c >> 3)];
                const int qi = static_cast<int>((qw >> (4 * (c & 7))) & 0x0Fu) - 8;
                const float sc = seppia::kernels::quant_f16_to_f32(
                    s_h[static_cast<std::size_t>(r) * ng + (c >> 7)]);
                w_exact[static_cast<std::size_t>(r) * sh.cols + c] = static_cast<double>(qi) * sc;
            }
        }
        OracleCheck chk_dq{"dflash2_int4_dequant_layout", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_dq(w_dq, w_exact));
        std::vector<double> ref(static_cast<std::size_t>(sh.m) * sh.rows, 0.0);
        for (int mi = 0; mi < sh.m; ++mi) {
            for (int r = 0; r < sh.rows; ++r) {
                double acc = sh.add ? static_cast<double>(init_f[static_cast<std::size_t>(mi) * sh.rows + r]) : 0.0;
                for (int c = 0; c < sh.cols; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(mi) * sh.cols + c]) *
                           w_exact[static_cast<std::size_t>(r) * sh.cols + c];
                }
                ref[static_cast<std::size_t>(mi) * sh.rows + r] = acc;
            }
        }
        OracleCheck chk{sh.label, 1.5e-2, 1.5e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_dev), ref));
    }
}

void test_q6k_lm_head_topk(GpuContext& ctx) {
    Rng rng(601);
    struct Case { int m; int rows; int valid; int cols; int top_k; float mult; float cap; };
    const Case cases[] = {
        {7, 4096, 4096, 2048, 16, 1.0f, 0.0f},
        {1, 1024, 997,  2048, 16, 0.5f, 30.0f},
        {4, 2051, 2051, 2048, 16, 1.0f, 30.0f},
    };
    for (const Case& tc : cases) {
        const int nchunks = tc.cols / 256;
        std::vector<uint8_t> raw(static_cast<std::size_t>(tc.rows) * nchunks *
                                 sizeof(seppia::kernels::BlockQ6_K));
        for (int r = 0; r < tc.rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks *
                                           sizeof(seppia::kernels::BlockQ6_K);
            for (int b = 0; b < nchunks; ++b) {
                seppia::kernels::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& s : blk.scales) {
                    s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                }
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(tc.m) * tc.cols, 0.5);
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, tc.rows, tc.cols, 0,
                             weights::DenseFormat::q6_k};

        const int n_blocks = q6k_topk_blocks(tc.valid);
        const int n_q8 = tc.cols / 32;
        DeviceArray<int32_t> q8_qs(static_cast<std::size_t>(tc.m) * n_q8 * 8);
        DeviceArray<float> q8_d(static_cast<std::size_t>(tc.m) * n_q8);
        DeviceArray<float> st_vals(static_cast<std::size_t>(tc.m) * n_blocks * tc.top_k);
        DeviceArray<int32_t> st_ids(static_cast<std::size_t>(tc.m) * n_blocks * tc.top_k);
        DeviceArray<int32_t> got_ids(static_cast<std::size_t>(tc.m) * tc.top_k);
        DeviceArray<float> got_vals(static_cast<std::size_t>(tc.m) * tc.top_k);
        dflash2::kernels::q6k_lm_head_topk(
            reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), tc.m, tc.cols, w_q6k, tc.valid,
            tc.top_k, q8_qs.get(), q8_d.get(), st_vals.get(), st_ids.get(), ctx.stream.get());
        dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), tc.m, n_blocks, tc.top_k,
                                     tc.mult, tc.cap, got_ids.get(), got_vals.get(),
                                     ctx.stream.get());

        DeviceArray<float> logits(static_cast<std::size_t>(tc.m) * tc.rows);
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q6k, logits.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        DeviceArray<float> ref_st_vals(static_cast<std::size_t>(tc.m) * k_topk_chunks * tc.top_k);
        DeviceArray<int32_t> ref_st_ids(static_cast<std::size_t>(tc.m) * k_topk_chunks * tc.top_k);
        DeviceArray<int32_t> ref_ids(static_cast<std::size_t>(tc.m) * tc.top_k);
        DeviceArray<float> ref_vals(static_cast<std::size_t>(tc.m) * tc.top_k);
        dflash2::kernels::topk_candidates(logits.get(), tc.m, tc.valid, tc.rows, tc.top_k, tc.mult,
                                          tc.cap, ref_st_vals.get(), ref_st_ids.get(),
                                          ref_ids.get(), ref_vals.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == ref_ids.download());
        const auto gv = got_vals.download();
        const auto rv = ref_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) {
            SEPPIA_TEST_NEAR(gv[i], rv[i], 1e-4);
        }
    }
}

void test_fused_norm_rope_and_conv(GpuContext& ctx) {
    Rng rng(701);
    for (int head_dim : {128, 64}) {
        const int tokens = 8;
        const int q_heads = 16;
        const int kv_heads = 4;
        const int q_dim = q_heads * head_dim;
        const int kv_dim = kv_heads * head_dim;
        const float eps = 1e-6f;
        const float theta = 10000000.0f;
        const int64_t prefix = 2045;

        const auto qkv_f = randn_bf16(rng, static_cast<std::size_t>(tokens) * (q_dim + 2 * kv_dim), 0.5);
        const auto qw_f = randn_bf16(rng, head_dim, 0.5);
        const auto kw_f = randn_bf16(rng, head_dim, 0.5);
        DeviceArray<uint16_t> qkv_dev(to_bf16(qkv_f));
        DeviceArray<uint16_t> qw_dev(to_bf16(qw_f));
        DeviceArray<uint16_t> kw_dev(to_bf16(kw_f));
        DeviceArray<int64_t> pos_dev(std::vector<int64_t>{prefix});

        DeviceArray<uint16_t> q_fused(tokens * q_dim), k_fused(tokens * kv_dim), v_fused(tokens * kv_dim);
        DeviceArray<uint16_t> q_ref(tokens * q_dim), k_ref(tokens * kv_dim), v_ref(tokens * kv_dim);
        dflash2::kernels::fused_qkv_norm_rope(
            reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(q_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(k_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(v_fused.get()), tokens, q_heads, kv_heads, head_dim,
            eps, theta, pos_dev.get(), 0, ctx.stream.get());

        dflash2::kernels::split_qkv(
            reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(q_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(k_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(v_ref.get()), tokens, q_dim, kv_dim, ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(q_ref.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
                                        tokens * q_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(q_ref.get()), ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(k_ref.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                                        tokens * kv_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(k_ref.get()), ctx.stream.get());
        seppia::kernels::rope::Args rargs{};
        rargs.q = reinterpret_cast<__nv_bfloat16*>(q_ref.get());
        rargs.k = reinterpret_cast<__nv_bfloat16*>(k_ref.get());
        rargs.tokens = tokens;
        rargs.q_heads = q_heads;
        rargs.kv_heads = kv_heads;
        rargs.positions = pos_dev.get();
        rargs.pos_stride = 0;
        rargs.params.head_dim = head_dim;
        rargs.params.theta = theta;
        seppia::kernels::rope::apply_neox(rargs, ctx.stream.get());
        ctx.sync();
        OracleCheck chk_q{"dflash2_fused_qkv_q", 1e-2, 1e-2, 1.0};
        OracleCheck chk_k{"dflash2_fused_qkv_k", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_q(bf16_download(q_fused), to_f64(bf16_download(q_ref))));
        SEPPIA_TEST_CHECK(chk_k(bf16_download(k_fused), to_f64(bf16_download(k_ref))));
        SEPPIA_TEST_CHECK(v_fused.download() == v_ref.download());

        const int ring_slots = 2048;
        const auto kv_f = randn_bf16(rng, static_cast<std::size_t>(tokens) * 2 * kv_dim, 0.5);
        DeviceArray<uint16_t> kv_dev(to_bf16(kv_f));
        DeviceArray<uint16_t> kr_fused(ring_slots * kv_dim), vr_fused(ring_slots * kv_dim);
        DeviceArray<uint16_t> kr_ref(ring_slots * kv_dim), vr_ref(ring_slots * kv_dim);
        CUDA_CHECK(cudaMemsetAsync(kr_fused.get(), 0, kr_fused.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vr_fused.get(), 0, vr_fused.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(kr_ref.get(), 0, kr_ref.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vr_ref.get(), 0, vr_ref.bytes(), ctx.stream.get()));
        dflash2::kernels::fused_kv_norm_rope_store(
            reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(kr_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(vr_fused.get()), tokens, kv_heads, head_dim, eps,
            theta, pos_dev.get(), 0, ring_slots, ctx.stream.get());
        DeviceArray<uint16_t> k_tmp(tokens * kv_dim), v_tmp(tokens * kv_dim);
        dflash2::kernels::split_kv(reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()),
                                   reinterpret_cast<__nv_bfloat16*>(k_tmp.get()),
                                   reinterpret_cast<__nv_bfloat16*>(v_tmp.get()), tokens, kv_dim,
                                   ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(k_tmp.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                                        tokens * kv_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(k_tmp.get()), ctx.stream.get());
        seppia::kernels::rope::Args krargs{};
        krargs.q = reinterpret_cast<__nv_bfloat16*>(k_tmp.get());
        krargs.tokens = tokens;
        krargs.q_heads = kv_heads;
        krargs.pos_offset = prefix;
        krargs.params.head_dim = head_dim;
        krargs.params.theta = theta;
        seppia::kernels::rope::apply_neox(krargs, ctx.stream.get());
        dflash2::kernels::store_ring_kv(
            reinterpret_cast<const __nv_bfloat16*>(k_tmp.get()),
            reinterpret_cast<const __nv_bfloat16*>(v_tmp.get()),
            reinterpret_cast<__nv_bfloat16*>(kr_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(vr_ref.get()), tokens, prefix, ring_slots, kv_dim,
            ctx.stream.get());
        ctx.sync();
        OracleCheck chk_kr{"dflash2_fused_kv_ring_k", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_kr(bf16_download(kr_fused), to_f64(bf16_download(kr_ref))));
        SEPPIA_TEST_CHECK(vr_fused.download() == vr_ref.download());
    }

    const int tokens = 8;
    const int hidden = 2304;
    const int taps = 2;
    const int group = 16;
    const int ng = hidden / group;
    const int dstride = 2 * taps * ng;
    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * dstride, 0.25);
    const auto b_f = randn_bf16(rng, taps * hidden, 0.5);
    const auto nw_f = randn_bf16(rng, hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);
    DeviceArray<uint16_t> x_dev(to_bf16(x_f)), d_dev(to_bf16(d_f)), b_dev(to_bf16(b_f)), nw_dev(to_bf16(nw_f));
    DeviceArray<uint16_t> res_fused(to_bf16(res_f)), h_fused(tokens * hidden);
    DeviceArray<uint16_t> res_ref(to_bf16(res_f)), h_ref(tokens * hidden);
    dflash2::kernels::grouped_conv_add_norm(
        reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(nw_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(res_fused.get()),
        reinterpret_cast<__nv_bfloat16*>(h_fused.get()), tokens, hidden, tokens, taps, group,
        dstride, taps * ng, 1e-6f, ctx.stream.get());
    dflash2::kernels::grouped_conv(
        reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(res_ref.get()), tokens, hidden, tokens, taps, group,
        dstride, taps * ng, true, ctx.stream.get());
    seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(res_ref.get()),
                                    reinterpret_cast<const __nv_bfloat16*>(nw_dev.get()), tokens,
                                    hidden, 1e-6f,
                                    reinterpret_cast<__nv_bfloat16*>(h_ref.get()), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(res_fused.download() == res_ref.download());
    OracleCheck chk_cn{"dflash2_grouped_conv_add_norm", 5e-3, 5e-3, 1.0};
    SEPPIA_TEST_CHECK(chk_cn(bf16_download(h_fused), to_f64(bf16_download(h_ref))));
}

void make_split_q8_0(Rng& rng, int rows, int cols, double scale, std::vector<int8_t>& qs,
                     std::vector<uint16_t>& ds) {
    const int nblocks = cols / 32;
    qs.resize(static_cast<std::size_t>(rows) * cols);
    ds.resize(static_cast<std::size_t>(rows) * nblocks);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const float d = static_cast<float>(scale * rng.uniform(0.5, 1.5) / 127.0);
            ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(d);
            int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
            for (int i = 0; i < 32; ++i) {
                const int q = static_cast<int>(rng.next() % 255) - 127;
                qp[i] = static_cast<int8_t>(q);
            }
        }
    }
}

void test_gemv_q8_split_k2_cta(GpuContext& ctx) {
    Rng rng(901);
    struct Case { int m; int rows; int cols; };
    const Case cases[] = {
        {8, 2048, 4096},
        {7, 2048, 4096},
        {4, 2048, 4096},
        {8, 2040, 4096},
        {8, 2048, 2048},
        {8, 1024, 4096},
    };
    gpu::Facts facts_sm80 = ctx.facts;
    facts_sm80.sms = 74;
    gpu::Facts facts_sk1 = ctx.facts;
    facts_sk1.sms = 128;

    for (const Case& tc : cases) {
        const int nblocks = tc.cols / 32;
        std::vector<int8_t> qs;
        std::vector<uint16_t> ds;
        make_split_q8_0(rng, tc.rows, tc.cols, 0.25, qs, ds);
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(tc.m) * tc.cols, 0.3);

        DeviceArray<int8_t> w_qs(qs);
        DeviceArray<uint16_t> w_ds(ds);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        const weights::Dense w_q8{w_qs.get(), w_ds.get(), nullptr, nullptr, tc.rows, tc.cols, 0,
                                  weights::DenseFormat::q8_0};

        DeviceArray<float> out_k2(static_cast<std::size_t>(tc.m) * tc.rows);
        DeviceArray<float> out_sk1(static_cast<std::size_t>(tc.m) * tc.rows);
        DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(tc.m) * tc.rows);

        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q8, out_k2.get(), facts_sm80,
                                     ctx.paths, ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q8, out_sk1.get(), facts_sk1,
                                     ctx.paths, ctx.stream.get());
        seppia::kernels::dense::gemv_bf16(x_dev.get(), tc.m, tc.cols, w_q8, out_bf16.get(),
                                          facts_sm80, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto got_k2 = out_k2.download();
        const auto got_sk1 = out_sk1.download();
        const auto got_bf16 = bf16_download(out_bf16);
        SEPPIA_TEST_CHECK(got_k2 == got_bf16);

        double err2 = 0.0;
        double ref2 = 0.0;
        double max_sk_diff = 0.0;
        for (int mi = 0; mi < tc.m; ++mi) {
            const float* xm = x_f.data() + static_cast<std::size_t>(mi) * tc.cols;
            for (int r = 0; r < tc.rows; ++r) {
                const std::size_t idx = static_cast<std::size_t>(mi) * tc.rows + r;
                SEPPIA_TEST_CHECK(std::isfinite(got_k2[idx]));
                max_sk_diff = std::max(max_sk_diff,
                                       std::fabs(static_cast<double>(got_k2[idx]) -
                                                 static_cast<double>(got_sk1[idx])));
                double acc = 0.0;
                for (int b = 0; b < nblocks; ++b) {
                    const double d = static_cast<double>(
                        f16_to_f32(ds[static_cast<std::size_t>(r) * nblocks + b]));
                    const int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
                    double bdot = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        bdot += static_cast<double>(qp[i]) * static_cast<double>(xm[b * 32 + i]);
                    }
                    acc += d * bdot;
                }
                const double diff = static_cast<double>(got_k2[idx]) - acc;
                err2 += diff * diff;
                ref2 += acc * acc;
            }
        }
        const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        const double rms = std::sqrt(ref2 / static_cast<double>(got_k2.size()));
        SEPPIA_TEST_CHECK(rel_l2 < 1.5e-2);
        SEPPIA_TEST_CHECK(max_sk_diff <= 0.01 * rms + 1e-2);
    }
}

void test_int4_gemv_batched(GpuContext& ctx) {
    Rng rng(951);
    struct Shape { int m; int rows; int cols; bool add; };
    const Shape shapes[] = {
        {9, 512, 2048, false},
        {16, 2048, 2048, false},
        {16, 2048, 2048, true},
        {28, 256, 2048, false},
        {32, 2048, 4096, false},
        {48, 512, 2048, true},
        {64, 2048, 2048, false},
    };
    for (const Shape& sh : shapes) {
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.cols, 0.3);
        const auto w_f = randn_bf16(rng, static_cast<std::size_t>(sh.rows) * sh.cols, 0.25);
        const auto init_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.rows, 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<uint32_t> q_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 8));
        DeviceArray<uint16_t> s_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 128));
        dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(w_dev.get()),
                                             sh.rows, sh.cols, q_dev.get(), s_dev.get(),
                                             ctx.stream.get());
        weights::Dense w_i4{q_dev.get(), s_dev.get(), nullptr, nullptr, sh.rows, sh.cols, 128,
                            weights::DenseFormat::int4};
        DeviceArray<uint16_t> out_bat(to_bf16(init_f));
        DeviceArray<uint16_t> out_ref(to_bf16(init_f));
        dflash2::kernels::int4_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                                         sh.m, w_i4,
                                         reinterpret_cast<__nv_bfloat16*>(out_bat.get()), sh.add,
                                         ctx.stream.get());
        for (int r = 0; r < sh.m; r += 8) {
            const int n = std::min(8, sh.m - r);
            dflash2::kernels::int4_gemv_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x_dev.get()) +
                    static_cast<std::size_t>(r) * sh.cols,
                n, w_i4,
                reinterpret_cast<__nv_bfloat16*>(out_ref.get()) +
                    static_cast<std::size_t>(r) * sh.rows,
                sh.add, ctx.stream.get());
        }
        ctx.sync();
        OracleCheck chk{"dflash2_int4_gemv_batched", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_bat), to_f64(bf16_download(out_ref))));
    }
}

void test_batched_dflash2_kernels(GpuContext& ctx) {
    Rng rng(977);

    {
        constexpr int k_slots = 6;
        constexpr int k_tap_cols = 5 * 256;
        const std::array<int, k_slots> counts = {1, 3, 2, 5, 1, 4};
        std::vector<DeviceArray<uint16_t>> srcs;
        std::vector<uint16_t> ref_packed;
        dflash2::kernels::BatchCommitDevDesc pdesc{};
        int total_rows = 0;
        for (int s = 0; s < k_slots; ++s) {
            const int cnt = counts[static_cast<std::size_t>(s)];
            const auto vals = to_bf16(
                randn_bf16(rng, static_cast<std::size_t>(cnt) * k_tap_cols, 0.5));
            srcs.emplace_back(vals);
            ref_packed.insert(ref_packed.end(), vals.begin(), vals.end());
            pdesc.src_taps[s] = reinterpret_cast<const __nv_bfloat16*>(srcs.back().get());
            for (int j = 0; j < cnt; ++j) {
                pdesc.row_slot[total_rows + j] = static_cast<uint8_t>(s);
                pdesc.row_local[total_rows + j] = static_cast<uint8_t>(j);
            }
            total_rows += cnt;
        }
        DeviceArray<dflash2::kernels::BatchCommitDevDesc> d_pdesc(
            std::vector<dflash2::kernels::BatchCommitDevDesc>{pdesc});
        DeviceArray<uint16_t> dst_packed(static_cast<std::size_t>(total_rows) * k_tap_cols);
        dflash2::kernels::pack_commit_taps_batched_dev(
            d_pdesc.get(), reinterpret_cast<__nv_bfloat16*>(dst_packed.get()), total_rows,
            k_tap_cols, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(dst_packed.download() == ref_packed);
    }

    for (int head_dim : {128, 64}) {
        constexpr int k_b = 4;
        const int kv_heads = 2;
        const int kv_dim = kv_heads * head_dim;
        const int ring_slots = 2048;
        const std::size_t layer_kv_elems = static_cast<std::size_t>(ring_slots) * kv_dim;
        const std::array<int, k_b> counts = {1, 4, 2, 3};
        const std::array<int64_t, k_b> starts = {0, 2045, 73, 4094};
        int total_rows = 0;
        for (int c : counts) total_rows += c;

        const auto kv_f =
            randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * kv_dim, 0.5);
        const auto kw_f = randn_bf16(rng, head_dim, 0.5);
        DeviceArray<uint16_t> kv_dev(to_bf16(kv_f));
        DeviceArray<uint16_t> kw_dev(to_bf16(kw_f));

        std::vector<DeviceArray<uint16_t>> kv_bat, kr_ref, vr_ref;
        dflash2::kernels::BatchCommitDevDesc cdesc{};
        int row_cur = 0;
        for (int bi = 0; bi < k_b; ++bi) {
            kv_bat.emplace_back(2u * layer_kv_elems);
            kr_ref.emplace_back(layer_kv_elems);
            vr_ref.emplace_back(layer_kv_elems);
            CUDA_CHECK(cudaMemsetAsync(kv_bat.back().get(), 0, kv_bat.back().bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(kr_ref.back().get(), 0, kr_ref.back().bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(vr_ref.back().get(), 0, vr_ref.back().bytes(), ctx.stream.get()));
            cdesc.kv_ring_base[bi] = reinterpret_cast<__nv_bfloat16*>(kv_bat.back().get());
            cdesc.start_pos[bi] = starts[static_cast<std::size_t>(bi)];
            const int cnt = counts[static_cast<std::size_t>(bi)];
            for (int j = 0; j < cnt; ++j) {
                cdesc.row_slot[row_cur + j] = static_cast<uint8_t>(bi);
                cdesc.row_local[row_cur + j] = static_cast<uint8_t>(j);
            }
            dflash2::kernels::fused_kv_norm_rope_store(
                reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()) +
                    static_cast<std::size_t>(row_cur) * 2 * kv_dim,
                reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                reinterpret_cast<__nv_bfloat16*>(kr_ref.back().get()),
                reinterpret_cast<__nv_bfloat16*>(vr_ref.back().get()), cnt, kv_heads, head_dim,
                1e-6f, 10000000.0f, nullptr, starts[static_cast<std::size_t>(bi)], ring_slots,
                ctx.stream.get());
            row_cur += cnt;
        }
        DeviceArray<dflash2::kernels::BatchCommitDevDesc> d_cdesc(
            std::vector<dflash2::kernels::BatchCommitDevDesc>{cdesc});
        dflash2::kernels::fused_kv_norm_rope_store_batched_dev(
            reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()), d_cdesc.get(), 0u, layer_kv_elems,
            total_rows, kv_heads, head_dim, 1e-6f, 10000000.0f, ring_slots, ctx.stream.get());
        ctx.sync();
        for (int bi = 0; bi < k_b; ++bi) {
            const auto got_kv = kv_bat[static_cast<std::size_t>(bi)].download();
            const auto ref_k = kr_ref[static_cast<std::size_t>(bi)].download();
            const auto ref_v = vr_ref[static_cast<std::size_t>(bi)].download();
            SEPPIA_TEST_CHECK(std::equal(ref_k.begin(), ref_k.end(), got_kv.begin()));
            SEPPIA_TEST_CHECK(
                std::equal(ref_v.begin(), ref_v.end(),
                           got_kv.begin() + static_cast<std::ptrdiff_t>(layer_kv_elems)));
        }
    }

    {
        constexpr int k_b = 4;
        constexpr int k_blk = 8;
        constexpr int k_pred = 7;
        constexpr int32_t k_mask = 248077;
        const std::array<int32_t, k_b> caps = {1, 3, 2, 7};
        std::vector<DeviceArray<DeviceParams>> pbufs;
        DeviceArray<int32_t> d_anchor(std::vector<int32_t>{4242});
        DeviceArray<int32_t> block_ids_out(static_cast<std::size_t>(k_b) * k_blk);
        dflash2::kernels::BatchDraftWaveDesc wdesc{};
        for (int bi = 0; bi < k_b; ++bi) {
            pbufs.emplace_back(1);
            wdesc.params[bi] = pbufs.back().get();
            wdesc.anchor_dev[bi] = (bi == 2) ? d_anchor.get() : nullptr;
            wdesc.anchor_token[bi] = (bi == 2) ? 0 : (100 + bi * 17);
            wdesc.prefix_len[bi] = static_cast<int64_t>(bi * 333);
            wdesc.temperature[bi] = 0.25f * static_cast<float>(bi);
            wdesc.seed[bi] = 900u + static_cast<uint64_t>(bi);
            wdesc.slot_cap[bi] = caps[static_cast<std::size_t>(bi)];
        }
        DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_wdesc(
            std::vector<dflash2::kernels::BatchDraftWaveDesc>{wdesc});
        dflash2::kernels::set_batch_draft_params_dev(d_wdesc.get(), k_b, k_mask, k_blk, k_pred,
                                                     block_ids_out.get(), ctx.stream.get());
        ctx.sync();
        const auto flat_ids = block_ids_out.download();
        for (int bi = 0; bi < k_b; ++bi) {
            const DeviceParams p = pbufs[static_cast<std::size_t>(bi)].download()[0];
            const int32_t exp_anchor = (bi == 2) ? 4242 : (100 + bi * 17);
            SEPPIA_TEST_EQ(p.block_ids[0], exp_anchor);
            SEPPIA_TEST_EQ(flat_ids[static_cast<std::size_t>(bi * k_blk)], exp_anchor);
            for (int t = 1; t < k_blk; ++t) {
                SEPPIA_TEST_EQ(p.block_ids[t], k_mask);
                SEPPIA_TEST_EQ(flat_ids[static_cast<std::size_t>(bi * k_blk + t)], k_mask);
            }
            SEPPIA_TEST_EQ(p.prefix_len, static_cast<int64_t>(bi * 333));
            SEPPIA_TEST_NEAR(p.temperature, 0.25f * static_cast<float>(bi), 1e-6);
            SEPPIA_TEST_EQ(p.seed, 900u + static_cast<uint64_t>(bi));
            SEPPIA_TEST_EQ(p.draft_count, caps[static_cast<std::size_t>(bi)]);
        }
    }

    for (int head_dim : {128, 64}) {
        constexpr int k_b = 4;
        const int blk = 8;
        const int q_heads = 16;
        const int kv_heads = 2;
        const int q_dim = q_heads * head_dim;
        const int kv_dim = kv_heads * head_dim;
        const int total_toks = k_b * blk;
        const std::array<int64_t, k_b> prefixes = {0, 73, 2045, 4096};

        const auto qkv_f =
            randn_bf16(rng, static_cast<std::size_t>(total_toks) * (q_dim + 2 * kv_dim), 0.5);
        const auto qw_f = randn_bf16(rng, head_dim, 0.5);
        const auto kw_f = randn_bf16(rng, head_dim, 0.5);
        DeviceArray<uint16_t> qkv_dev(to_bf16(qkv_f));
        DeviceArray<uint16_t> qw_dev(to_bf16(qw_f));
        DeviceArray<uint16_t> kw_dev(to_bf16(kw_f));

        DeviceArray<uint16_t> q_bat(static_cast<std::size_t>(total_toks) * q_dim);
        DeviceArray<uint16_t> k_bat(static_cast<std::size_t>(total_toks) * kv_dim);
        DeviceArray<uint16_t> v_bat(static_cast<std::size_t>(total_toks) * kv_dim);
        DeviceArray<uint16_t> q_ref(static_cast<std::size_t>(total_toks) * q_dim);
        DeviceArray<uint16_t> k_ref(static_cast<std::size_t>(total_toks) * kv_dim);
        DeviceArray<uint16_t> v_ref(static_cast<std::size_t>(total_toks) * kv_dim);

        const int ring_slots = 2048;
        const std::size_t layer_kv_elems = static_cast<std::size_t>(ring_slots) * kv_dim;
        std::vector<DeviceArray<uint16_t>> kv_slots;
        dflash2::kernels::BatchDraftWaveDesc wdesc{};
        for (int bi = 0; bi < k_b; ++bi) {
            kv_slots.emplace_back(to_bf16(randn_bf16(rng, 2u * layer_kv_elems, 0.35)));
            wdesc.kv_ring_base[bi] = reinterpret_cast<const __nv_bfloat16*>(kv_slots.back().get());
            wdesc.prefix_len[bi] = prefixes[static_cast<std::size_t>(bi)];
            dflash2::kernels::fused_qkv_norm_rope(
                reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()) +
                    static_cast<std::size_t>(bi * blk) * (q_dim + 2 * kv_dim),
                reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
                reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                reinterpret_cast<__nv_bfloat16*>(q_ref.get()) +
                    static_cast<std::size_t>(bi * blk) * q_dim,
                reinterpret_cast<__nv_bfloat16*>(k_ref.get()) +
                    static_cast<std::size_t>(bi * blk) * kv_dim,
                reinterpret_cast<__nv_bfloat16*>(v_ref.get()) +
                    static_cast<std::size_t>(bi * blk) * kv_dim,
                blk, q_heads, kv_heads, head_dim, 1e-6f, 10000000.0f, nullptr,
                prefixes[static_cast<std::size_t>(bi)], ctx.stream.get());
        }
        DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_wdesc(
            std::vector<dflash2::kernels::BatchDraftWaveDesc>{wdesc});
        dflash2::kernels::fused_qkv_norm_rope_batched_dev(
            reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(q_bat.get()),
            reinterpret_cast<__nv_bfloat16*>(k_bat.get()),
            reinterpret_cast<__nv_bfloat16*>(v_bat.get()), k_b, blk, q_heads, kv_heads, head_dim,
            1e-6f, 10000000.0f, d_wdesc.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(q_bat.download() == q_ref.download());
        SEPPIA_TEST_CHECK(k_bat.download() == k_ref.download());
        SEPPIA_TEST_CHECK(v_bat.download() == v_ref.download());

        for (bool is_causal : {false, true}) {
            DeviceArray<uint16_t> out_bat(static_cast<std::size_t>(total_toks) * q_dim);
            DeviceArray<uint16_t> out_ref(static_cast<std::size_t>(total_toks) * q_dim);
            dflash2::kernels::block_attention_batched_dev(
                reinterpret_cast<const __nv_bfloat16*>(q_bat.get()),
                reinterpret_cast<const __nv_bfloat16*>(k_bat.get()),
                reinterpret_cast<const __nv_bfloat16*>(v_bat.get()), d_wdesc.get(), 0u,
                layer_kv_elems, reinterpret_cast<__nv_bfloat16*>(out_bat.get()), k_b, blk, q_heads,
                kv_heads, head_dim, ring_slots, 2048, is_causal, ctx.stream.get());
            for (int bi = 0; bi < k_b; ++bi) {
                dflash2::kernels::block_attention(
                    reinterpret_cast<const __nv_bfloat16*>(q_bat.get()) +
                        static_cast<std::size_t>(bi * blk) * q_dim,
                    reinterpret_cast<const __nv_bfloat16*>(k_bat.get()) +
                        static_cast<std::size_t>(bi * blk) * kv_dim,
                    reinterpret_cast<const __nv_bfloat16*>(v_bat.get()) +
                        static_cast<std::size_t>(bi * blk) * kv_dim,
                    wdesc.kv_ring_base[bi], wdesc.kv_ring_base[bi] + layer_kv_elems,
                    reinterpret_cast<__nv_bfloat16*>(out_ref.get()) +
                        static_cast<std::size_t>(bi * blk) * q_dim,
                    blk, q_heads, kv_heads, head_dim, nullptr, wdesc.prefix_len[bi], ring_slots,
                    2048, is_causal, ctx.stream.get());
            }
            ctx.sync();
            OracleCheck chk_attn{"dflash2_block_attention_batched_dev", 1e-2, 1e-2, 1.0};
            SEPPIA_TEST_CHECK(chk_attn(bf16_download(out_bat), to_f64(bf16_download(out_ref))));
        }
    }

    {
        constexpr int k_b = 4;
        constexpr int k_blk = 8;
        constexpr int k_pred = 7;
        constexpr int k_hidden = 2048;
        const auto h_raw = to_bf16(
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_blk) * k_hidden, 0.5));
        DeviceArray<uint16_t> h_dev(h_raw);
        for (int pred_off : {0, 1}) {
            DeviceArray<uint16_t> out_dev(static_cast<std::size_t>(k_b * k_pred) * k_hidden);
            dflash2::kernels::gather_pred_hidden_batched(
                reinterpret_cast<const __nv_bfloat16*>(h_dev.get()),
                reinterpret_cast<__nv_bfloat16*>(out_dev.get()), k_b, k_blk, pred_off, k_pred,
                k_hidden, ctx.stream.get());
            ctx.sync();
            const auto got = out_dev.download();
            for (int bi = 0; bi < k_b; ++bi) {
                for (int pi = 0; pi < k_pred; ++pi) {
                    const std::size_t src =
                        static_cast<std::size_t>(bi * k_blk + pred_off + pi) * k_hidden;
                    const std::size_t dst = static_cast<std::size_t>(bi * k_pred + pi) * k_hidden;
                    SEPPIA_TEST_CHECK(
                        std::equal(got.begin() + static_cast<std::ptrdiff_t>(dst),
                                   got.begin() + static_cast<std::ptrdiff_t>(dst + k_hidden),
                                   h_raw.begin() + static_cast<std::ptrdiff_t>(src)));
                }
            }
        }
    }

    {
        constexpr int k_b = 4;
        constexpr int k_slots = 7;
        constexpr int k_top_k = 16;
        constexpr int k_rank = 256;
        constexpr int k_vocab = 256;
        const std::array<int32_t, k_b> caps = {1, 3, 5, 7};
        const int total_rows = k_b * k_slots;
        std::vector<int32_t> cand_ids(static_cast<std::size_t>(total_rows) * k_top_k);
        for (int32_t& id : cand_ids) id = static_cast<int32_t>(rng.next() % k_vocab);
        const auto unary_f = randn(rng, static_cast<std::size_t>(total_rows) * k_top_k, 1.5);
        const auto h_f = randn_bf16(rng, static_cast<std::size_t>(total_rows) * k_rank, 0.4);
        const auto pred_f = randn_bf16(rng, static_cast<std::size_t>(k_vocab) * k_rank, 0.4);
        const auto succ_f = randn_bf16(rng, static_cast<std::size_t>(k_vocab) * k_rank, 0.4);

        DeviceArray<int32_t> cand_dev(cand_ids);
        DeviceArray<float> unary_dev(unary_f);
        DeviceArray<uint16_t> h_dev(to_bf16(h_f));
        DeviceArray<uint16_t> pred_bf16(to_bf16(pred_f));
        DeviceArray<uint16_t> succ_bf16(to_bf16(succ_f));
        DeviceArray<uint8_t> pred_q8(static_cast<std::size_t>(k_vocab) * k_rank);
        DeviceArray<float> pred_s8(k_vocab);
        DeviceArray<uint8_t> succ_q8(static_cast<std::size_t>(k_vocab) * k_rank);
        DeviceArray<float> succ_s8(k_vocab);
        seppia::kernels::dense::quantize_int8_rows(pred_bf16.get(), k_vocab, k_rank, pred_q8.get(),
                                                   pred_s8.get(), ctx.stream.get());
        seppia::kernels::dense::quantize_int8_rows(succ_bf16.get(), k_vocab, k_rank, succ_q8.get(),
                                                   succ_s8.get(), ctx.stream.get());
        DeviceArray<uint32_t> pred_q4(static_cast<std::size_t>(k_vocab) * (k_rank / 8));
        DeviceArray<uint16_t> pred_s4(static_cast<std::size_t>(k_vocab) * (k_rank / 128));
        DeviceArray<uint32_t> succ_q4(static_cast<std::size_t>(k_vocab) * (k_rank / 8));
        DeviceArray<uint16_t> succ_s4(static_cast<std::size_t>(k_vocab) * (k_rank / 128));
        dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(pred_bf16.get()),
                                             k_vocab, k_rank, pred_q4.get(), pred_s4.get(),
                                             ctx.stream.get());
        dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(succ_bf16.get()),
                                             k_vocab, k_rank, succ_q4.get(), succ_s4.get(),
                                             ctx.stream.get());

        const std::array<std::pair<weights::Dense, weights::Dense>, 3> cb_pairs = {{
            {weights::Dense{pred_bf16.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                            weights::DenseFormat::bf16},
             weights::Dense{succ_bf16.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                            weights::DenseFormat::bf16}},
            {weights::Dense{pred_q8.get(), pred_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                            weights::DenseFormat::int8},
             weights::Dense{succ_q8.get(), succ_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                            weights::DenseFormat::int8}},
            {weights::Dense{pred_q4.get(), pred_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                            weights::DenseFormat::int4},
             weights::Dense{succ_q4.get(), succ_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                            weights::DenseFormat::int4}},
        }};

        for (const auto& [pcb, scb] : cb_pairs) {
            for (float conf_th : {0.0f, 0.35f}) {
                std::vector<DeviceArray<DeviceParams>> bat_p, ref_p;
                dflash2::kernels::BatchDraftWaveDesc sel_desc{};
                for (int bi = 0; bi < k_b; ++bi) {
                    DeviceParams init{};
                    init.block_ids[0] = 11 + bi * 19;
                    init.temperature = (bi == 0) ? 0.0f : (0.3f * static_cast<float>(bi));
                    bat_p.emplace_back(std::vector<DeviceParams>{init});
                    ref_p.emplace_back(std::vector<DeviceParams>{init});
                    sel_desc.params[bi] = bat_p.back().get();
                    sel_desc.slot_cap[bi] = caps[static_cast<std::size_t>(bi)];
                }
                DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_sel_desc(
                    std::vector<dflash2::kernels::BatchDraftWaveDesc>{sel_desc});
                const bool write_conf = conf_th > 0.0f;
                dflash2::kernels::selector_walk_batched_dev(
                    cand_dev.get(), unary_dev.get(),
                    reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb, scb, d_sel_desc.get(),
                    k_b, k_slots, k_top_k, k_rank, 30.0f, write_conf, conf_th, ctx.stream.get());
                for (int bi = 0; bi < k_b; ++bi) {
                    DeviceParams* rp = ref_p[static_cast<std::size_t>(bi)].get();
                    const std::size_t rbase = static_cast<std::size_t>(bi * k_slots);
                    const int eff_slots = caps[static_cast<std::size_t>(bi)];
                    dflash2::kernels::selector_walk(
                        cand_dev.get() + rbase * k_top_k, unary_dev.get() + rbase * k_top_k,
                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()) + rbase * k_rank, pcb,
                        scb, &rp->block_ids[0], 0, &rp->temperature, 0.0f, nullptr, 0, eff_slots,
                        k_top_k, k_rank, 30.0f, rp->draft_tokens, &rp->draft_count,
                        write_conf ? rp->draft_confidences : nullptr, conf_th, ctx.stream.get());
                }
                ctx.sync();
                for (int bi = 0; bi < k_b; ++bi) {
                    const DeviceParams gb = bat_p[static_cast<std::size_t>(bi)].download()[0];
                    const DeviceParams gr = ref_p[static_cast<std::size_t>(bi)].download()[0];
                    const int eff_slots = caps[static_cast<std::size_t>(bi)];
                    SEPPIA_TEST_CHECK(gb.draft_count >= 1 && gb.draft_count <= eff_slots);
                    SEPPIA_TEST_EQ(gb.draft_count, gr.draft_count);
                    for (int s = 0; s < eff_slots; ++s) {
                        SEPPIA_TEST_EQ(gb.draft_tokens[s], gr.draft_tokens[s]);
                        if (write_conf) {
                            SEPPIA_TEST_NEAR(gb.draft_confidences[s], gr.draft_confidences[s], 1e-6);
                        }
                    }
                }
            }
        }
    }
}

void test_batched_dev_desc_kernels(GpuContext& ctx) {
    Rng rng(1021);
    constexpr int k_b = 3;
    constexpr int k_full_blk = 8;
    constexpr int k_eff_blk = 2;
    constexpr int k_pred_k = 1;
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_q_dim = k_q_heads * k_head_dim;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_ring_slots = 256;
    constexpr int k_layers = 2;
    constexpr int k_layer_idx = 1;
    const std::size_t layer_kv_elems = static_cast<std::size_t>(k_ring_slots) * k_kv_dim;
    const std::size_t k_off = static_cast<std::size_t>(k_layer_idx) * 2u * layer_kv_elems;
    const std::size_t v_off = k_off + layer_kv_elems;
    const std::array<int64_t, k_b> prefixes = {0, 73, 305};

    std::vector<DeviceArray<uint16_t>> rings;
    std::vector<DeviceArray<uint16_t>> embed_stages;
    std::vector<DeviceArray<DeviceParams>> pbufs;
    dflash2::kernels::BatchDraftWaveDesc h_desc{};

    const auto q_full = randn_bf16(rng, static_cast<std::size_t>(k_b * k_full_blk) * k_q_dim, 0.35);
    const auto k_full = randn_bf16(rng, static_cast<std::size_t>(k_b * k_full_blk) * k_kv_dim, 0.35);
    const auto v_full = randn_bf16(rng, static_cast<std::size_t>(k_b * k_full_blk) * k_kv_dim, 0.35);
    std::vector<float> q_eff(static_cast<std::size_t>(k_b * k_eff_blk) * k_q_dim);
    std::vector<float> k_eff(static_cast<std::size_t>(k_b * k_eff_blk) * k_kv_dim);
    std::vector<float> v_eff(static_cast<std::size_t>(k_b * k_eff_blk) * k_kv_dim);
    std::vector<uint16_t> embed_ref;

    for (int bi = 0; bi < k_b; ++bi) {
        rings.emplace_back(to_bf16(randn_bf16(rng, k_layers * 2u * layer_kv_elems, 0.35)));
        const auto emb_slot = to_bf16(randn_bf16(rng, k_full_blk * 2048u, 0.4));
        embed_stages.emplace_back(emb_slot);
        embed_ref.insert(embed_ref.end(), emb_slot.begin(),
                         emb_slot.begin() + static_cast<std::ptrdiff_t>(k_eff_blk * 2048u));
        pbufs.emplace_back(1);
        h_desc.params[bi] = pbufs.back().get();
        h_desc.anchor_dev[bi] = nullptr;
        h_desc.anchor_token[bi] = 50 + bi * 13;
        h_desc.kv_ring_base[bi] = reinterpret_cast<const __nv_bfloat16*>(rings.back().get());
        h_desc.embed_stage[bi] = reinterpret_cast<const __nv_bfloat16*>(embed_stages.back().get());
        h_desc.prefix_len[bi] = prefixes[static_cast<std::size_t>(bi)];
        h_desc.temperature[bi] = 0.0f;
        h_desc.seed[bi] = 10u + static_cast<uint64_t>(bi);
        h_desc.slot_cap[bi] = k_pred_k;

        for (int t = 0; t < k_eff_blk; ++t) {
            std::copy_n(q_full.data() + static_cast<std::size_t>(bi * k_full_blk + t) * k_q_dim,
                        k_q_dim,
                        q_eff.data() + static_cast<std::size_t>(bi * k_eff_blk + t) * k_q_dim);
            std::copy_n(k_full.data() + static_cast<std::size_t>(bi * k_full_blk + t) * k_kv_dim,
                        k_kv_dim,
                        k_eff.data() + static_cast<std::size_t>(bi * k_eff_blk + t) * k_kv_dim);
            std::copy_n(v_full.data() + static_cast<std::size_t>(bi * k_full_blk + t) * k_kv_dim,
                        k_kv_dim,
                        v_eff.data() + static_cast<std::size_t>(bi * k_eff_blk + t) * k_kv_dim);
        }
    }

    DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_desc(
        std::vector<dflash2::kernels::BatchDraftWaveDesc>{h_desc});
    DeviceArray<int32_t> block_ids_out(static_cast<std::size_t>(k_b) * k_eff_blk);
    dflash2::kernels::set_batch_draft_params_dev(d_desc.get(), k_b, 255, k_eff_blk, k_pred_k,
                                                 block_ids_out.get(), ctx.stream.get());

    DeviceArray<uint16_t> gathered_emb(static_cast<std::size_t>(k_b * k_eff_blk) * 2048u);
    dflash2::kernels::gather_embed_stage_batched_dev(
        d_desc.get(), reinterpret_cast<__nv_bfloat16*>(gathered_emb.get()), k_b, k_eff_blk, 2048,
        ctx.stream.get());

    DeviceArray<uint16_t> d_q_full(to_bf16(q_full));
    DeviceArray<uint16_t> d_k_full(to_bf16(k_full));
    DeviceArray<uint16_t> d_v_full(to_bf16(v_full));
    DeviceArray<uint16_t> d_q_eff(to_bf16(q_eff));
    DeviceArray<uint16_t> d_k_eff(to_bf16(k_eff));
    DeviceArray<uint16_t> d_v_eff(to_bf16(v_eff));
    DeviceArray<uint16_t> out_eff(static_cast<std::size_t>(k_b * k_eff_blk) * k_q_dim);
    DeviceArray<uint16_t> out_ref(static_cast<std::size_t>(k_b * k_full_blk) * k_q_dim);

    dflash2::kernels::block_attention_batched_dev(
        reinterpret_cast<const __nv_bfloat16*>(d_q_eff.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_k_eff.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_v_eff.get()), d_desc.get(), k_off, v_off,
        reinterpret_cast<__nv_bfloat16*>(out_eff.get()), k_b, k_eff_blk, k_q_heads, k_kv_heads,
        k_head_dim, k_ring_slots, k_ring_slots, true, ctx.stream.get());

    for (int bi = 0; bi < k_b; ++bi) {
        dflash2::kernels::block_attention(
            reinterpret_cast<const __nv_bfloat16*>(d_q_full.get()) +
                static_cast<std::size_t>(bi * k_full_blk) * k_q_dim,
            reinterpret_cast<const __nv_bfloat16*>(d_k_full.get()) +
                static_cast<std::size_t>(bi * k_full_blk) * k_kv_dim,
            reinterpret_cast<const __nv_bfloat16*>(d_v_full.get()) +
                static_cast<std::size_t>(bi * k_full_blk) * k_kv_dim,
            h_desc.kv_ring_base[bi] + k_off, h_desc.kv_ring_base[bi] + v_off,
            reinterpret_cast<__nv_bfloat16*>(out_ref.get()) +
                static_cast<std::size_t>(bi * k_full_blk) * k_q_dim,
            k_full_blk, k_q_heads, k_kv_heads, k_head_dim, nullptr,
            prefixes[static_cast<std::size_t>(bi)], k_ring_slots, k_ring_slots, true,
            ctx.stream.get());
    }
    ctx.sync();

    SEPPIA_TEST_CHECK(gathered_emb.download() == embed_ref);
    const auto flat_ids = block_ids_out.download();
    for (int bi = 0; bi < k_b; ++bi) {
        const DeviceParams p = pbufs[static_cast<std::size_t>(bi)].download()[0];
        SEPPIA_TEST_EQ(p.block_ids[0], 50 + bi * 13);
        SEPPIA_TEST_EQ(p.block_ids[1], 255);
        SEPPIA_TEST_EQ(flat_ids[static_cast<std::size_t>(bi * k_eff_blk + 0)], 50 + bi * 13);
        SEPPIA_TEST_EQ(flat_ids[static_cast<std::size_t>(bi * k_eff_blk + 1)], 255);
        SEPPIA_TEST_EQ(p.draft_count, k_pred_k);
    }

    const auto got_eff = bf16_download(out_eff);
    const auto got_full = bf16_download(out_ref);
    std::vector<double> ref_eff(got_eff.size());
    for (int bi = 0; bi < k_b; ++bi) {
        for (int t = 0; t < k_eff_blk; ++t) {
            for (int c = 0; c < k_q_dim; ++c) {
                ref_eff[static_cast<std::size_t>(bi * k_eff_blk + t) * k_q_dim + c] =
                    static_cast<double>(
                        got_full[static_cast<std::size_t>(bi * k_full_blk + t) * k_q_dim + c]);
            }
        }
    }
    OracleCheck chk_causal{"dflash2_causal_eff_blk2_vs_blk8", 1e-2, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk_causal(got_eff, ref_eff));
}

void write_synthetic_dflash2_checkpoint(const std::filesystem::path& dir, Rng& rng,
                                        bool is_causal = true) {
    constexpr int k_hidden = 2048;
    constexpr int k_inter = 512;
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_q_dim = k_q_heads * k_head_dim;
    constexpr int k_kv_dim = k_kv_heads * k_head_dim;
    constexpr int k_vocab = 256;
    constexpr int k_rank = 128;
    constexpr int k_conv_taps = 2;
    constexpr int k_conv_group = 16;
    constexpr int k_conv_out = 2 * k_conv_taps * (k_hidden / k_conv_group);

    {
        std::ofstream out(dir / "config.json");
        out << "{\n"
            << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
            << "  \"hidden_size\": 2048,\n"
            << "  \"intermediate_size\": 512,\n"
            << "  \"num_hidden_layers\": 1,\n"
            << "  \"num_attention_heads\": 16,\n"
            << "  \"num_key_value_heads\": 2,\n"
            << "  \"head_dim\": 128,\n"
            << "  \"vocab_size\": 256,\n"
            << "  \"sliding_window\": 256,\n"
            << "  \"use_sliding_window\": true,\n"
            << "  \"is_causal\": " << (is_causal ? "true" : "false") << ",\n"
            << "  \"rms_norm_eps\": 1e-6,\n"
            << "  \"rope_theta\": 10000000.0,\n"
            << "  \"dflash_config\": {\n"
            << "    \"block_size\": 8,\n"
            << "    \"mask_token_id\": 255,\n"
            << "    \"conv_kernel_size\": 2,\n"
            << "    \"conv_group_size\": 16,\n"
            << "    \"selector_rank\": 128,\n"
            << "    \"selector_top_k\": 16,\n"
            << "    \"output_multiplier\": 1.0,\n"
            << "    \"final_logit_softcapping\": 0.0,\n"
            << "    \"target_layer_ids\": [0]\n"
            << "  }\n"
            << "}";
    }

    struct TensorEntry {
        std::string name;
        std::vector<int64_t> shape;
        std::size_t off_begin = 0;
        std::size_t off_end = 0;
    };
    std::vector<TensorEntry> entries;
    std::vector<uint16_t> blob;

    auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, double scale,
                        double bias = 0.0) {
        std::size_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<std::size_t>(d);
        const std::size_t b0 = blob.size() * sizeof(uint16_t);
        const auto vals = to_bf16(randn_bf16(rng, elems, scale));
        if (bias != 0.0) {
            std::vector<uint16_t> shifted(elems);
            for (std::size_t i = 0; i < elems; ++i) {
                shifted[i] = f32_to_bf16(bf16_to_f32(vals[i]) + static_cast<float>(bias));
            }
            blob.insert(blob.end(), shifted.begin(), shifted.end());
        } else {
            blob.insert(blob.end(), vals.begin(), vals.end());
        }
        const std::size_t b1 = blob.size() * sizeof(uint16_t);
        entries.push_back(TensorEntry{name, std::move(shape), b0, b1});
    };

    add_bf16("fc.weight", {k_hidden, k_hidden}, 0.04);
    add_bf16("hidden_norm.weight", {k_hidden}, 0.05, 1.0);
    add_bf16("norm.weight", {k_hidden}, 0.05, 1.0);
    add_bf16("candidate_selector.hidden_projection.weight", {k_rank, k_hidden}, 0.04);
    add_bf16("candidate_selector.predecessor_codebook", {k_vocab, k_rank}, 0.15);
    add_bf16("candidate_selector.successor_codebook", {k_vocab, k_rank}, 0.15);
    add_bf16("layers.0.input_layernorm.weight", {k_hidden}, 0.05, 1.0);
    add_bf16("layers.0.post_attention_layernorm.weight", {k_hidden}, 0.05, 1.0);
    add_bf16("layers.0.self_attn.q_norm.weight", {k_head_dim}, 0.05, 1.0);
    add_bf16("layers.0.self_attn.k_norm.weight", {k_head_dim}, 0.05, 1.0);
    add_bf16("layers.0.self_attn.q_proj.weight", {k_q_dim, k_hidden}, 0.04);
    add_bf16("layers.0.self_attn.k_proj.weight", {k_kv_dim, k_hidden}, 0.04);
    add_bf16("layers.0.self_attn.v_proj.weight", {k_kv_dim, k_hidden}, 0.04);
    add_bf16("layers.0.self_attn.o_proj.weight", {k_hidden, k_q_dim}, 0.04);
    add_bf16("layers.0.mlp.gate_proj.weight", {k_inter, k_hidden}, 0.04);
    add_bf16("layers.0.mlp.up_proj.weight", {k_inter, k_hidden}, 0.04);
    add_bf16("layers.0.mlp.down_proj.weight", {k_hidden, k_inter}, 0.04);
    add_bf16("layers.0.attention_conv.base_kernel", {2, k_conv_taps, k_hidden}, 0.1);
    add_bf16("layers.0.attention_conv.kernel_projection.weight", {k_conv_out, k_hidden}, 0.04);
    add_bf16("layers.0.mlp_conv.base_kernel", {2, k_conv_taps, k_hidden}, 0.1);
    add_bf16("layers.0.mlp_conv.kernel_projection.weight", {k_conv_out, k_hidden}, 0.04);

    std::string header = "{";
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) header += ",";
        header += "\"" + entries[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (std::size_t d = 0; d < entries[i].shape.size(); ++d) {
            if (d > 0) header += ",";
            header += std::to_string(entries[i].shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(entries[i].off_begin) + "," +
                  std::to_string(entries[i].off_end) + "]}";
    }
    header += "}";
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    sf.write(header.data(), static_cast<std::streamsize>(header.size()));
    sf.write(reinterpret_cast<const char*>(blob.data()),
             static_cast<std::streamsize>(blob.size() * sizeof(uint16_t)));
}

void test_dflash2_batched_cap_and_graph_parity(GpuContext& ctx) {
    Rng rng(1337);
    constexpr int k_hidden = 2048;
    constexpr int k_vocab = 256;
    constexpr int k_top_k = 16;

    DeviceArray<uint16_t> embed_dev(to_bf16(randn_bf16(rng, k_vocab * k_hidden, 0.3)));
    DeviceArray<uint16_t> unembed_dev(to_bf16(randn_bf16(rng, k_vocab * k_hidden, 0.4)));
    draft::SharedWeights base_shared{};
    base_shared.embed = weights::Dense{embed_dev.get(), nullptr, nullptr, nullptr, k_vocab,
                                       k_hidden, 0, weights::DenseFormat::bf16};
    base_shared.unembed = weights::Dense{unembed_dev.get(), nullptr, nullptr, nullptr, k_vocab,
                                         k_hidden, 0, weights::DenseFormat::bf16};
    base_shared.valid_vocab_size = k_vocab;

    auto read_slot_proposal = [&](const DFlash2& df, int slot, int& out_count, int& out_max_tokens) {
        const draft::Proposal prop = df.proposal_buffers_slot(slot);
        out_max_tokens = prop.max_tokens;
        int32_t cnt = 0;
        std::vector<int32_t> toks(static_cast<std::size_t>(prop.max_tokens), -1);
        CUDA_CHECK(cudaMemcpyAsync(&cnt, prop.count_dev, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(toks.data(), prop.tokens_dev,
                                   static_cast<std::size_t>(prop.max_tokens) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        ctx.sync();
        out_count = cnt;
        return toks;
    };

    auto run_suite = [&](bool is_causal, const draft::SharedWeights& shared, bool is_sharded) {
        const seppia::test::TempDir tmp(is_causal ? "seppia_dflash2_batched_causal"
                                                  : "seppia_dflash2_batched_noncausal");
        write_synthetic_dflash2_checkpoint(tmp.path(), rng, is_causal);

        draft::Settings settings{};
        settings.weights_path = tmp.path();
        settings.max_tokens = 7;
        settings.min_confidence = 0.0f;
        settings.min_confidence_explicit = true;
        settings.weight_format = weights::DenseFormat::bf16;

        perf::state().reset();
        DFlash2 df_graph(settings, ctx.facts, true, tmp.path(), shared, 256, ctx.stream.get());
        DFlash2 df_eager(settings, ctx.facts, false, tmp.path(), shared, 256, ctx.stream.get());
        df_graph.configure_slots(4, ctx.stream.get());
        df_eager.configure_slots(4, ctx.stream.get());
        {
            std::lock_guard<std::mutex> lk(perf::state().notes_mu);
            SEPPIA_TEST_EQ(perf::state().notes.count("draft_topk_fallback"), std::size_t{0});
        }

        const std::array<int, 4> init_lens = {12, 20, 28, 36};
        std::array<int, 4> cur_pos = init_lens;
        for (int s = 0; s < 4; ++s) {
            const int len = init_lens[static_cast<std::size_t>(s)];
            std::vector<int32_t> ptoks(static_cast<std::size_t>(len));
            for (int i = 0; i < len; ++i) {
                ptoks[static_cast<std::size_t>(i)] = (s * 29 + i * 7) % 250;
            }
            DeviceArray<uint16_t> ptaps(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(len) * k_hidden, 0.3)));
            df_graph.note_prompt_slot(s, ptoks, ptaps.get(), 0, ctx.stream.get());
            df_eager.note_prompt_slot(s, ptoks, ptaps.get(), 0, ctx.stream.get());
            ctx.sync();
        }

        auto run_wave_parity = [&](std::span<const int> slots, std::span<const int> caps,
                                   int rounds, bool expect_fallback) {
            SEPPIA_TEST_EQ(slots.size(), caps.size());
            for (int rnd = 0; rnd < rounds; ++rnd) {
                perf::state().reset();
                std::vector<std::vector<int32_t>> tok_vecs(slots.size());
                std::vector<DeviceArray<uint16_t>> tap_bufs;
                tap_bufs.reserve(slots.size());
                std::vector<draft::BatchAdvanceReq> reqs(slots.size());

                for (std::size_t i = 0; i < slots.size(); ++i) {
                    const int s = slots[i];
                    const int n_ver = 1 + ((rnd + static_cast<int>(i)) % 2);
                    tok_vecs[i].resize(static_cast<std::size_t>(n_ver));
                    for (int j = 0; j < n_ver; ++j) {
                        tok_vecs[i][static_cast<std::size_t>(j)] =
                            (s * 31 + rnd * 17 + j * 5 + 3) % 250;
                    }
                    tap_bufs.emplace_back(
                        to_bf16(randn_bf16(rng, static_cast<std::size_t>(n_ver) * k_hidden, 0.35)));
                    reqs[i].slot = s;
                    reqs[i].verified_tokens = tok_vecs[i];
                    reqs[i].verified_taps_bf16_dev = tap_bufs.back().get();
                    reqs[i].first_verified_pos = cur_pos[static_cast<std::size_t>(s)] + 1;
                    reqs[i].temperature = 0.0f;
                    reqs[i].seed = static_cast<uint64_t>(100 + rnd * 10 + i);
                    reqs[i].skip_draft = false;
                    reqs[i].max_draft_tokens = caps[i];
                    cur_pos[static_cast<std::size_t>(s)] += n_ver;
                }

                df_graph.advance_batch(reqs, ctx.stream.get());
                ctx.sync();
                {
                    std::lock_guard<std::mutex> lk(perf::state().notes_mu);
                    SEPPIA_TEST_EQ(perf::state().notes.count("dflash2_batch_graph_fallback"),
                                   std::size_t{0});
                    if (expect_fallback) {
                        const auto it = perf::state().notes.find("draft_topk_fallback");
                        SEPPIA_TEST_CHECK(it != perf::state().notes.end());
                        SEPPIA_TEST_EQ(it->second.first, std::size_t{1});
                    } else {
                        SEPPIA_TEST_EQ(perf::state().notes.count("draft_topk_fallback"),
                                       std::size_t{0});
                    }
                }

                df_eager.advance_batch(reqs, ctx.stream.get());
                ctx.sync();

                for (std::size_t i = 0; i < slots.size(); ++i) {
                    const int s = slots[i];
                    const int cap_k = caps[i];
                    int g_cnt = 0, g_max = 0, e_cnt = 0, e_max = 0;
                    const auto g_toks = read_slot_proposal(df_graph, s, g_cnt, g_max);
                    const auto e_toks = read_slot_proposal(df_eager, s, e_cnt, e_max);
                    SEPPIA_TEST_EQ(g_max, cap_k);
                    SEPPIA_TEST_EQ(e_max, cap_k);
                    SEPPIA_TEST_CHECK(g_cnt >= 1 && g_cnt <= cap_k);
                    SEPPIA_TEST_EQ(g_cnt, cap_k);
                    SEPPIA_TEST_EQ(e_cnt, cap_k);
                    SEPPIA_TEST_CHECK(g_toks == e_toks);
                }
            }
        };

        const std::array<int, 3> b3_a = {0, 1, 2};
        const std::array<int, 3> b3_b = {1, 2, 3};
        const std::array<int, 3> cap3_1 = {1, 1, 1};
        run_wave_parity(b3_a, cap3_1, 2, false);
        run_wave_parity(b3_b, cap3_1, 2, false);

        const std::array<int, 2> b2 = {0, 3};
        const std::array<int, 2> cap2_3 = {3, 3};
        run_wave_parity(b2, cap2_3, 2, false);

        const std::array<int, 2> cap2_het = {1, 3};
        run_wave_parity(b2, cap2_het, 2, false);

        const std::array<int, 1> b1_cap = {2};
        const std::array<int, 1> cap1_2 = {2};
        run_wave_parity(b1_cap, cap1_2, 2, false);

        const std::array<int, 2> cap2_7 = {7, 7};
        run_wave_parity(b2, cap2_7, 2, !is_sharded);

        df_graph.save_checkpoint_slot(0, ctx.stream.get());
        run_wave_parity(b2, cap2_het, 1, false);
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(0).max_tokens, 1);
        df_graph.restore_checkpoint_slot(0, ctx.stream.get());
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(0).max_tokens, 7);
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(1).max_tokens, 1);
        df_graph.clone_checkpoint_slot(0, 1, ctx.stream.get());
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(1).max_tokens, 7);
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(2).max_tokens, 2);
        const std::array<int32_t, 1> adopt_ctx{16};
        df_graph.adopt_checkpoint_slot(2, adopt_ctx, ctx.stream.get());
        SEPPIA_TEST_EQ(df_graph.proposal_buffers_slot(2).max_tokens, 7);
        ctx.sync();
    };

    run_suite(true, base_shared, false);
    run_suite(false, base_shared, false);

    struct ShardedCbCtx {
        weights::Dense unembed{};
        const gpu::Facts* facts = nullptr;
        const gpu::Paths* paths = nullptr;
        float* stage_vals = nullptr;
        int32_t* stage_ids = nullptr;
        int total_calls = 0;
        int graph_calls = 0;
    };
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(k_vocab);
    DeviceArray<float> cb_stage_vals(
        static_cast<std::size_t>(seppia::kernels::dense::k_max_decode_m) * n_blocks * k_top_k);
    DeviceArray<int32_t> cb_stage_ids(
        static_cast<std::size_t>(seppia::kernels::dense::k_max_decode_m) * n_blocks * k_top_k);
    const gpu::Paths cb_paths{};
    ShardedCbCtx cb_ctx{
        base_shared.unembed, &ctx.facts, &cb_paths, cb_stage_vals.get(), cb_stage_ids.get(), 0, 0};
    auto sharded_fn = [](const void* raw_ctx, const void* pred_hidden, int rows, int valid_vocab,
                         int top_k, float output_multiplier, float pre_cap, int32_t* cand_ids_out,
                         float* unary_logits_out, Stream stream, bool use_graph) {
        auto* c = const_cast<ShardedCbCtx*>(static_cast<const ShardedCbCtx*>(raw_ctx));
        ++c->total_calls;
        if (use_graph) ++c->graph_calls;
        const int blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
        seppia::kernels::dense::gemv_topk(pred_hidden, rows, c->unembed.cols, c->unembed,
                                          valid_vocab, top_k, c->stage_vals, c->stage_ids,
                                          *c->facts, *c->paths, stream);
        dflash2::kernels::topk_merge(c->stage_vals, c->stage_ids, rows, blocks, top_k,
                                     output_multiplier, pre_cap, cand_ids_out, unary_logits_out,
                                     stream);
    };
    draft::SharedWeights sharded_shared = base_shared;
    sharded_shared.sharded_unembed = draft::ShardedUnembedTopk{&cb_ctx, +sharded_fn};
    run_suite(true, sharded_shared, true);
    SEPPIA_TEST_CHECK(cb_ctx.total_calls > 0 && cb_ctx.graph_calls > 0);
}

bool is_dfs_ordered_tree(const TreeSpec& spec) noexcept {
    if (!validate_tree_spec(spec)) return false;
    std::array<int, k_max_tree_nodes> sub_sz{};
    for (int i = 0; i < spec.count; ++i) sub_sz[static_cast<std::size_t>(i)] = 1;
    for (int i = spec.count - 1; i >= 1; --i) {
        sub_sz[static_cast<std::size_t>(spec.parent[i])] += sub_sz[static_cast<std::size_t>(i)];
    }
    if (sub_sz[0] != spec.count) return false;
    std::array<int, k_max_tree_nodes> open_node{};
    std::array<int, k_max_tree_nodes> open_end{};
    int top = 0;
    open_node[0] = 0;
    open_end[0] = sub_sz[0];
    for (int i = 1; i < spec.count; ++i) {
        while (top >= 0 && open_end[static_cast<std::size_t>(top)] == i) --top;
        if (top < 0 || static_cast<int>(spec.parent[i]) != open_node[static_cast<std::size_t>(top)]) {
            return false;
        }
        const int end_i = i + sub_sz[static_cast<std::size_t>(i)];
        if (end_i > open_end[static_cast<std::size_t>(top)]) return false;
        ++top;
        open_node[static_cast<std::size_t>(top)] = i;
        open_end[static_cast<std::size_t>(top)] = end_i;
    }
    for (int p = 0; p < spec.count; ++p) {
        int prev_sz = 0;
        for (int i = p + 1; i < spec.count; ++i) {
            if (static_cast<int>(spec.parent[i]) == p) {
                if (sub_sz[static_cast<std::size_t>(i)] < prev_sz) return false;
                prev_sz = sub_sz[static_cast<std::size_t>(i)];
            }
        }
    }
    return true;
}

void test_int4_g32_and_fused_swiglu(GpuContext& ctx) {
    Rng rng(1409);
    struct GemvShape {
        int m;
        int rows;
        int cols;
        bool add;
    };
    const GemvShape gemv_shapes[] = {
        {1, 512, 2048, false},
        {7, 1024, 2048, false},
        {8, 2048, 2048, true},
        {21, 512, 2048, false},
        {28, 1024, 2048, true},
    };
    for (const GemvShape& sh : gemv_shapes) {
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.cols, 0.3);
        const auto w_f = randn_bf16(rng, static_cast<std::size_t>(sh.rows) * sh.cols, 0.25);
        const auto init_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.rows, 0.4);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<uint32_t> q32(static_cast<std::size_t>(sh.rows) * (sh.cols / 8));
        DeviceArray<uint16_t> s32(static_cast<std::size_t>(sh.rows) * (sh.cols / 32));
        dflash2::kernels::quantize_int4_g32(reinterpret_cast<const __nv_bfloat16*>(w_dev.get()),
                                            sh.rows, sh.cols, q32.get(), s32.get(),
                                            ctx.stream.get());
        const weights::Dense w_g32{q32.get(), s32.get(), nullptr, nullptr, sh.rows, sh.cols, 32,
                                   weights::DenseFormat::int4};

        DeviceArray<uint16_t> out_no_l2(to_bf16(init_f));
        DeviceArray<uint16_t> out_l2(to_bf16(init_f));
        dflash2::kernels::int4_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                                         sh.m, w_g32,
                                         reinterpret_cast<__nv_bfloat16*>(out_no_l2.get()), sh.add,
                                         ctx.stream.get(), false);
        dflash2::kernels::int4_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                                         sh.m, w_g32,
                                         reinterpret_cast<__nv_bfloat16*>(out_l2.get()), sh.add,
                                         ctx.stream.get(), true);
        ctx.sync();
        SEPPIA_TEST_CHECK(out_no_l2.download() == out_l2.download());

        const auto q_h = q32.download();
        const auto s_h = s32.download();
        const int ng = sh.cols / 32;
        std::vector<double> w_exact(static_cast<std::size_t>(sh.rows) * sh.cols);
        for (int r = 0; r < sh.rows; ++r) {
            for (int c = 0; c < sh.cols; ++c) {
                const std::size_t w_idx = static_cast<std::size_t>(r) * (sh.cols / 8) +
                                          static_cast<std::size_t>(c >> 7) * 16u +
                                          static_cast<std::size_t>((c & 31) >> 3) * 4u +
                                          static_cast<std::size_t>((c & 127) >> 5);
                const uint32_t qw = q_h[w_idx];
                const int qi = static_cast<int>((qw >> (4 * (c & 7))) & 0x0Fu) - 8;
                const float sc = seppia::kernels::quant_f16_to_f32(
                    s_h[static_cast<std::size_t>(r) * ng + (c >> 5)]);
                w_exact[static_cast<std::size_t>(r) * sh.cols + c] = static_cast<double>(qi) * sc;
            }
        }
        std::vector<double> ref(static_cast<std::size_t>(sh.m) * sh.rows, 0.0);
        for (int mi = 0; mi < sh.m; ++mi) {
            for (int r = 0; r < sh.rows; ++r) {
                double acc =
                    sh.add ? static_cast<double>(init_f[static_cast<std::size_t>(mi) * sh.rows + r])
                           : 0.0;
                for (int c = 0; c < sh.cols; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(mi) * sh.cols + c]) *
                           w_exact[static_cast<std::size_t>(r) * sh.cols + c];
                }
                ref[static_cast<std::size_t>(mi) * sh.rows + r] = acc;
            }
        }
        OracleCheck chk{"dflash2_int4_g32_gemv", 1.5e-2, 1.5e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_no_l2), ref));
    }

    for (const int grp : {128, 32}) {
        for (const int m : {1, 7, 14, 28}) {
            constexpr int k_inter = 512;
            constexpr int k_cols = 2048;
            const auto x_f = randn_bf16(rng, static_cast<std::size_t>(m) * k_cols, 0.3);
            const auto w_f = randn_bf16(rng, static_cast<std::size_t>(2 * k_inter) * k_cols, 0.25);
            DeviceArray<uint16_t> x_dev(to_bf16(x_f));
            DeviceArray<uint16_t> w_dev(to_bf16(w_f));
            DeviceArray<uint32_t> q_dev(static_cast<std::size_t>(2 * k_inter) * (k_cols / 8));
            DeviceArray<uint16_t> s_dev(static_cast<std::size_t>(2 * k_inter) * (k_cols / grp));
            if (grp == 32) {
                dflash2::kernels::quantize_int4_g32(
                    reinterpret_cast<const __nv_bfloat16*>(w_dev.get()), 2 * k_inter, k_cols,
                    q_dev.get(), s_dev.get(), ctx.stream.get());
            } else {
                dflash2::kernels::quantize_int4_g128(
                    reinterpret_cast<const __nv_bfloat16*>(w_dev.get()), 2 * k_inter, k_cols,
                    q_dev.get(), s_dev.get(), ctx.stream.get());
            }
            const weights::Dense w_fc1{q_dev.get(), s_dev.get(), nullptr, nullptr, 2 * k_inter,
                                       k_cols, grp, weights::DenseFormat::int4};

            DeviceArray<uint16_t> fused_out(static_cast<std::size_t>(m) * k_inter);
            DeviceArray<uint16_t> fused_l2(static_cast<std::size_t>(m) * k_inter);
            DeviceArray<uint16_t> fc1_tmp(static_cast<std::size_t>(m) * 2 * k_inter);
            DeviceArray<uint16_t> ref_out(static_cast<std::size_t>(m) * k_inter);

            dflash2::kernels::int4_gemv_swiglu_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, w_fc1,
                reinterpret_cast<__nv_bfloat16*>(fused_out.get()), ctx.stream.get(), false);
            dflash2::kernels::int4_gemv_swiglu_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, w_fc1,
                reinterpret_cast<__nv_bfloat16*>(fused_l2.get()), ctx.stream.get(), true);
            dflash2::kernels::int4_gemv_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, w_fc1,
                reinterpret_cast<__nv_bfloat16*>(fc1_tmp.get()), false, ctx.stream.get(), false);
            seppia::kernels::norm::swiglu(reinterpret_cast<const __nv_bfloat16*>(fc1_tmp.get()),
                                          reinterpret_cast<__nv_bfloat16*>(ref_out.get()), m,
                                          k_inter, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(fused_out.download() == fused_l2.download());
            OracleCheck chk{"dflash2_int4_gemv_swiglu", 2e-2, 2e-2, 1.0};
            SEPPIA_TEST_CHECK(chk(bf16_download(fused_out), to_f64(bf16_download(ref_out))));
        }
    }
}

void test_q4_compact_shortlist_topk(GpuContext& ctx) {
    Rng rng(1511);
    constexpr int k_cols = 2048;
    constexpr int k_full_vocab = 4096;
    constexpr int k_prefix = 2048;
    constexpr int k_hot = 512;
    constexpr int k_total = k_prefix + k_hot;
    constexpr int k_top_k = 16;

    std::vector<int32_t> row_map(k_total);
    for (int i = 0; i < k_prefix; ++i) row_map[static_cast<std::size_t>(i)] = i;
    for (int i = 0; i < k_hot; ++i) {
        row_map[static_cast<std::size_t>(k_prefix + i)] = k_prefix + i * 3;
    }
    const int32_t hot_spike_slot = k_prefix + 17;
    const int32_t hot_spike_real = row_map[static_cast<std::size_t>(hot_spike_slot)];
    const int32_t pfx_spike_real = 777;
    DeviceArray<int32_t> d_row_map(row_map);

    auto run_format_case = [&](const weights::Dense& w_full, const std::vector<float>& x_f, int m,
                               bool expect_hot_spike_row0, bool expect_pfx_spike_row1) {
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        const std::size_t q4_bytes = q4_lm_head_bytes(k_prefix, k_cols);
        DeviceArray<uint8_t> q4_tiles(q4_bytes);
        dflash2::kernels::repack_to_q4_tiles(w_full, k_prefix, q4_tiles.get(), ctx.stream.get());

        weights::Dense hot_w = w_full;
        hot_w.rows = k_total;
        hot_w.row_map = d_row_map.get();

        const int q4_blocks = q4_topk_blocks(k_prefix);
        const int hot_blocks = q4_hot_tail_blocks(k_total - k_prefix);
        const int total_chunks = q4_blocks + hot_blocks;
        const int nblocks = k_cols / 32;

        DeviceArray<int32_t> q8_qs(static_cast<std::size_t>(m) * nblocks * 8u);
        DeviceArray<float> q8_d(static_cast<std::size_t>(m) * nblocks);
        DeviceArray<float> sv_a(static_cast<std::size_t>(m) * total_chunks * k_top_k);
        DeviceArray<int32_t> si_a(static_cast<std::size_t>(m) * total_chunks * k_top_k);
        DeviceArray<int32_t> ids_a(static_cast<std::size_t>(m) * k_top_k);
        DeviceArray<float> vals_a(static_cast<std::size_t>(m) * k_top_k);

        DeviceArray<float> sv_b(static_cast<std::size_t>(m) * total_chunks * k_top_k);
        DeviceArray<int32_t> si_b(static_cast<std::size_t>(m) * total_chunks * k_top_k);
        DeviceArray<int32_t> ids_b(static_cast<std::size_t>(m) * k_top_k);
        DeviceArray<float> vals_b(static_cast<std::size_t>(m) * k_top_k);

        dflash2::kernels::q4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m,
                                          k_cols, q4_tiles.get(), k_prefix, hot_w, k_total,
                                          k_top_k, q8_qs.get(), q8_d.get(), sv_a.get(), si_a.get(),
                                          ctx.stream.get(), false);
        dflash2::kernels::topk_merge(sv_a.get(), si_a.get(), m, total_chunks, k_top_k, 1.0f, 0.0f,
                                     ids_a.get(), vals_a.get(), ctx.stream.get(), d_row_map.get());

        dflash2::kernels::q4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m,
                                          k_cols, q4_tiles.get(), k_prefix, hot_w, k_total,
                                          k_top_k, q8_qs.get(), q8_d.get(), sv_b.get(), si_b.get(),
                                          ctx.stream.get(), true);
        dflash2::kernels::topk_merge(sv_b.get(), si_b.get(), m, total_chunks, k_top_k, 1.0f, 0.0f,
                                     ids_b.get(), vals_b.get(), ctx.stream.get(), d_row_map.get());

        DeviceArray<float> logits_full(static_cast<std::size_t>(m) * k_full_vocab);
        seppia::kernels::dense::gemv(x_dev.get(), m, k_cols, w_full, logits_full.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto h_ids_a = ids_a.download();
        const auto h_ids_b = ids_b.download();
        const auto h_vals_a = vals_a.download();
        const auto h_vals_b = vals_b.download();
        SEPPIA_TEST_CHECK(h_ids_a == h_ids_b);
        SEPPIA_TEST_CHECK(h_vals_a == h_vals_b);

        const auto h_logits = logits_full.download();
        if (expect_hot_spike_row0) {
            SEPPIA_TEST_EQ(h_ids_a[0], hot_spike_real);
        }
        if (expect_pfx_spike_row1 && m >= 2) {
            SEPPIA_TEST_EQ(h_ids_a[static_cast<std::size_t>(k_top_k)], pfx_spike_real);
        }

        int hits = 0;
        int total_top = 0;
        for (int r = 0; r < m; ++r) {
            std::vector<int32_t> active_real = row_map;
            const float* lrow = h_logits.data() + static_cast<std::size_t>(r) * k_full_vocab;
            std::partial_sort(active_real.begin(), active_real.begin() + k_top_k, active_real.end(),
                              [lrow](int32_t a, int32_t b) {
                                  if (lrow[a] != lrow[b]) return lrow[a] > lrow[b];
                                  return a < b;
                              });
            for (int k = 0; k < k_top_k; ++k) {
                const int32_t got_id = h_ids_a[static_cast<std::size_t>(r) * k_top_k + k];
                SEPPIA_TEST_CHECK(got_id >= 0 && got_id < k_full_vocab);
                SEPPIA_TEST_CHECK(std::isfinite(h_vals_a[static_cast<std::size_t>(r) * k_top_k + k]));
                if (k > 0) {
                    SEPPIA_TEST_CHECK(h_vals_a[static_cast<std::size_t>(r) * k_top_k + k - 1] >=
                                      h_vals_a[static_cast<std::size_t>(r) * k_top_k + k]);
                }
            }
            for (int k = 0; k < 8; ++k) {
                const int32_t target = active_real[static_cast<std::size_t>(k)];
                bool found = false;
                for (int j = 0; j < k_top_k; ++j) {
                    if (h_ids_a[static_cast<std::size_t>(r) * k_top_k + j] == target) {
                        found = true;
                        break;
                    }
                }
                if (found) ++hits;
                ++total_top;
            }
        }
        SEPPIA_TEST_CHECK(static_cast<double>(hits) >= 0.85 * static_cast<double>(total_top));
    };

    auto x28_f = randn_bf16(rng, static_cast<std::size_t>(28) * k_cols, 0.35);
    auto w_bf16_f = randn_bf16(rng, static_cast<std::size_t>(k_full_vocab) * k_cols, 0.25);
    for (int c = 0; c < k_cols; ++c) {
        w_bf16_f[static_cast<std::size_t>(hot_spike_real) * k_cols + c] =
            2.5f * x28_f[static_cast<std::size_t>(c)];
        w_bf16_f[static_cast<std::size_t>(pfx_spike_real) * k_cols + c] =
            2.5f * x28_f[static_cast<std::size_t>(k_cols + c)];
    }

    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_bf16_f));
    const weights::Dense w_bf16{w_bf16_dev.get(), nullptr, nullptr, nullptr, k_full_vocab, k_cols,
                                0, weights::DenseFormat::bf16};
    for (const int m : {1, 7, 21, 28}) {
        std::vector<float> xm(x28_f.begin(),
                              x28_f.begin() + static_cast<std::ptrdiff_t>(m * k_cols));
        run_format_case(w_bf16, xm, m, true, m >= 2);
    }

    DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(k_full_vocab) * k_cols);
    DeviceArray<float> w_i8_s(k_full_vocab);
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), k_full_vocab, k_cols, w_i8_q.get(),
                                               w_i8_s.get(), ctx.stream.get());
    const weights::Dense w_i8{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, k_full_vocab, k_cols, 0,
                              weights::DenseFormat::int8};
    {
        std::vector<float> x7(x28_f.begin(), x28_f.begin() + static_cast<std::ptrdiff_t>(7 * k_cols));
        run_format_case(w_i8, x7, 7, true, true);
    }

    const int nblocks = k_cols / 32;
    std::vector<int8_t> q8_qs(static_cast<std::size_t>(k_full_vocab) * k_cols);
    std::vector<uint16_t> q8_ds(static_cast<std::size_t>(k_full_vocab) * nblocks);
    for (int r = 0; r < k_full_vocab; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(
                    amax, std::fabs(w_bf16_f[static_cast<std::size_t>(r) * k_cols + b * 32 + j]));
            }
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            q8_ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(d);
            const float inv_d = (d > 0.0f) ? (1.0f / f16_to_f32(f32_to_f16(d))) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = w_bf16_f[static_cast<std::size_t>(r) * k_cols + b * 32 + j];
                const int q = std::clamp(static_cast<int>(std::nearbyint(v * inv_d)), -127, 127);
                q8_qs[static_cast<std::size_t>(r) * k_cols + b * 32 + j] = static_cast<int8_t>(q);
            }
        }
    }
    DeviceArray<int8_t> d_q8_qs(q8_qs);
    DeviceArray<uint16_t> d_q8_ds(q8_ds);
    const weights::Dense w_q8_split{d_q8_qs.get(), d_q8_ds.get(), nullptr, nullptr, k_full_vocab,
                                    k_cols, 32, weights::DenseFormat::q8_0};
    for (const int m : {7, 21}) {
        std::vector<float> xm(x28_f.begin(),
                              x28_f.begin() + static_cast<std::ptrdiff_t>(m * k_cols));
        run_format_case(w_q8_split, xm, m, true, true);
    }

    const int nchunks = k_cols / 256;
    std::vector<uint8_t> q6_raw(static_cast<std::size_t>(k_full_vocab) * nchunks *
                                sizeof(seppia::kernels::BlockQ6_K));
    for (int r = 0; r < k_full_vocab; ++r) {
        uint8_t* rp = q6_raw.data() + static_cast<std::size_t>(r) * nchunks *
                                          sizeof(seppia::kernels::BlockQ6_K);
        for (int b = 0; b < nchunks; ++b) {
            seppia::kernels::BlockQ6_K blk{};
            blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
            for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int8_t& s : blk.scales) {
                s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
            }
            std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
        }
    }
    DeviceArray<uint8_t> d_q6(q6_raw);
    const weights::Dense w_q6k{d_q6.get(), nullptr, nullptr, nullptr, k_full_vocab, k_cols, 0,
                               weights::DenseFormat::q6_k};
    {
        std::vector<float> x7(x28_f.begin(), x28_f.begin() + static_cast<std::ptrdiff_t>(7 * k_cols));
        run_format_case(w_q6k, x7, 7, false, false);
    }
}

void test_selector_tree_and_batched_lattice(GpuContext& ctx) {
    Rng rng(1613);
    constexpr int k_b = 3;
    constexpr int k_pred = 7;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 256;
    constexpr int k_vocab = 512;
    const int total_rows = k_b * k_pred;

    std::vector<int32_t> cand_ids(static_cast<std::size_t>(total_rows) * k_top_k);
    for (int r = 0; r < total_rows; ++r) {
        for (int k = 0; k < k_top_k; ++k) {
            cand_ids[static_cast<std::size_t>(r) * k_top_k + k] = (r * 23 + k * 11 + 5) % k_vocab;
        }
    }
    const auto unary_f = randn(rng, static_cast<std::size_t>(total_rows) * k_top_k, 1.5);
    const auto h_f = randn_bf16(rng, static_cast<std::size_t>(total_rows) * k_rank, 0.35);
    const auto pred_f = randn_bf16(rng, static_cast<std::size_t>(k_vocab) * k_rank, 0.35);
    const auto succ_f = randn_bf16(rng, static_cast<std::size_t>(k_vocab) * k_rank, 0.35);

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> unary_dev(unary_f);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_bf16(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_bf16(to_bf16(succ_f));
    DeviceArray<uint8_t> pred_q8(static_cast<std::size_t>(k_vocab) * k_rank);
    DeviceArray<float> pred_s8(k_vocab);
    DeviceArray<uint8_t> succ_q8(static_cast<std::size_t>(k_vocab) * k_rank);
    DeviceArray<float> succ_s8(k_vocab);
    seppia::kernels::dense::quantize_int8_rows(pred_bf16.get(), k_vocab, k_rank, pred_q8.get(),
                                               pred_s8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf16.get(), k_vocab, k_rank, succ_q8.get(),
                                               succ_s8.get(), ctx.stream.get());
    DeviceArray<uint32_t> pred_q4(static_cast<std::size_t>(k_vocab) * (k_rank / 8));
    DeviceArray<uint16_t> pred_s4(static_cast<std::size_t>(k_vocab) * (k_rank / 128));
    DeviceArray<uint32_t> succ_q4(static_cast<std::size_t>(k_vocab) * (k_rank / 8));
    DeviceArray<uint16_t> succ_s4(static_cast<std::size_t>(k_vocab) * (k_rank / 128));
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(pred_bf16.get()),
                                         k_vocab, k_rank, pred_q4.get(), pred_s4.get(),
                                         ctx.stream.get());
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(succ_bf16.get()),
                                         k_vocab, k_rank, succ_q4.get(), succ_s4.get(),
                                         ctx.stream.get());

    const std::array<std::pair<weights::Dense, weights::Dense>, 3> cb_pairs = {{
        {weights::Dense{pred_bf16.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::DenseFormat::bf16},
         weights::Dense{succ_bf16.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::DenseFormat::bf16}},
        {weights::Dense{pred_q8.get(), pred_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::DenseFormat::int8},
         weights::Dense{succ_q8.get(), succ_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::DenseFormat::int8}},
        {weights::Dense{pred_q4.get(), pred_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                        weights::DenseFormat::int4},
         weights::Dense{succ_q4.get(), succ_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                        weights::DenseFormat::int4}},
    }};

    for (const auto& [pcb, scb] : cb_pairs) {
        DeviceArray<DeviceParams> p_dev(1);
        dflash2::kernels::set_params(p_dev.get(), 42, nullptr, k_vocab - 1, 8, 10, 0.0f, 123u,
                                     ctx.stream.get(), 0, 1.25f, 0.95f, 4, 8, 5, {}, k_vocab);
        dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(),
                                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb,
                                        scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        const DeviceParams out1 = p_dev.download()[0];
        SEPPIA_TEST_CHECK(validate_tree_spec(out1.tree_spec));
        SEPPIA_TEST_CHECK(is_dfs_ordered_tree(out1.tree_spec));
        SEPPIA_TEST_CHECK(validate_tree_spec(out1.tree_spec_evict));
        SEPPIA_TEST_CHECK(is_dfs_ordered_tree(out1.tree_spec_evict));
        SEPPIA_TEST_EQ(out1.tree_spec.count, 8);
        SEPPIA_TEST_EQ(out1.tree_spec_evict.count, 5);
        SEPPIA_TEST_EQ(out1.tree_spec.tokens[0], 42);
        SEPPIA_TEST_EQ(out1.tree_spec_evict.tokens[0], 42);
        SEPPIA_TEST_EQ(out1.tree_meta.probe_count, 2);
        SEPPIA_TEST_EQ(static_cast<int>(out1.tree_meta.probe_nodes[0]), 5);
        SEPPIA_TEST_EQ(static_cast<int>(out1.tree_meta.probe_nodes[1]), 8);
        SEPPIA_TEST_CHECK(out1.tree_meta.probe_exp_tokens[0] >= 1.0f);
        SEPPIA_TEST_CHECK(out1.tree_meta.probe_exp_tokens[1] >= out1.tree_meta.probe_exp_tokens[0]);

        dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(),
                                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb,
                                        scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        const DeviceParams out2 = p_dev.download()[0];
        SEPPIA_TEST_EQ(std::memcmp(&out1.tree_spec, &out2.tree_spec, sizeof(TreeSpec)), 0);
        SEPPIA_TEST_EQ(std::memcmp(&out1.tree_spec_evict, &out2.tree_spec_evict, sizeof(TreeSpec)),
                       0);
    }

    {
        const auto& [pcb, scb] = cb_pairs[0];
        DeviceArray<DeviceParams> p_dev(1);
        for (const int n : {4, 8, 12, 16}) {
            dflash2::kernels::set_params(p_dev.get(), 17, nullptr, k_vocab - 1, 8, 20, 0.6f, 55u,
                                         ctx.stream.get(), 0, 1.4f, 0.95f, 4, n, (n > 5) ? 5 : 0,
                                         {}, k_vocab);
            dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(),
                                            reinterpret_cast<const __nv_bfloat16*>(h_dev.get()),
                                            pcb, scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                            ctx.stream.get());
            ctx.sync();
            const DeviceParams out = p_dev.download()[0];
            SEPPIA_TEST_CHECK(validate_tree_spec(out.tree_spec));
            SEPPIA_TEST_CHECK(is_dfs_ordered_tree(out.tree_spec));
            SEPPIA_TEST_EQ(out.tree_spec.count, n);
            SEPPIA_TEST_CHECK(out.tree_meta.probe_count >= 1 &&
                              out.tree_meta.probe_count <= k_max_tree_probes);
            for (int pi = 1; pi < out.tree_meta.probe_count; ++pi) {
                SEPPIA_TEST_CHECK(out.tree_meta.probe_nodes[pi] >
                                  out.tree_meta.probe_nodes[pi - 1]);
                SEPPIA_TEST_CHECK(out.tree_meta.probe_exp_tokens[pi] >=
                                  out.tree_meta.probe_exp_tokens[pi - 1]);
            }
        }

        dflash2::kernels::set_params(p_dev.get(), 19, nullptr, k_vocab - 1, 8, 20, 0.0f, 0u,
                                     ctx.stream.get(), 0, 0.0f, 0.95f, 4, 8, 5, {}, k_vocab);
        dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(),
                                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb,
                                        scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        const DeviceParams lin = p_dev.download()[0];
        SEPPIA_TEST_CHECK(validate_tree_spec(lin.tree_spec));
        SEPPIA_TEST_EQ(lin.tree_spec.count, 8);
        SEPPIA_TEST_EQ(lin.tree_spec.max_depth, 7);
        SEPPIA_TEST_EQ(lin.tree_spec_evict.count, 5);
        for (int i = 0; i < 8; ++i) {
            SEPPIA_TEST_EQ(static_cast<int>(lin.tree_spec.parent[i]), i - 1);
            SEPPIA_TEST_EQ(static_cast<int>(lin.tree_spec.depth[i]), i);
        }

        SuffixHint hint{};
        hint.match_len = 10;
        hint.count = 4;
        hint.tokens[0] = 509;
        hint.tokens[1] = 508;
        hint.tokens[2] = 507;
        hint.tokens[3] = 506;
        dflash2::kernels::set_params(p_dev.get(), 19, nullptr, k_vocab - 1, 8, 20, 0.0f, 0u,
                                     ctx.stream.get(), 0, 1.25f, 0.95f, 4, 8, 5, hint, k_vocab);
        dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(),
                                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb,
                                        scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        const DeviceParams suf = p_dev.download()[0];
        SEPPIA_TEST_CHECK(validate_tree_spec(suf.tree_spec));
        bool found_graft = false;
        for (int i = 1; i < suf.tree_spec.count; ++i) {
            if (suf.tree_spec.tokens[i] == 509) found_graft = true;
        }
        SEPPIA_TEST_CHECK(found_graft);

        std::vector<int32_t> sent_ids(static_cast<std::size_t>(k_pred) * k_top_k, 0x7FFFFFFF);
        std::vector<float> sent_u(static_cast<std::size_t>(k_pred) * k_top_k,
                                  -std::numeric_limits<float>::infinity());
        for (int s = 0; s < k_pred; ++s) {
            for (int k = 0; k < 2; ++k) {
                sent_ids[static_cast<std::size_t>(s) * k_top_k + k] = 10 + s * 3 + k;
                sent_u[static_cast<std::size_t>(s) * k_top_k + k] = 2.0f - static_cast<float>(k);
            }
        }
        DeviceArray<int32_t> d_sent_ids(sent_ids);
        DeviceArray<float> d_sent_u(sent_u);
        dflash2::kernels::set_params(p_dev.get(), 5, nullptr, k_vocab - 1, 8, 20, 0.0f, 0u,
                                     ctx.stream.get(), 0, 1.25f, 0.95f, 4, 8, 5, {}, k_vocab);
        dflash2::kernels::selector_tree(d_sent_ids.get(), d_sent_u.get(),
                                        reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pcb,
                                        scb, p_dev.get(), k_pred, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        const DeviceParams sent_out = p_dev.download()[0];
        SEPPIA_TEST_CHECK(validate_tree_spec(sent_out.tree_spec));
        for (int i = 0; i < sent_out.tree_spec.count; ++i) {
            SEPPIA_TEST_CHECK(sent_out.tree_spec.tokens[i] >= 0 &&
                              sent_out.tree_spec.tokens[i] < k_vocab);
        }
    }

    const std::array<int, k_b> targets = {4, 6, 8};
    const std::array<int32_t, k_b> anchors = {13, 27, 41};
    const std::array<float, k_b> temps = {0.0f, 0.5f, 0.8f};
    const std::array<float, k_b> tree_temps = {1.25f, 1.40f, 1.60f};
    for (const auto& [pcb, scb] : cb_pairs) {
        std::vector<DeviceArray<DeviceParams>> bat_p;
        std::vector<DeviceArray<DeviceParams>> ref_p;
        dflash2::kernels::BatchDraftWaveDesc desc{};
        for (int bi = 0; bi < k_b; ++bi) {
            bat_p.emplace_back(1);
            ref_p.emplace_back(1);
            desc.params[bi] = bat_p.back().get();
            desc.anchor_token[bi] = anchors[static_cast<std::size_t>(bi)];
            desc.temperature[bi] = temps[static_cast<std::size_t>(bi)];
            desc.tree_target_nodes[bi] = targets[static_cast<std::size_t>(bi)];
            desc.tree_temp[bi] = tree_temps[static_cast<std::size_t>(bi)];
            desc.tree_depth_decay[bi] = 0.95f;
            desc.tree_max_width[bi] = 4;
            dflash2::kernels::set_params(ref_p.back().get(), anchors[static_cast<std::size_t>(bi)],
                                         nullptr, k_vocab - 1, 8, 10,
                                         temps[static_cast<std::size_t>(bi)], 0u, ctx.stream.get(),
                                         0, tree_temps[static_cast<std::size_t>(bi)], 0.95f, 4,
                                         targets[static_cast<std::size_t>(bi)], 0, {}, k_vocab);
        }
        DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_desc(
            std::vector<dflash2::kernels::BatchDraftWaveDesc>{desc});
        dflash2::kernels::selector_tree_batched_dev(
            cand_dev.get(), unary_dev.get(), reinterpret_cast<const __nv_bfloat16*>(h_dev.get()),
            pcb, scb, d_desc.get(), k_b, k_pred, k_top_k, k_rank, 0.0f, ctx.stream.get());
        for (int bi = 0; bi < k_b; ++bi) {
            const std::size_t rbase = static_cast<std::size_t>(bi * k_pred);
            dflash2::kernels::selector_tree(
                cand_dev.get() + rbase * k_top_k, unary_dev.get() + rbase * k_top_k,
                reinterpret_cast<const __nv_bfloat16*>(h_dev.get()) + rbase * k_rank, pcb, scb,
                ref_p[static_cast<std::size_t>(bi)].get(), k_pred, k_top_k, k_rank, 0.0f,
                ctx.stream.get());
        }
        ctx.sync();
        for (int bi = 0; bi < k_b; ++bi) {
            const DeviceParams gb = bat_p[static_cast<std::size_t>(bi)].download()[0];
            const DeviceParams gr = ref_p[static_cast<std::size_t>(bi)].download()[0];
            SEPPIA_TEST_CHECK(validate_tree_spec(gb.tree_spec));
            SEPPIA_TEST_CHECK(is_dfs_ordered_tree(gb.tree_spec));
            SEPPIA_TEST_EQ(gb.tree_spec.count, targets[static_cast<std::size_t>(bi)]);
            SEPPIA_TEST_EQ(std::memcmp(&gb.tree_spec, &gr.tree_spec, sizeof(TreeSpec)), 0);
        }
    }
}

void test_dflash2_codebooks_tree_cascade_e2e(GpuContext& ctx) {
    Rng rng(1721);
    constexpr int k_hidden = 2048;
    constexpr int k_vocab = 256;
    const seppia::test::TempDir tmp("seppia_dflash2_w3_e2e");
    write_synthetic_dflash2_checkpoint(tmp.path(), rng, true);

    DeviceArray<uint16_t> embed_dev(to_bf16(randn_bf16(rng, k_vocab * k_hidden, 0.3)));
    DeviceArray<uint16_t> unembed_dev(to_bf16(randn_bf16(rng, k_vocab * k_hidden, 0.4)));
    draft::SharedWeights shared{};
    shared.embed = weights::Dense{embed_dev.get(), nullptr, nullptr, nullptr, k_vocab, k_hidden, 0,
                                  weights::DenseFormat::bf16};
    shared.unembed = weights::Dense{unembed_dev.get(), nullptr, nullptr, nullptr, k_vocab, k_hidden,
                                    0, weights::DenseFormat::bf16};
    shared.valid_vocab_size = k_vocab;

    draft::Settings settings{};
    settings.weights_path = tmp.path();
    settings.max_tokens = 7;
    settings.min_confidence = 0.0f;
    settings.min_confidence_explicit = true;
    settings.weight_format = weights::DenseFormat::int4;

    DFlash2 df_vram(settings, ctx.facts, true, tmp.path(), shared, 256, ctx.stream.get(),
                    LoadOptions{false, 0});
    DFlash2 df_host(settings, ctx.facts, true, tmp.path(), shared, 256, ctx.stream.get(),
                    LoadOptions{true, 0});
    DFlash2 df_eager(settings, ctx.facts, false, tmp.path(), shared, 256, ctx.stream.get(),
                     LoadOptions{false, 0});
    DFlash2 df_tight(settings, ctx.facts, false, tmp.path(), shared, 256, ctx.stream.get(),
                     LoadOptions{std::nullopt, std::size_t{1} << 60});

    SEPPIA_TEST_CHECK(!df_vram.codebooks_on_host());
    SEPPIA_TEST_CHECK(df_host.codebooks_on_host());
    SEPPIA_TEST_CHECK(df_tight.codebooks_on_host());
    SEPPIA_TEST_CHECK(df_vram.codebook_bytes() > 0u);
    SEPPIA_TEST_EQ(df_vram.codebook_bytes(), df_host.codebook_bytes());
    SEPPIA_TEST_CHECK(df_host.heap_bytes() < df_vram.heap_bytes());

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
    DeviceArray<uint16_t> ptaps(to_bf16(randn_bf16(rng, prompt.size() * k_hidden, 0.3)));
    df_vram.note_prompt(prompt, ptaps.get(), 0, ctx.stream.get());
    df_host.note_prompt(prompt, ptaps.get(), 0, ctx.stream.get());
    df_eager.note_prompt(prompt, ptaps.get(), 0, ctx.stream.get());
    ctx.sync();

    auto dl_prop = [&](const draft::Proposal& p) {
        std::vector<int32_t> toks(static_cast<std::size_t>(p.max_tokens));
        CUDA_CHECK(cudaMemcpyAsync(toks.data(), p.tokens_dev, toks.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        ctx.sync();
        return toks;
    };
    const auto vram_toks = dl_prop(df_vram.propose(12, 8, 0.0f, 1u, ctx.stream.get()));
    const auto host_toks = dl_prop(df_host.propose(12, 8, 0.0f, 1u, ctx.stream.get()));
    SEPPIA_TEST_CHECK(vram_toks == host_toks);

    TreeConfig tcfg{};
    tcfg.enabled = true;
    tcfg.target_nodes = 8;
    tcfg.evict_nodes = 5;
    tcfg.temp = 1.25f;
    tcfg.depth_decay = 0.95f;
    tcfg.max_width = 4;
    df_vram.configure_tree(tcfg);
    df_eager.configure_tree(tcfg);

    DeviceArray<int32_t> d_anchor(std::vector<int32_t>{23});
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{8});

    const TreeProposal tp_g =
        df_vram.propose_tree_dev(0, d_anchor.get(), 0, d_pos.get(), 0.0f, 77u, ctx.stream.get());
    const TreeProposal tp_e =
        df_eager.propose_tree_dev(0, d_anchor.get(), 0, d_pos.get(), 0.0f, 77u, ctx.stream.get());
    TreeSpec ts_g{}, ts_e{}, ev_g{}, ev_e{};
    TreeDraftMeta meta_g{}, meta_e{};
    CUDA_CHECK(cudaMemcpyAsync(&ts_g, tp_g.tree_spec_dev, sizeof(TreeSpec), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&ev_g, tp_g.tree_spec_evict_dev, sizeof(TreeSpec),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&meta_g, tp_g.tree_meta_dev, sizeof(TreeDraftMeta),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&ts_e, tp_e.tree_spec_dev, sizeof(TreeSpec), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&ev_e, tp_e.tree_spec_evict_dev, sizeof(TreeSpec),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&meta_e, tp_e.tree_meta_dev, sizeof(TreeDraftMeta),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(validate_tree_spec(ts_g));
    SEPPIA_TEST_CHECK(is_dfs_ordered_tree(ts_g));
    SEPPIA_TEST_CHECK(validate_tree_spec(ev_g));
    SEPPIA_TEST_CHECK(is_dfs_ordered_tree(ev_g));
    SEPPIA_TEST_EQ(ts_g.count, 8);
    SEPPIA_TEST_EQ(ev_g.count, 5);
    SEPPIA_TEST_EQ(std::memcmp(&ts_g, &ts_e, sizeof(TreeSpec)), 0);
    SEPPIA_TEST_EQ(std::memcmp(&ev_g, &ev_e, sizeof(TreeSpec)), 0);
    SEPPIA_TEST_EQ(std::memcmp(&meta_g, &meta_e, sizeof(TreeDraftMeta)), 0);

    cuda::Graph outer_graph;
    DeviceArray<uint64_t> d_seed(std::vector<uint64_t>{0x1122334455667788ULL});
    outer_graph.capture(ctx.stream.get(), [&]() {
        (void)df_vram.propose_tree_dev(0, d_anchor.get(), 0, d_pos.get(), 0.0f, 0u,
                                       ctx.stream.get(), 0, nullptr, 0, d_seed.get());
    });
    outer_graph.instantiate(ctx.stream.get());
    outer_graph.launch(ctx.stream.get());
    TreeSpec ts_outer{};
    CUDA_CHECK(cudaMemcpyAsync(&ts_outer, tp_g.tree_spec_dev, sizeof(TreeSpec),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_EQ(std::memcmp(&ts_outer, &ts_e, sizeof(TreeSpec)), 0);

    {
        DeviceArray<DeviceParams> p_seed(1);
        const uint64_t seed_v1 = 0x1122334455667788ULL;
        const uint64_t seed_v2 = 0x99AABBCCDDEEFF00ULL;
        d_seed.upload(std::vector<uint64_t>{seed_v1});
        cuda::Graph seed_graph;
        seed_graph.capture(ctx.stream.get(), [&]() {
            dflash2::kernels::set_params_dev(p_seed.get(), 23, nullptr, k_vocab - 1, 8, 8, nullptr,
                                             0.6f, 0xDEADBEEFCAFEBABEULL, ctx.stream.get(), 0,
                                             1.25f, 0.95f, 4, 8, 5, {}, k_vocab, d_seed.get());
        });
        seed_graph.instantiate(ctx.stream.get());
        seed_graph.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(p_seed.download()[0].seed, seed_v1);
        d_seed.upload(std::vector<uint64_t>{seed_v2});
        seed_graph.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(p_seed.download()[0].seed, seed_v2);
    }

    const auto tree_taps_h = to_bf16(randn_bf16(rng, 8u * k_hidden, 0.35));
    DeviceArray<uint16_t> tree_taps_dev(tree_taps_h);
    const std::vector<int32_t> path_idx = {0, 2, 5, 0, 0, 0, 0, 0};
    DeviceArray<int32_t> d_path(path_idx);
    DeviceArray<int32_t> d_valid(std::vector<int32_t>{3});
    DeviceArray<int64_t> d_start(std::vector<int64_t>{8});
    std::vector<uint16_t> packed_taps_h(3u * k_hidden);
    for (int i = 0; i < 3; ++i) {
        std::copy_n(tree_taps_h.data() + static_cast<std::size_t>(path_idx[static_cast<std::size_t>(i)]) * k_hidden,
                    k_hidden, packed_taps_h.data() + static_cast<std::size_t>(i) * k_hidden);
    }
    DeviceArray<uint16_t> packed_taps_dev(packed_taps_h);

    df_vram.commit_tree_taps_dev(tree_taps_dev.get(), d_path.get(), d_valid.get(), 8, 0,
                                 d_start.get(), ctx.stream.get());
    df_vram.set_slot_length(0, 11);
    SEPPIA_TEST_EQ(df_vram.slot_length(0), 11);
    const std::array<int32_t, 3> obs_toks = {10, 20, 30};
    df_vram.observe_tokens(obs_toks);
    df_vram.save_checkpoint_slot(0, ctx.stream.get());
    df_vram.set_slot_length(0, 99);
    df_vram.restore_checkpoint_slot(0, ctx.stream.get());
    SEPPIA_TEST_EQ(df_vram.slot_length(0), 11);
    df_eager.commit_taps_only(packed_taps_dev.get(), 3, 8, ctx.stream.get());
    const TreeProposal tp_after_g =
        df_vram.propose_tree_dev(31, nullptr, 11, nullptr, 0.0f, 99u, ctx.stream.get());
    const TreeProposal tp_after_e =
        df_eager.propose_tree_dev(31, nullptr, 11, nullptr, 0.0f, 99u, ctx.stream.get());
    CUDA_CHECK(cudaMemcpyAsync(&ts_g, tp_after_g.tree_spec_dev, sizeof(TreeSpec),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(&ts_e, tp_after_e.tree_spec_dev, sizeof(TreeSpec),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_EQ(std::memcmp(&ts_g, &ts_e, sizeof(TreeSpec)), 0);

    const int len_before_cascade = df_eager.length();
    std::array<int32_t, 7> cas_toks{};
    std::array<float, 7> cas_confs{};
    const int cas_n =
        df_eager.cascade_draft_tokens(44, 11, 6, 0.0f, 5u, cas_toks, cas_confs, ctx.stream.get());
    SEPPIA_TEST_EQ(cas_n, 7);
    SEPPIA_TEST_EQ(df_eager.length(), len_before_cascade);
    const auto cas_dev_toks =
        dl_prop(df_eager.cascade_draft_dev(44, nullptr, 11, 6, 0.0f, 5u, ctx.stream.get()));
    for (int i = 0; i < cas_n; ++i) {
        SEPPIA_TEST_CHECK(cas_toks[static_cast<std::size_t>(i)] >= 0 &&
                          cas_toks[static_cast<std::size_t>(i)] < k_vocab);
        SEPPIA_TEST_EQ(cas_toks[static_cast<std::size_t>(i)],
                       cas_dev_toks[static_cast<std::size_t>(i)]);
    }

    df_vram.configure_slots(3, ctx.stream.get());
    df_eager.configure_slots(3, ctx.stream.get());
    for (int s = 0; s < 3; ++s) {
        df_vram.note_prompt_slot(s, prompt, ptaps.get(), 0, ctx.stream.get());
        df_eager.note_prompt_slot(s, prompt, ptaps.get(), 0, ctx.stream.get());
    }
    const std::array<BatchTreeReq, 3> breqs = {{
        {0, 15, nullptr, 8, 0.0f, 1u, 4, 1.25f, 0.95f, 4},
        {1, 29, nullptr, 8, 0.5f, 2u, 6, 1.40f, 0.95f, 4},
        {2, 43, nullptr, 8, 0.7f, 3u, 8, 1.60f, 0.95f, 4},
    }};
    df_vram.propose_batch_tree_dev(breqs, ctx.stream.get());
    df_eager.propose_batch_tree_dev(breqs, ctx.stream.get());
    for (int s = 0; s < 3; ++s) {
        TreeSpec bg{}, be{};
        const TreeProposal pg = df_vram.tree_proposal_buffers_slot(s);
        const TreeProposal pe = df_eager.tree_proposal_buffers_slot(s);
        CUDA_CHECK(cudaMemcpyAsync(&bg, pg.tree_spec_dev, sizeof(TreeSpec), cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(&be, pe.tree_spec_dev, sizeof(TreeSpec), cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        ctx.sync();
        SEPPIA_TEST_CHECK(validate_tree_spec(bg));
        SEPPIA_TEST_CHECK(is_dfs_ordered_tree(bg));
        SEPPIA_TEST_EQ(bg.count, breqs[static_cast<std::size_t>(s)].target_nodes);
        SEPPIA_TEST_EQ(std::memcmp(&bg, &be, sizeof(TreeSpec)), 0);
    }

    std::array<TreeSpec, 3> ref_bat_specs{};
    for (int s = 0; s < 3; ++s) {
        const TreeProposal pe = df_eager.tree_proposal_buffers_slot(s);
        CUDA_CHECK(cudaMemcpyAsync(&ref_bat_specs[static_cast<std::size_t>(s)], pe.tree_spec_dev,
                                   sizeof(TreeSpec), cudaMemcpyDeviceToHost, ctx.stream.get()));
    }
    ctx.sync();

    cuda::Graph bat_outer_graph;
    bat_outer_graph.capture(ctx.stream.get(), [&]() {
        df_vram.propose_batch_tree_dev(breqs, ctx.stream.get());
    });
    bat_outer_graph.instantiate(ctx.stream.get());

    for (int w = 0; w < 20; ++w) {
        const std::array<BatchTreeReq, 3> other_reqs = {{
            {0, (51 + w) % 250, nullptr, 8, 0.0f, static_cast<uint64_t>(10 + w), 8, 1.25f, 0.95f,
             4},
            {1, (83 + w) % 250, nullptr, 8, 0.4f, static_cast<uint64_t>(20 + w), 4, 1.30f, 0.95f,
             4},
            {2, (117 + w) % 250, nullptr, 8, 0.6f, static_cast<uint64_t>(30 + w), 6, 1.50f, 0.95f,
             4},
        }};
        df_vram.propose_batch_tree_dev(other_reqs, ctx.stream.get());
    }
    bat_outer_graph.launch(ctx.stream.get());
    for (int s = 0; s < 3; ++s) {
        TreeSpec replayed{};
        const TreeProposal pg = df_vram.tree_proposal_buffers_slot(s);
        CUDA_CHECK(cudaMemcpyAsync(&replayed, pg.tree_spec_dev, sizeof(TreeSpec),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        ctx.sync();
        SEPPIA_TEST_EQ(
            std::memcmp(&replayed, &ref_bat_specs[static_cast<std::size_t>(s)], sizeof(TreeSpec)),
            0);
    }

    {
        DeviceArray<DeviceParams> p_clamp(2);
        DeviceArray<int32_t> bad_lo(std::vector<int32_t>{-7});
        DeviceArray<int32_t> bad_hi(std::vector<int32_t>{k_vocab + 5});
        DeviceArray<int32_t> flat_ids(16);
        dflash2::kernels::BatchDraftWaveDesc cdesc{};
        cdesc.params[0] = p_clamp.get() + 0;
        cdesc.params[1] = p_clamp.get() + 1;
        cdesc.anchor_dev[0] = bad_lo.get();
        cdesc.anchor_dev[1] = bad_hi.get();
        cdesc.slot_cap[0] = 7;
        cdesc.slot_cap[1] = 7;
        DeviceArray<dflash2::kernels::BatchDraftWaveDesc> d_cdesc(
            std::vector<dflash2::kernels::BatchDraftWaveDesc>{cdesc});
        dflash2::kernels::set_batch_draft_params_dev(d_cdesc.get(), 2, k_vocab - 1, 8, 7,
                                                     flat_ids.get(), ctx.stream.get(), k_vocab);
        ctx.sync();
        const auto ids_h = flat_ids.download();
        SEPPIA_TEST_EQ(ids_h[0], k_vocab - 1);
        SEPPIA_TEST_EQ(ids_h[8], k_vocab - 1);
    }

    {
        draft::Settings small_max = settings;
        small_max.max_tokens = 3;
        DFlash2 df_small(small_max, ctx.facts, false, tmp.path(), shared, 256, ctx.stream.get(),
                         LoadOptions{false, 0});
        df_small.configure_slots(2, ctx.stream.get());
        df_small.note_prompt_slot(0, prompt, ptaps.get(), 0, ctx.stream.get());
        df_small.note_prompt_slot(1, prompt, ptaps.get(), 0, ctx.stream.get());
        const std::array<BatchTreeReq, 2> sreqs = {{
            {0, 15, nullptr, 8, 0.0f, 1u, 8, 1.25f, 0.95f, 4},
            {1, 29, nullptr, 8, 0.5f, 2u, 8, 1.40f, 0.95f, 4},
        }};
        df_small.propose_batch_tree_dev(sreqs, ctx.stream.get());
        for (int s = 0; s < 2; ++s) {
            TreeSpec st{};
            CUDA_CHECK(cudaMemcpyAsync(&st, df_small.tree_proposal_buffers_slot(s).tree_spec_dev,
                                       sizeof(TreeSpec), cudaMemcpyDeviceToHost, ctx.stream.get()));
            ctx.sync();
            SEPPIA_TEST_CHECK(validate_tree_spec(st));
            SEPPIA_TEST_EQ(st.count, 8);
        }
    }
}

}

int main() {
    if (skip_without_gpu()) return 77;
    GpuContext ctx;
    return seppia::test::run("dflash2_kernels", [&] {
        test_grouped_conv(ctx);
        test_block_attention(ctx);
        test_topk_candidates(ctx);
        test_topk_nan_safety(ctx);
        test_gemv_topk(ctx);
        test_gemv_topk_q8_split(ctx);
        test_topk_partial_valid_lt_k(ctx);
        test_gemv_dflash2_shapes(ctx);
        test_selector_walk(ctx);
        test_int4_quant_and_gemv(ctx);
        test_int4_gemv_batched(ctx);
        test_q6k_lm_head_topk(ctx);
        test_fused_norm_rope_and_conv(ctx);
        test_gemv_q8_split_k2_cta(ctx);
        test_batched_dflash2_kernels(ctx);
        test_batched_dev_desc_kernels(ctx);
        test_dflash2_batched_cap_and_graph_parity(ctx);
        test_int4_g32_and_fused_swiglu(ctx);
        test_q4_compact_shortlist_topk(ctx);
        test_selector_tree_and_batched_lattice(ctx);
        test_dflash2_codebooks_tree_cascade_e2e(ctx);
    });
}
