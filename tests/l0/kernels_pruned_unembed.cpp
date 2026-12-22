#include "l0_common.h"

#include "core/cuda/graph.h"
#include "core/host/safetensors.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"
#include "models/common/pruned_head.h"
#include "models/inkling2/arch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace {

constexpr int k_hidden = seppia::models::inkling2::k_hidden;

constexpr std::size_t sz(int a) noexcept { return static_cast<std::size_t>(a); }
constexpr std::size_t sz(int a, int b) noexcept {
    return static_cast<std::size_t>(a) * static_cast<std::size_t>(b);
}

static_assert(models::select_head_path(models::HeadQuery{1, 1, 8, 64, true, false}) ==
              models::HeadPath::pruned_argmax);
static_assert(models::select_head_path(models::HeadQuery{1, 20, 8, 64, true, true}) ==
              models::HeadPath::pruned_topk);
static_assert(models::select_head_path(models::HeadQuery{2, 20, 8, 64, true, true}) ==
              models::HeadPath::s8tc_q6k_topk);
static_assert(models::select_head_path(models::HeadQuery{8, 20, 8, 64, true, false}) ==
              models::HeadPath::pruned_topk);
static_assert(models::select_head_path(models::HeadQuery{1, 20, 32, 64, true, false, true}) ==
              models::HeadPath::pruned_topk);
static_assert(models::select_head_path(models::HeadQuery{8, 20, 32, 64, true, false, true}) ==
              models::HeadPath::dense_logits);
static_assert(models::select_head_path(models::HeadQuery{24, 1, 32, 64, true, false, true}) ==
              models::HeadPath::pruned_argmax);
static_assert(models::select_head_path(models::HeadQuery{8, 65, 8, 64, true, false}) ==
              models::HeadPath::dense_logits);
static_assert(models::prefer_dense_multi_row_topk(weights::DenseFormat::q8_0, 8));
static_assert(!models::prefer_dense_multi_row_topk(weights::DenseFormat::q8_0, 9));
static_assert(!models::prefer_dense_multi_row_topk(weights::DenseFormat::q6_k, 8));
static_assert(head::pruned::is_supported_cols(2048));
static_assert(head::pruned::is_supported_cols(2304));
static_assert(!head::pruned::is_supported_cols(2000));
static_assert(head::pruned::default_mma_mode(8) == head::pruned::MmaMode::b1_xor);
static_assert(head::pruned::default_mma_mode(10) == head::pruned::MmaMode::s8);

std::filesystem::path find_model_safetensors() {
    const char* env = std::getenv("SEPPIA_MODEL_PATH");
    if (env == nullptr || env[0] == '\0') return {};
    return std::filesystem::path(env) / "model-00001-of-00001.safetensors";
}

float median(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void verify_topk_rows(int m, int rows, int top_k, const std::vector<float>& logits_host,
                      const std::vector<int32_t>& tk_ids, const std::vector<float>& tk_vals,
                      float rel_tol = -1.0f) {
    for (int row_i = 0; row_i < m; ++row_i) {
        std::vector<std::pair<float, int32_t>> ref_row(sz(rows));
        const float* rptr = logits_host.data() + sz(row_i, rows);
        for (int v = 0; v < rows; ++v) {
            const float rv = (rptr[v] == 0.0f) ? 0.0f : rptr[v];
            ref_row[sz(v)] = {rv, v};
        }
        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        const int sort_n = std::min(rows, top_k + 1);
        std::partial_sort(ref_row.begin(), ref_row.begin() + sort_n, ref_row.end(), cmp);
        for (int k = 0; k < top_k; ++k) {
            const std::size_t off = sz(row_i, top_k) + sz(k);
            const int32_t got_id = tk_ids[off];
            const float rv_got = tk_vals[off];
            const float rv_ref = ref_row[sz(k)].first;
            SEPPIA_TEST_CHECK(got_id >= 0 && got_id < rows);
            for (int p = 0; p < k; ++p) SEPPIA_TEST_CHECK(tk_ids[sz(row_i, top_k) + sz(p)] != got_id);
            if (k > 0) {
                const float prev_v = tk_vals[off - 1];
                const int32_t prev_id = tk_ids[off - 1];
                SEPPIA_TEST_CHECK(prev_v > rv_got || (prev_v == rv_got && prev_id < got_id));
            }
            if (rel_tol >= 0.0f) {
                const float tol = rel_tol * std::max(1.0f, std::fabs(rv_ref));
                const float got_ref = (rptr[got_id] == 0.0f) ? 0.0f : rptr[got_id];
                SEPPIA_TEST_CHECK(std::fabs(rv_got - got_ref) <= tol);
                SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <= tol);
                const bool prev_gap =
                    (k == 0) || (ref_row[sz(k - 1)].first - rv_ref > 2.0f * tol);
                const bool next_gap =
                    (k + 1 >= sort_n) || (rv_ref - ref_row[sz(k + 1)].first > 2.0f * tol);
                if (prev_gap && next_gap) SEPPIA_TEST_EQ(got_id, ref_row[sz(k)].second);
            } else {
                SEPPIA_TEST_EQ(got_id, ref_row[sz(k)].second);
                const float mag = std::max(std::fabs(rv_ref), std::fabs(rv_got));
                const float ulp = (mag == 0.0f) ? 0.0f : std::ldexp(1.0f, std::ilogb(mag) - 7);
                SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <= ulp);
            }
        }
    }
}

struct WeightBundle {
    DeviceArray<uint8_t> data;
    DeviceArray<float> scales;
    weights::Dense desc{};
};

WeightBundle make_weights(const DeviceArray<uint16_t>& w_bf16_dev, int rows, int cols,
                          weights::DenseFormat fmt, Stream stream) {
    WeightBundle b{};
    b.desc.rows = rows;
    b.desc.cols = cols;
    b.desc.format = fmt;
    if (fmt == weights::DenseFormat::bf16) {
        b.data = DeviceArray<uint8_t>(sz(rows, cols) * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(b.data.get(), w_bf16_dev.get(), b.data.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    } else {
        b.data = DeviceArray<uint8_t>(sz(rows, cols));
        b.scales = DeviceArray<float>(sz(rows));
        if (fmt == weights::DenseFormat::int8) {
            dense::quantize_int8_rows(w_bf16_dev.get(), rows, cols, b.data.get(), b.scales.get(),
                                      stream);
        } else {
            dense::quantize_fp8_rows(w_bf16_dev.get(), rows, cols, b.data.get(), b.scales.get(),
                                     stream);
        }
        b.desc.scales = b.scales.get();
    }
    b.desc.data = b.data.get();
    cuda::sync_setup(stream);
    return b;
}

struct SplitQ8Weight {
    DeviceArray<uint8_t> qs;
    DeviceArray<uint16_t> ds;
    weights::Dense desc{};
};

SplitQ8Weight make_split_q8(const GpuContext& ctx, const weights::Dense& raw) {
    const std::size_t n_blk = sz(raw.rows, raw.cols / 32);
    SplitQ8Weight out{DeviceArray<uint8_t>(sz(raw.rows, raw.cols)), DeviceArray<uint16_t>(n_blk),
                      raw};
    dense::split_q8_0(raw.data, n_blk, out.qs.get(), out.ds.get(), ctx.stream.get());
    ctx.sync();
    out.desc.data = out.qs.get();
    out.desc.scales = out.ds.get();
    return out;
}

std::vector<uint8_t> make_q8_0_host(Rng& rng, int rows, int cols, float sd, bool tie_13_77) {
    const int n_blk = cols / 32;
    std::vector<uint8_t> raw(sz(rows, n_blk) * sizeof(BlockQ8_0));
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + sz(r, n_blk) * sizeof(BlockQ8_0);
        for (int b = 0; b < n_blk; ++b) {
            BlockQ8_0 blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            for (int j = 0; j < 32; ++j) {
                blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            std::memcpy(rp + sz(b) * sizeof(blk), &blk, sizeof(blk));
        }
    }
    if (tie_13_77 && rows > 77) {
        const std::size_t row_bytes = sz(n_blk) * sizeof(BlockQ8_0);
        std::memcpy(raw.data() + sz(77) * row_bytes, raw.data() + sz(13) * row_bytes, row_bytes);
    }
    return raw;
}

std::vector<float> dequant_q8_0_host(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int n_blk = cols / 32;
    std::vector<float> out(sz(rows, cols));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + sz(r, n_blk) * sizeof(BlockQ8_0);
        float* dst = out.data() + sz(r, cols);
        for (int b = 0; b < n_blk; ++b) {
            BlockQ8_0 blk{};
            std::memcpy(&blk, rp + sz(b) * sizeof(blk), sizeof(blk));
            dequant_block(blk, dst + b * 32);
        }
    }
    return out;
}

std::vector<uint8_t> make_q6_k_host(Rng& rng, int rows, int cols, float sd, bool tie_13_77) {
    const int n_blk = cols / 256;
    std::vector<uint8_t> raw(sz(rows, n_blk) * sizeof(BlockQ6_K));
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + sz(r, n_blk) * sizeof(BlockQ6_K);
        for (int b = 0; b < n_blk; ++b) {
            BlockQ6_K blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)));
            for (uint8_t& x : blk.ql) x = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& x : blk.qh) x = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int8_t& x : blk.scales) {
                x = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
            }
            std::memcpy(rp + sz(b) * sizeof(blk), &blk, sizeof(blk));
        }
    }
    if (tie_13_77 && rows > 77) {
        const std::size_t row_bytes = sz(n_blk) * sizeof(BlockQ6_K);
        std::memcpy(raw.data() + sz(77) * row_bytes, raw.data() + sz(13) * row_bytes, row_bytes);
    }
    return raw;
}

std::vector<float> dequant_q6_k_host(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int n_blk = cols / 256;
    std::vector<float> out(sz(rows, cols));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + sz(r, n_blk) * sizeof(BlockQ6_K);
        float* dst = out.data() + sz(r, cols);
        for (int b = 0; b < n_blk; ++b) {
            BlockQ6_K blk{};
            std::memcpy(&blk, rp + sz(b) * sizeof(blk), sizeof(blk));
            const float d = quant_f16_to_f32(blk.d);
            for (int h = 0; h < 2; ++h) {
                for (int quad = 0; quad < 4; ++quad) {
                    const uint8_t* ql = blk.ql + h * 64 + ((quad & 1) ? 32 : 0);
                    const uint8_t* qh = blk.qh + h * 32;
                    for (int l = 0; l < 32; ++l) {
                        const float ds =
                            d * static_cast<float>(blk.scales[h * 8 + (l >> 4) + 2 * quad]);
                        const int lo = (quad >= 2) ? (ql[l] >> 4) : (ql[l] & 0x0Fu);
                        const int hi = (qh[l] >> (2 * quad)) & 3;
                        dst[b * 256 + h * 128 + quad * 32 + l] =
                            ds * static_cast<float>((lo | (hi << 4)) - 32);
                    }
                }
            }
        }
    }
    return out;
}

void compute_ref_logits_f64(int m, int rows, int cols, const std::vector<float>& w_f32,
                            const std::vector<uint16_t>& x_bf16, std::vector<float>& ref_logits,
                            std::vector<int32_t>& ref_argmax) {
    std::vector<float> x_f32(sz(m, cols));
    for (std::size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = bf16_to_f32(x_bf16[i]);
    ref_logits.assign(sz(m, rows), 0.0f);
    ref_argmax.assign(sz(m), 0);
    for (int mi = 0; mi < m; ++mi) {
        const float* xm = x_f32.data() + sz(mi, cols);
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_r = 0;
        for (int r = 0; r < rows; ++r) {
            const float* wr = w_f32.data() + sz(r, cols);
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += static_cast<double>(wr[c]) * static_cast<double>(xm[c]);
            }
            const float v = static_cast<float>(acc);
            ref_logits[sz(mi, rows) + sz(r)] = v;
            if (v > best_v || (v == best_v && r < best_r)) {
                best_v = v;
                best_r = r;
            }
        }
        ref_argmax[sz(mi)] = best_r;
    }
}

void compute_ref_q8_0_row_dots(int m, int n_rows, int cols, const std::vector<uint8_t>& raw,
                               const std::vector<uint16_t>& x_bf16, std::vector<float>& out) {
    const int n_blk = cols / 32;
    std::vector<float> x_f32(sz(m, cols));
    for (std::size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = bf16_to_f32(x_bf16[i]);
    out.assign(sz(m, n_rows), 0.0f);
    std::vector<double> acc(sz(m), 0.0);
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* rp = raw.data() + sz(r, n_blk) * sizeof(BlockQ8_0);
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int b = 0; b < n_blk; ++b) {
            BlockQ8_0 blk{};
            std::memcpy(&blk, rp + sz(b) * sizeof(blk), sizeof(blk));
            const double d = static_cast<double>(quant_f16_to_f32(blk.d));
            const int c0 = b * 32;
            for (int mi = 0; mi < m; ++mi) {
                const float* xm = x_f32.data() + sz(mi, cols) + c0;
                double s = 0.0;
                for (int j = 0; j < 32; ++j) {
                    s += static_cast<double>(blk.qs[j]) * static_cast<double>(xm[j]);
                }
                acc[sz(mi)] += s * d;
            }
        }
        for (int mi = 0; mi < m; ++mi) out[sz(mi, n_rows) + sz(r)] = static_cast<float>(acc[sz(mi)]);
    }
}

void run_policy_and_head_contract_suite() {
    using models::HeadPath;
    using models::HeadQuery;
    using models::select_head_path;

    for (int m = 1; m <= 8; ++m) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, true}),
                       HeadPath::pruned_argmax);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, false}),
                       HeadPath::pruned_argmax);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, false, true}),
                       HeadPath::s8tc_q6k_topk);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, false, false}),
                       HeadPath::dense_logits);
    }
    for (int m : {9, 16, 32}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, true}),
                       HeadPath::s8tc_q6k_topk);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 8, 64, true, false}),
                       HeadPath::dense_logits);
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 32, 64, true, false}),
                       HeadPath::pruned_argmax);
    }
    for (int top_k : {2, 20, 64}) {
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, top_k, 8, 64, true, true}),
                       HeadPath::pruned_topk);
        for (int m = 2; m <= 16; ++m) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, true, true}),
                           HeadPath::s8tc_q6k_topk);
        }
        for (int m = 1; m <= 8; ++m) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 8, 64, true, false, false}),
                           HeadPath::pruned_topk);
        }
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, top_k, 32, 64, true, false, true}),
                       HeadPath::pruned_topk);
        for (int m : {2, 8, 24, 32}) {
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 32, 64, true, false, true}),
                           HeadPath::dense_logits);
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, top_k, 32, 64, true, true, true}),
                           HeadPath::s8tc_q6k_topk);
            SEPPIA_TEST_EQ(select_head_path(HeadQuery{m, 1, 32, 64, true, false, true}),
                           HeadPath::pruned_argmax);
        }
        SEPPIA_TEST_EQ(select_head_path(HeadQuery{32, top_k, 32, 64, true, false}),
                       HeadPath::pruned_topk);
    }
    SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, 65, 8, 64, true, true}),
                   HeadPath::s8tc_q6k_topk);
    SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, 65, 8, 64, true, false}),
                   HeadPath::dense_logits);
    SEPPIA_TEST_EQ(select_head_path(HeadQuery{0, 20, 8, 64, true, true}),
                   HeadPath::dense_logits);
    SEPPIA_TEST_EQ(select_head_path(HeadQuery{1, 0, 8, 64, true, true}),
                   HeadPath::dense_logits);

    SEPPIA_TEST_EQ(head::pruned::default_pass1_ctas(70, head::pruned::MmaMode::b1_xor), 140);
    SEPPIA_TEST_EQ(head::pruned::default_pass1_ctas(82, head::pruned::MmaMode::b1_xor), 164);
    SEPPIA_TEST_EQ(head::pruned::default_pass1_ctas(128, head::pruned::MmaMode::b1_xor), 128);
    SEPPIA_TEST_EQ(head::pruned::default_pass1_ctas(128, head::pruned::MmaMode::s8), 256);

    const int dummy = 0;
    weights::Dense w_q8{};
    w_q8.data = &dummy;
    w_q8.rows = 248320;
    w_q8.cols = 2048;
    w_q8.format = weights::DenseFormat::q8_0;
    SEPPIA_TEST_CHECK(model::PrunedHead::supports(w_q8));
    w_q8.scales = &dummy;
    SEPPIA_TEST_CHECK(model::PrunedHead::supports(w_q8));

    weights::Dense w_q6{};
    w_q6.data = &dummy;
    w_q6.rows = 248320;
    w_q6.cols = 2048;
    w_q6.format = weights::DenseFormat::q6_k;
    SEPPIA_TEST_CHECK(model::PrunedHead::supports(w_q6));
    w_q6.scales = &dummy;
    SEPPIA_TEST_CHECK(!model::PrunedHead::supports(w_q6));

    SEPPIA_TEST_CHECK(model::PrunedHead::fits_usable_vram(512u << 20, 256u << 20, 16u << 20));
    SEPPIA_TEST_CHECK(!model::PrunedHead::fits_usable_vram(100u << 20, 256u << 20, 16u << 20));
    SEPPIA_TEST_CHECK(!model::PrunedHead::fits_usable_vram(
        std::numeric_limits<std::size_t>::max() - 1u, std::numeric_limits<std::size_t>::max(), 1u));
    std::printf("PASS head_policy (#152/#163) & PrunedHead contract checks\n");
}

void run_synthetic_suite(const GpuContext& ctx) {
    Rng rng(20261202);
    const int rows = 4096;
    std::vector<float> w_host = randn(rng, sz(rows, k_hidden), 0.02);
    for (int r = 0; r < rows; ++r) {
        double nrm = 0.0;
        for (int c = 0; c < k_hidden; ++c) {
            const double v = w_host[sz(r, k_hidden) + sz(c)];
            nrm += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(nrm));
        for (int c = 0; c < k_hidden; ++c) w_host[sz(r, k_hidden) + sz(c)] *= inv;
    }
    for (int c = 0; c < k_hidden; ++c) {
        w_host[sz(77, k_hidden) + sz(c)] = w_host[sz(13, k_hidden) + sz(c)];
    }

    DeviceArray<uint16_t> w_bf16(to_bf16(w_host));
    const auto idx_bytes = head::pruned::index_bytes(rows, k_hidden);
    DeviceArray<uint8_t> idx_buf(idx_bytes.total_bytes);
    const head::pruned::Index idx_b1 = head::pruned::bind_index(
        idx_buf.get(), idx_buf.bytes(), rows, k_hidden, ctx.facts.sms,
        head::pruned::MmaMode::b1_xor);
    const head::pruned::Index idx_s8 = head::pruned::bind_index(
        idx_buf.get(), idx_buf.bytes(), rows, k_hidden, ctx.facts.sms, head::pruned::MmaMode::s8);

    const std::size_t ws_bytes = head::pruned::workspace_bytes(8, rows);
    DeviceArray<uint8_t> ws_buf(ws_bytes);
    const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};

    const auto hws_b = head::workspace_bytes(8);
    DeviceArray<uint8_t> hws_scratch(hws_b.scratch_bytes);
    DeviceArray<uint32_t> hws_cnt(hws_b.counter_bytes / sizeof(uint32_t));
    const head::Workspace hws{hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(),
                              hws_cnt.bytes()};

    DeviceArray<float> ref_logits(sz(8, rows));
    DeviceArray<int32_t> ref_out(8);
    DeviceArray<int32_t> got_out(8);
    DeviceArray<int32_t> got_topk_ids(sz(8, head::pruned::k_max_top_k));
    DeviceArray<float> got_topk_vals(sz(8, head::pruned::k_max_top_k));
    DeviceArray<head::pruned::Stats> stats_dev(1);

    std::vector<const head::pruned::Index*> modes{&idx_s8};
    if (ctx.facts.cc_major < 10) modes.push_back(&idx_b1);

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_weights(w_bf16, rows, k_hidden, fmt, ctx.stream.get());
        head::pruned::build(wb.desc, idx_s8, ctx.stream.get());
        ctx.sync();

        for (int m : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::vector<float> x_host(sz(m, k_hidden), 0.0f);
            for (int r = 0; r < m; ++r) {
                if (r == 0 && m == 3) continue;
                std::vector<float> v = randn(rng, k_hidden, 1.0);
                const int target = (r == 0) ? 77 : ((r * 317 + 19) % rows);
                const float boost = (r == 1 && m == 4) ? -5.0f : 18.0f;
                for (int c = 0; c < k_hidden; ++c) {
                    const float wv = w_host[sz(target, k_hidden) + sz(c)];
                    x_host[sz(r, k_hidden) + sz(c)] = v[sz(c)] + boost * wv;
                }
                if (r == 1 && m == 4) {
                    for (int c = 0; c < k_hidden; ++c) {
                        x_host[sz(r, k_hidden) + sz(c)] *= 0.01f;
                    }
                }
            }

            DeviceArray<uint16_t> x_dev(to_bf16(x_host));
            dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws, ctx.stream.get());
            ctx.sync();
            const auto r_vec = ref_out.download();

            for (const head::pruned::Index* cur : modes) {
                head::pruned::argmax(x_dev.get(), m, wb.desc, *cur, got_out.get(), ws,
                                     ctx.stream.get(), stats_dev.get());
                ctx.sync();
                const auto g_vec = got_out.download();
                for (int i = 0; i < m; ++i) SEPPIA_TEST_EQ(g_vec[sz(i)], r_vec[sz(i)]);
            }

            dense::gemv(x_dev.get(), m, k_hidden, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            ctx.sync();
            const auto logits_host = ref_logits.download();
            for (int top_k : {1, 8, 16, 32, 64}) {
                for (const head::pruned::Index* cur : modes) {
                    head::pruned::topk(x_dev.get(), m, top_k, wb.desc, *cur, got_topk_ids.get(),
                                       got_topk_vals.get(), ws, ctx.stream.get(), stats_dev.get());
                    ctx.sync();
                    verify_topk_rows(m, rows, top_k, logits_host, got_topk_ids.download(),
                                     got_topk_vals.download());
                }
            }
        }
    }
    std::printf(
        "PASS synthetic Inkling-2 H=2304 exactness (b1+s8, argmax+topk k=1..64, int8/fp8/bf16, M=1..8)\n");
}

void run_qwen4_2048_suite(const GpuContext& ctx) {
    Rng rng(20261222);
    constexpr int cols = 2048;

    auto make_queries = [&](int m, int rows, const std::vector<float>& w_ref, bool zero_r0,
                            bool tie_r0) {
        std::vector<float> x(sz(m, cols), 0.0f);
        for (int r = 0; r < m; ++r) {
            if (zero_r0 && r == 0) continue;
            const std::vector<float> v = randn(rng, cols, 0.4);
            const int target = (tie_r0 && r == 0) ? 77 : ((r * 997 + 19) % rows);
            for (int c = 0; c < cols; ++c) {
                x[sz(r, cols) + sz(c)] = v[sz(c)] + 14.0f * w_ref[sz(target, cols) + sz(c)];
            }
        }
        return to_bf16(x);
    };

    {
        constexpr int rows = 32768;
        const std::vector<uint8_t> q8_raw = make_q8_0_host(rng, rows, cols, 0.03f, true);
        const std::vector<float> q8_ref = dequant_q8_0_host(q8_raw, rows, cols);
        DeviceArray<uint8_t> q8_dev(q8_raw);
        weights::Dense w_q8{};
        w_q8.data = q8_dev.get();
        w_q8.rows = rows;
        w_q8.cols = cols;
        w_q8.format = weights::DenseFormat::q8_0;
        const SplitQ8Weight w_q8_split = make_split_q8(ctx, w_q8);

        const std::vector<uint8_t> q6_raw = make_q6_k_host(rng, rows, cols, 0.03f, true);
        const std::vector<float> q6_ref = dequant_q6_k_host(q6_raw, rows, cols);
        DeviceArray<uint8_t> q6_dev(q6_raw);
        weights::Dense w_q6{};
        w_q6.data = q6_dev.get();
        w_q6.rows = rows;
        w_q6.cols = cols;
        w_q6.format = weights::DenseFormat::q6_k;

        std::vector<float> bf_f32 = randn(rng, sz(rows, cols), 0.03);
        std::copy_n(&bf_f32[sz(13, cols)], cols, &bf_f32[sz(77, cols)]);
        const std::vector<uint16_t> bf_u16 = to_bf16(bf_f32);
        std::vector<float> bf_ref(sz(rows, cols));
        for (std::size_t i = 0; i < bf_ref.size(); ++i) bf_ref[i] = bf16_to_f32(bf_u16[i]);
        DeviceArray<uint16_t> bf_dev(bf_u16);
        weights::Dense w_bf{};
        w_bf.data = bf_dev.get();
        w_bf.rows = rows;
        w_bf.cols = cols;
        w_bf.format = weights::DenseFormat::bf16;

        const std::size_t idx_b = head::pruned::index_bytes(rows, cols).total_bytes;
        const std::size_t ws_b =
            head::pruned::workspace_bytes(head::pruned::k_max_batch_rows, rows);
        DeviceArray<uint8_t> idx_buf(idx_b);
        DeviceArray<uint8_t> ws_buf(ws_b);
        const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};
        DeviceArray<int32_t> got_am(head::pruned::k_max_batch_rows);
        DeviceArray<int32_t> got_ids(sz(head::pruned::k_max_batch_rows, head::pruned::k_max_top_k));
        DeviceArray<float> got_vals(sz(head::pruned::k_max_batch_rows, head::pruned::k_max_top_k));
        DeviceArray<head::pruned::Stats> stats_dev(1);

        struct Case {
            const char* name;
            weights::Dense desc;
            const std::vector<float>* ref;
            bool test_wide;
        };
        const std::array<Case, 4> cases = {{
            {"q8_0(raw)", w_q8, &q8_ref, true},
            {"q8_0(split)", w_q8_split.desc, &q8_ref, true},
            {"q6_k", w_q6, &q6_ref, false},
            {"bf16", w_bf, &bf_ref, true},
        }};

        for (const Case& c : cases) {
            const std::array<int, 2> ms = {1, 8};
            for (int m : ms) {
                const std::vector<uint16_t> x_bf16 =
                    make_queries(m, rows, *c.ref, m == 8, true);
                DeviceArray<uint16_t> x_dev(x_bf16);
                std::vector<float> ref_logits;
                std::vector<int32_t> ref_am;
                compute_ref_logits_f64(m, rows, cols, *c.ref, x_bf16, ref_logits, ref_am);

                for (head::pruned::MmaMode mode :
                     {head::pruned::MmaMode::b1_xor, head::pruned::MmaMode::s8}) {
                    if (mode == head::pruned::MmaMode::b1_xor && ctx.facts.cc_major >= 10) continue;
                    const auto idx = head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows,
                                                              cols, ctx.facts.sms, mode);
                    head::pruned::build(c.desc, idx, ctx.stream.get());
                    head::pruned::argmax(x_dev.get(), m, c.desc, idx, got_am.get(), ws,
                                         ctx.stream.get(), stats_dev.get(), 0.0f);
                    ctx.sync();
                    const auto am_h = got_am.download();
                    for (int mi = 0; mi < m; ++mi) SEPPIA_TEST_EQ(am_h[sz(mi)], ref_am[sz(mi)]);

                    for (int top_k : {1, 20, 64}) {
                        head::pruned::topk(x_dev.get(), m, top_k, c.desc, idx, got_ids.get(),
                                           got_vals.get(), ws, ctx.stream.get(), stats_dev.get(),
                                           false);
                        ctx.sync();
                        const auto ids_h = got_ids.download();
                        if (m == 1 && top_k >= 2) {
                            SEPPIA_TEST_EQ(ids_h[0], 13);
                            SEPPIA_TEST_EQ(ids_h[1], 77);
                        }
                        verify_topk_rows(m, rows, top_k, ref_logits, ids_h, got_vals.download(),
                                         1e-4f);
                    }
                }
            }
            if (c.test_wide) {
                constexpr int wide_rows = 4096;
                weights::Dense w_sub = c.desc;
                w_sub.rows = wide_rows;
                std::vector<float> sub_ref(c.ref->begin(), c.ref->begin() + sz(wide_rows, cols));
                for (int m : {16, 32}) {
                    const std::vector<uint16_t> x_bf16 =
                        make_queries(m, wide_rows, sub_ref, false, true);
                    DeviceArray<uint16_t> x_dev(x_bf16);
                    std::vector<float> ref_logits;
                    std::vector<int32_t> ref_am;
                    compute_ref_logits_f64(m, wide_rows, cols, sub_ref, x_bf16, ref_logits, ref_am);
                    for (head::pruned::MmaMode mode :
                         {head::pruned::MmaMode::b1_xor, head::pruned::MmaMode::s8}) {
                        if (mode == head::pruned::MmaMode::b1_xor && ctx.facts.cc_major >= 10) {
                            continue;
                        }
                        const auto idx = head::pruned::bind_index(
                            idx_buf.get(), idx_buf.bytes(), wide_rows, cols, ctx.facts.sms, mode);
                        head::pruned::build(w_sub, idx, ctx.stream.get());
                        head::pruned::argmax(x_dev.get(), m, w_sub, idx, got_am.get(), ws,
                                             ctx.stream.get(), stats_dev.get(), 0.0f);
                        ctx.sync();
                        const auto am_h = got_am.download();
                        for (int mi = 0; mi < m; ++mi) SEPPIA_TEST_EQ(am_h[sz(mi)], ref_am[sz(mi)]);
                        head::pruned::topk(x_dev.get(), m, 20, w_sub, idx, got_ids.get(),
                                           got_vals.get(), ws, ctx.stream.get(), stats_dev.get(),
                                           false);
                        ctx.sync();
                        verify_topk_rows(m, wide_rows, 20, ref_logits, got_ids.download(),
                                         got_vals.download(), 1e-4f);
                    }
                }
            }
        }

        model::PrunedHead ph{};
        SEPPIA_TEST_CHECK(ph.init(w_q8, rows, ctx.facts, ctx.stream.get(), std::size_t{64} << 20,
                                  "test_pruned_oom"));
        SEPPIA_TEST_CHECK(ph.ready && ph.handle().ready);
        ctx.sync();
        const std::vector<uint16_t> x8 = make_queries(8, rows, q8_ref, false, true);
        DeviceArray<uint16_t> x8_dev(x8);
        std::vector<float> ref_logits;
        std::vector<int32_t> ref_am;
        compute_ref_logits_f64(8, rows, cols, q8_ref, x8, ref_logits, ref_am);

        cuda::Graph g;
        g.capture(ctx.stream.get(), [&] {
            ph.argmax(x8_dev.get(), 8, got_am.get(), ctx.stream.get(), 0.0f);
            ph.topk(x8_dev.get(), 8, 20, got_ids.get(), got_vals.get(), ctx.stream.get(), false);
        });
        g.instantiate(ctx.stream.get());
        for (int rep = 0; rep < 3; ++rep) {
            g.launch(ctx.stream.get());
            ctx.sync();
            const auto am_h = got_am.download();
            for (int mi = 0; mi < 8; ++mi) SEPPIA_TEST_EQ(am_h[sz(mi)], ref_am[sz(mi)]);
            verify_topk_rows(8, rows, 20, ref_logits, got_ids.download(), got_vals.download(),
                             1e-4f);
        }
        ph.reset();
        SEPPIA_TEST_CHECK(!ph.ready);
        std::printf(
            "PASS Qwen4 H=2048 V=32768 exactness (q8_0 raw+split, q6_k, bf16; b1+s8; M=1,8,16,32; top1/20/64; PrunedHead graph)\n");
    }

    {
        constexpr int rows = 248320;
        constexpr int k_proto_rows = 1024;
        constexpr int k_max_q = 8;
        constexpr int k_targets_per_q = 24;
        constexpr int k_total_targets = k_max_q * k_targets_per_q;
        const int n_blk = cols / 32;
        const std::size_t row_bytes = sz(n_blk) * sizeof(BlockQ8_0);
        std::vector<uint8_t> q8_raw(sz(rows) * row_bytes);
        const std::vector<uint8_t> proto = make_q8_0_host(rng, k_proto_rows, cols, 0.03f, false);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(q8_raw.data() + sz(r) * row_bytes,
                        proto.data() + sz(r % k_proto_rows) * row_bytes, row_bytes);
        }

        std::array<int, k_total_targets> target_ids{};
        std::vector<uint8_t> target_raw = make_q8_0_host(rng, k_total_targets, cols, 0.05f, false);
        std::vector<float> target_f32 = dequant_q8_0_host(target_raw, k_total_targets, cols);
        for (int ti = 0; ti < k_total_targets; ++ti) {
            int r = (ti == 0) ? 13 : ((ti == (k_max_q - 1) * k_targets_per_q) ? (rows - 1)
                                                                               : ((ti * 1277 + 37) % rows));
            while (std::find(target_ids.begin(), target_ids.begin() + ti, r) !=
                   target_ids.begin() + ti) {
                r = (r + 1) % rows;
            }
            target_ids[sz(ti)] = r;
            std::memcpy(q8_raw.data() + sz(r) * row_bytes, target_raw.data() + sz(ti) * row_bytes,
                        row_bytes);
        }

        DeviceArray<uint8_t> q8_dev(q8_raw);
        weights::Dense w_q8{};
        w_q8.data = q8_dev.get();
        w_q8.rows = rows;
        w_q8.cols = cols;
        w_q8.format = weights::DenseFormat::q8_0;

        model::PrunedHead ph{};
        SEPPIA_TEST_CHECK(ph.init(w_q8, rows, ctx.facts, ctx.stream.get(), std::size_t{64} << 20,
                                  "qwen4_248k_oom"));
        ctx.sync();

        DeviceArray<int32_t> got_am(k_max_q);
        DeviceArray<int32_t> got_ids(sz(k_max_q, 20));
        DeviceArray<float> got_vals(sz(k_max_q, 20));
        DeviceArray<head::pruned::Stats> stats_dev(1);

        for (int m : {1, 8}) {
            std::vector<float> x_f32(sz(m, cols));
            for (int mi = 0; mi < m; ++mi) {
                const std::vector<float> noise = randn(rng, cols, 0.15);
                for (int c = 0; c < cols; ++c) x_f32[sz(mi, cols) + sz(c)] = noise[sz(c)];
                for (int k = 0; k < k_targets_per_q; ++k) {
                    const float wgt = 32.0f / (1.0f + 0.35f * static_cast<float>(k));
                    const float* tw = target_f32.data() + sz(mi * k_targets_per_q + k, cols);
                    for (int c = 0; c < cols; ++c) x_f32[sz(mi, cols) + sz(c)] += wgt * tw[c];
                }
            }
            const std::vector<uint16_t> x_bf16 = to_bf16(x_f32);
            DeviceArray<uint16_t> x_dev(x_bf16);

            std::vector<float> proto_dots;
            std::vector<float> target_dots;
            compute_ref_q8_0_row_dots(m, k_proto_rows, cols, proto, x_bf16, proto_dots);
            compute_ref_q8_0_row_dots(m, k_total_targets, cols, target_raw, x_bf16, target_dots);

            std::vector<float> ref_logits(sz(m, rows));
            std::vector<int32_t> ref_am(sz(m), 0);
            for (int mi = 0; mi < m; ++mi) {
                float* dst = ref_logits.data() + sz(mi, rows);
                const float* pd = proto_dots.data() + sz(mi, k_proto_rows);
                for (int r = 0; r < rows; ++r) dst[r] = pd[r % k_proto_rows];
                const float* td = target_dots.data() + sz(mi, k_total_targets);
                for (int ti = 0; ti < k_total_targets; ++ti) dst[target_ids[sz(ti)]] = td[ti];
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_r = 0;
                for (int r = 0; r < rows; ++r) {
                    if (dst[r] > best_v || (dst[r] == best_v && r < best_r)) {
                        best_v = dst[r];
                        best_r = r;
                    }
                }
                ref_am[sz(mi)] = best_r;
            }

            ph.argmax(x_dev.get(), m, got_am.get(), ctx.stream.get(), 0.0f, nullptr,
                      stats_dev.get());
            ctx.sync();
            const auto am_h = got_am.download();
            for (int mi = 0; mi < m; ++mi) SEPPIA_TEST_EQ(am_h[sz(mi)], ref_am[sz(mi)]);
            const auto st = stats_dev.download()[0];
            const double surv4_pct = 100.0 * static_cast<double>(st.surv4_rows) / rows;
            SEPPIA_TEST_CHECK(surv4_pct < 5.0);

            ph.topk(x_dev.get(), m, 20, got_ids.get(), got_vals.get(), ctx.stream.get(), false,
                    nullptr, stats_dev.get());
            ctx.sync();
            verify_topk_rows(m, rows, 20, ref_logits, got_ids.download(), got_vals.download(),
                             1e-4f);
        }
        std::printf(
            "PASS Qwen4 production shape H=2048 V=248320 Q8_0 exactness (M=1,8; top-1 & top-20 parity)\n");
    }
}

void run_unspecialized_width_and_adversarial_suite(const GpuContext& ctx) {
    Rng rng(0x3072BEEFULL);
    constexpr int rows = 2048;
    constexpr int top_k = 8;
    for (int cols : {512, 1024, 3072, 4096}) {
        SEPPIA_TEST_CHECK(head::pruned::is_supported_cols(cols));
        std::vector<float> w_raw = randn(rng, sz(rows, cols), 0.04);
        std::vector<float> cluster_dir(sz(cols), 0.0f);
        for (int c = 0; c < cols; ++c) {
            cluster_dir[sz(c)] = 0.06f + 0.02f * static_cast<float>(rng.normal());
        }
        for (int r = 0; r < rows; ++r) {
            if ((r & 3) == 0) {
                for (int c = 0; c < cols; ++c) {
                    w_raw[sz(r, cols) + sz(c)] += 0.65f * cluster_dir[sz(c)];
                }
            }
        }
        for (int mi = 0; mi < 8; ++mi) {
            const int target = 1001 + mi * 97;
            for (int c = 0; c < cols; ++c) {
                w_raw[sz(target, cols) + sz(c)] += 1.0f * cluster_dir[sz(c)];
            }
        }
        const std::vector<uint16_t> w_bf16_h = to_bf16(w_raw);
        std::vector<float> w_ref(sz(rows, cols));
        for (std::size_t i = 0; i < w_ref.size(); ++i) w_ref[i] = bf16_to_f32(w_bf16_h[i]);
        DeviceArray<uint16_t> w_bf16_dev(w_bf16_h);
        WeightBundle wb =
            make_weights(w_bf16_dev, rows, cols, weights::DenseFormat::bf16, ctx.stream.get());

        DeviceArray<uint8_t> idx_buf(head::pruned::index_bytes(rows, cols).total_bytes);
        DeviceArray<uint8_t> ws_buf(head::pruned::workspace_bytes(8, rows));
        const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};
        DeviceArray<int32_t> got_am(8);
        DeviceArray<int32_t> got_ids(sz(8, top_k));
        DeviceArray<float> got_vals(sz(8, top_k));

        for (head::pruned::MmaMode mode :
             {head::pruned::MmaMode::b1_xor, head::pruned::MmaMode::s8}) {
            if (mode == head::pruned::MmaMode::b1_xor && ctx.facts.cc_major >= 10) continue;
            const auto idx = head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, cols,
                                                      ctx.facts.sms, mode);
            head::pruned::build(wb.desc, idx, ctx.stream.get());
            ctx.sync();

            for (int m : {1, 2, 3, 4, 8}) {
                std::vector<float> x_f32 = randn(rng, sz(m, cols), 0.10);
                for (int mi = 0; mi < m; ++mi) {
                    const int target = 1001 + mi * 97;
                    for (int c = 0; c < cols; ++c) {
                        x_f32[sz(mi, cols) + sz(c)] += 4.0f * w_ref[sz(target, cols) + sz(c)];
                    }
                }
                const std::vector<uint16_t> x_bf16 = to_bf16(x_f32);
                DeviceArray<uint16_t> x_dev(x_bf16);
                std::vector<float> ref_logits;
                std::vector<int32_t> ref_am;
                compute_ref_logits_f64(m, rows, cols, w_ref, x_bf16, ref_logits, ref_am);

                for (int rep = 0; rep < 3; ++rep) {
                    head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_am.get(), ws,
                                         ctx.stream.get(), nullptr, 0.0f);
                    ctx.sync();
                    const auto got = got_am.download();
                    for (int mi = 0; mi < m; ++mi) SEPPIA_TEST_EQ(got[sz(mi)], ref_am[sz(mi)]);
                }
                head::pruned::topk(x_dev.get(), m, top_k, wb.desc, idx, got_ids.get(),
                                   got_vals.get(), ws, ctx.stream.get(), nullptr, false);
                ctx.sync();
                verify_topk_rows(m, rows, top_k, ref_logits, got_ids.download(),
                                 got_vals.download(), 1e-4f);
            }
        }
    }

    constexpr int adv_rows = 512;
    constexpr int adv_cols = 2048;
    const std::vector<uint8_t> q8_raw = make_q8_0_host(rng, adv_rows, adv_cols, 0.08f, false);
    const std::vector<float> q8_ref = dequant_q8_0_host(q8_raw, adv_rows, adv_cols);
    DeviceArray<uint8_t> q8_dev(q8_raw);
    weights::Dense w_q8{};
    w_q8.data = q8_dev.get();
    w_q8.rows = adv_rows;
    w_q8.cols = adv_cols;
    w_q8.format = weights::DenseFormat::q8_0;

    std::vector<float> x_adv = randn(rng, sz(4, adv_cols), 0.25);
    for (int c = 0; c < adv_cols; ++c) {
        x_adv[sz(0, adv_cols) + sz(c)] += 6.0f * q8_ref[sz(37, adv_cols) + sz(c)];
    }
    x_adv[sz(1, adv_cols) + 5] = std::numeric_limits<float>::quiet_NaN();
    x_adv[sz(2, adv_cols) + 17] = std::numeric_limits<float>::infinity();
    x_adv[sz(3, adv_cols) + 33] = -std::numeric_limits<float>::infinity();
    const std::vector<uint16_t> x_adv_bf16 = to_bf16(x_adv);
    DeviceArray<uint16_t> x_adv_dev(x_adv_bf16);

    DeviceArray<uint8_t> idx_buf(head::pruned::index_bytes(adv_rows, adv_cols).total_bytes);
    DeviceArray<uint8_t> ws_buf(head::pruned::workspace_bytes(4, adv_rows));
    const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};
    DeviceArray<int32_t> got_am(4);
    DeviceArray<int32_t> got_ids(sz(4, 8));
    DeviceArray<float> got_vals(sz(4, 8));

    const auto idx = head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), adv_rows, adv_cols,
                                              ctx.facts.sms,
                                              head::pruned::default_mma_mode(ctx.facts.cc_major));
    head::pruned::build(w_q8, idx, ctx.stream.get());
    head::pruned::argmax(x_adv_dev.get(), 4, w_q8, idx, got_am.get(), ws, ctx.stream.get(), nullptr,
                         0.0f);
    head::pruned::topk(x_adv_dev.get(), 4, 8, w_q8, idx, got_ids.get(), got_vals.get(), ws,
                       ctx.stream.get(), nullptr, false);
    ctx.sync();

    const auto am_h = got_am.download();
    const auto ids_h = got_ids.download();
    SEPPIA_TEST_CHECK(am_h[0] >= 0 && am_h[0] < adv_rows);
    for (int mi : {1, 2, 3}) {
        SEPPIA_TEST_EQ(am_h[sz(mi)], -1);
        for (int k = 0; k < 8; ++k) SEPPIA_TEST_EQ(ids_h[sz(mi, 8) + sz(k)], -1);
    }
    std::printf(
        "PASS unspecialized widths (#456: 512/1024/3072/4096, M=1..8, b1+s8) & adversarial NaN/Inf\n");
}

void run_real_inkling_suite(const GpuContext& ctx) {
    const std::filesystem::path model_st = find_model_safetensors();
    if (model_st.empty() || !std::filesystem::exists(model_st)) {
        std::printf(
            "SKIP real Inkling-2-Mini bench (SEPPIA_MODEL_PATH not set or missing safetensors)\n");
        return;
    }

    safetensors::File sf(model_st);
    const auto& t = sf.require("model.llm.unembed.weight");
    const int rows = seppia::models::inkling2::k_vocab_padded;
    const int copy_rows = seppia::models::inkling2::k_vocab_unpadded;
    SEPPIA_TEST_CHECK(t.shape.size() == 2 && t.shape[0] >= copy_rows && t.shape[1] == k_hidden);

    DeviceArray<uint16_t> w_bf16(sz(rows, k_hidden));
    CUDA_CHECK(cudaMemcpy(w_bf16.get(), t.data, sz(copy_rows, k_hidden) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_all_bf16;
    const char* xf_env = std::getenv("SEPPIA_PRUNED_XF_PATH");
    const std::filesystem::path xf_path =
        (xf_env != nullptr && xf_env[0] != '\0') ? std::filesystem::path(xf_env)
                                                 : std::filesystem::path{};
    if (!xf_path.empty() && std::filesystem::exists(xf_path)) {
        std::ifstream in(xf_path, std::ios::binary | std::ios::ate);
        const std::size_t bytes = static_cast<std::size_t>(in.tellg());
        in.seekg(0);
        h_all_bf16.resize(bytes / sizeof(uint16_t));
        in.read(reinterpret_cast<char*>(h_all_bf16.data()), static_cast<std::streamsize>(bytes));
    } else {
        Rng rng(9911);
        const int n_syn = 32;
        std::vector<float> h_f(sz(n_syn, k_hidden));
        const auto* w_raw = reinterpret_cast<const uint16_t*>(t.data);
        for (int n = 0; n < n_syn; ++n) {
            const int tok = (n * 5413 + 77) % rows;
            for (int c = 0; c < k_hidden; ++c) {
                const float wv = bf16_to_f32(w_raw[sz(tok, k_hidden) + sz(c)]);
                h_f[sz(n, k_hidden) + sz(c)] =
                    static_cast<float>(rng.normal() * 3.5) + 48.0f * wv;
            }
        }
        h_all_bf16 = to_bf16(h_f);
    }
    const int n_vecs = static_cast<int>(h_all_bf16.size() / k_hidden);
    SEPPIA_TEST_CHECK(n_vecs >= 8);

    const auto idx_bytes = head::pruned::index_bytes(rows, k_hidden);
    DeviceArray<uint8_t> idx_buf(idx_bytes.total_bytes);
    const head::pruned::Index idx =
        head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, k_hidden);

    const std::size_t ws_bytes = head::pruned::workspace_bytes(8, rows);
    DeviceArray<uint8_t> ws_buf(ws_bytes);
    const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};

    const auto hws_b = head::workspace_bytes(8);
    DeviceArray<uint8_t> hws_scratch(hws_b.scratch_bytes);
    DeviceArray<uint32_t> hws_cnt(hws_b.counter_bytes / sizeof(uint32_t));
    const head::Workspace hws{hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(),
                              hws_cnt.bytes()};

    DeviceArray<float> ref_logits(sz(8, rows));
    DeviceArray<int32_t> ref_out(8);
    DeviceArray<int32_t> got_out(8);
    DeviceArray<head::pruned::Stats> stats_dev(1);

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_weights(w_bf16, rows, k_hidden, fmt, ctx.stream.get());
        cuda::Event ev0 = cuda::Event::create(0);
        cuda::Event ev1 = cuda::Event::create(0);
        ev0.record(ctx.stream.get());
        head::pruned::build(wb.desc, idx, ctx.stream.get());
        ev1.record(ctx.stream.get());
        ctx.sync();
        float build_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev0.get(), ev1.get()));

        int mismatches = 0;
        for (int n = 0; n < n_vecs; ++n) {
            DeviceArray<uint16_t> x_dev(
                std::span<const uint16_t>(h_all_bf16.data() + sz(n, k_hidden), k_hidden));
            dense::head(x_dev.get(), 1, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(ref_logits.get(), 1, rows, rows, ref_out.get(), hws, ctx.stream.get());
            head::pruned::argmax(x_dev.get(), 1, wb.desc, idx, got_out.get(), ws, ctx.stream.get(),
                                 stats_dev.get());
            ctx.sync();
            if (ref_out.download()[0] != got_out.download()[0]) ++mismatches;
        }
        SEPPIA_TEST_EQ(mismatches, 0);

        for (int m : {1, 2, 4, 8}) {
            const int groups = n_vecs / m;
            std::vector<float> base_samples;
            std::vector<float> pruned_samples;
            const int n_bench = std::min(groups, 24);
            for (int g = 0; g < n_bench; ++g) {
                DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(
                    h_all_bf16.data() + sz(g * m, k_hidden), sz(m, k_hidden)));
                for (int it = 0; it < 3; ++it) {
                    ev0.record(ctx.stream.get());
                    dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                                ctx.stream.get());
                    head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws,
                                 ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    base_samples.push_back(ms * 1000.0f);

                    ev0.record(ctx.stream.get());
                    head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_out.get(), ws,
                                         ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    pruned_samples.push_back(ms * 1000.0f);
                }
            }
            const float b_us = median(base_samples);
            const float p_us = median(pruned_samples);
            std::printf("  fmt=%-4.*s M=%d | base=%6.1f us | pruned=%6.1f us | speedup=%.2fx\n",
                        static_cast<int>(weights::name_of(fmt).size()),
                        weights::name_of(fmt).data(), m, b_us, p_us, b_us / p_us);
        }
        std::printf("PASS real Inkling-2 fmt=%.*s (build=%.1f ms): 0/%d mismatches\n",
                    static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                    build_ms, n_vecs);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_pruned_unembed", [] {
        run_policy_and_head_contract_suite();
        GpuContext ctx;
        run_synthetic_suite(ctx);
        run_qwen4_2048_suite(ctx);
        run_unspecialized_width_and_adversarial_suite(ctx);
        run_real_inkling_suite(ctx);
    });
}
