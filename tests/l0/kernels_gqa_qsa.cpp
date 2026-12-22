#include "core/cuda/graph.h"
#include "core/host/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "l0_common.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = 16;
constexpr int k_hkv = 2;
constexpr int k_d = attn::k_gqa_head_dim;
constexpr int k_qsa_hq = 4;
constexpr int k_qsa_d = attn::k_qsa_head_dim;
constexpr int k_qsa_r = attn::k_qsa_compress_ratio;

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<double> cpu_gqa_ref(const std::vector<float>& q, const std::vector<float>& k,
                                const std::vector<float>& v, const std::vector<float>* gate,
                                int gate_head_stride, int gate_row_stride, int tokens, int pos0,
                                int q_heads, int kv_heads, int head_dim,
                                const std::vector<std::vector<int>>* sparse_keys) {
    const int gqa = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> out(static_cast<std::size_t>(tokens) * q_heads * head_dim, 0.0);

    for (int ti = 0; ti < tokens; ++ti) {
        const int ctx = pos0 + ti + 1;
        std::vector<int> key_list;
        if (sparse_keys != nullptr) {
            key_list = (*sparse_keys)[static_cast<std::size_t>(ti)];
        } else {
            key_list.resize(static_cast<std::size_t>(ctx));
            std::iota(key_list.begin(), key_list.end(), 0);
        }

        for (int hq = 0; hq < q_heads; ++hq) {
            const int g = hq / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(ti) * q_heads + hq) * head_dim;

            double mx = -1e300;
            std::vector<double> logits(key_list.size(), 0.0);
            for (std::size_t j = 0; j < key_list.size(); ++j) {
                const int kt = key_list[j];
                const std::size_t k_off = (static_cast<std::size_t>(kt) * kv_heads + g) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q[q_off + d]) * static_cast<double>(k[k_off + d]);
                }
                logits[j] = dot * scale;
                if (logits[j] > mx) mx = logits[j];
            }

            double l = 0.0;
            std::vector<double> probs(key_list.size(), 0.0);
            for (std::size_t j = 0; j < key_list.size(); ++j) {
                probs[j] = std::exp(logits[j] - mx);
                l += probs[j];
            }

            const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (std::size_t j = 0; j < key_list.size(); ++j) {
                    const int kt = key_list[j];
                    const std::size_t v_off =
                        (static_cast<std::size_t>(kt) * kv_heads + g) * head_dim;
                    acc += probs[j] * static_cast<double>(v[v_off + d]);
                }
                double val = acc * inv_l;
                if (gate != nullptr) {
                    const std::size_t g_off = static_cast<std::size_t>(ti) * gate_row_stride +
                                              static_cast<std::size_t>(hq) * gate_head_stride + d;
                    val *= sigmoid_f64(static_cast<double>((*gate)[g_off]));
                }
                out[q_off + d] = val;
            }
        }
    }
    return out;
}

template <class RefT>
double rel_l2_err(const std::vector<float>& got, const std::vector<RefT>& ref) noexcept {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double diff = static_cast<double>(got[i]) - r;
        num += diff * diff;
        den += r * r;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

template <class RefT>
double cosine_sim(const std::vector<float>& got, const std::vector<RefT>& ref) noexcept {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    return dot / std::sqrt(std::max(ng * nr, 1e-30));
}

template <class RefT>
double max_abs_diff_f32(const std::vector<float>& a, const std::vector<RefT>& b) noexcept {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double mx = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return mx;
}

struct SealBuffers {
    DeviceArray<uint8_t> k_cache;
    DeviceArray<uint8_t> v_cache;
    DeviceArray<uint8_t> aux_cache;
    DeviceArray<uint16_t> k_sink;
    DeviceArray<uint16_t> v_sink;
    DeviceArray<uint16_t> k_win;
    DeviceArray<uint16_t> v_win;

    SealBuffers(kv::Format fmt, int max_tokens, int kv_heads, int head_dim) {
        const std::size_t n_blocks = kv::blocks(fmt, max_tokens);
        k_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                       attn::gqa_seal_k_block_bytes(fmt, head_dim));
        v_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                       attn::gqa_seal_v_block_bytes(fmt, head_dim));
        aux_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                         attn::gqa_seal_aux_block_bytes(head_dim));
        k_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
        v_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
        k_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
        v_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
    }
};

struct PackedKv {
    DeviceArray<uint16_t> k_bf16;
    DeviceArray<uint16_t> v_bf16;
    DeviceArray<uint8_t> k_fp8;
    DeviceArray<uint8_t> v_fp8;
    std::unique_ptr<SealBuffers> seal;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;

    PackedKv(kv::Format fmt, int max_tokens, int kv_heads, int head_dim) {
        const std::size_t elems = static_cast<std::size_t>(max_tokens) * kv_heads * head_dim;
        if (fmt == kv::Format::bf16) {
            k_bf16 = DeviceArray<uint16_t>(elems);
            v_bf16 = DeviceArray<uint16_t>(elems);
            k_cache = k_bf16.get();
            v_cache = v_bf16.get();
        } else if (fmt == kv::Format::fp8) {
            k_fp8 = DeviceArray<uint8_t>(elems);
            v_fp8 = DeviceArray<uint8_t>(elems);
            k_cache = k_fp8.get();
            v_cache = v_fp8.get();
        } else {
            seal = std::make_unique<SealBuffers>(fmt, max_tokens, kv_heads, head_dim);
            k_cache = seal->k_cache.get();
            v_cache = seal->v_cache.get();
            aux_cache = seal->aux_cache.get();
            k_sink = seal->k_sink.get();
            v_sink = seal->v_sink.get();
            k_win = seal->k_win.get();
            v_win = seal->v_win.get();
        }
    }

    template <class T>
    void bind(T& args) const noexcept {
        args.k_cache = k_cache;
        args.v_cache = v_cache;
        args.aux_cache = aux_cache;
        args.k_sink = k_sink;
        args.v_sink = v_sink;
        args.k_win = k_win;
        args.v_win = v_win;
    }

    void pack_all(const GpuContext& gpu, kv::Format fmt, const uint16_t* k, const uint16_t* v,
                  int tokens, const attn::GqaShape& shape) const {
        attn::GqaPackKv pack{};
        pack.format = fmt;
        pack.k = k;
        pack.v = v;
        pack.tokens = tokens;
        pack.pos0 = 0;
        pack.shape = shape;
        bind(pack);
        attn::gqa_pack_kv(pack, gpu.stream.get());
    }
};

void quantize_fp8_ref(kv::Format fmt, std::vector<float>& k_ref, std::vector<float>& v_ref) {
    if (fmt != kv::Format::fp8) return;
    for (float& x : k_ref) x = fp8_e4m3_to_f32(f32_to_e4m3(x));
    for (float& x : v_ref) x = fp8_e4m3_to_f32(f32_to_e4m3(x));
}

void check_gqa_accuracy(kv::Format fmt, double rel, double cos) {
    if (fmt == kv::Format::bf16 || fmt == kv::Format::fp8) {
        SEPPIA_TEST_CHECK(rel < 1e-2);
        SEPPIA_TEST_CHECK(cos > 0.9999);
    } else if (fmt == kv::Format::seal4) {
        SEPPIA_TEST_CHECK(rel < 0.09);
        SEPPIA_TEST_CHECK(cos > 0.995);
    } else if (fmt == kv::Format::seal3) {
        SEPPIA_TEST_CHECK(rel < 0.12);
        SEPPIA_TEST_CHECK(cos > 0.99);
    } else {
        SEPPIA_TEST_CHECK(rel < 0.28);
        SEPPIA_TEST_CHECK(cos > 0.96);
    }
}

void verify_qsa_topk_row(const std::vector<float>& q_idx,
                         const std::vector<std::array<double, k_qsa_d>>& pool_f64, int mi,
                         int n_vis_blocks, const int32_t* got_row, int k_expect,
                         bool check_exact_bounds) {
    const double inv_sqrt_qsa = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
    std::vector<std::pair<double, int>> scored;
    scored.reserve(static_cast<std::size_t>(n_vis_blocks));
    for (int b = 0; b < n_vis_blocks; ++b) {
        double total = 0.0;
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            double dot = 0.0;
            for (int d = 0; d < k_qsa_d; ++d) {
                dot += static_cast<double>(q_idx[q_off + d]) *
                       pool_f64[static_cast<std::size_t>(b)][d];
            }
            if (dot > 0.0) total += dot;
        }
        scored.emplace_back(total * inv_sqrt_qsa, b);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<uint8_t> in_ref(static_cast<std::size_t>(n_vis_blocks), 0);
    for (int i = 0; i < k_expect; ++i) {
        in_ref[static_cast<std::size_t>(scored[static_cast<std::size_t>(i)].second)] = 1;
    }

    std::vector<uint8_t> seen(static_cast<std::size_t>(n_vis_blocks), 0);
    int set_matches = 0;
    for (int i = 0; i < k_expect; ++i) {
        const int got_b = got_row[i];
        if (check_exact_bounds) SEPPIA_TEST_CHECK(got_b >= 0 && got_b < n_vis_blocks);
        if (got_b >= 0 && got_b < n_vis_blocks) {
            SEPPIA_TEST_EQ(seen[static_cast<std::size_t>(got_b)], uint8_t{0});
            seen[static_cast<std::size_t>(got_b)] = 1;
            if (in_ref[static_cast<std::size_t>(got_b)] != 0) ++set_matches;
        }
    }
    const int min_need = (n_vis_blocks <= k_expect) ? k_expect : (k_expect - 2);
    SEPPIA_TEST_CHECK(set_matches >= min_need);
}

void test_gqa_dense_format(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                           bool with_gate, bool interleaved_gate, bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_prefill =
        randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hq * k_d, 0.5);

    const int gate_hs = interleaved_gate ? (2 * k_d) : k_d;
    const int gate_rs = k_hq * gate_hs;
    std::vector<float> gate_buf;
    if (with_gate) {
        gate_buf = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * gate_rs, 1.0);
    }

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_pre(to_bf16(q_prefill));
    DeviceArray<uint16_t> d_gate_pre(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{});
    DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(total_ctx) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    if (kv::is_sealed(fmt) && use_pos_dev && total_ctx > 400) {
        const int pre_n = total_ctx - 24;
        kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), pre_n, shape);

        DeviceArray<int64_t> d_pos(1);
        for (int p = pre_n; p < total_ctx; p += m_decode) {
            const int step = std::min(m_decode, total_ctx - p);
            std::vector<int64_t> hp = {p};
            d_pos.upload(hp);
            attn::GqaPackKv dp{};
            dp.format = fmt;
            dp.k = d_k_in.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
            dp.v = d_v_in.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
            dp.tokens = step;
            dp.pos_dev = d_pos.get();
            dp.shape = shape;
            kv_buf.bind(dp);
            attn::gqa_pack_kv(dp, gpu.stream.get());

            attn::GqaSealStep st{};
            st.format = fmt;
            st.pos = d_pos.get();
            st.m = step;
            st.layers = 1;
            st.k_cache[0] = kv_buf.seal->k_cache.get();
            st.v_cache[0] = kv_buf.seal->v_cache.get();
            st.aux_cache[0] = kv_buf.seal->aux_cache.get();
            st.k_win[0] = kv_buf.seal->k_win.get();
            st.v_win[0] = kv_buf.seal->v_win.get();
            st.shape = shape;
            attn::gqa_seal_step(st, gpu.stream.get());
            gpu.sync();
        }
    } else {
        kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), total_ctx, shape);
    }

    const int prefill_tail = std::min(total_ctx, 32);
    const int prefill_pos0 = total_ctx - prefill_tail;
    attn::GqaPrefill pre{};
    pre.q = d_q_pre.get() + static_cast<std::size_t>(prefill_pos0) * k_hq * k_d;
    pre.gate = with_gate
                   ? (d_gate_pre.get() + static_cast<std::size_t>(prefill_pos0) * gate_rs +
                      (interleaved_gate ? k_d : 0))
                   : nullptr;
    pre.gate_head_stride = with_gate ? gate_hs : 0;
    pre.gate_row_stride = with_gate ? gate_rs : 0;
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = prefill_tail;
    pre.pos0 = prefill_pos0;
    pre.kv_len = total_ctx;
    pre.out = d_out_pre.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_dec_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    attn::GqaDecode dec{};
    dec.q = d_q_pre.get() + static_cast<std::size_t>(dec_pos0) * k_hq * k_d;
    dec.gate = with_gate
                   ? (d_gate_pre.get() + static_cast<std::size_t>(dec_pos0) * gate_rs +
                      (interleaved_gate ? k_d : 0))
                   : nullptr;
    dec.gate_head_stride = with_gate ? gate_hs : 0;
    dec.gate_row_stride = with_gate ? gate_rs : 0;
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0;
    dec.pos_dev = use_pos_dev ? d_dec_pos.get() : nullptr;
    dec.max_ctx_tokens = total_ctx;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    std::vector<float> q_slice(
        q_prefill.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * k_hq * k_d,
        q_prefill.end());
    std::vector<float> gate_slice;
    if (with_gate) {
        gate_slice.assign(
            gate_buf.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * gate_rs +
                (interleaved_gate ? k_d : 0),
            gate_buf.end());
    }
    const auto ref_pre =
        cpu_gqa_ref(q_slice, k_ref, v_ref, with_gate ? &gate_slice : nullptr, gate_hs, gate_rs,
                    prefill_tail, prefill_pos0, k_hq, k_hkv, k_d, nullptr);

    auto got_pre = bf16_download(d_out_pre);
    got_pre.resize(ref_pre.size());
    const auto got_dec = bf16_download(d_out_dec);
    const std::size_t dec_off = static_cast<std::size_t>(prefill_tail - m_decode) * k_hq * k_d;
    const std::vector<double> ref_dec(ref_pre.begin() + static_cast<std::ptrdiff_t>(dec_off),
                                      ref_pre.end());

    const double pre_rel = rel_l2_err(got_pre, ref_pre);
    const double pre_cos = cosine_sim(got_pre, ref_pre);
    const double dec_rel = rel_l2_err(got_dec, ref_dec);
    const double dec_cos = cosine_sim(got_dec, ref_dec);
    check_gqa_accuracy(fmt, pre_rel, pre_cos);
    check_gqa_accuracy(fmt, dec_rel, dec_cos);

    std::printf("  gqa_%s ctx=%d m=%d gate=%d/%d pos_dev=%d: pre_rel=%.5f dec_rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, with_gate ? 1 : 0,
                interleaved_gate ? 2 : 1, use_pos_dev ? 1 : 0, pre_rel, dec_rel, dec_cos);
}

void test_qsa_indexer_and_sparse_decode(const GpuContext& gpu, kv::Format fmt, int m_decode,
                                        int ctx_len, int budget, uint64_t seed) {
    Rng rng(seed);
    const int top_blocks = budget / k_qsa_r;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const int max_blocks = (ctx_len + k_qsa_r - 1) / k_qsa_r;
    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_qsa_hq * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    const int c0 = std::min(317, std::max(1, ctx_len - 10));
    const std::array<int, 5> chunks = {c0, 1, 1, 7, ctx_len - c0 - 9};
    int cur_pos = 0;
    for (int c : chunks) {
        attn::QsaIndexAppend app{};
        app.k_raw = d_k_idx_raw.get() + static_cast<std::size_t>(cur_pos) * k_qsa_d;
        app.k_norm_weight = d_k_norm_w.get();
        app.norm_eps = k_eps;
        app.rotary_dim = k_rotary;
        app.rope_theta = k_theta;
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_qsa_r;
        app.tokens = c;
        app.pos0 = cur_pos;
        app.k_raw_tail = d_k_tail.get();
        app.k_pool_fp8 = d_k_pool.get();
        attn::qsa_index_append(app, gpu.stream.get());
        cur_pos += c;
    }
    SEPPIA_TEST_EQ(cur_pos, ctx_len);

    const int dec_pos0 = ctx_len - m_decode;
    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t sel_scratch_b = attn::qsa_index_select_scratch_bytes(m_decode, max_blocks);
    DeviceArray<uint8_t> d_sel_scratch(sel_scratch_b);
    DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(m_decode) * top_blocks);
    DeviceArray<int32_t> d_sel_counts(m_decode);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q_idx.get();
    sel.k_pool_fp8 = d_k_pool.get();
    sel.m = m_decode;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos_dev = d_pos.get();
    sel.max_blocks = max_blocks;
    sel.scratch = d_sel_scratch.get();
    sel.scratch_bytes = sel_scratch_b;
    sel.selected_blocks = d_sel_blocks.get();
    sel.selected_counts = d_sel_counts.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_pool_fp8 = d_k_pool.download();
    const auto got_sel_blocks = d_sel_blocks.download();
    const auto got_sel_counts = d_sel_counts.download();

    const int full_blocks = ctx_len / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(full_blocks));
    double max_pool_diff = 0.0;
    for (int b = 0; b < full_blocks; ++b) {
        std::array<double, k_qsa_d> mu{};
        for (int i = 0; i < k_qsa_r; ++i) {
            const std::size_t off = static_cast<std::size_t>(b * k_qsa_r + i) * k_qsa_d;
            for (int d = 0; d < k_qsa_d; ++d) mu[d] += static_cast<double>(k_idx_raw[off + d]);
        }
        double ss = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) {
            mu[d] /= static_cast<double>(k_qsa_r);
            ss += mu[d] * mu[d];
        }
        const double rs = 1.0 / std::sqrt(ss / static_cast<double>(k_qsa_d) + k_eps);
        for (int d = 0; d < k_qsa_d; ++d) mu[d] *= rs * static_cast<double>(k_norm_w[d]);

        const int half_rot = k_rotary / 2;
        const double block_pos = static_cast<double>(b * k_qsa_r);
        for (int pair = 0; pair < half_rot; ++pair) {
            const double inv_freq =
                std::pow(static_cast<double>(k_theta), -2.0 * pair / static_cast<double>(k_rotary));
            const double ang = block_pos * inv_freq;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double x0 = mu[pair];
            const double x1 = mu[pair + half_rot];
            mu[pair] = x0 * c - x1 * s;
            mu[pair + half_rot] = x0 * s + x1 * c;
        }

        for (int d = 0; d < k_qsa_d; ++d) {
            const double got_v =
                static_cast<double>(fp8_e4m3_to_f32(got_pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d]));
            const double exp_v = static_cast<double>(fp8_e4m3_to_f32(f32_to_e4m3(static_cast<float>(mu[d]))));
            SEPPIA_TEST_CHECK(std::isfinite(got_v));
            const double excess =
                std::max(0.0, std::abs(got_v - mu[d]) - std::abs(exp_v - mu[d]));
            max_pool_diff = std::max(max_pool_diff, excess);
            ref_pool[static_cast<std::size_t>(b)][d] = got_v;
        }
    }
    SEPPIA_TEST_CHECK(max_pool_diff < 1e-3);

    std::vector<std::vector<int>> sparse_keys(m_decode);
    for (int mi = 0; mi < m_decode; ++mi) {
        const int ctx_mi = dec_pos0 + mi + 1;
        const int n_vis_blocks = ctx_mi / k_qsa_r;
        const int k_expect = std::min(n_vis_blocks, top_blocks);
        SEPPIA_TEST_EQ(got_sel_counts[mi], k_expect);
        const int32_t* const got_row =
            got_sel_blocks.data() + static_cast<std::size_t>(mi) * top_blocks;
        verify_qsa_topk_row(q_idx, ref_pool, mi, n_vis_blocks, got_row, k_expect, true);
        for (int i = 0; i < k_expect; ++i) {
            for (int r = 0; r < k_qsa_r; ++r) sparse_keys[mi].push_back(got_row[i] * k_qsa_r + r);
        }
        for (int i = k_expect; i < top_blocks; ++i) SEPPIA_TEST_EQ(got_row[i], -1);
        for (int t = n_vis_blocks * k_qsa_r; t < ctx_mi; ++t) sparse_keys[mi].push_back(t);
    }

    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 0.5);
    const auto gate_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 1.0);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_dec(to_bf16(q_dec));
    DeviceArray<uint16_t> d_gate_dec(to_bf16(gate_dec));
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    PackedKv kv_buf(fmt, ctx_len, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), ctx_len, shape);

    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    attn::GqaDecode dec{};
    dec.q = d_q_dec.get();
    dec.gate = d_gate_dec.get();
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos_dev = d_pos.get();
    dec.max_ctx_tokens = ctx_len;
    dec.selected_blocks = d_sel_blocks.get();
    dec.top_blocks = top_blocks;
    dec.compress_ratio = k_qsa_r;
    dec.budget_tokens = budget;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    const auto ref_sparse =
        cpu_gqa_ref(q_dec, k_ref, v_ref, &gate_dec, k_d, k_hq * k_d, m_decode, dec_pos0, k_hq,
                    k_hkv, k_d, &sparse_keys);
    const auto got_sparse = bf16_download(d_out_dec);
    const double sp_rel = rel_l2_err(got_sparse, ref_sparse);
    const double sp_cos = cosine_sim(got_sparse, ref_sparse);
    check_gqa_accuracy(fmt, sp_rel, sp_cos);

    std::printf("  qsa_sparse_%s ctx=%d budget=%d m=%d: pool_diff=%.5f rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), ctx_len, budget, m_decode, max_pool_diff,
                sp_rel, sp_cos);
}

void test_qsa_tc_and_sparse_prefill(const GpuContext& gpu, kv::Format fmt, int total_ctx,
                                    int pos0, int budget, bool with_gate, uint64_t seed) {
    Rng rng(seed);
    const int tokens = total_ctx - pos0;
    const int top_blocks = budget / k_qsa_r;
    const int max_blocks = (total_ctx + k_qsa_r - 1) / k_qsa_r;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_qsa_hq * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k_idx_raw.get();
    app.k_norm_weight = d_k_norm_w.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rotary;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_qsa_r;
    app.tokens = total_ctx;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool.get();
    attn::qsa_index_append(app, gpu.stream.get());

    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    const std::size_t sel_scratch_b = attn::qsa_index_select_scratch_bytes(tokens, max_blocks);
    DeviceArray<uint8_t> d_sel_scratch(sel_scratch_b);
    DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(tokens) * top_blocks);
    DeviceArray<int32_t> d_sel_counts(tokens);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q_idx.get();
    sel.k_pool_fp8 = d_k_pool.get();
    sel.m = tokens;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos0 = pos0;
    sel.max_blocks = max_blocks;
    sel.scratch = d_sel_scratch.get();
    sel.scratch_bytes = sel_scratch_b;
    sel.selected_blocks = d_sel_blocks.get();
    sel.selected_counts = d_sel_counts.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_pool_fp8 = d_k_pool.download();
    const auto got_sel_blocks = d_sel_blocks.download();
    const auto got_sel_counts = d_sel_counts.download();

    const int full_blocks = total_ctx / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> pool_f64(static_cast<std::size_t>(full_blocks));
    for (int b = 0; b < full_blocks; ++b) {
        for (int d = 0; d < k_qsa_d; ++d) {
            pool_f64[static_cast<std::size_t>(b)][d] = static_cast<double>(
                fp8_e4m3_to_f32(got_pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d]));
        }
    }

    std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(tokens));
    for (int mi = 0; mi < tokens; ++mi) {
        const int ctx_mi = pos0 + mi + 1;
        const int n_vis_blocks = ctx_mi / k_qsa_r;
        const int k_expect = std::min(n_vis_blocks, top_blocks);
        SEPPIA_TEST_EQ(got_sel_counts[static_cast<std::size_t>(mi)], k_expect);
        const int32_t* const got_row =
            got_sel_blocks.data() + static_cast<std::size_t>(mi) * top_blocks;
        if (mi < 4 || mi == tokens - 1 || mi == tokens / 2) {
            verify_qsa_topk_row(q_idx, pool_f64, mi, n_vis_blocks, got_row, k_expect, false);
        }

        if (ctx_mi <= budget) {
            sparse_keys[static_cast<std::size_t>(mi)].resize(static_cast<std::size_t>(ctx_mi));
            std::iota(sparse_keys[static_cast<std::size_t>(mi)].begin(),
                      sparse_keys[static_cast<std::size_t>(mi)].end(), 0);
        } else {
            for (int i = 0; i < top_blocks; ++i) {
                const int blk = got_row[i];
                SEPPIA_TEST_CHECK(blk >= 0 && blk < n_vis_blocks);
                for (int r = 0; r < k_qsa_r; ++r) {
                    sparse_keys[static_cast<std::size_t>(mi)].push_back(blk * k_qsa_r + r);
                }
            }
            for (int t = n_vis_blocks * k_qsa_r; t < ctx_mi; ++t) {
                sparse_keys[static_cast<std::size_t>(mi)].push_back(t);
            }
        }
    }

    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_pre = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 0.5);
    const auto gate_pre = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 1.0);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_pre(to_bf16(q_pre));
    DeviceArray<uint16_t> d_gate_pre(to_bf16(gate_pre));
    DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(tokens) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), total_ctx, shape);

    attn::GqaPrefill pre{};
    pre.q = d_q_pre.get();
    pre.gate = with_gate ? d_gate_pre.get() : nullptr;
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = tokens;
    pre.pos0 = pos0;
    pre.kv_len = total_ctx;
    pre.selected_blocks = d_sel_blocks.get();
    pre.top_blocks = top_blocks;
    pre.compress_ratio = k_qsa_r;
    pre.budget_tokens = budget;
    pre.out = d_out_pre.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    const auto ref_pre =
        cpu_gqa_ref(q_pre, k_ref, v_ref, with_gate ? &gate_pre : nullptr, k_d, k_hq * k_d, tokens,
                    pos0, k_hq, k_hkv, k_d, &sparse_keys);
    const auto got_pre = bf16_download(d_out_pre);
    const double rel = rel_l2_err(got_pre, ref_pre);
    const double cos = cosine_sim(got_pre, ref_pre);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_sparse_pre_%s ctx=%d pos0=%d T=%d budget=%d gate=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, pos0, tokens, budget,
                with_gate ? 1 : 0, rel, cos);
}


void test_gqa_seal_chunked_and_multiturn(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int c0 = 237;
    constexpr int c1 = 363;
    constexpr int dec_steps = 17;
    constexpr int c2 = 128;
    constexpr int total_ctx = c0 + c1 + dec_steps + c2;

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_turn2 = randn_bf16(rng, static_cast<std::size_t>(c2) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_turn2));
    DeviceArray<uint16_t> d_out_auto(static_cast<std::size_t>(c2) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_ws(static_cast<std::size_t>(c2) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);

    auto pack_chunk = [&](int pos0, int toks) {
        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_k.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d;
        pk.v = d_v.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d;
        pk.tokens = toks;
        pk.pos0 = pos0;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    };

    pack_chunk(0, c0);
    pack_chunk(c0, c1);

    DeviceArray<int64_t> d_pos(1);
    for (int p = c0 + c1; p < c0 + c1 + dec_steps; ++p) {
        d_pos.upload(std::vector<int64_t>{p});
        attn::GqaPackKv dp{};
        dp.format = fmt;
        dp.k = d_k.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
        dp.v = d_v.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
        dp.tokens = 1;
        dp.pos_dev = d_pos.get();
        dp.shape = shape;
        kv_buf.bind(dp);
        attn::gqa_pack_kv(dp, gpu.stream.get());

        attn::GqaSealStep st{};
        st.format = fmt;
        st.pos = d_pos.get();
        st.m = 1;
        st.layers = 1;
        st.k_cache[0] = kv_buf.seal->k_cache.get();
        st.v_cache[0] = kv_buf.seal->v_cache.get();
        st.aux_cache[0] = kv_buf.seal->aux_cache.get();
        st.k_win[0] = kv_buf.seal->k_win.get();
        st.v_win[0] = kv_buf.seal->v_win.get();
        st.shape = shape;
        attn::gqa_seal_step(st, gpu.stream.get());
        gpu.sync();
    }

    const int turn2_pos0 = c0 + c1 + dec_steps;
    pack_chunk(turn2_pos0, c2);

    attn::GqaPrefill pre{};
    pre.q = d_q.get();
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = c2;
    pre.pos0 = turn2_pos0;
    pre.kv_len = total_ctx;
    pre.out = d_out_auto.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, total_ctx, shape);
    SEPPIA_TEST_CHECK(ws_b > 0);
    DeviceArray<uint8_t> d_ws(ws_b);
    pre.scratch = d_ws.get();
    pre.scratch_bytes = ws_b;
    pre.out = d_out_ws.get();
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    const auto got_auto_u16 = d_out_auto.download();
    const auto got_ws_u16 = d_out_ws.download();
    SEPPIA_TEST_CHECK(got_auto_u16 == got_ws_u16);

    const auto ref =
        cpu_gqa_ref(q_turn2, k_all, v_all, nullptr, k_d, k_hq * k_d, c2, turn2_pos0, k_hq, k_hkv,
                    k_d, nullptr);
    const auto got = bf16_download(d_out_ws);
    const double rel = rel_l2_err(got, ref);
    const double cos = cosine_sim(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_multiturn_%s ctx=%d: rel=%.5f cos=%.6f (auto==ws exact)\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, rel, cos);
}

void test_gqa_short_ctx_decode(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                               bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k.get(), d_v.get(), total_ctx, shape);

    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});

    attn::GqaDecode dec{};
    dec.q = d_q.get();
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0;
    dec.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
    dec.max_ctx_tokens = 32768;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    const auto ref =
        cpu_gqa_ref(q_dec, k_all, v_all, nullptr, k_d, k_hq * k_d, m_decode, dec_pos0, k_hq, k_hkv,
                    k_d, nullptr);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2_err(got, ref);
    const double cos = cosine_sim(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_short_dec_%s ctx=%d m=%d pos_dev=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, use_pos_dev ? 1 : 0,
                rel, cos);
}

void test_qsa_save_tail_spec_rollback(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_pos = 10;
    constexpr int k_m = 8;
    constexpr int k_follow = 8;
    constexpr int k_total = k_pos + k_m + k_follow;
    constexpr int k_max_blocks = (k_total + k_qsa_r - 1) / k_qsa_r;
    constexpr std::size_t k_tail_elems = static_cast<std::size_t>(k_qsa_r) * k_qsa_d;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const auto true_k = randn_bf16(rng, static_cast<std::size_t>(k_total) * k_qsa_d, 0.7);
    const auto reject_k = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_d, 1.3);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    DeviceArray<uint16_t> d_true_k(to_bf16(true_k));
    DeviceArray<float> d_norm_w(k_norm_w);

    auto make_app = [&](const uint16_t* k_ptr, int tokens, int64_t pos0, const int64_t* pos_dev,
                        float* tail_ptr, float* snap_ptr, uint8_t* pool_ptr) {
        attn::QsaIndexAppend app{};
        app.k_raw = k_ptr;
        app.k_norm_weight = d_norm_w.get();
        app.norm_eps = k_eps;
        app.rotary_dim = k_rotary;
        app.rope_theta = k_theta;
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_qsa_r;
        app.tokens = tokens;
        app.pos0 = pos0;
        app.pos_dev = pos_dev;
        app.k_raw_tail = tail_ptr;
        app.k_raw_tail_snap = snap_ptr;
        app.k_pool_fp8 = pool_ptr;
        return app;
    };

    for (int accepted : {0, 1, 2}) {
        std::vector<float> spec_k(static_cast<std::size_t>(k_m) * k_qsa_d);
        for (int s = 0; s < k_m; ++s) {
            const float* src =
                s <= accepted ? (true_k.data() + static_cast<std::size_t>(k_pos + s) * k_qsa_d)
                              : (reject_k.data() + static_cast<std::size_t>(s) * k_qsa_d);
            std::memcpy(spec_k.data() + static_cast<std::size_t>(s) * k_qsa_d, src,
                        static_cast<std::size_t>(k_qsa_d) * sizeof(float));
        }
        DeviceArray<uint16_t> d_spec_k(to_bf16(spec_k));
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pos});

        DeviceArray<float> d_tail_ref(std::vector<float>(k_tail_elems, 0.0f));
        DeviceArray<uint8_t> d_pool_ref(
            std::vector<uint8_t>(static_cast<std::size_t>(k_max_blocks) * k_qsa_d, 0));
        DeviceArray<float> d_tail_spec(std::vector<float>(k_tail_elems, 0.0f));
        DeviceArray<float> d_tail_snap(static_cast<std::size_t>(k_m) * k_tail_elems);
        DeviceArray<uint8_t> d_pool_spec(
            std::vector<uint8_t>(static_cast<std::size_t>(k_max_blocks) * k_qsa_d, 0));
        DeviceArray<float> d_tail_broken(std::vector<float>(k_tail_elems, 0.0f));
        DeviceArray<uint8_t> d_pool_broken(
            std::vector<uint8_t>(static_cast<std::size_t>(k_max_blocks) * k_qsa_d, 0));

        attn::qsa_index_append(make_app(d_true_k.get(), k_pos, 0, nullptr, d_tail_ref.get(),
                                        nullptr, d_pool_ref.get()),
                               gpu.stream.get());
        attn::qsa_index_append(make_app(d_true_k.get(), k_pos, 0, nullptr, d_tail_spec.get(),
                                        nullptr, d_pool_spec.get()),
                               gpu.stream.get());
        attn::qsa_index_append(make_app(d_true_k.get(), k_pos, 0, nullptr, d_tail_broken.get(),
                                        nullptr, d_pool_broken.get()),
                               gpu.stream.get());

        attn::qsa_index_append(make_app(d_spec_k.get(), k_m, 0, d_pos.get(), d_tail_spec.get(),
                                        d_tail_snap.get(), d_pool_spec.get()),
                               gpu.stream.get());
        SEPPIA_TEST_CHECK(cudaMemcpyAsync(
                              d_tail_spec.get(),
                              d_tail_snap.get() + static_cast<std::size_t>(accepted) * k_tail_elems,
                              k_tail_elems * sizeof(float), cudaMemcpyDeviceToDevice,
                              gpu.stream.get()) == cudaSuccess);

        attn::qsa_index_append(make_app(d_spec_k.get(), k_m, 0, d_pos.get(), d_tail_broken.get(),
                                        nullptr, d_pool_broken.get()),
                               gpu.stream.get());

        const int next_pos = k_pos + accepted + 1;
        const int end_pos = next_pos + k_follow;
        for (int p = k_pos; p < end_pos; ++p) {
            attn::qsa_index_append(
                make_app(d_true_k.get() + static_cast<std::size_t>(p) * k_qsa_d, 1, p, nullptr,
                         d_tail_ref.get(), nullptr, d_pool_ref.get()),
                gpu.stream.get());
        }
        for (int p = next_pos; p < end_pos; ++p) {
            attn::qsa_index_append(
                make_app(d_true_k.get() + static_cast<std::size_t>(p) * k_qsa_d, 1, p, nullptr,
                         d_tail_spec.get(), nullptr, d_pool_spec.get()),
                gpu.stream.get());
            attn::qsa_index_append(
                make_app(d_true_k.get() + static_cast<std::size_t>(p) * k_qsa_d, 1, p, nullptr,
                         d_tail_broken.get(), nullptr, d_pool_broken.get()),
                gpu.stream.get());
        }
        gpu.sync();

        const int finalized_blocks = end_pos / k_qsa_r;
        const std::size_t check_bytes = static_cast<std::size_t>(finalized_blocks) * k_qsa_d;
        const auto pool_ref = d_pool_ref.download();
        const auto pool_spec = d_pool_spec.download();
        const auto pool_broken = d_pool_broken.download();
        SEPPIA_TEST_CHECK(std::memcmp(pool_ref.data(), pool_spec.data(), check_bytes) == 0);
        if (accepted == 0) {
            SEPPIA_TEST_CHECK(std::memcmp(pool_ref.data(), pool_broken.data(), check_bytes) != 0);
        }

        const int active_slots = end_pos % k_qsa_r;
        if (active_slots > 0) {
            const auto tail_ref = d_tail_ref.download();
            const auto tail_spec = d_tail_spec.download();
            const std::size_t tail_bytes =
                static_cast<std::size_t>(active_slots) * k_qsa_d * sizeof(float);
            SEPPIA_TEST_CHECK(std::memcmp(tail_ref.data(), tail_spec.data(), tail_bytes) == 0);
        }
        std::printf("  qsa_save_tail_rollback pos=%d m=%d accepted=%d blocks=%d: bit-exact\n",
                    k_pos, k_m, accepted, finalized_blocks);
    }
}

enum class SparsePattern : uint8_t {
    high_overlap,
    partial_disjoint,
    dup_unsorted_invalid,
};

void shuffle_i32(Rng& rng, std::vector<int32_t>& v) {
    for (std::size_t i = v.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(rng.next() % i);
        std::swap(v[i - 1], v[j]);
    }
}

void test_gqa_sparse_union_case(const GpuContext& gpu, kv::Format fmt, int kv_len, int m_decode,
                                int budget, SparsePattern pattern, bool with_gate, bool use_pos_dev,
                                uint64_t seed, int compress_ratio = k_qsa_r) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const int top_blocks = budget / compress_ratio;
    const int dec_pos0 = kv_len - m_decode;

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 0.5);
    const int gate_hs = 2 * k_d;
    const int gate_rs = k_hq * gate_hs;
    std::vector<float> gate_buf;
    if (with_gate) {
        gate_buf = randn_bf16(rng, static_cast<std::size_t>(m_decode) * gate_rs, 1.0);
    }

    const int n_pool_lo = (dec_pos0 + 1) / compress_ratio;
    std::vector<int32_t> pool_perm(static_cast<std::size_t>(std::max(n_pool_lo, 0)));
    std::iota(pool_perm.begin(), pool_perm.end(), 0);
    shuffle_i32(rng, pool_perm);

    std::vector<int32_t> sel_raw(static_cast<std::size_t>(m_decode) * top_blocks, -1);
    std::vector<int32_t> sel_dedup(static_cast<std::size_t>(m_decode) * top_blocks, -1);
    std::vector<std::vector<int>> ref_keys(static_cast<std::size_t>(m_decode));

    const int shared_n = (pattern == SparsePattern::high_overlap)
                             ? std::min(top_blocks * 85 / 100, std::max(0, n_pool_lo))
                             : std::min(top_blocks * 25 / 100, std::max(0, n_pool_lo));

    for (int mi = 0; mi < m_decode; ++mi) {
        const int ctx_mi = dec_pos0 + mi + 1;
        const int n_pool_mi = ctx_mi / compress_ratio;
        int32_t* const raw_row = sel_raw.data() + static_cast<std::size_t>(mi) * top_blocks;
        int32_t* const dedup_row = sel_dedup.data() + static_cast<std::size_t>(mi) * top_blocks;

        std::vector<int32_t> row_blks;
        row_blks.reserve(static_cast<std::size_t>(top_blocks));
        if (n_pool_mi > 0) {
            std::vector<uint8_t> used(static_cast<std::size_t>(n_pool_mi), 0);
            std::vector<int32_t> avail;
            avail.reserve(static_cast<std::size_t>(n_pool_mi));
            for (int i = 0; i < shared_n && i < n_pool_mi; ++i) {
                const int32_t b = pool_perm[static_cast<std::size_t>(i)];
                row_blks.push_back(b);
                used[static_cast<std::size_t>(b)] = 1;
            }
            if ((mi & 1) == 1 && n_pool_mi > n_pool_lo) {
                const int32_t latest = n_pool_mi - 1;
                if (!used[static_cast<std::size_t>(latest)] &&
                    static_cast<int>(row_blks.size()) < top_blocks) {
                    row_blks.push_back(latest);
                    used[static_cast<std::size_t>(latest)] = 1;
                }
            }
            for (int b = 0; b < n_pool_mi; ++b) {
                if (!used[static_cast<std::size_t>(b)]) avail.push_back(b);
            }
            shuffle_i32(rng, avail);
            for (int32_t b : avail) {
                if (static_cast<int>(row_blks.size()) >= top_blocks) break;
                row_blks.push_back(b);
            }
        }
        shuffle_i32(rng, row_blks);

        if (pattern == SparsePattern::dup_unsorted_invalid && !row_blks.empty()) {
            const int n_keep = std::max(1, static_cast<int>(row_blks.size()) - 12);
            row_blks.resize(static_cast<std::size_t>(n_keep));
            for (int d = 0; d < 6 && static_cast<int>(row_blks.size()) < top_blocks; ++d) {
                row_blks.push_back(row_blks[static_cast<std::size_t>(d % n_keep)]);
            }
            for (int d = 0; d < 3 && static_cast<int>(row_blks.size()) < top_blocks; ++d) {
                row_blks.push_back(-1);
            }
            for (int d = 0; d < 3 && static_cast<int>(row_blks.size()) < top_blocks; ++d) {
                row_blks.push_back(n_pool_mi + d);
            }
            shuffle_i32(rng, row_blks);
        }

        for (std::size_t j = 0; j < row_blks.size(); ++j) raw_row[j] = row_blks[j];

        std::vector<int32_t> valid_unique;
        for (int j = 0; j < top_blocks; ++j) {
            if (raw_row[j] >= 0 && raw_row[j] < n_pool_mi) valid_unique.push_back(raw_row[j]);
        }
        std::sort(valid_unique.begin(), valid_unique.end());
        valid_unique.erase(std::unique(valid_unique.begin(), valid_unique.end()),
                           valid_unique.end());
        for (std::size_t j = 0; j < valid_unique.size(); ++j) dedup_row[j] = valid_unique[j];

        if (ctx_mi <= budget) {
            ref_keys[static_cast<std::size_t>(mi)].resize(static_cast<std::size_t>(ctx_mi));
            std::iota(ref_keys[static_cast<std::size_t>(mi)].begin(),
                      ref_keys[static_cast<std::size_t>(mi)].end(), 0);
        } else {
            for (int32_t blk : valid_unique) {
                for (int r = 0; r < compress_ratio; ++r) {
                    ref_keys[static_cast<std::size_t>(mi)].push_back(blk * compress_ratio + r);
                }
            }
            for (int t = n_pool_mi * compress_ratio; t < ctx_mi; ++t) {
                ref_keys[static_cast<std::size_t>(mi)].push_back(t);
            }
        }
    }

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    DeviceArray<uint16_t> d_gate(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{});
    DeviceArray<int32_t> d_sel_raw(sel_raw);
    DeviceArray<int32_t> d_sel_dedup(sel_dedup);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});

    PackedKv kv_buf(fmt, kv_len, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), kv_len, shape);

    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    const std::size_t union_ws_b = attn::gqa_sparse_union_scratch_bytes(m_decode, top_blocks);
    SEPPIA_TEST_CHECK(union_ws_b > 0 && (union_ws_b % 256) == 0);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint8_t> d_union_ws(union_ws_b);
    DeviceArray<uint16_t> d_out_union(static_cast<std::size_t>(m_decode) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_scalar(static_cast<std::size_t>(m_decode) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_m1(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    auto make_dec = [&](uint16_t* out_ptr, const int32_t* sel_ptr, void* union_ptr,
                        std::size_t union_b) {
        attn::GqaDecode dec{};
        dec.q = d_q.get();
        dec.gate = with_gate ? (d_gate.get() + k_d) : nullptr;
        dec.gate_head_stride = with_gate ? gate_hs : 0;
        dec.gate_row_stride = with_gate ? gate_rs : 0;
        dec.m = m_decode;
        dec.format = fmt;
        kv_buf.bind(dec);
        dec.pos0 = use_pos_dev ? 0 : dec_pos0;
        dec.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
        dec.max_ctx_tokens = kv_len;
        dec.selected_blocks = sel_ptr;
        dec.top_blocks = top_blocks;
        dec.compress_ratio = compress_ratio;
        dec.budget_tokens = budget;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = dec_ws_b;
        dec.out = out_ptr;
        dec.shape = shape;
        dec.sparse_union_scratch = union_ptr;
        dec.sparse_union_scratch_bytes = union_b;
        return dec;
    };

    attn::gqa_decode(make_dec(d_out_union.get(), d_sel_raw.get(), d_union_ws.get(), union_ws_b),
                     gpu.stream.get());
    attn::gqa_decode(make_dec(d_out_scalar.get(), d_sel_dedup.get(), nullptr, 0), gpu.stream.get());

    const bool check_m1 = !kv::is_sealed(fmt) ||
                          (kv::seal_boundary(dec_pos0 + 1) == kv::seal_boundary(kv_len));
    if (check_m1) {
        for (int mi = 0; mi < m_decode; ++mi) {
            attn::GqaDecode d1{};
            d1.q = d_q.get() + static_cast<std::size_t>(mi) * k_hq * k_d;
            d1.gate = with_gate ? (d_gate.get() + static_cast<std::size_t>(mi) * gate_rs + k_d)
                                : nullptr;
            d1.gate_head_stride = with_gate ? gate_hs : 0;
            d1.gate_row_stride = with_gate ? gate_rs : 0;
            d1.m = 1;
            d1.format = fmt;
            kv_buf.bind(d1);
            d1.pos0 = dec_pos0 + mi;
            d1.max_ctx_tokens = kv_len;
            d1.selected_blocks = d_sel_dedup.get() + static_cast<std::size_t>(mi) * top_blocks;
            d1.top_blocks = top_blocks;
            d1.compress_ratio = compress_ratio;
            d1.budget_tokens = budget;
            d1.scratch = d_dec_ws.get();
            d1.scratch_bytes = dec_ws_b;
            d1.out = d_out_m1.get() + static_cast<std::size_t>(mi) * k_hq * k_d;
            d1.shape = shape;
            attn::gqa_decode(d1, gpu.stream.get());
        }
    }
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    std::vector<float> gate_slice;
    if (with_gate) {
        gate_slice.assign(gate_buf.begin() + k_d, gate_buf.end());
    }
    const auto ref =
        cpu_gqa_ref(q_dec, k_ref, v_ref, with_gate ? &gate_slice : nullptr, gate_hs, gate_rs,
                    m_decode, dec_pos0, k_hq, k_hkv, k_d, &ref_keys);

    const auto got_union = bf16_download(d_out_union);
    const auto got_scalar = bf16_download(d_out_scalar);
    const double rel = rel_l2_err(got_union, ref);
    const double cos = cosine_sim(got_union, ref);
    const double diff_scalar = max_abs_diff_f32(got_union, got_scalar);

    double diff_m1 = 0.0;
    if (check_m1) {
        const auto got_m1 = bf16_download(d_out_m1);
        diff_m1 = max_abs_diff_f32(got_union, got_m1);
    }

    std::printf(
        "  gqa_sparse_union_%s ctx=%d m=%d pat=%d: rel=%.5f cos=%.6f max_diff_sc=%.5f "
        "max_diff_m1=%.5f\n",
        std::string(kv::name_of(fmt)).c_str(), kv_len, m_decode, static_cast<int>(pattern), rel,
        cos, diff_scalar, diff_m1);
    check_gqa_accuracy(fmt, rel, cos);
    SEPPIA_TEST_CHECK(diff_scalar < 2e-3);
    if (check_m1) SEPPIA_TEST_CHECK(diff_m1 < 2e-3);
}

void test_gqa_sparse_union_parity(const GpuContext& gpu) {
    SEPPIA_TEST_EQ(attn::gqa_sparse_union_scratch_bytes(1, 512), std::size_t{0});
    SEPPIA_TEST_EQ(attn::gqa_sparse_union_scratch_bytes(8, 0), std::size_t{0});
    SEPPIA_TEST_CHECK(attn::gqa_sparse_union_scratch_bytes(8, 512) >= std::size_t{20480});

    constexpr int k_budget = 2048;
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 2056, 2, k_budget,
                               SparsePattern::high_overlap, true, true, 501);
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 4096, 4, k_budget,
                               SparsePattern::partial_disjoint, true, true, 502);
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 4102, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 503);
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 16384, 8, k_budget,
                               SparsePattern::dup_unsorted_invalid, true, false, 504);
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 2051, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 505);
    test_gqa_sparse_union_case(gpu, kv::Format::bf16, 512, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 506);

    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 2056, 4, k_budget,
                               SparsePattern::partial_disjoint, true, true, 511);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 4096, 8, k_budget,
                               SparsePattern::high_overlap, false, true, 512);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 16384, 8, k_budget,
                               SparsePattern::dup_unsorted_invalid, true, true, 513);

    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 2056, 2, k_budget,
                               SparsePattern::high_overlap, true, true, 541);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 4096, 4, k_budget,
                               SparsePattern::partial_disjoint, true, true, 542);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 4102, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 543);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 16384, 8, k_budget,
                               SparsePattern::dup_unsorted_invalid, true, true, 544);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 2051, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 545);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 512, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 546);
    test_gqa_sparse_union_case(gpu, kv::Format::seal4, 4096, 8, 1024,
                               SparsePattern::dup_unsorted_invalid, true, true, 547, 2);

    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 2056, 2, k_budget,
                               SparsePattern::high_overlap, true, true, 521);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 4096, 4, k_budget,
                               SparsePattern::partial_disjoint, true, true, 522);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 4096, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 523);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 4102, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 524);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 16384, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 525);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 16384, 8, k_budget,
                               SparsePattern::dup_unsorted_invalid, true, false, 526);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 2051, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 527);
    test_gqa_sparse_union_case(gpu, kv::Format::seal42, 512, 8, k_budget,
                               SparsePattern::high_overlap, true, true, 528);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 58003, 8, k_budget,
                               SparsePattern::dup_unsorted_invalid, true, true, 529, k_qsa_r);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 65540, 8, 512,
                               SparsePattern::dup_unsorted_invalid, true, true, 530, 1);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 100000, 8, 512,
                               SparsePattern::dup_unsorted_invalid, true, true, 531, 1);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 131072, 8, 512,
                               SparsePattern::dup_unsorted_invalid, true, true, 532, 1);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 131080, 8, 512,
                               SparsePattern::dup_unsorted_invalid, true, true, 533, 1);
    test_gqa_sparse_union_case(gpu, kv::Format::fp8, 131073, 8, 1024,
                               SparsePattern::dup_unsorted_invalid, true, true, 534, 2);
}

void test_gqa_sparse_union_graph_long_ctx(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_max_kv = 131080;
    constexpr int k_m = 8;
    constexpr int k_budget = 512;
    constexpr int k_r = 1;
    constexpr int k_top_blocks = k_budget / k_r;

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_max_kv) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_max_kv) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    PackedKv kv_buf(kv::Format::fp8, k_max_kv, k_hkv, k_d);
    kv_buf.pack_all(gpu, kv::Format::fp8, d_k_in.get(), d_v_in.get(), k_max_kv, shape);

    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_m, shape);
    const std::size_t union_ws_b = attn::gqa_sparse_union_scratch_bytes(k_m, k_top_blocks);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint8_t> d_union_ws(union_ws_b);
    DeviceArray<int32_t> d_sel_raw(static_cast<std::size_t>(k_m) * k_top_blocks);
    DeviceArray<int32_t> d_sel_dedup(static_cast<std::size_t>(k_m) * k_top_blocks);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_max_kv - k_m});
    DeviceArray<uint16_t> d_out_graph(static_cast<std::size_t>(k_m) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_scalar(static_cast<std::size_t>(k_m) * k_hq * k_d);

    attn::GqaDecode dec_g{};
    dec_g.q = d_q.get();
    dec_g.m = k_m;
    dec_g.format = kv::Format::fp8;
    kv_buf.bind(dec_g);
    dec_g.pos_dev = d_pos.get();
    dec_g.max_ctx_tokens = k_max_kv;
    dec_g.selected_blocks = d_sel_raw.get();
    dec_g.top_blocks = k_top_blocks;
    dec_g.compress_ratio = k_r;
    dec_g.budget_tokens = k_budget;
    dec_g.scratch = d_dec_ws.get();
    dec_g.scratch_bytes = dec_ws_b;
    dec_g.out = d_out_graph.get();
    dec_g.shape = shape;
    dec_g.sparse_union_scratch = d_union_ws.get();
    dec_g.sparse_union_scratch_bytes = union_ws_b;

    attn::gqa_decode(dec_g, gpu.stream.get());
    gpu.sync();

    cuda::Graph graph;
    graph.capture(gpu.stream.get(), [&] { attn::gqa_decode(dec_g, gpu.stream.get()); });
    graph.instantiate(gpu.stream.get());

    const std::array<int, 6> replay_ctxs = {500, 4096, 65536, 100000, 131072, 131080};
    for (int ctx : replay_ctxs) {
        const int64_t p0 = ctx - k_m;
        std::vector<int32_t> sel_raw(static_cast<std::size_t>(k_m) * k_top_blocks, -1);
        std::vector<int32_t> sel_dedup(static_cast<std::size_t>(k_m) * k_top_blocks, -1);
        for (int mi = 0; mi < k_m; ++mi) {
            const int n_pool = static_cast<int>(p0 + mi + 1);
            std::vector<int32_t> uniq;
            uniq.reserve(k_top_blocks);
            const int n_pick = std::min(n_pool, k_top_blocks - 4);
            for (int j = 0; j < n_pick; ++j) {
                const int32_t blk =
                    static_cast<int32_t>((static_cast<uint64_t>(j) * 2654435761ULL +
                                          static_cast<uint64_t>(mi) * 97ULL) %
                                         static_cast<uint64_t>(n_pool));
                uniq.push_back(blk);
            }
            if (n_pool > 0) uniq.push_back(n_pool - 1);
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            std::vector<int32_t> row = uniq;
            if (!uniq.empty() && static_cast<int>(row.size()) < k_top_blocks) {
                row.push_back(uniq.front());
            }
            if (static_cast<int>(row.size()) < k_top_blocks) row.push_back(-1);
            if (static_cast<int>(row.size()) < k_top_blocks) row.push_back(n_pool + 5);
            shuffle_i32(rng, row);
            for (std::size_t j = 0; j < row.size(); ++j) {
                sel_raw[static_cast<std::size_t>(mi) * k_top_blocks + j] = row[j];
            }
            for (std::size_t j = 0; j < uniq.size(); ++j) {
                sel_dedup[static_cast<std::size_t>(mi) * k_top_blocks + j] = uniq[j];
            }
        }
        d_pos.upload(std::vector<int64_t>{p0});
        d_sel_raw.upload(sel_raw);
        d_sel_dedup.upload(sel_dedup);

        graph.launch(gpu.stream.get());

        attn::GqaDecode dec_s = dec_g;
        dec_s.selected_blocks = d_sel_dedup.get();
        dec_s.out = d_out_scalar.get();
        dec_s.sparse_union_scratch = nullptr;
        dec_s.sparse_union_scratch_bytes = 0;
        attn::gqa_decode(dec_s, gpu.stream.get());
        gpu.sync();

        const auto got_g = bf16_download(d_out_graph);
        const auto got_s = bf16_download(d_out_scalar);
        const double diff = max_abs_diff_f32(got_g, got_s);
        SEPPIA_TEST_CHECK(diff < 2e-3);
    }
    std::printf("  gqa_sparse_union_graph_long_ctx slots=500..131080 m=%d: exact parity\n", k_m);
}

void test_gqa_sparse_union_1m_long_ctx(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_max_kv = 1048576;
    constexpr int k_m = 8;
    constexpr int k_r = k_qsa_r;
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_r;
    constexpr int k_max_blocks = k_max_kv / k_r;
    static_assert(k_max_blocks == 262144);
    constexpr int k_period = 4093;

    const auto k_chunk = randn_bf16(rng, static_cast<std::size_t>(k_period) * k_hkv * k_d, 0.5);
    const auto v_chunk = randn_bf16(rng, static_cast<std::size_t>(k_period) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_hq * k_d, 0.5);

    std::vector<float> k_ref = k_chunk;
    std::vector<float> v_ref = v_chunk;
    quantize_fp8_ref(kv::Format::fp8, k_ref, v_ref);

    DeviceArray<uint16_t> d_k_chunk(to_bf16(k_chunk));
    DeviceArray<uint16_t> d_v_chunk(to_bf16(v_chunk));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    PackedKv kv_buf(kv::Format::fp8, k_max_kv, k_hkv, k_d);
    for (int off = 0; off < k_max_kv; off += k_period) {
        const int n = std::min(k_period, k_max_kv - off);
        attn::GqaPackKv pk{};
        pk.format = kv::Format::fp8;
        pk.k = d_k_chunk.get();
        pk.v = d_v_chunk.get();
        pk.tokens = n;
        pk.pos0 = off;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    }
    gpu.sync();

    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_m, shape);
    const std::size_t dec_m1_ws_b = attn::gqa_decode_scratch_bytes(1, shape);
    const std::size_t union_ws_b = attn::gqa_sparse_union_scratch_bytes(k_m, k_top_blocks);
    const std::size_t union_cap =
        static_cast<std::size_t>(k_m) * static_cast<std::size_t>(k_top_blocks) +
        static_cast<std::size_t>(k_m);
    const std::size_t union_blocks_b = (union_cap * sizeof(int32_t) + 255u) & ~std::size_t{255};
    const std::size_t union_masks_b = (union_cap * sizeof(uint8_t) + 255u) & ~std::size_t{255};

    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint8_t> d_dec_m1_ws(dec_m1_ws_b);
    DeviceArray<uint8_t> d_union_ws(union_ws_b);
    DeviceArray<int32_t> d_sel_raw(static_cast<std::size_t>(k_m) * k_top_blocks);
    DeviceArray<int32_t> d_sel_dedup(static_cast<std::size_t>(k_m) * k_top_blocks);
    DeviceArray<int32_t> d_sel_m1(static_cast<std::size_t>(k_top_blocks));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_max_kv - k_m});
    DeviceArray<int64_t> d_pos_m1(std::vector<int64_t>{k_max_kv - 1});
    DeviceArray<uint16_t> d_out_graph(static_cast<std::size_t>(k_m) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_eager(static_cast<std::size_t>(k_m) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_scalar(static_cast<std::size_t>(k_m) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_m1_graph(static_cast<std::size_t>(k_hq) * k_d);
    DeviceArray<uint16_t> d_out_m1_eager(static_cast<std::size_t>(k_hq) * k_d);

    attn::GqaDecode dec_g{};
    dec_g.q = d_q.get();
    dec_g.m = k_m;
    dec_g.format = kv::Format::fp8;
    kv_buf.bind(dec_g);
    dec_g.pos_dev = d_pos.get();
    dec_g.max_ctx_tokens = k_max_kv;
    dec_g.selected_blocks = d_sel_raw.get();
    dec_g.top_blocks = k_top_blocks;
    dec_g.compress_ratio = k_r;
    dec_g.budget_tokens = k_budget;
    dec_g.scratch = d_dec_ws.get();
    dec_g.scratch_bytes = dec_ws_b;
    dec_g.out = d_out_graph.get();
    dec_g.shape = shape;
    dec_g.sparse_union_scratch = d_union_ws.get();
    dec_g.sparse_union_scratch_bytes = union_ws_b;

    attn::GqaDecode dec_m1_g{};
    dec_m1_g.q = d_q.get() + static_cast<std::size_t>(k_m - 1) * k_hq * k_d;
    dec_m1_g.m = 1;
    dec_m1_g.format = kv::Format::fp8;
    kv_buf.bind(dec_m1_g);
    dec_m1_g.pos_dev = d_pos_m1.get();
    dec_m1_g.max_ctx_tokens = k_max_kv;
    dec_m1_g.selected_blocks = d_sel_m1.get();
    dec_m1_g.top_blocks = k_top_blocks;
    dec_m1_g.compress_ratio = k_r;
    dec_m1_g.budget_tokens = k_budget;
    dec_m1_g.scratch = d_dec_m1_ws.get();
    dec_m1_g.scratch_bytes = dec_m1_ws_b;
    dec_m1_g.out = d_out_m1_graph.get();
    dec_m1_g.shape = shape;

    attn::gqa_decode(dec_g, gpu.stream.get());
    attn::gqa_decode(dec_m1_g, gpu.stream.get());
    gpu.sync();

    cuda::Graph graph_m8;
    graph_m8.capture(gpu.stream.get(), [&] { attn::gqa_decode(dec_g, gpu.stream.get()); });
    graph_m8.instantiate(gpu.stream.get());

    cuda::Graph graph_m1;
    graph_m1.capture(gpu.stream.get(), [&] { attn::gqa_decode(dec_m1_g, gpu.stream.get()); });
    graph_m1.instantiate(gpu.stream.get());

    auto verify_union_ws = [&](bool expect_dense, const std::vector<int32_t>& exp_blocks,
                               const std::vector<uint8_t>& exp_masks) {
        const auto raw = d_union_ws.download();
        int32_t got_cnt = 0;
        std::memcpy(&got_cnt, raw.data() + union_blocks_b + union_masks_b, sizeof(int32_t));
        if (expect_dense) {
            SEPPIA_TEST_EQ(got_cnt, -1);
            return;
        }
        SEPPIA_TEST_EQ(got_cnt, static_cast<int32_t>(exp_blocks.size()));
        std::vector<int32_t> got_blocks(exp_blocks.size(), -1);
        std::vector<uint8_t> got_masks(exp_masks.size(), 0u);
        if (!exp_blocks.empty()) {
            std::memcpy(got_blocks.data(), raw.data(), exp_blocks.size() * sizeof(int32_t));
            std::memcpy(got_masks.data(), raw.data() + union_blocks_b,
                        exp_masks.size() * sizeof(uint8_t));
        }
        for (std::size_t u = 0; u < got_blocks.size(); ++u) {
            if (u > 0) SEPPIA_TEST_CHECK(got_blocks[u] > got_blocks[u - 1]);
            SEPPIA_TEST_EQ(got_blocks[u], exp_blocks[u]);
            SEPPIA_TEST_EQ(got_masks[u], exp_masks[u]);
        }
    };

    const std::array<int64_t, 9> replay_p0s = {0,      2040,   2043,   4088,   65528,
                                               524280, 524281, 565528, 1048568};
    for (int64_t p0 : replay_p0s) {
        struct BlkMask {
            int32_t blk;
            uint8_t mask;
        };
        std::vector<int32_t> sel_raw(static_cast<std::size_t>(k_m) * k_top_blocks, -1);
        std::vector<int32_t> sel_dedup(static_cast<std::size_t>(k_m) * k_top_blocks, -1);
        std::vector<std::vector<int>> mapped_keys(static_cast<std::size_t>(k_m));
        std::vector<BlkMask> blk_entries;

        for (int mi = 0; mi < k_m; ++mi) {
            const int ctx_mi = static_cast<int>(p0 + mi + 1);
            const int n_pool = ctx_mi / k_r;
            std::vector<int32_t> uniq;
            uniq.reserve(k_top_blocks);
            if (n_pool > 0) {
                uniq.push_back(0);
                uniq.push_back(n_pool - 1);
                const int n_shared = std::min(n_pool, (k_top_blocks * 3) / 4);
                for (int j = 0; j < n_shared; ++j) {
                    const int32_t blk = static_cast<int32_t>(
                        (static_cast<uint64_t>(j) * 2654435761ULL + 17ULL) %
                        static_cast<uint64_t>(n_pool));
                    uniq.push_back(blk);
                }
                const int n_priv = std::min(n_pool, k_top_blocks - 8 - n_shared);
                for (int j = 0; j < n_priv; ++j) {
                    const int32_t blk = static_cast<int32_t>(
                        (static_cast<uint64_t>(j) * 2246822519ULL +
                         static_cast<uint64_t>(mi + 1) * 1315423911ULL) %
                        static_cast<uint64_t>(n_pool));
                    uniq.push_back(blk);
                }
            }
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

            std::vector<int32_t> row = uniq;
            if (!uniq.empty() && static_cast<int>(row.size()) < k_top_blocks) {
                row.push_back(uniq.front());
            }
            if (!uniq.empty() && static_cast<int>(row.size()) < k_top_blocks) {
                row.push_back(uniq.back());
            }
            if (static_cast<int>(row.size()) < k_top_blocks) row.push_back(-1);
            if (static_cast<int>(row.size()) < k_top_blocks) row.push_back(n_pool + 5);
            shuffle_i32(rng, row);

            for (std::size_t j = 0; j < row.size(); ++j) {
                sel_raw[static_cast<std::size_t>(mi) * k_top_blocks + j] = row[j];
            }
            for (std::size_t j = 0; j < uniq.size(); ++j) {
                sel_dedup[static_cast<std::size_t>(mi) * k_top_blocks + j] = uniq[j];
            }

            const uint8_t qbit = static_cast<uint8_t>(1u << mi);
            auto& keys_mi = mapped_keys[static_cast<std::size_t>(mi)];
            if (ctx_mi <= k_budget) {
                keys_mi.reserve(static_cast<std::size_t>(ctx_mi));
                for (int kt = 0; kt < ctx_mi; ++kt) {
                    keys_mi.push_back(kt % k_period);
                }
                const int lim = std::min(n_pool, k_top_blocks);
                for (int b = 0; b < lim; ++b) {
                    blk_entries.push_back(BlkMask{b, qbit});
                }
            } else {
                keys_mi.reserve(uniq.size() * k_r + k_r);
                for (int32_t blk : uniq) {
                    blk_entries.push_back(BlkMask{blk, qbit});
                    for (int r = 0; r < k_r; ++r) {
                        keys_mi.push_back((blk * k_r + r) % k_period);
                    }
                }
                for (int kt = n_pool * k_r; kt < ctx_mi; ++kt) {
                    keys_mi.push_back(kt % k_period);
                }
            }
            if ((ctx_mi % k_r) != 0) {
                blk_entries.push_back(BlkMask{n_pool, qbit});
            }
        }

        std::sort(blk_entries.begin(), blk_entries.end(),
                  [](const BlkMask& a, const BlkMask& b) { return a.blk < b.blk; });
        std::vector<int32_t> exp_blocks;
        std::vector<uint8_t> exp_masks;
        for (const BlkMask& e : blk_entries) {
            if (exp_blocks.empty() || exp_blocks.back() != e.blk) {
                exp_blocks.push_back(e.blk);
                exp_masks.push_back(e.mask);
            } else {
                exp_masks.back() = static_cast<uint8_t>(exp_masks.back() | e.mask);
            }
        }

        const int64_t p0_m1 = p0 + (k_m - 1);
        std::vector<int32_t> sel_m1(
            sel_dedup.begin() + static_cast<std::ptrdiff_t>(k_m - 1) * k_top_blocks,
            sel_dedup.begin() + static_cast<std::ptrdiff_t>(k_m) * k_top_blocks);

        d_pos.upload(std::vector<int64_t>{p0});
        d_sel_raw.upload(sel_raw);
        d_sel_dedup.upload(sel_dedup);
        d_pos_m1.upload(std::vector<int64_t>{p0_m1});
        d_sel_m1.upload(sel_m1);

        d_union_ws.zero(gpu.stream.get());
        graph_m8.launch(gpu.stream.get());
        graph_m1.launch(gpu.stream.get());
        gpu.sync();
        const bool expect_dense = (p0 + k_m <= k_budget);
        verify_union_ws(expect_dense, exp_blocks, exp_masks);

        d_union_ws.zero(gpu.stream.get());
        attn::GqaDecode dec_e = dec_g;
        dec_e.out = d_out_eager.get();
        attn::gqa_decode(dec_e, gpu.stream.get());

        attn::GqaDecode dec_s = dec_g;
        dec_s.selected_blocks = d_sel_dedup.get();
        dec_s.out = d_out_scalar.get();
        dec_s.sparse_union_scratch = nullptr;
        dec_s.sparse_union_scratch_bytes = 0;
        attn::gqa_decode(dec_s, gpu.stream.get());

        attn::GqaDecode dec_m1_e = dec_m1_g;
        dec_m1_e.pos0 = p0_m1;
        dec_m1_e.pos_dev = nullptr;
        dec_m1_e.out = d_out_m1_eager.get();
        attn::gqa_decode(dec_m1_e, gpu.stream.get());
        gpu.sync();
        verify_union_ws(expect_dense, exp_blocks, exp_masks);

        const auto ref = cpu_gqa_ref(q_dec, k_ref, v_ref, nullptr, 0, 0, k_m, static_cast<int>(p0),
                                     k_hq, k_hkv, k_d, &mapped_keys);
        const auto got_g = bf16_download(d_out_graph);
        const auto got_e = bf16_download(d_out_eager);
        const auto got_s = bf16_download(d_out_scalar);
        const auto got_m1_g = bf16_download(d_out_m1_graph);
        const auto got_m1_e = bf16_download(d_out_m1_eager);

        check_gqa_accuracy(kv::Format::fp8, rel_l2_err(got_g, ref), cosine_sim(got_g, ref));
        check_gqa_accuracy(kv::Format::fp8, rel_l2_err(got_s, ref), cosine_sim(got_s, ref));
        SEPPIA_TEST_CHECK(max_abs_diff_f32(got_g, got_e) == 0.0);
        const double max_diff_gs = (p0 == 0) ? 1.6e-2 : 2e-3;
        SEPPIA_TEST_CHECK(max_abs_diff_f32(got_g, got_s) < max_diff_gs);
        SEPPIA_TEST_CHECK(rel_l2_err(got_g, got_s) < 5e-3);
        SEPPIA_TEST_CHECK(cosine_sim(got_g, got_s) > 0.99998);

        const std::vector<float> got_g_last(
            got_g.begin() + static_cast<std::ptrdiff_t>(k_m - 1) * k_hq * k_d, got_g.end());
        SEPPIA_TEST_CHECK(max_abs_diff_f32(got_g_last, got_m1_g) < max_diff_gs);
        SEPPIA_TEST_CHECK(max_abs_diff_f32(got_m1_g, got_m1_e) < 2e-3);
    }
    std::printf(
        "  gqa_sparse_union_1m_long_ctx blocks=0..%d tokens=8..%d m=%d: ascending union + oracle "
        "parity\n",
        k_max_blocks, k_max_kv, k_m);
}

void test_gqa_prefill_seal42_long_ctx(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_kv_len = 20480;
    constexpr int k_tokens = 32;
    constexpr int k_pos0 = k_kv_len - k_tokens;
    constexpr int k_top_blocks = 16;
    constexpr int k_budget = k_top_blocks * k_qsa_r;

    const std::size_t min_20k_kv_bytes =
        std::size_t{2} * k_kv_len * k_hkv * k_d * sizeof(uint16_t);
    const std::size_t ws_20k =
        attn::gqa_prefill_scratch_bytes(kv::Format::seal42, k_kv_len, shape, k_tokens);
    const std::size_t ws_256k =
        attn::gqa_prefill_scratch_bytes(kv::Format::seal42, 262144, shape, 2048);
    const std::size_t ws_512k =
        attn::gqa_prefill_scratch_bytes(kv::Format::seal42, 524288, shape, 2048);
    const std::size_t ws_2m = attn::gqa_prefill_scratch_bytes(
        kv::Format::seal42, attn::k_gqa_prefill_unpack_max_kv, shape, 2048);
    SEPPIA_TEST_CHECK(ws_20k > min_20k_kv_bytes);
    SEPPIA_TEST_CHECK(ws_256k > 0);
    SEPPIA_TEST_CHECK(ws_512k >= ws_256k);
    SEPPIA_TEST_CHECK(ws_2m >= ws_512k);
    SEPPIA_TEST_CHECK(ws_2m <= (std::size_t{304} << 20));
    SEPPIA_TEST_EQ(attn::gqa_prefill_scratch_bytes(
                       kv::Format::seal42, attn::k_gqa_prefill_unpack_max_kv + 1, shape, 2048),
                   std::size_t{0});

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.5);
    const auto q_pre = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_hq * k_d, 0.5);
    const auto gate_pre = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_hq * k_d, 1.0);

    std::vector<int32_t> sel_blocks(static_cast<std::size_t>(k_tokens) * k_top_blocks, -1);
    std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(k_tokens));
    for (int qi = 0; qi < k_tokens; ++qi) {
        const int ctx_qi = k_pos0 + qi + 1;
        const int n_pool = ctx_qi / k_qsa_r;
        std::vector<int32_t> pool(static_cast<std::size_t>(n_pool));
        std::iota(pool.begin(), pool.end(), 0);
        for (int j = 0; j < k_top_blocks; ++j) {
            const std::size_t pick =
                static_cast<std::size_t>(j) +
                static_cast<std::size_t>(rng.next() % static_cast<uint64_t>(n_pool - j));
            std::swap(pool[static_cast<std::size_t>(j)], pool[pick]);
            const int32_t blk = pool[static_cast<std::size_t>(j)];
            sel_blocks[static_cast<std::size_t>(qi) * k_top_blocks + j] = blk;
            for (int r = 0; r < k_qsa_r; ++r) {
                sparse_keys[static_cast<std::size_t>(qi)].push_back(blk * k_qsa_r + r);
            }
        }
        for (int t = n_pool * k_qsa_r; t < ctx_qi; ++t) {
            sparse_keys[static_cast<std::size_t>(qi)].push_back(t);
        }
    }

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_pre));
    DeviceArray<uint16_t> d_gate(to_bf16(gate_pre));
    DeviceArray<int32_t> d_sel(sel_blocks);
    DeviceArray<uint16_t> d_out_auto(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_ws(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
    cuda::DeviceBuffer d_ws(ws_20k);

    PackedKv kv_buf(kv::Format::seal42, k_kv_len, k_hkv, k_d);
    constexpr int k_pack_chunk = 4096;
    for (int off = 0; off < k_kv_len; off += k_pack_chunk) {
        const int n = std::min(k_pack_chunk, k_kv_len - off);
        attn::GqaPackKv pk{};
        pk.format = kv::Format::seal42;
        pk.k = d_k.get() + static_cast<std::size_t>(off) * k_hkv * k_d;
        pk.v = d_v.get() + static_cast<std::size_t>(off) * k_hkv * k_d;
        pk.tokens = n;
        pk.pos0 = off;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    }

    attn::GqaPrefill pre{};
    pre.q = d_q.get();
    pre.gate = d_gate.get();
    pre.format = kv::Format::seal42;
    kv_buf.bind(pre);
    pre.tokens = k_tokens;
    pre.pos0 = k_pos0;
    pre.kv_len = k_kv_len;
    pre.selected_blocks = d_sel.get();
    pre.top_blocks = k_top_blocks;
    pre.compress_ratio = k_qsa_r;
    pre.budget_tokens = k_budget;
    pre.out = d_out_auto.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0xA5, ws_20k, gpu.stream.get()));
    pre.scratch = d_ws.data();
    pre.scratch_bytes = ws_20k;
    pre.out = d_out_ws.get();
    attn::gqa_prefill(pre, gpu.stream.get());

    constexpr int k_dec_m = 8;
    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_dec_m, shape);
    const std::size_t union_ws_b = attn::gqa_sparse_union_scratch_bytes(k_dec_m, k_top_blocks);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint8_t> d_union_ws(union_ws_b);
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(k_dec_m) * k_hq * k_d);

    attn::GqaDecode dec{};
    dec.q = d_q.get() + static_cast<std::size_t>(k_tokens - k_dec_m) * k_hq * k_d;
    dec.gate = d_gate.get() + static_cast<std::size_t>(k_tokens - k_dec_m) * k_hq * k_d;
    dec.m = k_dec_m;
    dec.format = kv::Format::seal42;
    kv_buf.bind(dec);
    dec.pos0 = k_kv_len - k_dec_m;
    dec.max_ctx_tokens = k_kv_len;
    dec.selected_blocks =
        d_sel.get() + static_cast<std::size_t>(k_tokens - k_dec_m) * k_top_blocks;
    dec.top_blocks = k_top_blocks;
    dec.compress_ratio = k_qsa_r;
    dec.budget_tokens = k_budget;
    dec.scratch = d_dec_ws.get();
    dec.scratch_bytes = dec_ws_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    dec.sparse_union_scratch = d_union_ws.get();
    dec.sparse_union_scratch_bytes = union_ws_b;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    const auto got_auto_u16 = d_out_auto.download();
    const auto got_ws_u16 = d_out_ws.download();
    SEPPIA_TEST_CHECK(got_auto_u16 == got_ws_u16);

    const auto ref =
        cpu_gqa_ref(q_pre, k_all, v_all, &gate_pre, k_d, k_hq * k_d, k_tokens, k_pos0, k_hq, k_hkv,
                    k_d, &sparse_keys);
    const auto got_pre = bf16_download(d_out_ws);
    const double rel = rel_l2_err(got_pre, ref);
    const double cos = cosine_sim(got_pre, ref);

    const auto got_dec = bf16_download(d_out_dec);
    const std::vector<float> pre_tail(
        got_pre.begin() + static_cast<std::ptrdiff_t>(k_tokens - k_dec_m) * k_hq * k_d,
        got_pre.end());
    const double pre_dec_diff = max_abs_diff_f32(pre_tail, got_dec);

    constexpr int k_full_top = 512;
    constexpr int k_full_budget = k_full_top * k_qsa_r;
    std::vector<int32_t> sel_full(static_cast<std::size_t>(k_tokens) * k_full_top, -1);
    std::vector<std::vector<int>> keys_full(static_cast<std::size_t>(k_tokens));
    for (int qi = 0; qi < k_tokens; ++qi) {
        const int ctx_qi = k_pos0 + qi + 1;
        const int n_pool = ctx_qi / k_qsa_r;
        const int stride = std::max(1, n_pool / k_full_top);
        for (int j = 0; j < k_full_top; ++j) {
            const int32_t blk = static_cast<int32_t>((j * stride + qi * 7) % n_pool);
            sel_full[static_cast<std::size_t>(qi) * k_full_top + j] = blk;
            for (int r = 0; r < k_qsa_r; ++r) {
                keys_full[static_cast<std::size_t>(qi)].push_back(blk * k_qsa_r + r);
            }
        }
        for (int t = n_pool * k_qsa_r; t < ctx_qi; ++t) {
            keys_full[static_cast<std::size_t>(qi)].push_back(t);
        }
    }
    DeviceArray<int32_t> d_sel_full(sel_full);
    DeviceArray<uint16_t> d_out_full_auto(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_full_ws(static_cast<std::size_t>(k_tokens) * k_hq * k_d);
    attn::GqaPrefill pre_full = pre;
    pre_full.selected_blocks = d_sel_full.get();
    pre_full.top_blocks = k_full_top;
    pre_full.budget_tokens = k_full_budget;
    pre_full.scratch = nullptr;
    pre_full.scratch_bytes = 0;
    pre_full.out = d_out_full_auto.get();
    attn::gqa_prefill(pre_full, gpu.stream.get());

    CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0xA5, ws_20k, gpu.stream.get()));
    pre_full.scratch = d_ws.data();
    pre_full.scratch_bytes = ws_20k;
    pre_full.out = d_out_full_ws.get();
    attn::gqa_prefill(pre_full, gpu.stream.get());
    gpu.sync();
    SEPPIA_TEST_CHECK(d_out_full_auto.download() == d_out_full_ws.download());
    const auto ref_full =
        cpu_gqa_ref(q_pre, k_all, v_all, &gate_pre, k_d, k_hq * k_d, k_tokens, k_pos0, k_hq, k_hkv,
                    k_d, &keys_full);
    const auto got_full = bf16_download(d_out_full_ws);
    check_gqa_accuracy(kv::Format::seal42, rel_l2_err(got_full, ref_full),
                       cosine_sim(got_full, ref_full));

    std::printf(
        "  gqa_prefill_seal42_long kv=%d T=%d: rel=%.5f cos=%.6f pre_vs_dec=%.5f (auto==ws)\n",
        k_kv_len, k_tokens, rel, cos, pre_dec_diff);
    check_gqa_accuracy(kv::Format::seal42, rel, cos);
    SEPPIA_TEST_CHECK(pre_dec_diff < 2e-3);
}

void unpack_gqa_seal_bf16(const PackedKv& kv_buf, kv::Format fmt, int total_tokens, int kv_heads,
                          std::vector<float>& k_deq_out, std::vector<float>& v_deq_out) {
    SEPPIA_TEST_CHECK(kv::is_sealed(fmt) && kv_buf.seal != nullptr);
    constexpr int k_sink = kv::k_seal_sink_tokens;
    constexpr int k_ring = kv::k_seal_ring_tokens;
    constexpr int k_blk = kv::k_seal_block_tokens;
    constexpr int k_halves = attn::k_gqa_seal_halves;
    constexpr uint64_t k_sign_lo = 0x2638575833613CF3ULL;
    constexpr uint64_t k_sign_hi = 0x1D8EB24658C92DBFULL;
    constexpr float k_rsqrt_128 = 0.08838834764831845f;
    constexpr std::array<uint16_t, 64> k_tab64 = {
        0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
        0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
        0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
        0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
        0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
        0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
        0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
        0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
    };
    std::array<float, 1024> lut{};
    for (uint32_t w = 0; w < 1024u; ++w) {
        const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
        const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
        const uint32_t h = x0 + x1;
        const uint16_t bits =
            (h < 64u) ? k_tab64[h] : static_cast<uint16_t>(k_tab64[126u - h] | 0x8000u);
        lut[w] = f16_to_f32(bits);
    }

    const int bk = attn::gqa_seal_k_bits(fmt);
    const int bv = attn::gqa_seal_v_bits(fmt);
    const std::size_t kb_half = static_cast<std::size_t>(bk * 256 + 32);
    const std::size_t vb_half = static_cast<std::size_t>(bv * 256 + 32);
    const int boundary = kv::seal_boundary(total_tokens);

    const auto hk = kv_buf.seal->k_cache.download();
    const auto hv = kv_buf.seal->v_cache.download();
    const auto ha = kv_buf.seal->aux_cache.download();
    const auto hks = kv_buf.seal->k_sink.download();
    const auto hvs = kv_buf.seal->v_sink.download();
    const auto hkw = kv_buf.seal->k_win.download();
    const auto hvw = kv_buf.seal->v_win.download();

    const std::size_t total_elems = static_cast<std::size_t>(total_tokens) * kv_heads * k_d;
    k_deq_out.resize(total_elems);
    v_deq_out.resize(total_elems);

    auto decode_one = [&](const std::vector<uint8_t>& cache, const std::vector<uint16_t>& sink,
                          const std::vector<uint16_t>& win, int b, std::size_t blk_half_b,
                          int kv_slot, std::vector<float>& dst_vec) {
        const int nw = 4 * b;
        uint32_t words[16]{};
        float x_rot[128]{};
        for (int tok = 0; tok < total_tokens; ++tok) {
            for (int g = 0; g < kv_heads; ++g) {
                float* const dst_row =
                    dst_vec.data() + (static_cast<std::size_t>(tok) * kv_heads + g) * k_d;
                for (int h = 0; h < k_halves; ++h) {
                    if (tok < k_sink) {
                        const std::size_t off =
                            (static_cast<std::size_t>(g) * k_sink + tok) * k_d + h * 128;
                        for (int d = 0; d < 128; ++d) x_rot[d] = bf16_to_f32(sink[off + d]);
                    } else if (tok >= boundary) {
                        const int rslot = (tok - k_sink) & (k_ring - 1);
                        const std::size_t off =
                            (static_cast<std::size_t>(g) * k_ring + rslot) * k_d + h * 128;
                        for (int d = 0; d < 128; ++d) x_rot[d] = bf16_to_f32(win[off + d]);
                    } else {
                        const int bi = tok / k_blk;
                        const int slot = tok % k_blk;
                        const std::size_t hb =
                            (static_cast<std::size_t>(bi) * kv_heads + g) * k_halves + h;
                        const uint8_t* const blk = cache.data() + hb * blk_half_b;
                        const uint8_t* const aux = ha.data() + hb * 144u;
                        uint16_t a_bits = 0u;
                        uint16_t m_bits = 0u;
                        std::memcpy(&a_bits, blk + b * 256 + 2 * slot, sizeof(uint16_t));
                        std::memcpy(&m_bits, aux + 128 + kv_slot * 2, sizeof(uint16_t));
                        const float a_sc = bf16_to_f32(a_bits);
                        const float m_val = bf16_to_f32(m_bits);
                        const uint8_t* const u_ptr = aux + kv_slot * 64;
                        std::memcpy(words, blk + slot * b * 16,
                                    static_cast<std::size_t>(nw) * sizeof(uint32_t));
                        for (int d = 0; d < 128; ++d) {
                            const int bit0 = b * d;
                            const int wi0 = bit0 >> 5;
                            const int wi1 = (wi0 + 1 < nw) ? (wi0 + 1) : 0;
                            const uint64_t pair = static_cast<uint64_t>(words[wi0]) |
                                                  (static_cast<uint64_t>(words[wi1]) << 32);
                            const uint32_t w10 =
                                static_cast<uint32_t>((pair >> (bit0 & 31)) & 0x3FFULL);
                            const int u = (u_ptr[d >> 1] >> (4 * (d & 1))) & 0xF;
                            const float mu = m_val * static_cast<float>(u - 8);
                            x_rot[d] = round_bf16_f32(std::fma(a_sc, lut[w10], mu));
                        }
                    }
                    for (int len = 1; len < 128; len <<= 1) {
                        for (int i = 0; i < 128; i += 2 * len) {
                            for (int j = 0; j < len; ++j) {
                                const float a = x_rot[i + j];
                                const float b_val = x_rot[i + j + len];
                                x_rot[i + j] = a + b_val;
                                x_rot[i + j + len] = a - b_val;
                            }
                        }
                    }
                    for (int d = 0; d < 128; ++d) {
                        const uint64_t mask = (d < 64) ? k_sign_lo : k_sign_hi;
                        const float sgn = ((mask >> (d & 63)) & 1ULL) ? 1.0f : -1.0f;
                        dst_row[h * 128 + d] = round_bf16_f32(x_rot[d] * sgn * k_rsqrt_128);
                    }
                }
            }
        }
    };

    decode_one(hk, hks, hkw, bk, kb_half, 0, k_deq_out);
    decode_one(hv, hvs, hvw, bv, vb_half, 1, v_deq_out);
}

void test_gqa_prefill_seal42_multiwave(const GpuContext& gpu, uint64_t seed) {
    LockGen gen(seed);
    constexpr int k_kv_len = 163843;
    constexpr int k_q_h = 4;
    constexpr int k_kv_h = 1;
    const attn::GqaShape shape{.q_heads = k_q_h, .kv_heads = k_kv_h, .head_dim = k_d};

    const auto k_all = gen.vec_bf16(static_cast<std::size_t>(k_kv_len) * k_kv_h * k_d, 0.5f);
    const auto v_all = gen.vec_bf16(static_cast<std::size_t>(k_kv_len) * k_kv_h * k_d, 0.5f);
    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));

    PackedKv kv_buf(kv::Format::seal42, k_kv_len, k_kv_h, k_d);
    constexpr int k_pack_chunk = 16384;
    for (int off = 0; off < k_kv_len; off += k_pack_chunk) {
        const int n = std::min(k_pack_chunk, k_kv_len - off);
        attn::GqaPackKv pk{};
        pk.format = kv::Format::seal42;
        pk.k = d_k.get() + static_cast<std::size_t>(off) * k_kv_h * k_d;
        pk.v = d_v.get() + static_cast<std::size_t>(off) * k_kv_h * k_d;
        pk.tokens = n;
        pk.pos0 = off;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    }
    gpu.sync();

    std::vector<float> h_k_deq;
    std::vector<float> h_v_deq;
    unpack_gqa_seal_bf16(kv_buf, kv::Format::seal42, k_kv_len, k_kv_h, h_k_deq, h_v_deq);
    const double k_deq_rel = rel_l2_err(h_k_deq, k_all);
    const double v_deq_rel = rel_l2_err(h_v_deq, v_all);
    SEPPIA_TEST_CHECK(k_deq_rel > 0.01 && k_deq_rel < 0.20);
    SEPPIA_TEST_CHECK(v_deq_rel > 0.05 && v_deq_rel < 0.40);
    DeviceArray<uint16_t> d_k_deq(to_bf16(h_k_deq));
    DeviceArray<uint16_t> d_v_deq(to_bf16(h_v_deq));

    constexpr int k_sp_tokens = 40;
    constexpr int k_sp_pos0 = k_kv_len - k_sp_tokens;
    constexpr int k_sp_top = 256;
    constexpr int k_sp_budget = k_sp_top * k_qsa_r;
    const auto q_sp = gen.vec_bf16(static_cast<std::size_t>(k_sp_tokens) * k_q_h * k_d, 0.5f);
    const auto gate_sp = gen.vec_bf16(static_cast<std::size_t>(k_sp_tokens) * k_q_h * k_d, 1.0f);

    std::vector<int32_t> sel_sp(static_cast<std::size_t>(k_sp_tokens) * k_sp_top, -1);
    std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(k_sp_tokens));
    constexpr int k_w0_qsa_lim = 8192 * k_qsa_r;
    constexpr int k_w1_qsa_span = (10237 - 8192) * k_qsa_r;
    for (int qi = 0; qi < k_sp_tokens; ++qi) {
        const int ctx_qi = k_sp_pos0 + qi + 1;
        const int n_pool = ctx_qi / k_qsa_r;
        for (int j = 0; j < k_sp_top; ++j) {
            int32_t blk = 0;
            if (qi == 0) {
                blk = static_cast<int32_t>((j * 127 + 3) % k_w0_qsa_lim);
            } else if (qi == 1) {
                blk = static_cast<int32_t>(k_w0_qsa_lim + ((j * 31 + 7) % k_w1_qsa_span));
            } else if (qi < 34) {
                const int sb = (qi - 2) * k_sp_top + j;
                blk = static_cast<int32_t>(sb * k_qsa_r + (sb & 3));
            } else if (j < 32) {
                const int sb = ((qi - 34) * 251 + j * 97) % 8192;
                blk = static_cast<int32_t>(sb * k_qsa_r + (j & 3));
            } else {
                const int w1_sb = 8192 + (((qi - 34) * 224 + (j - 32)) % (10240 - 8192));
                blk = static_cast<int32_t>(w1_sb * k_qsa_r + (j & 3));
            }
            SEPPIA_TEST_CHECK(blk >= 0 && blk < n_pool);
            sel_sp[static_cast<std::size_t>(qi) * k_sp_top + j] = blk;
            for (int r = 0; r < k_qsa_r; ++r) {
                sparse_keys[static_cast<std::size_t>(qi)].push_back(blk * k_qsa_r + r);
            }
        }
        for (int t = n_pool * k_qsa_r; t < ctx_qi; ++t) {
            sparse_keys[static_cast<std::size_t>(qi)].push_back(t);
        }
    }

    DeviceArray<uint16_t> d_q_sp(to_bf16(q_sp));
    DeviceArray<uint16_t> d_gate_sp(to_bf16(gate_sp));
    DeviceArray<int32_t> d_sel_sp(sel_sp);
    DeviceArray<uint16_t> d_out_sp(static_cast<std::size_t>(k_sp_tokens) * k_q_h * k_d);
    DeviceArray<uint16_t> d_out_sp_inline(static_cast<std::size_t>(k_sp_tokens) * k_q_h * k_d);
    DeviceArray<uint16_t> d_out_sp_bf16(static_cast<std::size_t>(k_sp_tokens) * k_q_h * k_d);

    const std::size_t ws_sp =
        attn::gqa_prefill_scratch_bytes(kv::Format::seal42, k_kv_len, shape, k_sp_tokens);
    SEPPIA_TEST_CHECK(ws_sp > (std::size_t{128} << 20));
    cuda::DeviceBuffer d_ws(ws_sp);
    CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0xFF, ws_sp, gpu.stream.get()));

    attn::GqaPrefill pre_sp{};
    pre_sp.q = d_q_sp.get();
    pre_sp.gate = d_gate_sp.get();
    pre_sp.format = kv::Format::seal42;
    kv_buf.bind(pre_sp);
    pre_sp.tokens = k_sp_tokens;
    pre_sp.pos0 = k_sp_pos0;
    pre_sp.kv_len = k_kv_len;
    pre_sp.selected_blocks = d_sel_sp.get();
    pre_sp.top_blocks = k_sp_top;
    pre_sp.compress_ratio = k_qsa_r;
    pre_sp.budget_tokens = k_sp_budget;
    pre_sp.out = d_out_sp.get();
    pre_sp.shape = shape;
    pre_sp.scratch = d_ws.data();
    pre_sp.scratch_bytes = ws_sp;
    attn::gqa_prefill(pre_sp, gpu.stream.get());

    for (int off = 0; off < k_sp_tokens; off += 16) {
        const int sub_t = std::min(16, k_sp_tokens - off);
        attn::GqaPrefill pre_sub = pre_sp;
        pre_sub.q = d_q_sp.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
        pre_sub.gate = d_gate_sp.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
        pre_sub.tokens = sub_t;
        pre_sub.pos0 = k_sp_pos0 + off;
        pre_sub.kv_len = k_kv_len;
        pre_sub.selected_blocks = d_sel_sp.get() + static_cast<std::size_t>(off) * k_sp_top;
        pre_sub.out = d_out_sp_inline.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
        pre_sub.scratch = nullptr;
        pre_sub.scratch_bytes = 0;
        attn::gqa_prefill(pre_sub, gpu.stream.get());
    }

    attn::GqaPrefill pre_sp_bf16 = pre_sp;
    pre_sp_bf16.format = kv::Format::bf16;
    pre_sp_bf16.k_cache = d_k_deq.get();
    pre_sp_bf16.v_cache = d_v_deq.get();
    pre_sp_bf16.aux_cache = nullptr;
    pre_sp_bf16.k_sink = nullptr;
    pre_sp_bf16.v_sink = nullptr;
    pre_sp_bf16.k_win = nullptr;
    pre_sp_bf16.v_win = nullptr;
    pre_sp_bf16.out = d_out_sp_bf16.get();
    pre_sp_bf16.scratch = nullptr;
    pre_sp_bf16.scratch_bytes = 0;
    attn::gqa_prefill(pre_sp_bf16, gpu.stream.get());
    gpu.sync();

    constexpr int k_total_sblks = (k_kv_len + 15) / 16;
    const std::size_t half_kv_b =
        math::align_up(std::size_t{8192} * 16 * k_kv_h * k_d * sizeof(uint16_t), std::size_t{256});
    const std::size_t bmap_b =
        math::align_up(static_cast<std::size_t>((k_total_sblks + 31) >> 5) * sizeof(uint32_t),
                       std::size_t{256});
    const std::size_t map_b =
        math::align_up(static_cast<std::size_t>(k_total_sblks) * sizeof(uint32_t),
                       std::size_t{256});
    const std::size_t union_cnt_off = std::size_t{2} * half_kv_b + bmap_b + std::size_t{2} * map_b;
    int32_t got_union_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&got_union_cnt, static_cast<const char*>(d_ws.data()) + union_cnt_off,
                          sizeof(int32_t), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_CHECK(got_union_cnt > 8192 && got_union_cnt <= k_total_sblks);

    const auto got_sp = bf16_download(d_out_sp);
    const auto got_sp_inline = bf16_download(d_out_sp_inline);
    const auto got_sp_bf16 = bf16_download(d_out_sp_bf16);
    const double sp_inline_rel = rel_l2_err(got_sp, got_sp_inline);
    const double sp_inline_diff = max_abs_diff_f32(got_sp, got_sp_inline);
    const double sp_inline_cos = cosine_sim(got_sp, got_sp_inline);
    SEPPIA_TEST_CHECK(sp_inline_rel < 5e-3);
    SEPPIA_TEST_CHECK(sp_inline_diff < 2e-3);
    SEPPIA_TEST_CHECK(sp_inline_cos > 0.9999);
    SEPPIA_TEST_CHECK(rel_l2_err(got_sp, got_sp_bf16) < 5e-3);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(got_sp, got_sp_bf16) < 2e-3);
    SEPPIA_TEST_CHECK(cosine_sim(got_sp, got_sp_bf16) > 0.9999);

    const auto ref_sp = cpu_gqa_ref(q_sp, h_k_deq, h_v_deq, &gate_sp, k_d, k_q_h * k_d, k_sp_tokens,
                                    k_sp_pos0, k_q_h, k_kv_h, k_d, &sparse_keys);
    SEPPIA_TEST_CHECK(rel_l2_err(got_sp, ref_sp) < 5e-3);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(got_sp, ref_sp) < 2e-3);
    SEPPIA_TEST_CHECK(cosine_sim(got_sp, ref_sp) > 0.9999);
    for (int r : {0, 1, k_sp_tokens - 1}) {
        const auto off0 = static_cast<std::ptrdiff_t>(r) * k_q_h * k_d;
        const auto off1 = off0 + k_q_h * k_d;
        const std::vector<float> row_got(got_sp.begin() + off0, got_sp.begin() + off1);
        const std::vector<float> row_in(got_sp_inline.begin() + off0, got_sp_inline.begin() + off1);
        const std::vector<double> row_ref(ref_sp.begin() + off0, ref_sp.begin() + off1);
        SEPPIA_TEST_CHECK(rel_l2_err(row_got, row_in) < 5e-3);
        SEPPIA_TEST_CHECK(max_abs_diff_f32(row_got, row_in) < 2e-3);
        SEPPIA_TEST_CHECK(cosine_sim(row_got, row_in) > 0.9999);
        SEPPIA_TEST_CHECK(rel_l2_err(row_got, row_ref) < 5e-3);
        SEPPIA_TEST_CHECK(max_abs_diff_f32(row_got, row_ref) < 2e-3);
        SEPPIA_TEST_CHECK(cosine_sim(row_got, row_ref) > 0.9999);
    }

    constexpr int k_dn_tokens = 32;
    constexpr int k_dn_pos0 = k_kv_len - k_dn_tokens;
    const auto q_dn = gen.vec_bf16(static_cast<std::size_t>(k_dn_tokens) * k_q_h * k_d, 0.5f);
    const auto gate_dn = gen.vec_bf16(static_cast<std::size_t>(k_dn_tokens) * k_q_h * k_d, 1.0f);
    DeviceArray<uint16_t> d_q_dn(to_bf16(q_dn));
    DeviceArray<uint16_t> d_gate_dn(to_bf16(gate_dn));
    DeviceArray<uint16_t> d_out_dn(static_cast<std::size_t>(k_dn_tokens) * k_q_h * k_d);
    DeviceArray<uint16_t> d_out_dn_bf16(static_cast<std::size_t>(k_dn_tokens) * k_q_h * k_d);

    CUDA_CHECK(cudaMemsetAsync(d_ws.data(), 0xFF, ws_sp, gpu.stream.get()));
    attn::GqaPrefill pre_dn{};
    pre_dn.q = d_q_dn.get();
    pre_dn.gate = d_gate_dn.get();
    pre_dn.format = kv::Format::seal42;
    kv_buf.bind(pre_dn);
    pre_dn.tokens = k_dn_tokens;
    pre_dn.pos0 = k_dn_pos0;
    pre_dn.kv_len = k_kv_len;
    pre_dn.out = d_out_dn.get();
    pre_dn.shape = shape;
    pre_dn.scratch = d_ws.data();
    pre_dn.scratch_bytes = ws_sp;
    attn::gqa_prefill(pre_dn, gpu.stream.get());

    attn::GqaPrefill pre_dn_bf16 = pre_dn;
    pre_dn_bf16.format = kv::Format::bf16;
    pre_dn_bf16.k_cache = d_k_deq.get();
    pre_dn_bf16.v_cache = d_v_deq.get();
    pre_dn_bf16.aux_cache = nullptr;
    pre_dn_bf16.k_sink = nullptr;
    pre_dn_bf16.v_sink = nullptr;
    pre_dn_bf16.k_win = nullptr;
    pre_dn_bf16.v_win = nullptr;
    pre_dn_bf16.out = d_out_dn_bf16.get();
    pre_dn_bf16.scratch = nullptr;
    pre_dn_bf16.scratch_bytes = 0;
    attn::gqa_prefill(pre_dn_bf16, gpu.stream.get());

    constexpr int k_dec_m = 8;
    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_dec_m, shape);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint16_t> d_out_dn_dec(static_cast<std::size_t>(k_dec_m) * k_q_h * k_d);
    attn::GqaDecode dec_dn{};
    dec_dn.q = d_q_dn.get() + static_cast<std::size_t>(k_dn_tokens - k_dec_m) * k_q_h * k_d;
    dec_dn.gate = d_gate_dn.get() + static_cast<std::size_t>(k_dn_tokens - k_dec_m) * k_q_h * k_d;
    dec_dn.m = k_dec_m;
    dec_dn.format = kv::Format::seal42;
    kv_buf.bind(dec_dn);
    dec_dn.pos0 = k_kv_len - k_dec_m;
    dec_dn.max_ctx_tokens = k_kv_len;
    dec_dn.scratch = d_dec_ws.get();
    dec_dn.scratch_bytes = dec_ws_b;
    dec_dn.out = d_out_dn_dec.get();
    dec_dn.shape = shape;
    attn::gqa_decode(dec_dn, gpu.stream.get());
    gpu.sync();

    const auto got_dn = bf16_download(d_out_dn);
    const auto got_dn_bf16 = bf16_download(d_out_dn_bf16);
    const auto got_dn_dec = bf16_download(d_out_dn_dec);
    SEPPIA_TEST_CHECK(rel_l2_err(got_dn, got_dn_bf16) < 5e-3);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(got_dn, got_dn_bf16) < 2e-3);
    SEPPIA_TEST_CHECK(cosine_sim(got_dn, got_dn_bf16) > 0.9999);

    const std::vector<float> got_dn_tail(
        got_dn.begin() + static_cast<std::ptrdiff_t>(k_dn_tokens - k_dec_m) * k_q_h * k_d,
        got_dn.end());
    const double dn_dec_rel = rel_l2_err(got_dn_tail, got_dn_dec);
    const double dn_dec_diff = max_abs_diff_f32(got_dn_tail, got_dn_dec);
    const double dn_dec_cos = cosine_sim(got_dn_tail, got_dn_dec);
    SEPPIA_TEST_CHECK(dn_dec_rel < 5e-3);
    SEPPIA_TEST_CHECK(dn_dec_diff < 2e-3);
    SEPPIA_TEST_CHECK(dn_dec_cos > 0.9999);

    const std::vector<float> q_dn_last(
        q_dn.begin() + static_cast<std::ptrdiff_t>(k_dn_tokens - 1) * k_q_h * k_d, q_dn.end());
    const std::vector<float> gate_dn_last(
        gate_dn.begin() + static_cast<std::ptrdiff_t>(k_dn_tokens - 1) * k_q_h * k_d,
        gate_dn.end());
    const auto ref_dn_last =
        cpu_gqa_ref(q_dn_last, h_k_deq, h_v_deq, &gate_dn_last, k_d, k_q_h * k_d, 1, k_kv_len - 1,
                    k_q_h, k_kv_h, k_d, nullptr);
    const std::vector<float> got_dn_last(
        got_dn.begin() + static_cast<std::ptrdiff_t>(k_dn_tokens - 1) * k_q_h * k_d, got_dn.end());
    SEPPIA_TEST_CHECK(rel_l2_err(got_dn_last, ref_dn_last) < 5e-3);
    SEPPIA_TEST_CHECK(max_abs_diff_f32(got_dn_last, ref_dn_last) < 2e-3);
    SEPPIA_TEST_CHECK(cosine_sim(got_dn_last, ref_dn_last) > 0.9999);

    std::printf(
        "  gqa_prefill_seal42_multiwave kv=%d union=%d: sp_rel=%.5f sp_diff=%.5f sp_cos=%.6f "
        "dn_rel=%.5f dn_diff=%.5f dn_cos=%.6f\n",
        k_kv_len, got_union_cnt, sp_inline_rel, sp_inline_diff, sp_inline_cos, dn_dec_rel,
        dn_dec_diff, dn_dec_cos);
}

void test_gqa_prefill_seal42_extend_gate(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_kv_len = 66048;
    constexpr int k_short_q = 16;
    constexpr int k_long_q = 64;
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_qsa_r;
    constexpr uint8_t k_sentinel = 0xA5u;

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_kv_len) * k_hkv * k_d, 0.5);
    const auto q_long = randn_bf16(rng, static_cast<std::size_t>(k_long_q) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_long));
    PackedKv kv_buf(kv::Format::seal42, k_kv_len, k_hkv, k_d);
    constexpr int k_pack_chunk = 8192;
    for (int off = 0; off < k_kv_len; off += k_pack_chunk) {
        const int n = std::min(k_pack_chunk, k_kv_len - off);
        attn::GqaPackKv pk{};
        pk.format = kv::Format::seal42;
        pk.k = d_k.get() + static_cast<std::size_t>(off) * k_hkv * k_d;
        pk.v = d_v.get() + static_cast<std::size_t>(off) * k_hkv * k_d;
        pk.tokens = n;
        pk.pos0 = off;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    }

    const int long_pos0 = k_kv_len - k_long_q;
    std::vector<int32_t> sel_long(static_cast<std::size_t>(k_long_q) * k_top_blocks, -1);
    std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(k_long_q));
    for (int qi = 0; qi < k_long_q; ++qi) {
        const int ctx_qi = long_pos0 + qi + 1;
        const int n_pool = ctx_qi / k_qsa_r;
        std::vector<int32_t> chosen;
        chosen.reserve(k_top_blocks);
        const int stride = std::max(1, n_pool / k_top_blocks);
        for (int j = 0; j < k_top_blocks; ++j) {
            const int32_t blk = static_cast<int32_t>((j * stride + qi * 13) % n_pool);
            chosen.push_back(blk);
        }
        std::sort(chosen.begin(), chosen.end());
        chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
        int fill = 0;
        while (static_cast<int>(chosen.size()) < k_top_blocks) {
            if (!std::binary_search(chosen.begin(), chosen.end(), fill)) {
                chosen.push_back(fill);
                std::sort(chosen.begin(), chosen.end());
            }
            ++fill;
        }
        for (int j = 0; j < k_top_blocks; ++j) {
            const int32_t blk = chosen[static_cast<std::size_t>(j)];
            sel_long[static_cast<std::size_t>(qi) * k_top_blocks + j] = blk;
            for (int r = 0; r < k_qsa_r; ++r) {
                sparse_keys[static_cast<std::size_t>(qi)].push_back(blk * k_qsa_r + r);
            }
        }
        for (int t = n_pool * k_qsa_r; t < ctx_qi; ++t) {
            sparse_keys[static_cast<std::size_t>(qi)].push_back(t);
        }
    }

    DeviceArray<int32_t> d_sel(sel_long);
    const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(kv::Format::seal42, k_kv_len, shape);
    SEPPIA_TEST_CHECK(ws_b > 0);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<uint16_t> d_out_short_auto(static_cast<std::size_t>(k_short_q) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_short_ws(static_cast<std::size_t>(k_short_q) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_long_ws(static_cast<std::size_t>(k_long_q) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_long_auto(static_cast<std::size_t>(k_long_q) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_dense(static_cast<std::size_t>(k_short_q) * k_hq * k_d);

    auto probe_sentinel_untouched = [&]() -> bool {
        std::array<uint8_t, 1024> probe{};
        CUDA_CHECK(cudaMemcpy(probe.data(), d_ws.get(), probe.size(), cudaMemcpyDeviceToHost));
        for (uint8_t b : probe) {
            if (b != k_sentinel) return false;
        }
        return true;
    };

    const int short_off = k_long_q - k_short_q;
    const int short_pos0 = k_kv_len - k_short_q;

    perf::state().reset();
    attn::GqaPrefill pre_short{};
    pre_short.q = d_q.get() + static_cast<std::size_t>(short_off) * k_hq * k_d;
    pre_short.format = kv::Format::seal42;
    kv_buf.bind(pre_short);
    pre_short.tokens = k_short_q;
    pre_short.pos0 = short_pos0;
    pre_short.kv_len = k_kv_len;
    pre_short.selected_blocks = d_sel.get() + static_cast<std::size_t>(short_off) * k_top_blocks;
    pre_short.top_blocks = k_top_blocks;
    pre_short.compress_ratio = k_qsa_r;
    pre_short.budget_tokens = k_budget;
    pre_short.out = d_out_short_auto.get();
    pre_short.shape = shape;
    attn::gqa_prefill(pre_short, gpu.stream.get());

    CUDA_CHECK(cudaMemsetAsync(d_ws.get(), k_sentinel, 4096, gpu.stream.get()));
    pre_short.scratch = d_ws.get();
    pre_short.scratch_bytes = ws_b;
    pre_short.out = d_out_short_ws.get();
    attn::gqa_prefill(pre_short, gpu.stream.get());
    gpu.sync();

    {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        SEPPIA_TEST_EQ(perf::state().notes.count("seal_unpack_fallback"), std::size_t{0});
    }
    SEPPIA_TEST_CHECK(probe_sentinel_untouched());
    SEPPIA_TEST_CHECK(d_out_short_auto.download() == d_out_short_ws.download());

    const std::vector<float> q_short(
        q_long.begin() + static_cast<std::ptrdiff_t>(short_off) * k_hq * k_d, q_long.end());
    const std::vector<std::vector<int>> keys_short(
        sparse_keys.begin() + static_cast<std::ptrdiff_t>(short_off), sparse_keys.end());
    const auto ref_short =
        cpu_gqa_ref(q_short, k_all, v_all, nullptr, k_d, k_hq * k_d, k_short_q, short_pos0, k_hq,
                    k_hkv, k_d, &keys_short);
    const auto got_short = bf16_download(d_out_short_auto);
    const double rel_short = rel_l2_err(got_short, ref_short);
    const double cos_short = cosine_sim(got_short, ref_short);
    check_gqa_accuracy(kv::Format::seal42, rel_short, cos_short);

    CUDA_CHECK(cudaMemsetAsync(d_ws.get(), k_sentinel, 4096, gpu.stream.get()));
    attn::GqaPrefill pre_long{};
    pre_long.q = d_q.get();
    pre_long.format = kv::Format::seal42;
    kv_buf.bind(pre_long);
    pre_long.tokens = k_long_q;
    pre_long.pos0 = long_pos0;
    pre_long.kv_len = k_kv_len;
    pre_long.selected_blocks = d_sel.get();
    pre_long.top_blocks = k_top_blocks;
    pre_long.compress_ratio = k_qsa_r;
    pre_long.budget_tokens = k_budget;
    pre_long.out = d_out_long_ws.get();
    pre_long.shape = shape;
    pre_long.scratch = d_ws.get();
    pre_long.scratch_bytes = ws_b;
    attn::gqa_prefill(pre_long, gpu.stream.get());
    gpu.sync();

    SEPPIA_TEST_CHECK(!probe_sentinel_untouched());

    pre_long.scratch = nullptr;
    pre_long.scratch_bytes = 0;
    pre_long.out = d_out_long_auto.get();
    attn::gqa_prefill(pre_long, gpu.stream.get());
    gpu.sync();
    SEPPIA_TEST_CHECK(d_out_long_auto.download() == d_out_long_ws.download());

    const auto got_long = bf16_download(d_out_long_ws);
    const std::vector<float> got_long_tail(
        got_long.begin() + static_cast<std::ptrdiff_t>(short_off) * k_hq * k_d, got_long.end());
    const double inline_vs_unpack = max_abs_diff_f32(got_short, got_long_tail);
    SEPPIA_TEST_CHECK(inline_vs_unpack < 2e-3);

    CUDA_CHECK(cudaMemsetAsync(d_ws.get(), k_sentinel, 4096, gpu.stream.get()));
    attn::GqaPrefill pre_dense{};
    pre_dense.q = d_q.get() + static_cast<std::size_t>(short_off) * k_hq * k_d;
    pre_dense.format = kv::Format::seal42;
    kv_buf.bind(pre_dense);
    pre_dense.tokens = k_short_q;
    pre_dense.pos0 = short_pos0;
    pre_dense.kv_len = k_kv_len;
    pre_dense.out = d_out_dense.get();
    pre_dense.shape = shape;
    pre_dense.scratch = d_ws.get();
    pre_dense.scratch_bytes = ws_b;
    attn::gqa_prefill(pre_dense, gpu.stream.get());

    constexpr int k_dec_m = 8;
    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_dec_m, shape);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(k_dec_m) * k_hq * k_d);
    attn::GqaDecode dec{};
    dec.q = d_q.get() + static_cast<std::size_t>(k_long_q - k_dec_m) * k_hq * k_d;
    dec.m = k_dec_m;
    dec.format = kv::Format::seal42;
    kv_buf.bind(dec);
    dec.pos0 = k_kv_len - k_dec_m;
    dec.max_ctx_tokens = k_kv_len;
    dec.scratch = d_dec_ws.get();
    dec.scratch_bytes = dec_ws_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    SEPPIA_TEST_CHECK(!probe_sentinel_untouched());
    const auto got_dense = bf16_download(d_out_dense);
    const auto got_dec = bf16_download(d_out_dec);
    const std::vector<float> dense_tail(
        got_dense.begin() + static_cast<std::ptrdiff_t>(k_short_q - k_dec_m) * k_hq * k_d,
        got_dense.end());
    const double dense_vs_dec = max_abs_diff_f32(dense_tail, got_dec);
    SEPPIA_TEST_CHECK(dense_vs_dec < 2e-3);

    std::printf(
        "  gqa_prefill_extend_gate kv=%d short=%d(inline,0warn) long=%d(unpack) dense(unpack): "
        "rel=%.5f cos=%.6f diff_sp=%.5f diff_dn=%.5f\n",
        k_kv_len, k_short_q, k_long_q, rel_short, cos_short, inline_vs_unpack, dense_vs_dec);
}

void test_qsa_score_tc_small_m(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_qsa_r;

    for (int n_blocks : {4096, 16384}) {
        const std::vector<float> pool_f32 =
            randn(rng, static_cast<std::size_t>(n_blocks) * k_qsa_d, 0.7);
        std::vector<uint8_t> pool_fp8(pool_f32.size());
        std::vector<std::array<double, k_qsa_d>> pool_f64(static_cast<std::size_t>(n_blocks));
        for (int b = 0; b < n_blocks; ++b) {
            for (int d = 0; d < k_qsa_d; ++d) {
                const std::size_t idx = static_cast<std::size_t>(b) * k_qsa_d + d;
                const uint8_t code = f32_to_e4m3(pool_f32[idx]);
                pool_fp8[idx] = code;
                pool_f64[static_cast<std::size_t>(b)][d] =
                    static_cast<double>(fp8_e4m3_to_f32(code));
            }
        }
        DeviceArray<uint8_t> d_pool(pool_fp8);

        for (int m_batch : {2, 4, 8}) {
            const auto q_idx =
                randn_bf16(rng, static_cast<std::size_t>(m_batch) * k_qsa_hq * k_qsa_d, 0.7);
            DeviceArray<uint16_t> d_q(to_bf16(q_idx));

            const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_qsa_r - m_batch;
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
            const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m_batch, n_blocks);
            DeviceArray<uint8_t> d_ws(ws_b);
            DeviceArray<int32_t> d_sel_tc(static_cast<std::size_t>(m_batch) * k_top_blocks);
            DeviceArray<int32_t> d_cnt_tc(m_batch);

            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = d_pool.get();
            sel.m = m_batch;
            sel.q_heads = k_qsa_hq;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_qsa_r;
            sel.budget_tokens = k_budget;
            sel.pos_dev = d_pos.get();
            sel.max_blocks = n_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = ws_b;
            sel.selected_blocks = d_sel_tc.get();
            sel.selected_counts = d_cnt_tc.get();
            attn::qsa_index_select(sel, gpu.stream.get());

            DeviceArray<int32_t> d_sel_m1(static_cast<std::size_t>(m_batch) * k_top_blocks);
            DeviceArray<int32_t> d_cnt_m1(m_batch);
            for (int mi = 0; mi < m_batch; ++mi) {
                attn::QsaIndexSelect s1 = sel;
                s1.q_idx = d_q.get() + static_cast<std::size_t>(mi) * k_qsa_hq * k_qsa_d;
                s1.m = 1;
                s1.pos0 = pos0 + mi;
                s1.pos_dev = nullptr;
                s1.selected_blocks = d_sel_m1.get() + static_cast<std::size_t>(mi) * k_top_blocks;
                s1.selected_counts = d_cnt_m1.get() + mi;
                attn::qsa_index_select(s1, gpu.stream.get());
            }
            gpu.sync();

            const auto got_tc = d_sel_tc.download();
            const auto got_m1 = d_sel_m1.download();
            const auto cnt_tc = d_cnt_tc.download();
            const auto cnt_m1 = d_cnt_m1.download();

            int min_scalar_match = k_top_blocks;
            for (int mi = 0; mi < m_batch; ++mi) {
                const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r);
                const int k_exp = std::min(n_vis, k_top_blocks);
                SEPPIA_TEST_EQ(cnt_tc[static_cast<std::size_t>(mi)], k_exp);
                SEPPIA_TEST_EQ(cnt_m1[static_cast<std::size_t>(mi)], k_exp);
                const int32_t* const r_tc =
                    got_tc.data() + static_cast<std::size_t>(mi) * k_top_blocks;
                const int32_t* const r_m1 =
                    got_m1.data() + static_cast<std::size_t>(mi) * k_top_blocks;
                std::vector<uint8_t> in_m1(static_cast<std::size_t>(n_vis), 0);
                std::vector<uint8_t> seen_tc(static_cast<std::size_t>(n_vis), 0);
                for (int i = 0; i < k_exp; ++i) {
                    SEPPIA_TEST_CHECK(r_m1[i] >= 0 && r_m1[i] < n_vis);
                    SEPPIA_TEST_EQ(in_m1[static_cast<std::size_t>(r_m1[i])], uint8_t{0});
                    in_m1[static_cast<std::size_t>(r_m1[i])] = 1;
                }
                int exact = 0;
                for (int i = 0; i < k_exp; ++i) {
                    SEPPIA_TEST_CHECK(r_tc[i] >= 0 && r_tc[i] < n_vis);
                    SEPPIA_TEST_EQ(seen_tc[static_cast<std::size_t>(r_tc[i])], uint8_t{0});
                    seen_tc[static_cast<std::size_t>(r_tc[i])] = 1;
                    if (in_m1[static_cast<std::size_t>(r_tc[i])] != 0) ++exact;
                }
                min_scalar_match = std::min(min_scalar_match, exact);
                SEPPIA_TEST_CHECK(exact >= k_exp - 2);
                if (mi == 0 || mi == m_batch - 1) {
                    verify_qsa_topk_row(q_idx, pool_f64, mi, n_vis, r_tc, k_exp, true);
                }
            }
            std::printf("  qsa_score_tc blocks=%d m=%d: min_scalar_match=%d/%d\n", n_blocks,
                        m_batch, min_scalar_match, k_top_blocks);
        }
    }

    constexpr int k_short_blocks = 16;
    const auto q_short = randn_bf16(rng, static_cast<std::size_t>(8) * k_qsa_hq * k_qsa_d, 0.7);
    const auto p_short_f32 = randn(rng, static_cast<std::size_t>(k_short_blocks) * k_qsa_d, 0.7);
    std::vector<uint8_t> p_short_fp8(p_short_f32.size());
    for (std::size_t i = 0; i < p_short_f32.size(); ++i) p_short_fp8[i] = f32_to_e4m3(p_short_f32[i]);
    DeviceArray<uint16_t> d_qs(to_bf16(q_short));
    DeviceArray<uint8_t> d_ps(p_short_fp8);
    DeviceArray<int64_t> d_pos_s(std::vector<int64_t>{10});
    const std::size_t ws_s = attn::qsa_index_select_scratch_bytes(8, k_short_blocks);
    DeviceArray<uint8_t> d_ws_s(ws_s);
    DeviceArray<int32_t> d_sel_s(static_cast<std::size_t>(8) * k_top_blocks);
    DeviceArray<int32_t> d_cnt_s(8);

    attn::QsaIndexSelect sel_s{};
    sel_s.q_idx = d_qs.get();
    sel_s.k_pool_fp8 = d_ps.get();
    sel_s.m = 8;
    sel_s.q_heads = k_qsa_hq;
    sel_s.head_dim = k_qsa_d;
    sel_s.compress_ratio = k_qsa_r;
    sel_s.budget_tokens = k_budget;
    sel_s.pos_dev = d_pos_s.get();
    sel_s.max_blocks = k_short_blocks;
    sel_s.scratch = d_ws_s.get();
    sel_s.scratch_bytes = ws_s;
    sel_s.selected_blocks = d_sel_s.get();
    sel_s.selected_counts = d_cnt_s.get();
    attn::qsa_index_select(sel_s, gpu.stream.get());
    gpu.sync();

    const auto cnt_s = d_cnt_s.download();
    const auto sel_s_out = d_sel_s.download();
    for (int mi = 0; mi < 8; ++mi) {
        const int exp_k = (10 + mi + 1) / k_qsa_r;
        SEPPIA_TEST_EQ(cnt_s[static_cast<std::size_t>(mi)], exp_k);
        for (int i = 0; i < exp_k; ++i) {
            const int32_t b = sel_s_out[static_cast<std::size_t>(mi) * k_top_blocks + i];
            SEPPIA_TEST_CHECK(b >= 0 && b < exp_k);
        }
        for (int i = exp_k; i < k_top_blocks; ++i) {
            SEPPIA_TEST_EQ(sel_s_out[static_cast<std::size_t>(mi) * k_top_blocks + i], -1);
        }
    }
    std::printf("  qsa_score_tc short dynamic pos_dev=10 m=8: exact\n");
}

void test_qsa_select_topk_exact(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_top = 512;
    constexpr int k_r = 4;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();

    auto canonical_score = [](float x) noexcept -> float { return x == 0.0f ? 0.0f : x; };

    auto verify_case = [&](const char* label, const std::vector<float>& scores, int m,
                           int max_blocks, int64_t pos0, bool use_pos_dev) {
        DeviceArray<float> d_scores(scores.empty() ? std::vector<float>{0.0f} : scores);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * k_top);
        DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(m));
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

        attn::QsaSelectTopk args{};
        args.scores = max_blocks > 0 ? d_scores.get() : nullptr;
        args.m = m;
        args.compress_ratio = k_r;
        args.top_blocks = k_top;
        args.pos0 = use_pos_dev ? 0 : pos0;
        args.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
        args.max_blocks = max_blocks;
        args.selected_blocks = d_sel.get();
        args.selected_counts = d_cnt.get();
        attn::qsa_select_topk(args, gpu.stream.get());
        gpu.sync();

        const auto got_sel = d_sel.download();
        const auto got_cnt = d_cnt.download();

        for (int mi = 0; mi < m; ++mi) {
            const int n_vis =
                std::min(max_blocks, static_cast<int>((pos0 + mi + 1) / k_r));
            const int exp_k = std::min(n_vis, k_top);
            SEPPIA_TEST_EQ(got_cnt[static_cast<std::size_t>(mi)], exp_k);

            const int32_t* const row =
                got_sel.data() + static_cast<std::size_t>(mi) * k_top;
            for (int i = exp_k; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], -1);

            for (int i = 0; i < exp_k; ++i) {
                SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                if (i > 0) SEPPIA_TEST_CHECK(row[i] > row[i - 1]);
            }
            const std::vector<int32_t> got_row_vec(row, row + exp_k);

            std::vector<std::pair<float, int32_t>> ref;
            ref.reserve(static_cast<std::size_t>(n_vis));
            const float* const srow =
                scores.data() + static_cast<std::size_t>(mi) * max_blocks;
            for (int b = 0; b < n_vis; ++b) {
                ref.emplace_back(canonical_score(srow[b]), static_cast<int32_t>(b));
            }
            std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_sorted(static_cast<std::size_t>(exp_k));
            for (int i = 0; i < exp_k; ++i) {
                ref_sorted[static_cast<std::size_t>(i)] =
                    ref[static_cast<std::size_t>(i)].second;
            }
            std::sort(ref_sorted.begin(), ref_sorted.end());
            SEPPIA_TEST_CHECK(got_row_vec == ref_sorted);
        }
        std::printf("  qsa_select_topk %-24s m=%d n=%d: exact\n", label, m, max_blocks);
    };

    verify_case("empty", {}, 2, 0, 0, false);
    {
        std::vector<float> s(128);
        for (float& v : s) v = static_cast<float>(rng.uniform(-5.0, 5.0));
        verify_case("short_lt_k", s, 1, 128, 128 * k_r - 1, true);
    }

    for (int n : {512, 1024, 3614, 16384, 65536}) {
        const int64_t pos0 = static_cast<int64_t>(n) * k_r - 1;
        {
            std::vector<float> s(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                s[static_cast<std::size_t>(i)] =
                    (i % 7 == 0) ? 0.0f : static_cast<float>(rng.uniform(0.0, 16.0));
            }
            verify_case("pos_random", s, 1, n, pos0, true);
        }
        {
            std::vector<float> s(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                if (i % 13 == 0) s[static_cast<std::size_t>(i)] = neg_inf;
                else if (i % 19 == 0) s[static_cast<std::size_t>(i)] = -0.0f;
                else if (i % 23 == 0) s[static_cast<std::size_t>(i)] = 0.0f;
                else s[static_cast<std::size_t>(i)] = static_cast<float>(rng.uniform(-20.0, 20.0));
            }
            s[static_cast<std::size_t>(n / 3)] = pos_inf;
            s[static_cast<std::size_t>(n / 2)] = neg_inf;
            verify_case("neg_zero_inf", s, 1, n, pos0, false);
        }
        if (n > k_top) {
            std::vector<float> s(static_cast<std::size_t>(n), -10.0f);
            for (int i = 0; i < 300; ++i) {
                s[static_cast<std::size_t>((i * 37) % n)] = 5.0f + 0.001f * static_cast<float>(i);
            }
            int placed = 0;
            for (int i = n - 1; i >= 0 && placed < 400; --i) {
                if (s[static_cast<std::size_t>(i)] < 0.0f) {
                    s[static_cast<std::size_t>(i)] = 2.25f;
                    ++placed;
                }
            }
            verify_case("smem_threshold_ties", s, 1, n, pos0, true);

            std::vector<float> s_cut(static_cast<std::size_t>(n), 1.0f);
            for (int i = 0; i < k_top; ++i) {
                const int idx = (i * 19 + 5) % n;
                s_cut[static_cast<std::size_t>(idx)] = 32.0f;
            }
            verify_case("exact_bucket_cut", s_cut, 1, n, pos0, false);

            std::vector<float> s_over(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                const uint32_t bits = 0x3F800000u | (static_cast<uint32_t>(rng.next()) & 0x000FFFFFu);
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                s_over[static_cast<std::size_t>(i)] = v;
            }
            verify_case("bucket_overflow_12b", s_over, 1, n, pos0, true);

            std::vector<float> s_all(static_cast<std::size_t>(n), (n == 65536) ? neg_inf : -1.5f);
            verify_case("all_equal_ties", s_all, 1, n, pos0, true);
        }
    }

    {
        constexpr int k_m = 8;
        constexpr int k_n = 3614;
        std::vector<float> s(static_cast<std::size_t>(k_m) * k_n);
        for (int mi = 0; mi < k_m; ++mi) {
            for (int b = 0; b < k_n; ++b) {
                s[static_cast<std::size_t>(mi) * k_n + b] =
                    (b % 11 == 0) ? neg_inf : static_cast<float>(rng.uniform(-4.0, 12.0));
            }
        }
        verify_case("batch_m8_straddle", s, k_m, k_n, static_cast<int64_t>(k_top) * k_r - 4, true);
    }
}

void test_qsa_select_topk_determinism(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_top = 512;
    constexpr int k_r = 4;
    constexpr int k_m = 8;
    constexpr int k_repeats = 10;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto canonical_score = [](float x) noexcept -> float { return x == 0.0f ? 0.0f : x; };

    auto verify_det = [&](const char* label, const std::vector<float>& scores, int n_blocks) {
        const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_r - k_m;
        DeviceArray<float> d_scores(scores);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt(k_m);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
        const std::vector<int32_t> poison(static_cast<std::size_t>(k_m) * k_top, -777);

        attn::QsaSelectTopk args{};
        args.scores = d_scores.get();
        args.m = k_m;
        args.compress_ratio = k_r;
        args.top_blocks = k_top;
        args.pos_dev = d_pos.get();
        args.max_blocks = n_blocks;
        args.selected_blocks = d_sel.get();
        args.selected_counts = d_cnt.get();

        std::vector<int32_t> run0;
        std::vector<int32_t> cnt0;
        for (int rep = 0; rep < k_repeats; ++rep) {
            d_sel.upload(poison);
            attn::qsa_select_topk(args, gpu.stream.get());
            gpu.sync();
            const auto got = d_sel.download();
            const auto cnt = d_cnt.download();
            if (rep == 0) {
                run0 = got;
                cnt0 = cnt;
            } else {
                SEPPIA_TEST_CHECK(got == run0);
                SEPPIA_TEST_CHECK(cnt == cnt0);
            }
        }

        for (int mi = 0; mi < k_m; ++mi) {
            const int n_vis = std::min(n_blocks, static_cast<int>((pos0 + mi + 1) / k_r));
            const int exp_k = std::min(n_vis, k_top);
            SEPPIA_TEST_EQ(cnt0[static_cast<std::size_t>(mi)], exp_k);
            const int32_t* const row = run0.data() + static_cast<std::size_t>(mi) * k_top;
            for (int i = 0; i < exp_k; ++i) {
                SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                if (i > 0) SEPPIA_TEST_CHECK(row[i] > row[i - 1]);
            }
            for (int i = exp_k; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], -1);

            if (mi == 0 || mi == k_m - 1) {
                std::vector<std::pair<float, int32_t>> ref;
                ref.reserve(static_cast<std::size_t>(n_vis));
                const float* const srow =
                    scores.data() + static_cast<std::size_t>(mi) * n_blocks;
                for (int b = 0; b < n_vis; ++b) {
                    ref.emplace_back(canonical_score(srow[b]), static_cast<int32_t>(b));
                }
                std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                std::vector<int32_t> ref_asc(static_cast<std::size_t>(exp_k));
                for (int i = 0; i < exp_k; ++i) {
                    ref_asc[static_cast<std::size_t>(i)] = ref[static_cast<std::size_t>(i)].second;
                }
                std::sort(ref_asc.begin(), ref_asc.end());
                SEPPIA_TEST_CHECK(std::vector<int32_t>(row, row + exp_k) == ref_asc);
            }
        }
        std::printf("  qsa_select_topk_det %-20s n=%d m=%d x%d: bit-exact ascending\n", label,
                    n_blocks, k_m, k_repeats);
    };

    for (int n : {3614, 14457, 65536}) {
        const std::size_t total = static_cast<std::size_t>(k_m) * n;
        {
            std::vector<float> s(total, 1.0f);
            for (int mi = 0; mi < k_m; ++mi) {
                for (int i = 0; i < k_top; ++i) {
                    const int idx = i * 7 + mi;
                    s[static_cast<std::size_t>(mi) * n + idx] = 32.0f;
                }
            }
            verify_det("branch_a_exact_cut", s, n);
        }
        {
            std::vector<float> s(total);
            for (std::size_t i = 0; i < total; ++i) {
                s[i] = (i % 7 == 0) ? 0.0f : static_cast<float>(rng.uniform(0.0, 16.0));
            }
            verify_det("branch_b_random", s, n);
        }
        {
            std::vector<float> s(total, -10.0f);
            for (int mi = 0; mi < k_m; ++mi) {
                const int n_vis = std::min(
                    n, static_cast<int>((static_cast<int64_t>(n) * k_r - k_m + mi + 1) / k_r));
                float* const row = s.data() + static_cast<std::size_t>(mi) * n;
                for (int i = 0; i < 300; ++i) {
                    row[i * 11 + mi] = 5.0f + 0.001f * static_cast<float>(i);
                }
                int placed = 0;
                for (int i = n_vis - 1; i >= 0 && placed < 400; --i) {
                    if (row[i] < 0.0f) {
                        row[i] = 2.25f;
                        ++placed;
                    }
                }
            }
            verify_det("branch_b_ties", s, n);
        }
        {
            std::vector<float> s(total);
            for (std::size_t i = 0; i < total; ++i) {
                const uint32_t bits =
                    0x3F800000u | (static_cast<uint32_t>(rng.next()) & 0x000FFFFFu);
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                s[i] = v;
            }
            verify_det("branch_c_overflow", s, n);
        }
        {
            std::vector<float> s(total, (n == 65536) ? neg_inf : 1.5f);
            verify_det("branch_c_all_ties", s, n);
        }
    }
}

void test_qsa_select_topk_multi_cta_parity(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_r = 4;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();

    auto bits_to_f32 = [](uint32_t u) noexcept -> float {
        float x = 0.0f;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    };

    SEPPIA_TEST_EQ(attn::qsa_select_topk_scratch_bytes(0, 512), std::size_t{0});
    SEPPIA_TEST_EQ(attn::qsa_select_topk_scratch_bytes(16, 512), std::size_t{0});
    SEPPIA_TEST_CHECK(attn::qsa_select_topk_scratch_bytes(1, 512) > 0);
    SEPPIA_TEST_CHECK(attn::qsa_select_topk_scratch_bytes(8, 512) > 0);
    SEPPIA_TEST_EQ(attn::qsa_select_topk_scratch_bytes(8, 512) % 256, std::size_t{0});
    SEPPIA_TEST_EQ(attn::qsa_index_select_scratch_bytes(512, 14500),
                   static_cast<std::size_t>(512) * 14500 * sizeof(float));
    SEPPIA_TEST_EQ(attn::qsa_index_select_scratch_bytes(16, 14500),
                   static_cast<std::size_t>(16) * 14500 * sizeof(float));
    SEPPIA_TEST_CHECK(attn::qsa_index_select_scratch_bytes(1, 14500) >=
                      static_cast<std::size_t>(14500) * sizeof(float) +
                          attn::qsa_select_topk_scratch_bytes(1, 512));
    SEPPIA_TEST_CHECK(attn::qsa_index_select_scratch_bytes(8, 14500) >=
                      static_cast<std::size_t>(8) * 14500 * sizeof(float) +
                          attn::qsa_select_topk_scratch_bytes(8, 512));

    auto verify_parity = [&](const std::vector<float>& scores, int m, int n_blocks, int top_blocks,
                             int64_t pos0, bool use_pos_dev) {
        DeviceArray<float> d_scores(scores.empty() ? std::vector<float>{0.0f} : scores);
        DeviceArray<int32_t> d_sel_ref(static_cast<std::size_t>(m) * top_blocks);
        DeviceArray<int32_t> d_cnt_ref(static_cast<std::size_t>(m));
        DeviceArray<int32_t> d_sel_multi(static_cast<std::size_t>(m) * top_blocks);
        DeviceArray<int32_t> d_cnt_multi(static_cast<std::size_t>(m));
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

        const std::vector<int32_t> poison(static_cast<std::size_t>(m) * top_blocks, -999);
        d_sel_ref.upload(poison);
        d_sel_multi.upload(poison);

        const std::size_t ws_b = attn::qsa_select_topk_scratch_bytes(m, top_blocks);
        SEPPIA_TEST_CHECK(ws_b > 0);
        DeviceArray<uint8_t> d_ws(ws_b);

        attn::QsaSelectTopk ref_args{};
        ref_args.scores = n_blocks > 0 ? d_scores.get() : nullptr;
        ref_args.m = m;
        ref_args.compress_ratio = k_r;
        ref_args.top_blocks = top_blocks;
        ref_args.pos0 = use_pos_dev ? 0 : pos0;
        ref_args.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
        ref_args.max_blocks = n_blocks;
        ref_args.selected_blocks = d_sel_ref.get();
        ref_args.selected_counts = d_cnt_ref.get();

        attn::QsaSelectTopk multi_args = ref_args;
        multi_args.selected_blocks = d_sel_multi.get();
        multi_args.selected_counts = d_cnt_multi.get();
        multi_args.topk_scratch = d_ws.get();
        multi_args.topk_scratch_bytes = ws_b;

        attn::qsa_select_topk(ref_args, gpu.stream.get());
        attn::qsa_select_topk(multi_args, gpu.stream.get());
        gpu.sync();

        const auto got_ref = d_sel_ref.download();
        const auto got_multi = d_sel_multi.download();
        const auto cnt_ref = d_cnt_ref.download();
        const auto cnt_multi = d_cnt_multi.download();

        SEPPIA_TEST_CHECK(cnt_multi == cnt_ref);
        SEPPIA_TEST_CHECK(got_multi == got_ref);

        for (int mi = 0; mi < m; ++mi) {
            const int n_vis = std::min(n_blocks, static_cast<int>((pos0 + mi + 1) / k_r));
            const int exp_k = std::min(n_vis, top_blocks);
            SEPPIA_TEST_EQ(cnt_multi[static_cast<std::size_t>(mi)], exp_k);
            const int32_t* const row =
                got_multi.data() + static_cast<std::size_t>(mi) * top_blocks;
            for (int i = 0; i < exp_k; ++i) {
                SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                if (i > 0) SEPPIA_TEST_CHECK(row[i] > row[i - 1]);
            }
            for (int i = exp_k; i < top_blocks; ++i) SEPPIA_TEST_EQ(row[i], -1);
        }
    };

    const std::array<int, 2> top_ks = {64, 512};
    const std::array<int, 6> block_ns = {32, 64, 513, 4096, 16384, 32768};
    const std::array<int, 3> batch_ms = {1, 4, 8};

    for (int top_k : top_ks) {
        for (int n : block_ns) {
            for (int m : batch_ms) {
                const int64_t pos0 = static_cast<int64_t>(n) * k_r - m;
                const std::size_t total = static_cast<std::size_t>(m) * n;

                {
                    std::vector<float> s(total);
                    for (std::size_t i = 0; i < total; ++i) {
                        if (i % 17 == 0) s[i] = -0.0f;
                        else if (i % 19 == 0) s[i] = 0.0f;
                        else s[i] = static_cast<float>(rng.uniform(-12.0, 12.0));
                    }
                    verify_parity(s, m, n, top_k, pos0, true);
                }
                {
                    std::vector<float> s(total);
                    for (std::size_t i = 0; i < total; ++i) {
                        s[i] = ((i & 1u) != 0u) ? -0.0f : 0.0f;
                    }
                    verify_parity(s, m, n, top_k, pos0, true);
                }
                {
                    std::vector<float> s(total, 1.5f);
                    verify_parity(s, m, n, top_k, pos0, false);
                }
                {
                    std::vector<float> s(total);
                    for (std::size_t i = 0; i < total; ++i) {
                        const uint64_t r = rng.next() % 100;
                        if (r == 0) s[i] = bits_to_f32(0x7FC00000u);
                        else if (r == 1) s[i] = bits_to_f32(0xFFC00000u);
                        else if (r == 2) s[i] = bits_to_f32(0x7FC00001u);
                        else if (r == 3) s[i] = bits_to_f32(0x7FC00042u);
                        else if (r == 4) s[i] = bits_to_f32(0xFFC00007u);
                        else if (r == 5) s[i] = pos_inf;
                        else if (r == 6) s[i] = neg_inf;
                        else if (r == 7) s[i] = -0.0f;
                        else if (r == 8) s[i] = 0.0f;
                        else if (r < 25) s[i] = 3.25f;
                        else s[i] = static_cast<float>(rng.uniform(-10.0, 10.0));
                    }
                    verify_parity(s, m, n, top_k, pos0, true);
                }
            }
        }
        std::printf("  qsa_select_topk_multi_cta top_k=%d n=32..32768 m=1,4,8: bit-exact\n", top_k);
    }

    for (int top_k : top_ks) {
        constexpr int k_m = 8;
        constexpr int k_max_n = 32768;
        std::vector<float> s(static_cast<std::size_t>(k_m) * k_max_n);
        for (std::size_t i = 0; i < s.size(); ++i) {
            const uint64_t r = rng.next() % 64;
            if (r == 0) s[i] = bits_to_f32(0x7FC00005u);
            else if (r == 1) s[i] = bits_to_f32(0xFFC00002u);
            else if (r == 2) s[i] = -0.0f;
            else if (r == 3) s[i] = 0.0f;
            else if (r < 12) s[i] = 4.5f;
            else s[i] = static_cast<float>(rng.uniform(-8.0, 8.0));
        }

        DeviceArray<float> d_scores(s);
        DeviceArray<int32_t> d_sel_graph(static_cast<std::size_t>(k_m) * top_k);
        DeviceArray<int32_t> d_cnt_graph(k_m);
        DeviceArray<int32_t> d_sel_ref(static_cast<std::size_t>(k_m) * top_k);
        DeviceArray<int32_t> d_cnt_ref(k_m);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(k_max_n) * k_r - k_m});
        const std::size_t ws_b = attn::qsa_select_topk_scratch_bytes(k_m, top_k);
        DeviceArray<uint8_t> d_ws(ws_b);

        attn::QsaSelectTopk multi{};
        multi.scores = d_scores.get();
        multi.m = k_m;
        multi.compress_ratio = k_r;
        multi.top_blocks = top_k;
        multi.pos_dev = d_pos.get();
        multi.max_blocks = k_max_n;
        multi.selected_blocks = d_sel_graph.get();
        multi.selected_counts = d_cnt_graph.get();
        multi.topk_scratch = d_ws.get();
        multi.topk_scratch_bytes = ws_b;

        attn::qsa_select_topk(multi, gpu.stream.get());
        gpu.sync();

        cuda::Graph graph;
        graph.capture(gpu.stream.get(), [&] { attn::qsa_select_topk(multi, gpu.stream.get()); });
        graph.instantiate(gpu.stream.get());

        const std::vector<int32_t> poison(static_cast<std::size_t>(k_m) * top_k, -555);
        const std::array<int, 8> replay_ns = {0, 32, 64, 513, 1024, 4096, 16384, 32768};
        for (int rn : replay_ns) {
            const int64_t p0 =
                (rn == 0) ? 0 : std::max<int64_t>(0, static_cast<int64_t>(rn) * k_r - k_m);
            d_pos.upload(std::vector<int64_t>{p0});
            d_sel_graph.upload(poison);
            d_sel_ref.upload(poison);

            graph.launch(gpu.stream.get());

            attn::QsaSelectTopk ref = multi;
            ref.selected_blocks = d_sel_ref.get();
            ref.selected_counts = d_cnt_ref.get();
            ref.topk_scratch = nullptr;
            ref.topk_scratch_bytes = 0;
            attn::qsa_select_topk(ref, gpu.stream.get());
            gpu.sync();

            SEPPIA_TEST_CHECK(d_cnt_graph.download() == d_cnt_ref.download());
            SEPPIA_TEST_CHECK(d_sel_graph.download() == d_sel_ref.download());
        }
        std::printf("  qsa_select_topk_multi_cta_graph top_k=%d m=%d replay=0..32768: bit-exact\n",
                    top_k, k_m);
    }

    {
        constexpr int k_max_blocks = 32768;
        constexpr int k_hint_blocks = 8192;
        constexpr int k_vis_blocks = 4096;
        constexpr int k_budget = 2048;
        constexpr int k_top = k_budget / k_qsa_r;

        const std::vector<float> pool_f32 =
            randn(rng, static_cast<std::size_t>(k_max_blocks) * k_qsa_d, 0.7);
        std::vector<uint8_t> pool_fp8(pool_f32.size());
        for (std::size_t i = 0; i < pool_f32.size(); ++i) pool_fp8[i] = f32_to_e4m3(pool_f32[i]);
        DeviceArray<uint8_t> d_pool(pool_fp8);

        for (int m_batch : {1, 8}) {
            const auto q_idx =
                randn_bf16(rng, static_cast<std::size_t>(m_batch) * k_qsa_hq * k_qsa_d, 0.7);
            DeviceArray<uint16_t> d_q(to_bf16(q_idx));
            const int64_t pos0 = static_cast<int64_t>(k_vis_blocks) * k_qsa_r - m_batch;
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

            const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m_batch, k_max_blocks);
            DeviceArray<uint8_t> d_ws(ws_b);
            DeviceArray<int32_t> d_sel_full(static_cast<std::size_t>(m_batch) * k_top);
            DeviceArray<int32_t> d_cnt_full(m_batch);
            DeviceArray<int32_t> d_sel_hint(static_cast<std::size_t>(m_batch) * k_top);
            DeviceArray<int32_t> d_cnt_hint(m_batch);

            attn::QsaIndexSelect sel_full{};
            sel_full.q_idx = d_q.get();
            sel_full.k_pool_fp8 = d_pool.get();
            sel_full.m = m_batch;
            sel_full.q_heads = k_qsa_hq;
            sel_full.head_dim = k_qsa_d;
            sel_full.compress_ratio = k_qsa_r;
            sel_full.budget_tokens = k_budget;
            sel_full.pos_dev = d_pos.get();
            sel_full.max_blocks = k_max_blocks;
            sel_full.scratch = d_ws.get();
            sel_full.scratch_bytes = ws_b;
            sel_full.selected_blocks = d_sel_full.get();
            sel_full.selected_counts = d_cnt_full.get();

            attn::QsaIndexSelect sel_hint = sel_full;
            sel_hint.selected_blocks = d_sel_hint.get();
            sel_hint.selected_counts = d_cnt_hint.get();
            sel_hint.max_blocks_hint = k_hint_blocks;

            attn::qsa_index_select(sel_full, gpu.stream.get());
            attn::qsa_index_select(sel_hint, gpu.stream.get());
            gpu.sync();

            SEPPIA_TEST_CHECK(d_cnt_hint.download() == d_cnt_full.download());
            SEPPIA_TEST_CHECK(d_sel_hint.download() == d_sel_full.download());

            cuda::Graph g_hint;
            g_hint.capture(gpu.stream.get(),
                           [&] { attn::qsa_index_select(sel_hint, gpu.stream.get()); });
            g_hint.instantiate(gpu.stream.get());
            d_sel_hint.upload(std::vector<int32_t>(static_cast<std::size_t>(m_batch) * k_top, -9));
            g_hint.launch(gpu.stream.get());
            gpu.sync();

            SEPPIA_TEST_CHECK(d_cnt_hint.download() == d_cnt_full.download());
            SEPPIA_TEST_CHECK(d_sel_hint.download() == d_sel_full.download());
        }
        std::printf("  qsa_index_select max_blocks_hint=%d/%d (m=1,8 eager+graph): bit-exact\n",
                    k_hint_blocks, k_max_blocks);
    }
}

void test_gqa_prefill_sparse_1w_parity(const GpuContext& gpu, uint64_t seed) {
    auto run_case = [&](kv::Format fmt, int kv_len, int pos0, int tokens, int budget,
                        int compress_ratio, int q_heads, int kv_heads, bool with_gate,
                        bool interleaved_gate, bool inject_invalid, bool check_decode,
                        uint64_t cseed) {
        Rng rng(cseed);
        const attn::GqaShape shape{.q_heads = q_heads, .kv_heads = kv_heads, .head_dim = k_d};
        const int top_blocks = budget / compress_ratio;
        const int gate_hs = interleaved_gate ? (2 * k_d) : k_d;
        const int gate_rs = q_heads * gate_hs;

        const auto k_all =
            randn_bf16(rng, static_cast<std::size_t>(kv_len) * kv_heads * k_d, 0.5);
        const auto v_all =
            randn_bf16(rng, static_cast<std::size_t>(kv_len) * kv_heads * k_d, 0.5);
        const auto q_pre =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * q_heads * k_d, 0.5);
        std::vector<float> gate_buf;
        if (with_gate) {
            gate_buf = randn_bf16(rng, static_cast<std::size_t>(tokens) * gate_rs, 1.0);
        }

        std::vector<int32_t> sel_blocks(static_cast<std::size_t>(tokens) * top_blocks, -1);
        std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(tokens));
        for (int qi = 0; qi < tokens; ++qi) {
            const int ctx_qi = std::min(pos0 + qi + 1, kv_len);
            const int n_pool = ctx_qi / compress_ratio;
            int32_t* const row = sel_blocks.data() + static_cast<std::size_t>(qi) * top_blocks;
            const int n_valid =
                std::min(n_pool, inject_invalid ? std::max(1, top_blocks - 6) : top_blocks);
            std::vector<int32_t> pool(static_cast<std::size_t>(n_pool));
            std::iota(pool.begin(), pool.end(), 0);
            for (int j = 0; j < n_valid; ++j) {
                const std::size_t pick =
                    static_cast<std::size_t>(j) +
                    static_cast<std::size_t>(rng.next() % static_cast<uint64_t>(n_pool - j));
                std::swap(pool[static_cast<std::size_t>(j)], pool[pick]);
            }
            std::vector<int32_t> chosen(pool.begin(),
                                        pool.begin() + static_cast<std::ptrdiff_t>(n_valid));
            if (!inject_invalid) std::sort(chosen.begin(), chosen.end());
            for (int j = 0; j < n_valid; ++j) row[j] = chosen[static_cast<std::size_t>(j)];
            if (inject_invalid && n_valid < top_blocks) {
                int j = n_valid;
                if (j < top_blocks) row[j++] = -1;
                if (j < top_blocks) row[j++] = n_pool;
                if (j < top_blocks) row[j++] = n_pool + 3;
                while (j < top_blocks) row[j++] = -1;
                std::vector<int32_t> row_vec(row, row + top_blocks);
                shuffle_i32(rng, row_vec);
                std::copy(row_vec.begin(), row_vec.end(), row);
            }

            if (ctx_qi <= budget) {
                sparse_keys[static_cast<std::size_t>(qi)].resize(static_cast<std::size_t>(ctx_qi));
                std::iota(sparse_keys[static_cast<std::size_t>(qi)].begin(),
                          sparse_keys[static_cast<std::size_t>(qi)].end(), 0);
            } else {
                for (int j = 0; j < top_blocks; ++j) {
                    const int blk = row[j];
                    if (blk >= 0 && blk < n_pool) {
                        for (int r = 0; r < compress_ratio; ++r) {
                            sparse_keys[static_cast<std::size_t>(qi)].push_back(
                                blk * compress_ratio + r);
                        }
                    }
                }
                for (int t = n_pool * compress_ratio; t < ctx_qi; ++t) {
                    sparse_keys[static_cast<std::size_t>(qi)].push_back(t);
                }
            }
        }

        DeviceArray<uint16_t> d_k(to_bf16(k_all));
        DeviceArray<uint16_t> d_v(to_bf16(v_all));
        DeviceArray<uint16_t> d_q(to_bf16(q_pre));
        DeviceArray<uint16_t> d_gate(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{});
        DeviceArray<int32_t> d_sel(sel_blocks);
        DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(tokens) * q_heads * k_d);

        PackedKv kv_buf(fmt, kv_len, kv_heads, k_d);
        constexpr int k_pack_chunk = 4096;
        for (int off = 0; off < kv_len; off += k_pack_chunk) {
            const int n = std::min(k_pack_chunk, kv_len - off);
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = d_k.get() + static_cast<std::size_t>(off) * kv_heads * k_d;
            pk.v = d_v.get() + static_cast<std::size_t>(off) * kv_heads * k_d;
            pk.tokens = n;
            pk.pos0 = off;
            pk.shape = shape;
            kv_buf.bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());
        }

        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = with_gate ? (d_gate.get() + (interleaved_gate ? k_d : 0)) : nullptr;
        pre.gate_head_stride = with_gate ? gate_hs : 0;
        pre.gate_row_stride = with_gate ? gate_rs : 0;
        pre.format = fmt;
        kv_buf.bind(pre);
        pre.tokens = tokens;
        pre.pos0 = pos0;
        pre.kv_len = kv_len;
        pre.selected_blocks = d_sel.get();
        pre.top_blocks = top_blocks;
        pre.compress_ratio = compress_ratio;
        pre.budget_tokens = budget;
        pre.out = d_out_pre.get();
        pre.shape = shape;
        attn::gqa_prefill(pre, gpu.stream.get());

        const std::size_t ws_b =
            kv::is_sealed(fmt) ? attn::gqa_prefill_scratch_bytes(fmt, kv_len, shape) : 0;
        DeviceArray<uint8_t> d_ws(ws_b);
        DeviceArray<uint16_t> d_out_ws(
            kv::is_sealed(fmt) ? (static_cast<std::size_t>(tokens) * q_heads * k_d) : 0);
        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_CHECK(ws_b > 0);
            pre.scratch = d_ws.get();
            pre.scratch_bytes = ws_b;
            pre.out = d_out_ws.get();
            attn::gqa_prefill(pre, gpu.stream.get());
        }

        const int m_dec = std::min(tokens, 8);
        const std::size_t dec_ws_b =
            check_decode ? attn::gqa_decode_scratch_bytes(m_dec, shape) : 0;
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
        DeviceArray<uint16_t> d_out_dec(
            check_decode ? (static_cast<std::size_t>(m_dec) * q_heads * k_d) : 0);
        if (check_decode) {
            attn::GqaDecode dec{};
            dec.q = d_q.get() + static_cast<std::size_t>(tokens - m_dec) * q_heads * k_d;
            dec.gate = with_gate
                           ? (d_gate.get() + static_cast<std::size_t>(tokens - m_dec) * gate_rs +
                              (interleaved_gate ? k_d : 0))
                           : nullptr;
            dec.gate_head_stride = with_gate ? gate_hs : 0;
            dec.gate_row_stride = with_gate ? gate_rs : 0;
            dec.m = m_dec;
            dec.format = fmt;
            kv_buf.bind(dec);
            dec.pos0 = pos0 + tokens - m_dec;
            dec.max_ctx_tokens = kv_len;
            dec.selected_blocks =
                d_sel.get() + static_cast<std::size_t>(tokens - m_dec) * top_blocks;
            dec.top_blocks = top_blocks;
            dec.compress_ratio = compress_ratio;
            dec.budget_tokens = budget;
            dec.scratch = d_dec_ws.get();
            dec.scratch_bytes = dec_ws_b;
            dec.out = d_out_dec.get();
            dec.shape = shape;
            attn::gqa_decode(dec, gpu.stream.get());
        }
        gpu.sync();

        if (kv::is_sealed(fmt)) {
            SEPPIA_TEST_CHECK(d_out_pre.download() == d_out_ws.download());
        }

        std::vector<float> gate_slice;
        if (with_gate) {
            gate_slice.assign(gate_buf.begin() + (interleaved_gate ? k_d : 0), gate_buf.end());
        }
        const auto ref = cpu_gqa_ref(q_pre, k_all, v_all, with_gate ? &gate_slice : nullptr,
                                     gate_hs, gate_rs, tokens, pos0, q_heads, kv_heads, k_d,
                                     &sparse_keys);
        const auto got_pre = bf16_download(d_out_pre);
        const double rel = rel_l2_err(got_pre, ref);
        const double cos = cosine_sim(got_pre, ref);
        if (fmt == kv::Format::bf16) {
            SEPPIA_TEST_CHECK(rel < 5e-3);
            SEPPIA_TEST_CHECK(cos > 0.99999);
        } else {
            check_gqa_accuracy(fmt, rel, cos);
        }

        double pre_dec_diff = 0.0;
        if (check_decode) {
            const auto got_dec = bf16_download(d_out_dec);
            const std::vector<float> pre_tail(
                got_pre.begin() + static_cast<std::ptrdiff_t>(tokens - m_dec) * q_heads * k_d,
                got_pre.end());
            pre_dec_diff = max_abs_diff_f32(pre_tail, got_dec);
            SEPPIA_TEST_CHECK(pre_dec_diff < 2e-3);
        }
        std::printf(
            "  gqa_sparse_1w_%s kv=%d T=%d r=%d gqa=%d gate=%d inv=%d: rel=%.5f cos=%.6f "
            "pre_vs_dec=%.5f\n",
            std::string(kv::name_of(fmt)).c_str(), kv_len, tokens, compress_ratio,
            q_heads / kv_heads, with_gate ? (interleaved_gate ? 2 : 1) : 0,
            inject_invalid ? 1 : 0, rel, cos, pre_dec_diff);
    };

    run_case(kv::Format::bf16, 2056, 2040, 16, 2048, 4, k_hq, k_hkv, true, true, true, true,
             seed + 1);
    run_case(kv::Format::bf16, 4096, 4081, 15, 2048, 4, k_hq, k_hkv, false, false, true, true,
             seed + 2);
    run_case(kv::Format::bf16, 4099, 4083, 16, 2048, 4, k_hq, k_hkv, true, false, false, true,
             seed + 3);
    run_case(kv::Format::bf16, 20480, 20464, 16, 2048, 4, k_hq, k_hkv, true, true, true, true,
             seed + 4);
    run_case(kv::Format::bf16, 2056, 2048, 8, 260, 4, 24, 2, true, false, true, true, seed + 5);
    run_case(kv::Format::bf16, 2055, 2047, 8, 512, 2, k_hq, k_hkv, true, true, true, true,
             seed + 6);

    run_case(kv::Format::seal42, 2056, 2040, 16, 2048, 4, k_hq, k_hkv, true, true, true, true,
             seed + 11);
    run_case(kv::Format::seal42, 4096, 4080, 16, 2048, 4, k_hq, k_hkv, false, false, false, true,
             seed + 12);
    run_case(kv::Format::seal42, 20480, 20464, 16, 2048, 4, k_hq, k_hkv, true, false, true, true,
             seed + 13);
    run_case(kv::Format::seal42, 2055, 2047, 8, 512, 2, k_hq, k_hkv, true, false, false, true,
             seed + 14);
}

void test_gqa_seal4_extreme_v_scale(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_ctx = 600;
    constexpr int k_budget = 256;
    constexpr int k_top = k_budget / k_qsa_r;

    for (double v_scale : {1e-4, 1e3}) {
        const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5);
        const auto v_all =
            randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.5 * v_scale);
        DeviceArray<uint16_t> d_k(to_bf16(k_all));
        DeviceArray<uint16_t> d_v(to_bf16(v_all));
        PackedKv kv_buf(kv::Format::seal4, k_ctx, k_hkv, k_d);
        kv_buf.pack_all(gpu, kv::Format::seal4, d_k.get(), d_v.get(), k_ctx, shape);

        for (int m : {1, 4, 8}) {
            const int dec_pos0 = k_ctx - m;
            const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);
            DeviceArray<uint16_t> d_q(to_bf16(q_dec));
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * k_hq * k_d);
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shape);
            DeviceArray<uint8_t> d_sc(sc_b);

            attn::GqaDecode dec{};
            dec.q = d_q.get();
            dec.m = m;
            dec.format = kv::Format::seal4;
            kv_buf.bind(dec);
            dec.pos0 = dec_pos0;
            dec.max_ctx_tokens = k_ctx;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_out.get();
            dec.shape = shape;
            attn::gqa_decode(dec, gpu.stream.get());
            gpu.sync();

            const auto got = bf16_download(d_out);
            for (float x : got) SEPPIA_TEST_CHECK(std::isfinite(x));
            const auto ref = cpu_gqa_ref(q_dec, k_all, v_all, nullptr, k_d, k_hq * k_d, m, dec_pos0,
                                         k_hq, k_hkv, k_d, nullptr);
            const double rel = rel_l2_err(got, ref);
            const double cos = cosine_sim(got, ref);
            check_gqa_accuracy(kv::Format::seal4, rel, cos);

            if (m == 1 || m == 8) {
                std::vector<int32_t> sel(static_cast<std::size_t>(m) * k_top, -1);
                std::vector<std::vector<int>> ref_keys(static_cast<std::size_t>(m));
                for (int mi = 0; mi < m; ++mi) {
                    const int ctx_mi = dec_pos0 + mi + 1;
                    const int n_pool = ctx_mi / k_qsa_r;
                    std::vector<int32_t> chosen;
                    chosen.reserve(k_top);
                    for (int j = 0; j < k_top; ++j) {
                        chosen.push_back((j * 2 + (mi & 1)) % n_pool);
                    }
                    std::sort(chosen.begin(), chosen.end());
                    chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
                    for (int j = 0; j < static_cast<int>(chosen.size()); ++j) {
                        sel[static_cast<std::size_t>(mi) * k_top + j] = chosen[static_cast<std::size_t>(j)];
                        for (int r = 0; r < k_qsa_r; ++r) {
                            ref_keys[static_cast<std::size_t>(mi)].push_back(
                                chosen[static_cast<std::size_t>(j)] * k_qsa_r + r);
                        }
                    }
                    for (int t = n_pool * k_qsa_r; t < ctx_mi; ++t) {
                        ref_keys[static_cast<std::size_t>(mi)].push_back(t);
                    }
                }
                DeviceArray<int32_t> d_sel(sel);
                const std::size_t u_b = attn::gqa_sparse_union_scratch_bytes(m, k_top);
                DeviceArray<uint8_t> d_u(u_b > 0 ? u_b : 256);
                DeviceArray<uint16_t> d_out_sp(static_cast<std::size_t>(m) * k_hq * k_d);

                attn::GqaDecode dec_sp = dec;
                dec_sp.selected_blocks = d_sel.get();
                dec_sp.top_blocks = k_top;
                dec_sp.compress_ratio = k_qsa_r;
                dec_sp.budget_tokens = k_budget;
                dec_sp.sparse_union_scratch = u_b > 0 ? d_u.get() : nullptr;
                dec_sp.sparse_union_scratch_bytes = u_b;
                dec_sp.out = d_out_sp.get();
                attn::gqa_decode(dec_sp, gpu.stream.get());
                gpu.sync();

                const auto got_sp = bf16_download(d_out_sp);
                for (float x : got_sp) SEPPIA_TEST_CHECK(std::isfinite(x));
                const auto ref_sp = cpu_gqa_ref(q_dec, k_all, v_all, nullptr, k_d, k_hq * k_d, m,
                                                dec_pos0, k_hq, k_hkv, k_d, &ref_keys);
                const double rel_sp = rel_l2_err(got_sp, ref_sp);
                const double cos_sp = cosine_sim(got_sp, ref_sp);
                check_gqa_accuracy(kv::Format::seal4, rel_sp, cos_sp);
            }
        }
        std::printf("  gqa_seal4_extreme_v v_scale=%.0e ctx=%d m=1,4,8 (dense+sparse): ok\n",
                    v_scale, k_ctx);
    }
}

void test_gqa_seal4_batched_parity(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_b = 4;
    constexpr int k_budget = 2048;
    constexpr int k_top = k_budget / k_qsa_r;
    const std::array<int, k_b> lane_ctxs = {2400, 300, 512, 2052};
    const int max_ctx = 2400;

    std::vector<std::unique_ptr<PackedKv>> kvs;
    std::vector<attn::AttnSlotPointers> h_slots(k_b);
    for (int b = 0; b < k_b; ++b) {
        const auto k_h = randn_bf16(rng, static_cast<std::size_t>(lane_ctxs[b]) * k_hkv * k_d, 0.5);
        const auto v_h = randn_bf16(rng, static_cast<std::size_t>(lane_ctxs[b]) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> d_k(to_bf16(k_h));
        DeviceArray<uint16_t> d_v(to_bf16(v_h));
        kvs.push_back(std::make_unique<PackedKv>(kv::Format::seal4, lane_ctxs[b], k_hkv, k_d));
        kvs.back()->pack_all(gpu, kv::Format::seal4, d_k.get(), d_v.get(), lane_ctxs[b], shape);
        gpu.sync();
        h_slots[static_cast<std::size_t>(b)].k_cache = kvs.back()->k_cache;
        h_slots[static_cast<std::size_t>(b)].v_cache = kvs.back()->v_cache;
        h_slots[static_cast<std::size_t>(b)].aux_cache = kvs.back()->aux_cache;
        h_slots[static_cast<std::size_t>(b)].k_sink = kvs.back()->k_sink;
        h_slots[static_cast<std::size_t>(b)].v_sink = kvs.back()->v_sink;
        h_slots[static_cast<std::size_t>(b)].k_win = kvs.back()->k_win;
        h_slots[static_cast<std::size_t>(b)].v_win = kvs.back()->v_win;
    }
    DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);
    attn::gqa_warmup_smem_attributes(kv::Format::seal4, shape);

    for (int m_stride : {1, 4, 8}) {
        const auto q_all =
            randn_bf16(rng, static_cast<std::size_t>(k_b) * m_stride * k_hq * k_d, 0.5);
        const auto gate_all =
            randn_bf16(rng, static_cast<std::size_t>(k_b) * m_stride * k_hq * k_d, 1.0);
        DeviceArray<uint16_t> d_q(to_bf16(q_all));
        DeviceArray<uint16_t> d_gate(to_bf16(gate_all));

        std::vector<attn::AttnLaneControl> h_lanes(k_b);
        std::vector<int32_t> h_sel(static_cast<std::size_t>(k_b) * m_stride * k_top, -1);
        for (int b = 0; b < k_b; ++b) {
            auto& ctrl = h_lanes[static_cast<std::size_t>(b)];
            ctrl.phys_slot = b;
            ctrl.active = (b == 2) ? 0 : 1;
            ctrl.m_valid = (b == 1) ? std::max(1, m_stride - 2) : m_stride;
            ctrl.pos0 = lane_ctxs[b] - ctrl.m_valid;
            ctrl.eff_splits = (b == 3) ? 2 : 0;
            if (ctrl.active != 0) {
                for (int mi = 0; mi < ctrl.m_valid; ++mi) {
                    const int n_pool = static_cast<int>(ctrl.pos0 + mi + 1) / k_qsa_r;
                    std::vector<int32_t> uniq;
                    uniq.reserve(static_cast<std::size_t>(std::min(n_pool, k_top)));
                    for (int j = 0; j < n_pool && static_cast<int>(uniq.size()) < k_top; ++j) {
                        const int32_t blk = static_cast<int32_t>((j * 3 + b + mi) % n_pool);
                        uniq.push_back(blk);
                    }
                    std::sort(uniq.begin(), uniq.end());
                    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
                    int32_t* const row =
                        h_sel.data() + static_cast<std::size_t>(b * m_stride + mi) * k_top;
                    for (std::size_t j = 0; j < uniq.size(); ++j) row[j] = uniq[j];
                }
            }
        }
        DeviceArray<attn::AttnLaneControl> d_lanes(h_lanes);
        DeviceArray<int32_t> d_sel(h_sel);

        const std::size_t batch_sc_b = attn::gqa_batch_decode_scratch_bytes(k_b, m_stride, shape);
        const std::size_t single_sc_b = attn::gqa_decode_scratch_bytes(m_stride, shape);
        const std::size_t batch_u_b =
            attn::gqa_batch_sparse_union_scratch_bytes(k_b, m_stride, k_top);
        const std::size_t single_u_b = attn::gqa_sparse_union_scratch_bytes(m_stride, k_top);
        DeviceArray<uint8_t> d_batch_sc(batch_sc_b);
        DeviceArray<uint8_t> d_single_sc(single_sc_b);
        DeviceArray<uint8_t> d_batch_u(batch_u_b > 0 ? batch_u_b : 256);
        DeviceArray<uint8_t> d_single_u(single_u_b > 0 ? single_u_b : 256);

        for (bool sparse : {false, true}) {
            for (int force_splits : {0, 1}) {
                DeviceArray<uint16_t> d_out_batched(
                    static_cast<std::size_t>(k_b) * m_stride * k_hq * k_d);
                DeviceArray<uint16_t> d_out_ref(
                    static_cast<std::size_t>(k_b) * m_stride * k_hq * k_d);
                CUDA_CHECK(cudaMemsetAsync(d_out_batched.get(), 0x5A, d_out_batched.bytes(),
                                           gpu.stream.get()));
                CUDA_CHECK(cudaMemsetAsync(d_out_ref.get(), 0, d_out_ref.bytes(), gpu.stream.get()));

                attn::GqaDecodeBatched bd{};
                bd.q = d_q.get();
                bd.gate = d_gate.get();
                bd.b_bucket = k_b;
                bd.m_stride = m_stride;
                bd.format = kv::Format::seal4;
                bd.lanes_dev = d_lanes.get();
                bd.slots_dev = d_slots.get();
                bd.max_ctx_tokens = max_ctx;
                bd.sparse_qsa = sparse;
                bd.selected_blocks = sparse ? d_sel.get() : nullptr;
                bd.top_blocks = sparse ? k_top : 0;
                bd.compress_ratio = k_qsa_r;
                bd.budget_tokens = k_budget;
                bd.max_splits = force_splits;
                bd.scratch = d_batch_sc.get();
                bd.scratch_bytes = batch_sc_b;
                bd.out = d_out_batched.get();
                bd.shape = shape;
                bd.sparse_union_scratch = (sparse && batch_u_b > 0) ? d_batch_u.get() : nullptr;
                bd.sparse_union_scratch_bytes = sparse ? batch_u_b : 0;
                attn::gqa_decode_batched(bd, gpu.stream.get());

                for (int b = 0; b < k_b; ++b) {
                    const auto& ctrl = h_lanes[static_cast<std::size_t>(b)];
                    if (ctrl.active == 0) continue;
                    attn::GqaDecode sd{};
                    sd.q = d_q.get() + static_cast<std::size_t>(b * m_stride) * k_hq * k_d;
                    sd.gate = d_gate.get() + static_cast<std::size_t>(b * m_stride) * k_hq * k_d;
                    sd.m = ctrl.m_valid;
                    sd.format = kv::Format::seal4;
                    kvs[static_cast<std::size_t>(b)]->bind(sd);
                    sd.pos0 = ctrl.pos0;
                    sd.max_ctx_tokens = lane_ctxs[b];
                    sd.selected_blocks =
                        sparse ? (d_sel.get() + static_cast<std::size_t>(b * m_stride) * k_top)
                               : nullptr;
                    sd.top_blocks = sparse ? k_top : 0;
                    sd.compress_ratio = k_qsa_r;
                    sd.budget_tokens = k_budget;
                    sd.scratch = d_single_sc.get();
                    sd.scratch_bytes = single_sc_b;
                    sd.out = d_out_ref.get() + static_cast<std::size_t>(b * m_stride) * k_hq * k_d;
                    sd.shape = shape;
                    const std::size_t su_b =
                        sparse ? attn::gqa_sparse_union_scratch_bytes(ctrl.m_valid, k_top) : 0;
                    sd.sparse_union_scratch = (sparse && su_b > 0) ? d_single_u.get() : nullptr;
                    sd.sparse_union_scratch_bytes = su_b;
                    attn::gqa_decode(sd, gpu.stream.get());
                }
                gpu.sync();

                const auto got_b = bf16_download(d_out_batched);
                const auto got_r = bf16_download(d_out_ref);
                const double diff = max_abs_diff_f32(got_b, got_r);
                SEPPIA_TEST_CHECK(diff < 2e-3);
            }
        }
        std::printf("  gqa_seal4_batched_parity B=%d m_stride=%d (dense+sparse, split+single): exact\n",
                    k_b, m_stride);
    }
}

void test_qsa_index_select_parity_and_adversarial(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_r = k_qsa_r;

    for (int q_heads : {4, 8, 12}) {
        for (int top_blocks : {64, 200, 512}) {
            const int budget = top_blocks * k_r;
            const std::array<int, 4> n_list = {
                std::max(32, top_blocks - 4),
                top_blocks * 2 + 2,
                top_blocks * 2 + 128,
                8192,
            };
            for (int n_blocks : n_list) {
                const auto pool_f32 =
                    randn(rng, static_cast<std::size_t>(n_blocks) * k_qsa_d, 0.7);
                std::vector<uint8_t> pool_fp8(pool_f32.size());
                for (std::size_t i = 0; i < pool_f32.size(); ++i) {
                    pool_fp8[i] = f32_to_e4m3(pool_f32[i]);
                }
                DeviceArray<uint8_t> d_pool(pool_fp8);

                for (int m = 1; m <= 8; ++m) {
                    if (q_heads != 4 && m != 1 && m != 3 && m != 5 && m != 8) continue;
                    const auto q_idx =
                        randn_bf16(rng, static_cast<std::size_t>(m) * q_heads * k_qsa_d, 0.7);
                    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
                    const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_r - m;
                    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

                    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
                    DeviceArray<uint8_t> d_ws(ws_b);
                    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * top_blocks);
                    DeviceArray<int32_t> d_cnt(m);

                    attn::QsaIndexSelect sel{};
                    sel.q_idx = d_q.get();
                    sel.k_pool_fp8 = d_pool.get();
                    sel.m = m;
                    sel.q_heads = q_heads;
                    sel.head_dim = k_qsa_d;
                    sel.compress_ratio = k_r;
                    sel.budget_tokens = budget;
                    sel.pos_dev = d_pos.get();
                    sel.max_blocks = n_blocks;
                    sel.scratch = d_ws.get();
                    sel.scratch_bytes = ws_b;
                    sel.selected_blocks = d_sel.get();
                    sel.selected_counts = d_cnt.get();
                    attn::qsa_index_select(sel, gpu.stream.get());

                    const std::size_t ws1_b = attn::qsa_index_select_scratch_bytes(1, n_blocks);
                    DeviceArray<uint8_t> d_ws1(ws1_b);
                    DeviceArray<int32_t> d_sel1(static_cast<std::size_t>(m) * top_blocks);
                    DeviceArray<int32_t> d_cnt1(m);
                    for (int mi = 0; mi < m; ++mi) {
                        attn::QsaIndexSelect s1 = sel;
                        s1.q_idx = d_q.get() + static_cast<std::size_t>(mi) * q_heads * k_qsa_d;
                        s1.m = 1;
                        s1.pos0 = pos0 + mi;
                        s1.pos_dev = nullptr;
                        s1.scratch = d_ws1.get();
                        s1.scratch_bytes = ws1_b;
                        s1.selected_blocks =
                            d_sel1.get() + static_cast<std::size_t>(mi) * top_blocks;
                        s1.selected_counts = d_cnt1.get() + mi;
                        attn::qsa_index_select(s1, gpu.stream.get());
                    }
                    gpu.sync();

                    const auto got = d_sel.download();
                    const auto got1 = d_sel1.download();
                    const auto cnt = d_cnt.download();
                    const auto cnt1 = d_cnt1.download();
                    SEPPIA_TEST_CHECK(cnt == cnt1);
                    SEPPIA_TEST_CHECK(got == got1);

                    for (int mi = 0; mi < m; ++mi) {
                        const int n_vis = std::min(n_blocks, static_cast<int>((pos0 + mi + 1) / k_r));
                        const int exp_k = std::min(n_vis, top_blocks);
                        SEPPIA_TEST_EQ(cnt[static_cast<std::size_t>(mi)], exp_k);
                        const int32_t* const row =
                            got.data() + static_cast<std::size_t>(mi) * top_blocks;
                        for (int i = 0; i < exp_k; ++i) {
                            SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                            if (i > 0) SEPPIA_TEST_CHECK(row[i] > row[i - 1]);
                        }
                        for (int i = exp_k; i < top_blocks; ++i) SEPPIA_TEST_EQ(row[i], -1);
                    }
                }
            }
        }
        std::printf("  qsa_select_parity q_heads=%d top=64,200,512 m=1..8: bit-exact\n", q_heads);
    }

    {
        constexpr int k_max_n = 16384;
        constexpr int k_top = 512;
        constexpr int k_budget = k_top * k_r;
        constexpr int k_m = 8;
        std::vector<uint8_t> mono_pool(static_cast<std::size_t>(k_max_n) * k_qsa_d, 0);
        const uint8_t e4m3_one = f32_to_e4m3(1.0f);
        for (int b = 0; b < k_max_n; ++b) {
            for (int bit = 0; bit < 14; ++bit) {
                if (((b >> bit) & 1) != 0) {
                    mono_pool[static_cast<std::size_t>(b) * k_qsa_d + bit] = e4m3_one;
                }
            }
        }
        std::vector<float> mono_q(static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.0f);
        for (int mi = 0; mi < k_m; ++mi) {
            for (int h = 0; h < k_qsa_hq; ++h) {
                for (int bit = 0; bit < 14; ++bit) {
                    mono_q[(static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d + bit] =
                        static_cast<float>(1 << bit);
                }
            }
        }
        DeviceArray<uint8_t> d_mono_pool(mono_pool);
        DeviceArray<uint16_t> d_mono_q(to_bf16(mono_q));
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(k_max_n) * k_r - k_m});
        const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_max_n);
        DeviceArray<uint8_t> d_ws(ws_b);
        DeviceArray<int32_t> d_sel_g(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt_g(k_m);
        DeviceArray<int32_t> d_sel_e(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt_e(k_m);

        attn::QsaIndexSelect sel_g{};
        sel_g.q_idx = d_mono_q.get();
        sel_g.k_pool_fp8 = d_mono_pool.get();
        sel_g.m = k_m;
        sel_g.q_heads = k_qsa_hq;
        sel_g.head_dim = k_qsa_d;
        sel_g.compress_ratio = k_r;
        sel_g.budget_tokens = k_budget;
        sel_g.pos_dev = d_pos.get();
        sel_g.max_blocks = k_max_n;
        sel_g.scratch = d_ws.get();
        sel_g.scratch_bytes = ws_b;
        sel_g.selected_blocks = d_sel_g.get();
        sel_g.selected_counts = d_cnt_g.get();

        cuda::Graph graph;
        graph.capture(gpu.stream.get(), [&] { attn::qsa_index_select(sel_g, gpu.stream.get()); });
        graph.instantiate(gpu.stream.get());

        const std::array<int, 8> replay_ns = {128, 511, 513, 1025, 1027, 2050, 8192, k_max_n};
        for (int rn : replay_ns) {
            const int64_t p0 = static_cast<int64_t>(rn) * k_r - k_m;
            d_pos.upload(std::vector<int64_t>{p0});
            graph.launch(gpu.stream.get());

            attn::QsaIndexSelect sel_e = sel_g;
            sel_e.pos0 = p0;
            sel_e.pos_dev = nullptr;
            sel_e.selected_blocks = d_sel_e.get();
            sel_e.selected_counts = d_cnt_e.get();
            attn::qsa_index_select(sel_e, gpu.stream.get());
            gpu.sync();

            const auto got_g = d_sel_g.download();
            const auto got_e = d_sel_e.download();
            const auto cnt_g = d_cnt_g.download();
            const auto cnt_e = d_cnt_e.download();
            SEPPIA_TEST_CHECK(cnt_g == cnt_e);
            SEPPIA_TEST_CHECK(got_g == got_e);

            for (int mi = 0; mi < k_m; ++mi) {
                const int n_vis = static_cast<int>((p0 + mi + 1) / k_r);
                const int exp_k = std::min(n_vis, k_top);
                SEPPIA_TEST_EQ(cnt_g[static_cast<std::size_t>(mi)], exp_k);
                const int first_win = (n_vis > k_top) ? (n_vis - k_top) : 0;
                const int32_t* const row = got_g.data() + static_cast<std::size_t>(mi) * k_top;
                for (int i = 0; i < exp_k; ++i) SEPPIA_TEST_EQ(row[i], first_win + i);
                for (int i = exp_k; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], -1);
            }
        }

        constexpr int k_b = 4;
        std::vector<attn::AttnSlotPointers> h_slots(k_b);
        for (int b = 0; b < k_b; ++b) {
            h_slots[static_cast<std::size_t>(b)].qsa_pool_fp8 = d_mono_pool.get();
        }
        DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);
        std::vector<float> q_b_h(static_cast<std::size_t>(k_b) * k_m * k_qsa_hq * k_qsa_d, 0.0f);
        for (int b = 0; b < k_b; ++b) {
            std::memcpy(q_b_h.data() + static_cast<std::size_t>(b) * mono_q.size(), mono_q.data(),
                        mono_q.size() * sizeof(float));
        }
        DeviceArray<uint16_t> d_q_b(to_bf16(q_b_h));
        const std::array<int, k_b> lane_ns = {k_max_n, 513, 200, 2050};
        std::vector<attn::AttnLaneControl> h_lanes(k_b);
        for (int b = 0; b < k_b; ++b) {
            auto& ctrl = h_lanes[static_cast<std::size_t>(b)];
            ctrl.phys_slot = b;
            ctrl.active = (b == 2) ? 0 : 1;
            ctrl.m_valid = (b == 1) ? 5 : k_m;
            ctrl.pos0 = static_cast<int64_t>(lane_ns[b]) * k_r - ctrl.m_valid;
            ctrl.qsa_blocks = lane_ns[b];
        }
        DeviceArray<attn::AttnLaneControl> d_lanes(h_lanes);
        const std::size_t bws_b = attn::qsa_batch_index_select_scratch_bytes(k_b, k_m, k_max_n);
        DeviceArray<uint8_t> d_bws(bws_b);
        DeviceArray<int32_t> d_bsel(static_cast<std::size_t>(k_b) * k_m * k_top);
        DeviceArray<int32_t> d_bcnt(k_b * k_m);

        attn::QsaIndexSelectBatched bsel{};
        bsel.q_idx = d_q_b.get();
        bsel.b_bucket = k_b;
        bsel.m_stride = k_m;
        bsel.q_heads = k_qsa_hq;
        bsel.head_dim = k_qsa_d;
        bsel.compress_ratio = k_r;
        bsel.budget_tokens = k_budget;
        bsel.max_qsa_blocks = k_max_n;
        bsel.lanes_dev = d_lanes.get();
        bsel.slots_dev = d_slots.get();
        bsel.scratch = d_bws.get();
        bsel.scratch_bytes = bws_b;
        bsel.selected_blocks = d_bsel.get();
        bsel.selected_counts = d_bcnt.get();
        attn::qsa_index_select_batched(bsel, gpu.stream.get());
        gpu.sync();

        const auto got_bsel = d_bsel.download();
        const auto got_bcnt = d_bcnt.download();
        for (int b = 0; b < k_b; ++b) {
            const auto& ctrl = h_lanes[static_cast<std::size_t>(b)];
            for (int mi = 0; mi < k_m; ++mi) {
                const int row_idx = b * k_m + mi;
                const int32_t* const row =
                    got_bsel.data() + static_cast<std::size_t>(row_idx) * k_top;
                if (ctrl.active == 0 || mi >= ctrl.m_valid) {
                    SEPPIA_TEST_EQ(got_bcnt[static_cast<std::size_t>(row_idx)], 0);
                    for (int i = 0; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], -1);
                } else {
                    const int n_vis = static_cast<int>((ctrl.pos0 + mi + 1) / k_r);
                    const int exp_k = std::min(n_vis, k_top);
                    SEPPIA_TEST_EQ(got_bcnt[static_cast<std::size_t>(row_idx)], exp_k);
                    const int first_win = (n_vis > k_top) ? (n_vis - k_top) : 0;
                    for (int i = 0; i < exp_k; ++i) SEPPIA_TEST_EQ(row[i], first_win + i);
                    for (int i = exp_k; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], -1);
                }
            }
        }
        std::printf("  qsa_select_monotonic_adversarial n=128..%d graph+batched: bit-exact\n",
                    k_max_n);
    }
}

void test_qsa_idx_prep_batched_mrope_parity(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_r = k_qsa_r;
    constexpr int k_n_blocks = 512;
    constexpr int k_hist_tokens = k_n_blocks * k_r;
    constexpr int k_top = 64;
    constexpr int k_budget = k_top * k_r;
    constexpr int k_b = 2;
    constexpr int k_m = 4;
    constexpr int k_rot = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;
    constexpr int64_t k_pos0 = k_hist_tokens;
    constexpr int64_t k_mrope_delta = -350;

    const auto k_hist_h = randn_bf16(rng, static_cast<std::size_t>(k_hist_tokens) * k_qsa_d, 0.7);
    const auto q_norm_w = randn(rng, k_qsa_d, 0.2);
    std::vector<float> q_norm_pos(k_qsa_d);
    for (int i = 0; i < k_qsa_d; ++i) q_norm_pos[static_cast<std::size_t>(i)] = 1.0f + q_norm_w[static_cast<std::size_t>(i)];

    DeviceArray<uint16_t> d_k_hist(to_bf16(k_hist_h));
    DeviceArray<float> d_q_norm_w(q_norm_pos);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(k_n_blocks) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k_hist.get();
    app.k_norm_weight = d_q_norm_w.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rot;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_r;
    app.tokens = k_hist_tokens;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool.get();
    attn::qsa_index_append(app, gpu.stream.get());

    const int q_row_elems = k_qsa_hq * k_qsa_d;
    const auto q_single_raw = randn_bf16(rng, static_cast<std::size_t>(k_m) * q_row_elems, 0.7);
    const auto k_single_raw = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_d, 0.7);
    std::vector<float> q_batched_raw(static_cast<std::size_t>(k_b) * k_m * q_row_elems);
    std::vector<float> k_batched_raw(static_cast<std::size_t>(k_b) * k_m * k_qsa_d);
    for (int b = 0; b < k_b; ++b) {
        std::copy(q_single_raw.begin(), q_single_raw.end(),
                  q_batched_raw.begin() + static_cast<std::ptrdiff_t>(b) * k_m * q_row_elems);
        std::copy(k_single_raw.begin(), k_single_raw.end(),
                  k_batched_raw.begin() + static_cast<std::ptrdiff_t>(b) * k_m * k_qsa_d);
    }

    DeviceArray<uint16_t> d_q_in(to_bf16(q_batched_raw));
    DeviceArray<uint16_t> d_k_in(to_bf16(k_batched_raw));
    DeviceArray<uint16_t> d_q_out(static_cast<std::size_t>(k_b) * k_m * q_row_elems);
    DeviceArray<uint16_t> d_k_out(static_cast<std::size_t>(k_b) * k_m * k_qsa_d);

    std::vector<attn::AttnLaneControl> h_lanes(k_b);
    for (int b = 0; b < k_b; ++b) {
        auto& ctrl = h_lanes[static_cast<std::size_t>(b)];
        ctrl.phys_slot = b;
        ctrl.active = 1;
        ctrl.pos0 = k_pos0;
        ctrl.rope_pos = (b == 0) ? (k_pos0 + k_mrope_delta) : k_pos0;
        ctrl.m_valid = k_m;
        ctrl.qsa_blocks = k_n_blocks;
    }
    DeviceArray<attn::AttnLaneControl> d_lanes(h_lanes);

    std::vector<attn::AttnSlotPointers> h_slots(k_b);
    for (int b = 0; b < k_b; ++b) h_slots[static_cast<std::size_t>(b)].qsa_pool_fp8 = d_k_pool.get();
    DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);

    attn::QsaIdxPrepBatched iprep{};
    iprep.q_in = d_q_in.get();
    iprep.k_in = d_k_in.get();
    iprep.q_in_row_stride = q_row_elems;
    iprep.k_in_row_stride = k_qsa_d;
    iprep.q_in_head_stride = k_qsa_d;
    iprep.q_norm_weight = d_q_norm_w.get();
    iprep.norm_eps = k_eps;
    iprep.q_heads = k_qsa_hq;
    iprep.head_dim = k_qsa_d;
    iprep.rotary_dim = k_rot;
    iprep.rope_theta = k_theta;
    iprep.b_bucket = k_b;
    iprep.m_stride = k_m;
    iprep.lanes_dev = d_lanes.get();
    iprep.q_out = d_q_out.get();
    iprep.k_out = d_k_out.get();
    attn::qsa_idx_prep_batched(iprep, gpu.stream.get());

    const std::size_t bws_b = attn::qsa_batch_index_select_scratch_bytes(k_b, k_m, k_n_blocks);
    DeviceArray<uint8_t> d_bws(bws_b);
    DeviceArray<int32_t> d_bsel(static_cast<std::size_t>(k_b) * k_m * k_top);
    DeviceArray<int32_t> d_bcnt(k_b * k_m);

    attn::QsaIndexSelectBatched bsel{};
    bsel.q_idx = d_q_out.get();
    bsel.b_bucket = k_b;
    bsel.m_stride = k_m;
    bsel.q_heads = k_qsa_hq;
    bsel.head_dim = k_qsa_d;
    bsel.compress_ratio = k_r;
    bsel.budget_tokens = k_budget;
    bsel.max_qsa_blocks = k_n_blocks;
    bsel.lanes_dev = d_lanes.get();
    bsel.slots_dev = d_slots.get();
    bsel.scratch = d_bws.get();
    bsel.scratch_bytes = bws_b;
    bsel.selected_blocks = d_bsel.get();
    bsel.selected_counts = d_bcnt.get();
    attn::qsa_index_select_batched(bsel, gpu.stream.get());

    const std::size_t sws_b = attn::qsa_index_select_scratch_bytes(k_m, k_n_blocks);
    DeviceArray<uint8_t> d_sws(sws_b);
    DeviceArray<int32_t> d_ssel(static_cast<std::size_t>(k_m) * k_top);
    DeviceArray<int32_t> d_scnt(k_m);

    attn::QsaIndexSelect ssel{};
    ssel.q_idx = d_q_out.get() + static_cast<std::size_t>(k_m) * q_row_elems;
    ssel.k_pool_fp8 = d_k_pool.get();
    ssel.m = k_m;
    ssel.q_heads = k_qsa_hq;
    ssel.head_dim = k_qsa_d;
    ssel.compress_ratio = k_r;
    ssel.budget_tokens = k_budget;
    ssel.pos0 = k_pos0;
    ssel.max_blocks = k_n_blocks;
    ssel.scratch = d_sws.get();
    ssel.scratch_bytes = sws_b;
    ssel.selected_blocks = d_ssel.get();
    ssel.selected_counts = d_scnt.get();
    attn::qsa_index_select(ssel, gpu.stream.get());
    gpu.sync();

    const auto q_got = d_q_out.download();
    const std::size_t lane_q_elems = static_cast<std::size_t>(k_m) * q_row_elems;
    for (std::size_t i = 0; i < lane_q_elems; ++i) {
        SEPPIA_TEST_EQ(q_got[i], q_got[lane_q_elems + i]);
    }

    const int half_rot = k_rot / 2;
    for (int mi = 0; mi < k_m; ++mi) {
        const double pos_d = static_cast<double>(k_pos0 + mi);
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t base = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            double ss = 0.0;
            for (int d = 0; d < k_qsa_d; ++d) {
                const double x = static_cast<double>(q_single_raw[base + d]);
                ss += x * x;
            }
            const double rs = 1.0 / std::sqrt(ss / k_qsa_d + k_eps);
            std::vector<double> ref(k_qsa_d);
            for (int d = 0; d < k_qsa_d; ++d) {
                ref[static_cast<std::size_t>(d)] =
                    static_cast<double>(q_single_raw[base + d]) * rs *
                    static_cast<double>(q_norm_pos[static_cast<std::size_t>(d)]);
            }
            for (int pair = 0; pair < half_rot; ++pair) {
                const double inv_f = std::pow(static_cast<double>(k_theta),
                                              -2.0 * static_cast<double>(pair) / k_rot);
                const double ang = pos_d * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const double x0 = ref[static_cast<std::size_t>(pair)];
                const double x1 = ref[static_cast<std::size_t>(pair + half_rot)];
                ref[static_cast<std::size_t>(pair)] = x0 * c - x1 * s;
                ref[static_cast<std::size_t>(pair + half_rot)] = x0 * s + x1 * c;
            }
            std::vector<float> got_f(k_qsa_d);
            for (int d = 0; d < k_qsa_d; ++d) got_f[static_cast<std::size_t>(d)] = bf16_to_f32(q_got[base + d]);
            SEPPIA_TEST_CHECK(rel_l2_err(got_f, ref) < 2e-2);
        }
    }

    const auto bsel_got = d_bsel.download();
    const auto bcnt_got = d_bcnt.download();
    const auto ssel_got = d_ssel.download();
    const auto scnt_got = d_scnt.download();
    for (int mi = 0; mi < k_m; ++mi) {
        SEPPIA_TEST_EQ(bcnt_got[static_cast<std::size_t>(mi)], scnt_got[static_cast<std::size_t>(mi)]);
        SEPPIA_TEST_EQ(bcnt_got[static_cast<std::size_t>(k_m + mi)],
                       scnt_got[static_cast<std::size_t>(mi)]);
        for (int i = 0; i < k_top; ++i) {
            const int32_t lane0 = bsel_got[static_cast<std::size_t>(mi) * k_top + i];
            const int32_t lane1 = bsel_got[static_cast<std::size_t>(k_m + mi) * k_top + i];
            const int32_t single = ssel_got[static_cast<std::size_t>(mi) * k_top + i];
            SEPPIA_TEST_EQ(lane0, single);
            SEPPIA_TEST_EQ(lane1, single);
        }
    }
    std::printf("  qsa_idx_prep_batched_mrope_parity pos0=%lld rope_pos_delta=%lld: bit-exact\n",
                static_cast<long long>(k_pos0), static_cast<long long>(k_mrope_delta));
}

void test_qsa_prefill_u16_parity(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    constexpr int k_r = k_qsa_r;

    SEPPIA_TEST_EQ(attn::qsa_prefill_u16_row_bytes(0), std::size_t{0});
    SEPPIA_TEST_EQ(attn::qsa_prefill_u16_row_bytes(1), std::size_t{16});
    SEPPIA_TEST_EQ(attn::qsa_prefill_u16_row_bytes(2500), std::size_t{5008});

    auto score_row_f64 = [](const std::vector<float>& q_idx,
                            const std::vector<std::array<double, k_qsa_d>>& ref_pool, int mi,
                            int n_vis) {
        const double inv_sqrt_qsa = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
        std::vector<std::pair<double, int32_t>> scored;
        scored.reserve(static_cast<std::size_t>(n_vis));
        for (int b = 0; b < n_vis; ++b) {
            double total = 0.0;
            for (int h = 0; h < k_qsa_hq; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
                double dot = 0.0;
                for (int d = 0; d < k_qsa_d; ++d) {
                    dot += static_cast<double>(q_idx[q_off + d]) *
                           ref_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)];
                }
                if (dot > 0.0) total += dot;
            }
            scored.emplace_back(total * inv_sqrt_qsa, static_cast<int32_t>(b));
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        return scored;
    };

    struct U16GaussCase {
        const char* tag;
        int m;
        int n_blocks;
        int top_blocks;
    };
    for (const U16GaussCase& tc : std::array<U16GaussCase, 6>{{
             {"short_skip_300", 64, 300, 512},
             {"1pass_594", 64, 594, 512},
             {"1pass_2048", 64, 2048, 512},
             {"2pass_2500_m128", 128, 2500, 512},
             {"2pass_5000_top64", 64, 5000, 64},
             {"2pass_20000", 64, 20000, 512},
         }}) {
        const auto q_idx =
            randn_bf16(rng, static_cast<std::size_t>(tc.m) * k_qsa_hq * k_qsa_d, 0.7);
        const auto pool_f = randn(rng, static_cast<std::size_t>(tc.n_blocks) * k_qsa_d, 0.7);
        std::vector<uint8_t> pool_fp8(pool_f.size());
        std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(tc.n_blocks));
        for (int b = 0; b < tc.n_blocks; ++b) {
            for (int d = 0; d < k_qsa_d; ++d) {
                const uint8_t enc =
                    f32_to_e4m3(pool_f[static_cast<std::size_t>(b) * k_qsa_d + d]);
                pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d] = enc;
                ref_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)] =
                    static_cast<double>(fp8_e4m3_to_f32(enc));
            }
        }

        const int64_t pos0 = static_cast<int64_t>(tc.n_blocks) * k_r - tc.m;
        const std::size_t u16_ws_b =
            static_cast<std::size_t>(tc.m) * attn::qsa_prefill_u16_row_bytes(tc.n_blocks);
        DeviceArray<uint16_t> d_q(to_bf16(q_idx));
        DeviceArray<uint8_t> d_pool(pool_fp8);
        DeviceArray<uint8_t> d_ws(u16_ws_b);
        DeviceArray<int32_t> d_sel0(static_cast<std::size_t>(tc.m) * tc.top_blocks);
        DeviceArray<int32_t> d_sel1(static_cast<std::size_t>(tc.m) * tc.top_blocks);
        DeviceArray<int32_t> d_cnt0(tc.m);
        DeviceArray<int32_t> d_cnt1(tc.m);
        const std::vector<int32_t> poison(static_cast<std::size_t>(tc.m) * tc.top_blocks, -777);
        d_sel0.upload(poison);
        d_sel1.upload(poison);

        attn::QsaIndexSelect sel{};
        sel.q_idx = d_q.get();
        sel.k_pool_fp8 = d_pool.get();
        sel.m = tc.m;
        sel.q_heads = k_qsa_hq;
        sel.head_dim = k_qsa_d;
        sel.compress_ratio = k_r;
        sel.budget_tokens = tc.top_blocks * k_r;
        sel.pos0 = pos0;
        sel.max_blocks = tc.n_blocks;
        sel.scratch = d_ws.get();
        sel.scratch_bytes = u16_ws_b;
        sel.selected_blocks = d_sel0.get();
        sel.selected_counts = d_cnt0.get();
        attn::qsa_index_select(sel, gpu.stream.get());

        sel.selected_blocks = d_sel1.get();
        sel.selected_counts = d_cnt1.get();
        attn::qsa_index_select(sel, gpu.stream.get());
        gpu.sync();

        const auto got0 = d_sel0.download();
        const auto got1 = d_sel1.download();
        const auto cnt0 = d_cnt0.download();
        const auto cnt1 = d_cnt1.download();
        SEPPIA_TEST_CHECK(got0 == got1);
        SEPPIA_TEST_CHECK(cnt0 == cnt1);

        double min_recall = 1.0;
        for (int mi = 0; mi < tc.m; ++mi) {
            const int n_vis = std::min(tc.n_blocks, static_cast<int>((pos0 + mi + 1) / k_r));
            const int exp_k = std::min(n_vis, tc.top_blocks);
            SEPPIA_TEST_EQ(cnt0[static_cast<std::size_t>(mi)], exp_k);
            const int32_t* const row = got0.data() + static_cast<std::size_t>(mi) * tc.top_blocks;
            for (int i = 0; i < exp_k; ++i) {
                SEPPIA_TEST_CHECK(row[i] >= 0 && row[i] < n_vis);
                if (i > 0) SEPPIA_TEST_CHECK(row[i] > row[i - 1]);
                if (n_vis <= tc.top_blocks) SEPPIA_TEST_EQ(row[i], i);
            }
            for (int i = exp_k; i < tc.top_blocks; ++i) SEPPIA_TEST_EQ(row[i], -1);

            if (n_vis > tc.top_blocks &&
                (mi == 0 || mi == 1 || mi == tc.m / 2 - 1 || mi == tc.m / 2 || mi == tc.m - 1)) {
                const auto scored = score_row_f64(q_idx, ref_pool, mi, n_vis);
                std::vector<uint8_t> in_ref(static_cast<std::size_t>(n_vis), 0u);
                for (int i = 0; i < exp_k; ++i) {
                    in_ref[static_cast<std::size_t>(scored[static_cast<std::size_t>(i)].second)] =
                        1u;
                }
                int hits = 0;
                for (int i = 0; i < exp_k; ++i) hits += in_ref[static_cast<std::size_t>(row[i])];
                min_recall = std::min(min_recall, static_cast<double>(hits) / exp_k);
            }
        }
        SEPPIA_TEST_CHECK(min_recall >= 0.96);
        std::printf("  qsa_prefill_u16 %-18s m=%d n=%d top=%d: recall=%.4f deterministic\n",
                    tc.tag, tc.m, tc.n_blocks, tc.top_blocks, min_recall);
    }

    for (int n_blocks : {594, 2048, 5000}) {
        constexpr int k_m = 64;
        constexpr int k_top = 512;
        const uint8_t e4m3_one = f32_to_e4m3(1.0f);
        const uint8_t e4m3_two = f32_to_e4m3(2.0f);
        const std::vector<float> q_ones(static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 1.0f);
        const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_r - k_m;
        const std::size_t u16_ws_b =
            static_cast<std::size_t>(k_m) * attn::qsa_prefill_u16_row_bytes(n_blocks);
        DeviceArray<uint16_t> d_q(to_bf16(q_ones));
        DeviceArray<uint8_t> d_ws(u16_ws_b);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt(k_m);

        {
            const std::vector<uint8_t> zero_pool(static_cast<std::size_t>(n_blocks) * k_qsa_d, 0u);
            DeviceArray<uint8_t> d_pool(zero_pool);
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = d_pool.get();
            sel.m = k_m;
            sel.q_heads = k_qsa_hq;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_r;
            sel.budget_tokens = k_top * k_r;
            sel.pos0 = pos0;
            sel.max_blocks = n_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = u16_ws_b;
            sel.selected_blocks = d_sel.get();
            sel.selected_counts = d_cnt.get();
            attn::qsa_index_select(sel, gpu.stream.get());
            gpu.sync();

            const auto got = d_sel.download();
            const auto cnt = d_cnt.download();
            for (int mi = 0; mi < k_m; ++mi) {
                SEPPIA_TEST_EQ(cnt[static_cast<std::size_t>(mi)], k_top);
                const int32_t* const row = got.data() + static_cast<std::size_t>(mi) * k_top;
                for (int i = 0; i < k_top; ++i) SEPPIA_TEST_EQ(row[i], i);
            }
        }

        {
            std::vector<uint8_t> tie_pool(static_cast<std::size_t>(n_blocks) * k_qsa_d, 0u);
            std::vector<int32_t> high_ids;
            std::vector<int32_t> med_ids;
            const int n_vis_min = static_cast<int>((pos0 + 1) / k_r);
            for (int b = 0; b < n_blocks; ++b) {
                if (b < n_vis_min && (b % 3 == 2) && static_cast<int>(high_ids.size()) < 180) {
                    std::fill_n(tie_pool.data() + static_cast<std::size_t>(b) * k_qsa_d, k_qsa_d,
                                e4m3_two);
                    high_ids.push_back(static_cast<int32_t>(b));
                } else if (b < n_vis_min) {
                    std::fill_n(tie_pool.data() + static_cast<std::size_t>(b) * k_qsa_d, k_qsa_d,
                                e4m3_one);
                    med_ids.push_back(static_cast<int32_t>(b));
                }
            }
            const int need_med = k_top - static_cast<int>(high_ids.size());
            SEPPIA_TEST_CHECK(static_cast<int>(med_ids.size()) > need_med);
            std::vector<int32_t> expect = high_ids;
            expect.insert(expect.end(), med_ids.begin(), med_ids.begin() + need_med);
            std::sort(expect.begin(), expect.end());

            DeviceArray<uint8_t> d_pool(tie_pool);
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q.get();
            sel.k_pool_fp8 = d_pool.get();
            sel.m = k_m;
            sel.q_heads = k_qsa_hq;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_r;
            sel.budget_tokens = k_top * k_r;
            sel.pos0 = pos0;
            sel.max_blocks = n_blocks;
            sel.scratch = d_ws.get();
            sel.scratch_bytes = u16_ws_b;
            sel.selected_blocks = d_sel.get();
            sel.selected_counts = d_cnt.get();
            attn::qsa_index_select(sel, gpu.stream.get());
            gpu.sync();

            const auto got = d_sel.download();
            const auto cnt = d_cnt.download();
            for (int mi = 0; mi < k_m; ++mi) {
                SEPPIA_TEST_EQ(cnt[static_cast<std::size_t>(mi)], k_top);
                const int32_t* const row = got.data() + static_cast<std::size_t>(mi) * k_top;
                SEPPIA_TEST_CHECK(std::vector<int32_t>(row, row + k_top) == expect);
            }
        }
        std::printf("  qsa_prefill_u16 ties+zero n=%d: exact lowest-ID\n", n_blocks);
    }

    {
        constexpr int k_m = 64;
        constexpr int k_max_n = 4096;
        constexpr int k_top = 512;
        const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.7);
        const auto pool_f = randn(rng, static_cast<std::size_t>(k_max_n) * k_qsa_d, 0.7);
        std::vector<uint8_t> pool_fp8(pool_f.size());
        for (std::size_t i = 0; i < pool_f.size(); ++i) pool_fp8[i] = f32_to_e4m3(pool_f[i]);
        const std::size_t u16_ws_b =
            static_cast<std::size_t>(k_m) * attn::qsa_prefill_u16_row_bytes(k_max_n);
        DeviceArray<uint16_t> d_q(to_bf16(q_idx));
        DeviceArray<uint8_t> d_pool(pool_fp8);
        DeviceArray<uint8_t> d_ws(u16_ws_b);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{static_cast<int64_t>(k_max_n) * k_r - k_m});
        DeviceArray<int32_t> d_sel_g(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt_g(k_m);
        DeviceArray<int32_t> d_sel_e(static_cast<std::size_t>(k_m) * k_top);
        DeviceArray<int32_t> d_cnt_e(k_m);

        attn::QsaIndexSelect sel_g{};
        sel_g.q_idx = d_q.get();
        sel_g.k_pool_fp8 = d_pool.get();
        sel_g.m = k_m;
        sel_g.q_heads = k_qsa_hq;
        sel_g.head_dim = k_qsa_d;
        sel_g.compress_ratio = k_r;
        sel_g.budget_tokens = k_top * k_r;
        sel_g.pos_dev = d_pos.get();
        sel_g.max_blocks = k_max_n;
        sel_g.scratch = d_ws.get();
        sel_g.scratch_bytes = u16_ws_b;
        sel_g.selected_blocks = d_sel_g.get();
        sel_g.selected_counts = d_cnt_g.get();

        cuda::Graph graph;
        graph.capture(gpu.stream.get(), [&] { attn::qsa_index_select(sel_g, gpu.stream.get()); });
        graph.instantiate(gpu.stream.get());

        for (int rn : std::array<int, 5>{300, 513, 2048, 2500, k_max_n}) {
            const int64_t p0 = static_cast<int64_t>(rn) * k_r - k_m;
            d_pos.upload(std::vector<int64_t>{p0});
            graph.launch(gpu.stream.get());

            attn::QsaIndexSelect sel_e = sel_g;
            sel_e.pos0 = p0;
            sel_e.pos_dev = nullptr;
            sel_e.selected_blocks = d_sel_e.get();
            sel_e.selected_counts = d_cnt_e.get();
            attn::qsa_index_select(sel_e, gpu.stream.get());
            gpu.sync();

            SEPPIA_TEST_CHECK(d_cnt_g.download() == d_cnt_e.download());
            SEPPIA_TEST_CHECK(d_sel_g.download() == d_sel_e.download());
        }
        std::printf("  qsa_prefill_u16 pos_dev graph replay n=300..%d: bit-exact\n", k_max_n);
    }
}

void test_gqa_prefill_sparse_grouped_u8_parity(const GpuContext& gpu, uint64_t seed) {
    auto run_grouped_case = [&](const char* label, kv::Format fmt, int kv_len, int pos0, int tokens,
                                int budget, int compress_ratio, int q_heads, int kv_heads,
                                int pattern, bool with_gate, bool interleaved_gate,
                                bool inject_invalid, uint64_t cseed) {
        Rng rng(cseed);
        const attn::GqaShape shape{.q_heads = q_heads, .kv_heads = kv_heads, .head_dim = k_d};
        const int top_blocks = budget / compress_ratio;
        const int gate_hs = interleaved_gate ? (2 * k_d) : k_d;
        const int gate_rs = q_heads * gate_hs;

        const auto k_all =
            randn_bf16(rng, static_cast<std::size_t>(kv_len) * kv_heads * k_d, 0.5);
        const auto v_all =
            randn_bf16(rng, static_cast<std::size_t>(kv_len) * kv_heads * k_d, 0.5);
        const auto q_pre =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * q_heads * k_d, 0.5);
        std::vector<float> gate_buf;
        if (with_gate) {
            gate_buf = randn_bf16(rng, static_cast<std::size_t>(tokens) * gate_rs, 1.0);
        }

        std::vector<int32_t> sel_blocks(static_cast<std::size_t>(tokens) * top_blocks, -1);
        std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(tokens));
        for (int qi = 0; qi < tokens; ++qi) {
            const int ctx_qi = std::min(pos0 + qi + 1, kv_len);
            const int n_pool = ctx_qi / compress_ratio;
            int32_t* const row = sel_blocks.data() + static_cast<std::size_t>(qi) * top_blocks;
            const int n_valid =
                std::min(n_pool, inject_invalid ? std::max(1, top_blocks - 5) : top_blocks);

            std::vector<int32_t> chosen;
            chosen.reserve(static_cast<std::size_t>(n_valid));
            if (pattern == 0) {
                const int n_shared = std::min(n_valid, (n_valid * 3) / 4);
                for (int j = 0; j < n_shared; ++j) {
                    chosen.push_back(static_cast<int32_t>((j * 3) % n_pool));
                }
                std::sort(chosen.begin(), chosen.end());
                chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
                std::vector<uint8_t> used(static_cast<std::size_t>(n_pool), 0u);
                for (int32_t b : chosen) used[static_cast<std::size_t>(b)] = 1u;
                for (int k = 0; static_cast<int>(chosen.size()) < n_valid && k < n_pool; ++k) {
                    const int cand = (qi * 17 + k) % n_pool;
                    if (used[static_cast<std::size_t>(cand)] == 0u) {
                        used[static_cast<std::size_t>(cand)] = 1u;
                        chosen.push_back(static_cast<int32_t>(cand));
                    }
                }
            } else if (pattern == 1) {
                const int parity = ((qi & 7) < 4) ? 0 : 1;
                for (int b = parity; b < n_pool && static_cast<int>(chosen.size()) < n_valid;
                     b += 2) {
                    chosen.push_back(static_cast<int32_t>(b));
                }
            } else {
                std::vector<int32_t> pool(static_cast<std::size_t>(n_pool));
                std::iota(pool.begin(), pool.end(), 0);
                for (int j = 0; j < n_valid; ++j) {
                    const std::size_t pick =
                        static_cast<std::size_t>(j) +
                        static_cast<std::size_t>(rng.next() % static_cast<uint64_t>(n_pool - j));
                    std::swap(pool[static_cast<std::size_t>(j)], pool[pick]);
                }
                chosen.assign(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n_valid));
            }
            if (!inject_invalid) std::sort(chosen.begin(), chosen.end());
            for (std::size_t j = 0; j < chosen.size(); ++j) row[j] = chosen[j];
            if (inject_invalid && static_cast<int>(chosen.size()) < top_blocks) {
                int j = static_cast<int>(chosen.size());
                if (j < top_blocks) row[j++] = -1;
                if (j < top_blocks) row[j++] = n_pool;
                if (j < top_blocks) row[j++] = n_pool + 3;
                while (j < top_blocks) row[j++] = -1;
                std::vector<int32_t> row_vec(row, row + top_blocks);
                shuffle_i32(rng, row_vec);
                std::copy(row_vec.begin(), row_vec.end(), row);
            }

            if (ctx_qi <= budget) {
                sparse_keys[static_cast<std::size_t>(qi)].resize(static_cast<std::size_t>(ctx_qi));
                std::iota(sparse_keys[static_cast<std::size_t>(qi)].begin(),
                          sparse_keys[static_cast<std::size_t>(qi)].end(), 0);
            } else {
                for (int j = 0; j < top_blocks; ++j) {
                    const int blk = row[j];
                    if (blk >= 0 && blk < n_pool) {
                        for (int r = 0; r < compress_ratio; ++r) {
                            sparse_keys[static_cast<std::size_t>(qi)].push_back(
                                blk * compress_ratio + r);
                        }
                    }
                }
                for (int t = n_pool * compress_ratio; t < ctx_qi; ++t) {
                    sparse_keys[static_cast<std::size_t>(qi)].push_back(t);
                }
            }
        }

        DeviceArray<uint16_t> d_k(to_bf16(k_all));
        DeviceArray<uint16_t> d_v(to_bf16(v_all));
        DeviceArray<uint16_t> d_q(to_bf16(q_pre));
        DeviceArray<uint16_t> d_gate(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{});
        DeviceArray<int32_t> d_sel(sel_blocks);
        DeviceArray<uint16_t> d_out0(static_cast<std::size_t>(tokens) * q_heads * k_d);
        DeviceArray<uint16_t> d_out1(static_cast<std::size_t>(tokens) * q_heads * k_d);

        PackedKv kv_buf(fmt, kv_len, kv_heads, k_d);
        constexpr int k_pack_chunk = 4096;
        for (int off = 0; off < kv_len; off += k_pack_chunk) {
            const int n = std::min(k_pack_chunk, kv_len - off);
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = d_k.get() + static_cast<std::size_t>(off) * kv_heads * k_d;
            pk.v = d_v.get() + static_cast<std::size_t>(off) * kv_heads * k_d;
            pk.tokens = n;
            pk.pos0 = off;
            pk.shape = shape;
            kv_buf.bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());
        }

        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = with_gate ? (d_gate.get() + (interleaved_gate ? k_d : 0)) : nullptr;
        pre.gate_head_stride = with_gate ? gate_hs : 0;
        pre.gate_row_stride = with_gate ? gate_rs : 0;
        pre.format = fmt;
        kv_buf.bind(pre);
        pre.tokens = tokens;
        pre.pos0 = pos0;
        pre.kv_len = kv_len;
        pre.selected_blocks = d_sel.get();
        pre.top_blocks = top_blocks;
        pre.compress_ratio = compress_ratio;
        pre.budget_tokens = budget;
        pre.out = d_out0.get();
        pre.shape = shape;
        attn::gqa_prefill(pre, gpu.stream.get());

        pre.out = d_out1.get();
        attn::gqa_prefill(pre, gpu.stream.get());

        const int m_dec = std::min(tokens, 8);
        const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(m_dec, shape);
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
        DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_dec) * q_heads * k_d);
        attn::GqaDecode dec{};
        dec.q = d_q.get() + static_cast<std::size_t>(tokens - m_dec) * q_heads * k_d;
        dec.gate = with_gate
                       ? (d_gate.get() + static_cast<std::size_t>(tokens - m_dec) * gate_rs +
                          (interleaved_gate ? k_d : 0))
                       : nullptr;
        dec.gate_head_stride = with_gate ? gate_hs : 0;
        dec.gate_row_stride = with_gate ? gate_rs : 0;
        dec.m = m_dec;
        dec.format = fmt;
        kv_buf.bind(dec);
        dec.pos0 = pos0 + tokens - m_dec;
        dec.max_ctx_tokens = kv_len;
        dec.selected_blocks = d_sel.get() + static_cast<std::size_t>(tokens - m_dec) * top_blocks;
        dec.top_blocks = top_blocks;
        dec.compress_ratio = compress_ratio;
        dec.budget_tokens = budget;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = dec_ws_b;
        dec.out = d_out_dec.get();
        dec.shape = shape;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        SEPPIA_TEST_CHECK(d_out0.download() == d_out1.download());

        std::vector<float> k_ref = k_all;
        std::vector<float> v_ref = v_all;
        quantize_fp8_ref(fmt, k_ref, v_ref);
        std::vector<float> gate_slice;
        if (with_gate) {
            gate_slice.assign(gate_buf.begin() + (interleaved_gate ? k_d : 0), gate_buf.end());
        }
        const auto ref = cpu_gqa_ref(q_pre, k_ref, v_ref, with_gate ? &gate_slice : nullptr,
                                     gate_hs, gate_rs, tokens, pos0, q_heads, kv_heads, k_d,
                                     &sparse_keys);
        const auto got_pre = bf16_download(d_out0);
        const double rel = rel_l2_err(got_pre, ref);
        const double cos = cosine_sim(got_pre, ref);
        if (fmt == kv::Format::bf16) {
            SEPPIA_TEST_CHECK(rel < 5e-3);
            SEPPIA_TEST_CHECK(cos > 0.99999);
        } else {
            check_gqa_accuracy(fmt, rel, cos);
        }

        const auto got_dec = bf16_download(d_out_dec);
        const std::vector<float> pre_tail(
            got_pre.begin() + static_cast<std::ptrdiff_t>(tokens - m_dec) * q_heads * k_d,
            got_pre.end());
        const double pre_dec_diff = max_abs_diff_f32(pre_tail, got_dec);
        SEPPIA_TEST_CHECK(pre_dec_diff < 2e-3);
        std::printf(
            "  gqa_grouped %-16s %s T=%d r=%d gqa=%d: rel=%.5f cos=%.6f pre_vs_dec=%.5f\n", label,
            std::string(kv::name_of(fmt)).c_str(), tokens, compress_ratio, q_heads / kv_heads, rel,
            cos, pre_dec_diff);
    };

    run_grouped_case("u8_overlap", kv::Format::bf16, 4099, 4064, 35, 1024, 4, k_hq, k_hkv, 0, true,
                     true, false, seed + 1);
    run_grouped_case("u8_disjoint", kv::Format::bf16, 4096, 4061, 35, 512, 4, k_hq, k_hkv, 1, false,
                     false, false, seed + 2);
    run_grouped_case("u8_fp8_mixed", kv::Format::fp8, 2085, 2040, 35, 2048, 4, k_hq, k_hkv, 2, true,
                     true, true, seed + 3);
    run_grouped_case("u8_seal4_full", kv::Format::seal4, 4099, 4064, 35, 1024, 4, k_hq, k_hkv, 0,
                     true, true, true, seed + 4);
    run_grouped_case("u8_seal4_disj", kv::Format::seal4, 4096, 4061, 35, 512, 4, 24, 2, 1, true,
                     false, false, seed + 5);
    run_grouped_case("u8_seal42_r2", kv::Format::seal42, 2090, 2055, 35, 512, 2, k_hq, k_hkv, 0,
                     true, true, true, seed + 6);
    run_grouped_case("4q_bf16_t3", kv::Format::bf16, 4099, 4096, 3, 1024, 4, k_hq, k_hkv, 0, true,
                     false, true, seed + 7);
    run_grouped_case("4q_fp8_t3", kv::Format::fp8, 4099, 4096, 3, 1024, 4, k_hq, k_hkv, 0, true,
                     true, false, seed + 8);
    run_grouped_case("4q_seal4_t3", kv::Format::seal4, 4099, 4096, 3, 1024, 4, k_hq, k_hkv, 0, true,
                     true, true, seed + 9);

    {
        LockGen gen(seed + 50);
        constexpr int k_kv_len = 66048;
        constexpr int k_q_h = 4;
        constexpr int k_kv_h = 1;
        constexpr int k_tokens = 16;
        constexpr int k_pos0 = k_kv_len - k_tokens;
        constexpr int k_top = 512;
        constexpr int k_budget = k_top * k_qsa_r;
        const attn::GqaShape shape{.q_heads = k_q_h, .kv_heads = k_kv_h, .head_dim = k_d};

        PackedKv kv_buf(kv::Format::seal4, k_kv_len, k_kv_h, k_d);
        constexpr int k_chunk = 16384;
        for (int off = 0; off < k_kv_len; off += k_chunk) {
            const int n = std::min(k_chunk, k_kv_len - off);
            const auto kc = gen.vec_bf16(static_cast<std::size_t>(n) * k_kv_h * k_d, 0.5f);
            const auto vc = gen.vec_bf16(static_cast<std::size_t>(n) * k_kv_h * k_d, 0.5f);
            DeviceArray<uint16_t> d_kc(to_bf16(kc));
            DeviceArray<uint16_t> d_vc(to_bf16(vc));
            attn::GqaPackKv pk{};
            pk.format = kv::Format::seal4;
            pk.k = d_kc.get();
            pk.v = d_vc.get();
            pk.tokens = n;
            pk.pos0 = off;
            pk.shape = shape;
            kv_buf.bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());
            gpu.sync();
        }

        const auto q_h = gen.vec_bf16(static_cast<std::size_t>(k_tokens) * k_q_h * k_d, 0.5f);
        const auto gate_h = gen.vec_bf16(static_cast<std::size_t>(k_tokens) * k_q_h * k_d, 1.0f);
        std::vector<int32_t> sel_h(static_cast<std::size_t>(k_tokens) * k_top, -1);
        for (int qi = 0; qi < k_tokens; ++qi) {
            const int n_pool = (k_pos0 + qi + 1) / k_qsa_r;
            for (int j = 0; j < k_top; ++j) {
                const int blk =
                    (j < 256) ? (j * 5) : (2000 + ((qi & 7) < 4 ? (j - 256) * 2 : (j - 256) * 2 + 1));
                SEPPIA_TEST_CHECK(blk >= 0 && blk < n_pool);
                sel_h[static_cast<std::size_t>(qi) * k_top + j] = static_cast<int32_t>(blk);
            }
        }

        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        DeviceArray<uint16_t> d_gate(to_bf16(gate_h));
        DeviceArray<int32_t> d_sel(sel_h);
        DeviceArray<uint16_t> d_out0(static_cast<std::size_t>(k_tokens) * k_q_h * k_d);
        DeviceArray<uint16_t> d_out1(static_cast<std::size_t>(k_tokens) * k_q_h * k_d);

        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = d_gate.get();
        pre.format = kv::Format::seal4;
        kv_buf.bind(pre);
        pre.tokens = k_tokens;
        pre.pos0 = k_pos0;
        pre.kv_len = k_kv_len;
        pre.selected_blocks = d_sel.get();
        pre.top_blocks = k_top;
        pre.compress_ratio = k_qsa_r;
        pre.budget_tokens = k_budget;
        pre.out = d_out0.get();
        pre.shape = shape;
        attn::gqa_prefill(pre, gpu.stream.get());

        pre.out = d_out1.get();
        attn::gqa_prefill(pre, gpu.stream.get());

        constexpr int k_m_dec = 8;
        const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_m_dec, shape);
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
        DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(k_m_dec) * k_q_h * k_d);
        attn::GqaDecode dec{};
        dec.q = d_q.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_q_h * k_d;
        dec.gate = d_gate.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_q_h * k_d;
        dec.m = k_m_dec;
        dec.format = kv::Format::seal4;
        kv_buf.bind(dec);
        dec.pos0 = k_pos0 + k_tokens - k_m_dec;
        dec.max_ctx_tokens = k_kv_len;
        dec.selected_blocks = d_sel.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_top;
        dec.top_blocks = k_top;
        dec.compress_ratio = k_qsa_r;
        dec.budget_tokens = k_budget;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = dec_ws_b;
        dec.out = d_out_dec.get();
        dec.shape = shape;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        SEPPIA_TEST_CHECK(d_out0.download() == d_out1.download());
        const auto got_pre = bf16_download(d_out0);
        const auto got_dec = bf16_download(d_out_dec);
        const std::vector<float> pre_tail(
            got_pre.begin() + static_cast<std::ptrdiff_t>(k_tokens - k_m_dec) * k_q_h * k_d,
            got_pre.end());
        const double diff = max_abs_diff_f32(pre_tail, got_dec);
        SEPPIA_TEST_CHECK(diff < 2e-3);
        std::printf("  gqa_grouped_u8_inline seal4 kv=%d T=%d: pre_vs_dec=%.5f\n", k_kv_len,
                    k_tokens, diff);
    }

    {
        LockGen gen(seed + 100);
        constexpr int k_kv_len = 264192;
        constexpr int k_q_h = 4;
        constexpr int k_kv_h = 1;
        constexpr int k_tokens = 24;
        constexpr int k_pos0 = k_kv_len - k_tokens;
        constexpr int k_top = 512;
        constexpr int k_budget = k_top * k_qsa_r;
        const attn::GqaShape shape{.q_heads = k_q_h, .kv_heads = k_kv_h, .head_dim = k_d};

        PackedKv kv_buf(kv::Format::seal4, k_kv_len, k_kv_h, k_d);
        constexpr int k_chunk = 16384;
        for (int off = 0; off < k_kv_len; off += k_chunk) {
            const int n = std::min(k_chunk, k_kv_len - off);
            const auto kc = gen.vec_bf16(static_cast<std::size_t>(n) * k_kv_h * k_d, 0.5f);
            const auto vc = gen.vec_bf16(static_cast<std::size_t>(n) * k_kv_h * k_d, 0.5f);
            DeviceArray<uint16_t> d_kc(to_bf16(kc));
            DeviceArray<uint16_t> d_vc(to_bf16(vc));
            attn::GqaPackKv pk{};
            pk.format = kv::Format::seal4;
            pk.k = d_kc.get();
            pk.v = d_vc.get();
            pk.tokens = n;
            pk.pos0 = off;
            pk.shape = shape;
            kv_buf.bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());
            gpu.sync();
        }

        const auto q_h = gen.vec_bf16(static_cast<std::size_t>(k_tokens) * k_q_h * k_d, 0.5f);
        const auto gate_h = gen.vec_bf16(static_cast<std::size_t>(k_tokens) * k_q_h * k_d, 1.0f);
        std::vector<int32_t> sel_h(static_cast<std::size_t>(k_tokens) * k_top, -1);
        for (int qi = 0; qi < k_tokens; ++qi) {
            const int n_pool = (k_pos0 + qi + 1) / k_qsa_r;
            for (int j = 0; j < k_top; ++j) {
                int sb = 0;
                if (qi == 0) {
                    sb = j;
                } else if (qi == 1) {
                    sb = 10000 + j;
                } else if (qi < 20) {
                    sb = (qi - 2) * k_top + j;
                } else if (j < 256) {
                    sb = j * 3;
                } else {
                    sb = 16000 + (j - 256);
                }
                const int32_t blk = static_cast<int32_t>(sb * k_qsa_r + (j & 3));
                SEPPIA_TEST_CHECK(blk >= 0 && blk < n_pool);
                sel_h[static_cast<std::size_t>(qi) * k_top + j] = blk;
            }
        }

        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        DeviceArray<uint16_t> d_gate(to_bf16(gate_h));
        DeviceArray<int32_t> d_sel(sel_h);
        DeviceArray<uint16_t> d_out0(static_cast<std::size_t>(k_tokens) * k_q_h * k_d);
        DeviceArray<uint16_t> d_out1(static_cast<std::size_t>(k_tokens) * k_q_h * k_d);
        DeviceArray<uint16_t> d_out_inline(static_cast<std::size_t>(k_tokens) * k_q_h * k_d);
        const std::size_t ws_b =
            attn::gqa_prefill_scratch_bytes(kv::Format::seal4, k_kv_len, shape, k_tokens);
        SEPPIA_TEST_CHECK(ws_b > 0);
        cuda::DeviceBuffer d_ws(ws_b);

        attn::GqaPrefill pre{};
        pre.q = d_q.get();
        pre.gate = d_gate.get();
        pre.format = kv::Format::seal4;
        kv_buf.bind(pre);
        pre.tokens = k_tokens;
        pre.pos0 = k_pos0;
        pre.kv_len = k_kv_len;
        pre.selected_blocks = d_sel.get();
        pre.top_blocks = k_top;
        pre.compress_ratio = k_qsa_r;
        pre.budget_tokens = k_budget;
        pre.out = d_out0.get();
        pre.shape = shape;
        pre.scratch = d_ws.data();
        pre.scratch_bytes = ws_b;
        attn::gqa_prefill(pre, gpu.stream.get());

        pre.out = d_out1.get();
        attn::gqa_prefill(pre, gpu.stream.get());

        for (int off = 0; off < k_tokens; off += 16) {
            const int sub_t = std::min(16, k_tokens - off);
            attn::GqaPrefill pre_sub = pre;
            pre_sub.q = d_q.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
            pre_sub.gate = d_gate.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
            pre_sub.tokens = sub_t;
            pre_sub.pos0 = k_pos0 + off;
            pre_sub.selected_blocks = d_sel.get() + static_cast<std::size_t>(off) * k_top;
            pre_sub.out = d_out_inline.get() + static_cast<std::size_t>(off) * k_q_h * k_d;
            pre_sub.scratch = nullptr;
            pre_sub.scratch_bytes = 0;
            attn::gqa_prefill(pre_sub, gpu.stream.get());
        }

        constexpr int k_m_dec = 8;
        const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(k_m_dec, shape);
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
        DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(k_m_dec) * k_q_h * k_d);
        attn::GqaDecode dec{};
        dec.q = d_q.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_q_h * k_d;
        dec.gate = d_gate.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_q_h * k_d;
        dec.m = k_m_dec;
        dec.format = kv::Format::seal4;
        kv_buf.bind(dec);
        dec.pos0 = k_pos0 + k_tokens - k_m_dec;
        dec.max_ctx_tokens = k_kv_len;
        dec.selected_blocks = d_sel.get() + static_cast<std::size_t>(k_tokens - k_m_dec) * k_top;
        dec.top_blocks = k_top;
        dec.compress_ratio = k_qsa_r;
        dec.budget_tokens = k_budget;
        dec.scratch = d_dec_ws.get();
        dec.scratch_bytes = dec_ws_b;
        dec.out = d_out_dec.get();
        dec.shape = shape;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        SEPPIA_TEST_CHECK(d_out0.download() == d_out1.download());
        const auto got_wave = bf16_download(d_out0);
        const auto got_inline = bf16_download(d_out_inline);
        const auto got_dec = bf16_download(d_out_dec);
        const double wave_vs_inline = max_abs_diff_f32(got_wave, got_inline);
        const std::vector<float> wave_tail(
            got_wave.begin() + static_cast<std::ptrdiff_t>(k_tokens - k_m_dec) * k_q_h * k_d,
            got_wave.end());
        const double wave_vs_dec = max_abs_diff_f32(wave_tail, got_dec);
        SEPPIA_TEST_CHECK(wave_vs_inline < 2e-3);
        SEPPIA_TEST_CHECK(wave_vs_dec < 2e-3);
        std::printf(
            "  gqa_grouped_4q_wave seal4 kv=%d T=%d: wave_vs_inline=%.5f wave_vs_dec=%.5f\n",
            k_kv_len, k_tokens, wave_vs_inline, wave_vs_dec);
    }
}

template <class Fn>
double bench_ms(const GpuContext& gpu, Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    gpu.sync();
    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    SEPPIA_TEST_CHECK(cudaEventCreate(&ev0) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventCreate(&ev1) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventRecord(ev0, gpu.stream.get()) == cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    SEPPIA_TEST_CHECK(cudaEventRecord(ev1, gpu.stream.get()) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    SEPPIA_TEST_CHECK(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms) / static_cast<double>(iters);
}

void run_benchmarks(const GpuContext& gpu) {
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_qsa_r;
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    Rng rng(777);

    std::printf("BENCH kernels_gqa_qsa (head_dim=%d q=%d kv=%d budget=%d)\n", k_d, k_hq, k_hkv,
                k_budget);
    for (int T : {512, 2048, 4096}) {
        const auto q_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hq * k_d, 0.5);
        const auto k_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hkv * k_d, 0.5);
        const auto v_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hkv * k_d, 0.5);
        const auto g_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hq * k_d, 1.0);
        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        DeviceArray<uint16_t> d_k_in(to_bf16(k_h));
        DeviceArray<uint16_t> d_v_in(to_bf16(v_h));
        DeviceArray<uint16_t> d_g(to_bf16(g_h));
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(T) * k_hq * k_d);

        const int max_blocks = (T + k_qsa_r - 1) / k_qsa_r;
        const auto q_idx_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_qsa_hq * k_qsa_d, 0.7);
        const auto k_idx_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_qsa_d, 0.7);
        DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx_h));
        DeviceArray<uint16_t> d_k_idx(to_bf16(k_idx_h));
        DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
        DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);
        DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(T) * k_top_blocks);
        const std::size_t sel_ws_b = attn::qsa_index_select_scratch_bytes(T, max_blocks);
        DeviceArray<uint8_t> d_sel_ws(sel_ws_b);

        attn::QsaIndexAppend app{};
        app.k_raw = d_k_idx.get();
        app.rotary_dim = 64;
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_qsa_r;
        app.tokens = T;
        app.k_raw_tail = d_k_tail.get();
        app.k_pool_fp8 = d_k_pool.get();
        attn::qsa_index_append(app, gpu.stream.get());

        const double qsa_full_ms = bench_ms(gpu, [&] {
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q_idx.get();
            sel.k_pool_fp8 = d_k_pool.get();
            sel.m = T;
            sel.q_heads = k_qsa_hq;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_qsa_r;
            sel.budget_tokens = k_budget;
            sel.pos0 = 0;
            sel.max_blocks = max_blocks;
            sel.scratch = d_sel_ws.get();
            sel.scratch_bytes = sel_ws_b;
            sel.selected_blocks = d_sel_blocks.get();
            attn::qsa_index_select(sel, gpu.stream.get());
        });

        const double qsa_s16_ms = bench_ms(gpu, [&] {
            for (int off = 0; off < T; off += 16) {
                const int m_sub = std::min(16, T - off);
                attn::QsaIndexSelect sel{};
                sel.q_idx = d_q_idx.get() + static_cast<std::size_t>(off) * k_qsa_hq * k_qsa_d;
                sel.k_pool_fp8 = d_k_pool.get();
                sel.m = m_sub;
                sel.q_heads = k_qsa_hq;
                sel.head_dim = k_qsa_d;
                sel.compress_ratio = k_qsa_r;
                sel.budget_tokens = k_budget;
                sel.pos0 = off;
                sel.max_blocks = max_blocks;
                sel.scratch = d_sel_ws.get();
                sel.scratch_bytes = sel_ws_b;
                sel.selected_blocks =
                    d_sel_blocks.get() + static_cast<std::size_t>(off) * k_top_blocks;
                attn::qsa_index_select(sel, gpu.stream.get());
            }
        });

        for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal2}) {
            PackedKv kv_buf(fmt, T, k_hkv, k_d);
            kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), T, shape);

            const bool use_sparse = T > k_budget;
            const double pre_ms = bench_ms(gpu, [&] {
                attn::GqaPrefill pre{};
                pre.q = d_q.get();
                pre.gate = d_g.get();
                pre.format = fmt;
                kv_buf.bind(pre);
                pre.tokens = T;
                pre.pos0 = 0;
                pre.kv_len = T;
                pre.selected_blocks = use_sparse ? d_sel_blocks.get() : nullptr;
                pre.top_blocks = use_sparse ? k_top_blocks : 0;
                pre.compress_ratio = k_qsa_r;
                pre.budget_tokens = k_budget;
                pre.out = d_out.get();
                pre.shape = shape;
                attn::gqa_prefill(pre, gpu.stream.get());
            });
            std::printf("  T=%4d %-5s (%s): gqa_prefill=%.3f ms\n", T,
                        std::string(kv::name_of(fmt)).c_str(), use_sparse ? "sparse" : "dense ",
                        pre_ms);
        }
        std::printf("  T=%4d qsa_select: full_m=%.3f ms  slice16=%.3f ms\n", T, qsa_full_ms,
                    qsa_s16_ms);
    }

    {
        constexpr int k_chunks = 4;
        constexpr int k_chunk = 1024;
        constexpr int k_tot = k_chunks * k_chunk;
        const auto k_h = randn_bf16(rng, static_cast<std::size_t>(k_tot) * k_hkv * k_d, 0.5);
        const auto v_h = randn_bf16(rng, static_cast<std::size_t>(k_tot) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> d_k(to_bf16(k_h));
        DeviceArray<uint16_t> d_v(to_bf16(v_h));
        PackedKv kv_buf(kv::Format::seal2, k_tot, k_hkv, k_d);
        const double pack_ms = bench_ms(gpu, [&] {
            for (int c = 0; c < k_chunks; ++c) {
                attn::GqaPackKv pk{};
                pk.format = kv::Format::seal2;
                pk.k = d_k.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d;
                pk.v = d_v.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d;
                pk.tokens = k_chunk;
                pk.pos0 = c * k_chunk;
                pk.shape = shape;
                kv_buf.bind(pk);
                attn::gqa_pack_kv(pk, gpu.stream.get());
            }
        });
        std::printf("  pack_kv seal2 4x1024 (1 layer): %.3f ms (10 layers est: %.2f ms)\n", pack_ms,
                    pack_ms * 10.0);

        for (int ctx : {128, 256, 2048}) {
            for (int m : {1, 8}) {
                const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);
                DeviceArray<uint16_t> d_q(to_bf16(q_h));
                DeviceArray<uint16_t> d_o(static_cast<std::size_t>(m) * k_hq * k_d);
                const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shape);
                DeviceArray<uint8_t> d_sc(sc_b);
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
                const double dec_dev_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = kv::Format::seal2;
                    kv_buf.bind(dec);
                    dec.pos_dev = d_pos.get();
                    dec.max_ctx_tokens = 32768;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                const double dec_host_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = kv::Format::seal2;
                    kv_buf.bind(dec);
                    dec.pos0 = ctx - m;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                std::printf(
                    "  gqa_decode seal2 ctx=%4d M=%d: pos_dev=%.4f ms (10L=%.3f ms) host=%.4f ms\n",
                    ctx, m, dec_dev_ms, dec_dev_ms * 10.0, dec_host_ms);
            }
        }
    }
}

void build_tree_masks_and_depths(const std::vector<int32_t>& parents,
                                 std::vector<uint64_t>& masks, std::vector<int32_t>& depths) {
    const int n = static_cast<int>(parents.size());
    masks.assign(static_cast<std::size_t>(n), 0ULL);
    depths.assign(static_cast<std::size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        const int p = parents[static_cast<std::size_t>(i)];
        if (p < 0) {
            masks[static_cast<std::size_t>(i)] = 1ULL << i;
            depths[static_cast<std::size_t>(i)] = 0;
        } else {
            masks[static_cast<std::size_t>(i)] =
                masks[static_cast<std::size_t>(p)] | (1ULL << i);
            depths[static_cast<std::size_t>(i)] = depths[static_cast<std::size_t>(p)] + 1;
        }
    }
}

void test_gqa_tree_decode_case(const GpuContext& gpu, kv::Format fmt, int pos0,
                               const std::vector<int32_t>& parents, bool sparse, int budget,
                               uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const int m = static_cast<int>(parents.size());
    const int kv_len = pos0 + m;
    const int top_blocks = budget / k_qsa_r;

    std::vector<uint64_t> masks;
    std::vector<int32_t> depths;
    build_tree_masks_and_depths(parents, masks, depths);

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    DeviceArray<uint64_t> d_masks(masks);
    DeviceArray<int32_t> d_depths(depths);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});

    PackedKv kv_buf(fmt, kv_len, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), kv_len, shape);

    std::vector<int32_t> sel_blocks;
    std::vector<std::vector<int>> ref_keys(static_cast<std::size_t>(m));
    const int n_pool_committed = pos0 / k_qsa_r;
    if (sparse) {
        sel_blocks.assign(static_cast<std::size_t>(m) * top_blocks, -1);
        std::vector<int32_t> pool(static_cast<std::size_t>(n_pool_committed));
        std::iota(pool.begin(), pool.end(), 0);
        for (int mi = 0; mi < m; ++mi) {
            shuffle_i32(rng, pool);
            const int take = std::min(top_blocks, n_pool_committed);
            std::vector<int32_t> chosen(pool.begin(), pool.begin() + take);
            for (int j = 0; j < take; ++j) {
                sel_blocks[static_cast<std::size_t>(mi) * top_blocks + j] = chosen[static_cast<std::size_t>(j)];
            }
            const int ctx_eff = pos0 + depths[static_cast<std::size_t>(mi)] + 1;
            if (ctx_eff <= budget) {
                for (int t = 0; t < pos0; ++t) ref_keys[static_cast<std::size_t>(mi)].push_back(t);
            } else {
                std::sort(chosen.begin(), chosen.end());
                for (int32_t b : chosen) {
                    for (int r = 0; r < k_qsa_r; ++r) {
                        ref_keys[static_cast<std::size_t>(mi)].push_back(b * k_qsa_r + r);
                    }
                }
                for (int t = n_pool_committed * k_qsa_r; t < pos0; ++t) {
                    ref_keys[static_cast<std::size_t>(mi)].push_back(t);
                }
            }
            for (int j = 0; j < m; ++j) {
                if (((masks[static_cast<std::size_t>(mi)] >> j) & 1ULL) != 0ULL) {
                    ref_keys[static_cast<std::size_t>(mi)].push_back(pos0 + j);
                }
            }
        }
    } else {
        for (int mi = 0; mi < m; ++mi) {
            for (int t = 0; t < pos0; ++t) ref_keys[static_cast<std::size_t>(mi)].push_back(t);
            for (int j = 0; j < m; ++j) {
                if (((masks[static_cast<std::size_t>(mi)] >> j) & 1ULL) != 0ULL) {
                    ref_keys[static_cast<std::size_t>(mi)].push_back(pos0 + j);
                }
            }
        }
    }

    DeviceArray<int32_t> d_sel(sel_blocks);
    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(m, shape);
    const std::size_t union_ws_b =
        (sparse && m <= attn::k_gqa_max_m) ? attn::gqa_sparse_union_scratch_bytes(m, top_blocks)
                                           : 0;
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint8_t> d_union_ws(union_ws_b);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * k_hq * k_d);

    attn::GqaDecode dec{};
    dec.q = d_q.get();
    dec.m = m;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos_dev = d_pos.get();
    dec.max_ctx_tokens = kv_len;
    dec.selected_blocks = sparse ? d_sel.get() : nullptr;
    dec.top_blocks = sparse ? top_blocks : 0;
    dec.compress_ratio = k_qsa_r;
    dec.budget_tokens = budget;
    dec.scratch = d_dec_ws.get();
    dec.scratch_bytes = dec_ws_b;
    dec.out = d_out.get();
    dec.shape = shape;
    dec.sparse_union_scratch = union_ws_b > 0 ? d_union_ws.get() : nullptr;
    dec.sparse_union_scratch_bytes = union_ws_b;
    dec.tree_ancestor_masks = d_masks.get();
    dec.tree_depths = d_depths.get();
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    auto k_ref_all = k_all;
    auto v_ref_all = v_all;
    quantize_fp8_ref(fmt, k_ref_all, v_ref_all);
    const auto ref =
        cpu_gqa_ref(q_dec, k_ref_all, v_ref_all, nullptr, k_d, k_hq * k_d, m, pos0, k_hq, k_hkv,
                    k_d, &ref_keys);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2_err(got, ref);
    const double cos = cosine_sim(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_tree_%s_%s pos0=%d M=%d: rel=%.5f cos=%.6f\n",
                sparse ? "sparse" : "dense", std::string(kv::name_of(fmt)).c_str(), pos0, m, rel,
                cos);
}

void test_gqa_tree_decode_and_compact(const GpuContext& gpu) {
    const std::vector<int32_t> tree8{-1, 0, 1, 2, 0, 1, 4, 2};
    const std::vector<int32_t> tree12{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};

    for (kv::Format fmt :
         {kv::Format::bf16, kv::Format::fp8, kv::Format::seal4, kv::Format::seal42}) {
        test_gqa_tree_decode_case(gpu, fmt, 124, tree8, false, 2048, 1101 + static_cast<int>(fmt));
        test_gqa_tree_decode_case(gpu, fmt, 520, tree8, false, 2048, 1121 + static_cast<int>(fmt));
        test_gqa_tree_decode_case(gpu, fmt, 600, tree8, true, 256, 1141 + static_cast<int>(fmt));
        test_gqa_tree_decode_case(gpu, fmt, 600, tree12, false, 2048, 1161 + static_cast<int>(fmt));
        test_gqa_tree_decode_case(gpu, fmt, 600, tree12, true, 256, 1181 + static_cast<int>(fmt));
    }

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal4}) {
        Rng rng(1200 + static_cast<int>(fmt));
        const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
        constexpr int k_b = 4;
        constexpr int k_m = 8;
        constexpr int k_budget = 256;
        constexpr int k_top = k_budget / k_qsa_r;
        const std::array<int, k_b> pos0s{124, 520, 400, 600};
        const std::array<int, k_b> m_valids{8, 5, 0, 7};
        const std::array<int, k_b> actives{1, 1, 0, 1};
        const std::array<std::vector<int32_t>, k_b> lane_parents = {{
            {-1, 0, 1, 2, 0, 1, 4, 2},
            {-1, 0, 0, 1, 2},
            {-1},
            {-1, 0, 0, 1, 1, 2, 2},
        }};

        std::vector<uint64_t> h_masks(k_b * k_m, 0ULL);
        std::vector<int32_t> h_depths(k_b * k_m, 0);
        std::vector<int32_t> h_sel(static_cast<std::size_t>(k_b) * k_m * k_top, -1);
        std::vector<float> h_q(static_cast<std::size_t>(k_b) * k_m * k_hq * k_d, 0.0f);
        std::vector<attn::AttnLaneControl> h_lanes(k_b);
        std::vector<attn::AttnSlotPointers> h_slots(k_b);
        std::vector<std::unique_ptr<PackedKv>> kv_slots;
        std::vector<std::vector<float>> lane_k(k_b), lane_v(k_b), lane_q_ref(k_b);
        std::vector<std::vector<std::vector<int>>> lane_ref_keys(k_b);

        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            const int kv_len = pos0s[bi] + k_m;
            lane_k[bi] = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
            lane_v[bi] = randn_bf16(rng, static_cast<std::size_t>(kv_len) * k_hkv * k_d, 0.5);
            DeviceArray<uint16_t> dk(to_bf16(lane_k[bi])), dv(to_bf16(lane_v[bi]));
            kv_slots.push_back(std::make_unique<PackedKv>(fmt, kv_len, k_hkv, k_d));
            kv_slots.back()->pack_all(gpu, fmt, dk.get(), dv.get(), kv_len, shape);
            h_slots[bi].k_cache = kv_slots.back()->k_cache;
            h_slots[bi].v_cache = kv_slots.back()->v_cache;
            h_slots[bi].aux_cache = kv_slots.back()->aux_cache;
            h_slots[bi].k_sink = kv_slots.back()->k_sink;
            h_slots[bi].v_sink = kv_slots.back()->v_sink;
            h_slots[bi].k_win = kv_slots.back()->k_win;
            h_slots[bi].v_win = kv_slots.back()->v_win;
            h_lanes[bi].phys_slot = b;
            h_lanes[bi].active = actives[bi];
            h_lanes[bi].pos0 = pos0s[bi];
            h_lanes[bi].m_valid = m_valids[bi];
            h_lanes[bi].eff_splits = 2;

            if (!actives[bi]) continue;
            std::vector<uint64_t> lm;
            std::vector<int32_t> ld;
            build_tree_masks_and_depths(lane_parents[bi], lm, ld);
            for (int mi = 0; mi < m_valids[bi]; ++mi) {
                h_masks[bi * k_m + static_cast<std::size_t>(mi)] = lm[static_cast<std::size_t>(mi)];
                h_depths[bi * k_m + static_cast<std::size_t>(mi)] = ld[static_cast<std::size_t>(mi)];
            }
            lane_q_ref[bi] =
                randn_bf16(rng, static_cast<std::size_t>(m_valids[bi]) * k_hq * k_d, 0.5);
            std::copy(lane_q_ref[bi].begin(), lane_q_ref[bi].end(),
                      h_q.begin() + static_cast<std::ptrdiff_t>(bi * k_m * k_hq * k_d));

            const int n_pool = pos0s[bi] / k_qsa_r;
            std::vector<int32_t> pool(static_cast<std::size_t>(n_pool));
            std::iota(pool.begin(), pool.end(), 0);
            lane_ref_keys[bi].resize(static_cast<std::size_t>(m_valids[bi]));
            for (int mi = 0; mi < m_valids[bi]; ++mi) {
                shuffle_i32(rng, pool);
                const int take = std::min(k_top, n_pool);
                std::vector<int32_t> chosen(pool.begin(), pool.begin() + take);
                for (int j = 0; j < take; ++j) {
                    h_sel[(bi * k_m + static_cast<std::size_t>(mi)) * k_top + j] =
                        chosen[static_cast<std::size_t>(j)];
                }
                const int ctx_eff = pos0s[bi] + ld[static_cast<std::size_t>(mi)] + 1;
                if (ctx_eff <= k_budget) {
                    for (int t = 0; t < pos0s[bi]; ++t) {
                        lane_ref_keys[bi][static_cast<std::size_t>(mi)].push_back(t);
                    }
                } else {
                    std::sort(chosen.begin(), chosen.end());
                    for (int32_t blk : chosen) {
                        for (int r = 0; r < k_qsa_r; ++r) {
                            lane_ref_keys[bi][static_cast<std::size_t>(mi)].push_back(blk * k_qsa_r + r);
                        }
                    }
                    for (int t = n_pool * k_qsa_r; t < pos0s[bi]; ++t) {
                        lane_ref_keys[bi][static_cast<std::size_t>(mi)].push_back(t);
                    }
                }
                for (int j = 0; j < m_valids[bi]; ++j) {
                    if (((lm[static_cast<std::size_t>(mi)] >> j) & 1ULL) != 0ULL) {
                        lane_ref_keys[bi][static_cast<std::size_t>(mi)].push_back(pos0s[bi] + j);
                    }
                }
            }
        }

        DeviceArray<uint16_t> d_q(to_bf16(h_q));
        DeviceArray<uint64_t> d_masks(h_masks);
        DeviceArray<int32_t> d_depths(h_depths);
        DeviceArray<int32_t> d_sel(h_sel);
        DeviceArray<attn::AttnLaneControl> d_lanes(h_lanes);
        DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);
        const std::size_t dec_ws_b = attn::gqa_batch_decode_scratch_bytes(k_b, k_m, shape);
        const std::size_t union_ws_b =
            attn::gqa_batch_sparse_union_scratch_bytes(k_b, k_m, k_top);
        DeviceArray<uint8_t> d_dec_ws(dec_ws_b), d_union_ws(union_ws_b);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_b) * k_m * k_hq * k_d);

        attn::GqaDecodeBatched bd{};
        bd.q = d_q.get();
        bd.b_bucket = k_b;
        bd.m_stride = k_m;
        bd.format = fmt;
        bd.lanes_dev = d_lanes.get();
        bd.slots_dev = d_slots.get();
        bd.max_ctx_tokens = 640;
        bd.sparse_qsa = true;
        bd.selected_blocks = d_sel.get();
        bd.top_blocks = k_top;
        bd.compress_ratio = k_qsa_r;
        bd.budget_tokens = k_budget;
        bd.max_splits = 2;
        bd.scratch = d_dec_ws.get();
        bd.scratch_bytes = dec_ws_b;
        bd.out = d_out.get();
        bd.shape = shape;
        bd.sparse_union_scratch = d_union_ws.get();
        bd.sparse_union_scratch_bytes = union_ws_b;
        bd.tree_ancestor_masks = d_masks.get();
        bd.tree_depths = d_depths.get();
        bd.tree_stride = k_m;
        attn::gqa_decode_batched(bd, gpu.stream.get());
        gpu.sync();

        const auto got_all = bf16_download(d_out);
        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            if (!actives[bi]) continue;
            const auto ref =
                cpu_gqa_ref(lane_q_ref[bi], lane_k[bi], lane_v[bi], nullptr, k_d, k_hq * k_d,
                            m_valids[bi], pos0s[bi], k_hq, k_hkv, k_d, &lane_ref_keys[bi]);
            const std::size_t off = bi * k_m * k_hq * k_d;
            std::vector<float> got(got_all.begin() + static_cast<std::ptrdiff_t>(off),
                                   got_all.begin() + static_cast<std::ptrdiff_t>(off + ref.size()));
            const double rel = rel_l2_err(got, ref);
            const double cos = cosine_sim(got, ref);
            check_gqa_accuracy(fmt, rel, cos);
        }
        std::printf("  gqa_tree_batched_%s B=%d: PASS\n", std::string(kv::name_of(fmt)).c_str(),
                    k_b);
    }

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::seal4}) {
        for (int pos0 : {125, 400}) {
            Rng rng(1300 + pos0 + static_cast<int>(fmt));
            const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
            constexpr int k_m = 8;
            const std::vector<int32_t> path{0, 2, 5, 7};
            const int plen = static_cast<int>(path.size());
            const int tree_len = pos0 + k_m;
            const int final_len = pos0 + plen + 1;

            const auto k_tree = randn_bf16(rng, static_cast<std::size_t>(tree_len) * k_hkv * k_d, 0.5);
            const auto v_tree = randn_bf16(rng, static_cast<std::size_t>(tree_len) * k_hkv * k_d, 0.5);
            const auto k_next = randn_bf16(rng, static_cast<std::size_t>(k_hkv) * k_d, 0.5);
            const auto v_next = randn_bf16(rng, static_cast<std::size_t>(k_hkv) * k_d, 0.5);
            const auto q_next = randn_bf16(rng, static_cast<std::size_t>(k_hq) * k_d, 0.5);

            std::vector<float> k_ref(static_cast<std::size_t>(final_len) * k_hkv * k_d);
            std::vector<float> v_ref(static_cast<std::size_t>(final_len) * k_hkv * k_d);
            const std::size_t row_e = static_cast<std::size_t>(k_hkv) * k_d;
            std::copy_n(k_tree.data(), static_cast<std::size_t>(pos0) * row_e, k_ref.data());
            std::copy_n(v_tree.data(), static_cast<std::size_t>(pos0) * row_e, v_ref.data());
            for (int step = 0; step < plen; ++step) {
                const int src = pos0 + path[static_cast<std::size_t>(step)];
                std::copy_n(k_tree.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            k_ref.data() + static_cast<std::size_t>(pos0 + step) * row_e);
                std::copy_n(v_tree.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            v_ref.data() + static_cast<std::size_t>(pos0 + step) * row_e);
            }
            std::copy_n(k_next.data(), row_e,
                        k_ref.data() + static_cast<std::size_t>(pos0 + plen) * row_e);
            std::copy_n(v_next.data(), row_e,
                        v_ref.data() + static_cast<std::size_t>(pos0 + plen) * row_e);

            DeviceArray<uint16_t> dk_tree(to_bf16(k_tree)), dv_tree(to_bf16(v_tree));
            DeviceArray<uint16_t> dk_next(to_bf16(k_next)), dv_next(to_bf16(v_next));
            DeviceArray<uint16_t> dq_next(to_bf16(q_next));
            DeviceArray<int64_t> d_pos0(std::vector<int64_t>{pos0});
            DeviceArray<int32_t> d_path(path);
            DeviceArray<int32_t> d_plen(std::vector<int32_t>{plen});

            PackedKv kv_comp(fmt, std::max(tree_len, final_len), k_hkv, k_d);
            kv_comp.pack_all(gpu, fmt, dk_tree.get(), dv_tree.get(), tree_len, shape);

            attn::GqaCompactTreeKv cargs{};
            cargs.format = fmt;
            cargs.pos_dev = d_pos0.get();
            cargs.path_nodes_dev = d_path.get();
            cargs.path_len_dev = d_plen.get();
            cargs.max_nodes = k_m;
            cargs.k_cache = kv_comp.k_cache;
            cargs.v_cache = kv_comp.v_cache;
            cargs.k_sink = kv_comp.k_sink;
            cargs.v_sink = kv_comp.v_sink;
            cargs.k_win = kv_comp.k_win;
            cargs.v_win = kv_comp.v_win;
            cargs.shape = shape;
            attn::gqa_compact_tree_kv(cargs, gpu.stream.get());

            attn::GqaPackKv pack_next{};
            pack_next.format = fmt;
            pack_next.k = dk_next.get();
            pack_next.v = dv_next.get();
            pack_next.tokens = 1;
            pack_next.pos0 = pos0 + plen;
            pack_next.k_cache = kv_comp.k_cache;
            pack_next.v_cache = kv_comp.v_cache;
            pack_next.aux_cache = kv_comp.aux_cache;
            pack_next.k_sink = kv_comp.k_sink;
            pack_next.v_sink = kv_comp.v_sink;
            pack_next.k_win = kv_comp.k_win;
            pack_next.v_win = kv_comp.v_win;
            pack_next.shape = shape;
            attn::gqa_pack_kv(pack_next, gpu.stream.get());

            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_hq) * k_d);
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(1, shape);
            DeviceArray<uint8_t> d_sc(sc_b);
            attn::GqaDecode dec{};
            dec.q = dq_next.get();
            dec.m = 1;
            dec.format = fmt;
            kv_comp.bind(dec);
            dec.pos0 = pos0 + plen;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_out.get();
            dec.shape = shape;
            attn::gqa_decode(dec, gpu.stream.get());
            gpu.sync();

            quantize_fp8_ref(fmt, k_ref, v_ref);
            const auto ref =
                cpu_gqa_ref(q_next, k_ref, v_ref, nullptr, k_d, k_hq * k_d, 1, pos0 + plen, k_hq,
                            k_hkv, k_d, nullptr);
            const auto got = bf16_download(d_out);
            const double rel = rel_l2_err(got, ref);
            const double cos = cosine_sim(got, ref);
            check_gqa_accuracy(fmt, rel, cos);
            std::printf("  gqa_compact_tree_kv_%s pos0=%d: rel=%.5f cos=%.6f\n",
                        std::string(kv::name_of(fmt)).c_str(), pos0, rel, cos);
        }
    }

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal4}) {
        Rng rng(1400 + static_cast<int>(fmt));
        const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
        constexpr int k_layers = 2;
        constexpr int k_m = 8;
        constexpr int k_pos0 = 125;
        const std::vector<int32_t> path{0, 1, 4, 6};
        const int plen = static_cast<int>(path.size());
        const int tree_len = k_pos0 + k_m;
        const int final_len = k_pos0 + plen + 1;
        const std::size_t row_e = static_cast<std::size_t>(k_hkv) * k_d;

        std::vector<std::unique_ptr<PackedKv>> kv_layers;
        std::vector<std::vector<float>> k_refs(k_layers), v_refs(k_layers);
        const auto q_next = randn_bf16(rng, static_cast<std::size_t>(k_hq) * k_d, 0.5);
        DeviceArray<uint16_t> dq_next(to_bf16(q_next));
        DeviceArray<int64_t> d_pos0(std::vector<int64_t>{k_pos0});
        DeviceArray<int32_t> d_path(path);
        DeviceArray<int32_t> d_plen(std::vector<int32_t>{plen});

        attn::GqaCompactTreeKvMulti multi{};
        multi.format = fmt;
        multi.pos_dev = d_pos0.get();
        multi.path_nodes_dev = d_path.get();
        multi.path_len_dev = d_plen.get();
        multi.max_nodes = k_m;
        multi.layers = k_layers;
        multi.shape = shape;
        std::vector<std::vector<float>> k_nexts(k_layers), v_nexts(k_layers);
        for (int l = 0; l < k_layers; ++l) {
            const auto kt = randn_bf16(rng, static_cast<std::size_t>(tree_len) * row_e, 0.5);
            const auto vt = randn_bf16(rng, static_cast<std::size_t>(tree_len) * row_e, 0.5);
            k_nexts[static_cast<std::size_t>(l)] = randn_bf16(rng, row_e, 0.5);
            v_nexts[static_cast<std::size_t>(l)] = randn_bf16(rng, row_e, 0.5);
            k_refs[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(final_len) * row_e);
            v_refs[static_cast<std::size_t>(l)].resize(static_cast<std::size_t>(final_len) * row_e);
            std::copy_n(kt.data(), static_cast<std::size_t>(k_pos0) * row_e,
                        k_refs[static_cast<std::size_t>(l)].data());
            std::copy_n(vt.data(), static_cast<std::size_t>(k_pos0) * row_e,
                        v_refs[static_cast<std::size_t>(l)].data());
            for (int step = 0; step < plen; ++step) {
                const int src = k_pos0 + path[static_cast<std::size_t>(step)];
                std::copy_n(kt.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            k_refs[static_cast<std::size_t>(l)].data() +
                                static_cast<std::size_t>(k_pos0 + step) * row_e);
                std::copy_n(vt.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            v_refs[static_cast<std::size_t>(l)].data() +
                                static_cast<std::size_t>(k_pos0 + step) * row_e);
            }
            std::copy_n(k_nexts[static_cast<std::size_t>(l)].data(), row_e,
                        k_refs[static_cast<std::size_t>(l)].data() +
                            static_cast<std::size_t>(k_pos0 + plen) * row_e);
            std::copy_n(v_nexts[static_cast<std::size_t>(l)].data(), row_e,
                        v_refs[static_cast<std::size_t>(l)].data() +
                            static_cast<std::size_t>(k_pos0 + plen) * row_e);
            DeviceArray<uint16_t> dkt(to_bf16(kt)), dvt(to_bf16(vt));
            kv_layers.push_back(
                std::make_unique<PackedKv>(fmt, std::max(tree_len, final_len), k_hkv, k_d));
            kv_layers.back()->pack_all(gpu, fmt, dkt.get(), dvt.get(), tree_len, shape);
            multi.k_cache[l] = kv_layers.back()->k_cache;
            multi.v_cache[l] = kv_layers.back()->v_cache;
            multi.k_sink[l] = kv_layers.back()->k_sink;
            multi.v_sink[l] = kv_layers.back()->v_sink;
            multi.k_win[l] = kv_layers.back()->k_win;
            multi.v_win[l] = kv_layers.back()->v_win;
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        SEPPIA_TEST_CHECK(
            cudaStreamBeginCapture(gpu.stream.get(), cudaStreamCaptureModeThreadLocal) ==
            cudaSuccess);
        attn::gqa_compact_tree_kv_multi(multi, gpu.stream.get());
        SEPPIA_TEST_CHECK(cudaStreamEndCapture(gpu.stream.get(), &graph) == cudaSuccess);
        SEPPIA_TEST_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
        SEPPIA_TEST_CHECK(cudaGraphLaunch(exec, gpu.stream.get()) == cudaSuccess);
        gpu.sync();
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        for (int l = 0; l < k_layers; ++l) {
            DeviceArray<uint16_t> dkn(to_bf16(k_nexts[static_cast<std::size_t>(l)]));
            DeviceArray<uint16_t> dvn(to_bf16(v_nexts[static_cast<std::size_t>(l)]));
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = dkn.get();
            pk.v = dvn.get();
            pk.tokens = 1;
            pk.pos0 = k_pos0 + plen;
            pk.shape = shape;
            kv_layers[static_cast<std::size_t>(l)]->bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());

            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_hq) * k_d);
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(1, shape);
            DeviceArray<uint8_t> d_sc(sc_b);
            attn::GqaDecode dec{};
            dec.q = dq_next.get();
            dec.m = 1;
            dec.format = fmt;
            kv_layers[static_cast<std::size_t>(l)]->bind(dec);
            dec.pos0 = k_pos0 + plen;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_out.get();
            dec.shape = shape;
            attn::gqa_decode(dec, gpu.stream.get());
            gpu.sync();

            const auto ref = cpu_gqa_ref(q_next, k_refs[static_cast<std::size_t>(l)],
                                         v_refs[static_cast<std::size_t>(l)], nullptr, k_d,
                                         k_hq * k_d, 1, k_pos0 + plen, k_hq, k_hkv, k_d, nullptr);
            const auto got = bf16_download(d_out);
            check_gqa_accuracy(fmt, rel_l2_err(got, ref), cosine_sim(got, ref));
        }

        constexpr int k_b = 4;
        const std::array<int, k_b> b_pos0{125, 400, 300, 127};
        const std::array<int, k_b> b_act{1, 1, 0, 1};
        const std::array<std::vector<int32_t>, k_b> b_paths = {{
            {0, 2, 5},
            {0, 1, 3, 7},
            {0},
            {0, 3},
        }};
        std::vector<attn::AttnLaneControl> h_lanes(k_b);
        std::vector<attn::AttnSlotPointers> h_slots(k_b);
        std::vector<int32_t> h_pnodes(static_cast<std::size_t>(k_b) * k_m, 0);
        std::vector<int32_t> h_plens(k_b, 0);
        std::vector<std::unique_ptr<PackedKv>> b_kvs;
        std::vector<std::vector<float>> b_kref(k_b), b_vref(k_b), b_kn(k_b), b_vn(k_b);
        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            const int pl = static_cast<int>(b_paths[bi].size());
            const int tlen = b_pos0[bi] + k_m;
            const int flen = b_pos0[bi] + pl + 1;
            const auto kt = randn_bf16(rng, static_cast<std::size_t>(tlen) * row_e, 0.5);
            const auto vt = randn_bf16(rng, static_cast<std::size_t>(tlen) * row_e, 0.5);
            b_kn[bi] = randn_bf16(rng, row_e, 0.5);
            b_vn[bi] = randn_bf16(rng, row_e, 0.5);
            b_kref[bi].resize(static_cast<std::size_t>(flen) * row_e);
            b_vref[bi].resize(static_cast<std::size_t>(flen) * row_e);
            std::copy_n(kt.data(), static_cast<std::size_t>(b_pos0[bi]) * row_e, b_kref[bi].data());
            std::copy_n(vt.data(), static_cast<std::size_t>(b_pos0[bi]) * row_e, b_vref[bi].data());
            for (int s = 0; s < pl; ++s) {
                h_pnodes[bi * k_m + static_cast<std::size_t>(s)] =
                    b_paths[bi][static_cast<std::size_t>(s)];
                const int src = b_pos0[bi] + b_paths[bi][static_cast<std::size_t>(s)];
                std::copy_n(kt.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            b_kref[bi].data() + static_cast<std::size_t>(b_pos0[bi] + s) * row_e);
                std::copy_n(vt.data() + static_cast<std::size_t>(src) * row_e, row_e,
                            b_vref[bi].data() + static_cast<std::size_t>(b_pos0[bi] + s) * row_e);
            }
            std::copy_n(b_kn[bi].data(), row_e,
                        b_kref[bi].data() + static_cast<std::size_t>(b_pos0[bi] + pl) * row_e);
            std::copy_n(b_vn[bi].data(), row_e,
                        b_vref[bi].data() + static_cast<std::size_t>(b_pos0[bi] + pl) * row_e);
            h_plens[bi] = b_act[bi] ? pl : 0;
            DeviceArray<uint16_t> dkt(to_bf16(kt)), dvt(to_bf16(vt));
            b_kvs.push_back(std::make_unique<PackedKv>(fmt, std::max(tlen, flen), k_hkv, k_d));
            b_kvs.back()->pack_all(gpu, fmt, dkt.get(), dvt.get(), tlen, shape);
            h_slots[bi].k_cache = b_kvs.back()->k_cache;
            h_slots[bi].v_cache = b_kvs.back()->v_cache;
            h_slots[bi].aux_cache = b_kvs.back()->aux_cache;
            h_slots[bi].k_sink = b_kvs.back()->k_sink;
            h_slots[bi].v_sink = b_kvs.back()->v_sink;
            h_slots[bi].k_win = b_kvs.back()->k_win;
            h_slots[bi].v_win = b_kvs.back()->v_win;
            h_lanes[bi].phys_slot = b;
            h_lanes[bi].active = b_act[bi];
            h_lanes[bi].pos0 = b_pos0[bi];
            h_lanes[bi].m_valid = k_m;
            h_lanes[bi].eff_splits = 1;
        }
        DeviceArray<attn::AttnLaneControl> db_lanes(h_lanes);
        DeviceArray<attn::AttnSlotPointers> db_slots(h_slots);
        DeviceArray<int32_t> db_pnodes(h_pnodes), db_plens(h_plens);
        attn::GqaCompactTreeKvBatched bc{};
        bc.format = fmt;
        bc.b_bucket = k_b;
        bc.m_stride = k_m;
        bc.lanes_dev = db_lanes.get();
        bc.slots_dev = db_slots.get();
        bc.path_nodes_dev = db_pnodes.get();
        bc.path_lens_dev = db_plens.get();
        bc.shape = shape;
        attn::gqa_compact_tree_kv_batched(bc, gpu.stream.get());
        gpu.sync();

        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            if (!b_act[bi]) continue;
            const int pl = static_cast<int>(b_paths[bi].size());
            DeviceArray<uint16_t> dkn(to_bf16(b_kn[bi])), dvn(to_bf16(b_vn[bi]));
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = dkn.get();
            pk.v = dvn.get();
            pk.tokens = 1;
            pk.pos0 = b_pos0[bi] + pl;
            pk.shape = shape;
            b_kvs[bi]->bind(pk);
            attn::gqa_pack_kv(pk, gpu.stream.get());

            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_hq) * k_d);
            const std::size_t sc_b = attn::gqa_decode_scratch_bytes(1, shape);
            DeviceArray<uint8_t> d_sc(sc_b);
            attn::GqaDecode dec{};
            dec.q = dq_next.get();
            dec.m = 1;
            dec.format = fmt;
            b_kvs[bi]->bind(dec);
            dec.pos0 = b_pos0[bi] + pl;
            dec.scratch = d_sc.get();
            dec.scratch_bytes = sc_b;
            dec.out = d_out.get();
            dec.shape = shape;
            attn::gqa_decode(dec, gpu.stream.get());
            gpu.sync();

            const auto ref = cpu_gqa_ref(q_next, b_kref[bi], b_vref[bi], nullptr, k_d, k_hq * k_d,
                                         1, b_pos0[bi] + pl, k_hq, k_hkv, k_d, nullptr);
            const auto got = bf16_download(d_out);
            check_gqa_accuracy(fmt, rel_l2_err(got, ref), cosine_sim(got, ref));
        }
        std::printf("  gqa_compact_tree_kv_multi(graph)+batched_%s: PASS\n",
                    std::string(kv::name_of(fmt)).c_str());
    }
}

void test_gqa_seal4_m1_sparse_tree_deferred_qsa(const GpuContext& gpu) {
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2051, 0, k_qsa_r, true), 512);
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2051, 0, k_qsa_r, false), 513);
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2051, 3, k_qsa_r, true), 512);
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2051, 3, k_qsa_r, false), 513);
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2052, 0, k_qsa_r, true), 513);
    SEPPIA_TEST_EQ(attn::qsa_committed_blocks(2052, 0, k_qsa_r, false), 513);

    Rng rng(1501);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_p0 = 2051;
    constexpr int k_ctx = k_p0 + 1;
    constexpr int k_committed = k_p0 / k_qsa_r;
    constexpr int k_max_blocks = k_committed + 1;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;
    const int gqa = shape.gqa();

    auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.45);
    auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_hkv * k_d, 0.45);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(k_hq) * k_d, 0.45);
    for (int g = 0; g < k_hkv; ++g) {
        const std::size_t k_off = (static_cast<std::size_t>(k_p0) * k_hkv + g) * k_d;
        const std::size_t q_off = static_cast<std::size_t>(g * gqa) * k_d;
        for (int d = 0; d < k_d; ++d) {
            k_all[k_off + d] = round_bf16_f32(2.5f * q_dec[q_off + d]);
            v_all[k_off + d] = round_bf16_f32(4.0f * v_all[k_off + d] + ((d & 1) ? 1.5f : -1.5f));
        }
    }

    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(k_p0) * k_qsa_d, 0.6);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_qsa_hq) * k_qsa_d, 0.6);
    for (float& x : q_idx) x = round_bf16_f32(std::abs(x) + 0.35f);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool_poison(static_cast<std::size_t>(k_max_blocks) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool_clean(static_cast<std::size_t>(k_max_blocks) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k_idx_raw.get();
    app.k_norm_weight = d_k_norm_w.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rotary;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_qsa_r;
    app.tokens = k_p0;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool_poison.get();
    attn::qsa_index_append(app, gpu.stream.get());
    gpu.sync();

    auto h_pool_poison = d_k_pool_poison.download();
    auto h_pool_clean = h_pool_poison;
    std::fill_n(h_pool_poison.data() + static_cast<std::size_t>(k_committed) * k_qsa_d, k_qsa_d,
                uint8_t{0x7Eu});
    std::fill_n(h_pool_clean.data() + static_cast<std::size_t>(k_committed) * k_qsa_d, k_qsa_d,
                uint8_t{0x00u});
    d_k_pool_poison.upload(h_pool_poison);
    d_k_pool_clean.upload(h_pool_clean);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_dec(to_bf16(q_dec));
    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_p0});
    DeviceArray<uint64_t> d_mask(std::vector<uint64_t>{1ULL});
    DeviceArray<int32_t> d_depth(std::vector<int32_t>{0});

    PackedKv kv_buf(kv::Format::seal4, k_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, kv::Format::seal4, d_k_in.get(), d_v_in.get(), k_ctx, shape);

    const std::size_t dec_ws_b = attn::gqa_decode_scratch_bytes(1, shape);
    DeviceArray<uint8_t> d_dec_ws(dec_ws_b);
    DeviceArray<uint16_t> d_out_dense(static_cast<std::size_t>(k_hq) * k_d);
    {
        attn::GqaDecode dense_dec{};
        dense_dec.q = d_q_dec.get();
        dense_dec.m = 1;
        dense_dec.format = kv::Format::seal4;
        kv_buf.bind(dense_dec);
        dense_dec.pos_dev = d_pos.get();
        dense_dec.max_ctx_tokens = k_ctx;
        dense_dec.scratch = d_dec_ws.get();
        dense_dec.scratch_bytes = dec_ws_b;
        dense_dec.out = d_out_dense.get();
        dense_dec.shape = shape;
        attn::gqa_decode(dense_dec, gpu.stream.get());
        gpu.sync();
    }
    const auto got_dense = bf16_download(d_out_dense);

    for (int budget : {2048, 1024}) {
        const int top_blocks = budget / k_qsa_r;
        const std::size_t sel_ws_b = attn::qsa_index_select_scratch_bytes(1, k_max_blocks);
        DeviceArray<uint8_t> d_sel_ws(sel_ws_b);
        DeviceArray<int32_t> d_sel_poison(top_blocks);
        DeviceArray<int32_t> d_sel_clean(top_blocks);
        DeviceArray<int32_t> d_cnt_poison(1);
        DeviceArray<int32_t> d_cnt_clean(1);

        attn::QsaIndexSelect sel{};
        sel.q_idx = d_q_idx.get();
        sel.k_pool_fp8 = d_k_pool_poison.get();
        sel.m = 1;
        sel.q_heads = k_qsa_hq;
        sel.head_dim = k_qsa_d;
        sel.compress_ratio = k_qsa_r;
        sel.budget_tokens = budget;
        sel.pos_dev = d_pos.get();
        sel.max_blocks = k_max_blocks;
        sel.scratch = d_sel_ws.get();
        sel.scratch_bytes = sel_ws_b;
        sel.selected_blocks = d_sel_poison.get();
        sel.selected_counts = d_cnt_poison.get();
        sel.committed_only = true;
        attn::qsa_index_select(sel, gpu.stream.get());

        sel.k_pool_fp8 = d_k_pool_clean.get();
        sel.selected_blocks = d_sel_clean.get();
        sel.selected_counts = d_cnt_clean.get();
        attn::qsa_index_select(sel, gpu.stream.get());

        DeviceArray<uint16_t> d_out_tree(static_cast<std::size_t>(k_hq) * k_d);
        attn::GqaDecode tree_dec{};
        tree_dec.q = d_q_dec.get();
        tree_dec.m = 1;
        tree_dec.format = kv::Format::seal4;
        kv_buf.bind(tree_dec);
        tree_dec.pos_dev = d_pos.get();
        tree_dec.max_ctx_tokens = k_ctx;
        tree_dec.selected_blocks = d_sel_poison.get();
        tree_dec.top_blocks = top_blocks;
        tree_dec.compress_ratio = k_qsa_r;
        tree_dec.budget_tokens = budget;
        tree_dec.scratch = d_dec_ws.get();
        tree_dec.scratch_bytes = dec_ws_b;
        tree_dec.out = d_out_tree.get();
        tree_dec.shape = shape;
        tree_dec.tree_ancestor_masks = d_mask.get();
        tree_dec.tree_depths = d_depth.get();
        attn::gqa_decode(tree_dec, gpu.stream.get());
        gpu.sync();

        const auto got_sel = d_sel_poison.download();
        const auto ref_sel = d_sel_clean.download();
        const auto got_cnt = d_cnt_poison.download();
        const auto ref_cnt = d_cnt_clean.download();
        SEPPIA_TEST_EQ(got_cnt[0], top_blocks);
        SEPPIA_TEST_EQ(ref_cnt[0], top_blocks);
        for (int i = 0; i < top_blocks; ++i) {
            SEPPIA_TEST_CHECK(got_sel[static_cast<std::size_t>(i)] >= 0 &&
                              got_sel[static_cast<std::size_t>(i)] < k_committed);
            SEPPIA_TEST_EQ(got_sel[static_cast<std::size_t>(i)],
                           ref_sel[static_cast<std::size_t>(i)]);
        }

        std::vector<std::vector<int>> ref_keys(1);
        for (int i = 0; i < top_blocks; ++i) {
            const int blk = got_sel[static_cast<std::size_t>(i)];
            for (int r = 0; r < k_qsa_r; ++r) ref_keys[0].push_back(blk * k_qsa_r + r);
        }
        for (int t = k_committed * k_qsa_r; t < k_ctx; ++t) ref_keys[0].push_back(t);

        const auto ref_cpu = cpu_gqa_ref(q_dec, k_all, v_all, nullptr, k_d, k_hq * k_d, 1, k_p0,
                                         k_hq, k_hkv, k_d, &ref_keys);
        const auto got_tree = bf16_download(d_out_tree);
        const double rel = rel_l2_err(got_tree, ref_cpu);
        const double cos = cosine_sim(got_tree, ref_cpu);
        check_gqa_accuracy(kv::Format::seal4, rel, cos);
        if (budget == 2048) {
            const double dense_rel = rel_l2_err(got_tree, got_dense);
            SEPPIA_TEST_CHECK(dense_rel < 5e-3);
        }

        constexpr int k_b = 2;
        std::vector<attn::AttnLaneControl> h_lanes(k_b);
        h_lanes[0] = attn::AttnLaneControl{
            0, 1, k_p0, k_p0, 1, attn::qsa_committed_blocks(k_p0, 0, k_qsa_r, true), 2, 0};
        h_lanes[1] = attn::AttnLaneControl{0, 0, 0, 0, 0, 0, 1, 0};
        std::vector<attn::AttnSlotPointers> h_slots(1);
        h_slots[0].k_cache = kv_buf.k_cache;
        h_slots[0].v_cache = kv_buf.v_cache;
        h_slots[0].aux_cache = kv_buf.aux_cache;
        h_slots[0].k_sink = kv_buf.k_sink;
        h_slots[0].v_sink = kv_buf.v_sink;
        h_slots[0].k_win = kv_buf.k_win;
        h_slots[0].v_win = kv_buf.v_win;
        h_slots[0].qsa_pool_fp8 = d_k_pool_poison.get();

        std::vector<float> h_q_idx_b(static_cast<std::size_t>(k_b) * k_qsa_hq * k_qsa_d, 0.0f);
        std::copy(q_idx.begin(), q_idx.end(), h_q_idx_b.begin());
        std::vector<float> h_q_b(static_cast<std::size_t>(k_b) * k_hq * k_d, 0.0f);
        std::copy(q_dec.begin(), q_dec.end(), h_q_b.begin());
        DeviceArray<uint16_t> d_q_idx_b(to_bf16(h_q_idx_b));
        DeviceArray<uint16_t> d_q_b(to_bf16(h_q_b));
        DeviceArray<attn::AttnLaneControl> d_lanes(h_lanes);
        DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);
        DeviceArray<uint64_t> d_bmasks(std::vector<uint64_t>{1ULL, 1ULL});
        DeviceArray<int32_t> d_bdepths(std::vector<int32_t>{0, 0});

        const std::size_t bsel_ws_b =
            attn::qsa_batch_index_select_scratch_bytes(k_b, 1, k_max_blocks);
        DeviceArray<uint8_t> d_bsel_ws(bsel_ws_b);
        DeviceArray<int32_t> d_bsel(static_cast<std::size_t>(k_b) * top_blocks);
        DeviceArray<int32_t> d_bcnt(k_b);
        attn::QsaIndexSelectBatched bsel{};
        bsel.q_idx = d_q_idx_b.get();
        bsel.b_bucket = k_b;
        bsel.m_stride = 1;
        bsel.q_heads = k_qsa_hq;
        bsel.head_dim = k_qsa_d;
        bsel.compress_ratio = k_qsa_r;
        bsel.budget_tokens = budget;
        bsel.max_qsa_blocks = k_max_blocks;
        bsel.lanes_dev = d_lanes.get();
        bsel.slots_dev = d_slots.get();
        bsel.scratch = d_bsel_ws.get();
        bsel.scratch_bytes = bsel_ws_b;
        bsel.selected_blocks = d_bsel.get();
        bsel.selected_counts = d_bcnt.get();
        bsel.committed_only = true;
        attn::qsa_index_select_batched(bsel, gpu.stream.get());

        const std::size_t bdec_ws_b = attn::gqa_batch_decode_scratch_bytes(k_b, 1, shape);
        DeviceArray<uint8_t> d_bdec_ws(bdec_ws_b);
        DeviceArray<uint16_t> d_bout(static_cast<std::size_t>(k_b) * k_hq * k_d);
        attn::GqaDecodeBatched bdec{};
        bdec.q = d_q_b.get();
        bdec.b_bucket = k_b;
        bdec.m_stride = 1;
        bdec.format = kv::Format::seal4;
        bdec.lanes_dev = d_lanes.get();
        bdec.slots_dev = d_slots.get();
        bdec.max_ctx_tokens = k_ctx;
        bdec.sparse_qsa = true;
        bdec.selected_blocks = d_bsel.get();
        bdec.top_blocks = top_blocks;
        bdec.compress_ratio = k_qsa_r;
        bdec.budget_tokens = budget;
        bdec.max_splits = 2;
        bdec.scratch = d_bdec_ws.get();
        bdec.scratch_bytes = bdec_ws_b;
        bdec.out = d_bout.get();
        bdec.shape = shape;
        bdec.tree_ancestor_masks = d_bmasks.get();
        bdec.tree_depths = d_bdepths.get();
        bdec.tree_stride = 1;
        attn::gqa_decode_batched(bdec, gpu.stream.get());
        gpu.sync();

        const auto got_bsel = d_bsel.download();
        const auto got_bcnt = d_bcnt.download();
        SEPPIA_TEST_EQ(got_bcnt[0], top_blocks);
        for (int i = 0; i < top_blocks; ++i) {
            SEPPIA_TEST_EQ(got_bsel[static_cast<std::size_t>(i)],
                           got_sel[static_cast<std::size_t>(i)]);
        }
        const auto got_bout_all = bf16_download(d_bout);
        const std::vector<float> got_bout(got_bout_all.begin(),
                                          got_bout_all.begin() + static_cast<std::ptrdiff_t>(k_hq * k_d));
        const double brel = rel_l2_err(got_bout, ref_cpu);
        const double bcos = cosine_sim(got_bout, ref_cpu);
        check_gqa_accuracy(kv::Format::seal4, brel, bcos);
        SEPPIA_TEST_CHECK(rel_l2_err(got_bout, got_tree) < 5e-3);
        std::printf("  gqa_seal4_m1_sparse_tree_deferred p0=%d budget=%d: rel=%.5f cos=%.6f brel=%.5f\n",
                    k_p0, budget, rel, cos, brel);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return 0;
    GpuContext gpu;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        run_benchmarks(gpu);
        return 0;
    }

    std::printf("L0 kernels_gqa_qsa (head_dim=%d q=%d kv=%d)\n", k_d, k_hq, k_hkv);
    test_gqa_dense_format(gpu, kv::Format::bf16, 192, 1, false, false, false, 101);
    test_gqa_dense_format(gpu, kv::Format::bf16, 517, 8, true, true, true, 102);
    test_gqa_dense_format(gpu, kv::Format::fp8, 517, 1, true, false, false, 103);
    test_gqa_dense_format(gpu, kv::Format::fp8, 517, 8, true, true, true, 104);
    test_gqa_dense_format(gpu, kv::Format::seal2, 540, 1, true, false, false, 105);
    test_gqa_dense_format(gpu, kv::Format::seal2, 540, 8, true, true, true, 106);
    test_gqa_dense_format(gpu, kv::Format::seal3, 540, 1, false, false, false, 107);
    test_gqa_dense_format(gpu, kv::Format::seal3, 540, 8, true, true, true, 108);
    test_gqa_dense_format(gpu, kv::Format::seal42, 64, 1, true, false, true, 109);
    test_gqa_dense_format(gpu, kv::Format::seal42, 128, 8, true, true, true, 110);
    test_gqa_dense_format(gpu, kv::Format::seal42, 367, 1, true, false, true, 111);
    test_gqa_dense_format(gpu, kv::Format::seal42, 368, 8, true, true, true, 112);
    test_gqa_dense_format(gpu, kv::Format::seal42, 369, 8, true, false, true, 113);
    test_gqa_dense_format(gpu, kv::Format::seal42, 2048, 1, true, true, true, 114);
    test_gqa_dense_format(gpu, kv::Format::seal42, 2056, 8, true, true, true, 115);
    test_gqa_dense_format(gpu, kv::Format::seal4, 64, 1, true, false, true, 116);
    test_gqa_dense_format(gpu, kv::Format::seal4, 540, 1, true, false, true, 117);
    test_gqa_dense_format(gpu, kv::Format::seal4, 540, 4, true, true, true, 118);
    test_gqa_dense_format(gpu, kv::Format::seal4, 2056, 8, true, true, true, 119);

    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::bf16, 1, 145, 256, 200);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::bf16, 8, 613, 256, 201);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::fp8, 1, 613, 256, 202);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::seal2, 8, 613, 256, 203);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::seal3, 1, 613, 256, 204);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::seal42, 8, 613, 256, 205);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::seal4, 1, 613, 256, 206);
    test_qsa_indexer_and_sparse_decode(gpu, kv::Format::seal4, 8, 613, 256, 207);

    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::bf16, 333, 0, 256, true, 301);
    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::bf16, 405, 368, 256, false, 302);
    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::fp8, 333, 0, 256, true, 303);
    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::seal2, 333, 0, 256, true, 304);
    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::seal3, 405, 368, 256, true, 305);
    test_qsa_tc_and_sparse_prefill(gpu, kv::Format::seal42, 405, 368, 256, true, 306);

    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal2, 401);
    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal3, 402);
    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal42, 407);
    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal4, 409);
    test_qsa_save_tail_spec_rollback(gpu, 408);
    test_gqa_short_ctx_decode(gpu, kv::Format::seal2, 64, 1, true, 403);
    test_gqa_short_ctx_decode(gpu, kv::Format::seal2, 128, 8, true, 404);
    test_gqa_short_ctx_decode(gpu, kv::Format::seal2, 256, 8, false, 405);
    test_gqa_short_ctx_decode(gpu, kv::Format::bf16, 128, 8, true, 406);

    test_gqa_sparse_union_parity(gpu);
    test_gqa_sparse_union_graph_long_ctx(gpu, 560);
    test_gqa_sparse_union_1m_long_ctx(gpu, 580);
    test_gqa_prefill_seal42_long_ctx(gpu, 601);
    test_gqa_prefill_seal42_multiwave(gpu, 612);
    test_gqa_prefill_seal42_extend_gate(gpu, 625);
    test_gqa_prefill_sparse_1w_parity(gpu, 650);
    test_qsa_score_tc_small_m(gpu, 701);
    test_qsa_select_topk_exact(gpu, 801);
    test_qsa_select_topk_determinism(gpu, 850);
    test_qsa_select_topk_multi_cta_parity(gpu, 890);
    test_gqa_seal4_extreme_v_scale(gpu, 901);
    test_gqa_seal4_batched_parity(gpu, 920);
    test_qsa_index_select_parity_and_adversarial(gpu, 950);
    test_qsa_idx_prep_batched_mrope_parity(gpu, 960);
    test_qsa_prefill_u16_parity(gpu, 970);
    test_gqa_prefill_sparse_grouped_u8_parity(gpu, 980);
    test_gqa_tree_decode_and_compact(gpu);
    test_gqa_seal4_m1_sparse_tree_deferred_qsa(gpu);

    std::printf("PASS: kernels_gqa_qsa\n");
    return 0;
}
