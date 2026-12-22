#include "l0_common.h"

#include "core/cuda/graph.h"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace gdn = seppia::kernels::gdn;

namespace {

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }
double softplus_f64(double x) noexcept { return x > 20.0 ? x : std::log1p(std::exp(x)); }

std::vector<double> to_f64(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

double cosine_f64(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = ref[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? (dot / denom) : (na == 0.0 && nb == 0.0 ? 1.0 : 0.0);
}

double max_abs_f64(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    return worst;
}

struct ConvRef {
    std::vector<double> out;
    std::vector<double> state;
};

ConvRef conv1d_silu_ref(const std::vector<float>& x, const std::vector<float>& w,
                        const std::vector<float>* state_in, int tokens, int channels, int conv_k) {
    ConvRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * channels);
    r.state.assign(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    std::vector<double> hist(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<double>((*state_in)[i]);
    }
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < channels; ++c) {
            const double xt = static_cast<double>(x[static_cast<std::size_t>(t) * channels + c]);
            double acc = 0.0;
            for (int j = 0; j < conv_k - 1; ++j) {
                acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + j]) *
                       hist[static_cast<std::size_t>(j) * channels + c];
            }
            acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + (conv_k - 1)]) * xt;
            r.out[static_cast<std::size_t>(t) * channels + c] = silu_f64(acc);
            for (int j = 0; j < conv_k - 2; ++j) {
                hist[static_cast<std::size_t>(j) * channels + c] =
                    hist[static_cast<std::size_t>(j + 1) * channels + c];
            }
            hist[static_cast<std::size_t>(conv_k - 2) * channels + c] = xt;
        }
    }
    r.state = std::move(hist);
    return r;
}

struct DeltaRef {
    std::vector<double> out;
    std::vector<double> state;
};

DeltaRef delta_rule_ref(const gdn::Shape& s, const std::vector<float>& qkv, int stride, int q_off,
                        int k_off, int v_off, const std::vector<float>& g,
                        const std::vector<float>& beta, const std::vector<float>* state_in,
                        int tokens) {
    const int d = s.head_dim;
    const int hv = s.v_heads;
    const int hk_count = s.k_heads;
    const int v_per_k = s.v_per_k();
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

    DeltaRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * hv * d, 0.0);
    r.state.assign(s.recurrent_state_elems(), 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < r.state.size(); ++i) {
            r.state[i] = static_cast<double>((*state_in)[i]);
        }
    }

    std::vector<double> q_norm(static_cast<std::size_t>(hk_count) * d);
    std::vector<double> k_norm(static_cast<std::size_t>(hk_count) * d);

    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * stride;
        for (int hk = 0; hk < hk_count; ++hk) {
            double qss = 0.0;
            double kss = 0.0;
            for (int i = 0; i < d; ++i) {
                const double qv = static_cast<double>(qkv[row + q_off + hk * d + i]);
                const double kv = static_cast<double>(qkv[row + k_off + hk * d + i]);
                qss += qv * qv;
                kss += kv * kv;
            }
            const double qinv = inv_sqrt_d / std::sqrt(qss + static_cast<double>(s.rms_eps));
            const double kinv = 1.0 / std::sqrt(kss + static_cast<double>(s.rms_eps));
            for (int i = 0; i < d; ++i) {
                q_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + q_off + hk * d + i]) * qinv;
                k_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + k_off + hk * d + i]) * kinv;
            }
        }

        for (int h = 0; h < hv; ++h) {
            const int hk = (s.head_map == gdn::HeadMap::tiled) ? (h % hk_count) : (h / v_per_k);
            const double decay =
                std::exp(static_cast<double>(g[static_cast<std::size_t>(t) * hv + h]));
            const double bt = static_cast<double>(beta[static_cast<std::size_t>(t) * hv + h]);
            const std::size_t sh = static_cast<std::size_t>(h) * d * d;
            for (int j = 0; j < d; ++j) {
                const std::size_t sj = sh + static_cast<std::size_t>(j) * d;
                double kv_mem = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] *= decay;
                    kv_mem += r.state[sj + i] * k_norm[static_cast<std::size_t>(hk) * d + i];
                }
                const double vj = static_cast<double>(qkv[row + v_off + h * d + j]);
                const double delta = (vj - kv_mem) * bt;
                double o_val = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] += k_norm[static_cast<std::size_t>(hk) * d + i] * delta;
                    o_val += r.state[sj + i] * q_norm[static_cast<std::size_t>(hk) * d + i];
                }
                r.out[(static_cast<std::size_t>(t) * hv + h) * d + j] = o_val;
            }
        }
    }
    return r;
}

bool test_conv1d(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_tokens = 37;
    constexpr int k_channels = 8192;
    constexpr int k_conv = 4;

    const std::vector<float> x_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_channels, 0.7);
    const std::vector<float> w_f32 = randn(rng, static_cast<std::size_t>(k_channels) * k_conv, 0.5);
    const std::vector<float> s0_f32 =
        randn(rng, static_cast<std::size_t>(k_conv - 1) * k_channels, 0.6);

    const ConvRef ref = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_tokens, k_channels, k_conv);

    DeviceArray<uint16_t> d_x(to_bf16(x_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<float> d_s_prefill(s0_f32);
    DeviceArray<uint16_t> d_out_prefill(x_f32.size());

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(),
                     d_s_prefill.get(), d_s_prefill.get(),
                     reinterpret_cast<__nv_bfloat16*>(d_out_prefill.get()), k_tokens, k_channels,
                     k_conv, ctx.stream.get());
    ctx.sync();

    const std::vector<uint16_t> h_out_prefill_u16 = d_out_prefill.download();
    const std::vector<float> h_s_prefill = d_s_prefill.download();
    ok &= OracleCheck{"conv1d prefill T=37 out", 1.2e-2, 1.5e-2, 1.0}(
        bf16_to_f32_vec(h_out_prefill_u16), ref.out);
    ok &= OracleCheck{"conv1d prefill T=37 state", 1e-5, 1e-5, 1.0}(h_s_prefill, ref.state);

    DeviceArray<float> d_s_dec(s0_f32);
    DeviceArray<uint16_t> d_out_dec(x_f32.size());
    for (int t = 0; t < k_tokens; ++t) {
        gdn::conv1d_silu(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get() +
                                                   static_cast<std::size_t>(t) * k_channels),
            d_w.get(), d_s_dec.get(), d_s_dec.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_dec.get() +
                                             static_cast<std::size_t>(t) * k_channels),
            1, k_channels, k_conv, ctx.stream.get());
    }
    ctx.sync();

    const std::vector<uint16_t> h_out_dec_u16 = d_out_dec.download();
    const std::vector<float> h_s_dec = d_s_dec.download();
    const bool out_exact = (h_out_dec_u16 == h_out_prefill_u16);
    const bool state_exact = (std::memcmp(h_s_dec.data(), h_s_prefill.data(),
                                          h_s_dec.size() * sizeof(float)) == 0);
    std::printf("%s conv1d decode M=1 vs prefill bit-exact: out=%d state=%d\n",
                (out_exact && state_exact) ? "PASS" : "FAIL", int(out_exact), int(state_exact));
    ok &= out_exact && state_exact;

    constexpr int k_spec_m = 8;
    constexpr int k_commit = 3;
    DeviceArray<float> d_s_spec(s0_f32);
    DeviceArray<uint16_t> d_out_spec(static_cast<std::size_t>(k_spec_m) * k_channels);
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_spec_m) * (k_conv - 1) * k_channels);

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(), d_s_spec.get(),
                     d_s_spec.get(), reinterpret_cast<__nv_bfloat16*>(d_out_spec.get()), k_spec_m,
                     k_channels, k_conv, ctx.stream.get(), d_snaps.get(), k_commit);
    ctx.sync();

    const std::vector<uint16_t> h_out_spec = d_out_spec.download();
    const std::vector<float> h_s_commit = d_s_spec.download();
    const std::vector<float> h_snaps = d_snaps.download();
    const bool spec_out_exact =
        std::equal(h_out_spec.begin(), h_out_spec.end(), h_out_prefill_u16.begin());
    const std::size_t s_elems = static_cast<std::size_t>(k_conv - 1) * k_channels;
    const bool snap_commit_exact =
        std::memcmp(h_s_commit.data(), h_snaps.data() + (k_commit - 1) * s_elems,
                    s_elems * sizeof(float)) == 0;
    const ConvRef ref_c3 = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_commit, k_channels, k_conv);
    ok &= OracleCheck{"conv1d spec M=8 commit=3 state", 1e-5, 1e-5, 1.0}(h_s_commit, ref_c3.state);
    std::printf("%s conv1d spec M=8 bit-exact: out=%d snap_commit=%d\n",
                (spec_out_exact && snap_commit_exact) ? "PASS" : "FAIL", int(spec_out_exact),
                int(snap_commit_exact));
    ok &= spec_out_exact && snap_commit_exact;

    constexpr int k_strided_pad = 4096;
    const int row_stride = k_channels + k_strided_pad;
    std::vector<uint16_t> x_strided(static_cast<std::size_t>(k_spec_m) * row_stride, 0u);
    const std::vector<uint16_t> x_u16 = to_bf16(x_f32);
    for (int t = 0; t < k_spec_m; ++t) {
        std::copy_n(x_u16.data() + static_cast<std::size_t>(t) * k_channels, k_channels,
                    x_strided.data() + static_cast<std::size_t>(t) * row_stride);
    }
    DeviceArray<uint16_t> d_xs(x_strided);
    DeviceArray<float> d_s_str(s0_f32);
    DeviceArray<uint16_t> d_out_str(static_cast<std::size_t>(k_spec_m) * k_channels);
    DeviceArray<float> d_snaps_str(static_cast<std::size_t>(k_spec_m) * (k_conv - 1) * k_channels);
    gdn::conv1d_silu_strided(reinterpret_cast<const __nv_bfloat16*>(d_xs.get()), row_stride,
                             d_w.get(), d_s_str.get(), d_s_str.get(),
                             reinterpret_cast<__nv_bfloat16*>(d_out_str.get()), k_spec_m,
                             k_channels, k_conv, ctx.stream.get(), d_snaps_str.get(), k_commit);
    ctx.sync();
    const bool str_exact = (d_out_str.download() == h_out_spec) &&
                           (d_s_str.download() == h_s_commit) &&
                           (d_snaps_str.download() == h_snaps);
    std::printf("%s conv1d_silu_strided M=8 bit-exact=%d\n", str_exact ? "PASS" : "FAIL",
                int(str_exact));
    ok &= str_exact;

    const std::vector<float> w_bf16_f32 = randn_bf16(rng, w_f32.size(), 0.5);
    const ConvRef ref_bf16 =
        conv1d_silu_ref(x_f32, w_bf16_f32, nullptr, k_tokens, k_channels, k_conv);
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16_f32));
    DeviceArray<float> d_s_bf16(s_elems);
    DeviceArray<uint16_t> d_out_bf16(x_f32.size());
    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                     reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), nullptr,
                     d_s_bf16.get(), reinterpret_cast<__nv_bfloat16*>(d_out_bf16.get()), k_tokens,
                     k_channels, k_conv, ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"conv1d bf16 weight zero-init T=37", 1.2e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_bf16), ref_bf16.out);
    return ok;
}

bool test_gates_and_recurrent(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 8;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    const std::vector<float> a_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 0.8);
    const std::vector<float> b_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 1.0);
    const std::vector<float> a_log = randn(rng, s.v_heads, 0.7, -1.0);
    const std::vector<float> dt_bias = randn(rng, s.v_heads, 0.5, 0.2);
    const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.2);

    std::vector<double> g_ref(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<double> beta_ref(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> g_f32(g_ref.size());
    std::vector<float> beta_f32(beta_ref.size());
    for (int t = 0; t < k_tokens; ++t) {
        for (int h = 0; h < s.v_heads; ++h) {
            const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
            g_ref[i] = -std::exp(static_cast<double>(a_log[h])) *
                       softplus_f64(static_cast<double>(a_f32[i]) +
                                    static_cast<double>(dt_bias[h]));
            beta_ref[i] = sigmoid_f64(static_cast<double>(b_f32[i]));
            g_f32[i] = static_cast<float>(g_ref[i]);
            beta_f32[i] = static_cast<float>(beta_ref[i]);
        }
    }

    DeviceArray<uint16_t> d_a(to_bf16(a_f32));
    DeviceArray<uint16_t> d_b(to_bf16(b_f32));
    DeviceArray<float> d_a_log(a_log);
    DeviceArray<float> d_dt(dt_bias);
    DeviceArray<float> d_g(g_ref.size());
    DeviceArray<float> d_beta(beta_ref.size());

    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt.get(),
                       k_tokens, s.v_heads, d_g.get(), d_beta.get(), ctx.stream.get(), false);
    ctx.sync();
    ok &= OracleCheck{"compute_gates g", 1e-5, 1e-5, 1.0}(d_g.download(), g_ref);
    ok &= OracleCheck{"compute_gates beta", 1e-5, 1e-5, 1.0}(d_beta.download(), beta_ref);

    std::vector<float> neg_exp_a(s.v_heads);
    for (int h = 0; h < s.v_heads; ++h) neg_exp_a[h] = -std::exp(a_log[h]);
    DeviceArray<float> d_neg_exp_a(neg_exp_a);
    DeviceArray<float> d_g_gguf(g_ref.size());
    DeviceArray<float> d_beta_gguf(beta_ref.size());
    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_neg_exp_a.get(),
                       d_dt.get(), k_tokens, s.v_heads, d_g_gguf.get(), d_beta_gguf.get(),
                       ctx.stream.get(), true);
    ctx.sync();
    ok &= OracleCheck{"compute_gates gguf neg_exp g", 1e-5, 1e-5, 1.0}(d_g_gguf.download(), g_ref);

    const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                        g_f32, beta_f32, &s0, k_tokens);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }
    ctx.sync();
    std::printf("checking recurrent M=1 (%s)\n", map_tag);
    ok &= OracleCheck{"recurrent M=1 out", 1e-4, 1e-4, 1.0}(d_out_seq.download(), ref.out);
    ok &= OracleCheck{"recurrent M=1 state", 1e-4, 1e-4, 1.0}(d_s_seq.download(), ref.state);

    constexpr int k_commit = 3;
    DeviceArray<float> d_s_batch(s0);
    DeviceArray<float> d_out_batch(static_cast<std::size_t>(k_tokens) * s.value_dim());
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_tokens) * s.recurrent_state_elems());
    gdn::recurrent_step_fused(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                              reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                              reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(),
                              d_dt.get(), false, d_s_batch.get(), d_s_batch.get(),
                              d_out_batch.get(), k_tokens, ctx.stream.get(), d_snaps.get(),
                              k_commit);
    ctx.sync();

    ok &= OracleCheck{"recurrent_fused M=8 out", 1e-4, 1e-4, 1.0}(d_out_batch.download(), ref.out);
    const std::vector<float> h_snaps = d_snaps.download();
    const std::vector<float> h_s_commit = d_s_batch.download();
    const std::size_t st_elems = s.recurrent_state_elems();
    const std::vector<float> h_snap_last(h_snaps.begin() + (k_tokens - 1) * st_elems,
                                         h_snaps.end());
    ok &= OracleCheck{"recurrent_fused M=8 last snap", 1e-4, 1e-4, 1.0}(h_snap_last, ref.state);
    const DeltaRef ref_c3 = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                           g_f32, beta_f32, &s0, k_commit);
    ok &= OracleCheck{"recurrent_fused M=8 commit=3 state", 1e-4, 1e-4, 1.0}(h_s_commit,
                                                                             ref_c3.state);
    return ok;
}

bool test_prefill(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 130;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    std::vector<float> g_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> beta_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    for (std::size_t i = 0; i < g_f32.size(); ++i) {
        g_f32[i] = static_cast<float>(-rng.uniform(0.01, 0.35));
        beta_f32[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.15);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    DeviceArray<float> d_g(g_f32);
    DeviceArray<float> d_beta(beta_f32);
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }

    DeviceArray<float> d_s_pre(s0);
    DeviceArray<float> d_out_pre(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre.get(), d_s_pre.get(), d_out_pre.get(), k_tokens,
                 ctx.stream.get());

    const std::size_t ws_bytes = gdn::prefill_workspace_bytes(s, k_tokens);
    SEPPIA_TEST_CHECK(ws_bytes > 0);
    DeviceArray<uint8_t> d_ws(ws_bytes);
    DeviceArray<float> d_s_wy16(s0);
    DeviceArray<float> d_out_wy16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_wy16.get(), d_s_wy16.get(), d_out_wy16.get(), k_tokens,
                 ctx.stream.get(), d_ws.get(), ws_bytes);
    ctx.sync();

    const std::vector<float> h_out_seq = d_out_seq.download();
    const std::vector<float> h_s_seq = d_s_seq.download();
    const std::vector<float> h_out_pre = d_out_pre.download();
    const std::vector<float> h_s_pre = d_s_pre.download();
    const std::vector<float> h_out_wy16 = d_out_wy16.download();
    const std::vector<float> h_s_wy16 = d_s_wy16.download();

    const std::vector<double> out_seq_f64 = to_f64(h_out_seq);
    const std::vector<double> s_seq_f64 = to_f64(h_s_seq);

    std::printf("checking prefill T=130 (%s)\n", map_tag);
    ok &= OracleCheck{"prefill chunk32 T=130 vs seq M=1 out", 1e-3, 1e-3, 1.0}(h_out_pre,
                                                                               out_seq_f64);
    ok &= OracleCheck{"prefill chunk32 T=130 vs seq M=1 state", 1e-3, 1e-3, 1.0}(h_s_pre,
                                                                                 s_seq_f64);
    ok &= OracleCheck{"prefill wy16 T=130 vs seq M=1 out", 2e-3, 2e-3, 1.0}(h_out_wy16,
                                                                            out_seq_f64);
    ok &= OracleCheck{"prefill wy16 T=130 vs seq M=1 state", 2e-3, 2e-3, 1.0}(h_s_wy16, s_seq_f64);

    if (head_map == gdn::HeadMap::grouped) {
        const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(),
                                            2 * s.key_dim(), g_f32, beta_f32, &s0, k_tokens);
        ok &= OracleCheck{"prefill chunk32 T=130 vs f64 out", 1e-3, 1e-3, 1.0}(h_out_pre, ref.out);
        ok &= OracleCheck{"prefill chunk32 T=130 vs f64 state", 1e-3, 1e-3, 1.0}(h_s_pre,
                                                                                 ref.state);
        ok &= OracleCheck{"prefill wy16 T=130 vs f64 out", 2e-3, 2e-3, 1.0}(h_out_wy16, ref.out);
        ok &= OracleCheck{"prefill wy16 T=130 vs f64 state", 2e-3, 2e-3, 1.0}(h_s_wy16, ref.state);
    }

    DeviceArray<float> d_s_pre_bf16(s0);
    DeviceArray<uint16_t> d_out_pre_bf16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre_bf16.get(), d_s_pre_bf16.get(),
                 reinterpret_cast<__nv_bfloat16*>(d_out_pre_bf16.get()), k_tokens,
                 ctx.stream.get(), d_ws.get(), ws_bytes);
    ctx.sync();
    ok &= OracleCheck{"prefill wy16 T=130 bf16 out", 1.5e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_pre_bf16), out_seq_f64);

    constexpr int k_long_t = 512;
    const std::vector<float> qkv_c =
        randn_bf16(rng, static_cast<std::size_t>(k_long_t) * s.qkv_dim(), 2.0);
    std::vector<float> g_c(static_cast<std::size_t>(k_long_t) * s.v_heads);
    std::vector<float> b_c(static_cast<std::size_t>(k_long_t) * s.v_heads);
    for (std::size_t i = 0; i < g_c.size(); ++i) {
        g_c[i] = (i % 7 == 0) ? static_cast<float>(-rng.uniform(3.0, 12.0))
                              : static_cast<float>(-rng.uniform(0.0001, 0.4));
        b_c[i] = static_cast<float>(rng.uniform(0.01, 0.99));
    }
    DeviceArray<uint16_t> d_qkv_c(to_bf16(qkv_c));
    DeviceArray<float> d_g_c(g_c);
    DeviceArray<float> d_b_c(b_c);
    const auto* qc = reinterpret_cast<const __nv_bfloat16*>(d_qkv_c.get());
    const auto* kc = qc + s.key_dim();
    const auto* vc = qc + 2 * s.key_dim();
    const std::size_t ws_c = gdn::prefill_workspace_bytes(s, k_long_t);
    DeviceArray<uint8_t> d_ws_c(ws_c);

    std::vector<float> z0(s.recurrent_state_elems(), 0.0f);
    DeviceArray<float> d_sz1(z0);
    DeviceArray<float> d_sz2(z0);
    DeviceArray<uint16_t> d_oz1(static_cast<std::size_t>(k_long_t) * s.value_dim());
    DeviceArray<uint16_t> d_oz2(static_cast<std::size_t>(k_long_t) * s.value_dim());
    gdn::prefill(s, qc, kc, vc, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_c.get(), d_b_c.get(),
                 d_sz1.get(), d_sz1.get(), reinterpret_cast<__nv_bfloat16*>(d_oz1.get()), k_long_t,
                 ctx.stream.get());
    gdn::prefill(s, qc, kc, vc, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g_c.get(), d_b_c.get(),
                 d_sz2.get(), d_sz2.get(), reinterpret_cast<__nv_bfloat16*>(d_oz2.get()), k_long_t,
                 ctx.stream.get(), d_ws_c.get(), ws_c);
    ctx.sync();

    ok &= OracleCheck{"prefill wy16 vs chunk32 T=512 zero-init bf16 out", 1.5e-2, 1.5e-2, 1.0}(
        bf16_download(d_oz2), to_f64(bf16_download(d_oz1)));
    const std::vector<float> sz2_h = d_sz2.download();
    const std::vector<double> sz1_f64 = to_f64(d_sz1.download());
    const double st_cos = cosine_f64(sz2_h, sz1_f64);
    const double st_abs = max_abs_f64(sz2_h, sz1_f64);
    const bool st_ok = (st_cos > 0.9999 && st_abs < 1.5e-2);
    std::printf("%s prefill wy16 vs chunk32 %s T=%d state: cos=%.6f max_abs=%.6g\n",
                st_ok ? "PASS" : "FAIL", map_tag, k_long_t, st_cos, st_abs);
    ok &= st_ok;
    return ok;
}

bool test_prefill_conv_and_out_norm_quant(GpuContext& ctx, Rng& rng) {
    bool ok = true;

    auto run_fused_case = [&](int k_heads, int v_heads, gdn::HeadMap hm, int tokens, int sms,
                              bool strided_ba, int extra_qkv_pad = 0) {
        gdn::Shape s{};
        s.k_heads = k_heads;
        s.v_heads = v_heads;
        s.head_dim = 128;
        s.conv_k = 4;
        s.head_map = hm;
        const int qkv_dim = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int row_stride =
            (strided_ba ? (qkv_dim + val_dim + 2 * s.v_heads) : qkv_dim) + extra_qkv_pad;
        const int ba_stride = strided_ba ? row_stride : (2 * s.v_heads);

        const std::vector<float> qkv_dense =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * qkv_dim, 0.5);
        const std::vector<float> conv_w =
            randn(rng, static_cast<std::size_t>(qkv_dim) * s.conv_k, 0.4);
        const std::vector<float> c0 = randn(rng, s.conv_state_elems(), 0.4);
        const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.12);
        const std::vector<float> a_f32 =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * s.v_heads, 0.7);
        const std::vector<float> b_f32 =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * s.v_heads, 0.9);
        const std::vector<float> a_log = randn(rng, s.v_heads, 0.5, -1.2);
        const std::vector<float> dt_bias = randn(rng, s.v_heads, 0.4, 0.1);

        std::vector<float> g_f32(static_cast<std::size_t>(tokens) * s.v_heads);
        std::vector<float> beta_f32(static_cast<std::size_t>(tokens) * s.v_heads);
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < s.v_heads; ++h) {
                const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
                g_f32[i] = static_cast<float>(
                    -std::exp(static_cast<double>(a_log[h])) *
                    softplus_f64(static_cast<double>(a_f32[i]) + static_cast<double>(dt_bias[h])));
                beta_f32[i] = static_cast<float>(sigmoid_f64(static_cast<double>(b_f32[i])));
            }
        }

        std::vector<uint16_t> qkv_buf(static_cast<std::size_t>(tokens) * row_stride, 0u);
        std::vector<uint16_t> ba_buf(
            strided_ba ? 0u : static_cast<std::size_t>(tokens) * 2 * s.v_heads, 0u);
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < qkv_dim; ++c) {
                qkv_buf[static_cast<std::size_t>(t) * row_stride + c] =
                    f32_to_bf16(qkv_dense[static_cast<std::size_t>(t) * qkv_dim + c]);
            }
            for (int h = 0; h < s.v_heads; ++h) {
                const std::size_t gi = static_cast<std::size_t>(t) * s.v_heads + h;
                const uint16_t bv = f32_to_bf16(b_f32[gi]);
                const uint16_t av = f32_to_bf16(a_f32[gi]);
                if (strided_ba) {
                    const std::size_t base =
                        static_cast<std::size_t>(t) * row_stride + qkv_dim + val_dim;
                    qkv_buf[base + h] = bv;
                    qkv_buf[base + s.v_heads + h] = av;
                } else {
                    const std::size_t base = static_cast<std::size_t>(t) * 2 * s.v_heads;
                    ba_buf[base + h] = bv;
                    ba_buf[base + s.v_heads + h] = av;
                }
            }
        }

        DeviceArray<uint16_t> d_qkv(qkv_buf);
        DeviceArray<uint16_t> d_ba(strided_ba ? std::vector<uint16_t>{0} : ba_buf);
        DeviceArray<float> d_cw(conv_w);
        DeviceArray<float> d_cs(c0);
        DeviceArray<float> d_rs(s0);
        DeviceArray<float> d_alog(a_log);
        DeviceArray<float> d_dt(dt_bias);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(tokens) * val_dim);
        const std::size_t ws_bytes = gdn::prefill_conv_workspace_bytes(s, tokens);
        DeviceArray<uint8_t> d_ws(ws_bytes);

        const auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
        const auto* b_p = strided_ba ? (qkv_p + qkv_dim + val_dim)
                                     : reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
        const auto* a_p = b_p + s.v_heads;

        gdn::prefill_conv(s,
                          {.qkv = qkv_p,
                           .qkv_stride = row_stride,
                           .conv_w = d_cw.get(),
                           .conv_state_in = d_cs.get(),
                           .conv_state_out = d_cs.get(),
                           .a = a_p,
                           .b = b_p,
                           .ba_stride = ba_stride,
                           .a_log = d_alog.get(),
                           .dt_bias = d_dt.get(),
                           .a_is_neg_exp = false,
                           .state_in = d_rs.get(),
                           .state_out = d_rs.get(),
                           .out = reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                           .tokens = tokens,
                           .sms = sms,
                           .workspace = d_ws.get(),
                           .workspace_bytes = ws_bytes},
                          ctx.stream.get());
        ctx.sync();

        const std::vector<float> got_out = bf16_download(d_out);
        const std::vector<float> got_rs = d_rs.download();
        const std::vector<float> got_cs = d_cs.download();

        auto check_ref = [&](const std::vector<double>& ref_out, const std::vector<double>& ref_rs,
                             const std::vector<double>& ref_cs) {
            const double out_cos = cosine_f64(got_out, ref_out);
            const double out_abs = max_abs_f64(got_out, ref_out);
            const double rs_cos = cosine_f64(got_rs, ref_rs);
            const double rs_abs = max_abs_f64(got_rs, ref_rs);
            const double cs_abs = max_abs_f64(got_cs, ref_cs);
            const bool pass = (out_cos > 0.9999 && out_abs < 2e-2 && rs_cos > 0.9999 &&
                               rs_abs < 2e-2 && cs_abs < 1e-5);
            std::printf("%s prefill_conv hv=%d %s T=%d sms=%d strided=%d pad=%d: "
                        "out(cos=%.6f abs=%.4g) state(cos=%.6f abs=%.4g) conv_s(abs=%.2g)\n",
                        pass ? "PASS" : "FAIL", v_heads,
                        hm == gdn::HeadMap::tiled ? "tiled" : "grouped", tokens, sms,
                        int(strided_ba), extra_qkv_pad, out_cos, out_abs, rs_cos, rs_abs, cs_abs);
            ok &= pass;
        };

        if (tokens <= 256) {
            const ConvRef cref =
                conv1d_silu_ref(qkv_dense, conv_w, &c0, tokens, qkv_dim, s.conv_k);
            std::vector<float> qkv_conv_f32(cref.out.size());
            for (std::size_t i = 0; i < cref.out.size(); ++i) {
                qkv_conv_f32[i] = static_cast<float>(cref.out[i]);
            }
            const DeltaRef dref = delta_rule_ref(s, qkv_conv_f32, qkv_dim, 0, s.key_dim(),
                                                 2 * s.key_dim(), g_f32, beta_f32, &s0, tokens);
            check_ref(dref.out, dref.state, cref.state);
        } else {
            DeviceArray<float> d_cs_ref(c0);
            DeviceArray<uint16_t> d_qkv_conv(static_cast<std::size_t>(tokens) * qkv_dim);
            gdn::conv1d_silu_strided(qkv_p, row_stride, d_cw.get(), d_cs_ref.get(), d_cs_ref.get(),
                                     reinterpret_cast<__nv_bfloat16*>(d_qkv_conv.get()), tokens,
                                     qkv_dim, s.conv_k, ctx.stream.get());
            DeviceArray<float> d_g_ref(g_f32);
            DeviceArray<float> d_b_ref(beta_f32);
            DeviceArray<float> d_rs_ref(s0);
            DeviceArray<float> d_out_ref(static_cast<std::size_t>(tokens) * val_dim);
            const auto* cq_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_conv.get());
            gdn::prefill(s, cq_p, cq_p + s.key_dim(), cq_p + 2 * s.key_dim(), qkv_dim, qkv_dim,
                         qkv_dim, d_g_ref.get(), d_b_ref.get(), d_rs_ref.get(), d_rs_ref.get(),
                         d_out_ref.get(), tokens, ctx.stream.get());
            ctx.sync();
            check_ref(to_f64(d_out_ref.download()), to_f64(d_rs_ref.download()),
                      to_f64(d_cs_ref.download()));
        }
    };

    run_fused_case(16, 32, gdn::HeadMap::grouped, 16, 108, false);
    run_fused_case(16, 32, gdn::HeadMap::grouped, 73, 108, false, 4);
    run_fused_case(16, 32, gdn::HeadMap::tiled, 64, 108, true);
    run_fused_case(8, 16, gdn::HeadMap::grouped, 128, 108, true);
    run_fused_case(16, 32, gdn::HeadMap::grouped, 512, 108, true);
    run_fused_case(16, 32, gdn::HeadMap::tiled, 1024, 108, true);

    {
        gdn::Shape s{};
        s.head_map = gdn::HeadMap::grouped;
        constexpr int k_total = 512;
        const int splits[] = {1, 2, 13, 48, 130, 318};
        const int qkv_dim = s.qkv_dim();
        const int val_dim = s.value_dim();
        const std::vector<float> qkv_dense =
            randn_bf16(rng, static_cast<std::size_t>(k_total) * qkv_dim, 0.5);
        const std::vector<float> conv_w =
            randn(rng, static_cast<std::size_t>(qkv_dim) * s.conv_k, 0.4);
        const std::vector<float> c0 = randn(rng, s.conv_state_elems(), 0.4);
        const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.12);
        const std::vector<float> a_f32 =
            randn_bf16(rng, static_cast<std::size_t>(k_total) * s.v_heads, 0.7);
        const std::vector<float> b_f32 =
            randn_bf16(rng, static_cast<std::size_t>(k_total) * s.v_heads, 0.9);
        const std::vector<float> a_log = randn(rng, s.v_heads, 0.5, -1.2);
        const std::vector<float> dt_bias = randn(rng, s.v_heads, 0.4, 0.1);
        std::vector<float> neg_exp_a(s.v_heads);
        for (int h = 0; h < s.v_heads; ++h) neg_exp_a[h] = -std::exp(a_log[h]);

        std::vector<float> g_f32(static_cast<std::size_t>(k_total) * s.v_heads);
        std::vector<float> beta_f32(static_cast<std::size_t>(k_total) * s.v_heads);
        for (int t = 0; t < k_total; ++t) {
            for (int h = 0; h < s.v_heads; ++h) {
                const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
                g_f32[i] = static_cast<float>(
                    static_cast<double>(neg_exp_a[h]) *
                    softplus_f64(static_cast<double>(a_f32[i]) + static_cast<double>(dt_bias[h])));
                beta_f32[i] = static_cast<float>(sigmoid_f64(static_cast<double>(b_f32[i])));
            }
        }
        const ConvRef cref = conv1d_silu_ref(qkv_dense, conv_w, &c0, k_total, qkv_dim, s.conv_k);
        std::vector<float> qkv_conv_f32(cref.out.size());
        for (std::size_t i = 0; i < cref.out.size(); ++i) {
            qkv_conv_f32[i] = static_cast<float>(cref.out[i]);
        }
        const DeltaRef dref = delta_rule_ref(s, qkv_conv_f32, qkv_dim, 0, s.key_dim(),
                                             2 * s.key_dim(), g_f32, beta_f32, &s0, k_total);

        DeviceArray<uint16_t> d_qkv(to_bf16(qkv_dense));
        DeviceArray<uint16_t> d_a(to_bf16(a_f32));
        DeviceArray<uint16_t> d_b(to_bf16(b_f32));
        DeviceArray<float> d_cw(conv_w);
        DeviceArray<float> d_cs(c0);
        DeviceArray<float> d_rs(s0);
        DeviceArray<float> d_neg_a(neg_exp_a);
        DeviceArray<float> d_dt(dt_bias);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_total) * val_dim);
        const std::size_t ws_bytes = gdn::prefill_conv_workspace_bytes(s, k_total);
        DeviceArray<uint8_t> d_ws(ws_bytes);

        int off = 0;
        for (int len : splits) {
            gdn::prefill_conv(
                s,
                {.qkv = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get()) +
                        static_cast<std::size_t>(off) * qkv_dim,
                 .qkv_stride = qkv_dim,
                 .conv_w = d_cw.get(),
                 .conv_state_in = d_cs.get(),
                 .conv_state_out = d_cs.get(),
                 .a = reinterpret_cast<const __nv_bfloat16*>(d_a.get()) +
                      static_cast<std::size_t>(off) * s.v_heads,
                 .b = reinterpret_cast<const __nv_bfloat16*>(d_b.get()) +
                      static_cast<std::size_t>(off) * s.v_heads,
                 .ba_stride = s.v_heads,
                 .a_log = d_neg_a.get(),
                 .dt_bias = d_dt.get(),
                 .a_is_neg_exp = true,
                 .state_in = d_rs.get(),
                 .state_out = d_rs.get(),
                 .out = reinterpret_cast<__nv_bfloat16*>(d_out.get()) +
                        static_cast<std::size_t>(off) * val_dim,
                 .tokens = len,
                 .sms = 108,
                 .workspace = d_ws.get(),
                 .workspace_bytes = ws_bytes},
                ctx.stream.get());
            off += len;
        }
        ctx.sync();

        const std::vector<float> got_out = bf16_download(d_out);
        const std::vector<float> got_rs = d_rs.download();
        const std::vector<float> got_cs = d_cs.download();
        const double out_cos = cosine_f64(got_out, dref.out);
        const double out_abs = max_abs_f64(got_out, dref.out);
        const double rs_cos = cosine_f64(got_rs, dref.state);
        const double rs_abs = max_abs_f64(got_rs, dref.state);
        const double cs_abs = max_abs_f64(got_cs, cref.state);
        const bool pass = (out_cos > 0.9999 && out_abs < 2e-2 && rs_cos > 0.9999 &&
                           rs_abs < 2e-2 && cs_abs < 1e-5);
        std::printf("%s prefill_conv multi-chunk carry T=512 (6 splits): out(cos=%.6f abs=%.4g) "
                    "state(cos=%.6f abs=%.4g) conv_s(abs=%.2g)\n",
                    pass ? "PASS" : "FAIL", out_cos, out_abs, rs_cos, rs_abs, cs_abs);
        ok &= pass;
    }

    for (int v_heads : {8, 16, 32, 64}) {
        constexpr int k_tokens = 37;
        constexpr int k_padded = 48;
        constexpr int k_hd = 128;
        constexpr float k_eps = 1e-6f;
        const int val_dim = v_heads * k_hd;
        const int z_stride = val_dim + 256;

        const std::vector<float> x_f32 =
            randn_bf16(rng, static_cast<std::size_t>(k_tokens) * val_dim, 0.9);
        const std::vector<float> z_f32 =
            randn_bf16(rng, static_cast<std::size_t>(k_tokens) * z_stride, 1.3);
        const std::vector<float> w_f32 = randn(rng, k_hd, 0.4, 1.0);

        std::vector<double> ref(static_cast<std::size_t>(k_tokens) * val_dim);
        for (int t = 0; t < k_tokens; ++t) {
            for (int h = 0; h < v_heads; ++h) {
                double ss = 0.0;
                for (int d = 0; d < k_hd; ++d) {
                    const double v =
                        x_f32[(static_cast<std::size_t>(t) * v_heads + h) * k_hd + d];
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / k_hd + k_eps);
                for (int d = 0; d < k_hd; ++d) {
                    const std::size_t xi = (static_cast<std::size_t>(t) * v_heads + h) * k_hd + d;
                    const std::size_t zi = static_cast<std::size_t>(t) * z_stride + h * k_hd + d;
                    ref[xi] = x_f32[xi] * inv * w_f32[d] * sigmoid_f64(z_f32[zi]);
                }
            }
        }

        DeviceArray<uint16_t> d_x(to_bf16(x_f32));
        DeviceArray<uint16_t> d_z(to_bf16(z_f32));
        DeviceArray<float> d_w(w_f32);
        std::vector<uint8_t> fp8_poison(static_cast<std::size_t>(k_padded) * val_dim, 0xAAu);
        std::vector<float> fsc_poison(k_padded, 123.0f);
        DeviceArray<uint8_t> d_fp8(fp8_poison);
        DeviceArray<float> d_fsc(fsc_poison);
        gdn::rms_norm_gated_sigmoid_quant_fp8(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()), z_stride, d_w.get(), k_tokens,
            k_padded, v_heads, k_hd, k_eps, d_fp8.get(), d_fsc.get(), ctx.stream.get());

        DeviceArray<int8_t> d_i8(static_cast<std::size_t>(k_tokens) * val_dim);
        DeviceArray<float> d_isc(k_tokens);
        gdn::rms_norm_gated_sigmoid_quant_int8(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_z.get()), z_stride, d_w.get(), k_tokens,
            v_heads, k_hd, k_eps, d_i8.get(), d_isc.get(), ctx.stream.get());
        ctx.sync();

        const std::vector<uint8_t> h_fp8 = d_fp8.download();
        const std::vector<float> h_fsc = d_fsc.download();
        bool pad_zero = true;
        for (int t = k_tokens; t < k_padded; ++t) {
            if (h_fsc[t] != 0.0f) pad_zero = false;
            for (int c = 0; c < val_dim; ++c) {
                if (h_fp8[static_cast<std::size_t>(t) * val_dim + c] != 0u) pad_zero = false;
            }
        }
        std::vector<float> dq_fp8(ref.size());
        for (int t = 0; t < k_tokens; ++t) {
            for (int c = 0; c < val_dim; ++c) {
                const std::size_t i = static_cast<std::size_t>(t) * val_dim + c;
                dq_fp8[i] = fp8_e4m3_to_f32(h_fp8[i]) * h_fsc[t];
            }
        }
        const double fp8_cos = cosine_f64(dq_fp8, ref);
        const bool fp8_ok = (pad_zero && fp8_cos > 0.998);
        std::printf("%s gdn_out_norm_token fp8 hv=%d: cos=%.6f pad_zero=%d\n",
                    fp8_ok ? "PASS" : "FAIL", v_heads, fp8_cos, int(pad_zero));
        ok &= fp8_ok;

        const std::vector<int8_t> h_i8 = d_i8.download();
        const std::vector<float> h_isc = d_isc.download();
        std::vector<float> dq_i8(ref.size());
        for (int t = 0; t < k_tokens; ++t) {
            for (int c = 0; c < val_dim; ++c) {
                const std::size_t i = static_cast<std::size_t>(t) * val_dim + c;
                dq_i8[i] = static_cast<float>(h_i8[i]) * h_isc[t];
            }
        }
        const double i8_cos = cosine_f64(dq_i8, ref);
        const bool i8_ok = (i8_cos > 0.9995);
        std::printf("%s gdn_out_norm_token int8 hv=%d: cos=%.6f\n", i8_ok ? "PASS" : "FAIL",
                    v_heads, i8_cos);
        ok &= i8_ok;
    }

    return ok;
}

bool test_rms_norm_gated_sigmoid(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_rows = 8 * 32;
    constexpr int k_head_dim = 128;
    constexpr float k_eps = 1e-6f;

    const std::vector<float> x_f32 =
        randn(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 0.8);
    const std::vector<float> z_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 1.5);
    const std::vector<float> w_f32 = randn(rng, k_head_dim, 0.4, 1.0);

    std::vector<double> ref(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v =
                static_cast<double>(x_f32[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref[idx] = static_cast<double>(x_f32[idx]) * inv * static_cast<double>(w_f32[d]) *
                       sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }

    DeviceArray<float> d_x(x_f32);
    DeviceArray<uint16_t> d_z(to_bf16(z_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<uint16_t> d_out(x_f32.size());

    gdn::rms_norm_gated_sigmoid(d_x.get(), reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                d_w.get(), k_rows, k_head_dim, k_eps,
                                reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid f32", 1.2e-2, 1.2e-2, 1.0}(bf16_download(d_out), ref);

    const std::vector<float> x_bf16 = randn_bf16(rng, x_f32.size(), 0.8);
    const std::vector<float> w_bf16 = randn_bf16(rng, k_head_dim, 0.4);
    std::vector<double> ref_bf16(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v =
                static_cast<double>(x_bf16[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref_bf16[idx] = static_cast<double>(x_bf16[idx]) * inv *
                            static_cast<double>(w_bf16[d]) *
                            sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }
    DeviceArray<uint16_t> d_x_bf16(to_bf16(x_bf16));
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16));
    gdn::rms_norm_gated_sigmoid(reinterpret_cast<const __nv_bfloat16*>(d_x_bf16.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), k_rows,
                                k_head_dim, k_eps, reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid bf16", 1.2e-2, 1.2e-2, 1.0}(bf16_download(d_out),
                                                                          ref_bf16);

    constexpr int k_v_heads = 32;
    const int val_dim = k_v_heads * k_head_dim;
    const int z_stride = val_dim + 8192;
    for (gdn::GateAct ga : {gdn::GateAct::sigmoid, gdn::GateAct::silu}) {
        for (int tok : {1, 8, 20}) {
            const int rows = tok * k_v_heads;
            const std::vector<float> xv =
                randn_bf16(rng, static_cast<std::size_t>(rows) * k_head_dim, 0.8);
            const std::vector<float> zf =
                randn_bf16(rng, static_cast<std::size_t>(tok) * z_stride, 1.2);
            std::vector<float> zc(static_cast<std::size_t>(rows) * k_head_dim);
            for (int t = 0; t < tok; ++t) {
                std::copy_n(zf.data() + static_cast<std::size_t>(t) * z_stride + 8192, val_dim,
                            zc.data() + static_cast<std::size_t>(t) * val_dim);
            }
            DeviceArray<uint16_t> d_xv(to_bf16(xv));
            DeviceArray<uint16_t> d_zf(to_bf16(zf));
            DeviceArray<uint16_t> d_zc(to_bf16(zc));
            DeviceArray<uint16_t> d_oa(xv.size());
            DeviceArray<uint16_t> d_ob(xv.size());
            const std::size_t q8_blks = static_cast<std::size_t>(rows) * 4;
            DeviceArray<int32_t> d_qsa(q8_blks * 8);
            DeviceArray<float> d_dsa(q8_blks * 2);
            DeviceArray<int32_t> d_qsb(q8_blks * 8);
            DeviceArray<float> d_dsb(q8_blks * 2);

            const bool qa = gdn::rms_norm_gated_sigmoid_q8(
                reinterpret_cast<const __nv_bfloat16*>(d_xv.get()),
                reinterpret_cast<const __nv_bfloat16*>(d_zc.get()), d_w.get(), rows, k_head_dim,
                k_eps, reinterpret_cast<__nv_bfloat16*>(d_oa.get()), d_qsa.get(), d_dsa.get(),
                ctx.stream.get(), ga);
            const bool qb = gdn::rms_norm_gated_sigmoid_strided_q8(
                reinterpret_cast<const __nv_bfloat16*>(d_xv.get()),
                reinterpret_cast<const __nv_bfloat16*>(d_zf.get()) + 8192, z_stride, d_w.get(), tok,
                k_v_heads, k_head_dim, k_eps, reinterpret_cast<__nv_bfloat16*>(d_ob.get()),
                d_qsb.get(), d_dsb.get(), ctx.stream.get(), ga);
            ctx.sync();
            const bool exact = qa && qb && (d_oa.download() == d_ob.download()) &&
                               (d_qsa.download() == d_qsb.download()) &&
                               (d_dsa.download() == d_dsb.download());
            std::printf("%s rms_norm_gated_sigmoid_strided_q8 T=%d gate=%s bit-exact=%d\n",
                        exact ? "PASS" : "FAIL", tok,
                        ga == gdn::GateAct::silu ? "silu" : "sigmoid", int(exact));
            ok &= exact;
        }
    }
    return ok;
}

bool test_fused_conv_recurrent_decode(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    gdn::Shape s{};
    const int ch = s.qkv_dim();
    const int val_dim = s.value_dim();
    const int qkvz_stride = ch + val_dim;

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        s.head_map = hm;
        s.persist_state_l2 = false;
        const char* map_tag = (hm == gdn::HeadMap::tiled) ? "tiled" : "grouped";

        for (int tok : {1, 8}) {
            const int commit = (tok > 1) ? 3 : -1;
            const std::vector<float> qkv =
                randn_bf16(rng, static_cast<std::size_t>(tok) * ch, 0.5);
            const std::vector<float> ba =
                randn_bf16(rng, static_cast<std::size_t>(tok) * 2 * s.v_heads, 0.5);
            const std::vector<float> a_log = randn(rng, s.v_heads, 0.3, -1.0);
            const std::vector<float> dt = randn(rng, s.v_heads, 0.3, 0.0);
            const std::vector<float> z_full =
                randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 1.0);
            const std::vector<float> norm_w = randn(rng, s.head_dim, 0.4, 1.0);
            const std::vector<float> state0 = randn(rng, s.recurrent_state_elems(), 0.2);

            DeviceArray<uint16_t> d_qkv(to_bf16(qkv));
            DeviceArray<uint16_t> d_ba(to_bf16(ba));
            DeviceArray<float> d_a_log(a_log);
            DeviceArray<float> d_dt(dt);
            DeviceArray<uint16_t> d_zf(to_bf16(z_full));
            DeviceArray<float> d_nw(norm_w);

            DeviceArray<float> d_s_ref(state0);
            DeviceArray<float> d_s_fus(state0);
            DeviceArray<float> d_s_noq8(state0);
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tok) * val_dim);
            DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(tok) * val_dim);
            DeviceArray<uint16_t> d_out_noq8(static_cast<std::size_t>(tok) * val_dim);
            const std::size_t q8_blks = static_cast<std::size_t>(tok) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_ref(q8_blks * 8);
            DeviceArray<float> d_ds_ref(q8_blks * 2);
            DeviceArray<int32_t> d_qs_fus(q8_blks * 8);
            DeviceArray<float> d_ds_fus(q8_blks * 2);
            const std::vector<int32_t> zeros(static_cast<std::size_t>(s.v_heads), 0);
            DeviceArray<int32_t> d_cnt(zeros);

            const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
            const auto* k_ptr = q_ptr + s.key_dim();
            const auto* v_ptr = q_ptr + 2 * s.key_dim();
            const auto* b_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
            const auto* a_ptr = b_ptr + s.v_heads;
            const auto* z_ptr = reinterpret_cast<const __nv_bfloat16*>(d_zf.get()) + ch;

            for (int iter = 0; iter < 2; ++iter) {
                gdn::recurrent_step_fused(s, q_ptr, k_ptr, v_ptr, ch, ch, ch, a_ptr, b_ptr,
                                          d_a_log.get(), d_dt.get(), true, d_s_ref.get(),
                                          d_s_ref.get(),
                                          reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), tok,
                                          ctx.stream.get(), nullptr, commit, 2 * s.v_heads);
                const bool ref_q8 = gdn::rms_norm_gated_sigmoid_strided_q8(
                    reinterpret_cast<const __nv_bfloat16*>(d_out_ref.get()), z_ptr, qkvz_stride,
                    d_nw.get(), tok, s.v_heads, s.head_dim, s.rms_eps,
                    reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(),
                    d_ds_ref.get(), ctx.stream.get());
                const bool fus_q8 = gdn::recurrent_step_fused_norm_gated_q8(
                    s, q_ptr, k_ptr, v_ptr, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_s_fus.get(), d_s_fus.get(), z_ptr, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), tok, ctx.stream.get(), nullptr, commit,
                    2 * s.v_heads);
                const bool noq8_ret = gdn::recurrent_step_fused_norm_gated_q8(
                    s, q_ptr, k_ptr, v_ptr, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_s_noq8.get(), d_s_noq8.get(), z_ptr, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_noq8.get()), nullptr, nullptr,
                    d_cnt.get(), tok, ctx.stream.get(), nullptr, commit, 2 * s.v_heads);
                ctx.sync();
                const bool exact = ref_q8 && fus_q8 && !noq8_ret &&
                                   (d_out_ref.download() == d_out_fus.download()) &&
                                   (d_out_ref.download() == d_out_noq8.download()) &&
                                   (d_qs_ref.download() == d_qs_fus.download()) &&
                                   (d_ds_ref.download() == d_ds_fus.download()) &&
                                   (d_s_ref.download() == d_s_fus.download()) &&
                                   (d_s_ref.download() == d_s_noq8.download()) &&
                                   (d_cnt.download() == zeros);
                std::printf("%s recurrent_step_fused_norm_gated_q8 %s M=%d iter=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL", map_tag, tok, iter, int(exact));
                ok &= exact;
            }

            if (tok == 1) {
                const std::vector<float> conv_w =
                    randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.4);
                const std::vector<float> conv_s0 =
                    randn(rng, static_cast<std::size_t>(s.conv_k - 1) * ch, 0.3);
                DeviceArray<float> d_cw(conv_w);
                DeviceArray<float> d_cs_ref(conv_s0);
                DeviceArray<float> d_cs_q8(conv_s0);
                DeviceArray<float> d_cs_noq8(conv_s0);
                DeviceArray<uint16_t> d_qkv_conv(ch);
                DeviceArray<float> d_sr_ref(state0);
                DeviceArray<float> d_sr_q8(state0);
                DeviceArray<float> d_sr_noq8(state0);
                const auto* q_conv = reinterpret_cast<const __nv_bfloat16*>(d_qkv_conv.get());
                const auto* k_conv = q_conv + s.key_dim();
                const auto* v_conv = q_conv + 2 * s.key_dim();

                for (int iter = 0; iter < 2; ++iter) {
                    gdn::conv1d_silu(q_ptr, d_cw.get(), d_cs_ref.get(), d_cs_ref.get(),
                                     reinterpret_cast<__nv_bfloat16*>(d_qkv_conv.get()), 1, ch,
                                     s.conv_k, ctx.stream.get());
                    const bool ref_ok = gdn::recurrent_step_fused_norm_gated_q8(
                        s, q_conv, k_conv, v_conv, ch, ch, ch, a_ptr, b_ptr, d_a_log.get(),
                        d_dt.get(), true, d_sr_ref.get(), d_sr_ref.get(), z_ptr, qkvz_stride,
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                        d_qs_ref.get(), d_ds_ref.get(), d_cnt.get(), 1, ctx.stream.get(), nullptr,
                        -1, 2 * s.v_heads);
                    const bool q8_ok = gdn::recurrent_step_conv_norm_gated_q8(
                        s, q_ptr, d_cw.get(), d_cs_q8.get(), a_ptr, b_ptr, d_a_log.get(),
                        d_dt.get(), true, d_sr_q8.get(), d_sr_q8.get(), z_ptr, d_nw.get(),
                        reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                        d_ds_fus.get(), d_cnt.get(), ctx.stream.get());
                    const bool noq8_ok = gdn::recurrent_step_conv_norm_gated(
                        s, q_ptr, d_cw.get(), d_cs_noq8.get(), a_ptr, b_ptr, d_a_log.get(),
                        d_dt.get(), true, d_sr_noq8.get(), d_sr_noq8.get(), z_ptr, d_nw.get(),
                        reinterpret_cast<__nv_bfloat16*>(d_out_noq8.get()), d_cnt.get(),
                        ctx.stream.get());
                    ctx.sync();
                    const bool exact =
                        ref_ok && q8_ok && noq8_ok &&
                        (d_out_ref.download() == d_out_fus.download()) &&
                        (d_out_ref.download() == d_out_noq8.download()) &&
                        (d_qs_ref.download() == d_qs_fus.download()) &&
                        (d_ds_ref.download() == d_ds_fus.download()) &&
                        (d_sr_ref.download() == d_sr_q8.download()) &&
                        (d_sr_ref.download() == d_sr_noq8.download()) &&
                        (d_cs_ref.download() == d_cs_q8.download()) &&
                        (d_cs_ref.download() == d_cs_noq8.download()) &&
                        (d_cnt.download() == zeros);
                    std::printf("%s recurrent_step_conv_norm_gated{_q8} %s iter=%d bit-exact=%d\n",
                                exact ? "PASS" : "FAIL", map_tag, iter, int(exact));
                    ok &= exact;
                }

                gdn::Shape s_l2 = s;
                s_l2.persist_state_l2 = true;
                DeviceArray<float> d_cs_l2(conv_s0);
                DeviceArray<float> d_sr_l2(state0);
                DeviceArray<float> d_cs_ev(conv_s0);
                DeviceArray<float> d_sr_ev(state0);
                DeviceArray<uint16_t> d_out_l2(val_dim);
                DeviceArray<int32_t> d_qs_l2(q8_blks * 8);
                DeviceArray<float> d_ds_l2(q8_blks * 2);
                const bool ev_ok = gdn::recurrent_step_conv_norm_gated_q8(
                    s, q_ptr, d_cw.get(), d_cs_ev.get(), a_ptr, b_ptr, d_a_log.get(), d_dt.get(),
                    true, d_sr_ev.get(), d_sr_ev.get(), z_ptr, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), ctx.stream.get());
                const bool l2_ok = gdn::recurrent_step_conv_norm_gated_q8(
                    s_l2, q_ptr, d_cw.get(), d_cs_l2.get(), a_ptr, b_ptr, d_a_log.get(),
                    d_dt.get(), true, d_sr_l2.get(), d_sr_l2.get(), z_ptr, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_l2.get()), d_qs_l2.get(), d_ds_l2.get(),
                    d_cnt.get(), ctx.stream.get());
                ctx.sync();
                const bool l2_exact = ev_ok && l2_ok &&
                                      (d_out_fus.download() == d_out_l2.download()) &&
                                      (d_qs_fus.download() == d_qs_l2.download()) &&
                                      (d_ds_fus.download() == d_ds_l2.download()) &&
                                      (d_sr_ev.download() == d_sr_l2.download()) &&
                                      (d_cs_ev.download() == d_cs_l2.download()) &&
                                      (d_cnt.download() == zeros);
                std::printf("%s recurrent_step_conv_norm_gated_q8 persist_state_l2 %s "
                            "bit-exact=%d\n",
                            l2_exact ? "PASS" : "FAIL", map_tag, int(l2_exact));
                ok &= l2_exact;
            }
        }
    }
    return ok;
}

bool test_conv1d_recurrent_verify_norm_gated(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        for (bool persist_l2 : {false, true}) {
            gdn::Shape s{};
            s.head_map = hm;
            s.persist_state_l2 = persist_l2;
            const int ch = s.qkv_dim();
            const int val_dim = s.value_dim();
            const int qkvz_stride = ch + val_dim;

            const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
            const std::vector<float> cs0 = randn(rng, s.conv_state_elems(), 0.3);
            const std::vector<float> rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
            const std::vector<float> a_log = randn(rng, s.v_heads, 0.2, -1.0);
            const std::vector<float> dt = randn(rng, s.v_heads, 0.2, 0.0);
            const std::vector<float> nw = randn(rng, s.head_dim, 0.3, 1.0);
            DeviceArray<float> d_cw(cw);
            DeviceArray<float> d_cs(cs0);
            DeviceArray<float> d_rs(rs0);
            DeviceArray<float> d_alog(a_log);
            DeviceArray<float> d_dt(dt);
            DeviceArray<float> d_nw(nw);

            for (int tok : {4, 8, 12}) {
                const std::vector<float> qkvz_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * qkvz_stride, 0.5);
                const std::vector<float> ba_f =
                    randn_bf16(rng, static_cast<std::size_t>(tok) * 2 * s.v_heads, 0.4);
                const std::vector<uint16_t> qkvz_u16 = to_bf16(qkvz_f);
                std::vector<uint16_t> cin_ref(static_cast<std::size_t>(tok) * ch);
                for (int t = 0; t < tok; ++t) {
                    std::copy_n(qkvz_u16.data() + static_cast<std::size_t>(t) * qkvz_stride, ch,
                                cin_ref.data() + static_cast<std::size_t>(t) * ch);
                }

                DeviceArray<uint16_t> d_qkvz(qkvz_u16);
                DeviceArray<uint16_t> d_ba(to_bf16(ba_f));
                DeviceArray<uint16_t> d_qkv_ref(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_qkv_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<uint16_t> d_cin_fus(static_cast<std::size_t>(tok) * ch);
                DeviceArray<float> d_csnap_ref(static_cast<std::size_t>(tok) *
                                               s.conv_state_elems());
                DeviceArray<float> d_csnap_fus(static_cast<std::size_t>(tok) *
                                               s.conv_state_elems());
                DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<uint16_t> d_out_fus(static_cast<std::size_t>(tok) * val_dim);
                DeviceArray<uint16_t> d_out_noq8(static_cast<std::size_t>(tok) * val_dim);
                const std::size_t q8_blks = static_cast<std::size_t>(tok) * s.v_heads * 4;
                DeviceArray<int32_t> d_qs_ref(q8_blks * 8);
                DeviceArray<float> d_ds_ref(q8_blks * 2);
                DeviceArray<int32_t> d_qs_fus(q8_blks * 8);
                DeviceArray<float> d_ds_fus(q8_blks * 2);
                const std::vector<int32_t> zeros(static_cast<std::size_t>(s.v_heads), 0);
                DeviceArray<int32_t> d_cnt(zeros);

                const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
                const auto* z_p = qkvz_p + ch;
                const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

                gdn::conv1d_silu_strided(qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), nullptr,
                                         reinterpret_cast<__nv_bfloat16*>(d_qkv_ref.get()), tok, ch,
                                         s.conv_k, ctx.stream.get(), d_csnap_ref.get(), 0);
                const auto* qr_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv_ref.get());
                gdn::recurrent_step_fused(s, qr_p, qr_p + s.key_dim(), qr_p + 2 * s.key_dim(), ch,
                                          ch, ch, ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(),
                                          true, d_rs.get(), nullptr,
                                          reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), tok,
                                          ctx.stream.get(), nullptr, 0, 2 * s.v_heads);
                const bool ref_q8 = gdn::rms_norm_gated_sigmoid_strided_q8(
                    reinterpret_cast<const __nv_bfloat16*>(d_out_ref.get()), z_p, qkvz_stride,
                    d_nw.get(), tok, s.v_heads, s.head_dim, s.rms_eps,
                    reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(),
                    d_ds_ref.get(), ctx.stream.get());

                const bool fus_q8 = gdn::conv1d_recurrent_verify_norm_gated(
                    s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), d_csnap_fus.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv_fus.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_cin_fus.get()), ba_p + s.v_heads, ba_p,
                    d_alog.get(), d_dt.get(), true, d_rs.get(), z_p, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_out_fus.get()), d_qs_fus.get(),
                    d_ds_fus.get(), d_cnt.get(), tok, ctx.stream.get(), 2 * s.v_heads);

                const bool noq8_ret = gdn::conv1d_recurrent_verify_norm_gated(
                    s, qkvz_p, qkvz_stride, d_cw.get(), d_cs.get(), nullptr, nullptr, nullptr,
                    ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true, d_rs.get(), z_p,
                    qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_noq8.get()),
                    nullptr, nullptr, d_cnt.get(), tok, ctx.stream.get(), 2 * s.v_heads);
                ctx.sync();

                const bool exact = ref_q8 && fus_q8 && !noq8_ret &&
                                   (d_qkv_ref.download() == d_qkv_fus.download()) &&
                                   (cin_ref == d_cin_fus.download()) &&
                                   (d_csnap_ref.download() == d_csnap_fus.download()) &&
                                   (d_out_ref.download() == d_out_fus.download()) &&
                                   (d_out_ref.download() == d_out_noq8.download()) &&
                                   (d_qs_ref.download() == d_qs_fus.download()) &&
                                   (d_ds_ref.download() == d_ds_fus.download()) &&
                                   (d_cs.download() == cs0) && (d_rs.download() == rs0) &&
                                   (d_cnt.download() == zeros);
                std::printf("%s conv1d_recurrent_verify_norm_gated %s l2=%d M=%d bit-exact=%d\n",
                            exact ? "PASS" : "FAIL",
                            hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(persist_l2), tok,
                            int(exact));
                ok &= exact;
            }
        }
    }
    return ok;
}

bool test_v128_batched_fused(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_b = 4;

    for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
        const char* map_tag = (hm == gdn::HeadMap::tiled) ? "tiled" : "grouped";
        gdn::Shape s{};
        s.head_map = hm;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const std::size_t conv_elems = s.conv_state_elems();
        const std::size_t rec_elems = s.recurrent_state_elems();

        const std::vector<float> cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
        const std::vector<float> a_log = randn(rng, s.v_heads, 0.3, -1.0);
        const std::vector<float> dt = randn(rng, s.v_heads, 0.3, 0.1);
        const std::vector<float> nw = randn(rng, s.head_dim, 0.4, 1.0);
        DeviceArray<float> d_cw(cw);
        DeviceArray<float> d_alog(a_log);
        DeviceArray<float> d_dt(dt);
        DeviceArray<float> d_nw(nw);

        for (int m_stride : {1, 10}) {
            const bool update_state = (m_stride == 1);
            const std::array<int, k_b> m_valids =
                (m_stride == 1) ? std::array<int, k_b>{1, 1, 1, 0}
                                : std::array<int, k_b>{10, 5, 1, 0};
            const int total_rows = k_b * m_stride;
            const std::vector<float> qkv =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * ch, 0.5);
            const std::vector<float> ba =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.5);
            const std::vector<float> z_full =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 1.0);

            std::vector<DeviceArray<float>> d_rec_ref;
            std::vector<DeviceArray<float>> d_rec_v128;
            std::vector<DeviceArray<float>> d_rec_noq8;
            std::vector<gdn::BatchSlotPointers> h_slots_ref(k_b);
            std::vector<gdn::BatchSlotPointers> h_slots_v128(k_b);
            std::vector<gdn::BatchSlotPointers> h_slots_noq8(k_b);
            for (int b = 0; b < k_b; ++b) {
                const auto r0 = randn(rng, rec_elems, 0.2);
                d_rec_ref.emplace_back(r0);
                d_rec_v128.emplace_back(r0);
                d_rec_noq8.emplace_back(r0);
                h_slots_ref[b] = gdn::BatchSlotPointers{nullptr, d_rec_ref.back().get(), nullptr};
                h_slots_v128[b] = gdn::BatchSlotPointers{nullptr, d_rec_v128.back().get(), nullptr};
                h_slots_noq8[b] = gdn::BatchSlotPointers{nullptr, d_rec_noq8.back().get(), nullptr};
            }
            std::array<gdn::BatchLaneControl, k_b> h_lanes = {{
                {0, 1, m_valids[0], -1},
                {1, 1, m_valids[1], -1},
                {2, 1, m_valids[2], -1},
                {3, 0, 0, -1},
            }};
            DeviceArray<gdn::BatchSlotPointers> d_slots_ref(h_slots_ref);
            DeviceArray<gdn::BatchSlotPointers> d_slots_v128(h_slots_v128);
            DeviceArray<gdn::BatchSlotPointers> d_slots_noq8(h_slots_noq8);
            DeviceArray<gdn::BatchLaneControl> d_lanes(
                std::span<const gdn::BatchLaneControl>(h_lanes.data(), h_lanes.size()));

            DeviceArray<uint16_t> d_qkv(to_bf16(qkv));
            DeviceArray<uint16_t> d_ba(to_bf16(ba));
            DeviceArray<uint16_t> d_zf(to_bf16(z_full));
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(total_rows) * val_dim);
            DeviceArray<uint16_t> d_out_v128(static_cast<std::size_t>(total_rows) * val_dim);
            DeviceArray<uint16_t> d_out_noq8(static_cast<std::size_t>(total_rows) * val_dim);
            const std::size_t q8_blks = static_cast<std::size_t>(total_rows) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_ref(q8_blks * 8);
            DeviceArray<float> d_ds_ref(q8_blks * 2);
            DeviceArray<int32_t> d_qs_v128(q8_blks * 8);
            DeviceArray<float> d_ds_v128(q8_blks * 2);

            const auto* q_p = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
            const auto* k_p = q_p + s.key_dim();
            const auto* v_p = q_p + 2 * s.key_dim();
            const auto* b_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
            const auto* a_p = b_p + s.v_heads;
            const auto* z_p = reinterpret_cast<const __nv_bfloat16*>(d_zf.get()) + ch;

            gdn::recurrent_step_fused_batched(
                s, q_p, k_p, v_p, ch, ch, ch, a_p, b_p, d_alog.get(), d_dt.get(), true,
                d_slots_ref.get(), d_lanes.get(), reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                k_b, m_stride, ctx.stream.get(), update_state, 2 * s.v_heads);
            const bool ref_q8 = gdn::rms_norm_gated_sigmoid_strided_q8(
                reinterpret_cast<const __nv_bfloat16*>(d_out_ref.get()), z_p, qkvz_stride,
                d_nw.get(), total_rows, s.v_heads, s.head_dim, s.rms_eps,
                reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()), d_qs_ref.get(), d_ds_ref.get(),
                ctx.stream.get());
            const bool v128_q8 = gdn::recurrent_step_norm_gated_batched(
                s, q_p, k_p, v_p, ch, ch, ch, a_p, b_p, d_alog.get(), d_dt.get(), true,
                d_slots_v128.get(), d_lanes.get(), z_p, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out_v128.get()), d_qs_v128.get(),
                d_ds_v128.get(), k_b, m_stride, ctx.stream.get(), update_state, 2 * s.v_heads);
            const bool noq8_ret = gdn::recurrent_step_norm_gated_batched(
                s, q_p, k_p, v_p, ch, ch, ch, a_p, b_p, d_alog.get(), d_dt.get(), true,
                d_slots_noq8.get(), d_lanes.get(), z_p, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out_noq8.get()), nullptr, nullptr, k_b, m_stride,
                ctx.stream.get(), update_state, 2 * s.v_heads);
            ctx.sync();

            const auto h_or = d_out_ref.download();
            const auto h_ov = d_out_v128.download();
            const auto h_on = d_out_noq8.download();
            const auto h_qsr = d_qs_ref.download();
            const auto h_qsv = d_qs_v128.download();
            const auto h_dsr = d_ds_ref.download();
            const auto h_dsv = d_ds_v128.download();

            bool exact = ref_q8 && v128_q8 && !noq8_ret;
            for (int b = 0; b < k_b; ++b) {
                exact &= (d_rec_ref[b].download() == d_rec_v128[b].download());
                exact &= (d_rec_ref[b].download() == d_rec_noq8[b].download());
                for (int r = 0; r < m_stride; ++r) {
                    const std::size_t row_idx = static_cast<std::size_t>(b) * m_stride + r;
                    const std::size_t o_beg = row_idx * val_dim;
                    const std::size_t q_beg = row_idx * s.v_heads * 4 * 8;
                    const std::size_t d_beg = row_idx * s.v_heads * 4 * 2;
                    if (h_lanes[b].active && r < m_valids[b]) {
                        exact &= std::equal(h_or.begin() + o_beg, h_or.begin() + o_beg + val_dim,
                                            h_ov.begin() + o_beg);
                        exact &= std::equal(h_or.begin() + o_beg, h_or.begin() + o_beg + val_dim,
                                            h_on.begin() + o_beg);
                        exact &= std::equal(h_qsr.begin() + q_beg,
                                            h_qsr.begin() + q_beg + s.v_heads * 32,
                                            h_qsv.begin() + q_beg);
                        exact &= std::equal(h_dsr.begin() + d_beg,
                                            h_dsr.begin() + d_beg + s.v_heads * 8,
                                            h_dsv.begin() + d_beg);
                    } else {
                        for (int i = 0; i < val_dim; ++i) {
                            if (h_ov[o_beg + i] != 0u || h_on[o_beg + i] != 0u) exact = false;
                        }
                        for (int i = 0; i < s.v_heads * 32; ++i) {
                            if (h_qsv[q_beg + i] != 0) exact = false;
                        }
                        for (int i = 0; i < s.v_heads * 8; ++i) {
                            if (h_dsv[d_beg + i] != 0.0f) exact = false;
                        }
                    }
                }
            }
            std::printf("%s v128 recurrent_step_norm_gated_batched %s B=%d M=%d bit-exact=%d\n",
                        exact ? "PASS" : "FAIL", map_tag, k_b, m_stride, int(exact));
            ok &= exact;
        }

        for (int m_stride : {8, 12}) {
            const std::array<int, k_b> m_valids =
                (m_stride == 8) ? std::array<int, k_b>{8, 4, 1, 0}
                                : std::array<int, k_b>{12, 9, 5, 0};
            const std::array<int, k_b> acc_idx =
                (m_stride == 8) ? std::array<int, k_b>{5, 2, 0, -1}
                                : std::array<int, k_b>{9, 6, 3, -1};
            const int total_rows = k_b * m_stride;
            const std::vector<float> qkvz_f =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.5);
            const std::vector<float> ba_f =
                randn_bf16(rng, static_cast<std::size_t>(total_rows) * 2 * s.v_heads, 0.4);
            const std::vector<uint16_t> qkvz_u16 = to_bf16(qkvz_f);

            std::vector<std::vector<float>> cs0(k_b);
            std::vector<std::vector<float>> rs0(k_b);
            std::vector<DeviceArray<float>> d_cs_v128;
            std::vector<DeviceArray<float>> d_rs_v128;
            std::vector<DeviceArray<float>> d_snap_v128;
            std::vector<DeviceArray<float>> d_cs_ref;
            std::vector<DeviceArray<float>> d_rs_ref;
            std::vector<gdn::BatchSlotPointers> h_slots(k_b);
            for (int b = 0; b < k_b; ++b) {
                cs0[b] = randn(rng, conv_elems, 0.3);
                rs0[b] = randn(rng, rec_elems, 0.15);
                d_cs_v128.emplace_back(cs0[b]);
                d_rs_v128.emplace_back(rs0[b]);
                d_snap_v128.emplace_back(static_cast<std::size_t>(m_stride) * conv_elems);
                d_cs_ref.emplace_back(cs0[b]);
                d_rs_ref.emplace_back(rs0[b]);
                h_slots[b] = gdn::BatchSlotPointers{d_cs_v128.back().get(), d_rs_v128.back().get(),
                                                    d_snap_v128.back().get()};
            }
            std::array<gdn::BatchLaneControl, k_b> h_ver_lanes = {{
                {0, 1, m_valids[0], -1},
                {1, 1, m_valids[1], -1},
                {2, 1, m_valids[2], -1},
                {3, 0, 0, -1},
            }};
            std::array<gdn::BatchLaneControl, k_b> h_com_lanes = {{
                {0, 1, m_valids[0], acc_idx[0]},
                {1, 1, m_valids[1], acc_idx[1]},
                {2, 1, m_valids[2], acc_idx[2]},
                {3, 0, 0, -1},
            }};
            DeviceArray<gdn::BatchSlotPointers> d_slots(h_slots);
            DeviceArray<gdn::BatchLaneControl> d_ver_lanes(
                std::span<const gdn::BatchLaneControl>(h_ver_lanes.data(), h_ver_lanes.size()));
            DeviceArray<gdn::BatchLaneControl> d_com_lanes(
                std::span<const gdn::BatchLaneControl>(h_com_lanes.data(), h_com_lanes.size()));

            DeviceArray<uint16_t> d_qkvz(qkvz_u16);
            DeviceArray<uint16_t> d_ba(to_bf16(ba_f));
            DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(total_rows) * ch);
            DeviceArray<uint16_t> d_out_v128(static_cast<std::size_t>(total_rows) * val_dim);
            DeviceArray<uint16_t> d_out_noq8(static_cast<std::size_t>(total_rows) * val_dim);
            const std::size_t q8_blks = static_cast<std::size_t>(total_rows) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs_v128(q8_blks * 8);
            DeviceArray<float> d_ds_v128(q8_blks * 2);

            const auto* qkvz_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
            const auto* z_p = qkvz_p + ch;
            const auto* ba_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

            const bool v128_q8 = gdn::conv1d_recurrent_verify_norm_gated_batched(
                s, qkvz_p, qkvz_stride, d_cw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_stash.get()), ba_p + s.v_heads, ba_p,
                d_alog.get(), d_dt.get(), true, d_slots.get(), d_ver_lanes.get(), z_p, qkvz_stride,
                d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_v128.get()), d_qs_v128.get(),
                d_ds_v128.get(), k_b, m_stride, ctx.stream.get(), true, 2 * s.v_heads);
            const bool noq8_ret = gdn::conv1d_recurrent_verify_norm_gated_batched(
                s, qkvz_p, qkvz_stride, d_cw.get(), nullptr, ba_p + s.v_heads, ba_p, d_alog.get(),
                d_dt.get(), true, d_slots.get(), d_ver_lanes.get(), z_p, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out_noq8.get()), nullptr, nullptr, k_b, m_stride,
                ctx.stream.get(), false, 2 * s.v_heads);
            ctx.sync();

            const auto h_ov = d_out_v128.download();
            const auto h_on = d_out_noq8.download();
            const auto h_qsv = d_qs_v128.download();
            const auto h_dsv = d_ds_v128.download();
            const auto h_stash = d_stash.download();

            bool exact = v128_q8 && !noq8_ret;
            for (int b = 0; b < k_b; ++b) {
                exact &= (d_cs_v128[b].download() == cs0[b]);
                exact &= (d_rs_v128[b].download() == rs0[b]);
                const int mv = m_valids[b];
                if (h_ver_lanes[b].active && mv > 0) {
                    const std::size_t row0 = static_cast<std::size_t>(b) * m_stride;
                    DeviceArray<uint16_t> d_co_s(static_cast<std::size_t>(mv) * ch);
                    DeviceArray<float> d_sn_s(static_cast<std::size_t>(mv) * conv_elems);
                    DeviceArray<uint16_t> d_ro_s(static_cast<std::size_t>(mv) * val_dim);
                    const std::size_t s_q8 = static_cast<std::size_t>(mv) * s.v_heads * 4;
                    DeviceArray<int32_t> d_qs_s(s_q8 * 8);
                    DeviceArray<float> d_ds_s(s_q8 * 2);

                    gdn::conv1d_silu_strided(qkvz_p + row0 * qkvz_stride, qkvz_stride, d_cw.get(),
                                             d_cs_ref[b].get(), nullptr,
                                             reinterpret_cast<__nv_bfloat16*>(d_co_s.get()), mv, ch,
                                             s.conv_k, ctx.stream.get(), d_sn_s.get(), 0);
                    const auto* qs = reinterpret_cast<const __nv_bfloat16*>(d_co_s.get());
                    const auto* bas = ba_p + row0 * 2 * s.v_heads;
                    gdn::recurrent_step_fused(s, qs, qs + s.key_dim(), qs + 2 * s.key_dim(), ch, ch,
                                              ch, bas + s.v_heads, bas, d_alog.get(), d_dt.get(),
                                              true, d_rs_ref[b].get(), nullptr,
                                              reinterpret_cast<__nv_bfloat16*>(d_ro_s.get()), mv,
                                              ctx.stream.get(), nullptr, 0, 2 * s.v_heads);
                    const bool ok_s = gdn::rms_norm_gated_sigmoid_strided_q8(
                        reinterpret_cast<const __nv_bfloat16*>(d_ro_s.get()),
                        z_p + row0 * qkvz_stride, qkvz_stride, d_nw.get(), mv, s.v_heads,
                        s.head_dim, s.rms_eps, reinterpret_cast<__nv_bfloat16*>(d_ro_s.get()),
                        d_qs_s.get(), d_ds_s.get(), ctx.stream.get());
                    ctx.sync();

                    const auto h_co_s = d_co_s.download();
                    const auto h_sn_s = d_sn_s.download();
                    const auto h_ro_s = d_ro_s.download();
                    const auto h_qs_s = d_qs_s.download();
                    const auto h_ds_s = d_ds_s.download();
                    const auto h_sn_b = d_snap_v128[b].download();

                    exact &= ok_s;
                    exact &= std::equal(h_co_s.begin(), h_co_s.end(), h_stash.begin() + row0 * ch);
                    exact &= std::equal(h_sn_s.begin(), h_sn_s.end(), h_sn_b.begin());
                    exact &= std::equal(h_ro_s.begin(), h_ro_s.end(), h_ov.begin() + row0 * val_dim);
                    exact &= std::equal(h_ro_s.begin(), h_ro_s.end(), h_on.begin() + row0 * val_dim);
                    exact &= std::equal(h_qs_s.begin(), h_qs_s.end(),
                                        h_qsv.begin() + row0 * s.v_heads * 32);
                    exact &= std::equal(h_ds_s.begin(), h_ds_s.end(),
                                        h_dsv.begin() + row0 * s.v_heads * 8);
                }
                for (int r = mv; r < m_stride; ++r) {
                    const std::size_t row_idx = static_cast<std::size_t>(b) * m_stride + r;
                    for (int i = 0; i < ch; ++i) {
                        if (h_stash[row_idx * ch + i] != 0u) exact = false;
                    }
                    for (int i = 0; i < val_dim; ++i) {
                        if (h_ov[row_idx * val_dim + i] != 0u || h_on[row_idx * val_dim + i] != 0u) {
                            exact = false;
                        }
                    }
                }
            }

            const auto* st_p = reinterpret_cast<const __nv_bfloat16*>(d_stash.get());
            gdn::conv1d_commit_batched(d_slots.get(), d_com_lanes.get(), k_b, m_stride, ch,
                                       s.conv_k, ctx.stream.get());
            gdn::commit_replay_batched(s, st_p + s.key_dim(), st_p + 2 * s.key_dim(), ch, ch,
                                       ba_p + s.v_heads, ba_p, d_alog.get(), d_dt.get(), true,
                                       d_slots.get(), d_com_lanes.get(), k_b, m_stride,
                                       ctx.stream.get(), nullptr, 2 * s.v_heads);

            for (int b = 0; b < k_b; ++b) {
                if (!h_com_lanes[b].active || acc_idx[b] < 0) continue;
                const int clen = acc_idx[b] + 1;
                const std::size_t row0 = static_cast<std::size_t>(b) * m_stride;
                DeviceArray<uint16_t> d_co_c(static_cast<std::size_t>(clen) * ch);
                DeviceArray<uint16_t> d_ro_c(static_cast<std::size_t>(clen) * val_dim);
                gdn::conv1d_silu_strided(qkvz_p + row0 * qkvz_stride, qkvz_stride, d_cw.get(),
                                         d_cs_ref[b].get(), d_cs_ref[b].get(),
                                         reinterpret_cast<__nv_bfloat16*>(d_co_c.get()), clen, ch,
                                         s.conv_k, ctx.stream.get());
                const auto* qc = reinterpret_cast<const __nv_bfloat16*>(d_co_c.get());
                const auto* bac = ba_p + row0 * 2 * s.v_heads;
                gdn::recurrent_step_fused(s, qc, qc + s.key_dim(), qc + 2 * s.key_dim(), ch, ch, ch,
                                          bac + s.v_heads, bac, d_alog.get(), d_dt.get(), true,
                                          d_rs_ref[b].get(), d_rs_ref[b].get(),
                                          reinterpret_cast<__nv_bfloat16*>(d_ro_c.get()), clen,
                                          ctx.stream.get(), nullptr, -1, 2 * s.v_heads);
            }
            ctx.sync();
            for (int b = 0; b < k_b; ++b) {
                exact &= (d_cs_v128[b].download() == d_cs_ref[b].download());
                exact &= (d_rs_v128[b].download() == d_rs_ref[b].download());
            }

            std::printf("%s v128 conv1d_recurrent_verify_norm_gated_batched+commit %s B=%d M=%d "
                        "bit-exact=%d\n",
                        exact ? "PASS" : "FAIL", map_tag, k_b, m_stride, int(exact));
            ok &= exact;
        }
    }
    return ok;
}

bool check_replay_commit_case(GpuContext& ctx, Rng& rng, int k_heads, int v_heads, int head_dim,
                              gdn::HeadMap head_map, bool a_is_neg_exp, bool merged_ba,
                              int num_layers, std::span<const int> commit_lens, bool use_graph) {
    bool ok = true;
    gdn::Shape s{};
    s.k_heads = k_heads;
    s.v_heads = v_heads;
    s.head_dim = head_dim;
    s.head_map = head_map;

    int max_t = 1;
    for (int clen : commit_lens) max_t = std::max(max_t, clen);
    const std::size_t st_elems = s.recurrent_state_elems();
    const std::size_t qkv_dim = static_cast<std::size_t>(s.qkv_dim());
    const int ba_stride = merged_ba ? (2 * v_heads) : v_heads;
    const std::size_t a_off =
        merged_ba ? static_cast<std::size_t>(v_heads)
                  : math::align_up(static_cast<std::size_t>(max_t) * v_heads, std::size_t{8});
    const std::size_t ba_elems =
        merged_ba ? (static_cast<std::size_t>(max_t) * 2 * v_heads) : (2 * a_off);

    std::vector<std::vector<float>> h_s0(static_cast<std::size_t>(num_layers));
    std::vector<DeviceArray<float>> d_states_replay;
    std::vector<DeviceArray<float>> d_states_seq;
    std::vector<DeviceArray<uint16_t>> d_conv_out;
    std::vector<DeviceArray<uint16_t>> d_ba;
    std::vector<DeviceArray<float>> d_a_log;
    std::vector<DeviceArray<float>> d_dt_bias;
    d_states_replay.reserve(static_cast<std::size_t>(num_layers));
    d_states_seq.reserve(static_cast<std::size_t>(num_layers));
    d_conv_out.reserve(static_cast<std::size_t>(num_layers));
    d_ba.reserve(static_cast<std::size_t>(num_layers));
    d_a_log.reserve(static_cast<std::size_t>(num_layers));
    d_dt_bias.reserve(static_cast<std::size_t>(num_layers));

    std::vector<float*> h_state_ptrs(static_cast<std::size_t>(num_layers));
    std::vector<const __nv_bfloat16*> h_conv_ptrs(static_cast<std::size_t>(num_layers));
    std::vector<const __nv_bfloat16*> h_a_ptrs(static_cast<std::size_t>(num_layers));
    std::vector<const __nv_bfloat16*> h_b_ptrs(static_cast<std::size_t>(num_layers));
    std::vector<const float*> h_alog_ptrs(static_cast<std::size_t>(num_layers));
    std::vector<const float*> h_dt_ptrs(static_cast<std::size_t>(num_layers));

    for (int l = 0; l < num_layers; ++l) {
        const auto li = static_cast<std::size_t>(l);
        h_s0[li] = randn(rng, st_elems, 0.25);
        const std::vector<float> qkv_f32 =
            randn_bf16(rng, static_cast<std::size_t>(max_t) * qkv_dim, 0.5);
        const std::vector<float> ba_f32 = randn_bf16(rng, ba_elems, 0.9);
        std::vector<float> a_log = randn(rng, static_cast<std::size_t>(v_heads), 0.7, -1.0);
        if (a_is_neg_exp) {
            for (float& v : a_log) v = -std::exp(v);
        }
        const std::vector<float> dt_bias = randn(rng, static_cast<std::size_t>(v_heads), 0.5, 0.2);

        d_states_replay.emplace_back(h_s0[li]);
        d_states_seq.emplace_back(h_s0[li]);
        d_conv_out.emplace_back(to_bf16(qkv_f32));
        d_ba.emplace_back(to_bf16(ba_f32));
        d_a_log.emplace_back(a_log);
        d_dt_bias.emplace_back(dt_bias);

        const auto* ba_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.back().get());
        h_state_ptrs[li] = d_states_replay.back().get();
        h_conv_ptrs[li] = reinterpret_cast<const __nv_bfloat16*>(d_conv_out.back().get());
        h_b_ptrs[li] = ba_ptr;
        h_a_ptrs[li] = ba_ptr + a_off;
        h_alog_ptrs[li] = d_a_log.back().get();
        h_dt_ptrs[li] = d_dt_bias.back().get();
    }

    DeviceArray<float*> d_state_ptrs(h_state_ptrs);
    DeviceArray<const __nv_bfloat16*> d_conv_ptrs(h_conv_ptrs);
    DeviceArray<const __nv_bfloat16*> d_a_ptrs(h_a_ptrs);
    DeviceArray<const __nv_bfloat16*> d_b_ptrs(h_b_ptrs);
    DeviceArray<const float*> d_alog_ptrs(h_alog_ptrs);
    DeviceArray<const float*> d_dt_ptrs(h_dt_ptrs);
    DeviceArray<float> d_dummy_out(static_cast<std::size_t>(s.value_dim()));
    DeviceArray<int32_t> d_clen(std::size_t{1});

    gdn::ReplayCommitParams params{};
    params.shape = s;
    params.num_layers = num_layers;
    params.ba_stride = ba_stride;
    params.a_is_neg_exp = a_is_neg_exp;
    params.states_dev = d_state_ptrs.get();
    params.conv_out_dev = d_conv_ptrs.get();
    params.a_dev = d_a_ptrs.get();
    params.b_dev = d_b_ptrs.get();
    params.a_log_dev = d_alog_ptrs.get();
    params.dt_bias_dev = d_dt_ptrs.get();

    cuda::Graph graph;
    if (use_graph) {
        graph.capture(ctx.stream.get(), [&] {
            gdn::commit_replay_ssm(params, 999, d_clen.get(), ctx.stream.get());
        });
        graph.instantiate(ctx.stream.get());
    }

    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    for (int clen : commit_lens) {
        for (int l = 0; l < num_layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            d_states_replay[li].upload(h_s0[li]);
            d_states_seq[li].upload(h_s0[li]);
            const auto* q_ptr = h_conv_ptrs[li];
            const auto* k_ptr = q_ptr + s.key_dim();
            const auto* v_ptr = q_ptr + 2 * s.key_dim();
            for (int t = 0; t < clen; ++t) {
                const std::size_t row_off = static_cast<std::size_t>(t) * qkv_dim;
                const std::size_t ba_off = static_cast<std::size_t>(t) * ba_stride;
                gdn::recurrent_step_fused(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off,
                                          s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                                          h_a_ptrs[li] + ba_off, h_b_ptrs[li] + ba_off,
                                          h_alog_ptrs[li], h_dt_ptrs[li], a_is_neg_exp,
                                          d_states_seq[li].get(), d_states_seq[li].get(),
                                          d_dummy_out.get(), 1, ctx.stream.get(), nullptr, -1,
                                          ba_stride);
            }
        }
        if (use_graph) {
            const std::array<int32_t, 1> h_clen{clen};
            d_clen.upload(std::span<const int32_t>(h_clen));
            graph.launch(ctx.stream.get());
        } else {
            gdn::commit_replay_ssm(params, clen, nullptr, ctx.stream.get());
        }
        ctx.sync();

        double max_abs = 0.0;
        bool exact = true;
        for (int l = 0; l < num_layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            const std::vector<float> got = d_states_replay[li].download();
            const std::vector<float> ref = d_states_seq[li].download();
            if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) exact = false;
            for (std::size_t i = 0; i < got.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
            }
        }
        const bool pass = exact && (max_abs == 0.0);
        if (!pass) {
            std::printf(
                "FAIL commit_replay_ssm D=%d %s neg_exp=%d merged_ba=%d L=%d clen=%d graph=%d: "
                "exact=%d max_abs=%.6g\n",
                head_dim, map_tag, int(a_is_neg_exp), int(merged_ba), num_layers, clen,
                int(use_graph), int(exact), max_abs);
        }
        ok &= pass;
    }
    std::printf("%s commit_replay_ssm D=%d %s neg_exp=%d merged_ba=%d L=%d graph=%d\n",
                ok ? "PASS" : "FAIL", head_dim, map_tag, int(a_is_neg_exp), int(merged_ba),
                num_layers, int(use_graph));
    return ok;
}

bool test_commit_replay_ssm(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    const std::array<int, 6> lens{0, 1, 3, 7, 8, 10};
    for (int head_dim : {128, 64}) {
        for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
            for (bool neg_exp : {false, true}) {
                for (bool merged_ba : {false, true}) {
                    ok &= check_replay_commit_case(ctx, rng, 4, 8, head_dim, hm, neg_exp, merged_ba,
                                                   4, lens, false);
                }
            }
        }
    }
    ok &= check_replay_commit_case(ctx, rng, 16, 32, 128, gdn::HeadMap::grouped, true, true, 4,
                                   lens, true);
    ok &= check_replay_commit_case(ctx, rng, 4, 8, 64, gdn::HeadMap::tiled, false, false, 4, lens,
                                   true);
    return ok;
}

std::vector<int> root_to_node_path(const std::vector<int32_t>& parents, int node) {
    std::vector<int> path;
    int cur = node;
    while (cur >= 0) {
        path.push_back(cur);
        cur = parents[static_cast<std::size_t>(cur)];
    }
    std::reverse(path.begin(), path.end());
    return path;
}

bool test_tree_verify_and_commit(GpuContext& ctx, Rng& rng) {
    bool ok = true;

    const std::vector<std::vector<int32_t>> trees = {
        {-1, 0, 1, 2, 0},
        {-1, -1, -1, 0, 1},
        {-1, 0, 1, 2, 0, 1, 4, 2},
        {-1, 0, 0, 0, 0, 1, 2, 3},
        {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5},
        {-1, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7},
    };

    for (std::size_t ti = 0; ti < trees.size(); ++ti) {
        const auto& parents = trees[ti];
        const int n = static_cast<int>(parents.size());
        for (gdn::HeadMap hm : {gdn::HeadMap::grouped, gdn::HeadMap::tiled}) {
            gdn::Shape s{};
            s.k_heads = 4;
            s.v_heads = 8;
            s.head_dim = 128;
            s.conv_k = 4;
            s.head_map = hm;
            s.persist_state_l2 = (ti == 1);
            s.gate_act = (ti == 2) ? gdn::GateAct::silu : gdn::GateAct::sigmoid;

            const int ch = s.qkv_dim();
            const int val_dim = s.value_dim();
            const int qkvz_stride = ch + val_dim;
            const int ba_stride = 2 * s.v_heads;

            const auto cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
            const auto cs0 = randn(rng, s.conv_state_elems(), 0.3);
            const auto rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
            const auto a_log = randn(rng, s.v_heads, 0.2, -1.0);
            const auto dt = randn(rng, s.v_heads, 0.2, 0.0);
            const auto nw = randn(rng, s.head_dim, 0.3, 1.0);
            const auto qkvz = randn_bf16(rng, static_cast<std::size_t>(n) * qkvz_stride, 0.45);
            const auto ba = randn_bf16(rng, static_cast<std::size_t>(n) * ba_stride, 0.4);

            DeviceArray<float> d_cw(cw);
            DeviceArray<float> d_cs0(cs0);
            DeviceArray<float> d_rs0(rs0);
            DeviceArray<float> d_alog(a_log);
            DeviceArray<float> d_dt(dt);
            DeviceArray<float> d_nw(nw);
            DeviceArray<uint16_t> d_qkvz(to_bf16(qkvz));
            DeviceArray<uint16_t> d_ba(to_bf16(ba));
            DeviceArray<int32_t> d_parents(parents);

            DeviceArray<float> d_csnap(static_cast<std::size_t>(n) * s.conv_state_elems());
            DeviceArray<uint16_t> d_qkv_stash(static_cast<std::size_t>(n) * ch);
            DeviceArray<uint16_t> d_cin_stash(static_cast<std::size_t>(n) * ch);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(n) * val_dim);
            const std::size_t q8_blks = static_cast<std::size_t>(n) * s.v_heads * 4;
            DeviceArray<int32_t> d_qs(q8_blks * 8);
            DeviceArray<float> d_ds(q8_blks * 2);
            const std::vector<int32_t> zeros(static_cast<std::size_t>(s.v_heads), 0);
            DeviceArray<int32_t> d_cnt(zeros);

            const auto* qkv_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
            const auto* z_ptr = qkv_ptr + ch;
            const auto* b_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
            const auto* a_ptr = b_ptr + s.v_heads;

            const bool used_q8 = gdn::conv1d_recurrent_verify_tree_norm_gated(
                s, qkv_ptr, qkvz_stride, d_cw.get(), d_cs0.get(), d_csnap.get(),
                reinterpret_cast<__nv_bfloat16*>(d_qkv_stash.get()),
                reinterpret_cast<__nv_bfloat16*>(d_cin_stash.get()), a_ptr, b_ptr, d_alog.get(),
                d_dt.get(), true, d_rs0.get(), z_ptr, qkvz_stride, d_nw.get(),
                reinterpret_cast<__nv_bfloat16*>(d_out.get()), d_qs.get(), d_ds.get(), d_cnt.get(),
                n, d_parents.get(), ctx.stream.get(), ba_stride);
            ctx.sync();

            const auto got_out = d_out.download();
            const auto got_qs = d_qs.download();
            const auto got_ds = d_ds.download();
            const auto got_csnap = d_csnap.download();
            const auto got_qkv_stash = d_qkv_stash.download();
            const auto got_cnt = d_cnt.download();
            const auto got_rs_unchanged = d_rs0.download();
            const auto got_cs_unchanged = d_cs0.download();

            bool exact = used_q8 && (got_cnt == zeros) && (got_rs_unchanged == rs0) &&
                         (got_cs_unchanged == cs0);

            for (int node = 0; node < n; ++node) {
                const auto path = root_to_node_path(parents, node);
                const int plen = static_cast<int>(path.size());
                std::vector<float> p_qkvz(static_cast<std::size_t>(plen) * qkvz_stride);
                std::vector<float> p_ba(static_cast<std::size_t>(plen) * ba_stride);
                for (int k = 0; k < plen; ++k) {
                    const int pn = path[static_cast<std::size_t>(k)];
                    std::copy_n(qkvz.data() + static_cast<std::size_t>(pn) * qkvz_stride,
                                qkvz_stride,
                                p_qkvz.data() + static_cast<std::size_t>(k) * qkvz_stride);
                    std::copy_n(ba.data() + static_cast<std::size_t>(pn) * ba_stride, ba_stride,
                                p_ba.data() + static_cast<std::size_t>(k) * ba_stride);
                }
                DeviceArray<uint16_t> dp_qkvz(to_bf16(p_qkvz));
                DeviceArray<uint16_t> dp_ba(to_bf16(p_ba));
                DeviceArray<float> dp_cs(cs0);
                DeviceArray<float> dp_rs(rs0);
                DeviceArray<uint16_t> dp_conv_out(static_cast<std::size_t>(plen) * ch);
                DeviceArray<uint16_t> dp_out(static_cast<std::size_t>(plen) * val_dim);
                const std::size_t p_q8_blks = static_cast<std::size_t>(plen) * s.v_heads * 4;
                DeviceArray<int32_t> dp_qs(p_q8_blks * 8);
                DeviceArray<float> dp_ds(p_q8_blks * 2);

                const auto* pqkv = reinterpret_cast<const __nv_bfloat16*>(dp_qkvz.get());
                const auto* pz = pqkv + ch;
                const auto* pb = reinterpret_cast<const __nv_bfloat16*>(dp_ba.get());
                const auto* pa = pb + s.v_heads;

                gdn::conv1d_silu_strided(pqkv, qkvz_stride, d_cw.get(), dp_cs.get(), dp_cs.get(),
                                         reinterpret_cast<__nv_bfloat16*>(dp_conv_out.get()), plen,
                                         ch, s.conv_k, ctx.stream.get());
                const auto* pc = reinterpret_cast<const __nv_bfloat16*>(dp_conv_out.get());
                gdn::recurrent_step_fused_norm_gated_q8(
                    s, pc, pc + s.key_dim(), pc + 2 * s.key_dim(), ch, ch, ch, pa, pb, d_alog.get(),
                    d_dt.get(), true, dp_rs.get(), dp_rs.get(), pz, qkvz_stride, d_nw.get(),
                    reinterpret_cast<__nv_bfloat16*>(dp_out.get()), dp_qs.get(), dp_ds.get(),
                    d_cnt.get(), plen, ctx.stream.get(), nullptr, -1, ba_stride);
                ctx.sync();

                const auto ref_out = dp_out.download();
                const auto ref_qs = dp_qs.download();
                const auto ref_ds = dp_ds.download();
                const auto ref_cs = dp_cs.download();
                const auto ref_conv_out = dp_conv_out.download();

                const std::size_t last = static_cast<std::size_t>(plen - 1);
                const std::size_t got_off = static_cast<std::size_t>(node) * val_dim;
                const std::size_t ref_off = last * val_dim;
                for (int d = 0; d < val_dim; ++d) {
                    if (got_out[got_off + d] != ref_out[ref_off + d]) exact = false;
                }
                const std::size_t q8_row = static_cast<std::size_t>(s.v_heads) * 4;
                for (std::size_t j = 0; j < q8_row * 8; ++j) {
                    if (got_qs[static_cast<std::size_t>(node) * q8_row * 8 + j] !=
                        ref_qs[last * q8_row * 8 + j]) {
                        exact = false;
                    }
                }
                for (std::size_t j = 0; j < q8_row * 2; ++j) {
                    if (got_ds[static_cast<std::size_t>(node) * q8_row * 2 + j] !=
                        ref_ds[last * q8_row * 2 + j]) {
                        exact = false;
                    }
                }
                for (std::size_t j = 0; j < s.conv_state_elems(); ++j) {
                    if (got_csnap[static_cast<std::size_t>(node) * s.conv_state_elems() + j] !=
                        ref_cs[j]) {
                        exact = false;
                    }
                }
                for (int d = 0; d < ch; ++d) {
                    if (got_qkv_stash[static_cast<std::size_t>(node) * ch + d] !=
                        ref_conv_out[last * ch + d]) {
                        exact = false;
                    }
                }
            }

            std::printf("%s conv1d_recurrent_verify_tree_norm_gated tree=%zu N=%d %s bit-exact=%d\n",
                        exact ? "PASS" : "FAIL", ti, n,
                        hm == gdn::HeadMap::tiled ? "tiled" : "grouped", int(exact));
            ok &= exact;
        }
    }

    {
        gdn::Shape s{};
        s.k_heads = 4;
        s.v_heads = 8;
        s.head_dim = 128;
        s.conv_k = 4;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const int ba_stride = 2 * s.v_heads;
        constexpr int k_layers = 3;
        constexpr int k_n = 8;
        const std::vector<int32_t> parents{-1, 0, 1, 2, 0, 1, 4, 2};
        const std::vector<int32_t> acc_path{0, 1, 2, 7};
        const int plen = static_cast<int>(acc_path.size());

        std::vector<DeviceArray<float>> d_cw, d_alog, d_dt, d_nw;
        std::vector<DeviceArray<float>> d_rs_snap, d_cs_snap, d_rs_rep, d_cs_rep, d_rs_ref, d_cs_ref;
        std::vector<DeviceArray<float>> d_csnap;
        std::vector<DeviceArray<uint16_t>> d_qkvz, d_ba, d_qkv_stash, d_cin_stash, d_out;
        DeviceArray<int32_t> d_parents(parents);
        DeviceArray<int32_t> d_path(acc_path);
        DeviceArray<int32_t> d_plen(std::vector<int32_t>{plen});
        DeviceArray<int32_t> d_cnt(std::vector<int32_t>(static_cast<std::size_t>(s.v_heads), 0));

        std::vector<float*> rs_snap_ptrs(k_layers), cs_snap_ptrs(k_layers);
        std::vector<float*> rs_rep_ptrs(k_layers), cs_rep_ptrs(k_layers);
        std::vector<const float*> csnap_ptrs(k_layers), alog_ptrs(k_layers), dt_ptrs(k_layers);
        std::vector<const __nv_bfloat16*> cin_ptrs(k_layers), cout_ptrs(k_layers),
            a_ptrs(k_layers), b_ptrs(k_layers);

        for (int l = 0; l < k_layers; ++l) {
            const auto cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
            const auto cs0 = randn(rng, s.conv_state_elems(), 0.3);
            const auto rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
            const auto alog = randn(rng, s.v_heads, 0.2, -1.0);
            const auto dt = randn(rng, s.v_heads, 0.2, 0.0);
            const auto nw = randn(rng, s.head_dim, 0.3, 1.0);
            const auto qkvz = randn_bf16(rng, static_cast<std::size_t>(k_n) * qkvz_stride, 0.45);
            const auto ba = randn_bf16(rng, static_cast<std::size_t>(k_n) * ba_stride, 0.4);

            d_cw.emplace_back(cw);
            d_alog.emplace_back(alog);
            d_dt.emplace_back(dt);
            d_nw.emplace_back(nw);
            d_rs_snap.emplace_back(rs0);
            d_cs_snap.emplace_back(cs0);
            d_rs_rep.emplace_back(rs0);
            d_cs_rep.emplace_back(cs0);
            d_rs_ref.emplace_back(rs0);
            d_cs_ref.emplace_back(cs0);
            d_csnap.emplace_back(static_cast<std::size_t>(k_n) * s.conv_state_elems());
            d_qkvz.emplace_back(to_bf16(qkvz));
            d_ba.emplace_back(to_bf16(ba));
            d_qkv_stash.emplace_back(static_cast<std::size_t>(k_n) * ch);
            d_cin_stash.emplace_back(static_cast<std::size_t>(k_n) * ch);
            d_out.emplace_back(static_cast<std::size_t>(k_n) * val_dim);

            const auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.back().get());
            const auto* b_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.back().get());
            const auto* a_p = b_p + s.v_heads;

            gdn::conv1d_recurrent_verify_tree_norm_gated(
                s, qkv_p, qkvz_stride, d_cw.back().get(), d_cs_snap.back().get(),
                d_csnap.back().get(), reinterpret_cast<__nv_bfloat16*>(d_qkv_stash.back().get()),
                reinterpret_cast<__nv_bfloat16*>(d_cin_stash.back().get()), a_p, b_p,
                d_alog.back().get(), d_dt.back().get(), true, d_rs_snap.back().get(), qkv_p + ch,
                qkvz_stride, d_nw.back().get(), reinterpret_cast<__nv_bfloat16*>(d_out.back().get()),
                nullptr, nullptr, d_cnt.get(), k_n, d_parents.get(), ctx.stream.get(), ba_stride);

            std::vector<float> p_qkvz(static_cast<std::size_t>(plen) * qkvz_stride);
            std::vector<float> p_ba(static_cast<std::size_t>(plen) * ba_stride);
            for (int k = 0; k < plen; ++k) {
                const int pn = acc_path[static_cast<std::size_t>(k)];
                std::copy_n(qkvz.data() + static_cast<std::size_t>(pn) * qkvz_stride, qkvz_stride,
                            p_qkvz.data() + static_cast<std::size_t>(k) * qkvz_stride);
                std::copy_n(ba.data() + static_cast<std::size_t>(pn) * ba_stride, ba_stride,
                            p_ba.data() + static_cast<std::size_t>(k) * ba_stride);
            }
            DeviceArray<uint16_t> dp_qkvz(to_bf16(p_qkvz));
            DeviceArray<uint16_t> dp_ba(to_bf16(p_ba));
            DeviceArray<uint16_t> dp_conv_out(static_cast<std::size_t>(plen) * ch);
            DeviceArray<uint16_t> dp_dummy_out(static_cast<std::size_t>(plen) * val_dim);
            gdn::conv1d_silu_strided(reinterpret_cast<const __nv_bfloat16*>(dp_qkvz.get()),
                                     qkvz_stride, d_cw.back().get(), d_cs_ref.back().get(),
                                     d_cs_ref.back().get(),
                                     reinterpret_cast<__nv_bfloat16*>(dp_conv_out.get()), plen, ch,
                                     s.conv_k, ctx.stream.get());
            const auto* pc = reinterpret_cast<const __nv_bfloat16*>(dp_conv_out.get());
            const auto* pb = reinterpret_cast<const __nv_bfloat16*>(dp_ba.get());
            gdn::recurrent_step_fused(s, pc, pc + s.key_dim(), pc + 2 * s.key_dim(), ch, ch, ch,
                                      pb + s.v_heads, pb, d_alog.back().get(), d_dt.back().get(),
                                      true, d_rs_ref.back().get(), d_rs_ref.back().get(),
                                      reinterpret_cast<__nv_bfloat16*>(dp_dummy_out.get()), plen,
                                      ctx.stream.get(), nullptr, -1, ba_stride);
            ctx.sync();

            rs_snap_ptrs[static_cast<std::size_t>(l)] = d_rs_snap.back().get();
            cs_snap_ptrs[static_cast<std::size_t>(l)] = d_cs_snap.back().get();
            rs_rep_ptrs[static_cast<std::size_t>(l)] = d_rs_rep.back().get();
            cs_rep_ptrs[static_cast<std::size_t>(l)] = d_cs_rep.back().get();
            csnap_ptrs[static_cast<std::size_t>(l)] = d_csnap.back().get();
            alog_ptrs[static_cast<std::size_t>(l)] = d_alog.back().get();
            dt_ptrs[static_cast<std::size_t>(l)] = d_dt.back().get();
            cin_ptrs[static_cast<std::size_t>(l)] =
                reinterpret_cast<const __nv_bfloat16*>(d_cin_stash.back().get());
            cout_ptrs[static_cast<std::size_t>(l)] =
                reinterpret_cast<const __nv_bfloat16*>(d_qkv_stash.back().get());
            a_ptrs[static_cast<std::size_t>(l)] = a_p;
            b_ptrs[static_cast<std::size_t>(l)] = b_p;
        }

        DeviceArray<float*> dp_rs_snap(rs_snap_ptrs), dp_cs_snap(cs_snap_ptrs);
        DeviceArray<float*> dp_rs_rep(rs_rep_ptrs), dp_cs_rep(cs_rep_ptrs);
        DeviceArray<const float*> dp_csnap(csnap_ptrs), dp_alog(alog_ptrs), dp_dt(dt_ptrs);
        DeviceArray<const __nv_bfloat16*> dp_cin(cin_ptrs), dp_cout(cout_ptrs), dp_a(a_ptrs),
            dp_b(b_ptrs);

        gdn::TreeReplayCommitParams p_snap{};
        p_snap.shape = s;
        p_snap.num_layers = k_layers;
        p_snap.max_nodes = k_n;
        p_snap.ba_stride = ba_stride;
        p_snap.a_is_neg_exp = true;
        p_snap.commit_conv = true;
        p_snap.rec_states_dev = dp_rs_snap.get();
        p_snap.conv_states_dev = dp_cs_snap.get();
        p_snap.conv_snapshots_dev = dp_csnap.get();
        p_snap.conv_out_dev = dp_cout.get();
        p_snap.a_dev = dp_a.get();
        p_snap.b_dev = dp_b.get();
        p_snap.a_log_dev = dp_alog.get();
        p_snap.dt_bias_dev = dp_dt.get();
        p_snap.path_nodes_dev = d_path.get();
        p_snap.path_len_dev = d_plen.get();

        cuda::Graph graph;
        graph.capture(ctx.stream.get(), [&] { gdn::commit_replay_tree(p_snap, ctx.stream.get()); });
        graph.instantiate(ctx.stream.get());
        graph.launch(ctx.stream.get());

        gdn::TreeReplayCommitParams p_rep = p_snap;
        p_rep.rec_states_dev = dp_rs_rep.get();
        p_rep.conv_states_dev = dp_cs_rep.get();
        p_rep.conv_snapshots_dev = nullptr;
        p_rep.conv_in_dev = dp_cin.get();
        p_rep.path_len_dev = nullptr;
        p_rep.path_len = plen;
        gdn::commit_replay_tree(p_rep, ctx.stream.get());
        ctx.sync();

        bool exact = true;
        for (int l = 0; l < k_layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            exact &= (d_rs_snap[li].download() == d_rs_ref[li].download());
            exact &= (d_cs_snap[li].download() == d_cs_ref[li].download());
            exact &= (d_rs_rep[li].download() == d_rs_ref[li].download());
            exact &= (d_cs_rep[li].download() == d_cs_ref[li].download());
        }
        std::printf("%s commit_replay_tree (graph+snap+conv_in) L=%d bit-exact=%d\n",
                    exact ? "PASS" : "FAIL", k_layers, int(exact));
        ok &= exact;
    }

    {
        gdn::Shape s{};
        s.k_heads = 4;
        s.v_heads = 8;
        s.head_dim = 128;
        s.conv_k = 4;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const int ba_stride = 2 * s.v_heads;
        constexpr int k_n = 8;
        const std::vector<int32_t> parents{-1, 0, 1, 2, 0, 1, 4, 2};
        const std::vector<int32_t> path0{0, 1, 5};

        const auto cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
        const auto cs0 = randn(rng, s.conv_state_elems(), 0.3);
        const auto rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
        const auto alog = randn(rng, s.v_heads, 0.2, -1.0);
        const auto dt = randn(rng, s.v_heads, 0.2, 0.0);
        const auto nw = randn(rng, s.head_dim, 0.3, 1.0);
        const auto qkvz0 = randn_bf16(rng, static_cast<std::size_t>(k_n) * qkvz_stride, 0.45);
        const auto ba0 = randn_bf16(rng, static_cast<std::size_t>(k_n) * ba_stride, 0.4);
        const auto qkvz1 = randn_bf16(rng, static_cast<std::size_t>(k_n) * qkvz_stride, 0.45);
        const auto ba1 = randn_bf16(rng, static_cast<std::size_t>(k_n) * ba_stride, 0.4);

        DeviceArray<float> d_cw(cw), d_alog(alog), d_dt(dt), d_nw(nw);
        DeviceArray<float> d_cs_bank0(cs0), d_cs_bank1(s.conv_state_elems()), d_rs_fold(rs0);
        DeviceArray<float> d_cs_ref(cs0), d_rs_ref(rs0);
        DeviceArray<uint16_t> d_qkvz0(to_bf16(qkvz0)), d_ba0(to_bf16(ba0));
        DeviceArray<uint16_t> d_qkvz1(to_bf16(qkvz1)), d_ba1(to_bf16(ba1));
        DeviceArray<uint16_t> d_cin0(static_cast<std::size_t>(k_n) * ch),
            d_cout0(static_cast<std::size_t>(k_n) * ch);
        DeviceArray<uint16_t> d_cin1(static_cast<std::size_t>(k_n) * ch),
            d_cout1(static_cast<std::size_t>(k_n) * ch);
        DeviceArray<uint16_t> d_out0(static_cast<std::size_t>(k_n) * val_dim),
            d_out1_fold(static_cast<std::size_t>(k_n) * val_dim),
            d_out1_ref(static_cast<std::size_t>(k_n) * val_dim);
        DeviceArray<int32_t> d_parents(parents), d_path0(path0);
        DeviceArray<int32_t> d_plen0(std::vector<int32_t>{0});
        DeviceArray<int32_t> d_plen1(std::vector<int32_t>{static_cast<int32_t>(path0.size())});
        DeviceArray<int32_t> d_cnt(std::vector<int32_t>(static_cast<std::size_t>(s.v_heads), 0));

        const auto* qkv0_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz0.get());
        const auto* b0_p = reinterpret_cast<const __nv_bfloat16*>(d_ba0.get());
        const auto* qkv1_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz1.get());
        const auto* b1_p = reinterpret_cast<const __nv_bfloat16*>(d_ba1.get());

        gdn::TreeDeferredFold f0{};
        f0.conv_state_prev = d_cs_bank0.get();
        f0.conv_state_out = d_cs_bank1.get();
        f0.prev_conv_in = reinterpret_cast<const __nv_bfloat16*>(d_cin1.get());
        f0.prev_conv_out = reinterpret_cast<const __nv_bfloat16*>(d_cout1.get());
        f0.prev_a = b1_p + s.v_heads;
        f0.prev_b = b1_p;
        f0.prev_ba_stride = ba_stride;
        f0.prev_path_nodes_dev = d_path0.get();
        f0.prev_path_len_dev = d_plen0.get();
        f0.prev_max_nodes = k_n;

        gdn::conv1d_recurrent_verify_tree_norm_gated(
            s, qkv0_p, qkvz_stride, d_cw.get(), f0, nullptr,
            reinterpret_cast<__nv_bfloat16*>(d_cout0.get()),
            reinterpret_cast<__nv_bfloat16*>(d_cin0.get()), b0_p + s.v_heads, b0_p, d_alog.get(),
            d_dt.get(), true, d_rs_fold.get(), qkv0_p + ch, qkvz_stride, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out0.get()), nullptr, nullptr, d_cnt.get(), k_n,
            d_parents.get(), ctx.stream.get(), ba_stride);

        gdn::TreeDeferredFold f1{};
        f1.conv_state_prev = d_cs_bank1.get();
        f1.conv_state_out = d_cs_bank0.get();
        f1.prev_conv_in = reinterpret_cast<const __nv_bfloat16*>(d_cin0.get());
        f1.prev_conv_out = reinterpret_cast<const __nv_bfloat16*>(d_cout0.get());
        f1.prev_a = b0_p + s.v_heads;
        f1.prev_b = b0_p;
        f1.prev_ba_stride = ba_stride;
        f1.prev_path_nodes_dev = d_path0.get();
        f1.prev_path_len_dev = d_plen1.get();
        f1.prev_max_nodes = k_n;

        gdn::conv1d_recurrent_verify_tree_norm_gated(
            s, qkv1_p, qkvz_stride, d_cw.get(), f1, nullptr,
            reinterpret_cast<__nv_bfloat16*>(d_cout1.get()),
            reinterpret_cast<__nv_bfloat16*>(d_cin1.get()), b1_p + s.v_heads, b1_p, d_alog.get(),
            d_dt.get(), true, d_rs_fold.get(), qkv1_p + ch, qkvz_stride, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out1_fold.get()), nullptr, nullptr, d_cnt.get(), k_n,
            d_parents.get(), ctx.stream.get(), ba_stride);

        float* rs_ref_arr[1] = {d_rs_ref.get()};
        float* cs_ref_arr[1] = {d_cs_ref.get()};
        const __nv_bfloat16* cin_arr[1] = {reinterpret_cast<const __nv_bfloat16*>(d_cin0.get())};
        const __nv_bfloat16* cout_arr[1] = {reinterpret_cast<const __nv_bfloat16*>(d_cout0.get())};
        const __nv_bfloat16* a_arr[1] = {b0_p + s.v_heads};
        const __nv_bfloat16* b_arr[1] = {b0_p};
        const float* alog_arr[1] = {d_alog.get()};
        const float* dt_arr[1] = {d_dt.get()};
        DeviceArray<float*> dp_rs_ref(std::vector<float*>{rs_ref_arr[0]});
        DeviceArray<float*> dp_cs_ref(std::vector<float*>{cs_ref_arr[0]});
        DeviceArray<const __nv_bfloat16*> dp_cin(std::vector<const __nv_bfloat16*>{cin_arr[0]});
        DeviceArray<const __nv_bfloat16*> dp_cout(std::vector<const __nv_bfloat16*>{cout_arr[0]});
        DeviceArray<const __nv_bfloat16*> dp_a(std::vector<const __nv_bfloat16*>{a_arr[0]});
        DeviceArray<const __nv_bfloat16*> dp_b(std::vector<const __nv_bfloat16*>{b_arr[0]});
        DeviceArray<const float*> dp_alog(std::vector<const float*>{alog_arr[0]});
        DeviceArray<const float*> dp_dt(std::vector<const float*>{dt_arr[0]});

        gdn::TreeReplayCommitParams cref{};
        cref.shape = s;
        cref.num_layers = 1;
        cref.max_nodes = k_n;
        cref.ba_stride = ba_stride;
        cref.a_is_neg_exp = true;
        cref.commit_conv = true;
        cref.rec_states_dev = dp_rs_ref.get();
        cref.conv_states_dev = dp_cs_ref.get();
        cref.conv_in_dev = dp_cin.get();
        cref.conv_out_dev = dp_cout.get();
        cref.a_dev = dp_a.get();
        cref.b_dev = dp_b.get();
        cref.a_log_dev = dp_alog.get();
        cref.dt_bias_dev = dp_dt.get();
        cref.path_nodes_dev = d_path0.get();
        cref.path_len = static_cast<int>(path0.size());
        gdn::commit_replay_tree(cref, ctx.stream.get());

        gdn::conv1d_recurrent_verify_tree_norm_gated(
            s, qkv1_p, qkvz_stride, d_cw.get(), d_cs_ref.get(), nullptr, nullptr, nullptr,
            b1_p + s.v_heads, b1_p, d_alog.get(), d_dt.get(), true, d_rs_ref.get(), qkv1_p + ch,
            qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out1_ref.get()), nullptr,
            nullptr, d_cnt.get(), k_n, d_parents.get(), ctx.stream.get(), ba_stride);
        ctx.sync();

        const bool exact = (d_out1_fold.download() == d_out1_ref.download()) &&
                           (d_rs_fold.download() == d_rs_ref.download()) &&
                           (d_cs_bank0.download() == d_cs_ref.download());
        std::printf("%s conv1d_recurrent_verify_tree_norm_gated deferred_fold bit-exact=%d\n",
                    exact ? "PASS" : "FAIL", int(exact));
        ok &= exact;
    }

    {
        gdn::Shape s{};
        s.k_heads = 4;
        s.v_heads = 8;
        s.head_dim = 128;
        s.conv_k = 4;
        const int ch = s.qkv_dim();
        const int val_dim = s.value_dim();
        const int qkvz_stride = ch + val_dim;
        const int ba_stride = 2 * s.v_heads;
        constexpr int k_b = 4;
        constexpr int k_m = 8;
        const int total_rows = k_b * k_m;

        const auto cw = randn(rng, static_cast<std::size_t>(ch) * s.conv_k, 0.35);
        const auto alog = randn(rng, s.v_heads, 0.2, -1.0);
        const auto dt = randn(rng, s.v_heads, 0.2, 0.0);
        const auto nw = randn(rng, s.head_dim, 0.3, 1.0);
        const auto qkvz = randn_bf16(rng, static_cast<std::size_t>(total_rows) * qkvz_stride, 0.45);
        const auto ba = randn_bf16(rng, static_cast<std::size_t>(total_rows) * ba_stride, 0.4);

        const std::vector<std::vector<int32_t>> lane_trees = {
            {-1, 0, 1, 2, 0, 1, 4, 2},
            {-1, 0, 0, 1, 2, 0, 0, 0},
            {-1, 0, 1, 2, 3, 4, 5, 6},
            {-1, 0, 0, 1, 1, 2, 2, 0},
        };
        const std::array<int, k_b> lane_valid{8, 5, 0, 7};
        const std::array<int, k_b> lane_active{1, 1, 0, 1};
        const std::vector<std::vector<int32_t>> lane_paths = {
            {0, 1, 5},
            {0, 2, 4},
            {0},
            {0, 2, 6},
        };

        std::vector<int32_t> h_parents(static_cast<std::size_t>(total_rows), -1);
        std::vector<int32_t> h_paths(static_cast<std::size_t>(total_rows), 0);
        std::vector<int32_t> h_plens(k_b, 0);
        std::vector<gdn::BatchLaneControl> h_lanes(k_b);
        std::vector<DeviceArray<float>> slot_cs, slot_rs, slot_csnap, ref_cs, ref_rs;
        std::vector<gdn::BatchSlotPointers> h_slots(k_b);

        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            for (int i = 0; i < k_m; ++i) {
                h_parents[bi * k_m + static_cast<std::size_t>(i)] =
                    lane_trees[bi][static_cast<std::size_t>(i)];
            }
            for (std::size_t j = 0; j < lane_paths[bi].size(); ++j) {
                h_paths[bi * k_m + j] = lane_paths[bi][j];
            }
            h_plens[bi] = lane_active[bi] ? static_cast<int32_t>(lane_paths[bi].size()) : 0;
            h_lanes[bi].phys_slot = b;
            h_lanes[bi].active = lane_active[bi];
            h_lanes[bi].m_valid = lane_valid[bi];

            const auto cs0 = randn(rng, s.conv_state_elems(), 0.3);
            const auto rs0 = randn(rng, s.recurrent_state_elems(), 0.15);
            slot_cs.emplace_back(cs0);
            slot_rs.emplace_back(rs0);
            slot_csnap.emplace_back(static_cast<std::size_t>(k_m) * s.conv_state_elems());
            ref_cs.emplace_back(cs0);
            ref_rs.emplace_back(rs0);
            h_slots[bi].conv_state = slot_cs.back().get();
            h_slots[bi].rec_state = slot_rs.back().get();
            h_slots[bi].conv_snap = slot_csnap.back().get();
        }

        DeviceArray<float> d_cw(cw), d_alog(alog), d_dt(dt), d_nw(nw);
        DeviceArray<uint16_t> d_qkvz(to_bf16(qkvz)), d_ba(to_bf16(ba));
        DeviceArray<uint16_t> d_qkv_stash(static_cast<std::size_t>(total_rows) * ch);
        DeviceArray<uint16_t> d_cin_stash(static_cast<std::size_t>(total_rows) * ch);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(total_rows) * val_dim);
        const std::size_t q8_blks = static_cast<std::size_t>(total_rows) * s.v_heads * 4;
        DeviceArray<int32_t> d_qs(q8_blks * 8);
        DeviceArray<float> d_ds(q8_blks * 2);
        DeviceArray<int32_t> d_parents(h_parents), d_paths(h_paths), d_plens(h_plens);
        DeviceArray<gdn::BatchSlotPointers> d_slots(h_slots);
        DeviceArray<gdn::BatchLaneControl> d_lanes(h_lanes);
        DeviceArray<int32_t> d_cnt(std::vector<int32_t>(static_cast<std::size_t>(s.v_heads), 0));

        const auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(d_qkvz.get());
        const auto* b_p = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
        const bool q8_ok = gdn::conv1d_recurrent_verify_tree_norm_gated_batched(
            s, qkv_p, qkvz_stride, d_cw.get(), reinterpret_cast<__nv_bfloat16*>(d_qkv_stash.get()),
            reinterpret_cast<__nv_bfloat16*>(d_cin_stash.get()), b_p + s.v_heads, b_p, d_alog.get(),
            d_dt.get(), true, d_slots.get(), d_lanes.get(), qkv_p + ch, qkvz_stride, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out.get()), d_qs.get(), d_ds.get(), k_b, k_m,
            d_parents.get(), ctx.stream.get(), true, ba_stride, k_m);
        ctx.sync();

        const auto got_out = d_out.download();
        const auto got_qs = d_qs.download();
        const auto got_ds = d_ds.download();

        bool exact = q8_ok;
        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            if (!lane_active[bi]) {
                for (int r = 0; r < k_m * val_dim; ++r) {
                    if (got_out[bi * k_m * val_dim + static_cast<std::size_t>(r)] != 0u) {
                        exact = false;
                    }
                }
                continue;
            }
            const int nv = lane_valid[bi];
            DeviceArray<uint16_t> solo_out(static_cast<std::size_t>(nv) * val_dim);
            const std::size_t solo_q8 = static_cast<std::size_t>(nv) * s.v_heads * 4;
            DeviceArray<int32_t> solo_qs(solo_q8 * 8);
            DeviceArray<float> solo_ds(solo_q8 * 2);
            const auto* lqkv = qkv_p + bi * k_m * qkvz_stride;
            const auto* lb = b_p + bi * k_m * ba_stride;
            gdn::conv1d_recurrent_verify_tree_norm_gated(
                s, lqkv, qkvz_stride, d_cw.get(), ref_cs[bi].get(), nullptr, nullptr, nullptr,
                lb + s.v_heads, lb, d_alog.get(), d_dt.get(), true, ref_rs[bi].get(), lqkv + ch,
                qkvz_stride, d_nw.get(), reinterpret_cast<__nv_bfloat16*>(solo_out.get()),
                solo_qs.get(), solo_ds.get(), d_cnt.get(), nv, d_parents.get() + bi * k_m,
                ctx.stream.get(), ba_stride);
            ctx.sync();
            const auto ref_o = solo_out.download();
            const auto ref_q = solo_qs.download();
            const auto ref_d = solo_ds.download();
            for (std::size_t j = 0; j < ref_o.size(); ++j) {
                if (got_out[bi * k_m * val_dim + j] != ref_o[j]) exact = false;
            }
            const std::size_t q8_lane_q = static_cast<std::size_t>(k_m) * s.v_heads * 32;
            const std::size_t q8_lane_d = static_cast<std::size_t>(k_m) * s.v_heads * 8;
            for (std::size_t j = 0; j < ref_q.size(); ++j) {
                if (got_qs[bi * q8_lane_q + j] != ref_q[j]) exact = false;
            }
            for (std::size_t j = 0; j < ref_d.size(); ++j) {
                if (got_ds[bi * q8_lane_d + j] != ref_d[j]) exact = false;
            }
        }

        DeviceArray<const gdn::BatchSlotPointers*> dp_slots(
            std::vector<const gdn::BatchSlotPointers*>{d_slots.get()});
        DeviceArray<const __nv_bfloat16*> dp_cout(
            std::vector<const __nv_bfloat16*>{reinterpret_cast<const __nv_bfloat16*>(d_qkv_stash.get())});
        DeviceArray<const __nv_bfloat16*> dp_cin(
            std::vector<const __nv_bfloat16*>{reinterpret_cast<const __nv_bfloat16*>(d_cin_stash.get())});
        DeviceArray<const __nv_bfloat16*> dp_a(std::vector<const __nv_bfloat16*>{b_p + s.v_heads});
        DeviceArray<const __nv_bfloat16*> dp_b(std::vector<const __nv_bfloat16*>{b_p});
        DeviceArray<const float*> dp_alog(std::vector<const float*>{d_alog.get()});
        DeviceArray<const float*> dp_dt(std::vector<const float*>{d_dt.get()});

        gdn::BatchTreeReplayCommitParams bp{};
        bp.shape = s;
        bp.num_layers = 1;
        bp.b_bucket = k_b;
        bp.m_stride = k_m;
        bp.path_stride = k_m;
        bp.ba_stride = ba_stride;
        bp.a_is_neg_exp = true;
        bp.commit_conv = true;
        bp.slots_dev = dp_slots.get();
        bp.lanes_dev = d_lanes.get();
        bp.path_nodes_dev = d_paths.get();
        bp.path_lens_dev = d_plens.get();
        bp.conv_out_dev = dp_cout.get();
        bp.a_dev = dp_a.get();
        bp.b_dev = dp_b.get();
        bp.a_log_dev = dp_alog.get();
        bp.dt_bias_dev = dp_dt.get();
        gdn::commit_replay_tree_batched(bp, ctx.stream.get());
        ctx.sync();

        for (int b = 0; b < k_b; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            if (!lane_active[bi]) {
                exact &= (slot_rs[bi].download() == ref_rs[bi].download());
                exact &= (slot_cs[bi].download() == ref_cs[bi].download());
                continue;
            }
            const int plen = static_cast<int>(lane_paths[bi].size());
            std::vector<float> p_qkvz(static_cast<std::size_t>(plen) * qkvz_stride);
            std::vector<float> p_ba(static_cast<std::size_t>(plen) * ba_stride);
            for (int k = 0; k < plen; ++k) {
                const int pn = lane_paths[bi][static_cast<std::size_t>(k)];
                const std::size_t row = bi * k_m + static_cast<std::size_t>(pn);
                std::copy_n(qkvz.data() + row * qkvz_stride, qkvz_stride,
                            p_qkvz.data() + static_cast<std::size_t>(k) * qkvz_stride);
                std::copy_n(ba.data() + row * ba_stride, ba_stride,
                            p_ba.data() + static_cast<std::size_t>(k) * ba_stride);
            }
            DeviceArray<uint16_t> dp_qkvz(to_bf16(p_qkvz)), dp_ba(to_bf16(p_ba));
            DeviceArray<uint16_t> dp_conv_out(static_cast<std::size_t>(plen) * ch);
            DeviceArray<uint16_t> dp_dummy(static_cast<std::size_t>(plen) * val_dim);
            gdn::conv1d_silu_strided(reinterpret_cast<const __nv_bfloat16*>(dp_qkvz.get()),
                                     qkvz_stride, d_cw.get(), ref_cs[bi].get(), ref_cs[bi].get(),
                                     reinterpret_cast<__nv_bfloat16*>(dp_conv_out.get()), plen, ch,
                                     s.conv_k, ctx.stream.get());
            const auto* pc = reinterpret_cast<const __nv_bfloat16*>(dp_conv_out.get());
            const auto* pb = reinterpret_cast<const __nv_bfloat16*>(dp_ba.get());
            gdn::recurrent_step_fused(s, pc, pc + s.key_dim(), pc + 2 * s.key_dim(), ch, ch, ch,
                                      pb + s.v_heads, pb, d_alog.get(), d_dt.get(), true,
                                      ref_rs[bi].get(), ref_rs[bi].get(),
                                      reinterpret_cast<__nv_bfloat16*>(dp_dummy.get()), plen,
                                      ctx.stream.get(), nullptr, -1, ba_stride);
            ctx.sync();
            exact &= (slot_rs[bi].download() == ref_rs[bi].download());
            exact &= (slot_cs[bi].download() == ref_cs[bi].download());
        }
        std::printf("%s conv1d_recurrent_verify_tree_batched + commit_replay_tree_batched "
                    "B=%d bit-exact=%d\n",
                    exact ? "PASS" : "FAIL", k_b, int(exact));
        ok &= exact;
    }

    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_gdn", [] {
        GpuContext ctx;
        Rng rng(20261204);
        bool ok = true;
        ok &= test_conv1d(ctx, rng);
        ok &= test_gates_and_recurrent(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_gates_and_recurrent(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_prefill(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_prefill(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_prefill_conv_and_out_norm_quant(ctx, rng);
        ok &= test_rms_norm_gated_sigmoid(ctx, rng);
        ok &= test_fused_conv_recurrent_decode(ctx, rng);
        ok &= test_conv1d_recurrent_verify_norm_gated(ctx, rng);
        ok &= test_v128_batched_fused(ctx, rng);
        ok &= test_commit_replay_ssm(ctx, rng);
        ok &= test_tree_verify_and_commit(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
    });
}
