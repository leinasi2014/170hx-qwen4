#include "l0_common.h"

#include "kernels/attn/gqa_qsa.h"
#include "models/qwen4/kernels/vision/vision.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/vision.h"
#include <cstdlib>

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace vk = seppia::models::qwen4::vk;
namespace q4k = seppia::models::qwen4::kernels_q4;

namespace {

void patch_position(int p, int cols, int& row, int& col) noexcept {
    const int tile = p / 4;
    const int in = p % 4;
    row = (tile / cols) * 2 + in / 2;
    col = (tile % cols) * 2 + in % 2;
}

double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) noexcept {
    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_to_f32(a[i]);
        const double vb = bf16_to_f32(b[i]);
        dot += va * vb;
        n1 += va * va;
        n2 += vb * vb;
    }
    return dot / (std::sqrt(n1) * std::sqrt(n2));
}

bool test_patchify(const GpuContext& ctx, Rng& rng, int height, int width) {
    const int rows = (height + vk::k_tile - 1) / vk::k_tile;
    const int cols = (width + vk::k_tile - 1) / vk::k_tile;
    const int patches = 4 * rows * cols;
    const int out_rows = ((patches + 63) / 64) * 64;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(height) * width * 3);
    for (uint8_t& v : rgb) v = static_cast<uint8_t>(rng.next() & 0xFFu);

    DeviceArray<uint8_t> d_rgb(rgb);
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(out_rows) * vk::k_patch_dim, 0xFFFFu));
    vk::patchify(d_rgb.get(), height, width, rows, cols, d_out.get(), out_rows, ctx.stream.get());
    ctx.sync();

    const auto got = d_out.download();
    const int dst_h = rows * vk::k_tile;
    const int dst_w = cols * vk::k_tile;
    double max_err = 0.0;
    std::size_t wrong_pad = 0;
    for (int p = 0; p < out_rows; ++p) {
        int row = 0;
        int col = 0;
        if (p < patches) patch_position(p, cols, row, col);
        for (int e = 0; e < vk::k_patch_dim; ++e) {
            const uint16_t g = got[static_cast<std::size_t>(p) * vk::k_patch_dim + e];
            if (p >= patches) {
                if (g != 0) ++wrong_pad;
                continue;
            }
            const int c = e >> 8;
            const int rem = e & 255;
            const int py = rem >> 4;
            const int px = rem & 15;
            const int y = row * vk::k_patch + py;
            const int x = col * vk::k_patch + px;
            double v = 0.0;
            if (height == dst_h && width == dst_w) {
                v = static_cast<double>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c]);
            } else {
                const double sy = (y + 0.5) * height / dst_h - 0.5;
                const double sx = (x + 0.5) * width / dst_w - 0.5;
                const double ly = std::floor(sy);
                const double lx = std::floor(sx);
                const double wy = sy - ly;
                const double wx = sx - lx;
                const int y0 = std::clamp(static_cast<int>(ly), 0, height - 1);
                const int y1 = std::clamp(static_cast<int>(ly) + 1, 0, height - 1);
                const int x0 = std::clamp(static_cast<int>(lx), 0, width - 1);
                const int x1 = std::clamp(static_cast<int>(lx) + 1, 0, width - 1);
                const double p00 = rgb[(static_cast<std::size_t>(y0) * width + x0) * 3 + c];
                const double p01 = rgb[(static_cast<std::size_t>(y0) * width + x1) * 3 + c];
                const double p10 = rgb[(static_cast<std::size_t>(y1) * width + x0) * 3 + c];
                const double p11 = rgb[(static_cast<std::size_t>(y1) * width + x1) * 3 + c];
                const double top = p00 + (p01 - p00) * wx;
                const double bot = p10 + (p11 - p10) * wx;
                v = top + (bot - top) * wy;
            }
            const double ref = (v - 127.5) / 127.5;
            max_err = std::max(max_err, std::fabs(static_cast<double>(bf16_to_f32(g)) - ref));
        }
    }
    const bool ok = wrong_pad == 0 && max_err < 1.2e-2;
    std::printf("%s patchify %dx%d: max_err=%.5f wrong_pad=%zu\n", ok ? "PASS" : "FAIL", width,
                height, max_err, wrong_pad);
    return ok;
}

bool test_embed_assemble(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int patches = 4 * rows * cols;
    const int out_rows = ((patches + 63) / 64) * 64;
    const auto x = randn(rng, static_cast<std::size_t>(patches) * vk::k_hidden, 1.0);
    const auto pb = randn(rng, vk::k_hidden, 0.25);
    const auto table =
        randn(rng, static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * vk::k_hidden, 0.5);

    DeviceArray<float> d_x(x), d_pb(pb), d_table(table),
        d_h(std::vector<float>(static_cast<std::size_t>(out_rows) * vk::k_hidden, 7.0f));
    vk::embed_assemble(d_x.get(), d_pb.get(), d_table.get(), rows, cols, d_h.get(), out_rows,
                       ctx.stream.get());
    ctx.sync();

    const auto got = d_h.download();
    std::vector<double> ref(got.size(), 0.0);
    auto taps = [](int idx, int size, int& t0, int& t1, double& w1) {
        if (size <= 1) {
            t0 = 0;
            t1 = 0;
            w1 = 0.0;
            return;
        }
        const double src = static_cast<double>(idx) * (vk::k_pos_grid - 1) / (size - 1);
        const double lo = std::floor(src);
        w1 = src - lo;
        t0 = std::clamp(static_cast<int>(lo), 0, vk::k_pos_grid - 1);
        t1 = std::clamp(static_cast<int>(lo) + 1, 0, vk::k_pos_grid - 1);
    };
    for (int p = 0; p < patches; ++p) {
        int row = 0;
        int col = 0;
        int r0 = 0;
        int r1 = 0;
        int c0 = 0;
        int c1 = 0;
        double wr = 0.0;
        double wc = 0.0;
        patch_position(p, cols, row, col);
        taps(row, rows * 2, r0, r1, wr);
        taps(col, cols * 2, c0, c1, wc);
        const double w00 = (1.0 - wr) * (1.0 - wc);
        const double w01 = (1.0 - wr) * wc;
        const double w10 = wr * (1.0 - wc);
        const double w11 = wr * wc;
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double pos =
                w00 * table[static_cast<std::size_t>(r0 * vk::k_pos_grid + c0) * vk::k_hidden + c] +
                w01 * table[static_cast<std::size_t>(r0 * vk::k_pos_grid + c1) * vk::k_hidden + c] +
                w10 * table[static_cast<std::size_t>(r1 * vk::k_pos_grid + c0) * vk::k_hidden + c] +
                w11 * table[static_cast<std::size_t>(r1 * vk::k_pos_grid + c1) * vk::k_hidden + c];
            ref[static_cast<std::size_t>(p) * vk::k_hidden + c] =
                x[static_cast<std::size_t>(p) * vk::k_hidden + c] + pb[c] + pos;
        }
    }
    double max_err = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    const bool ok = max_err < 1e-5;
    std::printf("%s embed_assemble %dx%d: max_err=%.2e\n", ok ? "PASS" : "FAIL", rows, cols,
                max_err);
    return ok;
}

bool test_layernorm(const GpuContext& ctx, Rng& rng) {
    const int n = 19;
    const auto x = randn(rng, static_cast<std::size_t>(n) * vk::k_hidden, 1.5);
    const auto w = randn(rng, vk::k_hidden, 0.5);
    const auto b = randn(rng, vk::k_hidden, 0.25);

    DeviceArray<float> d_x(x), d_w(w), d_b(b), d_out(std::vector<float>(x.size(), 0.0f));
    vk::layernorm(d_x.get(), d_w.get(), d_b.get(), n, d_out.get(), true, ctx.stream.get());
    ctx.sync();
    const auto got = d_out.download();

    double max_err = 0.0;
    for (int r = 0; r < n; ++r) {
        double mean = 0.0;
        for (int c = 0; c < vk::k_hidden; ++c) mean += x[static_cast<std::size_t>(r) * vk::k_hidden + c];
        mean /= vk::k_hidden;
        double var = 0.0;
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double d = x[static_cast<std::size_t>(r) * vk::k_hidden + c] - mean;
            var += d * d;
        }
        var /= vk::k_hidden;
        const double inv = 1.0 / std::sqrt(var + vk::k_ln_eps);
        for (int c = 0; c < vk::k_hidden; ++c) {
            const double ref =
                (x[static_cast<std::size_t>(r) * vk::k_hidden + c] - mean) * inv * w[c] + b[c];
            max_err = std::max(
                max_err,
                std::fabs(static_cast<double>(got[static_cast<std::size_t>(r) * vk::k_hidden + c]) -
                          ref));
        }
    }
    const bool ok = max_err < 5e-6;
    std::printf("%s layernorm: max_err=%.2e\n", ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_dequant_int4(const GpuContext& ctx, Rng& rng) {
    const int rows = 32;
    const int cols = 256;
    const int gpr = cols / vk::k_int4_group;
    std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * (cols / 2));
    std::vector<float> gscales(static_cast<std::size_t>(rows) * gpr);
    std::vector<float> rscales(rows);
    std::vector<float> inv_rscales(rows);
    std::vector<double> ref(static_cast<std::size_t>(rows) * cols);

    auto* sm_out = reinterpret_cast<uint32_t*>(gscales.data());
    for (int r = 0; r < rows; ++r) {
        float row_amax = 0.0f;
        for (int g = 0; g < gpr; ++g) {
            const uint16_t s16 = f32_to_f16(0.01f + 0.04f * static_cast<float>(rng.next() & 255u) / 255.0f);
            const uint16_t m16 = f32_to_f16(-0.3f + 0.2f * static_cast<float>(rng.next() & 255u) / 255.0f);
            sm_out[static_cast<std::size_t>(r) * gpr + g] =
                static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
            const float sd = f16_to_f32(s16);
            const float md = f16_to_f32(m16);
            row_amax = std::max(row_amax, std::max(std::fabs(md), std::fabs(md + 15.0f * sd)));
            for (int c = 0; c < vk::k_int4_group; c += 2) {
                const int q0 = static_cast<int>(rng.next() & 15u);
                const int q1 = static_cast<int>(rng.next() & 15u);
                packed[static_cast<std::size_t>(r) * (cols / 2) + g * (vk::k_int4_group / 2) +
                       c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                ref[static_cast<std::size_t>(r) * cols + g * vk::k_int4_group + c] =
                    static_cast<double>(q0) * sd + md;
                ref[static_cast<std::size_t>(r) * cols + g * vk::k_int4_group + c + 1] =
                    static_cast<double>(q1) * sd + md;
            }
        }
        rscales[r] = row_amax / 448.0f;
        inv_rscales[r] = 448.0f / row_amax;
    }

    DeviceArray<uint8_t> d_q4(packed);
    DeviceArray<float> d_gs(gscales), d_irs(inv_rscales);
    DeviceArray<uint16_t> d_bf16(std::vector<uint16_t>(ref.size(), 0));
    vk::dequant_weights(d_q4.get(), d_gs.get(), rows, cols, gpu::VisionFormat::int4, d_bf16.get(),
                        ctx.stream.get());
    ctx.sync();
    const auto got_bf16 = d_bf16.download();
    double max_err_bf16 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err_bf16 = std::max(max_err_bf16, std::fabs(bf16_to_f32(got_bf16[i]) - ref[i]));
    }
    const bool ok = max_err_bf16 < 5e-3;
    std::printf("%s dequant_int4->bf16: max_err=%.2e\n", ok ? "PASS" : "FAIL", max_err_bf16);
    return ok;
}

bool test_qkv_and_attention(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int seq_valid = 4 * rows * cols;
    const int seq_padded = ((seq_valid + 63) / 64) * 64;
    const auto qkv = randn(rng, static_cast<std::size_t>(seq_padded) * 3 * vk::k_hidden, 0.5);
    const auto bias = randn(rng, 3 * vk::k_hidden, 0.2);
    std::vector<float> inv_freq(vk::k_rope_freqs);
    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        inv_freq[i] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(vk::k_rope_theta),
                           static_cast<double>(2 * i) / static_cast<double>(vk::k_head_dim / 2)));
    }

    DeviceArray<float> d_qkv(qkv), d_bias(bias), d_inv(inv_freq);
    const std::size_t qkv_elems =
        static_cast<std::size_t>(vk::k_heads) * seq_padded * vk::k_head_dim_pad;
    DeviceArray<uint16_t> d_q(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_k(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_v(std::vector<uint16_t>(qkv_elems, 0xFFFFu));
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(seq_padded) * vk::k_hidden, 0xFFFFu));

    vk::qkv_post(d_qkv.get(), d_bias.get(), nullptr, nullptr, d_inv.get(), rows, cols, 0,
                 seq_padded, seq_padded, d_q.get(), d_k.get(), d_v.get(), ctx.stream.get());
    vk::flash_attention(d_q.get(), d_k.get(), d_v.get(), seq_valid, seq_padded, d_out.get(),
                        ctx.stream.get());
    ctx.sync();

    const auto got_q = d_q.download();
    const auto got_k = d_k.download();
    const auto got_v = d_v.download();
    const auto got_out = d_out.download();

    const int half_d = vk::k_head_dim / 2;
    std::vector<double> ref_q(qkv_elems, 0.0), ref_k(qkv_elems, 0.0), ref_v(qkv_elems, 0.0);
    for (int t = 0; t < seq_valid; ++t) {
        int r = 0;
        int c = 0;
        patch_position(t, cols, r, c);
        for (int h = 0; h < vk::k_heads; ++h) {
            for (int j = 0; j < half_d; ++j) {
                const double angle =
                    (j < vk::k_rope_freqs ? static_cast<double>(r) : static_cast<double>(c)) *
                    inv_freq[j < vk::k_rope_freqs ? j : (j - vk::k_rope_freqs)];
                const double cs = std::cos(angle);
                const double sn = std::sin(angle);
                const int c0 = h * vk::k_head_dim + j;
                const int c1 = c0 + half_d;
                const std::size_t src = static_cast<std::size_t>(t) * 3 * vk::k_hidden;
                const double qa = qkv[src + c0] + bias[c0];
                const double qb = qkv[src + c1] + bias[c1];
                const double ka = qkv[src + vk::k_hidden + c0] + bias[vk::k_hidden + c0];
                const double kb = qkv[src + vk::k_hidden + c1] + bias[vk::k_hidden + c1];
                const double va = qkv[src + 2 * vk::k_hidden + c0] + bias[2 * vk::k_hidden + c0];
                const double vb = qkv[src + 2 * vk::k_hidden + c1] + bias[2 * vk::k_hidden + c1];
                const std::size_t dst =
                    (static_cast<std::size_t>(h) * seq_padded + t) * vk::k_head_dim_pad;
                ref_q[dst + j] = qa * cs - qb * sn;
                ref_q[dst + j + half_d] = qa * sn + qb * cs;
                ref_k[dst + j] = ka * cs - kb * sn;
                ref_k[dst + j + half_d] = ka * sn + kb * cs;
                ref_v[dst + j] = va;
                ref_v[dst + j + half_d] = vb;
            }
        }
    }

    double q_err = 0.0;
    for (std::size_t i = 0; i < qkv_elems; ++i) {
        q_err = std::max(q_err, std::fabs(bf16_to_f32(got_q[i]) - ref_q[i]));
    }

    const double scale = 1.0 / std::sqrt(static_cast<double>(vk::k_head_dim));
    double fa_max_err = 0.0;
    for (int h = 0; h < vk::k_heads; ++h) {
        for (int qi = 0; qi < seq_valid; ++qi) {
            std::vector<double> scores(seq_valid);
            double mx = -1e30;
            for (int ki = 0; ki < seq_valid; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < vk::k_head_dim; ++d) {
                    const std::size_t qo =
                        (static_cast<std::size_t>(h) * seq_padded + qi) * vk::k_head_dim_pad + d;
                    const std::size_t ko =
                        (static_cast<std::size_t>(h) * seq_padded + ki) * vk::k_head_dim_pad + d;
                    dot += static_cast<double>(bf16_to_f32(got_q[qo])) *
                           static_cast<double>(bf16_to_f32(got_k[ko]));
                }
                scores[ki] = dot * scale;
                mx = std::max(mx, scores[ki]);
            }
            double sum = 0.0;
            for (int ki = 0; ki < seq_valid; ++ki) {
                scores[ki] = std::exp(scores[ki] - mx);
                sum += scores[ki];
            }
            for (int d = 0; d < vk::k_head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_valid; ++ki) {
                    const std::size_t vo =
                        (static_cast<std::size_t>(h) * seq_padded + ki) * vk::k_head_dim_pad + d;
                    acc += (scores[ki] / sum) * static_cast<double>(bf16_to_f32(got_v[vo]));
                }
                const float g = bf16_to_f32(
                    got_out[static_cast<std::size_t>(qi) * vk::k_hidden + h * vk::k_head_dim + d]);
                fa_max_err = std::max(fa_max_err, std::fabs(static_cast<double>(g) - acc));
            }
        }
    }
    const bool ok = q_err < 1.5e-2 && fa_max_err < 1.5e-2;
    std::printf("%s qkv+flash_attn seq=%d (pad=%d): q_err=%.4f fa_err=%.4f\n",
                ok ? "PASS" : "FAIL", seq_valid, seq_padded, q_err, fa_max_err);
    return ok;
}

bool test_w4a8_mlp_parity(const GpuContext& ctx, Rng& rng) {
    const int seq = 64;
    const auto h_init = randn(rng, static_cast<std::size_t>(seq) * vk::k_hidden, 0.8);
    const auto ln_w = randn(rng, vk::k_hidden, 0.3);
    const auto ln_b = randn(rng, vk::k_hidden, 0.1);
    const auto fc_f = randn(rng, static_cast<std::size_t>(vk::k_mlp_dim_pad) * vk::k_hidden, 0.05);
    const auto bfc = randn(rng, vk::k_mlp_dim_pad, 0.05);
    const auto proj_f = randn(rng, static_cast<std::size_t>(vk::k_hidden) * vk::k_mlp_dim_pad, 0.05);
    const auto bproj = randn(rng, vk::k_hidden, 0.05);

    auto quant_int4 = [](const std::vector<float>& mat, int rows, int cols,
                         std::vector<uint8_t>& out_q4, std::vector<float>& out_gs,
                         std::vector<float>& out_rs, std::vector<float>& out_irs) {
        const int gpr = cols / vk::k_int4_group;
        out_q4.resize(static_cast<std::size_t>(rows) * (cols / 2));
        out_gs.resize(static_cast<std::size_t>(rows) * gpr);
        out_rs.resize(rows);
        out_irs.resize(rows);
        auto* sm_out = reinterpret_cast<uint32_t*>(out_gs.data());
        for (int r = 0; r < rows; ++r) {
            float row_amax = 0.0f;
            for (int g = 0; g < gpr; ++g) {
                const float* gx = mat.data() + static_cast<std::size_t>(r) * cols + g * vk::k_int4_group;
                float lo = gx[0], hi = gx[0];
                for (int c = 1; c < vk::k_int4_group; ++c) {
                    lo = std::min(lo, gx[c]);
                    hi = std::max(hi, gx[c]);
                }
                const float sc = hi > lo ? ((hi - lo) / 15.0f) : 0.0f;
                const uint16_t s16 = f32_to_f16(sc);
                const uint16_t m16 = f32_to_f16(lo);
                sm_out[static_cast<std::size_t>(r) * gpr + g] =
                    static_cast<uint32_t>(s16) | (static_cast<uint32_t>(m16) << 16);
                const float sd = f16_to_f32(s16);
                const float md = f16_to_f32(m16);
                const float inv = sd > 0.0f ? (1.0f / sd) : 0.0f;
                row_amax = std::max(row_amax, std::max(std::fabs(md), std::fabs(md + 15.0f * sd)));
                for (int c = 0; c < vk::k_int4_group; c += 2) {
                    const int q0 = static_cast<int>(std::clamp(std::lrintf((gx[c] - md) * inv), 0L, 15L));
                    const int q1 = static_cast<int>(std::clamp(std::lrintf((gx[c + 1] - md) * inv), 0L, 15L));
                    out_q4[static_cast<std::size_t>(r) * (cols / 2) + g * (vk::k_int4_group / 2) +
                           c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
            out_rs[r] = row_amax > 0.0f ? (row_amax / 448.0f) : 1.0f;
            out_irs[r] = row_amax > 0.0f ? (448.0f / row_amax) : 0.0f;
        }
    };

    std::vector<uint16_t> fc_bf16(fc_f.size()), proj_bf16(proj_f.size());
    for (std::size_t i = 0; i < fc_f.size(); ++i) fc_bf16[i] = f32_to_bf16(fc_f[i]);
    for (std::size_t i = 0; i < proj_f.size(); ++i) proj_bf16[i] = f32_to_bf16(proj_f[i]);

    std::vector<uint8_t> fc_q4, proj_q4;
    std::vector<float> fc_gs, fc_rs, fc_irs, proj_gs, proj_rs, proj_irs;
    quant_int4(fc_f, vk::k_mlp_dim_pad, vk::k_hidden, fc_q4, fc_gs, fc_rs, fc_irs);
    quant_int4(proj_f, vk::k_hidden, vk::k_mlp_dim_pad, proj_q4, proj_gs, proj_rs, proj_irs);

    DeviceArray<float> d_h_bf16(h_init), d_h_w4a8(h_init), d_ln_w(ln_w), d_ln_b(ln_b),
        d_bfc(bfc), d_bproj(bproj);
    DeviceArray<uint16_t> d_fc_bf16(fc_bf16), d_proj_bf16(proj_bf16);
    DeviceArray<uint8_t> d_fc_q4(fc_q4), d_proj_q4(proj_q4);
    DeviceArray<float> d_fc_gs(fc_gs), d_fc_rs(fc_rs), d_fc_irs(fc_irs);
    DeviceArray<float> d_proj_gs(proj_gs), d_proj_rs(proj_rs), d_proj_irs(proj_irs);

    DeviceArray<uint8_t> d_ws(std::vector<uint8_t>(std::size_t{8} << 20, 0));
    DeviceArray<uint16_t> d_xb(std::vector<uint16_t>(static_cast<std::size_t>(seq) * vk::k_hidden, 0));
    DeviceArray<uint8_t> d_xfp8(std::vector<uint8_t>(static_cast<std::size_t>(seq) * vk::k_hidden, 0));
    DeviceArray<float> d_xscale(std::vector<float>(seq, 0.0f));
    DeviceArray<uint16_t> d_w_deq(
        std::vector<uint16_t>(static_cast<std::size_t>(vk::k_mlp_dim_pad) * vk::k_hidden, 0));
    DeviceArray<float> d_gemm(
        std::vector<float>(static_cast<std::size_t>(seq) * vk::k_mlp_dim_pad, 0.0f));
    DeviceArray<uint16_t> d_act(
        std::vector<uint16_t>(static_cast<std::size_t>(seq) * vk::k_mlp_dim_pad, 0));

    vk::BlasScratch blas{d_ws.get(), d_ws.bytes(), gpu::PrefillGemmPath::heuristic, ctx.facts.sms,
                         ctx.facts.has_fp8};
    vk::MlpScratch ms{d_xb.get(), d_xfp8.get(), d_xscale.get(), d_w_deq.get(), d_gemm.get(),
                      d_act.get()};

    vk::MlpWeights mw_bf16{d_ln_w.get(), d_ln_b.get(), d_fc_bf16.get(), nullptr, nullptr, nullptr,
                           d_bfc.get(), d_proj_bf16.get(), nullptr, nullptr, nullptr,
                           d_bproj.get()};
    vk::mlp_block(d_h_bf16.get(), seq, gpu::VisionFormat::bf16, mw_bf16, ms, blas,
                  ctx.stream.get());

    vk::MlpWeights mw_w4a8{d_ln_w.get(), d_ln_b.get(), d_fc_q4.get(), d_fc_gs.get(), d_fc_rs.get(),
                           d_fc_irs.get(), d_bfc.get(), d_proj_q4.get(), d_proj_gs.get(),
                           d_proj_rs.get(), d_proj_irs.get(), d_bproj.get()};
    vk::mlp_block(d_h_w4a8.get(), seq, gpu::VisionFormat::int4, mw_w4a8, ms, blas,
                  ctx.stream.get());
    ctx.sync();

    const auto y_bf16 = d_h_bf16.download();
    const auto y_w4a8 = d_h_w4a8.download();
    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    for (std::size_t i = 0; i < y_bf16.size(); ++i) {
        const double a = y_bf16[i];
        const double b = y_w4a8[i];
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    const double cos = dot / (std::sqrt(n1) * std::sqrt(n2));
    vk::BlasScratch blas_nofp8 = blas;
    blas_nofp8.has_fp8 = false;
    DeviceArray<float> d_h_i4bf16(h_init);
    vk::mlp_block(d_h_i4bf16.get(), seq, gpu::VisionFormat::int4, mw_w4a8, ms, blas_nofp8,
                  ctx.stream.get());
    ctx.sync();
    const auto y_i4bf16 = d_h_i4bf16.download();
    double d_fp8 = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < y_w4a8.size(); ++i) {
        d_fp8 += static_cast<double>(y_w4a8[i]) * static_cast<double>(y_i4bf16[i]);
        na += static_cast<double>(y_w4a8[i]) * static_cast<double>(y_w4a8[i]);
        nb += static_cast<double>(y_i4bf16[i]) * static_cast<double>(y_i4bf16[i]);
    }
    const double cos_w4a8_vs_i4bf16 = d_fp8 / (std::sqrt(na) * std::sqrt(nb));
    const bool ok = cos > 0.990 && cos_w4a8_vs_i4bf16 > 0.999;
    std::printf("%s mlp_block bf16 vs w4a8(fp8=%d): cos=%.6f (w4a8_vs_i4bf16=%.6f)\n",
                ok ? "PASS" : "FAIL", ctx.facts.has_fp8 ? 1 : 0, cos, cos_w4a8_vs_i4bf16);
    return ok;
}

bool test_imrope(const GpuContext& ctx, Rng& rng) {
    const int tokens = 8;
    const int q_heads = 16;
    const int kv_heads = 2;
    const int head_dim = 256;
    const int rotary_dim = 64;
    const float theta = 10000000.0f;

    const auto q_f = randn(rng, static_cast<std::size_t>(tokens) * q_heads * head_dim, 1.0);
    const auto k_f = randn(rng, static_cast<std::size_t>(tokens) * kv_heads * head_dim, 1.0);
    std::vector<uint16_t> q_bf16(q_f.size()), k_bf16(k_f.size());
    for (std::size_t i = 0; i < q_f.size(); ++i) q_bf16[i] = f32_to_bf16(q_f[i]);
    for (std::size_t i = 0; i < k_f.size(); ++i) k_bf16[i] = f32_to_bf16(k_f[i]);

    std::vector<int32_t> mrope(tokens * 3);
    for (int t = 0; t < tokens; ++t) {
        mrope[t * 3 + 0] = 5;
        mrope[t * 3 + 1] = 5 + (t / 4);
        mrope[t * 3 + 2] = 5 + (t % 4);
    }

    DeviceArray<uint16_t> d_q(q_bf16), d_k(k_bf16);
    DeviceArray<int32_t> d_mrope(mrope);
    q4k::apply_imrope_neox_bf16(reinterpret_cast<__nv_bfloat16*>(d_q.get()),
                                reinterpret_cast<__nv_bfloat16*>(d_k.get()), d_mrope.get(), tokens,
                                q_heads, kv_heads, head_dim, rotary_dim, theta, ctx.stream.get());
    ctx.sync();
    const auto got_q = d_q.download();
    const auto got_k = d_k.download();

    const int half = rotary_dim / 2;
    double max_err = 0.0;
    auto check_mat = [&](const std::vector<uint16_t>& orig, const std::vector<uint16_t>& got,
                         int heads) {
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < heads; ++h) {
                const std::size_t base = (static_cast<std::size_t>(t) * heads + h) * head_dim;
                for (int p = 0; p < half; ++p) {
                    const int pos = mrope[t * 3 + (p % 3)];
                    const double inv_f = std::pow(static_cast<double>(theta),
                                                  -2.0 * p / static_cast<double>(rotary_dim));
                    const double ang = static_cast<double>(pos) * inv_f;
                    const double cs = std::cos(ang);
                    const double sn = std::sin(ang);
                    const double x0 = bf16_to_f32(orig[base + p]);
                    const double x1 = bf16_to_f32(orig[base + p + half]);
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[base + p]) - (x0 * cs - x1 * sn)));
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[base + p + half]) - (x0 * sn + x1 * cs)));
                }
                for (int d = rotary_dim; d < head_dim; ++d) {
                    if (got[base + d] != orig[base + d]) max_err = 1e9;
                }
            }
        }
    };
    check_mat(q_bf16, got_q, q_heads);
    check_mat(k_bf16, got_k, kv_heads);
    const bool ok = max_err < 1.5e-2;
    std::printf("%s apply_imrope_neox_bf16: max_err=%.4f\n", ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_hc_post_combine_parity(const GpuContext& ctx, Rng& rng) {
    struct CombineCase {
        bool has_shared;
        bool block_is_f32;
        bool with_norm;
        bool emit_q8;
    };
    const std::array<CombineCase, 9> cases{{
        {false, false, false, false},
        {false, false, true, false},
        {false, false, true, true},
        {true, false, false, false},
        {true, false, true, false},
        {true, false, true, true},
        {true, true, false, false},
        {true, true, true, false},
        {true, true, true, true},
    }};

    constexpr int k_hidden = 2048;
    constexpr float k_eps = 1e-6f;
    const std::array<int, 4> token_cases{1, 8, 64, 512};

    auto run_config = [&](int tokens, int hc_count, const CombineCase& cs) -> bool {
        const std::size_t hc_elems = static_cast<std::size_t>(tokens) * hc_count * k_hidden;
        const std::size_t blk_elems = static_cast<std::size_t>(tokens) * k_hidden;
        const std::size_t n_q8_blocks = static_cast<std::size_t>(tokens) * hc_count * (k_hidden / 32);

        const auto hc_init = to_bf16(randn(rng, hc_elems, 0.04));
        const auto blk_f32 = randn(rng, blk_elems, 0.03);
        const auto blk_bf16 = to_bf16(blk_f32);
        const auto sh_out = to_bf16(randn(rng, blk_elems, 0.02));
        const auto sh_gate = to_bf16(randn(rng, static_cast<std::size_t>(tokens), 1.2));
        std::vector<float> inj_w(static_cast<std::size_t>(tokens) * hc_count);
        for (float& v : inj_w) v = static_cast<float>(0.2 + 0.8 * rng.uniform());
        std::vector<float> norm_w(static_cast<std::size_t>(hc_count) * k_hidden);
        for (float& v : norm_w) v = static_cast<float>(0.03 + 0.02 * rng.uniform());

        DeviceArray<uint16_t> d_hc(hc_init);
        DeviceArray<float> d_blk_f32(blk_f32);
        DeviceArray<uint16_t> d_blk_bf16(blk_bf16);
        DeviceArray<uint16_t> d_sh_out(sh_out);
        DeviceArray<uint16_t> d_sh_gate(sh_gate);
        DeviceArray<float> d_inj(inj_w);
        DeviceArray<float> d_nw(norm_w);
        DeviceArray<uint16_t> d_norm(std::vector<uint16_t>(hc_elems, 0xFFFFu));
        DeviceArray<int32_t> d_qs(n_q8_blocks * 8);
        DeviceArray<float> d_ds(n_q8_blocks * 2);

        const bool q8_ret = q4k::hc_post_combine(
            reinterpret_cast<__nv_bfloat16*>(d_hc.get()),
            cs.block_is_f32 ? d_blk_f32.get() : nullptr,
            cs.block_is_f32 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(d_blk_bf16.get()),
            cs.has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()) : nullptr,
            cs.has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sh_gate.get()) : nullptr,
            d_inj.get(), cs.with_norm ? d_nw.get() : nullptr,
            cs.with_norm ? reinterpret_cast<__nv_bfloat16*>(d_norm.get()) : nullptr, tokens,
            k_hidden, hc_count, k_eps, ctx.stream.get(), cs.emit_q8 ? d_qs.get() : nullptr,
            cs.emit_q8 ? d_ds.get() : nullptr);
        ctx.sync();

        const auto hc_got = d_hc.download();
        std::vector<uint16_t> norm_got;
        if (cs.with_norm) norm_got = d_norm.download();

        std::vector<float> hc_ref(hc_elems);
        std::vector<float> norm_ref(cs.with_norm ? hc_elems : std::size_t{0});
        for (int t = 0; t < tokens; ++t) {
            const float sh_g =
                cs.has_shared
                    ? (1.0f / (1.0f + std::exp(-bf16_to_f32(sh_gate[static_cast<std::size_t>(t)]))))
                    : 0.0f;
            for (int c = 0; c < hc_count; ++c) {
                const int tc = t * hc_count + c;
                const float inj = inj_w[static_cast<std::size_t>(tc)];
                double ss = 0.0;
                for (int d = 0; d < k_hidden; ++d) {
                    const std::size_t boff = static_cast<std::size_t>(t) * k_hidden + d;
                    const std::size_t hoff = static_cast<std::size_t>(tc) * k_hidden + d;
                    float blk = cs.block_is_f32 ? blk_f32[boff] : bf16_to_f32(blk_bf16[boff]);
                    if (cs.has_shared) {
                        blk = round_bf16_f32(std::fmaf(sh_g, bf16_to_f32(sh_out[boff]), blk));
                    }
                    const float h_f32 = std::fmaf(inj, blk, bf16_to_f32(hc_init[hoff]));
                    const float h_bf = round_bf16_f32(h_f32);
                    hc_ref[hoff] = h_f32;
                    if (cs.with_norm) {
                        const double v = static_cast<double>(h_bf);
                        ss += v * v;
                    }
                }
                if (cs.with_norm) {
                    const float inv_rms =
                        static_cast<float>(1.0 / std::sqrt(ss / k_hidden + k_eps));
                    for (int d = 0; d < k_hidden; ++d) {
                        const std::size_t hoff = static_cast<std::size_t>(tc) * k_hidden + d;
                        const float nw = norm_w[static_cast<std::size_t>(c) * k_hidden + d];
                        norm_ref[hoff] = round_bf16_f32(hc_ref[hoff]) * inv_rms * nw;
                    }
                }
            }
        }

        double max_hc = 0.0;
        double dot_hc = 0.0;
        double n1_hc = 0.0;
        double n2_hc = 0.0;
        for (std::size_t i = 0; i < hc_elems; ++i) {
            const double ga = static_cast<double>(bf16_to_f32(hc_got[i]));
            const double rb = static_cast<double>(hc_ref[i]);
            max_hc = std::max(max_hc, std::fabs(ga - rb));
            dot_hc += ga * rb;
            n1_hc += ga * ga;
            n2_hc += rb * rb;
        }
        const double cos_hc = dot_hc / (std::sqrt(n1_hc) * std::sqrt(n2_hc));

        double max_norm = 0.0;
        double cos_norm = 1.0;
        if (cs.with_norm) {
            double dot_n = 0.0;
            double n1_n = 0.0;
            double n2_n = 0.0;
            for (std::size_t i = 0; i < hc_elems; ++i) {
                const double ga = static_cast<double>(bf16_to_f32(norm_got[i]));
                const double rb = static_cast<double>(norm_ref[i]);
                max_norm = std::max(max_norm, std::fabs(ga - rb));
                dot_n += ga * rb;
                n1_n += ga * ga;
                n2_n += rb * rb;
            }
            cos_norm = dot_n / (std::sqrt(n1_n) * std::sqrt(n2_n));
        }

        bool q8_ok = (q8_ret == cs.emit_q8);
        double q8_cos = 1.0;
        if (cs.emit_q8) {
            const auto qs = d_qs.download();
            const auto ds = d_ds.download();
            double dot = 0.0;
            double n1 = 0.0;
            double n2 = 0.0;
            for (std::size_t b = 0; b < n_q8_blocks; ++b) {
                const float d = ds[b * 2];
                const float s = ds[b * 2 + 1];
                int32_t qsum = 0;
                for (int w = 0; w < 8; ++w) {
                    const uint32_t word = static_cast<uint32_t>(qs[b * 8 + w]);
                    for (int j = 0; j < 4; ++j) {
                        const int8_t qv = static_cast<int8_t>((word >> (8 * j)) & 0xFFu);
                        qsum += qv;
                        const double deq = static_cast<double>(qv) * static_cast<double>(d);
                        const double ref_v =
                            static_cast<double>(bf16_to_f32(norm_got[b * 32 + w * 4 + j]));
                        if (std::fabs(deq - ref_v) > static_cast<double>(d) + 1e-4) q8_ok = false;
                        dot += deq * ref_v;
                        n1 += deq * deq;
                        n2 += ref_v * ref_v;
                    }
                }
                const double expect_s = static_cast<double>(d) * static_cast<double>(qsum);
                if (std::fabs(static_cast<double>(s) - expect_s) >
                    1e-4 * (1.0 + std::fabs(expect_s))) {
                    q8_ok = false;
                }
            }
            q8_cos = dot / (std::sqrt(n1) * std::sqrt(n2));
            if (!(q8_cos > 0.9999)) q8_ok = false;
        }

        const bool ok = max_hc < 2e-3 && cos_hc > 0.99999 && max_norm < 2e-3 &&
                        cos_norm > 0.99999 && q8_ok;
        std::printf("%s hc_post_combine tok=%d hc=%d sh=%d f32=%d norm=%d q8=%d: hc_err=%.5f "
                    "hc_cos=%.7f norm_err=%.5f norm_cos=%.7f q8_cos=%.6f\n",
                    ok ? "PASS" : "FAIL", tokens, hc_count, cs.has_shared ? 1 : 0,
                    cs.block_is_f32 ? 1 : 0, cs.with_norm ? 1 : 0, cs.emit_q8 ? 1 : 0, max_hc,
                    cos_hc, max_norm, cos_norm, q8_cos);
        return ok;
    };

    bool all_ok = true;
    for (const int tokens : token_cases) {
        for (const CombineCase& cs : cases) {
            all_ok &= run_config(tokens, 4, cs);
        }
    }
    all_ok &= run_config(16, 2, CombineCase{true, false, true, true});
    all_ok &= run_config(64, 2, CombineCase{true, false, true, true});
    return all_ok;
}

bool test_qsa_idx_prep_bf16_batched_mrope_parity(const GpuContext& ctx, Rng& rng) {
    namespace attn = seppia::kernels::attn;
    constexpr int k_b = 2;
    constexpr int k_m = 4;
    constexpr int k_q_heads = 4;
    constexpr int k_kv_heads = 1;
    constexpr int k_hd = attn::k_qsa_head_dim;
    constexpr int k_rot = 64;
    constexpr int k_r = attn::k_qsa_compress_ratio;
    constexpr int k_n_blocks = 512;
    constexpr int k_hist_tokens = k_n_blocks * k_r;
    constexpr int k_top = 64;
    constexpr int k_budget = k_top * k_r;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;
    constexpr int64_t k_pos0 = k_hist_tokens;
    constexpr int64_t k_delta = -350;
    constexpr int k_src_stride = (k_q_heads + k_kv_heads) * k_hd;

    const auto qk_single_f = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_src_stride, 0.7);
    std::vector<float> qk_batch_f(static_cast<std::size_t>(k_b) * k_m * k_src_stride);
    for (int b = 0; b < k_b; ++b) {
        std::copy(qk_single_f.begin(), qk_single_f.end(),
                  qk_batch_f.begin() + static_cast<std::ptrdiff_t>(b) * k_m * k_src_stride);
    }
    const auto q_norm_noise = randn(rng, k_hd, 0.2);
    std::vector<float> q_norm_w(k_hd);
    for (int i = 0; i < k_hd; ++i) q_norm_w[static_cast<std::size_t>(i)] = 1.0f + q_norm_noise[static_cast<std::size_t>(i)];

    DeviceArray<uint16_t> d_qk_single(to_bf16(qk_single_f));
    DeviceArray<uint16_t> d_qk_batch(to_bf16(qk_batch_f));
    DeviceArray<float> d_q_norm(q_norm_w);
    DeviceArray<uint16_t> d_q_single(static_cast<std::size_t>(k_m) * k_q_heads * k_hd);
    DeviceArray<uint16_t> d_k_single(static_cast<std::size_t>(k_m) * k_kv_heads * k_hd);
    DeviceArray<uint16_t> d_q_batch(static_cast<std::size_t>(k_b) * k_m * k_q_heads * k_hd);
    DeviceArray<uint16_t> d_k_batch(static_cast<std::size_t>(k_b) * k_m * k_kv_heads * k_hd);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pos0, k_pos0 + k_delta});

    std::vector<q4k::Qwen4BatchLaneDesc> h_q4_lanes(k_b);
    std::vector<attn::AttnLaneControl> h_attn_lanes(k_b);
    for (int b = 0; b < k_b; ++b) {
        const int64_t rpos = (b == 0) ? (k_pos0 + k_delta) : k_pos0;
        h_q4_lanes[static_cast<std::size_t>(b)] =
            q4k::Qwen4BatchLaneDesc{b, 1, k_pos0, rpos, k_m, -1};
        h_attn_lanes[static_cast<std::size_t>(b)] =
            attn::AttnLaneControl{b, 1, k_pos0, rpos, k_m, k_n_blocks, 1, 0};
    }
    DeviceArray<q4k::Qwen4BatchLaneDesc> d_q4_lanes(h_q4_lanes);
    DeviceArray<attn::AttnLaneControl> d_attn_lanes(h_attn_lanes);

    q4k::qsa_idx_prep_bf16(reinterpret_cast<const __nv_bfloat16*>(d_qk_single.get()), k_src_stride,
                           d_q_norm.get(), reinterpret_cast<__nv_bfloat16*>(d_q_single.get()),
                           reinterpret_cast<__nv_bfloat16*>(d_k_single.get()), k_m, k_q_heads,
                           k_kv_heads, k_hd, k_rot, k_eps, k_theta, 0, d_pos.get(), true, true,
                           ctx.stream.get());
    q4k::qsa_idx_prep_bf16_batched(reinterpret_cast<const __nv_bfloat16*>(d_qk_batch.get()),
                                   k_src_stride, d_q_norm.get(),
                                   reinterpret_cast<__nv_bfloat16*>(d_q_batch.get()),
                                   reinterpret_cast<__nv_bfloat16*>(d_k_batch.get()),
                                   d_q4_lanes.get(), k_b, k_m, k_q_heads, k_kv_heads, k_hd, k_rot,
                                   k_eps, k_theta, true, true, ctx.stream.get());

    const auto k_hist_f = randn_bf16(rng, static_cast<std::size_t>(k_hist_tokens) * k_hd, 0.7);
    DeviceArray<uint16_t> d_k_hist(to_bf16(k_hist_f));
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_r) * k_hd);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(k_n_blocks) * k_hd);
    attn::QsaIndexAppend app{};
    app.k_raw = d_k_hist.get();
    app.k_norm_weight = d_q_norm.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rot;
    app.rope_theta = k_theta;
    app.head_dim = k_hd;
    app.compress_ratio = k_r;
    app.tokens = k_hist_tokens;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool.get();
    attn::qsa_index_append(app, ctx.stream.get());

    std::vector<attn::AttnSlotPointers> h_slots(k_b);
    for (int b = 0; b < k_b; ++b) h_slots[static_cast<std::size_t>(b)].qsa_pool_fp8 = d_k_pool.get();
    DeviceArray<attn::AttnSlotPointers> d_slots(h_slots);

    const std::size_t sws_b = attn::qsa_index_select_scratch_bytes(k_m, k_n_blocks);
    const std::size_t bws_b = attn::qsa_batch_index_select_scratch_bytes(k_b, k_m, k_n_blocks);
    DeviceArray<uint8_t> d_sws(sws_b), d_bws(bws_b);
    DeviceArray<int32_t> d_ssel(static_cast<std::size_t>(k_m) * k_top), d_scnt(k_m);
    DeviceArray<int32_t> d_bsel(static_cast<std::size_t>(k_b) * k_m * k_top), d_bcnt(k_b * k_m);

    attn::QsaIndexSelect ssel{};
    ssel.q_idx = d_q_single.get();
    ssel.k_pool_fp8 = d_k_pool.get();
    ssel.m = k_m;
    ssel.q_heads = k_q_heads;
    ssel.head_dim = k_hd;
    ssel.compress_ratio = k_r;
    ssel.budget_tokens = k_budget;
    ssel.pos_dev = d_pos.get();
    ssel.max_blocks = k_n_blocks;
    ssel.scratch = d_sws.get();
    ssel.scratch_bytes = sws_b;
    ssel.selected_blocks = d_ssel.get();
    ssel.selected_counts = d_scnt.get();
    attn::qsa_index_select(ssel, ctx.stream.get());

    attn::QsaIndexSelectBatched bsel{};
    bsel.q_idx = d_q_batch.get();
    bsel.b_bucket = k_b;
    bsel.m_stride = k_m;
    bsel.q_heads = k_q_heads;
    bsel.head_dim = k_hd;
    bsel.compress_ratio = k_r;
    bsel.budget_tokens = k_budget;
    bsel.max_qsa_blocks = k_n_blocks;
    bsel.lanes_dev = d_attn_lanes.get();
    bsel.slots_dev = d_slots.get();
    bsel.scratch = d_bws.get();
    bsel.scratch_bytes = bws_b;
    bsel.selected_blocks = d_bsel.get();
    bsel.selected_counts = d_bcnt.get();
    attn::qsa_index_select_batched(bsel, ctx.stream.get());
    ctx.sync();

    const auto q_s = d_q_single.download();
    const auto q_b = d_q_batch.download();
    const auto k_s = d_k_single.download();
    const auto k_b_got = d_k_batch.download();
    const auto ssel_got = d_ssel.download();
    const auto scnt_got = d_scnt.download();
    const auto bsel_got = d_bsel.download();
    const auto bcnt_got = d_bcnt.download();

    bool ok = true;
    const std::size_t q_lane = static_cast<std::size_t>(k_m) * k_q_heads * k_hd;
    const std::size_t k_lane = static_cast<std::size_t>(k_m) * k_kv_heads * k_hd;
    for (int b = 0; b < k_b; ++b) {
        for (std::size_t i = 0; i < q_lane; ++i) ok &= (q_b[static_cast<std::size_t>(b) * q_lane + i] == q_s[i]);
        for (std::size_t i = 0; i < k_lane; ++i) ok &= (k_b_got[static_cast<std::size_t>(b) * k_lane + i] == k_s[i]);
        for (int mi = 0; mi < k_m; ++mi) {
            ok &= (bcnt_got[static_cast<std::size_t>(b * k_m + mi)] == scnt_got[static_cast<std::size_t>(mi)]);
            for (int i = 0; i < k_top; ++i) {
                ok &= (bsel_got[static_cast<std::size_t>(b * k_m + mi) * k_top + i] ==
                       ssel_got[static_cast<std::size_t>(mi) * k_top + i]);
            }
        }
    }
    std::printf("%s qsa_idx_prep_bf16_batched M-RoPE parity (pos0=%lld delta=%lld)\n",
                ok ? "PASS" : "FAIL", static_cast<long long>(k_pos0), static_cast<long long>(k_delta));
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qwen4_vision", [] {
        GpuContext ctx;
        Rng rng(20261204ULL);
        bool ok = true;
        ok &= test_patchify(ctx, rng, 64, 96);
        ok &= test_patchify(ctx, rng, 50, 70);
        ok &= test_embed_assemble(ctx, rng, 2, 3);
        ok &= test_layernorm(ctx, rng);
        ok &= test_dequant_int4(ctx, rng);
        ok &= test_qkv_and_attention(ctx, rng, 4, 4);
        ok &= test_qkv_and_attention(ctx, rng, 3, 7);
        ok &= test_w4a8_mlp_parity(ctx, rng);
        ok &= test_imrope(ctx, rng);
        ok &= test_hc_post_combine_parity(ctx, rng);
        ok &= test_qsa_idx_prep_bf16_batched_mrope_parity(ctx, rng);
        if (const char* mmproj = std::getenv("SEPPIA_QWEN4_MMPROJ"); mmproj && *mmproj) {
            using seppia::models::qwen4::VisionEncoder;
            const int h = 768;
            const int w = 768;
            std::vector<uint8_t> rgb(static_cast<std::size_t>(h) * w * 3);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3;
                    rgb[off + 0] = static_cast<uint8_t>((x * 255) / w);
                    rgb[off + 1] = static_cast<uint8_t>((y * 255) / h);
                    rgb[off + 2] = static_cast<uint8_t>(((x ^ y) & 255));
                }
            }
            const int n_tiles = (h / vk::k_tile) * (w / vk::k_tile);
            const std::size_t elems = static_cast<std::size_t>(n_tiles) * vk::k_llm_hidden;
            gpu::Paths paths{};
            std::vector<uint16_t> ref_bf16(elems);
            auto run_fmt = [&](gpu::VisionFormat fmt, const char* label, bool is_ref) {
                std::size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
                CUDA_CHECK(cudaMemGetInfo(&free0, &tot0));
                VisionEncoder enc(mmproj, ctx.facts, paths, fmt, ctx.stream.get());
                CUDA_CHECK(cudaMemGetInfo(&free1, &tot1));
                const double idle_mib =
                    free0 > free1 ? static_cast<double>(free0 - free1) / (1024.0 * 1024.0) : 0.0;
                auto buf0 = enc.encode(rgb.data(), h, w);
                const double cold_ms = enc.last_encode_ms();
                buf0 = cuda::DeviceBuffer{};
                auto buf = enc.encode(rgb.data(), h, w);
                const double warm_ms = enc.last_encode_ms();
                std::vector<uint16_t> out(elems);
                CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost));
                buf = cuda::DeviceBuffer{};
                std::size_t free2 = 0, tot2 = 0;
                CUDA_CHECK(cudaMemGetInfo(&free2, &tot2));
                const double after_mib =
                    free0 > free2 ? static_cast<double>(free0 - free2) / (1024.0 * 1024.0) : 0.0;
                double cos = 1.0;
                if (is_ref) {
                    ref_bf16 = out;
                } else {
                    cos = cosine_bf16(ref_bf16, out);
                }
                std::printf("  [mmproj %s] host=%.1f MiB idle_vram=%.1f MiB after_vram=%.1f MiB "
                            "cold=%.2f ms warm=%.2f ms cos_vs_bf16=%.6f\n",
                            label, static_cast<double>(enc.host_bytes()) / (1024.0 * 1024.0),
                            idle_mib, after_mib, cold_ms, warm_ms, cos);
                return is_ref ? true : (cos > 0.96);
            };
            ok &= run_fmt(gpu::VisionFormat::bf16, "bf16", true);
            ok &= run_fmt(gpu::VisionFormat::int8, "int8", false);
            ok &= run_fmt(gpu::VisionFormat::fp8, "fp8", false);
            ok &= run_fmt(gpu::VisionFormat::int4, "w4a8/int4", false);
            {
                gpu::Facts no_fp8 = ctx.facts;
                no_fp8.has_fp8 = false;
                VisionEncoder enc(mmproj, no_fp8, paths, gpu::VisionFormat::int4, ctx.stream.get());
                auto buf = enc.encode(rgb.data(), h, w);
                const double ms = enc.last_encode_ms();
                std::vector<uint16_t> out(elems);
                CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                std::printf("  [mmproj int4->bf16] warm=%.2f ms cos_vs_bf16=%.6f\n", ms,
                            cosine_bf16(ref_bf16, out));
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
