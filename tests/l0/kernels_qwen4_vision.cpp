#include "l0_common.h"

#include "core/cuda/arena.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "models/qwen4/kernels/vision/vision.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/vision.h"
#include "nn/ctx.h"
#include "nn/moe.h"
#include <cstdlib>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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

double rel_l2_f64(const std::vector<double>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

double rel_l2_bf16(const std::vector<uint16_t>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(bf16_to_f32(got[i])) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

void build_split_q8_0(Rng& rng, std::size_t rows, int cols, double scale,
                      std::vector<int8_t>& qs, std::vector<uint16_t>& ds,
                      std::vector<double>* dequant_f64 = nullptr) {
    const std::size_t bpr = static_cast<std::size_t>(cols / 32);
    qs.resize(rows * static_cast<std::size_t>(cols));
    ds.resize(rows * bpr);
    if (dequant_f64 != nullptr) dequant_f64->resize(rows * static_cast<std::size_t>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < bpr; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = static_cast<float>(scale * rng.normal());
                amax = std::max(amax, std::fabs(vals[j]));
            }
            const __half dh = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 0.0f);
            const float d_q = __half2float(dh);
            const float inv = d_q > 0.0f ? (1.0f / d_q) : 0.0f;
            ds[r * bpr + b] = static_cast<uint16_t>(__half_as_ushort(dh));
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::lrint(vals[j] * inv)), -127, 127);
                const std::size_t idx =
                    r * static_cast<std::size_t>(cols) + b * 32 + static_cast<std::size_t>(j);
                qs[idx] = static_cast<int8_t>(q);
                if (dequant_f64 != nullptr) {
                    (*dequant_f64)[idx] = static_cast<double>(q) * static_cast<double>(d_q);
                }
            }
        }
    }
}

bool test_hc_read_prefill_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hidden * k_hc;
    constexpr float k_eps = 1e-6f;
    bool ok = true;

    ok &= q4k::supports_hc_read_prefill(k_hidden, k_hc);
    ok &= !q4k::supports_hc_read_prefill(1024, k_hc);

    std::vector<float> norm_w(k_hc_dim);
    for (float& v : norm_w) v = static_cast<float>(0.5 + 0.5 * rng.uniform());
    DeviceArray<float> d_norm_w(norm_w);

    const auto cvec = randn(rng, k_hidden, 0.02);
    DeviceArray<float> d_cvec(cvec);

    const auto inj_bf16 = to_bf16(randn(rng, static_cast<std::size_t>(k_hc) * k_hc_dim, 0.04));
    DeviceArray<uint16_t> d_inj_bf16(inj_bf16);
    DeviceArray<uint8_t> d_inj_i8(static_cast<std::size_t>(k_hc) * k_hc_dim);
    DeviceArray<float> d_inj_i8_s(k_hc);
    kernels::dense::quantize_int8_rows(d_inj_bf16.get(), k_hc, k_hc_dim, d_inj_i8.get(),
                                       d_inj_i8_s.get(), ctx.stream.get());
    DeviceArray<uint16_t> d_inj_i8_deq(static_cast<std::size_t>(k_hc) * k_hc_dim);
    const weights::Dense w_inj_bf16{d_inj_bf16.get(), nullptr, nullptr, nullptr,
                                    k_hc, k_hc_dim, 0, weights::DenseFormat::bf16};
    const weights::Dense w_inj_i8{d_inj_i8.get(), d_inj_i8_s.get(), nullptr, nullptr,
                                  k_hc, k_hc_dim, 0, weights::DenseFormat::int8};
    kernels::dense::dequant_rows(w_inj_i8, d_inj_i8_deq.get(), ctx.stream.get());

    std::vector<int8_t> inj_q8_qs;
    std::vector<uint16_t> inj_q8_ds;
    std::vector<double> inj_q8_f64;
    build_split_q8_0(rng, k_hc, k_hc_dim, 0.04, inj_q8_qs, inj_q8_ds, &inj_q8_f64);
    DeviceArray<int8_t> d_inj_q8_qs(inj_q8_qs);
    DeviceArray<uint16_t> d_inj_q8_ds(inj_q8_ds);
    const weights::Dense w_inj_q8{d_inj_q8_qs.get(), d_inj_q8_ds.get(), nullptr, nullptr,
                                  k_hc, k_hc_dim, 0, weights::DenseFormat::q8_0};

    DeviceArray<uint8_t> d_inj_fp8(static_cast<std::size_t>(k_hc) * k_hc_dim);
    DeviceArray<float> d_inj_fp8_s(k_hc);
    kernels::dense::quantize_fp8_rows(d_inj_bf16.get(), k_hc, k_hc_dim, d_inj_fp8.get(),
                                      d_inj_fp8_s.get(), ctx.stream.get());
    const weights::Dense w_inj_fp8{d_inj_fp8.get(), d_inj_fp8_s.get(), nullptr, nullptr,
                                   k_hc, k_hc_dim, 0, weights::DenseFormat::fp8};
    DeviceArray<uint16_t> d_inj_fp8_deq(static_cast<std::size_t>(k_hc) * k_hc_dim);
    kernels::dense::dequant_rows(w_inj_fp8, d_inj_fp8_deq.get(), ctx.stream.get());
    ctx.sync();

    ok &= q4k::supports_hc_read_inject(w_inj_bf16, k_hc, k_hidden);
    ok &= q4k::supports_hc_read_inject(w_inj_i8, k_hc, k_hidden);
    ok &= q4k::supports_hc_read_inject(w_inj_q8, k_hc, k_hidden);
    ok &= q4k::supports_hc_read_inject(w_inj_fp8, k_hc, k_hidden);

    const auto inj_i8_deq_h = d_inj_i8_deq.download();
    const auto inj_fp8_deq_h = d_inj_fp8_deq.download();

    auto run_mode = [&](int tokens, int mode_id, const weights::Dense& w_inj,
                        const std::vector<double>* inj_ref_w, const char* label) -> bool {
        const std::size_t hc_elems = static_cast<std::size_t>(tokens) * k_hc_dim;
        const std::size_t blk_elems = static_cast<std::size_t>(tokens) * k_hidden;
        constexpr int k_top_k = 8;

        const auto hc_init = to_bf16(randn(rng, hc_elems, 0.2));
        const auto blk = to_bf16(randn(rng, blk_elems, 0.15));
        const auto moe_down =
            to_bf16(randn(rng, static_cast<std::size_t>(tokens) * k_top_k * k_hidden, 0.12));
        std::vector<float> moe_wts(static_cast<std::size_t>(tokens) * k_top_k);
        for (int t = 0; t < tokens; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < k_top_k; ++k) {
                const float w = (k == 3 && (t & 1)) ? 0.0f : static_cast<float>(0.05 + rng.uniform());
                moe_wts[static_cast<std::size_t>(t) * k_top_k + k] = w;
                sum += w;
            }
            for (int k = 0; k < k_top_k; ++k) {
                moe_wts[static_cast<std::size_t>(t) * k_top_k + k] /= sum;
            }
        }
        const auto sh_out = to_bf16(randn(rng, blk_elems, 0.1));
        const auto sh_gate = to_bf16(randn(rng, tokens, 1.0));
        std::vector<float> inj_in(static_cast<std::size_t>(tokens) * k_hc);
        for (float& v : inj_in) v = static_cast<float>(0.2 + 0.8 * rng.uniform());

        DeviceArray<uint16_t> d_hc(hc_init);
        DeviceArray<uint16_t> d_blk(blk);
        DeviceArray<uint16_t> d_down(moe_down);
        DeviceArray<float> d_wts(moe_wts);
        DeviceArray<uint16_t> d_sh_out(sh_out);
        DeviceArray<uint16_t> d_sh_gate(sh_gate);
        DeviceArray<float> d_inj_in(inj_in);
        DeviceArray<float> d_rs(static_cast<std::size_t>(tokens) * k_hc);
        DeviceArray<uint16_t> d_xn(hc_elems);
        DeviceArray<int8_t> d_xq(hc_elems);
        DeviceArray<float> d_xs(tokens);
        DeviceArray<float> d_next_inj(static_cast<std::size_t>(tokens) * k_hc);

        const bool is_read_only = (mode_id == 0);
        const bool is_block = (mode_id == 1);
        const bool is_moe = (mode_id == 2);
        const bool use_cvec = is_moe;
        const bool use_shared = is_moe;
        const bool want_quant = (mode_id != 1);

        q4k::HcReadPrefillArgs args{};
        if (is_read_only) {
            args.hc_state_ro = reinterpret_cast<const __nv_bfloat16*>(d_hc.get());
        } else {
            args.hc_state = reinterpret_cast<__nv_bfloat16*>(d_hc.get());
            args.inject_in = d_inj_in.get();
        }
        args.tokens = tokens;
        args.hidden = k_hidden;
        args.hc_count = k_hc;
        args.eps = k_eps;
        if (is_block) args.block_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_blk.get());
        if (is_moe) {
            args.moe_down_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_down.get());
            args.moe_wts = d_wts.get();
            args.moe_top_k = k_top_k;
        }
        if (use_shared) {
            args.shared_out = reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get());
            args.shared_gate_logit = reinterpret_cast<const __nv_bfloat16*>(d_sh_gate.get());
        }
        if (use_cvec) args.cvec_dir = d_cvec.get();
        args.next_norm_w = d_norm_w.get();
        args.next_inject = w_inj;
        args.rs_out = d_rs.get();
        args.xn_bf16_out = reinterpret_cast<__nv_bfloat16*>(d_xn.get());
        if (want_quant) {
            args.quant_mode = q4k::HcPrefillQuant::int8;
            args.xq_out = d_xq.get();
            args.xs_out = d_xs.get();
        }
        if (w_inj.data != nullptr) args.next_inject_out = d_next_inj.get();

        q4k::hc_read_prefill(args, ctx.stream.get());
        ctx.sync();

        const auto got_hc = d_hc.download();
        const auto got_rs = d_rs.download();
        const auto got_xn = d_xn.download();
        const auto got_xq = d_xq.download();
        const auto got_xs = d_xs.download();
        const auto got_inj = d_next_inj.download();

        std::vector<double> ref_hc(hc_elems);
        std::vector<double> ref_rs(static_cast<std::size_t>(tokens) * k_hc);
        std::vector<double> ref_xn(hc_elems);
        std::vector<double> ref_inj(static_cast<std::size_t>(tokens) * k_hc, 0.0);

        for (int t = 0; t < tokens; ++t) {
            std::vector<double> blk_row(k_hidden, 0.0);
            if (is_block) {
                for (int d = 0; d < k_hidden; ++d) {
                    blk_row[d] = bf16_to_f32(blk[static_cast<std::size_t>(t) * k_hidden + d]);
                }
            } else if (is_moe) {
                const float gsh =
                    1.0f / (1.0f + std::exp(-bf16_to_f32(sh_gate[static_cast<std::size_t>(t)])));
                for (int d = 0; d < k_hidden; ++d) {
                    float acc = 0.0f;
                    for (int k = 0; k < k_top_k; ++k) {
                        const float wk = moe_wts[static_cast<std::size_t>(t) * k_top_k + k];
                        if (wk != 0.0f) {
                            const float dv = bf16_to_f32(
                                moe_down[(static_cast<std::size_t>(t) * k_top_k + k) * k_hidden + d]);
                            acc += dv * wk;
                        }
                    }
                    acc = round_bf16_f32(acc);
                    const float sv = bf16_to_f32(sh_out[static_cast<std::size_t>(t) * k_hidden + d]);
                    blk_row[d] = round_bf16_f32(std::fmaf(gsh, sv, acc));
                }
            }

            for (int c = 0; c < k_hc; ++c) {
                const std::size_t row = static_cast<std::size_t>(t) * k_hc + c;
                const double inj = is_read_only ? 0.0 : static_cast<double>(inj_in[row]);
                double ss = 0.0;
                for (int d = 0; d < k_hidden; ++d) {
                    const std::size_t off = row * k_hidden + d;
                    double h = static_cast<double>(bf16_to_f32(hc_init[off]));
                    if (!is_read_only) {
                        h = h + inj * blk_row[d] + (use_cvec ? static_cast<double>(cvec[d]) : 0.0);
                        h = static_cast<double>(round_bf16_f32(static_cast<float>(h)));
                    }
                    ref_hc[off] = h;
                    ss += h * h;
                }
                const double rs = 1.0 / std::sqrt(ss / static_cast<double>(k_hidden) + k_eps);
                ref_rs[row] = rs;
                for (int d = 0; d < k_hidden; ++d) {
                    const std::size_t off = row * k_hidden + d;
                    const std::size_t col_off = static_cast<std::size_t>(c) * k_hidden + d;
                    ref_xn[off] = ref_hc[off] * rs * static_cast<double>(norm_w[col_off]);
                }
            }
            if (inj_ref_w != nullptr) {
                for (int j = 0; j < k_hc; ++j) {
                    double dot = 0.0;
                    for (int col = 0; col < k_hc_dim; ++col) {
                        dot += ref_xn[static_cast<std::size_t>(t) * k_hc_dim + col] *
                               (*inj_ref_w)[static_cast<std::size_t>(j) * k_hc_dim + col];
                    }
                    ref_inj[static_cast<std::size_t>(t) * k_hc + j] =
                        2.0 / (1.0 + std::exp(-(dot * 0.25)));
                }
            }
        }

        const double err_hc = rel_l2_bf16(got_hc, ref_hc);
        const double err_rs = rel_l2_f32(got_rs, ref_rs);
        const double err_xn = rel_l2_bf16(got_xn, ref_xn);
        double err_xq = 0.0;
        if (want_quant) {
            std::vector<double> deq_xq(hc_elems);
            for (int t = 0; t < tokens; ++t) {
                const double sc = static_cast<double>(got_xs[static_cast<std::size_t>(t)]);
                for (int col = 0; col < k_hc_dim; ++col) {
                    const std::size_t idx = static_cast<std::size_t>(t) * k_hc_dim + col;
                    deq_xq[idx] = static_cast<double>(got_xq[idx]) * sc;
                }
            }
            err_xq = rel_l2_f64(deq_xq, ref_xn);
        }
        const double err_inj = (inj_ref_w != nullptr) ? rel_l2_f32(got_inj, ref_inj) : 0.0;
        const bool pass = err_hc < 1e-3 && err_rs < 1e-5 && err_xn < 3e-3 &&
                          (!want_quant || err_xq < 3e-2) && err_inj < 1e-3;
        std::printf("%s hc_read_prefill %s M=%d: hc=%.2e rs=%.2e xn=%.2e xq=%.2e inj=%.2e\n",
                    pass ? "PASS" : "FAIL", label, tokens, err_hc, err_rs, err_xn, err_xq, err_inj);
        return pass;
    };

    std::vector<double> inj_bf_f64(inj_bf16.size());
    std::vector<double> inj_i8_f64(inj_i8_deq_h.size());
    std::vector<double> inj_fp8_f64(inj_fp8_deq_h.size());
    for (std::size_t i = 0; i < inj_bf16.size(); ++i) {
        inj_bf_f64[i] = bf16_to_f32(inj_bf16[i]);
        inj_i8_f64[i] = bf16_to_f32(inj_i8_deq_h[i]);
        inj_fp8_f64[i] = bf16_to_f32(inj_fp8_deq_h[i]);
    }

    for (const int m : {1, 64, 129}) {
        ok &= run_mode(m, 0, w_inj_bf16, &inj_bf_f64, "read_only+bf16_inj+i8q");
        ok &= run_mode(m, 1, w_inj_i8, &inj_i8_f64, "write_block+i8_inj");
        ok &= run_mode(m, 2, w_inj_q8, &inj_q8_f64, "write_moe_combine+q8_0_inj+i8q");
    }
    ok &= run_mode(64, 0, w_inj_fp8, &inj_fp8_f64, "read_only+fp8_inj+i8q");
    ok &= run_mode(4096, 2, w_inj_q8, &inj_q8_f64, "write_moe_combine+q8_0_inj+M4096");
    return ok;
}

bool test_hc_silu_div_quant_and_up_pre_mix_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hidden * k_hc;
    constexpr int k_lo = 256;
    constexpr int k_num_taps = 5;
    constexpr int k_tap_slot = 2;
    bool ok = true;

    const auto w_up_bf = to_bf16(randn(rng, static_cast<std::size_t>(k_hc_dim) * k_lo, 0.15));
    DeviceArray<uint16_t> d_w_up_bf(w_up_bf);
    const weights::Dense w_bf{d_w_up_bf.get(), nullptr, nullptr, nullptr,
                              k_hc_dim, k_lo, 0, weights::DenseFormat::bf16};

    DeviceArray<uint8_t> d_w_up_i8sm(static_cast<std::size_t>(k_hc_dim) * k_lo);
    DeviceArray<float> d_w_up_i8sm_s(k_hc_dim);
    kernels::dense::quantize_int8_rows(d_w_up_bf.get(), k_hc_dim, k_lo, d_w_up_i8sm.get(),
                                       d_w_up_i8sm_s.get(), ctx.stream.get());
    const weights::Dense w_i8sm{d_w_up_i8sm.get(), d_w_up_i8sm_s.get(), nullptr, nullptr,
                                k_hc_dim, k_lo, 0, weights::DenseFormat::int8};
    DeviceArray<uint16_t> d_w_up_i8sm_deq(static_cast<std::size_t>(k_hc_dim) * k_lo);
    kernels::dense::dequant_rows(w_i8sm, d_w_up_i8sm_deq.get(), ctx.stream.get());

    std::vector<int8_t> up_q8_qs;
    std::vector<uint16_t> up_q8_ds;
    build_split_q8_0(rng, k_hc_dim, k_lo, 0.15, up_q8_qs, up_q8_ds);
    DeviceArray<int8_t> d_up_q8_qs(up_q8_qs);
    DeviceArray<uint16_t> d_up_q8_ds(up_q8_ds);
    const weights::Dense w_q8_src{d_up_q8_qs.get(), d_up_q8_ds.get(), nullptr, nullptr,
                                  k_hc_dim, k_lo, 0, weights::DenseFormat::q8_0};
    DeviceArray<int8_t> d_w_up_i8plain(static_cast<std::size_t>(k_hc_dim) * k_lo);
    DeviceArray<float> d_w_up_i8plain_s(k_hc_dim);
    kernels::dense::dequant_int8_rows(w_q8_src, d_w_up_i8plain.get(), d_w_up_i8plain_s.get(),
                                      k_hc_dim, ctx.stream.get());
    const weights::Dense w_i8plain{d_w_up_i8plain.get(), d_w_up_i8plain_s.get(), nullptr, nullptr,
                                   k_hc_dim, k_lo, 0, weights::DenseFormat::int8};
    ctx.sync();

    ok &= q4k::supports_hc_up_pre_mix_prefill(w_bf, k_hidden, k_hc, k_lo, ctx.facts);
    ok &= q4k::supports_hc_up_pre_mix_prefill(w_i8sm, k_hidden, k_hc, k_lo, ctx.facts);

    const auto w_i8sm_deq_h = d_w_up_i8sm_deq.download();
    const auto w_i8plain_q_h = d_w_up_i8plain.download();
    const auto w_i8plain_s_h = d_w_up_i8plain_s.download();

    std::vector<double> w_bf_f64(static_cast<std::size_t>(k_hc_dim) * k_lo);
    std::vector<double> w_i8sm_f64(static_cast<std::size_t>(k_hc_dim) * k_lo);
    std::vector<double> w_i8plain_f64(static_cast<std::size_t>(k_hc_dim) * k_lo);
    for (int r = 0; r < k_hc_dim; ++r) {
        const double sc_p = static_cast<double>(w_i8plain_s_h[static_cast<std::size_t>(r)]);
        for (int c = 0; c < k_lo; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_lo + c;
            w_bf_f64[idx] = bf16_to_f32(w_up_bf[idx]);
            w_i8sm_f64[idx] = bf16_to_f32(w_i8sm_deq_h[idx]);
            w_i8plain_f64[idx] = static_cast<double>(w_i8plain_q_h[idx]) * sc_p;
        }
    }

    std::vector<float> norm_w(k_hc_dim);
    for (float& v : norm_w) v = static_cast<float>(0.4 + 0.6 * rng.uniform());
    DeviceArray<float> d_norm_w(norm_w);

    for (const int tokens : {1, 64, 129, 4096}) {
        const int raw_stride = k_lo + k_hc;
        const auto raw_lo = to_bf16(randn(rng, static_cast<std::size_t>(tokens) * raw_stride, 1.5));
        const auto hc_state = to_bf16(randn(rng, static_cast<std::size_t>(tokens) * k_hc_dim, 0.3));
        std::vector<float> rs(static_cast<std::size_t>(tokens) * k_hc);
        for (float& v : rs) v = static_cast<float>(0.5 + 1.5 * rng.uniform());

        DeviceArray<uint16_t> d_raw_lo(raw_lo);
        DeviceArray<uint16_t> d_hc(hc_state);
        DeviceArray<float> d_rs(rs);
        DeviceArray<int8_t> d_lq(static_cast<std::size_t>(tokens) * k_lo);
        DeviceArray<float> d_ls(tokens);
        DeviceArray<float> d_inj(static_cast<std::size_t>(tokens) * k_hc);
        DeviceArray<uint16_t> d_lo_bf(static_cast<std::size_t>(tokens) * k_lo);
        DeviceArray<uint16_t> d_mixed_bf(static_cast<std::size_t>(tokens) * k_hidden);
        DeviceArray<uint16_t> d_mixed_i8sm(static_cast<std::size_t>(tokens) * k_hidden);
        DeviceArray<uint16_t> d_mixed_i8plain(static_cast<std::size_t>(tokens) * k_hidden);
        DeviceArray<uint16_t> d_taps(static_cast<std::size_t>(tokens) * k_num_taps * k_hidden);

        q4k::hc_silu_div_quant(reinterpret_cast<const __nv_bfloat16*>(d_raw_lo.get()), raw_stride,
                               d_lq.get(), d_ls.get(), d_inj.get(), tokens, k_lo, k_hc, true, false,
                               ctx.stream.get());
        q4k::hc_silu_div_and_inject(reinterpret_cast<const __nv_bfloat16*>(d_raw_lo.get()), nullptr,
                                    reinterpret_cast<__nv_bfloat16*>(d_lo_bf.get()), nullptr,
                                    tokens, k_lo, k_hc, true, ctx.stream.get());
        q4k::hc_up_pre_mix_prefill(
            d_lo_bf.get(), nullptr, w_bf, reinterpret_cast<const __nv_bfloat16*>(d_hc.get()),
            d_rs.get(), d_norm_w.get(), reinterpret_cast<__nv_bfloat16*>(d_mixed_bf.get()), tokens,
            k_hidden, k_hc, k_lo, ctx.stream.get(), d_taps.get(), k_num_taps, k_tap_slot);
        q4k::hc_up_pre_mix_prefill(
            d_lq.get(), d_ls.get(), w_i8sm, reinterpret_cast<const __nv_bfloat16*>(d_hc.get()),
            d_rs.get(), d_norm_w.get(), reinterpret_cast<__nv_bfloat16*>(d_mixed_i8sm.get()),
            tokens, k_hidden, k_hc, k_lo, ctx.stream.get(), nullptr, 0, -1, true);
        q4k::hc_up_pre_mix_prefill(
            d_lq.get(), d_ls.get(), w_i8plain, reinterpret_cast<const __nv_bfloat16*>(d_hc.get()),
            d_rs.get(), d_norm_w.get(), reinterpret_cast<__nv_bfloat16*>(d_mixed_i8plain.get()),
            tokens, k_hidden, k_hc, k_lo, ctx.stream.get(), nullptr, 0, -1, false);
        ctx.sync();

        const auto got_inj = d_inj.download();
        const auto got_lq = d_lq.download();
        const auto got_ls = d_ls.download();
        const auto got_lo_bf = d_lo_bf.download();
        const auto got_m_bf = d_mixed_bf.download();
        const auto got_m_i8sm = d_mixed_i8sm.download();
        const auto got_m_i8plain = d_mixed_i8plain.download();
        const auto got_taps = d_taps.download();

        std::vector<double> ref_inj(static_cast<std::size_t>(tokens) * k_hc);
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < k_hc; ++c) {
                const double r =
                    bf16_to_f32(raw_lo[static_cast<std::size_t>(t) * raw_stride + k_lo + c]) * 0.25;
                ref_inj[static_cast<std::size_t>(t) * k_hc + c] = 2.0 / (1.0 + std::exp(-r));
            }
        }
        const double err_inj = rel_l2_f32(got_inj, ref_inj);

        const int check_tokens = std::min(tokens, 16);
        auto check_up = [&](const std::vector<uint16_t>& got_m, const std::vector<double>& w_f64,
                            bool use_lq) -> double {
            double num = 0.0;
            double den = 0.0;
            for (int ti = 0; ti < check_tokens; ++ti) {
                const int t = (ti < 8) ? ti : (tokens - (check_tokens - ti));
                std::vector<double> a_row(k_lo);
                if (use_lq) {
                    const double sa = static_cast<double>(got_ls[static_cast<std::size_t>(t)]);
                    for (int k = 0; k < k_lo; ++k) {
                        a_row[k] = static_cast<double>(got_lq[static_cast<std::size_t>(t) * k_lo + k]) * sa;
                    }
                } else {
                    for (int k = 0; k < k_lo; ++k) {
                        a_row[k] = bf16_to_f32(got_lo_bf[static_cast<std::size_t>(t) * k_lo + k]);
                    }
                }
                for (int d = 0; d < k_hidden; ++d) {
                    double mix = 0.0;
                    for (int c = 0; c < k_hc; ++c) {
                        const std::size_t wr = static_cast<std::size_t>(c) * k_hidden + d;
                        double g = 0.0;
                        for (int k = 0; k < k_lo; ++k) g += a_row[k] * w_f64[wr * k_lo + k];
                        const double xj =
                            bf16_to_f32(hc_state[static_cast<std::size_t>(t) * k_hc_dim + wr]) *
                            static_cast<double>(rs[static_cast<std::size_t>(t) * k_hc + c]) *
                            static_cast<double>(norm_w[wr]);
                        mix += xj * (1.0 / (1.0 + std::exp(-g)));
                    }
                    const double ref = mix * 0.25;
                    const double got =
                        bf16_to_f32(got_m[static_cast<std::size_t>(t) * k_hidden + d]);
                    const double diff = got - ref;
                    num += diff * diff;
                    den += ref * ref;
                }
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };

        const double err_bf = check_up(got_m_bf, w_bf_f64, false);
        const double err_i8sm = check_up(got_m_i8sm, w_i8sm_f64, true);
        const double err_i8plain = check_up(got_m_i8plain, w_i8plain_f64, true);

        bool tap_exact = true;
        for (int t = 0; t < tokens && tap_exact; ++t) {
            const std::size_t m_off = static_cast<std::size_t>(t) * k_hidden;
            const std::size_t tap_off =
                (static_cast<std::size_t>(t) * k_num_taps + k_tap_slot) * k_hidden;
            for (int d = 0; d < k_hidden; ++d) {
                if (got_taps[tap_off + d] != got_m_bf[m_off + d]) {
                    tap_exact = false;
                    break;
                }
            }
        }

        const bool pass = err_inj < 1e-5 && err_bf < 3e-3 && err_i8sm < 3e-3 &&
                          err_i8plain < 3e-3 && tap_exact;
        std::printf("%s hc_up_pre_mix_prefill M=%d: inj=%.2e bf16=%.2e i8sm=%.2e i8plain=%.2e "
                    "taps=%s\n",
                    pass ? "PASS" : "FAIL", tokens, err_inj, err_bf, err_i8sm, err_i8plain,
                    tap_exact ? "EXACT" : "MISMATCH");
        ok &= pass;
    }
    return ok;
}

bool test_fused_moe_q8_hc_read_prefill_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 2048;
    constexpr int k_inter = 512;
    constexpr int k_experts = 16;
    constexpr int k_top_k = 8;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hidden * k_hc;
    constexpr int k_tokens = 64;
    constexpr float k_eps = 1e-6f;

    const kernels::moe::Shape shape{
        .hidden = k_hidden,
        .inter = k_inter,
        .experts = k_experts,
        .top_k = k_top_k,
        .softcap_act = false,
    };

    std::vector<int8_t> w13_qs, w2_qs;
    std::vector<uint16_t> w13_ds, w2_ds;
    build_split_q8_0(rng, static_cast<std::size_t>(k_experts) * (2 * k_inter), k_hidden, 0.04,
                     w13_qs, w13_ds);
    build_split_q8_0(rng, static_cast<std::size_t>(k_experts) * k_hidden, k_inter, 0.04, w2_qs,
                     w2_ds);

    const auto x = to_bf16(randn(rng, static_cast<std::size_t>(k_tokens) * k_hidden, 0.25));
    const auto logits = randn(rng, static_cast<std::size_t>(k_tokens) * k_experts, 1.0);
    const auto hc_init = to_bf16(randn(rng, static_cast<std::size_t>(k_tokens) * k_hc_dim, 0.2));
    const auto sh_out = to_bf16(randn(rng, static_cast<std::size_t>(k_tokens) * k_hidden, 0.1));
    const auto sh_gate = to_bf16(randn(rng, k_tokens, 1.0));
    std::vector<float> inj(static_cast<std::size_t>(k_tokens) * k_hc);
    for (float& v : inj) v = static_cast<float>(0.2 + 0.8 * rng.uniform());
    std::vector<float> norm_w(k_hc_dim);
    for (float& v : norm_w) v = static_cast<float>(0.4 + 0.6 * rng.uniform());

    DeviceArray<int8_t> d_w13_qs(w13_qs), d_w2_qs(w2_qs);
    DeviceArray<uint16_t> d_w13_ds(w13_ds), d_w2_ds(w2_ds);
    DeviceArray<uint16_t> d_x(x), d_hc_ref(hc_init), d_hc_fused(hc_init);
    DeviceArray<uint16_t> d_sh_out(sh_out), d_sh_gate(sh_gate);
    DeviceArray<float> d_logits(logits), d_inj(inj), d_nw(norm_w);
    DeviceArray<uint16_t> d_moe_out(static_cast<std::size_t>(k_tokens) * k_hidden);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(k_tokens) * k_top_k * k_hidden);
    DeviceArray<float> d_wts(static_cast<std::size_t>(k_tokens) * k_top_k);
    DeviceArray<uint16_t> d_xn_ref(static_cast<std::size_t>(k_tokens) * k_hc_dim);
    DeviceArray<uint16_t> d_xn_fused(static_cast<std::size_t>(k_tokens) * k_hc_dim);
    DeviceArray<float> d_rs(static_cast<std::size_t>(k_tokens) * k_hc);

    nn::MoE moe{};
    moe.experts = weights::Expert{
        .w13 = d_w13_qs.get(),
        .w13_scale = d_w13_ds.get(),
        .w2 = d_w2_qs.get(),
        .w2_scale = d_w2_ds.get(),
        .w13_format = weights::ExpertFormat::q8_0,
        .w2_format = weights::ExpertFormat::q8_0,
        .gate_up = weights::GateUpLayout::split,
    };
    moe.facts = &ctx.facts;
    moe.paths = &ctx.paths;
    moe.shape = shape;

    nn::Ctx mc = nn::Ctx::measure();
    moe.prefill(mc, {nullptr, k_tokens, k_hidden}, d_logits.get(), {nullptr, k_tokens, k_hidden},
                {}, true);
    moe.prefill_routed(mc, {nullptr, k_tokens, k_hidden}, d_logits.get(),
                       {nullptr, k_tokens * k_top_k, k_hidden}, {nullptr, k_tokens, k_top_k}, {},
                       true);
    cuda::Arena scratch(mc.total_bytes());
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), ctx.stream.get());
        moe.prefill(c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_tokens, k_hidden},
                    d_logits.get(),
                    {reinterpret_cast<__nv_bfloat16*>(d_moe_out.get()), k_tokens, k_hidden}, {},
                    true);
        q4k::hc_post_combine(
            reinterpret_cast<__nv_bfloat16*>(d_hc_ref.get()), nullptr,
            reinterpret_cast<const __nv_bfloat16*>(d_moe_out.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_sh_gate.get()), d_inj.get(), d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_xn_ref.get()), k_tokens, k_hidden, k_hc, k_eps,
            ctx.stream.get());

        moe.prefill_routed(
            c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_tokens, k_hidden},
            d_logits.get(),
            {reinterpret_cast<__nv_bfloat16*>(d_down.get()), k_tokens * k_top_k, k_hidden},
            {d_wts.get(), k_tokens, k_top_k}, {}, true);
        q4k::HcReadPrefillArgs ra{};
        ra.hc_state = reinterpret_cast<__nv_bfloat16*>(d_hc_fused.get());
        ra.tokens = k_tokens;
        ra.hidden = k_hidden;
        ra.hc_count = k_hc;
        ra.eps = k_eps;
        ra.moe_down_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_down.get());
        ra.moe_wts = d_wts.get();
        ra.moe_top_k = k_top_k;
        ra.shared_out = reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get());
        ra.shared_gate_logit = reinterpret_cast<const __nv_bfloat16*>(d_sh_gate.get());
        ra.inject_in = d_inj.get();
        ra.next_norm_w = d_nw.get();
        ra.rs_out = d_rs.get();
        ra.xn_bf16_out = reinterpret_cast<__nv_bfloat16*>(d_xn_fused.get());
        q4k::hc_read_prefill(ra, ctx.stream.get());
    }
    ctx.sync();

    const auto hc_ref_h = d_hc_ref.download();
    const auto hc_fus_h = d_hc_fused.download();
    const auto xn_ref_h = d_xn_ref.download();
    const auto xn_fus_h = d_xn_fused.download();

    std::vector<double> hc_ref_d(hc_ref_h.size()), xn_ref_d(xn_ref_h.size());
    for (std::size_t i = 0; i < hc_ref_h.size(); ++i) {
        hc_ref_d[i] = bf16_to_f32(hc_ref_h[i]);
        xn_ref_d[i] = bf16_to_f32(xn_ref_h[i]);
    }
    const double err_hc = rel_l2_bf16(hc_fus_h, hc_ref_d);
    const double err_xn = rel_l2_bf16(xn_fus_h, xn_ref_d);
    const bool ok = err_hc < 1e-4 && err_xn < 1e-3;
    std::printf("%s fused Q8_0 MoE prefill_routed + hc_read_prefill: hc=%.2e xn=%.2e\n",
                ok ? "PASS" : "FAIL", err_hc, err_xn);
    return ok;
}

bool test_qwen4_tree_and_megagraph_helpers(const GpuContext& ctx, Rng& rng) {
    bool ok = true;

    {
        constexpr int k_ch = 512;
        constexpr int k_nodes = 8;
        const std::vector<int8_t> parents{-1, 0, 0, 1, 2, 3, 5, 4};
        const std::vector<std::vector<int>> paths{
            {0, 1, 3, 5, 6},
            {0, 2, 4, 7},
        };

        const auto conv_w = randn(rng, static_cast<std::size_t>(k_ch) * 4, 0.3);
        const auto state0 = randn(rng, static_cast<std::size_t>(9) * k_ch, 0.25);
        const auto x_norm = to_bf16(randn(rng, static_cast<std::size_t>(k_nodes) * k_ch, 0.3));
        const auto gated = to_bf16(randn(rng, static_cast<std::size_t>(k_nodes) * k_ch, 0.2));
        const auto hc0 = to_bf16(randn(rng, static_cast<std::size_t>(k_nodes) * k_ch, 0.2));

        DeviceArray<float> d_w(conv_w), d_state_tree(state0);
        DeviceArray<uint16_t> d_xn(x_norm), d_gv(gated), d_hc_tree(hc0);
        DeviceArray<uint16_t> d_stash(static_cast<std::size_t>(k_nodes) * k_ch);
        DeviceArray<int8_t> d_parents(parents);

        q4k::ple_dilated_conv1d_tree(
            reinterpret_cast<const __nv_bfloat16*>(d_xn.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_gv.get()), d_w.get(), d_state_tree.get(),
            reinterpret_cast<__nv_bfloat16*>(d_hc_tree.get()),
            reinterpret_cast<__nv_bfloat16*>(d_stash.get()), d_parents.get(), k_nodes, k_ch, 4, 3,
            ctx.stream.get());
        ctx.sync();
        const auto hc_tree_got = d_hc_tree.download();

        bool ple_ok = true;
        for (const auto& path : paths) {
            const int plen = static_cast<int>(path.size());
            std::vector<uint16_t> p_xn(static_cast<std::size_t>(plen) * k_ch);
            std::vector<uint16_t> p_gv(static_cast<std::size_t>(plen) * k_ch);
            std::vector<uint16_t> p_hc(static_cast<std::size_t>(plen) * k_ch);
            for (int i = 0; i < plen; ++i) {
                const int n = path[static_cast<std::size_t>(i)];
                std::copy_n(x_norm.data() + static_cast<std::size_t>(n) * k_ch, k_ch,
                            p_xn.data() + static_cast<std::size_t>(i) * k_ch);
                std::copy_n(gated.data() + static_cast<std::size_t>(n) * k_ch, k_ch,
                            p_gv.data() + static_cast<std::size_t>(i) * k_ch);
                std::copy_n(hc0.data() + static_cast<std::size_t>(n) * k_ch, k_ch,
                            p_hc.data() + static_cast<std::size_t>(i) * k_ch);
            }
            DeviceArray<uint16_t> dp_xn(p_xn), dp_gv(p_gv), dp_hc(p_hc);
            DeviceArray<float> dp_state_ref(state0);
            q4k::ple_dilated_conv1d_silu_add(
                reinterpret_cast<const __nv_bfloat16*>(dp_xn.get()),
                reinterpret_cast<const __nv_bfloat16*>(dp_gv.get()), d_w.get(), dp_state_ref.get(),
                dp_state_ref.get(), reinterpret_cast<__nv_bfloat16*>(dp_hc.get()), plen, k_ch, 4, 3,
                ctx.stream.get());

            std::vector<int32_t> path_i32(path.begin(), path.end());
            DeviceArray<int32_t> d_pnodes(path_i32);
            DeviceArray<int32_t> d_plen(std::vector<int32_t>{plen});
            DeviceArray<float> d_state_commit(state0);
            q4k::ple_dilated_conv1d_commit_tree(
                reinterpret_cast<const __nv_bfloat16*>(d_stash.get()), d_state_commit.get(), k_ch,
                d_pnodes.get(), 0, d_plen.get(), ctx.stream.get(), k_nodes);
            ctx.sync();

            const auto p_hc_ref = dp_hc.download();
            const auto st_ref = dp_state_ref.download();
            const auto st_got = d_state_commit.download();
            for (int i = 0; i < plen; ++i) {
                const int n = path[static_cast<std::size_t>(i)];
                for (int c = 0; c < k_ch; ++c) {
                    if (hc_tree_got[static_cast<std::size_t>(n) * k_ch + c] !=
                        p_hc_ref[static_cast<std::size_t>(i) * k_ch + c]) {
                        ple_ok = false;
                    }
                }
            }
            for (std::size_t i = 0; i < st_ref.size(); ++i) {
                if (st_got[i] != st_ref[i]) ple_ok = false;
            }
        }

        constexpr int k_b = 3;
        constexpr int k_m_stride = k_nodes;
        std::vector<uint16_t> b_xn(static_cast<std::size_t>(k_b) * k_m_stride * k_ch, 0);
        std::vector<uint16_t> b_gv(static_cast<std::size_t>(k_b) * k_m_stride * k_ch, 0);
        std::vector<uint16_t> b_hc(static_cast<std::size_t>(k_b) * k_m_stride * k_ch, 0);
        std::vector<int8_t> b_par(static_cast<std::size_t>(k_b) * k_m_stride, -1);
        for (int b : {0, 2}) {
            std::copy(x_norm.begin(), x_norm.end(),
                      b_xn.begin() + static_cast<std::ptrdiff_t>(b) * k_m_stride * k_ch);
            std::copy(gated.begin(), gated.end(),
                      b_gv.begin() + static_cast<std::ptrdiff_t>(b) * k_m_stride * k_ch);
            std::copy(hc0.begin(), hc0.end(),
                      b_hc.begin() + static_cast<std::ptrdiff_t>(b) * k_m_stride * k_ch);
            std::copy(parents.begin(), parents.end(),
                      b_par.begin() + static_cast<std::ptrdiff_t>(b) * k_m_stride);
        }
        DeviceArray<uint16_t> db_xn(b_xn), db_gv(b_gv), db_hc(b_hc);
        DeviceArray<uint16_t> db_stash(b_xn.size());
        DeviceArray<int8_t> db_par(b_par);
        DeviceArray<float> d_slot0_st(state0), d_slot1_st(state0), d_slot2_st(state0);
        std::vector<float*> h_slot_ptrs{d_slot0_st.get(), d_slot1_st.get(), d_slot2_st.get()};
        DeviceArray<float*> d_slot_ptrs(h_slot_ptrs);
        std::vector<q4k::Qwen4BatchLaneDesc> h_lanes{
            {0, 1, 100, 100, k_nodes, -1},
            {1, 0, 0, 0, 0, -1},
            {2, 1, 200, 200, k_nodes, -1},
        };
        DeviceArray<q4k::Qwen4BatchLaneDesc> d_lanes(h_lanes);

        q4k::ple_dilated_conv1d_tree_batched(
            reinterpret_cast<const __nv_bfloat16*>(db_xn.get()),
            reinterpret_cast<const __nv_bfloat16*>(db_gv.get()), d_w.get(), d_slot_ptrs.get(),
            reinterpret_cast<__nv_bfloat16*>(db_hc.get()),
            reinterpret_cast<__nv_bfloat16*>(db_stash.get()), d_lanes.get(), db_par.get(),
            k_m_stride, k_b, k_m_stride, k_ch, 4, 3, ctx.stream.get());

        std::vector<int32_t> b_pnodes(static_cast<std::size_t>(k_b) * k_m_stride, 0);
        const std::vector<int32_t> b_plen{5, 0, 4};
        for (int i = 0; i < 5; ++i) b_pnodes[i] = paths[0][static_cast<std::size_t>(i)];
        for (int i = 0; i < 4; ++i) b_pnodes[2 * k_m_stride + i] = paths[1][static_cast<std::size_t>(i)];
        DeviceArray<int32_t> db_pnodes(b_pnodes), db_plen(b_plen);
        q4k::ple_dilated_conv1d_commit_tree_batched(
            reinterpret_cast<const __nv_bfloat16*>(db_stash.get()), d_slot_ptrs.get(),
            d_lanes.get(), db_pnodes.get(), k_m_stride, db_plen.get(), k_b, k_m_stride, k_ch,
            ctx.stream.get());
        ctx.sync();

        const auto b_hc_got = db_hc.download();
        for (int b : {0, 2}) {
            for (std::size_t i = 0; i < hc_tree_got.size(); ++i) {
                if (b_hc_got[static_cast<std::size_t>(b) * k_m_stride * k_ch + i] != hc_tree_got[i]) {
                    ple_ok = false;
                }
            }
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(k_m_stride) * k_ch; ++i) {
            if (b_hc_got[static_cast<std::size_t>(k_m_stride) * k_ch + i] != 0u) ple_ok = false;
        }
        const auto s1_after = d_slot1_st.download();
        for (std::size_t i = 0; i < state0.size(); ++i) {
            if (s1_after[i] != state0[i]) ple_ok = false;
        }
        std::printf("%s ple_dilated_conv1d_tree + commit (solo+batched)\n",
                    ple_ok ? "PASS" : "FAIL");
        ok &= ple_ok;
    }

    {
        constexpr int k_m = 6;
        constexpr int k_qh = 4;
        constexpr int k_kvh = 2;
        constexpr int k_hd = 256;
        constexpr int k_rot = 64;
        constexpr int k_idx_qh = 4;
        constexpr int k_idx_kvh = 1;
        constexpr int k_idx_hd = 128;
        constexpr int64_t k_pos0 = 320;
        const std::vector<int32_t> depths{0, 1, 1, 2, 2, 3};

        const int qg_stride = k_qh * 2 * k_hd;
        const int kv_stride = k_kvh * k_hd;
        const int idx_stride = (k_idx_qh + k_idx_kvh) * k_idx_hd;
        const auto qg = to_bf16(randn(rng, static_cast<std::size_t>(k_m) * qg_stride, 0.5));
        const auto ks = to_bf16(randn(rng, static_cast<std::size_t>(k_m) * kv_stride, 0.5));
        const auto vs = to_bf16(randn(rng, static_cast<std::size_t>(k_m) * kv_stride, 0.5));
        const auto qk_idx = to_bf16(randn(rng, static_cast<std::size_t>(k_m) * idx_stride, 0.5));
        std::vector<float> qn(k_hd, 1.0f), kn(k_hd, 1.0f), iqn(k_idx_hd, 1.0f);

        DeviceArray<uint16_t> d_qg(qg), d_ks(ks), d_vs(vs), d_qk_idx(qk_idx);
        DeviceArray<float> d_qn(qn), d_kn(kn), d_iqn(iqn);
        DeviceArray<int32_t> d_depths(depths);
        DeviceArray<uint16_t> d_q_tree(static_cast<std::size_t>(k_m) * k_qh * k_hd);
        DeviceArray<uint16_t> d_k_tree(static_cast<std::size_t>(k_m) * k_kvh * k_hd);
        DeviceArray<uint16_t> d_v_tree(static_cast<std::size_t>(k_m) * k_kvh * k_hd);
        DeviceArray<uint16_t> d_iq_tree(static_cast<std::size_t>(k_m) * k_idx_qh * k_idx_hd);
        DeviceArray<uint16_t> d_ik_tree(static_cast<std::size_t>(k_m) * k_idx_kvh * k_idx_hd);

        q4k::qsa_qkv_prep_bf16(reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), qg_stride,
                               reinterpret_cast<const __nv_bfloat16*>(d_ks.get()), kv_stride,
                               reinterpret_cast<const __nv_bfloat16*>(d_vs.get()), kv_stride,
                               d_qn.get(), d_kn.get(), reinterpret_cast<__nv_bfloat16*>(d_q_tree.get()),
                               reinterpret_cast<__nv_bfloat16*>(d_k_tree.get()),
                               reinterpret_cast<__nv_bfloat16*>(d_v_tree.get()), k_m, k_qh, k_kvh,
                               k_hd, k_rot, 1e-6f, 1000000.0f, k_pos0, nullptr, true,
                               ctx.stream.get(), d_depths.get());
        q4k::qsa_idx_prep_bf16(reinterpret_cast<const __nv_bfloat16*>(d_qk_idx.get()), idx_stride,
                               d_iqn.get(), reinterpret_cast<__nv_bfloat16*>(d_iq_tree.get()),
                               reinterpret_cast<__nv_bfloat16*>(d_ik_tree.get()), k_m, k_idx_qh,
                               k_idx_kvh, k_idx_hd, k_rot, 1e-6f, 1000000.0f, k_pos0, nullptr, true,
                               true, ctx.stream.get(), d_depths.get());

        DeviceArray<uint16_t> d_q_ref(static_cast<std::size_t>(k_m) * k_qh * k_hd);
        DeviceArray<uint16_t> d_k_ref(static_cast<std::size_t>(k_m) * k_kvh * k_hd);
        DeviceArray<uint16_t> d_iq_ref(static_cast<std::size_t>(k_m) * k_idx_qh * k_idx_hd);
        for (int t = 0; t < k_m; ++t) {
            q4k::qsa_qkv_prep_bf16(
                reinterpret_cast<const __nv_bfloat16*>(d_qg.get()) +
                    static_cast<std::size_t>(t) * qg_stride,
                qg_stride,
                reinterpret_cast<const __nv_bfloat16*>(d_ks.get()) +
                    static_cast<std::size_t>(t) * kv_stride,
                kv_stride, nullptr, 0, d_qn.get(), d_kn.get(),
                reinterpret_cast<__nv_bfloat16*>(d_q_ref.get()) +
                    static_cast<std::size_t>(t) * k_qh * k_hd,
                reinterpret_cast<__nv_bfloat16*>(d_k_ref.get()) +
                    static_cast<std::size_t>(t) * k_kvh * k_hd,
                nullptr, 1, k_qh, k_kvh, k_hd, k_rot, 1e-6f, 1000000.0f,
                k_pos0 + depths[static_cast<std::size_t>(t)], nullptr, true, ctx.stream.get());
            q4k::qsa_idx_prep_bf16(
                reinterpret_cast<const __nv_bfloat16*>(d_qk_idx.get()) +
                    static_cast<std::size_t>(t) * idx_stride,
                idx_stride, d_iqn.get(),
                reinterpret_cast<__nv_bfloat16*>(d_iq_ref.get()) +
                    static_cast<std::size_t>(t) * k_idx_qh * k_idx_hd,
                nullptr, 1, k_idx_qh, k_idx_kvh, k_idx_hd, k_rot, 1e-6f, 1000000.0f,
                k_pos0 + depths[static_cast<std::size_t>(t)], nullptr, true, false,
                ctx.stream.get());
        }
        ctx.sync();
        const auto q_tree_h = d_q_tree.download();
        const auto k_tree_h = d_k_tree.download();
        const auto iq_tree_h = d_iq_tree.download();
        bool qsa_ok = (q_tree_h == d_q_ref.download()) && (k_tree_h == d_k_ref.download()) &&
                      (d_v_tree.download() == vs) && (iq_tree_h == d_iq_ref.download());

        constexpr int k_qb = 2;
        std::vector<uint16_t> b_qg(static_cast<std::size_t>(k_qb) * k_m * qg_stride, 0);
        std::vector<uint16_t> b_ks(static_cast<std::size_t>(k_qb) * k_m * kv_stride, 0);
        std::vector<uint16_t> b_vs(static_cast<std::size_t>(k_qb) * k_m * kv_stride, 0);
        std::vector<uint16_t> b_qk_idx(static_cast<std::size_t>(k_qb) * k_m * idx_stride, 0);
        std::vector<int32_t> b_dep(static_cast<std::size_t>(k_qb) * k_m, 0);
        for (int b = 0; b < k_qb; ++b) {
            std::copy(qg.begin(), qg.end(),
                      b_qg.begin() + static_cast<std::ptrdiff_t>(b) * k_m * qg_stride);
            std::copy(ks.begin(), ks.end(),
                      b_ks.begin() + static_cast<std::ptrdiff_t>(b) * k_m * kv_stride);
            std::copy(vs.begin(), vs.end(),
                      b_vs.begin() + static_cast<std::ptrdiff_t>(b) * k_m * kv_stride);
            std::copy(qk_idx.begin(), qk_idx.end(),
                      b_qk_idx.begin() + static_cast<std::ptrdiff_t>(b) * k_m * idx_stride);
            std::copy(depths.begin(), depths.end(),
                      b_dep.begin() + static_cast<std::ptrdiff_t>(b) * k_m);
        }
        DeviceArray<uint16_t> db_qg(b_qg), db_ks(b_ks), db_vs(b_vs), db_qk_idx(b_qk_idx);
        DeviceArray<int32_t> db_dep(b_dep);
        DeviceArray<uint16_t> db_q(static_cast<std::size_t>(k_qb) * k_m * k_qh * k_hd);
        DeviceArray<uint16_t> db_k(static_cast<std::size_t>(k_qb) * k_m * k_kvh * k_hd);
        DeviceArray<uint16_t> db_v(static_cast<std::size_t>(k_qb) * k_m * k_kvh * k_hd);
        DeviceArray<uint16_t> db_iq(static_cast<std::size_t>(k_qb) * k_m * k_idx_qh * k_idx_hd);
        DeviceArray<uint16_t> db_ik(static_cast<std::size_t>(k_qb) * k_m * k_idx_kvh * k_idx_hd);
        DeviceArray<q4k::Qwen4BatchLaneDesc> db_lanes(std::vector<q4k::Qwen4BatchLaneDesc>{
            {0, 1, k_pos0, k_pos0, k_m, -1},
            {1, 0, 0, 0, 0, -1},
        });
        q4k::qsa_qkv_prep_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(db_qg.get()), qg_stride,
            reinterpret_cast<const __nv_bfloat16*>(db_ks.get()), kv_stride,
            reinterpret_cast<const __nv_bfloat16*>(db_vs.get()), kv_stride, d_qn.get(), d_kn.get(),
            reinterpret_cast<__nv_bfloat16*>(db_q.get()),
            reinterpret_cast<__nv_bfloat16*>(db_k.get()),
            reinterpret_cast<__nv_bfloat16*>(db_v.get()), db_lanes.get(), k_qb, k_m, k_qh, k_kvh,
            k_hd, k_rot, 1e-6f, 1000000.0f, true, ctx.stream.get(), db_dep.get(), k_m);
        q4k::qsa_idx_prep_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(db_qk_idx.get()), idx_stride, d_iqn.get(),
            reinterpret_cast<__nv_bfloat16*>(db_iq.get()),
            reinterpret_cast<__nv_bfloat16*>(db_ik.get()), db_lanes.get(), k_qb, k_m, k_idx_qh,
            k_idx_kvh, k_idx_hd, k_rot, 1e-6f, 1000000.0f, true, true, ctx.stream.get(),
            db_dep.get(), k_m);
        ctx.sync();
        const auto bq_got = db_q.download();
        const auto bk_got = db_k.download();
        const auto biq_got = db_iq.download();
        for (std::size_t i = 0; i < q_tree_h.size(); ++i) {
            qsa_ok &= (bq_got[i] == q_tree_h[i]);
            qsa_ok &= (bq_got[q_tree_h.size() + i] == 0u);
        }
        for (std::size_t i = 0; i < k_tree_h.size(); ++i) {
            qsa_ok &= (bk_got[i] == k_tree_h[i]);
            qsa_ok &= (bk_got[k_tree_h.size() + i] == 0u);
        }
        for (std::size_t i = 0; i < iq_tree_h.size(); ++i) {
            qsa_ok &= (biq_got[i] == iq_tree_h[i]);
            qsa_ok &= (biq_got[iq_tree_h.size() + i] == 0u);
        }

        for (int tok : {1, 5, 8}) {
            std::vector<int32_t> ip_depths(static_cast<std::size_t>(tok));
            for (int t = 0; t < tok; ++t) ip_depths[static_cast<std::size_t>(t)] = (t == 0) ? 0 : ((t + 1) / 2);
            const auto ip_qg = to_bf16(randn(rng, static_cast<std::size_t>(tok) * qg_stride, 0.5));
            const auto ip_k = to_bf16(randn(rng, static_cast<std::size_t>(tok) * kv_stride, 0.5));
            const auto ip_v = to_bf16(randn(rng, static_cast<std::size_t>(tok) * kv_stride, 0.5));
            const auto ip_iq =
                to_bf16(randn(rng, static_cast<std::size_t>(tok) * k_idx_qh * k_idx_hd, 0.5));

            DeviceArray<uint16_t> d_ip_qg(ip_qg), d_ip_k_ref_in(ip_k), d_ip_v(ip_v);
            DeviceArray<uint16_t> d_ip_k_inplace(ip_k), d_ip_q_out(static_cast<std::size_t>(tok) * k_qh * k_hd);
            DeviceArray<uint16_t> d_ip_q_ref(static_cast<std::size_t>(tok) * k_qh * k_hd);
            DeviceArray<uint16_t> d_ip_k_ref(static_cast<std::size_t>(tok) * k_kvh * k_hd);
            DeviceArray<uint16_t> d_ip_v_out(static_cast<std::size_t>(tok) * k_kvh * k_hd);
            DeviceArray<uint16_t> d_ip_iq_ref_in(ip_iq), d_ip_iq_inplace(ip_iq);
            DeviceArray<uint16_t> d_ip_iq_ref(static_cast<std::size_t>(tok) * k_idx_qh * k_idx_hd);
            DeviceArray<int32_t> d_ip_depths(ip_depths);

            for (int iter = 0; iter < 3; ++iter) {
                const int64_t p0 = k_pos0 + iter * 7;
                q4k::qsa_qkv_prep_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_qg.get()), qg_stride,
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_k_ref_in.get()), kv_stride,
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_v.get()), kv_stride, d_qn.get(),
                    d_kn.get(), reinterpret_cast<__nv_bfloat16*>(d_ip_q_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_k_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_v_out.get()), tok, k_qh, k_kvh, k_hd,
                    k_rot, 1e-6f, 1000000.0f, p0, nullptr, true, ctx.stream.get(),
                    d_ip_depths.get());
                q4k::qsa_qkv_prep_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_qg.get()), qg_stride,
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_k_inplace.get()), kv_stride,
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_v.get()), kv_stride, d_qn.get(),
                    d_kn.get(), reinterpret_cast<__nv_bfloat16*>(d_ip_q_out.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_k_inplace.get()),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_v_out.get()), tok, k_qh, k_kvh, k_hd,
                    k_rot, 1e-6f, 1000000.0f, p0, nullptr, true, ctx.stream.get(),
                    d_ip_depths.get());

                q4k::qsa_idx_prep_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_iq_ref_in.get()),
                    k_idx_qh * k_idx_hd, d_iqn.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_iq_ref.get()), nullptr, tok, k_idx_qh, 0,
                    k_idx_hd, k_rot, 1e-6f, 1000000.0f, p0, nullptr, true, false, ctx.stream.get(),
                    d_ip_depths.get());
                q4k::qsa_idx_prep_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(d_ip_iq_inplace.get()),
                    k_idx_qh * k_idx_hd, d_iqn.get(),
                    reinterpret_cast<__nv_bfloat16*>(d_ip_iq_inplace.get()), nullptr, tok, k_idx_qh,
                    0, k_idx_hd, k_rot, 1e-6f, 1000000.0f, p0, nullptr, true, false,
                    ctx.stream.get(), d_ip_depths.get());
                ctx.sync();

                qsa_ok &= (d_ip_q_out.download() == d_ip_q_ref.download());
                qsa_ok &= (d_ip_k_inplace.download() == d_ip_k_ref.download());
                qsa_ok &= (d_ip_iq_inplace.download() == d_ip_iq_ref.download());
                CUDA_CHECK(cudaMemcpy(d_ip_k_ref_in.get(), d_ip_k_ref.get(),
                                      ip_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_ip_iq_ref_in.get(), d_ip_iq_ref.get(),
                                      ip_iq.size() * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
            }

            std::vector<uint16_t> bip_qg(static_cast<std::size_t>(k_qb) * tok * qg_stride, 0);
            std::vector<uint16_t> bip_k(static_cast<std::size_t>(k_qb) * tok * kv_stride, 0);
            std::vector<uint16_t> bip_v(static_cast<std::size_t>(k_qb) * tok * kv_stride, 0);
            std::vector<uint16_t> bip_iq(
                static_cast<std::size_t>(k_qb) * tok * k_idx_qh * k_idx_hd, 0);
            std::vector<int32_t> bip_dep(static_cast<std::size_t>(k_qb) * tok, 0);
            for (int b = 0; b < k_qb; ++b) {
                std::copy(ip_qg.begin(), ip_qg.end(),
                          bip_qg.begin() + static_cast<std::ptrdiff_t>(b) * tok * qg_stride);
                std::copy(ip_k.begin(), ip_k.end(),
                          bip_k.begin() + static_cast<std::ptrdiff_t>(b) * tok * kv_stride);
                std::copy(ip_v.begin(), ip_v.end(),
                          bip_v.begin() + static_cast<std::ptrdiff_t>(b) * tok * kv_stride);
                std::copy(ip_iq.begin(), ip_iq.end(),
                          bip_iq.begin() +
                              static_cast<std::ptrdiff_t>(b) * tok * k_idx_qh * k_idx_hd);
                std::copy(ip_depths.begin(), ip_depths.end(),
                          bip_dep.begin() + static_cast<std::ptrdiff_t>(b) * tok);
            }
            DeviceArray<uint16_t> dbip_qg(bip_qg), dbip_k_ref_in(bip_k), dbip_k_inplace(bip_k);
            DeviceArray<uint16_t> dbip_v(bip_v);
            DeviceArray<uint16_t> dbip_q_out(static_cast<std::size_t>(k_qb) * tok * k_qh * k_hd);
            DeviceArray<uint16_t> dbip_q_ref(static_cast<std::size_t>(k_qb) * tok * k_qh * k_hd);
            DeviceArray<uint16_t> dbip_k_ref(static_cast<std::size_t>(k_qb) * tok * k_kvh * k_hd);
            DeviceArray<uint16_t> dbip_v_out(static_cast<std::size_t>(k_qb) * tok * k_kvh * k_hd);
            DeviceArray<uint16_t> dbip_iq_ref_in(bip_iq), dbip_iq_inplace(bip_iq);
            DeviceArray<uint16_t> dbip_iq_ref(
                static_cast<std::size_t>(k_qb) * tok * k_idx_qh * k_idx_hd);
            DeviceArray<int32_t> dbip_dep(bip_dep);
            DeviceArray<q4k::Qwen4BatchLaneDesc> dbip_lanes(std::vector<q4k::Qwen4BatchLaneDesc>{
                {0, 1, k_pos0, k_pos0, tok, -1},
                {1, 1, k_pos0 + 17, k_pos0 + 17, tok, -1},
            });

            for (int iter = 0; iter < 3; ++iter) {
                q4k::qsa_qkv_prep_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(dbip_qg.get()), qg_stride,
                    reinterpret_cast<const __nv_bfloat16*>(dbip_k_ref_in.get()), kv_stride,
                    reinterpret_cast<const __nv_bfloat16*>(dbip_v.get()), kv_stride, d_qn.get(),
                    d_kn.get(), reinterpret_cast<__nv_bfloat16*>(dbip_q_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(dbip_k_ref.get()),
                    reinterpret_cast<__nv_bfloat16*>(dbip_v_out.get()), dbip_lanes.get(), k_qb, tok,
                    k_qh, k_kvh, k_hd, k_rot, 1e-6f, 1000000.0f, true, ctx.stream.get(),
                    dbip_dep.get(), tok);
                q4k::qsa_qkv_prep_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(dbip_qg.get()), qg_stride,
                    reinterpret_cast<const __nv_bfloat16*>(dbip_k_inplace.get()), kv_stride,
                    reinterpret_cast<const __nv_bfloat16*>(dbip_v.get()), kv_stride, d_qn.get(),
                    d_kn.get(), reinterpret_cast<__nv_bfloat16*>(dbip_q_out.get()),
                    reinterpret_cast<__nv_bfloat16*>(dbip_k_inplace.get()),
                    reinterpret_cast<__nv_bfloat16*>(dbip_v_out.get()), dbip_lanes.get(), k_qb, tok,
                    k_qh, k_kvh, k_hd, k_rot, 1e-6f, 1000000.0f, true, ctx.stream.get(),
                    dbip_dep.get(), tok);

                q4k::qsa_idx_prep_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(dbip_iq_ref_in.get()),
                    k_idx_qh * k_idx_hd, d_iqn.get(),
                    reinterpret_cast<__nv_bfloat16*>(dbip_iq_ref.get()), nullptr, dbip_lanes.get(),
                    k_qb, tok, k_idx_qh, 0, k_idx_hd, k_rot, 1e-6f, 1000000.0f, true, false,
                    ctx.stream.get(), dbip_dep.get(), tok);
                q4k::qsa_idx_prep_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(dbip_iq_inplace.get()),
                    k_idx_qh * k_idx_hd, d_iqn.get(),
                    reinterpret_cast<__nv_bfloat16*>(dbip_iq_inplace.get()), nullptr,
                    dbip_lanes.get(), k_qb, tok, k_idx_qh, 0, k_idx_hd, k_rot, 1e-6f, 1000000.0f,
                    true, false, ctx.stream.get(), dbip_dep.get(), tok);
                ctx.sync();

                qsa_ok &= (dbip_q_out.download() == dbip_q_ref.download());
                qsa_ok &= (dbip_k_inplace.download() == dbip_k_ref.download());
                qsa_ok &= (dbip_iq_inplace.download() == dbip_iq_ref.download());
                CUDA_CHECK(cudaMemcpy(dbip_k_ref_in.get(), dbip_k_ref.get(),
                                      bip_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(dbip_iq_ref_in.get(), dbip_iq_ref.get(),
                                      bip_iq.size() * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
            }
        }
        std::printf("%s qsa_{qkv,idx}_prep_bf16 tree_depths + in-place parity (solo+batched)\n",
                    qsa_ok ? "PASS" : "FAIL");
        ok &= qsa_ok;
    }

    {
        constexpr int k_nodes = 8;
        constexpr int k_row_elems = 5 * 2048;
        const auto src_taps = to_bf16(randn(rng, static_cast<std::size_t>(k_nodes) * k_row_elems, 0.5));
        const std::vector<int32_t> path_nodes{0, 2, 5, 7};
        const std::vector<int32_t> path_len{4};
        DeviceArray<uint16_t> d_src_taps(src_taps);
        DeviceArray<uint16_t> d_dst_taps(std::vector<uint16_t>(static_cast<std::size_t>(k_nodes) * k_row_elems, 0xFFFFu));
        DeviceArray<int32_t> d_pnodes(path_nodes), d_plen(path_len);

        q4k::gather_tree_taps_bf16(d_src_taps.get(), d_dst_taps.get(), d_pnodes.get(), k_nodes,
                                   d_plen.get(), k_row_elems, ctx.stream.get());

        constexpr int k_snap_elems = 131;
        const auto snaps = randn(rng, static_cast<std::size_t>(k_nodes) * k_snap_elems, 1.0);
        DeviceArray<float> d_snaps(snaps);
        DeviceArray<float> d_snap_dst(std::vector<float>(k_snap_elems, -99.0f));
        DeviceArray<q4k::SnapCopyDesc> d_descs(
            std::vector<q4k::SnapCopyDesc>{{d_snaps.get(), d_snap_dst.get(), k_snap_elems}});
        q4k::commit_snap_states_tree(d_descs.get(), 1, d_pnodes.get(), d_plen.get(), k_nodes,
                                     ctx.stream.get());

        q4k::SoloStepArgs sargs{};
        sargs.verify_pos[0] = 500;
        sargs.verify_pos[1] = 512;
        sargs.ple_prev[0] = 11;
        sargs.ple_prev[1] = 22;
        sargs.ple_prev_count = 2;
        DeviceArray<q4k::SoloStepArgs> d_sargs(std::vector<q4k::SoloStepArgs>{sargs});
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{0, 0});
        DeviceArray<int32_t> d_ple_prev(std::vector<int32_t>{-1, -1, -1, -1});
        DeviceArray<int32_t> d_tok(std::vector<int32_t>{-1});
        const std::vector<int32_t> vtoks{100, 101, 102, 103, 104, 105, 106, 107};
        DeviceArray<int32_t> d_vtoks(vtoks), d_bonus(std::vector<int32_t>{999});

        q4k::apply_solo_step_args(d_sargs.get(), d_pos.get(), d_ple_prev.get(), 4,
                                  ctx.stream.get());
        q4k::prepare_next_solo_step_desc(d_pos.get(), d_ple_prev.get(), 2, d_tok.get(),
                                         d_vtoks.get(), d_pnodes.get(), d_plen.get(), d_bonus.get(),
                                         k_nodes, ctx.stream.get());

        const auto mat_src = to_bf16(randn(rng, 4 * 24, 0.5));
        DeviceArray<uint16_t> d_msrc(mat_src);
        DeviceArray<uint16_t> d_mdst(std::vector<uint16_t>(4 * 32, 0u));
        q4k::copy_strided_bf16(reinterpret_cast<const __nv_bfloat16*>(d_msrc.get()), 24,
                               reinterpret_cast<__nv_bfloat16*>(d_mdst.get()), 32, 4, 16,
                               ctx.stream.get());
        ctx.sync();

        bool helper_ok = true;
        const auto dst_taps = d_dst_taps.download();
        for (int s = 0; s < 4; ++s) {
            const int node = path_nodes[static_cast<std::size_t>(s)];
            for (int e = 0; e < k_row_elems; ++e) {
                if (dst_taps[static_cast<std::size_t>(s) * k_row_elems + e] !=
                    src_taps[static_cast<std::size_t>(node) * k_row_elems + e]) {
                    helper_ok = false;
                }
            }
        }
        const auto snap_got = d_snap_dst.download();
        for (int e = 0; e < k_snap_elems; ++e) {
            if (snap_got[static_cast<std::size_t>(e)] !=
                snaps[static_cast<std::size_t>(7) * k_snap_elems + e]) {
                helper_ok = false;
            }
        }
        const auto pos_got = d_pos.download();
        const auto prev_got = d_ple_prev.download();
        const auto tok_got = d_tok.download();
        helper_ok &= (pos_got[0] == 504 && pos_got[1] == 516);
        helper_ok &= (prev_got[0] == 105 && prev_got[1] == 107);
        helper_ok &= (tok_got[0] == 999);
        const auto mdst_got = d_mdst.download();
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 16; ++c) {
                if (mdst_got[static_cast<std::size_t>(r) * 32 + c] !=
                    mat_src[static_cast<std::size_t>(r) * 24 + c]) {
                    helper_ok = false;
                }
            }
        }

        constexpr int k_b = 2;
        constexpr int k_m = 4;
        std::vector<q4k::Qwen4BatchLaneDesc> h_lanes{
            {0, 1, 10, 20, 4, -1},
            {1, 1, 30, 40, 2, -1},
        };
        DeviceArray<q4k::Qwen4BatchLaneDesc> d_lanes(h_lanes);
        DeviceArray<uint16_t> d_rows(std::vector<uint16_t>(k_b * k_m * 16, 0x3F80u));
        q4k::zero_inactive_rows_bf16(reinterpret_cast<__nv_bfloat16*>(d_rows.get()), d_lanes.get(),
                                     k_b, k_m, 16, ctx.stream.get());

        DeviceArray<int32_t> d_bprev(std::vector<int32_t>{1, 2, 0, 0, 3, 4, 0, 0});
        DeviceArray<int32_t> d_btok(std::vector<int32_t>{10, 11, 12, 13, 20, 21, 22, 23});
        DeviceArray<int32_t> d_bvtok(std::vector<int32_t>{10, 11, 12, 13, 20, 21, 22, 23});
        DeviceArray<int32_t> d_bpnodes(std::vector<int32_t>{0, 2, 3, 0, 0, 1, 0, 0});
        DeviceArray<int32_t> d_bplen(std::vector<int32_t>{3, 1});
        DeviceArray<int32_t> d_bbonus(std::vector<int32_t>{777, 888});
        DeviceArray<uint16_t> d_btaps_src(
            to_bf16(randn(rng, static_cast<std::size_t>(k_b) * k_m * 64, 0.5)));
        DeviceArray<uint16_t> d_btaps_dst(
            std::vector<uint16_t>(static_cast<std::size_t>(k_b) * k_m * 64, 0xFFFFu));
        q4k::gather_tree_taps_batched_bf16(d_btaps_src.get(), d_btaps_dst.get(), d_lanes.get(),
                                           d_bpnodes.get(), k_m, d_bplen.get(), k_b, k_m, k_m, 64,
                                           ctx.stream.get());

        DeviceArray<float> d_bsnap0(randn(rng, static_cast<std::size_t>(k_m) * 32, 1.0));
        DeviceArray<float> d_bsnap1(randn(rng, static_cast<std::size_t>(k_m) * 32, 1.0));
        DeviceArray<float> d_bdst0(std::vector<float>(32, -1.0f));
        DeviceArray<float> d_bdst1(std::vector<float>(32, -1.0f));
        DeviceArray<q4k::SnapCopyDesc> d_bslot_descs(std::vector<q4k::SnapCopyDesc>{
            {d_bsnap0.get(), d_bdst0.get(), 32u},
            {d_bsnap1.get(), d_bdst1.get(), 32u},
        });
        q4k::commit_snap_states_tree_batched(d_bslot_descs.get(), 1, d_lanes.get(), d_bpnodes.get(),
                                             k_m, d_bplen.get(), k_b, k_m, ctx.stream.get());

        q4k::prepare_next_batch_lanes_desc(d_lanes.get(), d_bprev.get(), 4, 2, d_btok.get(),
                                           d_bvtok.get(), d_bpnodes.get(), k_m, d_bplen.get(),
                                           d_bbonus.get(), k_b, k_m, k_m, ctx.stream.get());

        DeviceArray<int8_t> d_bpar(std::vector<int8_t>(k_b * k_m, 0));
        DeviceArray<int32_t> d_bdep(std::vector<int32_t>(k_b * k_m, -1));
        DeviceArray<int32_t> d_stoks(std::vector<int32_t>{0, 50, 51, 52, 0, 60, 61, 62});
        DeviceArray<int8_t> d_spar(std::vector<int8_t>{-1, 0, 0, 1, -1, 0, 1, 2});
        DeviceArray<int32_t> d_sdep(std::vector<int32_t>{0, 1, 1, 2, 0, 1, 2, 3});
        DeviceArray<int32_t> d_scnt(std::vector<int32_t>{4, 3});
        q4k::patch_batch_tree_tokens(d_btok.get(), d_bpar.get(), d_bdep.get(), k_m, d_lanes.get(),
                                     k_b, k_m, d_stoks.get(), d_spar.get(), d_sdep.get(),
                                     d_scnt.get(), k_m, ctx.stream.get());
        ctx.sync();

        const auto rows_got = d_rows.download();
        for (int c = 0; c < 16; ++c) {
            helper_ok &= (rows_got[5 * 16 + c] == 0x3F80u);
            helper_ok &= (rows_got[6 * 16 + c] == 0u);
            helper_ok &= (rows_got[7 * 16 + c] == 0u);
        }
        const auto lanes_got = d_lanes.download();
        const auto bprev_got = d_bprev.download();
        const auto btok_got = d_btok.download();
        const auto bpar_got = d_bpar.download();
        const auto bdep_got = d_bdep.download();
        helper_ok &= (lanes_got[0].pos0 == 13 && lanes_got[0].rope_pos == 23 &&
                      lanes_got[0].accepted_idx == 3 && lanes_got[0].m_valid == 4);
        helper_ok &= (lanes_got[1].pos0 == 31 && lanes_got[1].rope_pos == 41 &&
                      lanes_got[1].accepted_idx == 0 && lanes_got[1].m_valid == 3);
        helper_ok &= (bprev_got[0] == 12 && bprev_got[1] == 13);
        helper_ok &= (bprev_got[4] == 4 && bprev_got[5] == 20);
        helper_ok &= (btok_got[0] == 777 && btok_got[1] == 50 && btok_got[2] == 51 &&
                      btok_got[3] == 52);
        helper_ok &= (btok_got[4] == 888 && btok_got[5] == 60 && btok_got[6] == 61);
        helper_ok &= (bpar_got[0] == -1 && bpar_got[2] == 0 && bpar_got[3] == 1);
        helper_ok &= (bdep_got[0] == 0 && bdep_got[2] == 1 && bdep_got[3] == 2);

        const auto btaps_src_h = d_btaps_src.download();
        const auto btaps_dst_h = d_btaps_dst.download();
        const int b0_path[3] = {0, 2, 3};
        for (int s = 0; s < 3; ++s) {
            for (int e = 0; e < 64; ++e) {
                helper_ok &= (btaps_dst_h[static_cast<std::size_t>(s) * 64 + e] ==
                              btaps_src_h[static_cast<std::size_t>(b0_path[s]) * 64 + e]);
            }
        }
        for (int e = 0; e < 64; ++e) {
            helper_ok &= (btaps_dst_h[static_cast<std::size_t>(k_m) * 64 + e] ==
                          btaps_src_h[static_cast<std::size_t>(k_m) * 64 + e]);
        }
        const auto bsnap0_h = d_bsnap0.download();
        const auto bsnap1_h = d_bsnap1.download();
        const auto bdst0_h = d_bdst0.download();
        const auto bdst1_h = d_bdst1.download();
        for (int e = 0; e < 32; ++e) {
            helper_ok &= (bdst0_h[static_cast<std::size_t>(e)] ==
                          bsnap0_h[static_cast<std::size_t>(3) * 32 + e]);
            helper_ok &= (bdst1_h[static_cast<std::size_t>(e)] ==
                          bsnap1_h[static_cast<std::size_t>(0) * 32 + e]);
        }

        DeviceArray<int64_t> d_alias_pos(std::vector<int64_t>{900, 910});
        DeviceArray<int32_t> d_alias_prev(std::vector<int32_t>{41, 42});
        DeviceArray<int32_t> d_alias_tok(std::vector<int32_t>{321, 322, 323, 324});
        DeviceArray<int32_t> d_alias_pnodes(std::vector<int32_t>{0});
        DeviceArray<int32_t> d_alias_plen(std::vector<int32_t>{1});
        DeviceArray<int32_t> d_alias_bonus(std::vector<int32_t>{654});
        q4k::prepare_next_solo_step_desc(d_alias_pos.get(), d_alias_prev.get(), 2,
                                         d_alias_tok.get(), d_alias_tok.get(),
                                         d_alias_pnodes.get(), d_alias_plen.get(),
                                         d_alias_bonus.get(), 4, ctx.stream.get());

        DeviceArray<q4k::Qwen4BatchLaneDesc> d_blanes_alias(std::vector<q4k::Qwen4BatchLaneDesc>{
            {0, 1, 70, 80, 4, -1},
            {1, 1, 90, 95, 4, -1},
        });
        DeviceArray<int32_t> d_bprev_alias(std::vector<int32_t>{11, 12, 0, 0, 21, 22, 0, 0});
        DeviceArray<int32_t> d_btok_alias(std::vector<int32_t>{501, 502, 503, 504, 601, 602, 603, 604});
        DeviceArray<int32_t> d_bpnodes_alias(std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3});
        DeviceArray<int32_t> d_bplen_alias(std::vector<int32_t>{1, 1});
        DeviceArray<int32_t> d_bbonus_alias(std::vector<int32_t>{901, 902});
        q4k::prepare_next_batch_lanes_desc(
            d_blanes_alias.get(), d_bprev_alias.get(), 4, 2, d_btok_alias.get(), d_btok_alias.get(),
            d_bpnodes_alias.get(), 4, d_bplen_alias.get(), d_bbonus_alias.get(), 2, 4, 4,
            ctx.stream.get());
        q4k::patch_batch_tree_tokens(d_btok_alias.get(), d_bpar.get(), d_bdep.get(), 4,
                                     d_blanes_alias.get(), 2, 4, d_btok_alias.get(), d_bpar.get(),
                                     d_bdep.get(), d_scnt.get(), 4, ctx.stream.get());
        ctx.sync();

        const auto ap = d_alias_pos.download();
        const auto apr = d_alias_prev.download();
        const auto at = d_alias_tok.download();
        helper_ok &= (ap[0] == 901 && ap[1] == 911);
        helper_ok &= (apr[0] == 42 && apr[1] == 321);
        helper_ok &= (at[0] == 654);

        const auto bpr_a = d_bprev_alias.download();
        const auto bt_a = d_btok_alias.download();
        helper_ok &= (bpr_a[0] == 12 && bpr_a[1] == 501);
        helper_ok &= (bpr_a[4] == 22 && bpr_a[5] == 601);
        helper_ok &= (bt_a[0] == 901 && bt_a[1] == 502 && bt_a[4] == 902 && bt_a[5] == 602);

        DeviceArray<uint16_t> d_hc_chk(std::vector<uint16_t>(4 * 2048, 0u));
        DeviceArray<float> d_nw_chk(std::vector<float>(4 * 2048, 1.0f));
        DeviceArray<float> d_inj_chk(std::vector<float>(4, 0.0f));
        bool caught_missing_inj = false;
        try {
            q4k::HcReadPrefillArgs bad{};
            bad.hc_state_ro = reinterpret_cast<const __nv_bfloat16*>(d_hc_chk.get());
            bad.tokens = 1;
            bad.hidden = 2048;
            bad.hc_count = 4;
            bad.next_norm_w = d_nw_chk.get();
            bad.next_inject_out = d_inj_chk.get();
            q4k::hc_read_prefill(bad, ctx.stream.get());
        } catch (const std::exception&) {
            caught_missing_inj = true;
        }
        helper_ok &= caught_missing_inj;

        std::printf("%s mega-graph/tree staging & commit helpers\n", helper_ok ? "PASS" : "FAIL");
        ok &= helper_ok;
    }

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
        ok &= test_hc_read_prefill_parity(ctx, rng);
        ok &= test_hc_silu_div_quant_and_up_pre_mix_parity(ctx, rng);
        ok &= test_fused_moe_q8_hc_read_prefill_parity(ctx, rng);
        ok &= test_qwen4_tree_and_megagraph_helpers(ctx, rng);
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
