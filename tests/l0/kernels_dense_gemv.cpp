#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "models/common/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;

weights::Storage storage_of(weights::DenseFormat fmt) {
    switch (fmt) {
        case weights::DenseFormat::q8_0: return weights::Storage::q8_0;
        case weights::DenseFormat::q4_k: return weights::Storage::q4_k;
        case weights::DenseFormat::q5_k: return weights::Storage::q5_k;
        case weights::DenseFormat::q6_k: return weights::Storage::q6_k;
        case weights::DenseFormat::iq4_xs: return weights::Storage::iq4_xs;
        default: SEPPIA_TEST_CHECK(false); return weights::Storage::f32;
    }
}

bool is_dp4a_gguf(weights::DenseFormat fmt, int cols) {
    using F = weights::DenseFormat;
    return (cols % 256 == 0) &&
           (fmt == F::q8_0 || fmt == F::q4_k || fmt == F::q5_k || fmt == F::q6_k ||
            fmt == F::iq4_xs);
}

bool check_dp4a_parity(const char* what, const std::vector<float>& got,
                       const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    bool finite_ok = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) finite_ok = false;
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        err2 += d * d;
        ref2 += ref[i] * ref[i];
        if (d > max_abs) max_abs = d;
    }
    const double rms_ref = got.empty() ? 0.0 : std::sqrt(ref2 / static_cast<double>(got.size()));
    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const double max_tol = 0.05 * rms_ref + 1e-3;
    const double rel_bar = got.size() < 16 ? 2.5e-2 : 1.5e-2;
    const bool ok = finite_ok && (rel_l2 < rel_bar) && (max_abs <= max_tol);
    std::printf("%s %s: n=%zu rel_l2=%.5f max_abs=%.5f (tol=%.5f rms=%.5f)\n",
                ok ? "PASS" : "FAIL", what, got.size(), rel_l2, max_abs, max_tol, rms_ref);
    return ok;
}

struct DenseMat {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    int group_elems = 0;
    bool has_zeros = false;
    std::vector<double> ref_vals;
    std::vector<float> row_scales;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<uint8_t>> zeros;
    const int32_t* row_map = nullptr;

    weights::Dense desc(int override_rows = -1) const {
        weights::Dense d{};
        d.data = data->get();
        d.scales = scales ? scales->get() : nullptr;
        d.zeros = zeros ? zeros->get() : nullptr;
        d.row_map = row_map;
        d.rows = override_rows > 0 ? override_rows : rows;
        d.cols = cols;
        d.group_elems = group_elems;
        d.format = fmt;
        return d;
    }

    double dot(int r, const float* x) const {
        double s = 0.0;
        const double* row = &ref_vals[static_cast<std::size_t>(r) * cols];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }
};

DenseMat make_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt, double sd,
                    bool with_zeros = true) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(static_cast<std::size_t>(rows) * cols);

    if (fmt == weights::DenseFormat::bf16) {
        const auto v = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, sd);
        for (std::size_t i = 0; i < v.size(); ++i) m.ref_vals[i] = v[i];
        const auto b = to_bf16(v);
        std::vector<uint8_t> bytes(b.size() * 2);
        std::memcpy(bytes.data(), b.data(), bytes.size());
        m.data.emplace(bytes);
    } else if (fmt == weights::DenseFormat::fp8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        m.row_scales.resize(rows);
        for (int r = 0; r < rows; ++r) {
            m.row_scales[r] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            for (int k = 0; k < cols; ++k) {
                const uint8_t c = f32_to_e4m3(static_cast<float>(rng.normal() * 64.0));
                codes[static_cast<std::size_t>(r) * cols + k] = c;
                m.ref_vals[static_cast<std::size_t>(r) * cols + k] =
                    static_cast<double>(fp8_e4m3_to_f32(c)) * static_cast<double>(m.row_scales[r]);
            }
        }
        m.data.emplace(codes);
        std::vector<uint8_t> sb(m.row_scales.size() * sizeof(float));
        std::memcpy(sb.data(), m.row_scales.data(), sb.size());
        m.scales.emplace(sb);
    } else if (fmt == weights::DenseFormat::int8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        m.row_scales.resize(rows);
        for (int r = 0; r < rows; ++r) {
            m.row_scales[r] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            for (int k = 0; k < cols; k += 4) {
                int q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = static_cast<int>(rng.uniform() * 255.0) - 127;
                    m.ref_vals[static_cast<std::size_t>(r) * cols + k + j] =
                        static_cast<double>(q[j]) * static_cast<double>(m.row_scales[r]);
                }
                pack_int8_sm(q, &codes[static_cast<std::size_t>(r) * cols + k]);
            }
        }
        m.data.emplace(codes);
        std::vector<uint8_t> sb(m.row_scales.size() * sizeof(float));
        std::memcpy(sb.data(), m.row_scales.data(), sb.size());
        m.scales.emplace(sb);
    } else if (fmt == weights::DenseFormat::int4) {
        m.group_elems = 128;
        m.has_zeros = with_zeros;
        const int ng = cols / 128;
        std::vector<uint32_t> words(static_cast<std::size_t>(rows) * (cols / 8));
        std::vector<uint16_t> scales(static_cast<std::size_t>(rows) * ng);
        const std::size_t zstride = static_cast<std::size_t>((ng + 1) / 2);
        std::vector<uint8_t> zeros(static_cast<std::size_t>(rows) * zstride, 0);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < ng; ++g) {
                const float sc_f = static_cast<float>(sd * rng.uniform(0.3, 1.5));
                const uint16_t sc_h = f32_to_f16(sc_f);
                const float sc = f16_to_f32(sc_h);
                scales[static_cast<std::size_t>(r) * ng + g] = sc_h;
                int z = 8;
                if (with_zeros) {
                    z = static_cast<int>(rng.next() % 16);
                    uint8_t& zb = zeros[static_cast<std::size_t>(r) * zstride + (g >> 1)];
                    if (g & 1) zb = static_cast<uint8_t>((zb & 0x0Fu) | (z << 4));
                    else zb = static_cast<uint8_t>((zb & 0xF0u) | z);
                }
                for (int wi = 0; wi < 16; ++wi) {
                    uint32_t w = 0;
                    for (int ni = 0; ni < 8; ++ni) {
                        const int q = static_cast<int>(rng.next() % 16);
                        w |= static_cast<uint32_t>(q) << (4 * ni);
                        const int k = g * 128 + wi * 8 + ni;
                        m.ref_vals[static_cast<std::size_t>(r) * cols + k] =
                            (static_cast<double>(q) - static_cast<double>(z)) * static_cast<double>(sc);
                    }
                    words[static_cast<std::size_t>(r) * (cols / 8) + g * 16 + wi] = w;
                }
            }
        }
        std::vector<uint8_t> wb(words.size() * 4), sb(scales.size() * 2);
        std::memcpy(wb.data(), words.data(), wb.size());
        std::memcpy(sb.data(), scales.data(), sb.size());
        m.data.emplace(wb);
        m.scales.emplace(sb);
        if (with_zeros) m.zeros.emplace(zeros);
    } else {
        const weights::Storage st = storage_of(fmt);
        const std::size_t row_bytes = weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * row_bytes);
        std::vector<float> tmp(static_cast<std::size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            if (fmt == weights::DenseFormat::q8_0) {
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ8_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    }
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q4_k) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ4_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q5_k) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ5_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qh) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::iq4_xs) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockIQ4_XS blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
                    for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ6_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& x : blk.ql) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& x : blk.qh) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (int8_t& x : blk.scales) x = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            }
            model::dequant_row_f32(st, rp, cols, tmp.data());
            for (int k = 0; k < cols; ++k) {
                m.ref_vals[static_cast<std::size_t>(r) * cols + k] = tmp[k];
            }
        }
        m.data.emplace(raw);
    }
    return m;
}

bool test_proj(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt, bool full,
               bool single_input, bool zeros = true) {
    const std::vector<int> seg = proj_segments(full, single_input);
    const int nseg = static_cast<int>(seg.size() / 3);
    const int total_rows = seg[seg.size() - 2];
    const DenseMat w = make_dense(rng, total_rows, k_h, fmt, 0.03, zeros);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(3) * m * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(seg);
    DeviceArray<float> out(static_cast<std::size_t>(m) * total_rows);

    dense::proj(dx.get(), m, w.desc(), dseg.get(), nseg, out.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int s = 0; s < nseg; ++s) {
        for (int r = seg[3 * s]; r < seg[3 * s + 1]; ++r) {
            for (int i = 0; i < m; ++i) {
                const double v = w.dot(r, &x[(static_cast<std::size_t>(seg[3 * s + 2]) * m + i) * k_h]);
                ref[static_cast<std::size_t>(i) * total_rows + r] = v;
                rnd[static_cast<std::size_t>(i) * total_rows + r] = rbf(v);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "proj M=%d %.*s %s%s", m,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                  full ? "full" : "sliding", zeros ? "" : " nozeros");
    if (is_dp4a_gguf(fmt, k_h)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_proj_row_map(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt) {
    const int src_rows = 1024;
    const int mapped_rows = 512;
    DenseMat w = make_dense(rng, src_rows, k_h, fmt, 0.03);
    std::vector<int32_t> map(mapped_rows);
    for (int r = 0; r < mapped_rows; ++r) map[r] = static_cast<int32_t>(rng.next() % src_rows);
    DeviceArray<int32_t> dmap(map);
    w.row_map = dmap.get();

    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(3) * m * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(std::vector<int>{0, mapped_rows, 0});
    DeviceArray<float> out(static_cast<std::size_t>(m) * mapped_rows);

    dense::proj(dx.get(), m, w.desc(mapped_rows), dseg.get(), 1, out.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int r = 0; r < mapped_rows; ++r) {
        for (int i = 0; i < m; ++i) {
            const double v = w.dot(map[r], &x[static_cast<std::size_t>(i) * k_h]);
            ref[static_cast<std::size_t>(i) * mapped_rows + r] = v;
            rnd[static_cast<std::size_t>(i) * mapped_rows + r] = rbf(v);
        }
    }
    char what[64];
    std::snprintf(what, sizeof(what), "proj row_map M=%d %.*s", m,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k_h)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_gemv(const GpuContext& ctx, Rng& rng, int m, int rows, int k, weights::DenseFormat fmt) {
    const DenseMat w = make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<float> out(static_cast<std::size_t>(m) * rows);

    dense::gemv(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
            ref[static_cast<std::size_t>(i) * rows + r] = v;
            rnd[static_cast<std::size_t>(i) * rows + r] = rbf(v);
        }
    }
    char what[80];
    std::snprintf(what, sizeof(what), "gemv M=%d [%d,%d] %.*s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_gemv_bf16(const GpuContext& ctx, Rng& rng, int m, int rows, int k,
                    weights::DenseFormat fmt) {
    const DenseMat w = make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);

    dense::gemv_bf16(dx.get(), m, k, w.desc(), out_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out_bf16);
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
            ref[static_cast<std::size_t>(i) * rows + r] = v;
            rnd[static_cast<std::size_t>(i) * rows + r] = rbf(v);
        }
    }
    char what[80];
    std::snprintf(what, sizeof(what), "gemv_bf16 M=%d [%d,%d] %.*s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_dequant_and_quantize(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt) {
    const int rows = 32;
    const int cols = 512;
    const DenseMat w = make_dense(rng, rows, cols, fmt, 0.05);
    DeviceArray<uint16_t> out(static_cast<std::size_t>(rows) * cols);
    dense::dequant_rows(w.desc(), out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::vector<double> rnd(got.size());
    for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
    char what[64];
    std::snprintf(what, sizeof(what), "dequant_rows %.*s",
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    bool ok = OracleCheck{what, 1.0 / 128.0, 1e-5, 0.01}(got, w.ref_vals, &rnd);

    if (fmt == weights::DenseFormat::fp8) {
        const std::vector<float> src = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, 0.04);
        DeviceArray<uint16_t> dsrc(to_bf16(src));
        DeviceArray<uint8_t> dq(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> ds(rows);
        dense::quantize_fp8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        ctx.sync();
        const auto gq = dq.download();
        const auto gs = ds.download();
        std::size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + c]));
            const float sc = amax / 448.0f;
            if (gs[r] != sc) ++bad;
            for (int c = 0; c < cols; ++c) {
                const uint8_t want = sc > 0.0f ? f32_to_e4m3(src[static_cast<std::size_t>(r) * cols + c] / sc) : 0;
                if (gq[static_cast<std::size_t>(r) * cols + c] != want) ++bad;
            }
        }
        std::printf("%s quantize_fp8_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    } else if (fmt == weights::DenseFormat::int8) {
        const std::vector<float> src = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, 0.04);
        DeviceArray<uint16_t> dsrc(to_bf16(src));
        DeviceArray<uint8_t> dq(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> ds(rows);
        dense::quantize_int8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        ctx.sync();
        const auto gq = dq.download();
        const auto gs = ds.download();
        std::size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + c]));
            const float sc = amax / 127.0f;
            if (gs[r] != sc) ++bad;
            for (int c = 0; c < cols; c += 4) {
                int want[4];
                for (int j = 0; j < 4; ++j) {
                    want[j] = sc > 0.0f ? static_cast<int>(std::clamp(
                                              std::nearbyint(src[static_cast<std::size_t>(r) * cols + c + j] / sc),
                                              -127.0f, 127.0f))
                                        : 0;
                }
                uint8_t packed[4];
                pack_int8_sm(want, packed);
                for (int j = 0; j < 4; ++j) {
                    if (gq[static_cast<std::size_t>(r) * cols + c + j] != packed[j]) ++bad;
                }
            }
        }
        std::printf("%s quantize_int8_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    }
    return ok;
}

bool test_dequant_fp8_rows(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt) {
    constexpr int k_rows = 70;
    constexpr int k_cols = 512;
    const DenseMat w = make_dense(rng, k_rows, k_cols, fmt, 0.05);
    const weights::Dense wd = w.desc();

    DeviceArray<uint8_t> d_fp8(static_cast<std::size_t>(k_rows) * k_cols);
    DeviceArray<float> d_fp8_s(k_rows);
    dense::dequant_fp8_rows(wd, d_fp8.get(), d_fp8_s.get(), ctx.stream.get());
    ctx.sync();

    const auto h_fp8 = d_fp8.download();
    const auto h_fp8_s = d_fp8_s.download();

    std::vector<float> got_fp8(w.ref_vals.size());
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_cols + c;
            got_fp8[idx] = fp8_e4m3_to_f32(h_fp8[idx]) * h_fp8_s[r];
        }
    }
    char what_fp8[64];
    std::snprintf(what_fp8, sizeof(what_fp8), "dequant_fp8_rows %.*s",
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    return OracleCheck{what_fp8, 0.1, 0.06, 0.05}(got_fp8, w.ref_vals);
}

struct MixCase {
    int nb = 0;
    int q = 1;
    bool base = true;
    bool write = true;
    edit::AblationKind abl = edit::AblationKind::none;
    float abl_offset = 0.0f;
    float det_thresh = 0.0f;
    float steer_alpha = 0.0f;
    bool bf16 = true;
    bool f32 = false;
    bool partial = false;
    bool side = false;
};

bool test_mix(const GpuContext& ctx, Rng& rng, int m, const MixCase& c) {
    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    std::vector<std::vector<float>> blocks;
    std::vector<DeviceArray<float>> dblocks;
    for (int i = 0; i < c.nb; ++i) {
        blocks.push_back(randn(rng, n, rng.uniform(0.5, 2.5)));
        dblocks.emplace_back(blocks.back());
    }
    std::vector<uint64_t> ptr_bits(c.nb);
    for (int i = 0; i < c.nb; ++i) {
        const float* p = dblocks[i].get();
        std::memcpy(&ptr_bits[i], &p, sizeof(p));
    }
    DeviceArray<uint64_t> table(ptr_bits.empty() ? std::vector<uint64_t>{0} : ptr_bits);

    const std::vector<float> base = randn(rng, n, 1.0);
    const std::vector<float> write = randn(rng, n, 0.7);
    std::vector<float> r = randn(rng, k_h, 1.0);
    double rn = 0.0;
    for (float v : r) rn += static_cast<double>(v) * v;
    for (float& v : r) v = static_cast<float>(v / std::sqrt(rn));
    const std::vector<float> det = randn(rng, k_h, 0.05);
    const std::vector<float> steer = randn(rng, k_h, 0.4);
    const float abl_floor = (c.abl == edit::AblationKind::gated) ? 0.0f : std::numeric_limits<float>::lowest();
    const std::vector<float> params = {0.8f, c.abl_offset, abl_floor, c.det_thresh};

    const std::vector<float> q = randn(rng, static_cast<std::size_t>(c.q) * k_h, 0.05);
    std::vector<float> nw = randn(rng, static_cast<std::size_t>(c.q) * k_h, 0.1, 1.0);
    const std::vector<float> csrc = randn(rng, static_cast<std::size_t>(m) * 3 * k_h, 1.0);

    DeviceArray<float> dbase(base), dwrite(write), dr(r), ddet(det), dsteer(steer), dparams(params);
    DeviceArray<float> dq(q), dnw(nw), dpart(n), dof(static_cast<std::size_t>(c.q) * n);
    DeviceArray<float> dcsrc(csrc), dcdst(static_cast<std::size_t>(m) * 2 * 1024);
    DeviceArray<uint16_t> dob(static_cast<std::size_t>(c.q) * n), dnew16(static_cast<std::size_t>(m) * 2 * k_h),
        dcopy16(static_cast<std::size_t>(m) * 2 * k_h);

    dense::Mix args{};
    args.blocks = c.nb ? reinterpret_cast<const float* const*>(table.get()) : nullptr;
    args.nblocks = c.nb;
    args.base = c.base ? dbase.get() : nullptr;
    args.write = c.write ? dwrite.get() : nullptr;
    args.visit.ablation = c.abl;
    if (c.abl != edit::AblationKind::none) {
        args.visit.ablation_dir = dr.get();
        args.visit.ablation_params = dparams.get();
        if (c.abl == edit::AblationKind::detected) args.visit.ablation_detector = ddet.get();
    }
    if (c.steer_alpha != 0.0f) {
        args.visit.steer_vec = dsteer.get();
        args.visit.steer_alpha = c.steer_alpha;
    }
    args.partial_out = c.partial ? dpart.get() : nullptr;
    const bool skip = (c.nb == 0 && c.q == 1);
    args.queries = skip ? nullptr : dq.get();
    args.queries_count = c.q;
    args.norm_w = dnw.get();
    args.out_bf16 = c.bf16 ? dob.get() : nullptr;
    args.out_f32 = c.f32 ? dof.get() : nullptr;
    args.m = m;
    const bool copy_out = c.side && c.bf16 && c.q == 1;
    if (c.side) {
        args.new_bf16 = dnew16.get() + k_h;
        args.new_bf16_stride = 2 * k_h;
        if (copy_out) {
            args.out_copy = dcopy16.get();
            args.out_copy_stride = 2 * k_h;
        }
        args.copies[0] = dense::MixRowCopy{dcsrc.get() + 400, 3 * k_h, dcdst.get(), 1024, 1024};
        args.copies[1] = dense::MixRowCopy{dcsrc.get() + 4000, 3 * k_h,
                                           dcdst.get() + static_cast<std::size_t>(m) * 1024, 1024, 1024};
    }

    dense::mix(args, ctx.paths, ctx.stream.get());
    ctx.sync();

    std::vector<double> ref_nw(n), ref_f32(static_cast<std::size_t>(c.q) * n),
        ref_b(static_cast<std::size_t>(c.q) * n), ref_br(static_cast<std::size_t>(c.q) * n);
    for (int i = 0; i < m; ++i) {
        const float* y = &write[static_cast<std::size_t>(i) * k_h];
        double d = 0.0, dd = 0.0;
        for (int k = 0; k < k_h; ++k) {
            d += static_cast<double>(y[k]) * r[k];
            dd += static_cast<double>(y[k]) * det[k];
        }
        double coeff = 0.0;
        if (c.abl == edit::AblationKind::plain || c.abl == edit::AblationKind::gated) {
            coeff = params[0] * std::max(d - static_cast<double>(params[1]), static_cast<double>(params[2]));
        } else if (c.abl == edit::AblationKind::detected) {
            coeff = (dd > static_cast<double>(params[3]))
                        ? params[0] * std::max(d - static_cast<double>(params[1]), static_cast<double>(params[2]))
                        : 0.0;
        }
        for (int k = 0; k < k_h; ++k) {
            double v = c.base ? base[static_cast<std::size_t>(i) * k_h + k] : 0.0;
            if (c.write) {
                v += (c.abl != edit::AblationKind::none) ? (y[k] - coeff * r[k]) : y[k];
            }
            if (c.steer_alpha != 0.0f) v += static_cast<double>(c.steer_alpha) * steer[k];
            ref_nw[static_cast<std::size_t>(i) * k_h + k] = v;
        }
        std::vector<const double*> states;
        std::vector<std::vector<double>> blk(c.nb);
        for (int b = 0; b < c.nb; ++b) {
            blk[b].assign(blocks[b].begin() + static_cast<std::ptrdiff_t>(i) * k_h,
                          blocks[b].begin() + static_cast<std::ptrdiff_t>(i + 1) * k_h);
            states.push_back(blk[b].data());
        }
        states.push_back(&ref_nw[static_cast<std::size_t>(i) * k_h]);
        for (int j = 0; j < c.q; ++j) {
            std::vector<double> mixv(k_h, 0.0);
            if (skip) {
                for (int k = 0; k < k_h; ++k) mixv[k] = ref_nw[static_cast<std::size_t>(i) * k_h + k];
            } else {
                const int ns = static_cast<int>(states.size());
                std::vector<double> rinv(ns), lg(ns);
                double mx = -1e300;
                for (int s = 0; s < ns; ++s) {
                    double ss = 0.0, dq_sum = 0.0;
                    for (int k = 0; k < k_h; ++k) {
                        ss += states[s][k] * states[s][k];
                        dq_sum += static_cast<double>(q[static_cast<std::size_t>(j) * k_h + k]) * states[s][k];
                    }
                    rinv[s] = 1.0 / std::sqrt(ss / k_h + 1e-6);
                    lg[s] = dq_sum * rinv[s] / 48.0;
                    mx = std::max(mx, lg[s]);
                }
                double den = 0.0;
                for (double& l : lg) {
                    l = std::exp(l - mx);
                    den += l;
                }
                for (int k = 0; k < k_h; ++k) {
                    double ssum = 0.0;
                    for (int s = 0; s < ns; ++s) ssum += (lg[s] / den) * states[s][k] * rinv[s];
                    mixv[k] = ssum;
                }
            }
            double ss = 0.0;
            for (double v : mixv) ss += v * v;
            const double ri = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int k = 0; k < k_h; ++k) {
                const std::size_t o = (static_cast<std::size_t>(j) * m + i) * k_h + k;
                ref_f32[o] = mixv[k];
                ref_b[o] = mixv[k] * ri * nw[static_cast<std::size_t>(j) * k_h + k];
                ref_br[o] = rbf(ref_b[o]);
            }
        }
    }
    bool ok = true;
    if (c.partial) ok &= OracleCheck{"mix partial", 1e-5, 1e-5, 1.0}(dpart.download(), ref_nw);
    if (c.f32) ok &= OracleCheck{"mix f32", 1e-4, 1e-5, 1.0}(dof.download(), ref_f32);
    if (c.bf16) ok &= OracleCheck{"mix bf16", 1.0 / 128.0, 1e-5, 0.01}(bf16_download(dob), ref_b, &ref_br);
    if (c.side) {
        const auto gn = bf16_download(dnew16);
        const auto gc = bf16_download(dcopy16);
        const auto gb = bf16_download(dob);
        std::size_t bad = 0;
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < k_h; ++k) {
                if (gn[static_cast<std::size_t>(i) * 2 * k_h + k] != 0.0f) ++bad;
                if (copy_out && gc[static_cast<std::size_t>(i) * 2 * k_h + k] != gb[static_cast<std::size_t>(i) * k_h + k]) ++bad;
            }
        }
        const auto gd = dcdst.download();
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < 1024; ++k) {
                if (gd[static_cast<std::size_t>(i) * 1024 + k] != csrc[static_cast<std::size_t>(i) * 3 * k_h + 400 + k]) ++bad;
                if (gd[(static_cast<std::size_t>(m) + i) * 1024 + k] != csrc[static_cast<std::size_t>(i) * 3 * k_h + 4000 + k]) ++bad;
            }
        }
        ok &= (bad == 0);
    }
    return ok;
}

bool test_gates(const GpuContext& ctx, Rng& rng, int g_cnt, int m, bool h_shared) {
    const std::size_t n = static_cast<std::size_t>(g_cnt) * m * k_h;
    const std::vector<float> h = randn(rng, h_shared ? static_cast<std::size_t>(m) * k_h : n, 1.0);
    const std::vector<float> msg = randn(rng, n, 1.0);
    const std::vector<float> wd = randn_bf16(rng, static_cast<std::size_t>(g_cnt) * 64 * 2 * k_h, 0.02);
    const std::vector<float> wf = randn_bf16(rng, static_cast<std::size_t>(g_cnt) * k_h * 64, 0.1);
    const std::vector<float> wg = randn_bf16(rng, static_cast<std::size_t>(g_cnt) * k_h * 64, 0.1);
    const std::vector<float> nw = randn(rng, static_cast<std::size_t>(g_cnt) * k_h, 0.1, 1.0);

    DeviceArray<float> dh(h), dm(msg), dnw(nw), dof(n);
    DeviceArray<uint16_t> dwd(to_bf16(wd)), dwf(to_bf16(wf)), dwg(to_bf16(wg)), dob(n);
    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, 8);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));

    dense::Gates args{};
    args.h = dh.get();
    args.h_shared = h_shared;
    args.msg = dm.get();
    args.num_gates = g_cnt;
    args.m = m;
    args.w_down = dwd.get();
    args.w_forget = dwf.get();
    args.w_gain = dwg.get();
    args.norm_w = dnw.get();
    args.out_bf16 = dob.get();
    args.out_f32 = dof.get();
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    dense::gates(args, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto got_gated = dof.download();
    std::vector<double> gated(n), gated_ref(n), out(n), outr(n);
    for (int g = 0; g < g_cnt; ++g) {
        for (int i = 0; i < m; ++i) {
            const float* hv = &h[((h_shared ? 0 : static_cast<std::size_t>(g)) * m + i) * k_h];
            const float* mv = &msg[(static_cast<std::size_t>(g) * m + i) * k_h];
            double sh = 0.0, sm = 0.0;
            for (int k = 0; k < k_h; ++k) {
                sh += static_cast<double>(hv[k]) * hv[k];
                sm += static_cast<double>(mv[k]) * mv[k];
            }
            const double rh = 1.0 / std::sqrt(sh / k_h + 1e-6);
            const double rm = 1.0 / std::sqrt(sm / k_h + 1e-6);
            std::vector<double> xs(2 * k_h), xs_lo(2 * k_h), xs_hi(2 * k_h);
            std::vector<double> gd(64), gd_lo(64), gd_hi(64);
            for (int k = 0; k < k_h; ++k) {
                xs[k] = rbf(hv[k] * rh);
                std::tie(xs_lo[k], xs_hi[k]) = bf16_tie_pair(hv[k] * rh);
                xs[k_h + k] = rbf(mv[k] * rm);
                std::tie(xs_lo[k_h + k], xs_hi[k_h + k]) = bf16_tie_pair(mv[k] * rm);
            }
            for (int d = 0; d < 64; ++d) {
                double s = 0.0, s_lo = 0.0, s_hi = 0.0;
                for (int k = 0; k < 2 * k_h; ++k) {
                    const double w = static_cast<double>(wd[(static_cast<std::size_t>(g) * 64 + d) * 2 * k_h + k]);
                    s += w * xs[k];
                    s_lo += std::min(w * xs_lo[k], w * xs_hi[k]);
                    s_hi += std::max(w * xs_lo[k], w * xs_hi[k]);
                }
                gd[d] = rbf(s);
                gd_lo[d] = bf16_tie_pair(s_lo).first;
                gd_hi[d] = bf16_tie_pair(s_hi).second;
            }
            double ss = 0.0;
            for (int c = 0; c < k_h; ++c) {
                double df = 0.0, df_lo = 0.0, df_hi = 0.0;
                double dg = 0.0, dg_lo = 0.0, dg_hi = 0.0;
                for (int d = 0; d < 64; ++d) {
                    const double wfv = static_cast<double>(wf[(static_cast<std::size_t>(g) * k_h + c) * 64 + d]);
                    const double wgv = static_cast<double>(wg[(static_cast<std::size_t>(g) * k_h + c) * 64 + d]);
                    df += wfv * gd[d];
                    df_lo += std::min(wfv * gd_lo[d], wfv * gd_hi[d]);
                    df_hi += std::max(wfv * gd_lo[d], wfv * gd_hi[d]);
                    dg += wgv * gd[d];
                    dg_lo += std::min(wgv * gd_lo[d], wgv * gd_hi[d]);
                    dg_hi += std::max(wgv * gd_lo[d], wgv * gd_hi[d]);
                }
                const double v = (1.0 - std::tanh(df)) * hv[c] + std::tanh(dg) * mv[c];
                const double fh0 = (1.0 - std::tanh(df_lo)) * hv[c];
                const double fh1 = (1.0 - std::tanh(df_hi)) * hv[c];
                const double gm0 = std::tanh(dg_lo) * mv[c];
                const double gm1 = std::tanh(dg_hi) * mv[c];
                const double v_lo = std::min(fh0, fh1) + std::min(gm0, gm1);
                const double v_hi = std::max(fh0, fh1) + std::max(gm0, gm1);
                const std::size_t o = (static_cast<std::size_t>(g) * m + i) * k_h + c;
                gated[o] = v;
                gated_ref[o] = std::clamp(static_cast<double>(got_gated[o]), v_lo, v_hi);
                ss += v * v;
            }
            const double r = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int c = 0; c < k_h; ++c) {
                const std::size_t o = (static_cast<std::size_t>(g) * m + i) * k_h + c;
                out[o] = gated[o] * r * nw[static_cast<std::size_t>(g) * k_h + c];
                outr[o] = rbf(out[o]);
            }
        }
    }
    bool ok = OracleCheck{"gates gated", 2e-3, 2e-3, 1.0}(got_gated, gated_ref);
    ok &= OracleCheck{"gates out", 1.0 / 64.0, 4e-3, 0.05}(bf16_download(dob), out, &outr);
    return ok;
}

bool test_router_non_coop(const GpuContext& ctx, Rng& rng, int m, bool ties) {
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(seppia::models::inkling2::k_experts) * k_h, 0.02);
    std::vector<float> bias = randn(rng, seppia::models::inkling2::k_experts, 0.1);
    if (ties) {
        const int groups[2][4] = {{5, 40, 41, 127}, {0, 63, 64, 100}};
        for (int g = 0; g < 2; ++g) {
            for (int k = 1; k < 4; ++k) {
                std::copy_n(&w[static_cast<std::size_t>(groups[g][0]) * k_h], k_h,
                             &w[static_cast<std::size_t>(groups[g][k]) * k_h]);
                bias[groups[g][k]] = bias[groups[g][0]];
            }
        }
        for (int k = 0; k < 4; ++k) bias[groups[0][k]] = 2.0f;
        bias[50] = 2.5f;
        for (int k = 0; k < 4; ++k) bias[groups[1][k]] = 1.5f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w));
    DeviceArray<float> db(bias), wts(static_cast<std::size_t>(m) * seppia::models::inkling2::k_top_k);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * seppia::models::inkling2::k_top_k);

    gpu::Paths non_coop_paths = ctx.paths;
    non_coop_paths.gates_router = gpu::GatesRouterPath::non_coop;
    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, non_coop_paths, 8);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = db.get();
    args.idx = idx.get();
    args.wts = wts.get();
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    dense::router(args, ctx.facts, non_coop_paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> s(seppia::models::inkling2::k_experts), v(seppia::models::inkling2::k_experts);
        for (int e = 0; e < seppia::models::inkling2::k_experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < k_h; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * k_h + k]) *
                     x[static_cast<std::size_t>(i) * k_h + k];
            }
            s[e] = 1.0 / (1.0 + std::exp(-l));
            v[e] = s[e] + bias[e];
        }
        std::vector<int> order(seppia::models::inkling2::k_experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
        double sum = 0.0;
        for (int k = 0; k < seppia::models::inkling2::k_top_k; ++k) sum += s[order[k]];
        for (int k = 0; k < seppia::models::inkling2::k_top_k; ++k) {
            if (gi[static_cast<std::size_t>(i) * seppia::models::inkling2::k_top_k + k] != order[k]) ok = false;
            rw[static_cast<std::size_t>(i) * seppia::models::inkling2::k_top_k + k] = s[order[k]] / (sum + 1e-20) * 8.0;
        }
    }
    std::printf("%s router non_coop M=%d%s: ids %s\n", ok ? "PASS" : "FAIL", m,
                ties ? " ties" : "", ok ? "match" : "differ");
    return OracleCheck{"router weights", 1e-5, 1e-6, 1.0}(gw, rw) && ok;
}

bool test_router_softmax(const GpuContext& ctx, Rng& rng, int m, int hidden, int experts, int top_k,
                         bool ties) {
    std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * hidden, 0.5);
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(experts) * hidden, 0.05);
    if (ties) {
        std::fill(x.begin(), x.end(), 1.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        const int tie_ids[] = {0, 7, 31, 32, 33, 64, 128, 191, 255};
        for (int e : tie_ids) {
            if (e < experts) w[static_cast<std::size_t>(e) * hidden] = 2.0f;
        }
    }
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w));
    DeviceArray<float> wts(static_cast<std::size_t>(m) * top_k);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * top_k);

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, m, experts);
    const std::size_t scratch_bytes =
        std::max(wb.scratch_bytes, static_cast<std::size_t>(m) * experts * sizeof(float));
    DeviceArray<uint8_t> scratch(scratch_bytes);

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = nullptr;
    args.idx = idx.get();
    args.wts = wts.get();
    args.hidden = hidden;
    args.experts = experts;
    args.top_k = top_k;
    args.use_softmax = true;
    args.workspace = {scratch.get(), scratch.bytes(), nullptr, 0};
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> logits(experts);
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < hidden; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * hidden + k]) *
                     x[static_cast<std::size_t>(i) * hidden + k];
            }
            logits[e] = l;
            if (l > max_l) max_l = l;
        }
        std::vector<double> p(experts);
        double sum_p = 0.0;
        for (int e = 0; e < experts; ++e) {
            p[e] = std::exp(logits[e] - max_l);
            sum_p += p[e];
        }
        for (int e = 0; e < experts; ++e) p[e] /= sum_p;
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
        double top_sum = 0.0;
        for (int r = 0; r < top_k; ++r) top_sum += p[order[r]];
        for (int r = 0; r < top_k; ++r) {
            const std::size_t off = static_cast<std::size_t>(i) * top_k + r;
            if (gi[off] != order[r]) ok = false;
            rw[off] = p[order[r]] / top_sum;
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "router softmax M=%d E=%d K=%d topk=%d%s", m, experts, hidden,
                  top_k, ties ? " ties" : "");
    std::printf("%s %s: ids %s\n", ok ? "PASS" : "FAIL", what, ok ? "match" : "differ");
    return OracleCheck{what, 1e-4, 1e-5, 1.0}(gw, rw) && ok;
}

DenseMat make_q8_split_dense(Rng& rng, int rows, int cols, double sd) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = weights::DenseFormat::q8_0;
    m.ref_vals.resize(static_cast<std::size_t>(rows) * cols);
    const std::size_t n_blk = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
    std::vector<uint8_t> qs(static_cast<std::size_t>(rows) * cols);
    std::vector<uint8_t> ds(n_blk * 2);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            const std::size_t gb = static_cast<std::size_t>(r) * (cols / 32) + b;
            const uint16_t dh = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            const float df = f16_to_f32(dh);
            std::memcpy(ds.data() + gb * 2, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                qs[gb * 32 + j] = static_cast<uint8_t>(q);
                m.ref_vals[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                    static_cast<double>(q) * static_cast<double>(df);
            }
        }
    }
    m.data.emplace(qs);
    m.scales.emplace(ds);
    return m;
}

bool test_q8_split_plane(const GpuContext& ctx, Rng& rng, int m, int rows, int k) {
    const DenseMat w = make_q8_split_dense(rng, rows, k, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);

    dense::gemv_bf16(dx.get(), m, k, w.desc(), out_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out_bf16);
    std::vector<double> ref(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<std::size_t>(i) * rows + r] =
                w.dot(r, &x[static_cast<std::size_t>(i) * k]);
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "q8_0 split-plane M=%d [%d,%d]", m, rows, k);
    bool ok = true;
    if (got.size() >= 8) {
        ok &= check_dp4a_parity(what, got, ref);
    } else {
        const auto raw_qs = w.data->download();
        const auto raw_ds = w.scales->download();
        const std::size_t n_blk =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 32);
        std::vector<uint8_t> packed(n_blk * 34);
        for (std::size_t b = 0; b < n_blk; ++b) {
            std::memcpy(packed.data() + b * 34, raw_ds.data() + b * 2, 2);
            std::memcpy(packed.data() + b * 34 + 2, raw_qs.data() + b * 32, 32);
        }
        DeviceArray<uint8_t> d_raw(packed);
        weights::Dense w_raw{d_raw.get(), nullptr, nullptr, nullptr, rows, k, 0,
                             weights::DenseFormat::q8_0};
        DeviceArray<uint16_t> out_raw(static_cast<std::size_t>(m) * rows);
        dense::gemv_bf16(dx.get(), m, k, w_raw, out_raw.get(), ctx.facts, ctx.paths,
                         ctx.stream.get());
        ctx.sync();
        const auto got_raw = bf16_download(out_raw);
        std::vector<double> raw_d(got_raw.begin(), got_raw.end());
        ok &= OracleCheck{what, 1.0 / 128.0, 1e-4, 1.0}(got, raw_d);
    }

    if (m == 1 && rows <= 256) {
        DeviceArray<uint16_t> dq_out(static_cast<std::size_t>(rows) * k);
        dense::dequant_rows(w.desc(), dq_out.get(), ctx.stream.get());
        ctx.sync();
        const auto dq = bf16_download(dq_out);
        std::vector<double> rnd(dq.size());
        for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
        ok &= OracleCheck{"q8_0 split dequant_rows", 1.0 / 128.0, 1e-5, 0.01}(dq, w.ref_vals, &rnd);
    }
    return ok;
}

bool check_q8_exact_parity(const char* what, const std::vector<float>& got,
                           const std::vector<float>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    bool finite_ok = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) finite_ok = false;
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        if (d > max_abs) max_abs = d;
    }
    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const bool ok = finite_ok && (max_abs < 1e-3) && (rel_l2 < 1e-4);
    std::printf("%s %s: n=%zu max_abs=%.6g rel_l2=%.6g\n", ok ? "PASS" : "FAIL", what, got.size(),
                max_abs, rel_l2);
    return ok;
}

std::vector<float> ref_q8_split_small_k(const std::vector<uint8_t>& w_qs,
                                        const std::vector<uint8_t>& w_ds, int rows, int cols,
                                        const std::vector<float>& x, int m) {
    const int k_blks = cols / 32;
    const int k_lanes_per_row = cols / 16;
    const int k_ws = k_blks / 4;
    std::vector<int8_t> xq(static_cast<std::size_t>(m) * cols);
    std::vector<float> xd(static_cast<std::size_t>(m) * k_blks);
    for (int i = 0; i < m; ++i) {
        for (int b = 0; b < k_blks; ++b) {
            const float* xb = &x[static_cast<std::size_t>(i) * cols + b * 32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xd[static_cast<std::size_t>(i) * k_blks + b] = d;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(xb[j] * inv_d)), -127, 127);
                xq[static_cast<std::size_t>(i) * cols + b * 32 + j] = static_cast<int8_t>(q);
            }
        }
    }
    std::vector<float> out(static_cast<std::size_t>(m) * rows);
    std::vector<float> wd(static_cast<std::size_t>(k_blks));
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < k_blks; ++b) {
            uint16_t dh = 0;
            std::memcpy(&dh, w_ds.data() + (static_cast<std::size_t>(r) * k_blks + b) * 2, 2);
            wd[static_cast<std::size_t>(b)] = f16_to_f32(dh);
        }
        const uint8_t* wr = w_qs.data() + static_cast<std::size_t>(r) * cols;
        for (int i = 0; i < m; ++i) {
            const int8_t* xr = &xq[static_cast<std::size_t>(i) * cols];
            float sum = 0.0f;
            if (m <= 2) {
                float lanes[32];
                for (int lane = 0; lane < k_lanes_per_row; ++lane) {
                    const int sb = lane >> 1;
                    const int half = lane & 1;
                    int32_t dp = 0;
                    for (int j = 0; j < 16; ++j) {
                        const int off = sb * 32 + half * 16 + j;
                        dp += static_cast<int32_t>(static_cast<int8_t>(wr[off])) *
                              static_cast<int32_t>(xr[off]);
                    }
                    lanes[lane] =
                        wd[static_cast<std::size_t>(sb)] *
                        xd[static_cast<std::size_t>(i) * k_blks + sb] * static_cast<float>(dp);
                }
                for (int stride = k_lanes_per_row / 2; stride > 0; stride >>= 1) {
                    for (int l = 0; l < stride; ++l) lanes[l] += lanes[l + stride];
                }
                sum = lanes[0];
            } else {
                float wsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int warp = 0; warp < 4; ++warp) {
                    float acc = 0.0f;
                    for (int ws = 0; ws < k_ws; ++ws) {
                        const int sb = warp * k_ws + ws;
                        int32_t dp = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int off = sb * 32 + j;
                            dp += static_cast<int32_t>(static_cast<int8_t>(wr[off])) *
                                  static_cast<int32_t>(xr[off]);
                        }
                        acc = std::fma(wd[static_cast<std::size_t>(sb)] *
                                           xd[static_cast<std::size_t>(i) * k_blks + sb],
                                       static_cast<float>(dp), acc);
                    }
                    wsum[warp] = acc;
                }
                sum = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            }
            out[static_cast<std::size_t>(i) * rows + r] = round_bf16_f32(sum);
        }
    }
    return out;
}

bool test_q8_split_small_k_inline(const GpuContext& ctx, Rng& rng) {
    bool ok = true;

    constexpr int k_sent_m = 8;
    constexpr int k_sent_cols = 2048;
    constexpr int k_sent_rows = 256;
    const DenseMat w_sent = make_q8_split_dense(rng, k_sent_rows, k_sent_cols, 0.04);
    const std::vector<float> x_sent =
        randn_bf16(rng, static_cast<std::size_t>(k_sent_m) * k_sent_cols, 1.0);
    DeviceArray<uint16_t> dx_sent(to_bf16(x_sent));
    dense::prepare_q8_1(dx_sent.get(), k_sent_m, k_sent_cols, true, ctx.stream.get());
    ctx.sync();

    const dense::Q8Scratch q8 = dense::q8_1_scratch();
    constexpr std::size_t k_sent_blocks =
        static_cast<std::size_t>(k_sent_m) * static_cast<std::size_t>(k_sent_cols / 32);
    std::vector<int32_t> qs_before(k_sent_blocks * 8);
    std::vector<float> ds_before(k_sent_blocks * 2);
    CUDA_CHECK(cudaMemcpy(qs_before.data(), q8.qs, qs_before.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ds_before.data(), q8.ds, ds_before.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    for (const int cols : {128, 256, 512}) {
        for (const int rows : {2048, 2035}) {
            const DenseMat w = make_q8_split_dense(rng, rows, cols, 0.04);
            const auto w_qs = w.data->download();
            const auto w_ds = w.scales->download();
            const weights::Dense wd = w.desc();

            SEPPIA_TEST_CHECK(!dense::supports_inline_small_k_q8_split(wd, 0));
            SEPPIA_TEST_CHECK(
                !dense::supports_inline_small_k_q8_split(wd, dense::k_max_batched_decode_m + 1));
            SEPPIA_TEST_CHECK(!dense::supports_inline_small_k_q8_split(w_sent.desc(), 4));
            weights::Dense w_packed = wd;
            w_packed.scales = nullptr;
            SEPPIA_TEST_CHECK(!dense::supports_inline_small_k_q8_split(w_packed, 4));

            const std::vector<int> ms = (rows == 2048)
                                            ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 12}
                                            : std::vector<int>{1, 2, 3, 7, 8, 11};
            for (int m : ms) {
                SEPPIA_TEST_CHECK(dense::supports_inline_small_k_q8_split(wd, m));
                const std::vector<float> x =
                    randn_bf16(rng, static_cast<std::size_t>(m) * cols, 1.0);
                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);
                DeviceArray<float> out_f32(static_cast<std::size_t>(m) * rows);

                dense::gemv_bf16(dx.get(), m, cols, wd, out_bf16.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
                dense::gemv_bf16(dx.get(), m, cols, wd, out_bf16.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
                dense::gemv(dx.get(), m, cols, wd, out_f32.get(), ctx.facts, ctx.paths,
                            ctx.stream.get());
                ctx.sync();

                const auto got_bf16 = bf16_download(out_bf16);
                const auto got_f32 = out_f32.download();
                ok &= (got_bf16 == got_f32);

                std::vector<double> ref_f64(got_bf16.size());
                for (int i = 0; i < m; ++i) {
                    for (int r = 0; r < rows; ++r) {
                        ref_f64[static_cast<std::size_t>(i) * rows + r] =
                            w.dot(r, &x[static_cast<std::size_t>(i) * cols]);
                    }
                }
                const auto ref_q8 = ref_q8_split_small_k(w_qs, w_ds, rows, cols, x, m);

                char what[96];
                std::snprintf(what, sizeof(what), "q8_split_small_k_inline M=%d [%d,%d] f64", m,
                              rows, cols);
                ok &= check_dp4a_parity(what, got_bf16, ref_f64);
                std::snprintf(what, sizeof(what), "q8_split_small_k_inline M=%d [%d,%d] q8", m,
                              rows, cols);
                ok &= check_q8_exact_parity(what, got_bf16, ref_q8);
            }

            if (rows == 2048) {
                constexpr int k_zm = 5;
                const std::vector<float> xz(static_cast<std::size_t>(k_zm) * cols, 0.0f);
                DeviceArray<uint16_t> dxz(to_bf16(xz));
                DeviceArray<uint16_t> outz(static_cast<std::size_t>(k_zm) * rows);
                dense::gemv_bf16(dxz.get(), k_zm, cols, wd, outz.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
                ctx.sync();
                const auto gotz = bf16_download(outz);
                for (float v : gotz) ok &= (v == 0.0f);
            }
        }
    }

    std::vector<int32_t> qs_after(qs_before.size());
    std::vector<float> ds_after(ds_before.size());
    CUDA_CHECK(cudaMemcpy(qs_after.data(), q8.qs, qs_after.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ds_after.data(), q8.ds, ds_after.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    const bool scratch_untouched =
        (std::memcmp(qs_after.data(), qs_before.data(), qs_before.size() * sizeof(int32_t)) == 0) &&
        (std::memcmp(ds_after.data(), ds_before.data(), ds_before.size() * sizeof(float)) == 0);
    std::printf("%s q8_split_small_k_inline q8_scratch untouched\n",
                scratch_untouched ? "PASS" : "FAIL");
    ok &= scratch_untouched;

    DeviceArray<uint16_t> out_sent(static_cast<std::size_t>(k_sent_m) * k_sent_rows);
    dense::gemv_bf16_prepared(dx_sent.get(), k_sent_m, k_sent_cols, w_sent.desc(), out_sent.get(),
                              ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got_sent = bf16_download(out_sent);
    std::vector<double> ref_sent(got_sent.size());
    for (int i = 0; i < k_sent_m; ++i) {
        for (int r = 0; r < k_sent_rows; ++r) {
            ref_sent[static_cast<std::size_t>(i) * k_sent_rows + r] =
                w_sent.dot(r, &x_sent[static_cast<std::size_t>(i) * k_sent_cols]);
        }
    }
    ok &= check_dp4a_parity("q8_split_k512_inline post-sentinel gemv_bf16_prepared", got_sent,
                            ref_sent);
    return ok;
}

bool test_q8_split_mma_pipelined(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    auto run_shape = [&](int rows, int cols, const std::vector<int>& ms,
                         const gpu::Facts& facts, const char* tag) {
        const DenseMat w = make_q8_split_dense(rng, rows, cols, 0.04);
        const weights::Dense wd = w.desc();
        for (int m : ms) {
            const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 1.0);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);
            dense::gemv_bf16(dx.get(), m, cols, wd, out_bf16.get(), facts, ctx.paths,
                             ctx.stream.get());
            ctx.sync();
            const auto got = bf16_download(out_bf16);
            std::vector<double> ref(got.size());
            for (int i = 0; i < m; ++i) {
                for (int r = 0; r < rows; ++r) {
                    ref[static_cast<std::size_t>(i) * rows + r] =
                        w.dot(r, &x[static_cast<std::size_t>(i) * cols]);
                }
            }
            char what[112];
            std::snprintf(what, sizeof(what), "q8_split_mma_2stage %s M=%d [%d,%d]", tag, m, rows,
                          cols);
            ok &= check_dp4a_parity(what, got, ref);
        }
    };

    gpu::Facts facts_sm80 = ctx.facts;
    facts_sm80.sms = 108;
    run_shape(2048, 4096, {2, 4, 7, 8}, ctx.facts, "native");
    run_shape(2048, 4096, {4, 7, 8}, facts_sm80, "splitk2_sm80");
    run_shape(8192, 2048, {2, 4, 7, 8}, ctx.facts, "native");
    run_shape(12288, 2048, {2, 4, 7, 8}, ctx.facts, "native");
    run_shape(1024, 1536, {4, 7, 8}, ctx.facts, "odd3chunks");
    run_shape(256, 4096, {4, 7, 8}, ctx.facts, "splitk8_1chunk");
    run_shape(256, 6144, {4, 8}, ctx.facts, "splitk8_mixed12");

    const DenseMat w_1c = make_q8_split_dense(rng, 1024, 512, 0.04);
    for (int m : {4, 8}) {
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * 512, 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * 1024);
        dense::prepare_q8_1(dx.get(), m, 512, false, ctx.stream.get());
        dense::gemv_bf16_prepared(dx.get(), m, 512, w_1c.desc(), out.get(), ctx.facts, ctx.paths,
                                  ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(out);
        std::vector<double> ref(got.size());
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < 1024; ++r) {
                ref[static_cast<std::size_t>(i) * 1024 + r] =
                    w_1c.dot(r, &x[static_cast<std::size_t>(i) * 512]);
            }
        }
        char what[96];
        std::snprintf(what, sizeof(what), "q8_split_mma_2stage prepared_1chunk M=%d [1024,512]", m);
        ok &= check_dp4a_parity(what, got, ref);
    }
    return ok;
}

bool test_router_softmax_fused(const GpuContext& ctx, Rng& rng, int m, bool ties, bool with_extra) {
    constexpr int k_hidden = 2048;
    constexpr int k_experts = 256;
    constexpr int k_topk = 8;
    std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 0.5);
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(k_experts) * k_hidden, 0.05);
    std::vector<float> ew = randn_bf16(rng, static_cast<std::size_t>(k_hidden), 0.05);
    if (ties) {
        std::fill(x.begin(), x.end(), 1.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        const int tie_ids[] = {0, 7, 31, 32, 33, 64, 128, 191, 255};
        for (int e : tie_ids) w[static_cast<std::size_t>(e) * k_hidden] = 2.0f;
    }
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w)), dew(to_bf16(ew));
    DeviceArray<uint16_t> dex(static_cast<std::size_t>(m));
    DeviceArray<float> wts(static_cast<std::size_t>(m) * k_topk);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * k_topk);

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, m, k_experts);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = nullptr;
    args.idx = idx.get();
    args.wts = wts.get();
    args.hidden = k_hidden;
    args.experts = k_experts;
    args.top_k = k_topk;
    args.use_softmax = true;
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    if (with_extra) {
        args.extra_row_w_bf16 = dew.get();
        args.extra_row_out_bf16 = dex.get();
    }
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> logits(k_experts);
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < k_experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < k_hidden; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * k_hidden + k]) *
                     x[static_cast<std::size_t>(i) * k_hidden + k];
            }
            logits[e] = l;
            if (l > max_l) max_l = l;
        }
        std::vector<int> order(k_experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return logits[a] > logits[b]; });
        double top_sum = 0.0;
        double top_e[k_topk];
        for (int r = 0; r < k_topk; ++r) {
            top_e[r] = std::exp(logits[order[r]] - logits[order[0]]);
            top_sum += top_e[r];
        }
        for (int r = 0; r < k_topk; ++r) {
            const std::size_t off = static_cast<std::size_t>(i) * k_topk + r;
            if (gi[off] != order[r]) ok = false;
            rw[off] = top_e[r] / top_sum;
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "router_softmax_256_fused M=%d%s%s", m, ties ? " ties" : "",
                  with_extra ? " +extra" : "");
    std::printf("%s %s: ids %s\n", ok ? "PASS" : "FAIL", what, ok ? "match" : "differ");
    ok &= OracleCheck{what, 1e-4, 1e-5, 1.0}(gw, rw);
    if (with_extra) {
        const auto gex = bf16_download(dex);
        std::vector<double> rex(static_cast<std::size_t>(m)), rnd(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int k = 0; k < k_hidden; ++k) {
                s += static_cast<double>(ew[static_cast<std::size_t>(k)]) *
                     x[static_cast<std::size_t>(i) * k_hidden + k];
            }
            rex[static_cast<std::size_t>(i)] = s;
            rnd[static_cast<std::size_t>(i)] = rbf(s);
        }
        ok &= OracleCheck{"router extra row", 1.0 / 64.0, 2e-5, 0.02}(gex, rex, &rnd);
    }
    return ok;
}

bool test_gemv_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int k) {
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    dense::prepare_q8_1(dx.get(), m, k, true, ctx.stream.get());

    bool ok = true;
    auto check_mat = [&](const DenseMat& w, const char* tag) {
        DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * w.rows);
        dense::gemv_bf16_prepared(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths,
                                  ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(out);
        std::vector<double> ref(got.size()), rnd(got.size());
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < w.rows; ++r) {
                const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
                ref[static_cast<std::size_t>(i) * w.rows + r] = v;
                rnd[static_cast<std::size_t>(i) * w.rows + r] = rbf(v);
            }
        }
        if (w.fmt == weights::DenseFormat::bf16) {
            ok &= OracleCheck{tag, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
        } else {
            ok &= check_dp4a_parity(tag, got, ref);
        }
    };

    check_mat(make_q8_split_dense(rng, 512, k, 0.04), "gemv_bf16_prepared q8_0_split");
    check_mat(make_dense(rng, 256, k, weights::DenseFormat::q4_k, 0.04), "gemv_bf16_prepared q4_k");
    check_mat(make_dense(rng, 512, k, weights::DenseFormat::q5_k, 0.04), "gemv_bf16_prepared q5_k");
    check_mat(make_dense(rng, 640, k, weights::DenseFormat::q6_k, 0.04), "gemv_bf16_prepared q6_k");
    check_mat(make_dense(rng, 256, k, weights::DenseFormat::iq4_xs, 0.04),
              "gemv_bf16_prepared iq4_xs");
    check_mat(make_dense(rng, 64, k, weights::DenseFormat::bf16, 0.04),
              "gemv_bf16_prepared bf16_fallback");
    return ok;
}

bool test_gemv_swiglu_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int rows, int k,
                                    weights::DenseFormat fmt, bool split_q8 = false) {
    const DenseMat wg =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat wu =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * rows);

    SEPPIA_TEST_CHECK(dense::supports_gemv_swiglu(wg.desc(), wu.desc(), m));
    dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get());
    dense::gemv_swiglu_bf16_prepared(dx.get(), m, k, wg.desc(), wu.desc(), out.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    DeviceArray<float> g_f32(static_cast<std::size_t>(m) * rows);
    DeviceArray<float> u_f32(static_cast<std::size_t>(m) * rows);
    dense::gemv(dx.get(), m, k, wg.desc(), g_f32.get(), ctx.facts, ctx.paths, ctx.stream.get());
    dense::gemv(dx.get(), m, k, wu.desc(), u_f32.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto gv = g_f32.download();
    const auto uv = u_f32.download();
    std::vector<double> sep_ref(got.size());
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const std::size_t idx = static_cast<std::size_t>(i) * rows + r;
            const double sg = gv[idx];
            const double su = uv[idx];
            sep_ref[idx] = (sg / (1.0 + std::exp(-sg))) * su;
            const double g = wg.dot(r, &x[static_cast<std::size_t>(i) * k]);
            const double u = wu.dot(r, &x[static_cast<std::size_t>(i) * k]);
            const double rv = (g / (1.0 + std::exp(-g))) * u;
            const double d = static_cast<double>(got[idx]) - rv;
            err2 += d * d;
            ref2 += rv * rv;
        }
    }
    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    char what[96];
    std::snprintf(what, sizeof(what), "gemv_swiglu_bf16_prepared M=%d [%d,%d] %.*s%s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                  split_q8 ? "_split" : "");
    double sep_err2 = 0.0, sep_ref2 = 0.0;
    for (std::size_t idx = 0; idx < got.size(); ++idx) {
        const double d = static_cast<double>(got[idx]) - sep_ref[idx];
        sep_err2 += d * d;
        sep_ref2 += sep_ref[idx] * sep_ref[idx];
    }
    const double sep_rel_l2 = sep_ref2 > 0.0 ? std::sqrt(sep_err2 / sep_ref2) : std::sqrt(sep_err2);
    const bool ok = (sep_rel_l2 < 1.0e-2) && (rel_l2 < 2.0e-2);
    std::printf("%s %s: sep_rel_l2=%.5f f64_rel_l2=%.5f\n", ok ? "PASS" : "FAIL", what,
                sep_rel_l2, rel_l2);
    return ok;
}

bool test_router_softmax_fused_alternating_m(const GpuContext& ctx, Rng& rng) {
    constexpr int k_hidden = 2048;
    constexpr int k_experts = 256;
    constexpr int k_topk = 8;

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, 8, k_experts);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));

    bool ok = true;
    const int seq[] = {1, 8, 2, 6, 4, 8, 1, 5, 8};
    for (int step = 0; step < static_cast<int>(sizeof(seq) / sizeof(seq[0])); ++step) {
        const int m = seq[step];
        const bool with_extra = (step & 1) != 0;
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 0.5);
        const std::vector<float> w =
            randn_bf16(rng, static_cast<std::size_t>(k_experts) * k_hidden, 0.05);
        const std::vector<float> ew = randn_bf16(rng, static_cast<std::size_t>(k_hidden), 0.05);
        DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w)), dew(to_bf16(ew));
        DeviceArray<uint16_t> dex(static_cast<std::size_t>(m));
        DeviceArray<float> wts(static_cast<std::size_t>(m) * k_topk);
        DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * k_topk);

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = m;
        args.w_bf16 = dw.get();
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = k_hidden;
        args.experts = k_experts;
        args.top_k = k_topk;
        args.use_softmax = true;
        args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
        if (with_extra) {
            args.extra_row_w_bf16 = dew.get();
            args.extra_row_out_bf16 = dex.get();
        }
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto gi = idx.download();
        const auto gw = wts.download();
        std::vector<double> rw(gw.size());
        for (int i = 0; i < m; ++i) {
            std::vector<double> logits(k_experts);
            for (int e = 0; e < k_experts; ++e) {
                double l = 0.0;
                for (int k = 0; k < k_hidden; ++k) {
                    l += static_cast<double>(w[static_cast<std::size_t>(e) * k_hidden + k]) *
                         x[static_cast<std::size_t>(i) * k_hidden + k];
                }
                logits[e] = l;
            }
            std::vector<int> order(k_experts);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return logits[a] > logits[b]; });
            double top_sum = 0.0;
            double top_e[k_topk];
            for (int r = 0; r < k_topk; ++r) {
                top_e[r] = std::exp(logits[order[r]] - logits[order[0]]);
                top_sum += top_e[r];
            }
            for (int r = 0; r < k_topk; ++r) {
                const std::size_t off = static_cast<std::size_t>(i) * k_topk + r;
                if (gi[off] != order[r]) ok = false;
                rw[off] = top_e[r] / top_sum;
            }
        }
        ok &= OracleCheck{"router_fused_alt_m", 1e-4, 1e-5, 1.0}(gw, rw);
    }

    {
        std::vector<uint16_t> x_raw(static_cast<std::size_t>(3) * k_hidden, 0x3F80u);
        std::vector<uint16_t> w_raw(static_cast<std::size_t>(k_experts) * k_hidden, 0x0000u);
        x_raw[0] = 0x7FC0u;
        x_raw[static_cast<std::size_t>(1) * k_hidden] = 0x7F80u;
        x_raw[static_cast<std::size_t>(2) * k_hidden] = 0xFF80u;
        w_raw[0] = 0x3F80u;
        w_raw[static_cast<std::size_t>(5) * k_hidden] = 0x3F80u;
        w_raw[static_cast<std::size_t>(17) * k_hidden] = 0x3F80u;
        DeviceArray<uint16_t> dx(x_raw), dw(w_raw);
        DeviceArray<float> wts(static_cast<std::size_t>(3) * k_topk);
        DeviceArray<int32_t> idx(static_cast<std::size_t>(3) * k_topk);

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = 3;
        args.w_bf16 = dw.get();
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = k_hidden;
        args.experts = k_experts;
        args.top_k = k_topk;
        args.use_softmax = true;
        args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto gi = idx.download();
        const auto gw = wts.download();
        for (int i = 0; i < 3; ++i) {
            for (int r = 0; r < k_topk; ++r) {
                const std::size_t off = static_cast<std::size_t>(i) * k_topk + r;
                ok &= (gi[off] >= 0 && gi[off] < k_experts);
                ok &= std::isfinite(gw[off]);
                for (int r2 = r + 1; r2 < k_topk; ++r2) {
                    ok &= (gi[off] != gi[static_cast<std::size_t>(i) * k_topk + r2]);
                }
            }
        }
    }

    {
        constexpr int k_gh = 256;
        constexpr int k_ge = 37;
        constexpr int k_gk = 4;
        std::vector<uint16_t> x_raw(static_cast<std::size_t>(3) * k_gh, 0x3F80u);
        std::vector<uint16_t> w_raw(static_cast<std::size_t>(k_ge) * k_gh, 0x0000u);
        x_raw[0] = 0x7FC0u;
        x_raw[static_cast<std::size_t>(1) * k_gh] = 0x7F80u;
        x_raw[static_cast<std::size_t>(2) * k_gh] = 0xFF80u;
        w_raw[0] = 0x3F80u;
        w_raw[static_cast<std::size_t>(9) * k_gh] = 0x3F80u;
        DeviceArray<uint16_t> dx(x_raw), dw(w_raw);
        DeviceArray<float> wts(static_cast<std::size_t>(3) * k_gk);
        DeviceArray<int32_t> idx(static_cast<std::size_t>(3) * k_gk);

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = 3;
        args.w_bf16 = dw.get();
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = k_gh;
        args.experts = k_ge;
        args.top_k = k_gk;
        args.use_softmax = true;
        args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto gi = idx.download();
        const auto gw = wts.download();
        for (int i = 0; i < 3; ++i) {
            for (int r = 0; r < k_gk; ++r) {
                const std::size_t off = static_cast<std::size_t>(i) * k_gk + r;
                ok &= (gi[off] >= 0 && gi[off] < k_ge);
                ok &= std::isfinite(gw[off]);
                for (int r2 = r + 1; r2 < k_gk; ++r2) {
                    ok &= (gi[off] != gi[static_cast<std::size_t>(i) * k_gk + r2]);
                }
            }
        }
    }

    std::printf("%s router_softmax_256_fused alternating M=1..8 & non-finite safety\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_splitk_gemv_back_to_back_stress(const GpuContext& ctx, Rng& rng) {
    constexpr int k_iters = 12;
    constexpr int k_m = 8;
    bool ok = true;

    {
        constexpr int k_rows = 256;
        constexpr int k_cols = 4096;
        std::vector<DenseMat> ws;
        std::vector<std::vector<float>> xs;
        std::vector<DeviceArray<uint16_t>> dxs;
        std::vector<DeviceArray<uint16_t>> outs;
        ws.reserve(k_iters);
        xs.reserve(k_iters);
        dxs.reserve(k_iters);
        outs.reserve(k_iters);
        for (int it = 0; it < k_iters; ++it) {
            ws.push_back(make_q8_split_dense(rng, k_rows, k_cols, 0.04));
            xs.push_back(randn_bf16(rng, static_cast<std::size_t>(k_m) * k_cols, 1.0));
            dxs.emplace_back(to_bf16(xs.back()));
            outs.emplace_back(static_cast<std::size_t>(k_m) * k_rows);
        }
        for (int it = 0; it < k_iters; ++it) {
            dense::gemv_bf16(dxs[it].get(), k_m, k_cols, ws[it].desc(), outs[it].get(), ctx.facts,
                             ctx.paths, ctx.stream.get());
        }
        ctx.sync();
        for (int it = 0; it < k_iters; ++it) {
            const auto got = bf16_download(outs[it]);
            std::vector<double> ref(got.size());
            for (int i = 0; i < k_m; ++i) {
                for (int r = 0; r < k_rows; ++r) {
                    ref[static_cast<std::size_t>(i) * k_rows + r] =
                        ws[it].dot(r, &xs[it][static_cast<std::size_t>(i) * k_cols]);
                }
            }
            ok &= check_dp4a_parity("splitk q8_0 stress", got, ref);
        }
    }

    for (const int k_cols : {2048, 4096}) {
        const int k_rows = (k_cols == 2048) ? 512 : 256;
        std::vector<DenseMat> wgs, wus;
        std::vector<std::vector<float>> xs;
        std::vector<DeviceArray<uint16_t>> dxs, outs;
        wgs.reserve(k_iters);
        wus.reserve(k_iters);
        xs.reserve(k_iters);
        dxs.reserve(k_iters);
        outs.reserve(k_iters);
        for (int it = 0; it < k_iters; ++it) {
            wgs.push_back(make_q8_split_dense(rng, k_rows, k_cols, 0.04));
            wus.push_back(make_q8_split_dense(rng, k_rows, k_cols, 0.04));
            xs.push_back(randn_bf16(rng, static_cast<std::size_t>(k_m) * k_cols, 1.0));
            dxs.emplace_back(to_bf16(xs.back()));
            outs.emplace_back(static_cast<std::size_t>(k_m) * k_rows);
        }
        for (int it = 0; it < k_iters; ++it) {
            dense::prepare_q8_1(dxs[it].get(), k_m, k_cols, false, ctx.stream.get());
            dense::gemv_swiglu_bf16_prepared(dxs[it].get(), k_m, k_cols, wgs[it].desc(),
                                             wus[it].desc(), outs[it].get(), ctx.facts, ctx.paths,
                                             ctx.stream.get());
        }
        ctx.sync();
        for (int it = 0; it < k_iters; ++it) {
            const auto got = bf16_download(outs[it]);
            double err2 = 0.0, ref2 = 0.0;
            for (int i = 0; i < k_m; ++i) {
                for (int r = 0; r < k_rows; ++r) {
                    const std::size_t idx = static_cast<std::size_t>(i) * k_rows + r;
                    const double g = wgs[it].dot(r, &xs[it][static_cast<std::size_t>(i) * k_cols]);
                    const double u = wus[it].dot(r, &xs[it][static_cast<std::size_t>(i) * k_cols]);
                    const double rv = (g / (1.0 + std::exp(-g))) * u;
                    const double d = static_cast<double>(got[idx]) - rv;
                    err2 += d * d;
                    ref2 += rv * rv;
                }
            }
            const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
            ok &= (rel_l2 < 2.0e-2);
        }
    }

    {
        constexpr int k_rows = 256;
        constexpr int k_cols = 8192;
        std::vector<DenseMat> ws;
        std::vector<std::vector<float>> xs;
        std::vector<DeviceArray<uint16_t>> dxs, outs;
        ws.reserve(k_iters);
        xs.reserve(k_iters);
        dxs.reserve(k_iters);
        outs.reserve(k_iters);
        for (int it = 0; it < k_iters; ++it) {
            const auto fmt = (it & 1) ? weights::DenseFormat::int8 : weights::DenseFormat::bf16;
            ws.push_back(make_dense(rng, k_rows, k_cols, fmt, 0.02));
            xs.push_back(randn_bf16(rng, static_cast<std::size_t>(k_m) * k_cols, 0.5));
            dxs.emplace_back(to_bf16(xs.back()));
            outs.emplace_back(static_cast<std::size_t>(k_m) * k_rows);
        }
        for (int it = 0; it < k_iters; ++it) {
            dense::gemv_bf16(dxs[it].get(), k_m, k_cols, ws[it].desc(), outs[it].get(), ctx.facts,
                             ctx.paths, ctx.stream.get());
        }
        ctx.sync();
        for (int it = 0; it < k_iters; ++it) {
            const auto got = bf16_download(outs[it]);
            std::vector<double> ref(got.size()), rnd(got.size());
            for (int i = 0; i < k_m; ++i) {
                for (int r = 0; r < k_rows; ++r) {
                    const double v = ws[it].dot(r, &xs[it][static_cast<std::size_t>(i) * k_cols]);
                    ref[static_cast<std::size_t>(i) * k_rows + r] = v;
                    rnd[static_cast<std::size_t>(i) * k_rows + r] = rbf(v);
                }
            }
            const double tol = (ws[it].fmt == weights::DenseFormat::int8) ? (1.0 / 32.0) : (1.0 / 64.0);
            ok &= OracleCheck{"splitk grid_mma stress", tol, 2e-5, 0.02}(got, ref, &rnd);
        }
    }

    std::printf("%s splitk gemv back-to-back stress (q8_split + swiglu_q8_split + grid_splitk)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_w8a8_gemm(const GpuContext& ctx, Rng& rng) {
    if (ctx.facts.cc_major < 8) return true;
    bool ok = true;

    struct SmallCase {
        int m;
        int n;
        int k;
        int ldx;
        int ldw;
        int ldy;
        int force_sms;
    };
    const SmallCase small_cases[] = {
        {1, 1, 32, 32, 32, 1, 0},
        {17, 13, 96, 112, 112, 19, 0},
        {65, 129, 160, 160, 160, 136, 0},
        {128, 64, 256, 256, 256, 64, 1},
        {128, 260, 256, 256, 256, 260, 4},
        {256, 128, 256, 256, 256, 128, 4},
        {256, 256, 256, 256, 256, 256, 4},
        {137, 264, 320, 352, 336, 272, 4},
    };
    for (const SmallCase& tc : small_cases) {
        for (const bool sign_mag : {false, true}) {
            std::vector<int8_t> h_x(static_cast<std::size_t>(tc.m) * tc.ldx, 0);
            std::vector<int8_t> h_wi(static_cast<std::size_t>(tc.n) * tc.ldw, 0);
            std::vector<uint8_t> h_wr(static_cast<std::size_t>(tc.n) * tc.ldw, 0);
            std::vector<float> h_sx(static_cast<std::size_t>(tc.m));
            std::vector<float> h_sw(static_cast<std::size_t>(tc.n));
            for (int r = 0; r < tc.m; ++r) {
                h_sx[static_cast<std::size_t>(r)] = static_cast<float>(rng.uniform(0.01, 0.25));
                for (int c = 0; c < tc.k; ++c) {
                    h_x[static_cast<std::size_t>(r) * tc.ldx + c] =
                        static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                }
            }
            for (int r = 0; r < tc.n; ++r) {
                h_sw[static_cast<std::size_t>(r)] = static_cast<float>(rng.uniform(0.01, 0.25));
                for (int c = 0; c < tc.k; c += 4) {
                    int q[4];
                    for (int j = 0; j < 4; ++j) {
                        if (r == 0 && c == 0) {
                            const int corners[4] = {0, -127, 127, 0};
                            q[j] = corners[j];
                        } else {
                            q[j] = static_cast<int>(rng.next() % 255) - 127;
                        }
                        h_wi[static_cast<std::size_t>(r) * tc.ldw + c + j] =
                            static_cast<int8_t>(q[j]);
                    }
                    if (sign_mag) {
                        pack_int8_sm(q, &h_wr[static_cast<std::size_t>(r) * tc.ldw + c]);
                    } else {
                        std::memcpy(&h_wr[static_cast<std::size_t>(r) * tc.ldw + c],
                                    &h_wi[static_cast<std::size_t>(r) * tc.ldw + c], 4);
                    }
                }
            }
            DeviceArray<int8_t> d_x(h_x);
            DeviceArray<uint8_t> d_w(h_wr);
            DeviceArray<float> d_sx(h_sx);
            DeviceArray<float> d_sw(h_sw);
            const std::vector<uint16_t> poison(static_cast<std::size_t>(tc.m) * tc.ldy, 0x7FC0u);
            DeviceArray<uint16_t> d_y(poison);

            gpu::Facts facts = ctx.facts;
            if (tc.force_sms > 0) facts.sms = tc.force_sms;
            SEPPIA_TEST_CHECK(
                dense::supports_w8a8_gemm(tc.m, tc.n, tc.k, tc.ldx, tc.ldw, tc.ldy, facts));
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x.get(),
                    .ldx = tc.ldx,
                    .w_i8 = d_w.get(),
                    .ldw = tc.ldw,
                    .x_scales = d_sx.get(),
                    .w_scales = d_sw.get(),
                    .y_bf16 = d_y.get(),
                    .ldy = tc.ldy,
                    .m = tc.m,
                    .n = tc.n,
                    .k = tc.k,
                    .w_sign_mag = sign_mag,
                },
                facts, ctx.stream.get());
            ctx.sync();

            const auto got = d_y.download();
            std::size_t mm = 0;
            for (int r = 0; r < tc.m; ++r) {
                for (int c = 0; c < tc.n; ++c) {
                    int32_t acc = 0;
                    for (int j = 0; j < tc.k; ++j) {
                        acc += static_cast<int32_t>(h_x[static_cast<std::size_t>(r) * tc.ldx + j]) *
                               static_cast<int32_t>(h_wi[static_cast<std::size_t>(c) * tc.ldw + j]);
                    }
                    const uint16_t want = f32_to_bf16(static_cast<float>(acc) *
                                                      (h_sx[static_cast<std::size_t>(r)] *
                                                       h_sw[static_cast<std::size_t>(c)]));
                    if (got[static_cast<std::size_t>(r) * tc.ldy + c] != want) ++mm;
                }
                for (int c = tc.n; c < tc.ldy; ++c) {
                    if (got[static_cast<std::size_t>(r) * tc.ldy + c] != 0x7FC0u) ++mm;
                }
            }
            std::printf("%s w8a8_gemm M=%d N=%d K=%d ldy=%d sm=%d: mismatches=%zu\n",
                        mm == 0 ? "PASS" : "FAIL", tc.m, tc.n, tc.k, tc.ldy, int(sign_mag), mm);
            ok &= (mm == 0);
        }
    }

    struct Qwen4Shape {
        int n;
        int k;
    };
    const Qwen4Shape qwen4_shapes[] = {
        {12288, 2048},
        {4096, 2048},
        {2048, 8192},
        {2048, 512},
    };
    for (const Qwen4Shape& sh : qwen4_shapes) {
        const DenseMat w = make_dense(rng, sh.n, sh.k, weights::DenseFormat::int8, 0.03);
        DeviceArray<int8_t> d_w_unpacked(static_cast<std::size_t>(sh.n) * sh.k);
        dense::unpack_int8_rows(w.desc(), d_w_unpacked.get(), sh.n, ctx.stream.get());
        ctx.sync();
        const auto h_w_unpacked = d_w_unpacked.download();

        for (const int m : {128, 256}) {
            const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * sh.k, 0.5);
            DeviceArray<uint16_t> d_x_bf16(to_bf16(x));
            DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(m) * sh.k);
            DeviceArray<float> d_x_scales(static_cast<std::size_t>(m));
            dense::quantize_act_int8(d_x_bf16.get(), 1, m, m, sh.k, d_x_i8.get(), d_x_scales.get(),
                                     ctx.stream.get());

            const std::vector<uint16_t> poison(static_cast<std::size_t>(m) * sh.n, 0x7FC0u);
            DeviceArray<uint16_t> d_y_sm(poison);
            DeviceArray<uint16_t> d_y_tc(poison);

            gpu::Facts facts = ctx.facts;
            if (m == 256) facts.sms = 98;
            SEPPIA_TEST_CHECK(dense::supports_w8a8_gemm(m, sh.n, sh.k, sh.k, sh.k, sh.n, facts));
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x_i8.get(),
                    .ldx = sh.k,
                    .w_i8 = w.data->get(),
                    .ldw = sh.k,
                    .x_scales = d_x_scales.get(),
                    .w_scales = reinterpret_cast<const float*>(w.scales->get()),
                    .y_bf16 = d_y_sm.get(),
                    .ldy = sh.n,
                    .m = m,
                    .n = sh.n,
                    .k = sh.k,
                    .w_sign_mag = true,
                },
                facts, ctx.stream.get());
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x_i8.get(),
                    .ldx = sh.k,
                    .w_i8 = d_w_unpacked.get(),
                    .ldw = sh.k,
                    .x_scales = d_x_scales.get(),
                    .w_scales = reinterpret_cast<const float*>(w.scales->get()),
                    .y_bf16 = d_y_tc.get(),
                    .ldy = sh.n,
                    .m = m,
                    .n = sh.n,
                    .k = sh.k,
                    .w_sign_mag = false,
                },
                facts, ctx.stream.get());
            ctx.sync();

            const auto got_sm = d_y_sm.download();
            const auto got_tc = d_y_tc.download();
            const auto h_x_i8 = d_x_i8.download();
            const auto h_x_scales = d_x_scales.download();

            std::size_t sm_vs_tc_mm = 0;
            std::size_t non_finite = 0;
            for (std::size_t i = 0; i < got_sm.size(); ++i) {
                if (got_sm[i] != got_tc[i]) ++sm_vs_tc_mm;
                if (!std::isfinite(bf16_to_f32(got_sm[i]))) ++non_finite;
            }

            std::vector<int> sample_rows = {0, 1, 7, 8, 15, 16, 63, 64, 127, m - 1};
            if (m > 128) sample_rows.push_back(128);
            std::sort(sample_rows.begin(), sample_rows.end());
            sample_rows.erase(std::unique(sample_rows.begin(), sample_rows.end()), sample_rows.end());

            std::vector<int> sample_cols = {0, 1, 7, 8, 15, 16, 63, 64, 127, 128, sh.n - 1};
            for (int c = 255; c < sh.n; c += 256) sample_cols.push_back(c);
            std::sort(sample_cols.begin(), sample_cols.end());
            sample_cols.erase(std::unique(sample_cols.begin(), sample_cols.end()), sample_cols.end());

            std::size_t exact_mm = 0;
            double err2 = 0.0;
            double ref2 = 0.0;
            for (const int r : sample_rows) {
                for (const int c : sample_cols) {
                    int32_t acc = 0;
                    for (int j = 0; j < sh.k; ++j) {
                        acc += static_cast<int32_t>(h_x_i8[static_cast<std::size_t>(r) * sh.k + j]) *
                               static_cast<int32_t>(
                                   h_w_unpacked[static_cast<std::size_t>(c) * sh.k + j]);
                    }
                    const uint16_t want = f32_to_bf16(static_cast<float>(acc) *
                                                      (h_x_scales[static_cast<std::size_t>(r)] *
                                                       w.row_scales[static_cast<std::size_t>(c)]));
                    const uint16_t got_u = got_sm[static_cast<std::size_t>(r) * sh.n + c];
                    if (got_u != want) ++exact_mm;
                    const double ref_f64 = w.dot(c, &x[static_cast<std::size_t>(r) * sh.k]);
                    const double diff = static_cast<double>(bf16_to_f32(got_u)) - ref_f64;
                    err2 += diff * diff;
                    ref2 += ref_f64 * ref_f64;
                }
            }
            const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
            const bool pass =
                (sm_vs_tc_mm == 0) && (non_finite == 0) && (exact_mm == 0) && (rel_l2 < 1.5e-2);
            std::printf("%s w8a8_gemm qwen4 M=%d [%d,%d]: sm_tc_mm=%zu exact_mm=%zu nonfin=%zu rel_l2=%.5f\n",
                        pass ? "PASS" : "FAIL", m, sh.n, sh.k, sm_vs_tc_mm, exact_mm, non_finite,
                        rel_l2);
            ok &= pass;
        }
    }

    {
        constexpr int k_n = 260;
        constexpr int k_k = 8192;
        constexpr std::size_t k_guard = 16;
        const int sample_cols[] = {0,   1,   7,   8,   15,  16,  63,  64,  127,
                                   128, 191, 192, 255, 256, 257, 258, 259};
        auto build_sample_rows = [](int m) {
            std::vector<int> rows = {0, 1, 7, 8, 15, 16, 63, 64, m - 1};
            for (const int cand : {127, 128, 255, 1024, 2047}) {
                if (cand < m) rows.push_back(cand);
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            return rows;
        };

        const DenseMat w_i8 = make_dense(rng, k_n, k_k, weights::DenseFormat::int8, 0.03);
        DeviceArray<int8_t> d_w_unpacked(static_cast<std::size_t>(k_n) * k_k);
        dense::unpack_int8_rows(w_i8.desc(), d_w_unpacked.get(), k_n, ctx.stream.get());

        const DenseMat w_q8 = make_q8_split_dense(rng, k_n, k_k, 0.03);
        DeviceArray<int8_t> d_q8_i8(static_cast<std::size_t>(k_n) * k_k);
        DeviceArray<float> d_q8_scales(static_cast<std::size_t>(k_n));
        dense::dequant_int8_rows(w_q8.desc(), d_q8_i8.get(), d_q8_scales.get(), k_n,
                                 ctx.stream.get());
        ctx.sync();
        const auto h_w_unpacked = d_w_unpacked.download();
        const auto h_q8_i8 = d_q8_i8.download();
        const auto h_q8_scales = d_q8_scales.download();

        struct HcCase {
            int m;
            int sms;
        };
        const HcCase hc_cases[] = {
            {65, 98},
            {128, 98},
            {256, 98},
            {256, 8},
            {256, 4},
            {2048, 98},
        };
        for (const HcCase& hc : hc_cases) {
            const int m = hc.m;
            const std::size_t out_elems = static_cast<std::size_t>(m) * k_n;
            const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_k, 0.5);
            DeviceArray<uint16_t> d_x_bf16(to_bf16(x));
            DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(m) * k_k);
            DeviceArray<float> d_x_scales(static_cast<std::size_t>(m));
            dense::quantize_act_int8(d_x_bf16.get(), 1, m, m, k_k, d_x_i8.get(), d_x_scales.get(),
                                     ctx.stream.get());

            const std::vector<uint16_t> poison(out_elems + k_guard, 0x7FC0u);
            DeviceArray<uint16_t> d_y_sm(poison);
            DeviceArray<uint16_t> d_y_tc(poison);
            DeviceArray<uint16_t> d_y_q8(poison);

            gpu::Facts facts = ctx.facts;
            facts.sms = hc.sms;
            SEPPIA_TEST_CHECK(dense::supports_w8a8_gemm(m, k_n, k_k, k_k, k_k, k_n, facts));
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x_i8.get(),
                    .ldx = k_k,
                    .w_i8 = w_i8.data->get(),
                    .ldw = k_k,
                    .x_scales = d_x_scales.get(),
                    .w_scales = reinterpret_cast<const float*>(w_i8.scales->get()),
                    .y_bf16 = d_y_sm.get(),
                    .ldy = k_n,
                    .m = m,
                    .n = k_n,
                    .k = k_k,
                    .w_sign_mag = true,
                },
                facts, ctx.stream.get());
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x_i8.get(),
                    .ldx = k_k,
                    .w_i8 = d_w_unpacked.get(),
                    .ldw = k_k,
                    .x_scales = d_x_scales.get(),
                    .w_scales = reinterpret_cast<const float*>(w_i8.scales->get()),
                    .y_bf16 = d_y_tc.get(),
                    .ldy = k_n,
                    .m = m,
                    .n = k_n,
                    .k = k_k,
                    .w_sign_mag = false,
                },
                facts, ctx.stream.get());
            dense::w8a8_gemm(
                dense::W8A8Gemm{
                    .x_i8 = d_x_i8.get(),
                    .ldx = k_k,
                    .w_i8 = d_q8_i8.get(),
                    .ldw = k_k,
                    .x_scales = d_x_scales.get(),
                    .w_scales = d_q8_scales.get(),
                    .y_bf16 = d_y_q8.get(),
                    .ldy = k_n,
                    .m = m,
                    .n = k_n,
                    .k = k_k,
                    .w_sign_mag = false,
                },
                facts, ctx.stream.get());
            ctx.sync();

            const auto got_sm = d_y_sm.download();
            const auto got_tc = d_y_tc.download();
            const auto got_q8 = d_y_q8.download();
            const auto h_x_i8 = d_x_i8.download();
            const auto h_x_scales = d_x_scales.download();
            const auto sample_rows = build_sample_rows(m);

            std::size_t sm_vs_tc_mm = 0;
            std::size_t non_fin_i8 = 0;
            std::size_t non_fin_q8 = 0;
            for (std::size_t i = 0; i < out_elems; ++i) {
                if (got_sm[i] != got_tc[i]) ++sm_vs_tc_mm;
                if (!std::isfinite(bf16_to_f32(got_sm[i]))) ++non_fin_i8;
                if (!std::isfinite(bf16_to_f32(got_q8[i]))) ++non_fin_q8;
            }
            std::size_t guard_bad = 0;
            for (std::size_t i = out_elems; i < out_elems + k_guard; ++i) {
                if (got_sm[i] != 0x7FC0u || got_tc[i] != 0x7FC0u || got_q8[i] != 0x7FC0u) {
                    ++guard_bad;
                }
            }

            std::size_t exact_mm_i8 = 0;
            std::size_t exact_mm_q8 = 0;
            double err2_i8 = 0.0;
            double ref2_i8 = 0.0;
            double err2_q8 = 0.0;
            double ref2_q8 = 0.0;
            for (const int r : sample_rows) {
                const float sx = h_x_scales[static_cast<std::size_t>(r)];
                const int8_t* xr = &h_x_i8[static_cast<std::size_t>(r) * k_k];
                const float* xf = &x[static_cast<std::size_t>(r) * k_k];
                for (const int c : sample_cols) {
                    const int8_t* wi_row = &h_w_unpacked[static_cast<std::size_t>(c) * k_k];
                    const int8_t* wq_row = &h_q8_i8[static_cast<std::size_t>(c) * k_k];
                    int32_t acc_i8 = 0;
                    int32_t acc_q8 = 0;
                    for (int j = 0; j < k_k; ++j) {
                        const int32_t xv = static_cast<int32_t>(xr[j]);
                        acc_i8 += xv * static_cast<int32_t>(wi_row[j]);
                        acc_q8 += xv * static_cast<int32_t>(wq_row[j]);
                    }
                    const std::size_t off = static_cast<std::size_t>(r) * k_n + c;
                    const uint16_t want_i8 = f32_to_bf16(
                        static_cast<float>(acc_i8) * (sx * w_i8.row_scales[static_cast<std::size_t>(c)]));
                    const uint16_t want_q8 = f32_to_bf16(
                        static_cast<float>(acc_q8) * (sx * h_q8_scales[static_cast<std::size_t>(c)]));
                    if (got_sm[off] != want_i8) ++exact_mm_i8;
                    if (got_q8[off] != want_q8) ++exact_mm_q8;

                    const double ref_i8 = w_i8.dot(c, xf);
                    const double d_i8 = static_cast<double>(bf16_to_f32(got_sm[off])) - ref_i8;
                    err2_i8 += d_i8 * d_i8;
                    ref2_i8 += ref_i8 * ref_i8;

                    const double ref_q8 = w_q8.dot(c, xf);
                    const double d_q8 = static_cast<double>(bf16_to_f32(got_q8[off])) - ref_q8;
                    err2_q8 += d_q8 * d_q8;
                    ref2_q8 += ref_q8 * ref_q8;
                }
            }
            const double rel_i8 = ref2_i8 > 0.0 ? std::sqrt(err2_i8 / ref2_i8) : std::sqrt(err2_i8);
            const double rel_q8 = ref2_q8 > 0.0 ? std::sqrt(err2_q8 / ref2_q8) : std::sqrt(err2_q8);
            const bool pass = (sm_vs_tc_mm == 0) && (non_fin_i8 == 0) && (non_fin_q8 == 0) &&
                              (guard_bad == 0) && (exact_mm_i8 == 0) && (exact_mm_q8 == 0) &&
                              (rel_i8 < 1.5e-2) && (rel_q8 < 2.0e-2);
            std::printf(
                "%s w8a8_gemm hc.down_inject M=%d sms=%d [%d,%d]: sm_tc=%zu guard=%zu ex_i8=%zu "
                "ex_q8=%zu rel_i8=%.5f rel_q8=%.5f\n",
                pass ? "PASS" : "FAIL", m, hc.sms, k_n, k_k, sm_vs_tc_mm, guard_bad, exact_mm_i8,
                exact_mm_q8, rel_i8, rel_q8);
            ok &= pass;
        }
    }
    return ok;
}

bool test_gemv_add_residual(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    const dense::DenseEpilogue add_epi{dense::DenseEpilogueKind::add_residual, 0.0f};

    auto run_case = [&](int m, int rows, int k, weights::DenseFormat fmt, bool split_q8 = false) {
        const DenseMat w =
            split_q8 ? make_q8_split_dense(rng, rows, k, 0.03) : make_dense(rng, rows, k, fmt, 0.03);
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 0.5);
        const std::vector<float> h0 = randn_bf16(rng, static_cast<std::size_t>(m) * rows, 0.75);
        const std::vector<uint16_t> h0_u16 = to_bf16(h0);
        DeviceArray<uint16_t> d_x(to_bf16(x));
        DeviceArray<uint16_t> d_plain(static_cast<std::size_t>(m) * rows);
        DeviceArray<uint16_t> d_res(h0_u16);

        SEPPIA_TEST_CHECK(dense::supports_gemv(w.desc(), m));
        dense::gemv_bf16(d_x.get(), m, k, w.desc(), d_plain.get(), ctx.facts, ctx.paths,
                         ctx.stream.get());
        dense::gemv_bf16(d_x.get(), m, k, w.desc(), d_res.get(), ctx.facts, ctx.paths,
                         ctx.stream.get(), add_epi);
        ctx.sync();

        const auto got_plain_u16 = d_plain.download();
        const auto got_res_u16 = d_res.download();
        std::size_t same_as_plain = 0;
        double max_ratio = 0.0;
        bool finite_ok = true;
        for (std::size_t i = 0; i < got_res_u16.size(); ++i) {
            if (got_res_u16[i] == got_plain_u16[i]) ++same_as_plain;
            const double b = static_cast<double>(bf16_to_f32(h0_u16[i]));
            const double d = static_cast<double>(bf16_to_f32(got_plain_u16[i]));
            const double g = static_cast<double>(bf16_to_f32(got_res_u16[i]));
            if (!std::isfinite(g)) finite_ok = false;
            const double tol = std::max(1e-3, (std::fabs(b) + std::fabs(d)) / 64.0);
            max_ratio = std::max(max_ratio, std::fabs(g - (b + d)) / tol);
        }

        double err2 = 0.0;
        double ref2 = 0.0;
        const int row_step = std::max(1, rows / 64);
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < rows; r += row_step) {
                const std::size_t idx = static_cast<std::size_t>(i) * rows + r;
                const double ref_v = static_cast<double>(h0[idx]) +
                                     w.dot(r, &x[static_cast<std::size_t>(i) * k]);
                const double diff = static_cast<double>(bf16_to_f32(got_res_u16[idx])) - ref_v;
                err2 += diff * diff;
                ref2 += ref_v * ref_v;
            }
        }
        const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        const double rel_bar = is_dp4a_gguf(fmt, k) ? 2.0e-2 : 1.0e-2;
        const bool pass = finite_ok && (same_as_plain < got_res_u16.size() / 2) &&
                          (max_ratio <= 1.0) && (rel_l2 < rel_bar);
        std::printf("%s gemv_add_res M=%d [%d,%d] %.*s%s: ratio=%.3f rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", m, rows, k,
                    static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                    split_q8 ? "_split" : "", max_ratio, rel_l2);
        ok &= pass;
    };

    struct Shape {
        int rows;
        int k;
    };
    const Shape int8_shapes[] = {
        {2048, 4096},
        {2048, 8192},
        {2048, 512},
        {256, 8192},
        {260, 2048},
    };
    for (const int m : {1, 2, 4, 8, 9, 16, 17, 24, 32, 48}) {
        run_case(m, 2048, 2048, weights::DenseFormat::int8);
    }
    for (const Shape& sh : int8_shapes) {
        for (const int m : {1, 8, 16, 32}) {
            run_case(m, sh.rows, sh.k, weights::DenseFormat::int8);
        }
    }
    for (const int m : {1, 4, 8, 16, 32}) {
        run_case(m, 512, 2048, weights::DenseFormat::bf16);
        run_case(m, 512, 2048, weights::DenseFormat::fp8);
        run_case(m, 512, 2048, weights::DenseFormat::q8_0, true);
        run_case(m, 512, 2048, weights::DenseFormat::q4_k);
    }
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_dense_gemv", [] {
        GpuContext ctx;
        Rng rng(20261201);
        bool ok = true;

        for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                         weights::DenseFormat::int8, weights::DenseFormat::int4,
                         weights::DenseFormat::q4_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::q8_0}) {
            ok &= test_proj(ctx, rng, 1, fmt, false, true);
            ok &= test_proj(ctx, rng, 3, fmt, true, false);
            ok &= test_gemv(ctx, rng, 2, 256, k_h, fmt);
            ok &= test_dequant_and_quantize(ctx, rng, fmt);
        }
        ok &= test_proj(ctx, rng, 8, weights::DenseFormat::bf16, false, false);
        ok &= test_proj(ctx, rng, 4, weights::DenseFormat::int4, false, true, false);
        ok &= test_proj_row_map(ctx, rng, 1, weights::DenseFormat::int8);
        ok &= test_proj_row_map(ctx, rng, 3, weights::DenseFormat::q4_k);

        for (auto fmt : {weights::DenseFormat::int4, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q6_k, weights::DenseFormat::q8_0}) {
            ok &= test_gemv(ctx, rng, 4, 128, 512, fmt);
        }

        const MixCase mix_cases[] = {
            {.nb = 0, .q = 1, .base = true, .write = false, .bf16 = true},
            {.nb = 1, .q = 1, .base = true, .write = true, .abl = edit::AblationKind::plain, .partial = true},
            {.nb = 2, .q = 3, .base = true, .write = true, .abl = edit::AblationKind::gated, .abl_offset = 0.2f, .f32 = true, .partial = true},
            {.nb = 3, .q = 1, .base = false, .write = true, .abl = edit::AblationKind::detected, .det_thresh = 0.1f, .steer_alpha = 0.5f, .partial = true, .side = true},
            {.nb = 5, .q = 4, .base = true, .write = true, .steer_alpha = -0.3f, .f32 = true},
        };
        for (int m : {1, 3}) {
            for (const MixCase& mc : mix_cases) ok &= test_mix(ctx, rng, m, mc);
        }

        ok &= test_gates(ctx, rng, 1, 1, false);
        ok &= test_gates(ctx, rng, 3, 4, true);
        ok &= test_gates(ctx, rng, 3, 8, false);

        for (int m : {1, 2, 3, 8}) ok &= test_router_non_coop(ctx, rng, m, m == 2);

        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            ok &= test_dequant_fp8_rows(ctx, rng, fmt);
        }
        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            for (int m : {1, 8}) {
                ok &= test_gemv(ctx, rng, m, 640, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 512, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 260, 8192, fmt);
                ok &= test_gemv(ctx, rng, m, 64, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 256, 1280, fmt);
                ok &= test_gemv(ctx, rng, m, 512, 256, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 260, 8192, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 512, 2048, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 640, 2048, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 2048, 256, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 256, 2048, fmt);
            }
            ok &= test_gemv(ctx, rng, 1, 1, 2048, fmt);
        }
        for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                         weights::DenseFormat::int8}) {
            for (int m : {1, 8}) {
                ok &= test_gemv_bf16(ctx, rng, m, 256, 2048, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 128, 4096, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 2048, 256, fmt);
            }
            for (int m : {1, 2, 3, 4, 8}) {
                ok &= test_gemv_bf16(ctx, rng, m, 260, 8192, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 256, 8192, fmt);
            }
            ok &= test_gemv(ctx, rng, 1, 260, 8192, fmt);
            ok &= test_gemv(ctx, rng, 8, 260, 8192, fmt);
            for (int k : {128, 1024}) {
                for (int m : {1, 4, 8, 16}) {
                    weights::Dense probe{};
                    probe.rows = 2048;
                    probe.cols = k;
                    probe.format = fmt;
                    SEPPIA_TEST_CHECK(dense::supports_gemv(probe, m));
                    ok &= test_gemv_bf16(ctx, rng, m, 2048, k, fmt);
                }
            }
            ok &= test_gemv(ctx, rng, 1, 2048, 128, fmt);
            ok &= test_gemv(ctx, rng, 1, 2048, 1024, fmt);
        }
        for (int m : {1, 2, 4, 8}) ok &= test_router_softmax(ctx, rng, m, 2048, 256, 8, false);
        ok &= test_router_softmax(ctx, rng, 2, 2048, 256, 8, true);
        ok &= test_router_softmax(ctx, rng, 2, 256, 37, 4, false);
        ok &= test_router_softmax(ctx, rng, 2, 256, 256, 12, false);
        ok &= test_router_softmax(ctx, rng, 2, 256, 300, 8, false);

        for (int m : {1, 2, 4, 8}) {
            ok &= test_router_softmax_fused(ctx, rng, m, false, false);
            ok &= test_router_softmax_fused(ctx, rng, m, false, true);
        }
        ok &= test_router_softmax_fused(ctx, rng, 2, true, true);
        ok &= test_router_softmax_fused_alternating_m(ctx, rng);
        ok &= test_splitk_gemv_back_to_back_stress(ctx, rng);

        for (int m : {1, 4, 8}) {
            ok &= test_q8_split_plane(ctx, rng, m, 256, 256);
            ok &= test_q8_split_plane(ctx, rng, m, 512, 2048);
            ok &= test_q8_split_plane(ctx, rng, m, 260, 8192);
            ok &= test_q8_split_plane(ctx, rng, m, 2048, 512);
            ok &= test_q8_split_plane(ctx, rng, m, 2048, 2048);
            ok &= test_q8_split_plane(ctx, rng, m, 2048, 4096);
            ok &= test_q8_split_plane(ctx, rng, m, 1, 2048);
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 2048);
        }
        ok &= test_q8_split_small_k_inline(ctx, rng);
        ok &= test_q8_split_mma_pipelined(ctx, rng);
        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            for (int m : {1, 8}) {
                ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 512, 2048, fmt, false);
            }
        }
        for (int m : {1, 8}) {
            ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 512, 2048,
                                                 weights::DenseFormat::q8_0, true);
            ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 640, 2048,
                                                 weights::DenseFormat::q8_0, true);
        }

        for (int m : {1, 8}) {
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 256);
            for (auto fmt : {weights::DenseFormat::int8, weights::DenseFormat::bf16}) {
                const DenseMat w = make_dense(rng, 256, 10240, fmt, 0.02);
                const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * 10240, 0.5);
                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * 256);
                SEPPIA_TEST_CHECK(dense::supports_gemv(w.desc(), m));
                dense::gemv_bf16(dx.get(), m, 10240, w.desc(), out.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
                ctx.sync();
                const auto got = bf16_download(out);
                std::vector<double> ref(got.size()), rnd(got.size());
                for (int i = 0; i < m; ++i) {
                    for (int r = 0; r < 256; ++r) {
                        const double v = w.dot(r, &x[static_cast<std::size_t>(i) * 10240]);
                        ref[static_cast<std::size_t>(i) * 256 + r] = v;
                        rnd[static_cast<std::size_t>(i) * 256 + r] = rbf(v);
                    }
                }
                char tag[96];
                std::snprintf(tag, sizeof(tag), "gemv_bf16 M=%d [256,10240] %.*s", m,
                              static_cast<int>(weights::name_of(fmt).size()),
                              weights::name_of(fmt).data());
                const double tol = (fmt == weights::DenseFormat::int8) ? (1.0 / 32.0) : (1.0 / 64.0);
                ok &= OracleCheck{tag, tol, 2e-5, 0.02}(got, ref, &rnd);
            }
        }

        ok &= test_w8a8_gemm(ctx, rng);
        ok &= test_gemv_add_residual(ctx, rng);

        SEPPIA_TEST_CHECK(ok);
    });
}
