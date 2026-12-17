#include "../l0/l0_common.h"
#include "l1_common.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "engine/cuda/slot_pool.h"
#include "engine/cuda/validate.h"
#include "engine/host/options.h"
#include "engine/host/scheduler.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "models/common/model.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/qcache.h"
#include "models/common/registry.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/qwen4_kernels.h"
#include "seppia/engine.h"
#include "seppia/kv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
using namespace seppia::test::l1;
namespace attn = seppia::kernels::attn;
namespace dense = seppia::kernels::dense;
namespace gdn = seppia::kernels::gdn;
namespace kq = seppia::kernels;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels_q4;

struct DiffMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

DiffMetrics measure_diff(std::span<const float> got, std::span<const float> ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double max_abs = 0.0;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(got[i]) && std::isfinite(ref[i]));
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        max_abs = std::max(max_abs, d);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return DiffMetrics{max_abs, std::sqrt(err2 / std::max(ref2, 1e-30))};
}

DiffMetrics measure_diff_f64(std::span<const float> got, std::span<const double> ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double max_abs = 0.0;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(got[i]) && std::isfinite(ref[i]));
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        max_abs = std::max(max_abs, d);
        err2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    return DiffMetrics{max_abs, std::sqrt(err2 / std::max(ref2, 1e-30))};
}

weights::Storage gguf_storage_of(weights::DenseFormat fmt) {
    switch (fmt) {
        case weights::DenseFormat::q8_0: return weights::Storage::q8_0;
        case weights::DenseFormat::q6_k: return weights::Storage::q6_k;
        case weights::DenseFormat::q5_k: return weights::Storage::q5_k;
        default: SEPPIA_TEST_CHECK(false); return weights::Storage::f32;
    }
}

struct QuantDenseMat {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::q8_0;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const noexcept {
        weights::Dense d{};
        d.data = data ? data->get() : nullptr;
        d.scales = scales ? scales->get() : nullptr;
        d.rows = rows;
        d.cols = cols;
        d.format = fmt;
        return d;
    }

    double dot(int r, const float* x) const noexcept {
        double s = 0.0;
        const double* row = &ref_vals[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols)];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }
};

QuantDenseMat make_quant_dense(const GpuContext& ctx, Rng& rng, int rows, int cols,
                               weights::DenseFormat fmt, double sd, bool split_q8 = false) {
    QuantDenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));

    const weights::Storage st = gguf_storage_of(fmt);
    const std::size_t row_bytes =
        weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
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
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        } else if (fmt == weights::DenseFormat::q5_k) {
            for (int b = 0; b < cols / 256; ++b) {
                kq::BlockQ5_K blk{};
                blk.d = f32_to_f16(static_cast<float>(sd / 512.0 * rng.uniform(0.5, 1.5)));
                blk.dmin = f32_to_f16(static_cast<float>(sd / 768.0 * rng.uniform(0.2, 1.0)));
                for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& q : blk.qh) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        } else {
            for (int b = 0; b < cols / 256; ++b) {
                kq::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(sd / 1024.0 * rng.uniform(0.5, 1.5)));
                for (uint8_t& x : blk.ql) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& x : blk.qh) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& x : blk.scales) {
                    x = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                }
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        model::dequant_row_f32(st, rp, cols, tmp.data());
        for (int k = 0; k < cols; ++k) {
            m.ref_vals[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                       static_cast<std::size_t>(k)] = tmp[static_cast<std::size_t>(k)];
        }
    }

    if (split_q8 && fmt == weights::DenseFormat::q8_0) {
        const std::size_t n_blocks =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
        DeviceArray<uint8_t> d_raw(raw);
        m.data.emplace(n_blocks * 32);
        m.scales.emplace(n_blocks * 2);
        dense::split_q8_0(d_raw.get(), n_blocks, m.data->get(), m.scales->get(), ctx.stream.get());
        ctx.sync();
    } else {
        m.data.emplace(raw);
    }
    return m;
}

void test_batched_dense_gemv_swiglu_head(const GpuContext& ctx) {
    Rng rng(0x6A01ULL);
    dense::ensure_q8_scratch(ctx.stream.get());

    const std::array<int, 6> ms = {1, 8, 16, 24, 32, 64};
    struct FmtSpec {
        weights::DenseFormat fmt;
        bool split_q8;
        const char* label;
    };
    const std::array<FmtSpec, 4> fmts = {{
        {weights::DenseFormat::q8_0, false, "q8_0"},
        {weights::DenseFormat::q8_0, true, "q8_0_split"},
        {weights::DenseFormat::q6_k, false, "q6_k"},
        {weights::DenseFormat::q5_k, false, "q5_k"},
    }};

    for (const FmtSpec& fs : fmts) {
        const QuantDenseMat w_gemv = make_quant_dense(ctx, rng, 512, 2048, fs.fmt, 0.04, fs.split_q8);
        const QuantDenseMat w_gate = make_quant_dense(ctx, rng, 512, 2048, fs.fmt, 0.04, fs.split_q8);
        const QuantDenseMat w_up = make_quant_dense(ctx, rng, 512, 2048, fs.fmt, 0.04, fs.split_q8);
        const QuantDenseMat w_head = make_quant_dense(ctx, rng, 2048, dense::k_head_hidden, fs.fmt,
                                                      0.04, fs.split_q8);

        double worst_gemv_vs_m1 = 0.0;
        double worst_gemv_rel_f64 = 0.0;
        double worst_prep_vs_m1 = 0.0;
        double worst_swiglu_vs_m1 = 0.0;
        double worst_swiglu_rel_f64 = 0.0;
        double worst_head_vs_m1 = 0.0;
        double worst_head_rel_f64 = 0.0;

        for (int m : ms) {
            const std::vector<float> x2048 =
                randn_bf16(rng, static_cast<std::size_t>(m) * 2048u, 0.8);
            DeviceArray<uint16_t> dx2048(to_bf16(x2048));

            DeviceArray<float> d_gemv_bat(static_cast<std::size_t>(m) * 512u);
            DeviceArray<float> d_gemv_m1(static_cast<std::size_t>(m) * 512u);
            dense::gemv(dx2048.get(), m, 2048, w_gemv.desc(), d_gemv_bat.get(), ctx.facts,
                        ctx.paths, ctx.stream.get());
            for (int r = 0; r < m; ++r) {
                dense::gemv(dx2048.get() + static_cast<std::size_t>(r) * 2048u, 1, 2048,
                            w_gemv.desc(), d_gemv_m1.get() + static_cast<std::size_t>(r) * 512u,
                            ctx.facts, ctx.paths, ctx.stream.get());
            }

            DeviceArray<uint16_t> d_prep_bat(static_cast<std::size_t>(m) * 512u);
            DeviceArray<uint16_t> d_prep_m1(static_cast<std::size_t>(m) * 512u);
            const bool need_sum = dense::q8_1_needs_sum(fs.fmt);
            dense::prepare_q8_1(dx2048.get(), m, 2048, need_sum, ctx.stream.get());
            dense::gemv_bf16_prepared(dx2048.get(), m, 2048, w_gemv.desc(), d_prep_bat.get(),
                                      ctx.facts, ctx.paths, ctx.stream.get());
            for (int r = 0; r < m; ++r) {
                const uint16_t* xr = dx2048.get() + static_cast<std::size_t>(r) * 2048u;
                dense::prepare_q8_1(xr, 1, 2048, need_sum, ctx.stream.get());
                dense::gemv_bf16_prepared(xr, 1, 2048, w_gemv.desc(),
                                          d_prep_m1.get() + static_cast<std::size_t>(r) * 512u,
                                          ctx.facts, ctx.paths, ctx.stream.get());
            }

            DeviceArray<uint16_t> d_swi_bat(static_cast<std::size_t>(m) * 512u);
            DeviceArray<uint16_t> d_swi_m1(static_cast<std::size_t>(m) * 512u);
            SEPPIA_TEST_CHECK(dense::supports_gemv_swiglu(w_gate.desc(), w_up.desc(), m));
            dense::prepare_q8_1(dx2048.get(), m, 2048, need_sum, ctx.stream.get());
            dense::gemv_swiglu_bf16_prepared(dx2048.get(), m, 2048, w_gate.desc(), w_up.desc(),
                                             d_swi_bat.get(), ctx.facts, ctx.paths,
                                             ctx.stream.get());
            for (int r = 0; r < m; ++r) {
                const uint16_t* xr = dx2048.get() + static_cast<std::size_t>(r) * 2048u;
                dense::prepare_q8_1(xr, 1, 2048, need_sum, ctx.stream.get());
                dense::gemv_swiglu_bf16_prepared(
                    xr, 1, 2048, w_gate.desc(), w_up.desc(),
                    d_swi_m1.get() + static_cast<std::size_t>(r) * 512u, ctx.facts, ctx.paths,
                    ctx.stream.get());
            }

            const std::vector<float> x_head =
                randn_bf16(rng, static_cast<std::size_t>(m) * dense::k_head_hidden, 0.8);
            DeviceArray<uint16_t> dx_head(to_bf16(x_head));
            DeviceArray<float> d_head_bat(static_cast<std::size_t>(m) * 2048u);
            DeviceArray<float> d_head_m1(static_cast<std::size_t>(m) * 2048u);
            dense::head(dx_head.get(), m, w_head.desc(), d_head_bat.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            for (int r = 0; r < m; ++r) {
                dense::head(dx_head.get() + static_cast<std::size_t>(r) * dense::k_head_hidden, 1,
                            w_head.desc(), d_head_m1.get() + static_cast<std::size_t>(r) * 2048u,
                            ctx.facts, ctx.paths, ctx.stream.get());
            }
            ctx.sync();

            const auto got_gemv_bat = d_gemv_bat.download();
            const auto got_gemv_m1 = d_gemv_m1.download();
            const auto got_prep_bat = bf16_download(d_prep_bat);
            const auto got_prep_m1 = bf16_download(d_prep_m1);
            const auto got_swi_bat = bf16_download(d_swi_bat);
            const auto got_swi_m1 = bf16_download(d_swi_m1);
            const auto got_head_bat = d_head_bat.download();
            const auto got_head_m1 = d_head_m1.download();

            std::vector<double> ref_gemv(got_gemv_bat.size());
            std::vector<double> ref_swi(got_swi_bat.size());
            for (int i = 0; i < m; ++i) {
                const float* xi = &x2048[static_cast<std::size_t>(i) * 2048u];
                for (int r = 0; r < 512; ++r) {
                    const std::size_t idx = static_cast<std::size_t>(i) * 512u + r;
                    ref_gemv[idx] = w_gemv.dot(r, xi);
                    const double g = w_gate.dot(r, xi);
                    const double u = w_up.dot(r, xi);
                    ref_swi[idx] = (g / (1.0 + std::exp(-g))) * u;
                }
            }
            std::vector<double> ref_head(got_head_bat.size());
            for (int i = 0; i < m; ++i) {
                const float* xi = &x_head[static_cast<std::size_t>(i) * dense::k_head_hidden];
                for (int r = 0; r < 2048; ++r) {
                    const double d = rbf(w_head.dot(r, xi));
                    ref_head[static_cast<std::size_t>(i) * 2048u + r] =
                        std::tanh(d / 30.0) * 30.0;
                }
            }

            const DiffMetrics dm_gemv = measure_diff(got_gemv_bat, got_gemv_m1);
            const DiffMetrics dm_gemv_f64 = measure_diff_f64(got_gemv_bat, ref_gemv);
            const DiffMetrics dm_prep = measure_diff(got_prep_bat, got_prep_m1);
            const DiffMetrics dm_swi = measure_diff(got_swi_bat, got_swi_m1);
            const DiffMetrics dm_swi_f64 = measure_diff_f64(got_swi_bat, ref_swi);
            const DiffMetrics dm_head = measure_diff(got_head_bat, got_head_m1);
            const DiffMetrics dm_head_f64 = measure_diff_f64(got_head_bat, ref_head);

            SEPPIA_TEST_CHECK(dm_gemv.max_abs <= 3.5e-2 && dm_gemv.rel_l2 < 5.0e-3);
            SEPPIA_TEST_CHECK(dm_gemv_f64.rel_l2 < 1.5e-2);
            SEPPIA_TEST_CHECK(dm_prep.max_abs <= 3.5e-2 && dm_prep.rel_l2 < 5.0e-3);
            SEPPIA_TEST_CHECK(dm_swi.max_abs <= 6.5e-2 && dm_swi.rel_l2 < 6.0e-3);
            SEPPIA_TEST_CHECK(dm_swi_f64.rel_l2 < 2.0e-2);
            SEPPIA_TEST_CHECK(dm_head.max_abs <= 3.5e-2 && dm_head.rel_l2 < 5.0e-3);
            SEPPIA_TEST_CHECK(dm_head_f64.rel_l2 < 1.5e-2);

            worst_gemv_vs_m1 = std::max(worst_gemv_vs_m1, dm_gemv.max_abs);
            worst_gemv_rel_f64 = std::max(worst_gemv_rel_f64, dm_gemv_f64.rel_l2);
            worst_prep_vs_m1 = std::max(worst_prep_vs_m1, dm_prep.max_abs);
            worst_swiglu_vs_m1 = std::max(worst_swiglu_vs_m1, dm_swi.max_abs);
            worst_swiglu_rel_f64 = std::max(worst_swiglu_rel_f64, dm_swi_f64.rel_l2);
            worst_head_vs_m1 = std::max(worst_head_vs_m1, dm_head.max_abs);
            worst_head_rel_f64 = std::max(worst_head_rel_f64, dm_head_f64.rel_l2);
        }

        std::printf(
            "PASS [dense:%-10s m=1..64] max|bat-m1|: gemv=%.3e(relF64=%.4f) "
            "gemv_prep=%.3e swiglu=%.3e(relF64=%.4f) head=%.3e(relF64=%.4f)\n",
            fs.label, worst_gemv_vs_m1, worst_gemv_rel_f64, worst_prep_vs_m1, worst_swiglu_vs_m1,
            worst_swiglu_rel_f64, worst_head_vs_m1, worst_head_rel_f64);
    }
}

void test_batched_router_256_fused(const GpuContext& ctx) {
    Rng rng(0x6A02ULL);
    constexpr int k_hidden = 2048;
    constexpr int k_experts = 256;
    constexpr int k_topk = 8;

    const std::vector<float> w =
        randn_bf16(rng, static_cast<std::size_t>(k_experts) * k_hidden, 0.08);
    const std::vector<float> ew = randn_bf16(rng, static_cast<std::size_t>(k_hidden), 0.08);
    DeviceArray<uint16_t> dw(to_bf16(w));
    DeviceArray<uint16_t> dew(to_bf16(ew));

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, 64, k_experts);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(1, wb.counter_bytes / sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));

    double worst_wts_diff = 0.0;
    double worst_gate_diff = 0.0;
    for (int m : {1, 8, 16, 32, 64}) {
        std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 0.6);
        for (int i = 0; i < m; ++i) {
            const int base_e = (i * 11) % (k_experts - k_topk);
            for (int r = 0; r < k_topk; ++r) {
                const int e = base_e + r;
                const float boost = 0.35f * static_cast<float>(k_topk - r);
                for (int d = 0; d < 16; ++d) {
                    const float wv = w[static_cast<std::size_t>(e) * k_hidden + d];
                    x[static_cast<std::size_t>(i) * k_hidden + d] =
                        round_bf16_f32(x[static_cast<std::size_t>(i) * k_hidden + d] +
                                       (wv >= 0.0f ? boost : -boost));
                }
            }
        }

        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> idx_bat(static_cast<std::size_t>(m) * k_topk);
        DeviceArray<float> wts_bat(static_cast<std::size_t>(m) * k_topk);
        DeviceArray<uint16_t> gate_bat(static_cast<std::size_t>(m));

        DeviceArray<int32_t> idx_m1(static_cast<std::size_t>(m) * k_topk);
        DeviceArray<float> wts_m1(static_cast<std::size_t>(m) * k_topk);
        DeviceArray<uint16_t> gate_m1(static_cast<std::size_t>(m));

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = m;
        args.w_bf16 = dw.get();
        args.idx = idx_bat.get();
        args.wts = wts_bat.get();
        args.hidden = k_hidden;
        args.experts = k_experts;
        args.top_k = k_topk;
        args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
        args.use_softmax = true;
        args.extra_row_w_bf16 = dew.get();
        args.extra_row_out_bf16 = gate_bat.get();
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());

        for (int i = 0; i < m; ++i) {
            dense::Router single = args;
            single.x_bf16 = dx.get() + static_cast<std::size_t>(i) * k_hidden;
            single.m = 1;
            single.idx = idx_m1.get() + static_cast<std::size_t>(i) * k_topk;
            single.wts = wts_m1.get() + static_cast<std::size_t>(i) * k_topk;
            single.extra_row_out_bf16 = gate_m1.get() + i;
            dense::router(single, ctx.facts, ctx.paths, ctx.stream.get());
        }
        ctx.sync();

        const auto got_idx_bat = idx_bat.download();
        const auto got_idx_m1 = idx_m1.download();
        const auto got_wts_bat = wts_bat.download();
        const auto got_wts_m1 = wts_m1.download();
        const auto got_gate_bat = bf16_download(gate_bat);
        const auto got_gate_m1 = bf16_download(gate_m1);

        SEPPIA_TEST_CHECK(got_idx_bat == got_idx_m1);
        const DiffMetrics dm_w = measure_diff(got_wts_bat, got_wts_m1);
        const DiffMetrics dm_g = measure_diff(got_gate_bat, got_gate_m1);
        SEPPIA_TEST_CHECK(dm_w.max_abs < 1.0e-5);
        SEPPIA_TEST_CHECK(dm_g.max_abs <= 1.6e-2);
        worst_wts_diff = std::max(worst_wts_diff, dm_w.max_abs);
        worst_gate_diff = std::max(worst_gate_diff, dm_g.max_abs);
    }
    std::printf(
        "PASS [router_256_fused m=1,8,16,32,64] exact top-8 IDs, max|wts_bat-m1|=%.3e "
        "max|shared_gate_bat-m1|=%.3e\n",
        worst_wts_diff, worst_gate_diff);
}

struct SlotKvQsa {
    DeviceArray<uint16_t> k_bf16;
    DeviceArray<uint16_t> v_bf16;
    DeviceArray<uint8_t> k_seal;
    DeviceArray<uint8_t> v_seal;
    DeviceArray<uint8_t> aux_seal;
    DeviceArray<uint16_t> k_sink;
    DeviceArray<uint16_t> v_sink;
    DeviceArray<uint16_t> k_win;
    DeviceArray<uint16_t> v_win;
    DeviceArray<uint8_t> qsa_pool;
    DeviceArray<float> qsa_tail;
    DeviceArray<float> qsa_tail_snap;

    SlotKvQsa(kv::Format fmt, int max_tokens, int kv_heads, int head_dim, int compress_ratio,
              int idx_hd, int max_m) {
        if (fmt == kv::Format::bf16) {
            const std::size_t elems =
                static_cast<std::size_t>(max_tokens) * kv_heads * head_dim;
            k_bf16 = DeviceArray<uint16_t>(elems);
            v_bf16 = DeviceArray<uint16_t>(elems);
        } else {
            const std::size_t n_blocks = kv::blocks(fmt, max_tokens);
            k_seal = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                          attn::gqa_seal_k_block_bytes(fmt, head_dim));
            v_seal = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                          attn::gqa_seal_v_block_bytes(fmt, head_dim));
            aux_seal = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                            attn::gqa_seal_aux_block_bytes(head_dim));
            k_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
            v_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
            k_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
            v_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
        }
        const int max_blocks = math::ceil_div(max_tokens, compress_ratio);
        qsa_pool = DeviceArray<uint8_t>(static_cast<std::size_t>(max_blocks) * idx_hd);
        qsa_tail = DeviceArray<float>(static_cast<std::size_t>(compress_ratio) * idx_hd);
        qsa_tail_snap =
            DeviceArray<float>(static_cast<std::size_t>(max_m) * compress_ratio * idx_hd);
    }

    attn::AttnSlotPointers ptrs(kv::Format fmt) noexcept {
        attn::AttnSlotPointers p{};
        if (fmt == kv::Format::bf16) {
            p.k_cache = k_bf16.get();
            p.v_cache = v_bf16.get();
        } else {
            p.k_cache = k_seal.get();
            p.v_cache = v_seal.get();
            p.aux_cache = aux_seal.get();
            p.k_sink = k_sink.get();
            p.v_sink = v_sink.get();
            p.k_win = k_win.get();
            p.v_win = v_win.get();
        }
        p.qsa_pool_fp8 = qsa_pool.get();
        p.qsa_k_tail = qsa_tail.get();
        p.qsa_k_tail_snap = qsa_tail_snap.get();
        return p;
    }
};

void run_batched_gqa_qsa_case(const GpuContext& ctx, kv::Format fmt, int m_stride,
                              bool with_sparse_lane) {
    Rng rng(0x6A03ULL + static_cast<uint64_t>(fmt) * 31ULL +
            static_cast<uint64_t>(m_stride) * 7ULL + (with_sparse_lane ? 100ULL : 0ULL));

    constexpr int k_b = 4;
    constexpr int k_hq = 16;
    constexpr int k_hkv = 2;
    constexpr int k_hd = 256;
    constexpr int k_idx_hq = 4;
    constexpr int k_idx_hd = 128;
    constexpr int k_ratio = 4;
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_ratio;
    constexpr int k_max_ctx = 4096;
    constexpr int k_max_qsa_blocks = k_max_ctx / k_ratio;
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_hd};
    attn::gqa_warmup_smem_attributes(fmt, shape);

    const std::array<int, k_b> target_ctx = {
        128,
        512,
        with_sparse_lane ? 3072 : 1024,
        0,
    };
    const std::array<int, k_b> m_valids = {
        1,
        std::min(m_stride, 3),
        m_stride,
        0,
    };

    const std::vector<float> idx_knorm_h = randn(rng, k_idx_hd, 0.05, 1.0);
    DeviceArray<float> d_idx_knorm(idx_knorm_h);

    std::vector<std::unique_ptr<SlotKvQsa>> bat_slots;
    std::vector<std::unique_ptr<SlotKvQsa>> ref_slots;
    std::vector<attn::AttnSlotPointers> h_slot_ptrs(k_b);
    for (int s = 0; s < k_b; ++s) {
        bat_slots.push_back(std::make_unique<SlotKvQsa>(fmt, k_max_ctx, k_hkv, k_hd, k_ratio,
                                                        k_idx_hd, m_stride));
        ref_slots.push_back(std::make_unique<SlotKvQsa>(fmt, k_max_ctx, k_hkv, k_hd, k_ratio,
                                                        k_idx_hd, m_stride));
        h_slot_ptrs[static_cast<std::size_t>(s)] = bat_slots.back()->ptrs(fmt);
    }

    std::vector<float> dummy_tail_sentinel(static_cast<std::size_t>(k_ratio) * k_idx_hd, 7.25f);
    std::vector<uint8_t> dummy_pool_sentinel(static_cast<std::size_t>(k_max_qsa_blocks) * k_idx_hd,
                                             0x5Au);
    bat_slots[3]->qsa_tail.upload(dummy_tail_sentinel);
    bat_slots[3]->qsa_pool.upload(dummy_pool_sentinel);
    std::vector<uint16_t> dummy_kv_sentinel;
    if (fmt == kv::Format::bf16) {
        dummy_kv_sentinel.assign(bat_slots[3]->k_bf16.count(), f32_to_bf16(3.5f));
        bat_slots[3]->k_bf16.upload(dummy_kv_sentinel);
        bat_slots[3]->v_bf16.upload(dummy_kv_sentinel);
    } else {
        dummy_kv_sentinel.assign(bat_slots[3]->k_win.count(), f32_to_bf16(3.5f));
        bat_slots[3]->k_win.upload(dummy_kv_sentinel);
        bat_slots[3]->v_win.upload(dummy_kv_sentinel);
    }

    const int total_rows = k_b * m_stride;
    std::vector<float> q_batch_h(static_cast<std::size_t>(total_rows) * k_hq * k_hd, 999.0f);
    std::vector<float> gate_batch_h(static_cast<std::size_t>(total_rows) * k_hq * k_hd, 999.0f);
    std::vector<float> k_batch_h(static_cast<std::size_t>(total_rows) * k_hkv * k_hd, 999.0f);
    std::vector<float> v_batch_h(static_cast<std::size_t>(total_rows) * k_hkv * k_hd, 999.0f);
    std::vector<float> qidx_batch_h(static_cast<std::size_t>(total_rows) * k_idx_hq * k_idx_hd,
                                    999.0f);
    std::vector<float> kidx_batch_h(static_cast<std::size_t>(total_rows) * k_idx_hd, 999.0f);

    std::array<attn::AttnLaneControl, k_b> h_lanes{};
    std::array<std::vector<float>, k_b> single_outs;

    for (int b = 0; b < 3; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const int mv = m_valids[bu];
        const int end_pos = target_ctx[bu];
        const int pos0 = end_pos - mv;

        const std::vector<float> k_all =
            randn_bf16(rng, static_cast<std::size_t>(end_pos) * k_hkv * k_hd, 0.5);
        const std::vector<float> v_all =
            randn_bf16(rng, static_cast<std::size_t>(end_pos) * k_hkv * k_hd, 0.5);
        const std::vector<float> k_idx_all =
            randn_bf16(rng, static_cast<std::size_t>(end_pos) * k_idx_hd, 0.6);
        const std::vector<float> q_step =
            randn_bf16(rng, static_cast<std::size_t>(mv) * k_hq * k_hd, 0.5);
        const std::vector<float> gate_step =
            randn_bf16(rng, static_cast<std::size_t>(mv) * k_hq * k_hd, 0.8);
        const std::vector<float> q_idx_step =
            randn_bf16(rng, static_cast<std::size_t>(mv) * k_idx_hq * k_idx_hd, 0.6);

        DeviceArray<uint16_t> d_k_all(to_bf16(k_all));
        DeviceArray<uint16_t> d_v_all(to_bf16(v_all));
        DeviceArray<uint16_t> d_kidx_all(to_bf16(k_idx_all));

        for (SlotKvQsa* sl : {bat_slots[bu].get(), ref_slots[bu].get()}) {
            const attn::AttnSlotPointers sp = sl->ptrs(fmt);
            attn::GqaPackKv pk_hist{};
            pk_hist.format = fmt;
            pk_hist.k = d_k_all.get();
            pk_hist.v = d_v_all.get();
            pk_hist.tokens = pos0;
            pk_hist.pos0 = 0;
            pk_hist.k_cache = sp.k_cache;
            pk_hist.v_cache = sp.v_cache;
            pk_hist.aux_cache = sp.aux_cache;
            pk_hist.k_sink = sp.k_sink;
            pk_hist.v_sink = sp.v_sink;
            pk_hist.k_win = sp.k_win;
            pk_hist.v_win = sp.v_win;
            pk_hist.shape = shape;
            attn::gqa_pack_kv(pk_hist, ctx.stream.get());

            attn::QsaIndexAppend app_hist{};
            app_hist.k_raw = d_kidx_all.get();
            app_hist.k_norm_weight = d_idx_knorm.get();
            app_hist.norm_eps = 1e-6f;
            app_hist.rotary_dim = 64;
            app_hist.rope_theta = 10000000.0f;
            app_hist.head_dim = k_idx_hd;
            app_hist.compress_ratio = k_ratio;
            app_hist.tokens = pos0;
            app_hist.pos0 = 0;
            app_hist.k_raw_tail = sp.qsa_k_tail;
            app_hist.k_pool_fp8 = static_cast<uint8_t*>(sp.qsa_pool_fp8);
            attn::qsa_index_append(app_hist, ctx.stream.get());
        }

        const std::size_t row0 = static_cast<std::size_t>(b * m_stride);
        std::copy(q_step.begin(), q_step.end(), q_batch_h.begin() + row0 * k_hq * k_hd);
        std::copy(gate_step.begin(), gate_step.end(), gate_batch_h.begin() + row0 * k_hq * k_hd);
        std::copy(k_all.begin() + static_cast<std::ptrdiff_t>(pos0) * k_hkv * k_hd, k_all.end(),
                  k_batch_h.begin() + row0 * k_hkv * k_hd);
        std::copy(v_all.begin() + static_cast<std::ptrdiff_t>(pos0) * k_hkv * k_hd, v_all.end(),
                  v_batch_h.begin() + row0 * k_hkv * k_hd);
        std::copy(q_idx_step.begin(), q_idx_step.end(),
                  qidx_batch_h.begin() + row0 * k_idx_hq * k_idx_hd);
        std::copy(k_idx_all.begin() + static_cast<std::ptrdiff_t>(pos0) * k_idx_hd,
                  k_idx_all.end(), kidx_batch_h.begin() + row0 * k_idx_hd);

        const int qsa_blocks = math::ceil_div(end_pos, k_ratio);
        const int eff_keys =
            with_sparse_lane ? std::min(end_pos, std::max(k_budget, k_top_blocks * k_ratio))
                             : end_pos;
        const int eff_splits =
            std::clamp(math::ceil_div(std::max(1, eff_keys), with_sparse_lane ? 32 : 16), 1,
                       attn::k_gqa_max_splits);
        h_lanes[bu] = attn::AttnLaneControl{b, 1, pos0, pos0, mv, qsa_blocks, eff_splits, 0};

        const attn::AttnSlotPointers rsp = ref_slots[bu]->ptrs(fmt);
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
        DeviceArray<uint16_t> d_q_s(to_bf16(q_step));
        DeviceArray<uint16_t> d_gate_s(to_bf16(gate_step));

        attn::GqaPackKv pk_step{};
        pk_step.format = fmt;
        pk_step.k = d_k_all.get() + static_cast<std::size_t>(pos0) * k_hkv * k_hd;
        pk_step.v = d_v_all.get() + static_cast<std::size_t>(pos0) * k_hkv * k_hd;
        pk_step.tokens = mv;
        pk_step.pos_dev = d_pos.get();
        pk_step.k_cache = rsp.k_cache;
        pk_step.v_cache = rsp.v_cache;
        pk_step.aux_cache = rsp.aux_cache;
        pk_step.k_sink = rsp.k_sink;
        pk_step.v_sink = rsp.v_sink;
        pk_step.k_win = rsp.k_win;
        pk_step.v_win = rsp.v_win;
        pk_step.shape = shape;
        attn::gqa_pack_kv(pk_step, ctx.stream.get());

        attn::QsaIndexAppend app_step{};
        app_step.k_raw = d_kidx_all.get() + static_cast<std::size_t>(pos0) * k_idx_hd;
        app_step.k_norm_weight = d_idx_knorm.get();
        app_step.norm_eps = 1e-6f;
        app_step.rotary_dim = 64;
        app_step.rope_theta = 10000000.0f;
        app_step.head_dim = k_idx_hd;
        app_step.compress_ratio = k_ratio;
        app_step.tokens = mv;
        app_step.pos_dev = d_pos.get();
        app_step.k_raw_tail = rsp.qsa_k_tail;
        app_step.k_pool_fp8 = static_cast<uint8_t*>(rsp.qsa_pool_fp8);
        attn::qsa_index_append(app_step, ctx.stream.get());

        const bool lane_is_sparse = (end_pos > k_budget);
        DeviceArray<uint16_t> d_qidx_s(to_bf16(q_idx_step));
        DeviceArray<int32_t> d_sel_s(static_cast<std::size_t>(mv) * k_top_blocks);
        DeviceArray<int32_t> d_cnt_s(static_cast<std::size_t>(mv));
        DeviceArray<uint8_t> d_sel_ws_s(
            attn::qsa_index_select_scratch_bytes(mv, k_max_qsa_blocks));
        if (lane_is_sparse) {
            attn::QsaIndexSelect sel_s{};
            sel_s.q_idx = d_qidx_s.get();
            sel_s.k_pool_fp8 = static_cast<const uint8_t*>(rsp.qsa_pool_fp8);
            sel_s.m = mv;
            sel_s.q_heads = k_idx_hq;
            sel_s.head_dim = k_idx_hd;
            sel_s.compress_ratio = k_ratio;
            sel_s.budget_tokens = k_budget;
            sel_s.pos_dev = d_pos.get();
            sel_s.max_blocks = k_max_qsa_blocks;
            sel_s.scratch = d_sel_ws_s.get();
            sel_s.scratch_bytes = d_sel_ws_s.bytes();
            sel_s.selected_blocks = d_sel_s.get();
            sel_s.selected_counts = d_cnt_s.get();
            attn::qsa_index_select(sel_s, ctx.stream.get());
        }

        DeviceArray<uint8_t> d_dec_ws_s(attn::gqa_decode_scratch_bytes(mv, shape));
        DeviceArray<uint8_t> d_union_s(
            std::max<std::size_t>(16, attn::gqa_sparse_union_scratch_bytes(mv, k_top_blocks)));
        DeviceArray<uint16_t> d_out_s(static_cast<std::size_t>(mv) * k_hq * k_hd);
        attn::GqaDecode dec_s{};
        dec_s.q = d_q_s.get();
        dec_s.gate = d_gate_s.get();
        dec_s.m = mv;
        dec_s.format = fmt;
        dec_s.k_cache = rsp.k_cache;
        dec_s.v_cache = rsp.v_cache;
        dec_s.aux_cache = rsp.aux_cache;
        dec_s.k_sink = rsp.k_sink;
        dec_s.v_sink = rsp.v_sink;
        dec_s.k_win = rsp.k_win;
        dec_s.v_win = rsp.v_win;
        dec_s.pos_dev = d_pos.get();
        dec_s.max_ctx_tokens = k_max_ctx;
        dec_s.selected_blocks = lane_is_sparse ? d_sel_s.get() : nullptr;
        dec_s.top_blocks = lane_is_sparse ? k_top_blocks : 0;
        dec_s.compress_ratio = k_ratio;
        dec_s.budget_tokens = k_budget;
        dec_s.scratch = d_dec_ws_s.get();
        dec_s.scratch_bytes = d_dec_ws_s.bytes();
        dec_s.out = d_out_s.get();
        dec_s.shape = shape;
        dec_s.sparse_union_scratch = lane_is_sparse ? d_union_s.get() : nullptr;
        dec_s.sparse_union_scratch_bytes = lane_is_sparse ? d_union_s.bytes() : 0;
        attn::gqa_decode(dec_s, ctx.stream.get());
        ctx.sync();
        single_outs[bu] = bf16_download(d_out_s);
    }

    h_lanes[3] = attn::AttnLaneControl{3, 0, 0, 0, 0, 0, 1, 0};

    DeviceArray<attn::AttnLaneControl> d_lanes(
        std::span<const attn::AttnLaneControl>(h_lanes.data(), h_lanes.size()));
    DeviceArray<attn::AttnSlotPointers> d_slots(h_slot_ptrs);
    DeviceArray<uint16_t> d_q_bat(to_bf16(q_batch_h));
    DeviceArray<uint16_t> d_gate_bat(to_bf16(gate_batch_h));
    DeviceArray<uint16_t> d_k_bat(to_bf16(k_batch_h));
    DeviceArray<uint16_t> d_v_bat(to_bf16(v_batch_h));
    DeviceArray<uint16_t> d_qidx_bat(to_bf16(qidx_batch_h));
    DeviceArray<uint16_t> d_kidx_bat(to_bf16(kidx_batch_h));

    attn::GqaPackKvBatched pk_bat{};
    pk_bat.format = fmt;
    pk_bat.k = d_k_bat.get();
    pk_bat.v = d_v_bat.get();
    pk_bat.b_bucket = k_b;
    pk_bat.m_stride = m_stride;
    pk_bat.lanes_dev = d_lanes.get();
    pk_bat.slots_dev = d_slots.get();
    pk_bat.shape = shape;
    attn::gqa_pack_kv_batched(pk_bat, ctx.stream.get());

    DeviceArray<int32_t> d_sel_bat(static_cast<std::size_t>(total_rows) * k_top_blocks);
    DeviceArray<int32_t> d_cnt_bat(static_cast<std::size_t>(total_rows));
    DeviceArray<uint8_t> d_sel_ws_bat(
        attn::qsa_batch_index_select_scratch_bytes(k_b, m_stride, k_max_qsa_blocks));
    if (with_sparse_lane) {
        attn::QsaIndexSelectBatched sel_bat{};
        sel_bat.q_idx = d_qidx_bat.get();
        sel_bat.k_raw = d_kidx_bat.get();
        sel_bat.k_norm_weight = d_idx_knorm.get();
        sel_bat.norm_eps = 1e-6f;
        sel_bat.rotary_dim = 64;
        sel_bat.rope_theta = 10000000.0f;
        sel_bat.b_bucket = k_b;
        sel_bat.m_stride = m_stride;
        sel_bat.q_heads = k_idx_hq;
        sel_bat.head_dim = k_idx_hd;
        sel_bat.compress_ratio = k_ratio;
        sel_bat.budget_tokens = k_budget;
        sel_bat.max_qsa_blocks = k_max_qsa_blocks;
        sel_bat.lanes_dev = d_lanes.get();
        sel_bat.slots_dev = d_slots.get();
        sel_bat.scratch = d_sel_ws_bat.get();
        sel_bat.scratch_bytes = d_sel_ws_bat.bytes();
        sel_bat.selected_blocks = d_sel_bat.get();
        sel_bat.selected_counts = d_cnt_bat.get();
        attn::qsa_index_select_batched(sel_bat, ctx.stream.get());
    } else {
        attn::QsaIndexAppendBatched app_bat{};
        app_bat.k_raw = d_kidx_bat.get();
        app_bat.k_norm_weight = d_idx_knorm.get();
        app_bat.norm_eps = 1e-6f;
        app_bat.rotary_dim = 64;
        app_bat.rope_theta = 10000000.0f;
        app_bat.head_dim = k_idx_hd;
        app_bat.compress_ratio = k_ratio;
        app_bat.b_bucket = k_b;
        app_bat.m_stride = m_stride;
        app_bat.lanes_dev = d_lanes.get();
        app_bat.slots_dev = d_slots.get();
        attn::qsa_index_append_only_batched(app_bat, ctx.stream.get());
    }

    DeviceArray<uint8_t> d_dec_ws_bat(attn::gqa_batch_decode_scratch_bytes(k_b, m_stride, shape));
    DeviceArray<uint8_t> d_union_bat(std::max<std::size_t>(
        16, attn::gqa_batch_sparse_union_scratch_bytes(k_b, m_stride, k_top_blocks)));
    std::vector<uint16_t> out_poison(static_cast<std::size_t>(total_rows) * k_hq * k_hd, 0x7FC0u);
    DeviceArray<uint16_t> d_out_bat(out_poison);

    attn::GqaDecodeBatched dec_bat{};
    dec_bat.q = d_q_bat.get();
    dec_bat.gate = d_gate_bat.get();
    dec_bat.b_bucket = k_b;
    dec_bat.m_stride = m_stride;
    dec_bat.format = fmt;
    dec_bat.lanes_dev = d_lanes.get();
    dec_bat.slots_dev = d_slots.get();
    dec_bat.max_ctx_tokens = k_max_ctx;
    dec_bat.sparse_qsa = with_sparse_lane;
    dec_bat.selected_blocks = with_sparse_lane ? d_sel_bat.get() : nullptr;
    dec_bat.top_blocks = with_sparse_lane ? k_top_blocks : 0;
    dec_bat.compress_ratio = k_ratio;
    dec_bat.budget_tokens = k_budget;
    dec_bat.scratch = d_dec_ws_bat.get();
    dec_bat.scratch_bytes = d_dec_ws_bat.bytes();
    dec_bat.out = d_out_bat.get();
    dec_bat.shape = shape;
    dec_bat.sparse_union_scratch = with_sparse_lane ? d_union_bat.get() : nullptr;
    dec_bat.sparse_union_scratch_bytes = with_sparse_lane ? d_union_bat.bytes() : 0;
    attn::gqa_decode_batched(dec_bat, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got_bat = bf16_download(d_out_bat);
    for (float v : got_bat) {
        SEPPIA_TEST_CHECK(std::isfinite(v));
    }

    double worst_lane_diff = 0.0;
    for (int b = 0; b < 3; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const int mv = m_valids[bu];
        const std::size_t off = static_cast<std::size_t>(b * m_stride) * k_hq * k_hd;
        const std::size_t cnt = static_cast<std::size_t>(mv) * k_hq * k_hd;
        const DiffMetrics dm =
            measure_diff(std::span<const float>(got_bat.data() + off, cnt), single_outs[bu]);
        SEPPIA_TEST_CHECK(dm.max_abs < 1.0e-3);
        worst_lane_diff = std::max(worst_lane_diff, dm.max_abs);
        for (int t = mv; t < m_stride; ++t) {
            const std::size_t pad_off =
                static_cast<std::size_t>(b * m_stride + t) * k_hq * k_hd;
            for (std::size_t d = 0; d < static_cast<std::size_t>(k_hq * k_hd); ++d) {
                SEPPIA_TEST_CHECK(got_bat[pad_off + d] == 0.0f);
            }
        }
    }

    const std::size_t dummy_off = static_cast<std::size_t>(3 * m_stride) * k_hq * k_hd;
    for (std::size_t i = 0; i < static_cast<std::size_t>(m_stride) * k_hq * k_hd; ++i) {
        SEPPIA_TEST_CHECK(got_bat[dummy_off + i] == 0.0f);
    }
    SEPPIA_TEST_CHECK(bat_slots[3]->qsa_tail.download() == dummy_tail_sentinel);
    SEPPIA_TEST_CHECK(bat_slots[3]->qsa_pool.download() == dummy_pool_sentinel);
    if (fmt == kv::Format::bf16) {
        SEPPIA_TEST_CHECK(bat_slots[3]->k_bf16.download() == dummy_kv_sentinel);
        SEPPIA_TEST_CHECK(bat_slots[3]->v_bf16.download() == dummy_kv_sentinel);
    } else {
        SEPPIA_TEST_CHECK(bat_slots[3]->k_win.download() == dummy_kv_sentinel);
        SEPPIA_TEST_CHECK(bat_slots[3]->v_win.download() == dummy_kv_sentinel);
    }

    std::printf(
        "PASS [gqa_qsa_batched fmt=%-6s m_stride=%d sparse=%d ctx={%d,%d,%d,dummy}] "
        "max|bat-single|=%.3e dummy_mutated=0\n",
        std::string(kv::name_of(fmt)).c_str(), m_stride, with_sparse_lane ? 1 : 0, target_ctx[0],
        target_ctx[1], target_ctx[2], worst_lane_diff);
}

void test_batched_gqa_qsa_heterogeneous(const GpuContext& ctx) {
    for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal42}) {
        run_batched_gqa_qsa_case(ctx, fmt, 1, false);
        run_batched_gqa_qsa_case(ctx, fmt, 1, true);
        run_batched_gqa_qsa_case(ctx, fmt, 4, false);
        run_batched_gqa_qsa_case(ctx, fmt, 4, true);
    }
}

void test_batched_gdn_conv_recurrent_replay(const GpuContext& ctx) {
    Rng rng(0x6A04ULL);
    gdn::Shape shape{};
    shape.k_heads = 16;
    shape.v_heads = 32;
    shape.head_dim = 128;
    shape.conv_k = 4;
    shape.rms_eps = 1e-6f;
    shape.head_map = gdn::HeadMap::tiled;

    constexpr int k_b = 4;
    constexpr int k_m = 8;
    constexpr int k_layers = 2;
    const int qkv_dim = shape.qkv_dim();
    const int key_dim = shape.key_dim();
    const int val_dim = shape.value_dim();
    const std::size_t conv_elems = shape.conv_state_elems();
    const std::size_t rec_elems = shape.recurrent_state_elems();

    const std::array<int, k_b> m_valids = {1, 4, 7, 0};
    const std::array<int, k_b> accept_idxs = {0, 2, 5, -1};

    {
        const std::vector<float> conv_w =
            randn(rng, static_cast<std::size_t>(qkv_dim) * shape.conv_k, 0.25);
        std::vector<float> a_log = randn(rng, static_cast<std::size_t>(shape.v_heads), 0.3, -0.5);
        for (float& v : a_log) v = -std::exp(v);
        const std::vector<float> dt_bias =
            randn(rng, static_cast<std::size_t>(shape.v_heads), 0.25, -0.2);

        const std::vector<float> x_all =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * qkv_dim, 0.5);
        const std::vector<float> a_all =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * shape.v_heads, 0.7);
        const std::vector<float> b_all =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * shape.v_heads, 0.7);

        DeviceArray<float> d_conv_w(conv_w);
        DeviceArray<float> d_a_log(a_log);
        DeviceArray<float> d_dt_bias(dt_bias);
        DeviceArray<uint16_t> d_x(to_bf16(x_all));
        DeviceArray<uint16_t> d_a(to_bf16(a_all));
        DeviceArray<uint16_t> d_b(to_bf16(b_all));

        std::vector<std::vector<float>> init_conv(k_b);
        std::vector<std::vector<float>> init_rec(k_b);
        std::vector<DeviceArray<float>> d_conv_bat;
        std::vector<DeviceArray<float>> d_rec_bat;
        std::vector<DeviceArray<float>> d_conv_ref;
        std::vector<DeviceArray<float>> d_rec_ref;
        std::vector<gdn::BatchSlotPointers> h_slots(k_b);

        for (int s = 0; s < k_b; ++s) {
            init_conv[static_cast<std::size_t>(s)] = randn(rng, conv_elems, 0.3);
            init_rec[static_cast<std::size_t>(s)] = randn(rng, rec_elems, 0.2);
            d_conv_bat.emplace_back(init_conv[static_cast<std::size_t>(s)]);
            d_rec_bat.emplace_back(init_rec[static_cast<std::size_t>(s)]);
            d_conv_ref.emplace_back(init_conv[static_cast<std::size_t>(s)]);
            d_rec_ref.emplace_back(init_rec[static_cast<std::size_t>(s)]);
            h_slots[static_cast<std::size_t>(s)] =
                gdn::BatchSlotPointers{d_conv_bat.back().get(), d_rec_bat.back().get(), nullptr};
        }

        std::array<gdn::BatchLaneControl, k_b> h_lanes = {{
            {0, 1, m_valids[0], -1},
            {1, 1, m_valids[1], -1},
            {2, 1, m_valids[2], -1},
            {3, 0, 0, -1},
        }};
        DeviceArray<gdn::BatchSlotPointers> d_slots(h_slots);
        DeviceArray<gdn::BatchLaneControl> d_lanes(
            std::span<const gdn::BatchLaneControl>(h_lanes.data(), h_lanes.size()));
        DeviceArray<uint16_t> d_conv_out_bat(static_cast<std::size_t>(k_b * k_m) * qkv_dim);
        DeviceArray<uint16_t> d_rec_out_bat(static_cast<std::size_t>(k_b * k_m) * val_dim);

        gdn::conv1d_silu_batched(reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                 d_conv_w.get(), d_slots.get(), d_lanes.get(),
                                 reinterpret_cast<__nv_bfloat16*>(d_conv_out_bat.get()), k_b, k_m,
                                 qkv_dim, shape.conv_k, ctx.stream.get(), false, true);
        const auto* qp = reinterpret_cast<const __nv_bfloat16*>(d_conv_out_bat.get());
        gdn::recurrent_step_fused_batched(
            shape, qp, qp + key_dim, qp + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim,
            reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt_bias.get(),
            true, d_slots.get(), d_lanes.get(),
            reinterpret_cast<__nv_bfloat16*>(d_rec_out_bat.get()), k_b, k_m, ctx.stream.get(), true,
            shape.v_heads);

        std::array<std::vector<float>, 3> ref_outs;
        for (int b = 0; b < 3; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int mv = m_valids[bu];
            const std::size_t r0 = static_cast<std::size_t>(b * k_m);
            DeviceArray<uint16_t> d_co_s(static_cast<std::size_t>(mv) * qkv_dim);
            DeviceArray<uint16_t> d_ro_s(static_cast<std::size_t>(mv) * val_dim);
            gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get() + r0 * qkv_dim),
                             d_conv_w.get(), d_conv_ref[bu].get(), d_conv_ref[bu].get(),
                             reinterpret_cast<__nv_bfloat16*>(d_co_s.get()), mv, qkv_dim,
                             shape.conv_k, ctx.stream.get());
            const auto* qs = reinterpret_cast<const __nv_bfloat16*>(d_co_s.get());
            gdn::recurrent_step_fused(
                shape, qs, qs + key_dim, qs + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim,
                reinterpret_cast<const __nv_bfloat16*>(d_a.get() + r0 * shape.v_heads),
                reinterpret_cast<const __nv_bfloat16*>(d_b.get() + r0 * shape.v_heads),
                d_a_log.get(), d_dt_bias.get(), true, d_rec_ref[bu].get(), d_rec_ref[bu].get(),
                reinterpret_cast<__nv_bfloat16*>(d_ro_s.get()), mv, ctx.stream.get(), nullptr, -1,
                shape.v_heads);
            ctx.sync();
            ref_outs[bu] = bf16_download(d_ro_s);
        }
        ctx.sync();

        const std::vector<float> got_out = bf16_download(d_rec_out_bat);
        double worst_out = 0.0;
        double worst_conv_st = 0.0;
        double worst_rec_st = 0.0;
        for (int b = 0; b < 3; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int mv = m_valids[bu];
            const DiffMetrics d_o = measure_diff(
                std::span<const float>(got_out.data() + static_cast<std::size_t>(b * k_m) * val_dim,
                                       static_cast<std::size_t>(mv) * val_dim),
                ref_outs[bu]);
            const DiffMetrics d_cs =
                measure_diff(d_conv_bat[bu].download(), d_conv_ref[bu].download());
            const DiffMetrics d_rs =
                measure_diff(d_rec_bat[bu].download(), d_rec_ref[bu].download());
            SEPPIA_TEST_CHECK(d_o.max_abs < 1.0e-5);
            SEPPIA_TEST_CHECK(d_cs.max_abs < 1.0e-5);
            SEPPIA_TEST_CHECK(d_rs.max_abs < 1.0e-5);
            worst_out = std::max(worst_out, d_o.max_abs);
            worst_conv_st = std::max(worst_conv_st, d_cs.max_abs);
            worst_rec_st = std::max(worst_rec_st, d_rs.max_abs);
        }
        SEPPIA_TEST_CHECK(d_conv_bat[3].download() == init_conv[3]);
        SEPPIA_TEST_CHECK(d_rec_bat[3].download() == init_rec[3]);
        std::printf(
            "PASS [gdn_batched direct m={1,4,7,dummy}] max|out|=%.3e max|conv_state|=%.3e "
            "max|rec_state|=%.3e dummy_mutated=0\n",
            worst_out, worst_conv_st, worst_rec_st);
    }

    {
        std::vector<DeviceArray<float>> d_conv_w;
        std::vector<DeviceArray<float>> d_a_log;
        std::vector<DeviceArray<float>> d_dt_bias;
        std::vector<DeviceArray<uint16_t>> d_x;
        std::vector<DeviceArray<uint16_t>> d_conv_out;
        std::vector<DeviceArray<uint16_t>> d_a;
        std::vector<DeviceArray<uint16_t>> d_b;
        std::vector<std::vector<DeviceArray<float>>> d_conv_bat(k_layers);
        std::vector<std::vector<DeviceArray<float>>> d_rec_bat(k_layers);
        std::vector<std::vector<DeviceArray<float>>> d_snap_bat(k_layers);
        std::vector<std::vector<DeviceArray<float>>> d_conv_ref(k_layers);
        std::vector<std::vector<DeviceArray<float>>> d_rec_ref(k_layers);
        std::vector<std::vector<float>> dummy_conv_init(k_layers);
        std::vector<std::vector<float>> dummy_rec_init(k_layers);
        std::vector<DeviceArray<gdn::BatchSlotPointers>> d_layer_slots;

        for (int l = 0; l < k_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            d_conv_w.emplace_back(
                randn(rng, static_cast<std::size_t>(qkv_dim) * shape.conv_k, 0.25));
            std::vector<float> al = randn(rng, static_cast<std::size_t>(shape.v_heads), 0.3, -0.5);
            for (float& v : al) v = -std::exp(v);
            d_a_log.emplace_back(al);
            d_dt_bias.emplace_back(randn(rng, static_cast<std::size_t>(shape.v_heads), 0.25, -0.2));
            d_x.emplace_back(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * qkv_dim, 0.5)));
            d_conv_out.emplace_back(static_cast<std::size_t>(k_b * k_m) * qkv_dim);
            d_a.emplace_back(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * shape.v_heads, 0.7)));
            d_b.emplace_back(
                to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * shape.v_heads, 0.7)));

            std::vector<gdn::BatchSlotPointers> hsl(k_b);
            for (int s = 0; s < k_b; ++s) {
                const std::vector<float> ic = randn(rng, conv_elems, 0.3);
                const std::vector<float> ir = randn(rng, rec_elems, 0.2);
                if (s == 3) {
                    dummy_conv_init[lu] = ic;
                    dummy_rec_init[lu] = ir;
                }
                d_conv_bat[lu].emplace_back(ic);
                d_rec_bat[lu].emplace_back(ir);
                d_snap_bat[lu].emplace_back(static_cast<std::size_t>(k_m) * conv_elems);
                d_conv_ref[lu].emplace_back(ic);
                d_rec_ref[lu].emplace_back(ir);
                hsl[static_cast<std::size_t>(s)] = gdn::BatchSlotPointers{
                    d_conv_bat[lu].back().get(),
                    d_rec_bat[lu].back().get(),
                    d_snap_bat[lu].back().get(),
                };
            }
            d_layer_slots.emplace_back(hsl);
        }

        std::array<gdn::BatchLaneControl, k_b> h_ver_lanes = {{
            {0, 1, m_valids[0], -1},
            {1, 1, m_valids[1], -1},
            {2, 1, m_valids[2], -1},
            {3, 0, 0, -1},
        }};
        std::array<gdn::BatchLaneControl, k_b> h_com_lanes = {{
            {0, 1, m_valids[0], accept_idxs[0]},
            {1, 1, m_valids[1], accept_idxs[1]},
            {2, 1, m_valids[2], accept_idxs[2]},
            {3, 0, 0, -1},
        }};
        DeviceArray<gdn::BatchLaneControl> d_ver_lanes(
            std::span<const gdn::BatchLaneControl>(h_ver_lanes.data(), h_ver_lanes.size()));
        DeviceArray<gdn::BatchLaneControl> d_com_lanes(
            std::span<const gdn::BatchLaneControl>(h_com_lanes.data(), h_com_lanes.size()));
        DeviceArray<uint16_t> d_ver_out(static_cast<std::size_t>(k_b * k_m) * val_dim);

        std::vector<const gdn::BatchSlotPointers*> h_slots_tbl(k_layers);
        std::vector<const __nv_bfloat16*> h_co_tbl(k_layers);
        std::vector<const __nv_bfloat16*> h_a_tbl(k_layers);
        std::vector<const __nv_bfloat16*> h_b_tbl(k_layers);
        std::vector<const float*> h_alog_tbl(k_layers);
        std::vector<const float*> h_dt_tbl(k_layers);

        for (int l = 0; l < k_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            gdn::conv1d_silu_batched(
                reinterpret_cast<const __nv_bfloat16*>(d_x[lu].get()), d_conv_w[lu].get(),
                d_layer_slots[lu].get(), d_ver_lanes.get(),
                reinterpret_cast<__nv_bfloat16*>(d_conv_out[lu].get()), k_b, k_m, qkv_dim,
                shape.conv_k, ctx.stream.get(), true, false);
            const auto* qp = reinterpret_cast<const __nv_bfloat16*>(d_conv_out[lu].get());
            gdn::recurrent_step_fused_batched(
                shape, qp, qp + key_dim, qp + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim,
                reinterpret_cast<const __nv_bfloat16*>(d_a[lu].get()),
                reinterpret_cast<const __nv_bfloat16*>(d_b[lu].get()), d_a_log[lu].get(),
                d_dt_bias[lu].get(), true, d_layer_slots[lu].get(), d_ver_lanes.get(),
                reinterpret_cast<__nv_bfloat16*>(d_ver_out.get()), k_b, k_m, ctx.stream.get(),
                false, shape.v_heads);

            h_slots_tbl[lu] = d_layer_slots[lu].get();
            h_co_tbl[lu] = qp;
            h_a_tbl[lu] = reinterpret_cast<const __nv_bfloat16*>(d_a[lu].get());
            h_b_tbl[lu] = reinterpret_cast<const __nv_bfloat16*>(d_b[lu].get());
            h_alog_tbl[lu] = d_a_log[lu].get();
            h_dt_tbl[lu] = d_dt_bias[lu].get();
        }

        DeviceArray<const gdn::BatchSlotPointers*> d_slots_tbl(h_slots_tbl);
        DeviceArray<const __nv_bfloat16*> d_co_tbl(h_co_tbl);
        DeviceArray<const __nv_bfloat16*> d_a_tbl(h_a_tbl);
        DeviceArray<const __nv_bfloat16*> d_b_tbl(h_b_tbl);
        DeviceArray<const float*> d_alog_tbl(h_alog_tbl);
        DeviceArray<const float*> d_dt_tbl(h_dt_tbl);

        gdn::BatchReplayCommitParams rp{};
        rp.shape = shape;
        rp.num_layers = k_layers;
        rp.b_bucket = k_b;
        rp.m_stride = k_m;
        rp.ba_stride = shape.v_heads;
        rp.a_is_neg_exp = true;
        rp.commit_conv_snap = true;
        rp.slots_dev = d_slots_tbl.get();
        rp.lanes_dev = d_com_lanes.get();
        rp.conv_out_dev = d_co_tbl.get();
        rp.a_dev = d_a_tbl.get();
        rp.b_dev = d_b_tbl.get();
        rp.a_log_dev = d_alog_tbl.get();
        rp.dt_bias_dev = d_dt_tbl.get();
        gdn::commit_replay_batched(rp, ctx.stream.get());

        for (int l = 0; l < k_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            for (int b = 0; b < 3; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                const int clen = accept_idxs[bu] + 1;
                const std::size_t r0 = static_cast<std::size_t>(b * k_m);
                DeviceArray<uint16_t> d_co_s(static_cast<std::size_t>(clen) * qkv_dim);
                DeviceArray<uint16_t> d_ro_s(static_cast<std::size_t>(clen) * val_dim);
                gdn::conv1d_silu(
                    reinterpret_cast<const __nv_bfloat16*>(d_x[lu].get() + r0 * qkv_dim),
                    d_conv_w[lu].get(), d_conv_ref[lu][bu].get(), d_conv_ref[lu][bu].get(),
                    reinterpret_cast<__nv_bfloat16*>(d_co_s.get()), clen, qkv_dim, shape.conv_k,
                    ctx.stream.get());
                const auto* qs = reinterpret_cast<const __nv_bfloat16*>(d_co_s.get());
                for (int t = 0; t < clen; ++t) {
                    const std::size_t toff = static_cast<std::size_t>(t) * qkv_dim;
                    const std::size_t goff = (r0 + static_cast<std::size_t>(t)) * shape.v_heads;
                    gdn::recurrent_step_fused(
                        shape, qs + toff, qs + toff + key_dim, qs + toff + 2 * key_dim, qkv_dim,
                        qkv_dim, qkv_dim,
                        reinterpret_cast<const __nv_bfloat16*>(d_a[lu].get() + goff),
                        reinterpret_cast<const __nv_bfloat16*>(d_b[lu].get() + goff),
                        d_a_log[lu].get(), d_dt_bias[lu].get(), true, d_rec_ref[lu][bu].get(),
                        d_rec_ref[lu][bu].get(), reinterpret_cast<__nv_bfloat16*>(d_ro_s.get()), 1,
                        ctx.stream.get(), nullptr, -1, shape.v_heads);
                }
            }
        }
        ctx.sync();

        double worst_conv_replay = 0.0;
        double worst_rec_replay = 0.0;
        for (int l = 0; l < k_layers; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            for (int b = 0; b < 3; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                const DiffMetrics dc =
                    measure_diff(d_conv_bat[lu][bu].download(), d_conv_ref[lu][bu].download());
                const DiffMetrics dr =
                    measure_diff(d_rec_bat[lu][bu].download(), d_rec_ref[lu][bu].download());
                SEPPIA_TEST_CHECK(dc.max_abs == 0.0);
                SEPPIA_TEST_CHECK(dr.max_abs < 1.0e-5);
                worst_conv_replay = std::max(worst_conv_replay, dc.max_abs);
                worst_rec_replay = std::max(worst_rec_replay, dr.max_abs);
            }
            SEPPIA_TEST_CHECK(d_conv_bat[lu][3].download() == dummy_conv_init[lu]);
            SEPPIA_TEST_CHECK(d_rec_bat[lu][3].download() == dummy_rec_init[lu]);
        }
        std::printf(
            "PASS [gdn_commit_replay_batched L=%d clen={1,3,6,dummy}] max|conv_snap|=%.3e "
            "max|rec_state|=%.3e dummy_mutated=0\n",
            k_layers, worst_conv_replay, worst_rec_replay);
    }
}

void test_batched_qwen4_ple_snap_penalties(const GpuContext& ctx) {
    Rng rng(0x6A05ULL);

    {
        constexpr int k_b = 4;
        constexpr int k_m = 8;
        constexpr int k_channels = 2048;
        constexpr int k_conv_k = 4;
        constexpr int k_dilation = 3;
        constexpr std::size_t k_state_elems = 9u * k_channels;

        const std::array<int, k_b> m_valids = {2, 5, 7, 0};
        const std::array<int, k_b> accept_idxs = {0, 3, 5, -1};

        const std::vector<float> conv_w = randn(rng, k_channels * k_conv_k, 0.3);
        const std::vector<float> x_norm =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * k_channels, 0.6);
        const std::vector<float> gated_val =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * k_channels, 0.5);
        const std::vector<float> hc_init =
            randn_bf16(rng, static_cast<std::size_t>(k_b * k_m) * k_channels, 0.7);

        DeviceArray<float> d_conv_w(conv_w);
        DeviceArray<uint16_t> d_xnorm(to_bf16(x_norm));
        DeviceArray<uint16_t> d_gval(to_bf16(gated_val));
        DeviceArray<uint16_t> d_hc_bat(to_bf16(hc_init));

        std::vector<std::vector<float>> init_states(k_b);
        std::vector<DeviceArray<float>> d_states_bat;
        std::vector<DeviceArray<float>> d_snaps_bat;
        std::vector<DeviceArray<float>> d_states_ref;
        std::vector<float*> h_state_ptrs(k_b);
        std::vector<float*> h_snap_ptrs(k_b);
        std::vector<q4k::SnapCopyDesc> h_descs(k_b);

        for (int s = 0; s < k_b; ++s) {
            init_states[static_cast<std::size_t>(s)] = randn(rng, k_state_elems, 0.25);
            d_states_bat.emplace_back(init_states[static_cast<std::size_t>(s)]);
            d_snaps_bat.emplace_back(static_cast<std::size_t>(k_m) * k_state_elems);
            d_states_ref.emplace_back(init_states[static_cast<std::size_t>(s)]);
            h_state_ptrs[static_cast<std::size_t>(s)] = d_states_bat.back().get();
            h_snap_ptrs[static_cast<std::size_t>(s)] = d_snaps_bat.back().get();
            h_descs[static_cast<std::size_t>(s)] = q4k::SnapCopyDesc{
                d_snaps_bat.back().get(),
                d_states_bat.back().get(),
                static_cast<uint32_t>(k_state_elems),
            };
        }

        DeviceArray<float*> d_state_ptrs(h_state_ptrs);
        DeviceArray<float*> d_snap_ptrs(h_snap_ptrs);
        DeviceArray<q4k::SnapCopyDesc> d_descs(h_descs);

        std::array<q4k::Qwen4BatchLaneDesc, k_b> h_lanes = {{
            {0, 1, 10, 10, m_valids[0], accept_idxs[0]},
            {1, 1, 50, 50, m_valids[1], accept_idxs[1]},
            {2, 1, 90, 90, m_valids[2], accept_idxs[2]},
            {3, 0, 0, 0, 0, -1},
        }};
        DeviceArray<q4k::Qwen4BatchLaneDesc> d_lanes(
            std::span<const q4k::Qwen4BatchLaneDesc>(h_lanes.data(), h_lanes.size()));

        q4k::ple_dilated_conv1d_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_xnorm.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_gval.get()), d_conv_w.get(),
            d_state_ptrs.get(), d_snap_ptrs.get(),
            reinterpret_cast<__nv_bfloat16*>(d_hc_bat.get()), d_lanes.get(), k_b, k_m, k_channels,
            k_conv_k, k_dilation, true, ctx.stream.get());
        q4k::commit_snap_states_batched(d_descs.get(), 1, d_lanes.get(), k_b, ctx.stream.get());

        std::array<std::vector<float>, 3> ref_hcs;
        for (int b = 0; b < 3; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int mv = m_valids[bu];
            const int commit_toks = accept_idxs[bu] + 1;
            const std::size_t off = static_cast<std::size_t>(b * k_m) * k_channels;
            std::vector<float> hc_slice(hc_init.begin() + static_cast<std::ptrdiff_t>(off),
                                        hc_init.begin() +
                                            static_cast<std::ptrdiff_t>(off + mv * k_channels));
            DeviceArray<uint16_t> d_hc_s(to_bf16(hc_slice));
            q4k::ple_dilated_conv1d_silu_add(
                reinterpret_cast<const __nv_bfloat16*>(d_xnorm.get() + off),
                reinterpret_cast<const __nv_bfloat16*>(d_gval.get() + off), d_conv_w.get(),
                d_states_ref[bu].get(), d_states_ref[bu].get(),
                reinterpret_cast<__nv_bfloat16*>(d_hc_s.get()), mv, k_channels, k_conv_k,
                k_dilation, ctx.stream.get(), nullptr, commit_toks);
            ctx.sync();
            ref_hcs[bu] = bf16_download(d_hc_s);
        }
        ctx.sync();

        const std::vector<float> got_hc = bf16_download(d_hc_bat);
        double worst_hc = 0.0;
        double worst_state = 0.0;
        for (int b = 0; b < 3; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int mv = m_valids[bu];
            const std::size_t off = static_cast<std::size_t>(b * k_m) * k_channels;
            const DiffMetrics dh = measure_diff(
                std::span<const float>(got_hc.data() + off,
                                       static_cast<std::size_t>(mv) * k_channels),
                ref_hcs[bu]);
            const DiffMetrics ds =
                measure_diff(d_states_bat[bu].download(), d_states_ref[bu].download());
            SEPPIA_TEST_CHECK(dh.max_abs == 0.0);
            SEPPIA_TEST_CHECK(ds.max_abs == 0.0);
            worst_hc = std::max(worst_hc, dh.max_abs);
            worst_state = std::max(worst_state, ds.max_abs);
        }
        SEPPIA_TEST_CHECK(d_states_bat[3].download() == init_states[3]);
        std::printf(
            "PASS [ple_dilated_conv1d_batched + commit_snap_states_batched] max|hc|=%.3e "
            "max|state|=%.3e dummy_mutated=0\n",
            worst_hc, worst_state);
    }

    {
        constexpr int k_b = 4;
        constexpr int k_m = 4;
        constexpr int k_vocab = 256;
        constexpr uint32_t k_prompt_bit = 0x80000000u;

        std::vector<uint32_t> pen_init(static_cast<std::size_t>(k_b) * k_vocab, 0u);
        pen_init[0 * k_vocab + 5] = k_prompt_bit;
        pen_init[0 * k_vocab + 6] = k_prompt_bit;
        pen_init[0 * k_vocab + 7] = k_prompt_bit | 2u;
        pen_init[0 * k_vocab + 8] = 3u;

        pen_init[1 * k_vocab + 10] = k_prompt_bit;
        pen_init[1 * k_vocab + 11] = k_prompt_bit | 1u;
        pen_init[1 * k_vocab + 12] = 2u;

        pen_init[3 * k_vocab + 5] = k_prompt_bit | 4u;

        std::vector<float> logits_init(static_cast<std::size_t>(k_b * k_m) * k_vocab, 0.0f);
        for (std::size_t i = 0; i < logits_init.size(); ++i) {
            logits_init[i] = ((i & 1u) == 0u) ? 4.0f : -3.0f;
        }
        logits_init[(0 * k_m + 0) * k_vocab + 5] = 6.0f;
        logits_init[(0 * k_m + 0) * k_vocab + 6] = -6.0f;
        logits_init[(0 * k_m + 0) * k_vocab + 7] = 6.0f;
        logits_init[(0 * k_m + 0) * k_vocab + 8] = -6.0f;

        const std::array<q4k::PenaltyParams, k_b> h_params = {{
            {1.5f, 0.25f, 0.5f},
            {2.0f, 0.4f, 0.75f},
            {1.0f, 0.0f, 0.0f},
            {2.0f, 1.0f, 1.0f},
        }};
        const std::array<q4k::Qwen4BatchLaneDesc, k_b> h_lanes = {{
            {0, 1, 0, 0, 3, 1},
            {1, 1, 0, 0, 4, 2},
            {2, 1, 0, 0, 2, 0},
            {3, 0, 0, 0, 0, -1},
        }};
        std::vector<int32_t> step_toks(static_cast<std::size_t>(k_b * k_m), -1);
        step_toks[0 * k_m + 0] = 5;
        step_toks[0 * k_m + 1] = 5;
        step_toks[0 * k_m + 2] = 9;
        step_toks[1 * k_m + 0] = 10;
        step_toks[1 * k_m + 1] = 15;
        step_toks[1 * k_m + 2] = 15;
        step_toks[1 * k_m + 3] = 11;
        step_toks[3 * k_m + 0] = 5;

        DeviceArray<uint32_t> d_pen(pen_init);
        DeviceArray<float> d_logits_plain(logits_init);
        DeviceArray<float> d_logits_step(logits_init);
        DeviceArray<q4k::PenaltyParams> d_params(
            std::span<const q4k::PenaltyParams>(h_params.data(), h_params.size()));
        DeviceArray<q4k::Qwen4BatchLaneDesc> d_lanes(
            std::span<const q4k::Qwen4BatchLaneDesc>(h_lanes.data(), h_lanes.size()));
        DeviceArray<int32_t> d_step_toks(step_toks);

        q4k::apply_penalties_batched(d_logits_plain.get(), d_pen.get(), d_params.get(),
                                     d_lanes.get(), k_b, k_m, k_vocab, ctx.stream.get());
        q4k::apply_penalties_batched(d_logits_step.get(), d_pen.get(), d_params.get(),
                                     d_lanes.get(), k_b, k_m, k_vocab, ctx.stream.get(),
                                     d_step_toks.get(), 1);
        q4k::record_penalty_tokens_batched(d_pen.get(), d_step_toks.get(), d_lanes.get(), k_b, k_m,
                                           k_vocab, ctx.stream.get(), true);
        ctx.sync();

        const auto got_plain = d_logits_plain.download();
        const auto got_step = d_logits_step.download();
        const auto got_pen = d_pen.download();

        SEPPIA_TEST_NEAR(got_plain[5], 6.0f / 1.5f, 1e-6f);
        SEPPIA_TEST_NEAR(got_plain[6], -6.0f * 1.5f, 1e-6f);
        SEPPIA_TEST_NEAR(got_plain[7], (6.0f / 1.5f) - (2.0f * 0.25f + 0.5f), 1e-6f);
        SEPPIA_TEST_NEAR(got_plain[8], (-6.0f * 1.5f) - (3.0f * 0.25f + 0.5f), 1e-6f);

        const float row1_tok5_base = logits_init[(0 * k_m + 1) * k_vocab + 5];
        const float row1_tok5_exp =
            ((row1_tok5_base > 0.0f) ? (row1_tok5_base / 1.5f) : (row1_tok5_base * 1.5f)) -
            (1.0f * 0.25f + 0.5f);
        SEPPIA_TEST_NEAR(got_step[(0 * k_m + 1) * k_vocab + 5], row1_tok5_exp, 1e-6f);

        const float l1_r2_t15_base = logits_init[(1 * k_m + 2) * k_vocab + 15];
        const float l1_r2_t15_exp =
            ((l1_r2_t15_base > 0.0f) ? (l1_r2_t15_base / 2.0f) : (l1_r2_t15_base * 2.0f)) -
            (2.0f * 0.4f + 0.75f);
        SEPPIA_TEST_NEAR(got_step[(1 * k_m + 2) * k_vocab + 15], l1_r2_t15_exp, 1e-6f);

        for (int m = 0; m < k_m; ++m) {
            const std::size_t off = static_cast<std::size_t>(3 * k_m + m) * k_vocab;
            for (int v = 0; v < k_vocab; ++v) {
                SEPPIA_TEST_EQ(got_plain[off + static_cast<std::size_t>(v)],
                               logits_init[off + static_cast<std::size_t>(v)]);
                SEPPIA_TEST_EQ(got_step[off + static_cast<std::size_t>(v)],
                               logits_init[off + static_cast<std::size_t>(v)]);
            }
        }

        SEPPIA_TEST_EQ(got_pen[0 * k_vocab + 5], k_prompt_bit | 2u);
        SEPPIA_TEST_EQ(got_pen[0 * k_vocab + 9], 0u);
        SEPPIA_TEST_EQ(got_pen[1 * k_vocab + 10], k_prompt_bit | 1u);
        SEPPIA_TEST_EQ(got_pen[1 * k_vocab + 15], 2u);
        SEPPIA_TEST_EQ(got_pen[1 * k_vocab + 11], k_prompt_bit | 1u);
        SEPPIA_TEST_EQ(got_pen[3 * k_vocab + 5], k_prompt_bit | 4u);

        std::printf(
            "PASS [apply_penalties_batched + record_penalty_tokens_batched] 0x80000000 high-bit + "
            "counts + intra-step + clamp_to_accepted exact\n");
    }
}

void test_fused_argmax_penalty_kernel_parity(const GpuContext& ctx) {
    Rng rng(0xFA170001ULL);
    constexpr int k_hidden = 2048;
    constexpr int k_vocab = 4096;
    constexpr uint32_t k_prompt_bit = 0x80000000u;
    const gpu::Paths paths{};
    dense::ensure_q8_scratch(ctx.stream.get());

    const auto w_bf16_host = to_bf16(randn_bf16(rng, static_cast<std::size_t>(k_vocab) * k_hidden, 0.25));
    DeviceArray<uint16_t> d_w_bf16(w_bf16_host);
    const weights::Dense w_bf16{d_w_bf16.get(), nullptr, nullptr, nullptr, k_vocab, k_hidden, 0,
                                weights::DenseFormat::bf16};
    const QuantDenseMat w_q8_mat =
        make_quant_dense(ctx, rng, k_vocab, k_hidden, weights::DenseFormat::q8_0, 0.25, true);
    const std::array<std::pair<weights::Dense, const char*>, 2> weights_cases = {{
        {w_bf16, "bf16"},
        {w_q8_mat.desc(), "q8_0_split"},
    }};

    const kq::head::PenaltyParams head_pen{0.35f, 0.45f, 1.5f};
    const std::array<float, 4> pen_cfg_host = {
        head_pen.repetition, 1.0f / head_pen.repetition, head_pen.frequency, head_pen.presence};
    DeviceArray<float> d_pen_cfg(
        std::span<const float>(pen_cfg_host.data(), pen_cfg_host.size()));

    for (const auto& [w, label] : weights_cases) {
        for (const int m : {1, 4, 8}) {
            SEPPIA_TEST_CHECK(dense::supports_gemv_topk(w, m, 1));
            const auto x_f = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 0.45);
            DeviceArray<uint16_t> d_x(to_bf16(x_f));

            DeviceArray<float> d_raw_logits(static_cast<std::size_t>(m) * k_vocab);
            dense::gemv(d_x.get(), m, k_hidden, w, d_raw_logits.get(), ctx.facts, paths,
                        ctx.stream.get());
            ctx.sync();
            const std::vector<float> raw_logits = d_raw_logits.download();

            auto host_argmax_rows = [&](const std::vector<float>& logits_vec) {
                std::vector<int32_t> out(static_cast<std::size_t>(m), 0);
                for (int r = 0; r < m; ++r) {
                    const auto base = static_cast<std::size_t>(r) * k_vocab;
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = 0;
                    for (int v = 0; v < k_vocab; ++v) {
                        const float val = logits_vec[base + static_cast<std::size_t>(v)];
                        if (val > bv) {
                            bv = val;
                            bi = v;
                        }
                    }
                    out[static_cast<std::size_t>(r)] = bi;
                }
                return out;
            };
            const std::vector<int32_t> unpen_argmax = host_argmax_rows(raw_logits);

            std::vector<uint32_t> pen_state(k_vocab, 0u);
            pen_state[static_cast<std::size_t>(unpen_argmax[0])] = k_prompt_bit | 1u;
            for (int r = 1; r < m; ++r) {
                pen_state[static_cast<std::size_t>(unpen_argmax[static_cast<std::size_t>(r)])] |=
                    k_prompt_bit;
            }
            for (int v = 0; v < k_vocab; v += 37) {
                pen_state[static_cast<std::size_t>(v)] |=
                    ((v % 74) == 0 ? k_prompt_bit : 0u) | static_cast<uint32_t>((v % 3) + 1);
            }
            DeviceArray<uint32_t> d_pen_state(pen_state);

            const int n_blocks = dense::gemv_topk_blocks(k_vocab);
            DeviceArray<float> d_stage_vals(static_cast<std::size_t>(m) * n_blocks);
            DeviceArray<int32_t> d_stage_ids(static_cast<std::size_t>(m) * n_blocks);
            DeviceArray<int32_t> d_fused_argmax(static_cast<std::size_t>(m));

            auto run_pattern = [&](const std::vector<int32_t>& drafts) {
                DeviceArray<float> d_pen_logits(raw_logits);
                std::optional<DeviceArray<int32_t>> d_drafts;
                const int32_t* draft_ptr = nullptr;
                if (m > 1) {
                    SEPPIA_TEST_EQ(drafts.size(), static_cast<std::size_t>(m - 1));
                    d_drafts.emplace(drafts);
                    draft_ptr = d_drafts->get();
                }

                kq::head::apply_penalties(d_pen_logits.get(), m, k_vocab, k_vocab,
                                          d_pen_state.get(), draft_ptr, head_pen, ctx.stream.get());

                dense::GemvTopkPenalty pen_arg{};
                pen_arg.state = d_pen_state.get();
                pen_arg.draft_tokens = draft_ptr;
                pen_arg.params_dev = d_pen_cfg.get();
                dense::gemv_topk(d_x.get(), m, k_hidden, w, k_vocab, 1, d_stage_vals.get(),
                                 d_stage_ids.get(), ctx.facts, paths, ctx.stream.get(), 0,
                                 &pen_arg);
                q4k::reduce_topk1_argmax(d_stage_vals.get(), d_stage_ids.get(), m, n_blocks,
                                         d_fused_argmax.get(), ctx.stream.get());
                ctx.sync();

                const std::vector<int32_t> ref_ids = host_argmax_rows(d_pen_logits.download());
                const std::vector<int32_t> got_ids = d_fused_argmax.download();
                SEPPIA_TEST_CHECK(got_ids == ref_ids);
                SEPPIA_TEST_CHECK(got_ids != unpen_argmax);
            };

            if (m == 1) {
                run_pattern({});
            } else {
                std::vector<int32_t> all_same(static_cast<std::size_t>(m - 1), unpen_argmax[0]);
                run_pattern(all_same);
                std::vector<int32_t> alternating(static_cast<std::size_t>(m - 1));
                for (int i = 0; i < m - 1; ++i) {
                    alternating[static_cast<std::size_t>(i)] =
                        (i % 2 == 0) ? unpen_argmax[1] : unpen_argmax[0];
                }
                run_pattern(alternating);
            }
        }
        std::printf("PASS [fused_argmax + reduce_topk1_argmax %s] m={1,4,8} rep/freq/pres + "
                    "repeated drafts exact vs full_logits\n",
                    label);
    }
}

namespace synth {

constexpr int k_hidden = 2048;
constexpr int k_hc_count = 4;
constexpr int k_hc_lowrank = 256;
constexpr int k_hc_dim = k_hc_count * k_hidden;
constexpr int k_layers = 8;
constexpr int k_full_interval = 4;
constexpr int k_experts = 256;
constexpr int k_top_k = 8;
constexpr int k_moe_inter = 512;
constexpr int k_vocab = 16384;
constexpr int k_q_heads = 16;
constexpr int k_kv_heads = 2;
constexpr int k_head_dim = 256;
constexpr int k_idx_q_heads = 4;
constexpr int k_idx_kv_heads = 1;
constexpr int k_idx_head_dim = 128;
constexpr int k_idx_budget = 512;
constexpr int k_idx_ratio = 4;
constexpr int k_gdn_k_heads = 16;
constexpr int k_gdn_v_heads = 32;
constexpr int k_gdn_head_dim = 128;
constexpr int k_gdn_conv_k = 4;
constexpr int k_ple_layer = 1;
constexpr int k_ple_heads = 16;
constexpr int k_ple_head_dim = 128;
constexpr int k_ple_embed_dim = k_ple_heads * k_ple_head_dim;
constexpr int k_ple_conv_k = 4;
constexpr int k_ple_head_vocab = 64;
constexpr int k_ple_total_rows = k_ple_heads * k_ple_head_vocab;
constexpr int32_t k_ple_eos = 16000;
constexpr int32_t k_ple_img = 16001;
constexpr float k_res_amp = 0.005f;

constexpr uint32_t k_gguf_type_u32 = 4;
constexpr uint32_t k_gguf_type_f32 = 6;
constexpr uint32_t k_gguf_type_str = 8;
constexpr uint32_t k_gguf_type_arr = 9;
constexpr uint32_t k_ggml_f32 = 0;
constexpr uint32_t k_ggml_q8_0 = 8;
constexpr uint32_t k_ggml_bf16 = 30;

enum class Pattern : uint8_t { none, router, head, embed };

class GgufWriter {
  public:
    explicit GgufWriter(uint64_t seed_base = 0x99f10000ULL) : seed_base_(seed_base) {}

    void kv_str(std::string key, std::string val) {
        kvs_.push_back({std::move(key), k_gguf_type_str, 0, 0.0f, std::move(val), {}});
    }

    void kv_u32(std::string key, uint32_t val) {
        kvs_.push_back({std::move(key), k_gguf_type_u32, val, 0.0f, {}, {}});
    }

    void kv_f32(std::string key, float val) {
        kvs_.push_back({std::move(key), k_gguf_type_f32, 0, val, {}, {}});
    }

    void kv_u32_arr(std::string key, std::vector<uint32_t> vals) {
        kvs_.push_back({std::move(key), k_gguf_type_arr, 0, 0.0f, {}, std::move(vals)});
    }

    void add(std::string name, std::vector<int64_t> ne, uint32_t ggml_type,
             float amplitude = 0.035f, float offset = 0.0f, float ramp = 0.0f,
             Pattern pattern = Pattern::none) {
        GgufTensor t;
        t.name = std::move(name);
        t.ne = std::move(ne);
        t.ggml_type = ggml_type;
        t.amplitude = amplitude;
        t.offset = offset;
        t.ramp = ramp;
        t.pattern = pattern;
        t.seed = math::splitmix64(seed_base_ + tensors_.size());
        tensors_.push_back(std::move(t));
    }

    void add_alias(std::string name, std::vector<int64_t> ne, uint32_t ggml_type,
                   std::string target) {
        add(std::move(name), std::move(ne), ggml_type);
        tensors_.back().alias_of = std::move(target);
    }

    void write(const std::filesystem::path& path) const {
        constexpr uint64_t k_align = 32;
        std::vector<uint8_t> hdr;
        auto put_pod = [&](const auto& v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            hdr.insert(hdr.end(), p, p + sizeof(v));
        };
        auto put_str = [&](std::string_view s) {
            const uint64_t len = s.size();
            put_pod(len);
            hdr.insert(hdr.end(), reinterpret_cast<const uint8_t*>(s.data()),
                       reinterpret_cast<const uint8_t*>(s.data()) + s.size());
        };

        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_pod(uint32_t{3});
        put_pod(static_cast<uint64_t>(tensors_.size()));
        put_pod(static_cast<uint64_t>(kvs_.size()));

        for (const Kv& kv : kvs_) {
            put_str(kv.key);
            put_pod(kv.type);
            if (kv.type == k_gguf_type_str) {
                put_str(kv.sval);
            } else if (kv.type == k_gguf_type_u32) {
                put_pod(kv.u32);
            } else if (kv.type == k_gguf_type_f32) {
                put_pod(kv.f32);
            } else if (kv.type == k_gguf_type_arr) {
                put_pod(k_gguf_type_u32);
                put_pod(static_cast<uint64_t>(kv.arr.size()));
                for (uint32_t v : kv.arr) put_pod(v);
            }
        }

        auto tensor_bytes = [](const GgufTensor& t) -> uint64_t {
            uint64_t rows = 1;
            for (std::size_t d = 1; d < t.ne.size(); ++d) rows *= static_cast<uint64_t>(t.ne[d]);
            const uint64_t cols = static_cast<uint64_t>(t.ne[0]);
            if (t.ggml_type == k_ggml_f32) return rows * cols * 4;
            if (t.ggml_type == k_ggml_bf16) return rows * cols * 2;
            SEPPIA_TEST_CHECK(t.ggml_type == k_ggml_q8_0 && (cols % 32) == 0);
            return rows * (cols / 32) * 34;
        };

        std::map<std::string, uint64_t> placed;
        std::vector<uint64_t> rel_offsets(tensors_.size());
        uint64_t cur_off = 0;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const GgufTensor& t = tensors_[i];
            if (!t.alias_of.empty()) {
                rel_offsets[i] = placed.at(t.alias_of);
            } else {
                cur_off = math::align_up(cur_off, k_align);
                rel_offsets[i] = cur_off;
                placed[t.name] = cur_off;
                cur_off += tensor_bytes(t);
            }
            put_str(t.name);
            put_pod(static_cast<uint32_t>(t.ne.size()));
            for (int64_t d : t.ne) put_pod(static_cast<uint64_t>(d));
            put_pod(t.ggml_type);
            put_pod(rel_offsets[i]);
        }

        const uint64_t data_base = math::align_up(static_cast<uint64_t>(hdr.size()), k_align);
        hdr.resize(static_cast<std::size_t>(data_base), 0);

        std::ofstream out(path, std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        out.write(reinterpret_cast<const char*>(hdr.data()),
                  static_cast<std::streamsize>(hdr.size()));

        uint64_t written = 0;
        std::vector<uint8_t> buf;
        const std::array<char, 32> zeros{};
        for (std::size_t ti = 0; ti < tensors_.size(); ++ti) {
            const GgufTensor& t = tensors_[ti];
            if (!t.alias_of.empty()) continue;
            const uint64_t pad = rel_offsets[ti] - written;
            if (pad > 0) {
                out.write(zeros.data(), static_cast<std::streamsize>(pad));
                written += pad;
            }

            uint64_t rows = 1;
            for (std::size_t d = 1; d < t.ne.size(); ++d) rows *= static_cast<uint64_t>(t.ne[d]);
            const uint64_t cols = static_cast<uint64_t>(t.ne[0]);
            const uint64_t total_elems = rows * cols;

            if (t.ggml_type == k_ggml_f32) {
                buf.resize(static_cast<std::size_t>(total_elems * 4));
                auto* dst = reinterpret_cast<float*>(buf.data());
                for (uint64_t i = 0; i < total_elems; ++i) {
                    const uint64_t h = math::splitmix64(t.seed + i);
                    const float u = static_cast<float>(h >> 40) / 16777216.0f;
                    dst[i] =
                        t.offset + t.ramp * static_cast<float>(i) + t.amplitude * (2.0f * u - 1.0f);
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size()));
                written += buf.size();
            } else if (t.ggml_type == k_ggml_bf16) {
                constexpr uint64_t k_block = uint64_t{1} << 20;
                for (uint64_t base = 0; base < total_elems; base += k_block) {
                    const uint64_t cnt = std::min(k_block, total_elems - base);
                    buf.resize(static_cast<std::size_t>(cnt * 2));
                    auto* dst = reinterpret_cast<uint16_t*>(buf.data());
                    for (uint64_t i = 0; i < cnt; ++i) {
                        const uint64_t idx = base + i;
                        const uint64_t h = math::splitmix64(t.seed + idx);
                        const float u = static_cast<float>(h >> 40) / 16777216.0f;
                        float val = t.offset + t.amplitude * (2.0f * u - 1.0f);
                        if (t.pattern == Pattern::router) {
                            const uint64_t row = idx / cols;
                            const uint64_t col = idx - row * cols;
                            if (col >= row * 8 && col < row * 8 + 4) val += 1.2f;
                        }
                        dst[i] = f32_to_bf16(val);
                    }
                    out.write(reinterpret_cast<const char*>(buf.data()),
                              static_cast<std::streamsize>(buf.size()));
                    written += buf.size();
                }
            } else {
                const uint64_t n_blocks = total_elems / 32;
                constexpr uint64_t k_blk_chunk = uint64_t{1} << 16;
                for (uint64_t b0 = 0; b0 < n_blocks; b0 += k_blk_chunk) {
                    const uint64_t cnt = std::min(k_blk_chunk, n_blocks - b0);
                    buf.resize(static_cast<std::size_t>(cnt * 34));
                    for (uint64_t b = 0; b < cnt; ++b) {
                        const uint64_t gb = b0 + b;
                        uint8_t* dst = buf.data() + b * 34;
                        const uint64_t hs =
                            math::splitmix64(t.seed ^ (gb * 0x9e3779b97f4a7c15ULL));
                        const float scale_u =
                            static_cast<float>((hs >> 40) & 0xFFFFFFu) / 16777216.0f;
                        const uint64_t blk_per_row = cols / 32;
                        const uint64_t row = gb / blk_per_row;
                        const uint64_t col0 = (gb - row * blk_per_row) * 32;
                        const uint64_t emb_cls = (row * 17 + 5) % 256;
                        const bool hit_head = (t.pattern == Pattern::head) && (row < 256) &&
                                              (row * 8 >= col0) && (row * 8 < col0 + 32);
                        const bool hit_embed = (t.pattern == Pattern::embed) &&
                                               (emb_cls * 8 >= col0) && (emb_cls * 8 < col0 + 32);
                        float d = (t.amplitude / 127.0f) * (0.6f + 0.8f * scale_u);
                        if (hit_head) d = 0.20f / 127.0f;
                        if (hit_embed) d = 1.40f / 127.0f;
                        const uint16_t d16 = f32_to_f16(d);
                        std::memcpy(dst, &d16, 2);
                        auto* qs = reinterpret_cast<int8_t*>(dst + 2);
                        for (int k = 0; k < 32; k += 8) {
                            const uint64_t hq = math::splitmix64(hs + static_cast<uint64_t>(k) + 1);
                            for (int j = 0; j < 8; ++j) {
                                const int v = static_cast<int>((hq >> (j * 8)) & 0xFFu) - 128;
                                qs[k + j] = static_cast<int8_t>(std::clamp(v, -127, 127));
                            }
                        }
                        if (hit_head) {
                            for (int k = 0; k < 32; ++k) qs[k] = static_cast<int8_t>(qs[k] / 10);
                            const uint64_t off = row * 8 - col0;
                            for (uint64_t j = 0; j < 8; ++j) qs[off + j] = 114;
                        } else if (hit_embed) {
                            for (int k = 0; k < 32; ++k) qs[k] = static_cast<int8_t>(qs[k] / 2);
                            const uint64_t off = emb_cls * 8 - col0;
                            for (uint64_t j = 0; j < 8; ++j) {
                                qs[off + j] = static_cast<int8_t>(
                                    std::clamp(static_cast<int>(qs[off + j]) + 100, -127, 127));
                            }
                        }
                    }
                    out.write(reinterpret_cast<const char*>(buf.data()),
                              static_cast<std::streamsize>(buf.size()));
                    written += buf.size();
                }
            }
        }
        SEPPIA_TEST_CHECK(out.good());
    }

  private:
    struct Kv {
        std::string key;
        uint32_t type = 0;
        uint32_t u32 = 0;
        float f32 = 0.0f;
        std::string sval;
        std::vector<uint32_t> arr;
    };

    struct GgufTensor {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t ggml_type = 0;
        float amplitude = 0.035f;
        float offset = 0.0f;
        float ramp = 0.0f;
        Pattern pattern = Pattern::none;
        uint64_t seed = 0;
        std::string alias_of;
    };

    uint64_t seed_base_ = 0x99f10000ULL;
    std::vector<Kv> kvs_;
    std::vector<GgufTensor> tensors_;
};

void add_hc_gguf(GgufWriter& g, const std::string& p, bool with_inject, bool merged) {
    g.add(p + "_norm.weight", {k_hc_dim}, k_ggml_f32, 0.02f, 1.0f);
    if (with_inject && merged) {
        g.add(p + "_down_inject.weight", {k_hc_dim, k_hc_lowrank + k_hc_count}, k_ggml_q8_0, 0.02f);
    } else {
        g.add(p + "_down.weight", {k_hc_dim, k_hc_lowrank}, k_ggml_q8_0, 0.02f);
        if (with_inject) {
            g.add(p + "_inject.weight", {k_hc_dim, k_hc_count}, k_ggml_bf16, 0.02f);
        }
    }
    g.add(p + "_up.weight", {k_hc_lowrank, k_hc_dim}, k_ggml_q8_0, 0.02f);
}

std::filesystem::path write_synthetic_qwen4_ple_gguf(const std::filesystem::path& dir,
                                                     float ple_amp = 0.06f) {
    const std::filesystem::path path = dir / "qwen4_batch_parity_q8_0.gguf";
    GgufWriter g(0x99f20000ULL);
    g.kv_str("general.architecture", "qwen4exp");
    g.kv_u32("general.alignment", 32);
    g.kv_u32("qwen4exp.embedding_length", k_hidden);
    g.kv_u32("qwen4exp.block_count", k_layers);
    g.kv_u32("qwen4exp.attention.head_count", k_q_heads);
    g.kv_u32("qwen4exp.attention.head_count_kv", k_kv_heads);
    g.kv_u32("qwen4exp.attention.key_length", k_head_dim);
    g.kv_u32("qwen4exp.expert_feed_forward_length", k_moe_inter);
    g.kv_u32("qwen4exp.expert_shared_feed_forward_length", k_moe_inter);
    g.kv_u32("qwen4exp.expert_count", k_experts);
    g.kv_u32("qwen4exp.expert_used_count", k_top_k);
    g.kv_u32("qwen4exp.vocab_size", k_vocab);
    g.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    g.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    g.kv_u32("qwen4exp.rope.dimension_count", 64);
    g.kv_u32("qwen4exp.hyper_connection.count", k_hc_count);
    g.kv_u32("qwen4exp.hyper_connection.low_rank", k_hc_lowrank);
    g.kv_u32("qwen4exp.full_attention_interval", k_full_interval);
    g.kv_u32("qwen4exp.ssm.group_count", k_gdn_k_heads);
    g.kv_u32("qwen4exp.ssm.time_step_rank", k_gdn_v_heads);
    g.kv_u32("qwen4exp.ssm.state_size", k_gdn_head_dim);
    g.kv_u32("qwen4exp.ssm.conv_kernel", k_gdn_conv_k);
    g.kv_u32("qwen4exp.attention.indexer.head_count", k_idx_q_heads);
    g.kv_u32("qwen4exp.attention.indexer.key_length", k_idx_head_dim);
    g.kv_u32("qwen4exp.attention.indexer.top_k", k_idx_budget);
    g.kv_u32_arr("qwen4exp.attention.compress_ratios", {0, 0, 0, k_idx_ratio});
    g.kv_u32_arr("qwen4exp.ple.layers", {k_ple_layer});
    g.kv_u32("qwen4exp.embedding_length_per_layer_input", k_ple_head_dim);
    g.kv_u32("qwen4exp.ple.eos_token_id", static_cast<uint32_t>(k_ple_eos));
    g.kv_u32("qwen4exp.ple.image_token_id", static_cast<uint32_t>(k_ple_img));

    std::vector<uint32_t> ple_offs(k_ple_heads);
    std::vector<uint32_t> ple_vocs(k_ple_heads);
    for (int h = 0; h < k_ple_heads; ++h) {
        ple_offs[static_cast<std::size_t>(h)] = static_cast<uint32_t>(h * k_ple_head_vocab);
        ple_vocs[static_cast<std::size_t>(h)] = static_cast<uint32_t>(k_ple_head_vocab);
    }
    g.kv_u32_arr("qwen4exp.ple.head_offsets", std::move(ple_offs));
    g.kv_u32_arr("qwen4exp.ple.head_vocab_sizes", std::move(ple_vocs));

    g.add("token_embd.weight", {k_hidden, k_vocab}, k_ggml_q8_0, 0.35f, 0.0f, 0.0f, Pattern::embed);
    g.add("output.weight", {k_hidden, k_vocab}, k_ggml_q8_0, 0.010f, 0.0f, 0.0f, Pattern::head);
    g.add("per_layer_token_embd.weight", {k_ple_head_dim, k_ple_total_rows}, k_ggml_bf16, 0.85f);
    add_hc_gguf(g, "output_hc", false, false);

    const int gdn_key = k_gdn_k_heads * k_gdn_head_dim;
    const int gdn_val = k_gdn_v_heads * k_gdn_head_dim;
    const int gdn_qkv = 2 * gdn_key + gdn_val;

    for (int il = 0; il < k_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        add_hc_gguf(g, gp + "hc_attn", true, (il % 2) == 1);
        add_hc_gguf(g, gp + "hc_ffn", true, (il % 2) == 1);
        if ((il + 1) % k_full_interval == 0) {
            const int qg_dim = k_q_heads * k_head_dim * 2;
            const int kv_dim = k_kv_heads * k_head_dim;
            if (il == k_full_interval - 1) {
                g.add(gp + "attn_q.weight", {k_hidden, qg_dim}, k_ggml_q8_0);
                g.add(gp + "attn_k.weight", {k_hidden, kv_dim}, k_ggml_q8_0);
                g.add(gp + "attn_v.weight", {k_hidden, kv_dim}, k_ggml_q8_0);
            } else {
                g.add(gp + "attn_qkv.weight", {k_hidden, qg_dim + 2 * kv_dim}, k_ggml_q8_0);
            }
            g.add(gp + "attn_output.weight", {k_q_heads * k_head_dim, k_hidden}, k_ggml_q8_0,
                  k_res_amp);
            g.add(gp + "attn_q_norm.weight", {k_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "attn_k_norm.weight", {k_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "indexer.q_proj.weight", {k_hidden, k_idx_q_heads * k_idx_head_dim},
                  k_ggml_q8_0);
            g.add(gp + "indexer.k_proj.weight", {k_hidden, k_idx_kv_heads * k_idx_head_dim},
                  k_ggml_q8_0);
            g.add(gp + "indexer.q_norm.weight", {k_idx_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "indexer.k_norm.weight", {k_idx_head_dim}, k_ggml_f32, 0.02f, 1.0f);
        } else {
            if (il < k_full_interval) {
                g.add(gp + "attn_qkv.weight", {k_hidden, gdn_qkv}, k_ggml_q8_0);
                g.add(gp + "attn_gate.weight", {k_hidden, gdn_val}, k_ggml_q8_0);
                g.add(gp + "ssm_beta.weight", {k_hidden, k_gdn_v_heads}, k_ggml_bf16);
                g.add(gp + "ssm_alpha.weight", {k_hidden, k_gdn_v_heads}, k_ggml_bf16);
            } else {
                g.add(gp + "attn_qkv_gate.weight", {k_hidden, gdn_qkv + gdn_val}, k_ggml_q8_0);
                g.add(gp + "ssm_beta_alpha.weight", {k_hidden, 2 * k_gdn_v_heads}, k_ggml_bf16);
            }
            g.add(gp + "ssm_conv1d.weight", {k_gdn_conv_k, gdn_qkv}, k_ggml_f32, 0.3f, 0.0f);
            g.add(gp + "ssm_a", {k_gdn_v_heads}, k_ggml_f32, 0.08f, -0.35f, -0.04f);
            g.add(gp + "ssm_dt.bias", {k_gdn_v_heads}, k_ggml_f32, 0.08f, -0.25f, 0.02f);
            g.add(gp + "ssm_norm.weight", {k_gdn_head_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "ssm_out.weight", {gdn_val, k_hidden}, k_ggml_q8_0, k_res_amp);
        }

        if (il == k_ple_layer) {
            g.add(gp + "ple_key.weight", {k_ple_embed_dim, k_hc_dim}, k_ggml_q8_0, 0.05f);
            g.add(gp + "ple_value.weight", {k_ple_embed_dim, k_hidden}, k_ggml_q8_0, ple_amp);
            g.add(gp + "ple_norm_key.weight", {k_hc_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "ple_norm_query.weight", {k_hc_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "ple_norm_conv.weight", {k_hc_dim}, k_ggml_f32, 0.02f, 1.0f);
            g.add(gp + "ple_conv1d.weight", {k_ple_conv_k, k_hc_dim}, k_ggml_f32, ple_amp);
        }

        g.add(gp + "ffn_gate_inp.weight", {k_hidden, k_experts}, k_ggml_bf16, 0.05f, 0.0f, 0.0f,
              Pattern::router);
        if (il == 0) {
            g.add(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_moe_inter, k_experts},
                  k_ggml_q8_0);
            g.add(gp + "ffn_down_exps.weight", {k_moe_inter, k_hidden, k_experts}, k_ggml_q8_0,
                  k_res_amp);
        } else {
            g.add_alias(gp + "ffn_gate_up_exps.weight", {k_hidden, 2 * k_moe_inter, k_experts},
                        k_ggml_q8_0, "blk.0.ffn_gate_up_exps.weight");
            g.add_alias(gp + "ffn_down_exps.weight", {k_moe_inter, k_hidden, k_experts},
                        k_ggml_q8_0, "blk.0.ffn_down_exps.weight");
        }
        g.add(gp + "ffn_gate_shexp.weight", {k_hidden, k_moe_inter}, k_ggml_q8_0);
        g.add(gp + "ffn_up_shexp.weight", {k_hidden, k_moe_inter}, k_ggml_q8_0);
        g.add(gp + "ffn_down_shexp.weight", {k_moe_inter, k_hidden}, k_ggml_q8_0, k_res_amp);
        g.add(gp + "ffn_gate_inp_shexp.weight", {k_hidden, 1}, k_ggml_bf16, 0.05f);
    }

    g.write(path);
    return path;
}

std::vector<int32_t> make_synth_ids(uint64_t seed, int n) {
    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(256 + (s % (k_vocab - 1024)));
    }
    return ids;
}

Options make_batch_options(const std::filesystem::path& path, int max_batch,
                           int prefill_slice_tokens = 256, int ctx_tokens = 2048) {
    Options opt = make_base_options(path, ctx_tokens, true, false);
    opt.max_batch = max_batch;
    opt.prefill_slice_tokens = prefill_slice_tokens;
    opt.overrides.kv = kv::Format::seal42;
    opt.overrides.prefill_chunk_tokens = 128;
    opt.tier.host_mode = tier::HostMode::disabled;
    return opt;
}

struct BatchReqSpec {
    std::vector<int32_t> prompt;
    int max_new_tokens = 16;
};

std::vector<GenOut> run_concurrent_batch(Engine& engine, std::span<const BatchReqSpec> specs) {
    const Sampling greedy = greedy_sampling();
    std::vector<GenOut> outs(specs.size());
    std::vector<int> handles(specs.size(), -1);
    std::vector<bool> done(specs.size(), false);
    std::map<int, std::size_t> handle_to_idx;

    for (std::size_t i = 0; i < specs.size(); ++i) {
        const int h = engine.begin_request(Prompt{specs[i].prompt, {}}, specs[i].max_new_tokens,
                                           greedy, {});
        handles[i] = h;
        handle_to_idx[h] = i;
    }

    std::vector<int> active;
    std::vector<EngineSlotStep> steps;
    int guard_iters = 0;
    for (;;) {
        active.clear();
        for (std::size_t i = 0; i < specs.size(); ++i) {
            if (!done[i]) active.push_back(handles[i]);
        }
        if (active.empty()) break;
        SEPPIA_TEST_CHECK(++guard_iters < 4096);

        engine.step_requests(active, steps);
        for (const EngineSlotStep& st : steps) {
            SEPPIA_TEST_CHECK(!st.failure.has_value());
            const std::size_t idx = handle_to_idx.at(st.slot_handle);
            outs[idx].tokens.insert(outs[idx].tokens.end(), st.tokens.begin(), st.tokens.end());
            outs[idx].stats = st.stats;
            if (st.finished) {
                engine.release_request(st.slot_handle, false);
                done[idx] = true;
            }
        }
    }
    return outs;
}

void test_e2e_greedy_token_and_scheduler_parity(const std::filesystem::path& model_path) {
    const std::array<int, 8> lens = {45, 96, 150, 232, 320, 524, 548, 620};
    const std::array<int, 8> gens = {16, 20, 14, 22, 18, 12, 16, 15};
    std::vector<BatchReqSpec> specs(8);
    for (std::size_t i = 0; i < 8; ++i) {
        specs[i].prompt = make_synth_ids(1000 + i * 37, lens[i]);
        specs[i].max_new_tokens = gens[i];
    }

    std::vector<GenOut> ref_b1;
    ref_b1.reserve(8);
    for (std::size_t i = 0; i < 8; ++i) {
        auto single_eng = open_engine(make_batch_options(model_path, 1));
        perf::state().reset();
        GenOut g = run_generate(*single_eng, specs[i].prompt, specs[i].max_new_tokens,
                                greedy_sampling());
        SEPPIA_TEST_EQ(g.tokens.size(), static_cast<std::size_t>(specs[i].max_new_tokens));
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        ref_b1.push_back(std::move(g));
    }

    for (const int b_test : {2, 3, 4, 8}) {
        const int cap = (b_test <= 2) ? 2 : (b_test <= 4 ? 4 : 8);
        auto eng = open_engine(make_batch_options(model_path, cap));
        SEPPIA_TEST_CHECK(eng->supports_continuous_batch());
        SEPPIA_TEST_EQ(eng->max_batch(), cap);

        perf::state().reset();
        const std::span<const BatchReqSpec> sub(specs.data(), static_cast<std::size_t>(b_test));
        const std::vector<GenOut> got = run_concurrent_batch(*eng, sub);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        {
            std::lock_guard<std::mutex> lk(perf::state().notes_mu);
            SEPPIA_TEST_EQ(perf::state().notes.count("graph_cache_evict"), std::size_t{0});
        }
        for (int i = 0; i < b_test; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            SEPPIA_TEST_CHECK(got[iu].tokens == ref_b1[iu].tokens);
            SEPPIA_TEST_CHECK(got[iu].stats.avg_active_batch > 1.0);
        }
        std::printf("PASS [e2e LiveEngine B=%d/%d graphs=ON] %d/%d sequences 100%% token-exact\n",
                    b_test, cap, b_test, b_test);
    }

    {
        auto eng = open_engine(make_batch_options(model_path, 8));
        perf::state().reset();
        Scheduler sched(*eng, {}, 16);
        std::vector<std::shared_ptr<Job>> jobs;
        jobs.reserve(8);
        for (std::size_t i = 0; i < 8; ++i) {
            std::vector<int32_t> p = specs[i].prompt;
            auto job = std::make_shared<Job>(std::move(p), specs[i].max_new_tokens,
                                             greedy_sampling());
            SEPPIA_TEST_CHECK(sched.submit(job));
            jobs.push_back(std::move(job));
        }
        for (std::size_t i = 0; i < 8; ++i) {
            std::vector<int32_t> collected;
            for (;;) {
                JobBatch jb = jobs[i]->take(std::chrono::seconds(30));
                SEPPIA_TEST_CHECK(!jb.failure.has_value());
                collected.insert(collected.end(), jb.tokens.begin(), jb.tokens.end());
                if (jb.end) break;
            }
            SEPPIA_TEST_CHECK(collected == ref_b1[i].tokens);
        }
        sched.close();
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        {
            std::lock_guard<std::mutex> lk(perf::state().notes_mu);
            SEPPIA_TEST_EQ(perf::state().notes.count("graph_cache_evict"), std::size_t{0});
        }
        std::printf("PASS [e2e Scheduler B=8 graphs=ON] 8/8 concurrent Jobs 100%% token-exact\n");
    }
}

class ScriptedMultiSlotDrafter final : public draft::Drafter {
  public:
    ScriptedMultiSlotDrafter(const std::vector<std::vector<int32_t>>& refs,
                             const std::vector<int>& prompt_lens)
        : refs_(refs), prompt_lens_(prompt_lens) {
        configure_slots(1, nullptr);
    }

    int advance_batch_calls = 0;
    int advance_slot_calls = 0;
    bool saw_skip_draft_true = false;
    bool saw_skip_draft_false = false;
    bool saw_cap_1 = false;
    bool saw_cap_3 = false;

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return tap_layers_; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 0xD4F1A542ULL; }
    draft::Proposal proposal_buffers() const noexcept override { return proposal_buffers_slot(0); }

    bool supports_multi_slot() const noexcept override { return true; }
    int num_slots() const noexcept override { return static_cast<int>(dev_tokens_.size()); }

    void configure_slots(int slots, Stream) override {
        dev_tokens_.clear();
        dev_tokens_.reserve(static_cast<std::size_t>(slots));
        for (int s = 0; s < slots; ++s) {
            dev_tokens_.emplace_back(7);
        }
        host_tokens_.assign(static_cast<std::size_t>(slots), std::array<int32_t, 7>{});
        slot_pos_.assign(static_cast<std::size_t>(slots), 0);
        slot_round_.assign(static_cast<std::size_t>(slots), 0);
        slot_host_count_.assign(static_cast<std::size_t>(slots), 7);
        slot_max_tokens_.assign(static_cast<std::size_t>(slots), 7);
    }

    draft::Proposal proposal_buffers_slot(int slot) const override {
        const auto su = static_cast<std::size_t>(slot);
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = dev_tokens_[su].get();
        p.max_tokens = slot_max_tokens_[su];
        p.host_count = slot_host_count_[su];
        return p;
    }

    void reset(Stream stream) override { reset_slot(0, stream); }
    void reset_slot(int slot, Stream) override {
        const auto su = static_cast<std::size_t>(slot);
        slot_pos_[su] = 0;
        slot_round_[su] = 0;
        slot_host_count_[su] = 7;
        slot_max_tokens_[su] = 7;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps, int start_pos,
                     Stream stream) override {
        note_prompt_slot(0, tokens, taps, start_pos, stream);
    }

    void note_prompt_slot(int slot, std::span<const int32_t> tokens, const uint16_t* taps,
                          int start_pos, Stream) override {
        if (tokens.empty()) return;
        SEPPIA_TEST_CHECK(taps != nullptr);
        const auto su = static_cast<std::size_t>(slot);
        SEPPIA_TEST_EQ(start_pos, slot_pos_[su]);
        slot_pos_[su] = start_pos + static_cast<int>(tokens.size());
    }

    draft::Proposal propose(int32_t anchor, int token_pos, float temp, uint64_t seed,
                            Stream stream) override {
        return propose_slot(0, anchor, token_pos, temp, seed, stream);
    }

    draft::Proposal propose_slot(int slot, int32_t, int token_pos, float, uint64_t,
                                 Stream stream) override {
        const auto su = static_cast<std::size_t>(slot);
        SEPPIA_TEST_EQ(token_pos, slot_pos_[su]);
        stage_scripted(slot, token_pos, stream);
        return proposal_buffers_slot(slot);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev, const uint16_t* taps,
                            int first_verified_pos, float temp, uint64_t seed,
                            Stream stream) override {
        return advance_slot(0, verified_tokens, verified_tokens_dev, taps, first_verified_pos, temp,
                            seed, stream);
    }

    draft::Proposal advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                 const int32_t*, const uint16_t* taps, int first_verified_pos,
                                 float, uint64_t, Stream stream) override {
        ++advance_slot_calls;
        SEPPIA_TEST_CHECK(!verified_tokens.empty());
        SEPPIA_TEST_CHECK(taps != nullptr);
        const auto su = static_cast<std::size_t>(slot);
        SEPPIA_TEST_EQ(first_verified_pos - 1, slot_pos_[su]);
        slot_pos_[su] = (first_verified_pos - 1) + static_cast<int>(verified_tokens.size());
        stage_scripted(slot, slot_pos_[su], stream);
        return proposal_buffers_slot(slot);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_dev,
                      const uint16_t* taps, int first_accepted_pos, Stream stream) override {
        finish_round_slot(0, accepted_tokens, accepted_dev, taps, first_accepted_pos, stream);
    }

    void finish_round_slot(int slot, std::span<const int32_t> accepted_tokens, const int32_t*,
                           const uint16_t* taps, int first_accepted_pos, Stream) override {
        SEPPIA_TEST_CHECK(taps != nullptr);
        const auto su = static_cast<std::size_t>(slot);
        SEPPIA_TEST_EQ(first_accepted_pos - 1, slot_pos_[su]);
        slot_pos_[su] = (first_accepted_pos - 1) + static_cast<int>(accepted_tokens.size()) + 1;
    }

    void advance_batch(std::span<const draft::BatchAdvanceReq> reqs, Stream stream) override {
        ++advance_batch_calls;
        for (const draft::BatchAdvanceReq& r : reqs) {
            SEPPIA_TEST_CHECK(!r.verified_tokens.empty());
            SEPPIA_TEST_CHECK(r.verified_taps_bf16_dev != nullptr);
            const auto su = static_cast<std::size_t>(r.slot);
            SEPPIA_TEST_EQ(r.first_verified_pos - 1, slot_pos_[su]);
            slot_pos_[su] = (r.first_verified_pos - 1) + static_cast<int>(r.verified_tokens.size());
            if (r.skip_draft) {
                saw_skip_draft_true = true;
            } else {
                saw_skip_draft_false = true;
                const int cap = (r.max_draft_tokens > 0) ? std::clamp(r.max_draft_tokens, 1, 7) : 7;
                if (r.max_draft_tokens == 1) saw_cap_1 = true;
                if (r.max_draft_tokens == 3) saw_cap_3 = true;
                stage_scripted(r.slot, slot_pos_[su], stream, cap);
            }
        }
    }

    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

  private:
    void stage_scripted(int slot, int cur_pos, Stream stream, int max_tok = 7) {
        const auto su = static_cast<std::size_t>(slot);
        const std::vector<int32_t>& ref = refs_[su];
        const int gen_idx = cur_pos - prompt_lens_[su] + 1;
        const int match_n = (slot_round_[su]++ + slot) % 4;
        for (int k = 0; k < 7; ++k) {
            const int idx = gen_idx + k;
            const int32_t base_tok =
                (idx >= 0 && static_cast<std::size_t>(idx) < ref.size())
                    ? ref[static_cast<std::size_t>(idx)]
                    : static_cast<int32_t>(300 + k);
            if (k < match_n) {
                host_tokens_[su][static_cast<std::size_t>(k)] = base_tok;
            } else {
                host_tokens_[su][static_cast<std::size_t>(k)] =
                    static_cast<int32_t>(256 + ((base_tok + 13 + k) % (k_vocab - 1024)));
            }
        }
        slot_max_tokens_[su] = max_tok;
        slot_host_count_[su] = max_tok;
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_[su].get(), host_tokens_[su].data(),
                                   7u * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    static constexpr std::array<int, 4> tap_layers_ = {1, 3, 5, 7};
    const std::vector<std::vector<int32_t>>& refs_;
    const std::vector<int>& prompt_lens_;
    std::vector<DeviceArray<int32_t>> dev_tokens_;
    std::vector<std::array<int32_t, 7>> host_tokens_;
    std::vector<int> slot_pos_;
    std::vector<int> slot_round_;
    std::vector<int> slot_host_count_;
    std::vector<int> slot_max_tokens_;
};

void test_e2e_spec_batch_dynamic_m_stride_and_skip_draft(const std::filesystem::path& model_path) {
    const std::array<int, 8> lens = {48, 64, 80, 96, 112, 128, 144, 160};
    const std::array<int, 8> gens = {6, 6, 8, 8, 12, 16, 22, 34};
    std::vector<std::vector<int32_t>> prompts(8);
    std::vector<int> prompt_lens(8);
    std::vector<std::vector<int32_t>> refs(8);
    const Sampling greedy = greedy_sampling();

    for (std::size_t i = 0; i < 8; ++i) {
        prompts[i] = make_synth_ids(1000 + i * 37, lens[i]);
        prompt_lens[i] = lens[i];
        auto single_eng = open_engine(make_batch_options(model_path, 1));
        refs[i] = run_generate(*single_eng, prompts[i], gens[i], greedy).tokens;
        SEPPIA_TEST_EQ(refs[i].size(), static_cast<std::size_t>(gens[i]));
    }

    ScriptedMultiSlotDrafter drafter(refs, prompt_lens);
    Options rt_opt = make_batch_options(model_path, 8);
    const gpu::Facts facts = gpu::read(0);
    const ResolvedOptions resolved = resolve_options(rt_opt, facts);
    register_builtin_models();
    models::RuntimeConfig rcfg = make_runtime_config(resolved, facts, true, true);
    auto rt = models::open_model(rcfg, edit::Plan{});

    drafter.configure_slots(8, rt->stream());
    rt->bind_drafter(&drafter);
    rt->finalize_ctx_and_graphs(2048);

    perf::state().reset();

    std::vector<std::vector<int32_t>> outs(8);
    std::array<bool, 8> done{};
    for (int s = 0; s < 8; ++s) {
        const auto su = static_cast<std::size_t>(s);
        rt->begin_slot_prefill(s, models::PrefillRequest{prompts[su], {}, 0, true, {}}, &drafter);
        while (!rt->advance_slot_prefill(s, 256).done) {}
        const models::SlotStepResult sr =
            rt->begin_slot_decode(s, gens[su], greedy, prompts[su], {}, &drafter);
        outs[su].insert(outs[su].end(), sr.emitted().begin(), sr.emitted().end());
        done[su] = sr.finished;
    }

    bool saw_b_gt4_skip = false;
    bool saw_b4_cap1 = false;
    bool saw_b3_cap1 = false;
    bool saw_b2_cap3 = false;
    bool saw_b1_full = false;
    int total_accepted = 0;

    int guard = 0;
    for (;;) {
        std::vector<int> active;
        for (int s = 0; s < 8; ++s) {
            if (!done[static_cast<std::size_t>(s)]) active.push_back(s);
        }
        if (active.empty()) break;
        SEPPIA_TEST_CHECK(++guard < 256);

        const int act_n = static_cast<int>(active.size());
        std::vector<models::SlotStepResult> res(active.size());
        rt->step_decode_batch(active, res);

        for (std::size_t i = 0; i < active.size(); ++i) {
            const int s = active[i];
            const auto su = static_cast<std::size_t>(s);
            const models::SlotStepResult& r = res[i];
            if (act_n >= 5) {
                SEPPIA_TEST_EQ(r.draft_proposed, 0);
                saw_b_gt4_skip = true;
            } else if (act_n == 4) {
                SEPPIA_TEST_CHECK(r.draft_proposed <= 1);
                if (r.draft_proposed == 1) saw_b4_cap1 = true;
            } else if (act_n == 3) {
                SEPPIA_TEST_CHECK(r.draft_proposed <= 1);
                if (r.draft_proposed == 1) saw_b3_cap1 = true;
            } else if (act_n == 2) {
                SEPPIA_TEST_CHECK(r.draft_proposed <= 3);
                if (r.draft_proposed == 3) saw_b2_cap3 = true;
            } else {
                SEPPIA_TEST_CHECK(r.draft_proposed <= 7);
                if (r.draft_proposed > 3) saw_b1_full = true;
            }
            total_accepted += r.draft_accepted;
            outs[su].insert(outs[su].end(), r.emitted().begin(), r.emitted().end());
            if (r.finished) done[su] = true;
        }
    }

    for (std::size_t i = 0; i < 8; ++i) {
        SEPPIA_TEST_CHECK(outs[i] == refs[i]);
    }
    rt->bind_drafter(nullptr);
    SEPPIA_TEST_CHECK(saw_b_gt4_skip && saw_b4_cap1 && saw_b3_cap1 && saw_b2_cap3 && saw_b1_full);
    SEPPIA_TEST_CHECK(total_accepted > 0);
    SEPPIA_TEST_CHECK(drafter.advance_batch_calls > 0 && drafter.advance_slot_calls > 0);
    SEPPIA_TEST_CHECK(drafter.saw_skip_draft_true && drafter.saw_skip_draft_false);
    SEPPIA_TEST_CHECK(drafter.saw_cap_1 && drafter.saw_cap_3);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
    SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
    {
        std::lock_guard<std::mutex> lk(perf::state().notes_mu);
        SEPPIA_TEST_EQ(perf::state().notes.count("graph_cache_evict"), std::size_t{0});
    }
    std::printf(
        "PASS [e2e spec batch B=8->4->2->1 dynamic m_stride + skip_draft] 8/8 exact, "
        "accepted=%d, advance_batch=%d, graph_cache_evict=0\n",
        total_accepted, drafter.advance_batch_calls);
}

void test_e2e_ple_3gram_boundary_isolation(const std::filesystem::path& dir) {
    const std::filesystem::path ple_strong_path = write_synthetic_qwen4_ple_gguf(dir, 0.35f);

    std::vector<int32_t> target_prompt = make_synth_ids(4401, 72);
    std::vector<int32_t> alt_tail_prompt = target_prompt;
    alt_tail_prompt[alt_tail_prompt.size() - 2] = k_ple_eos;

    std::vector<int32_t> ref_target;
    std::vector<int32_t> ref_alt;
    {
        auto eng1 = open_engine(make_batch_options(ple_strong_path, 1));
        ref_target = run_generate(*eng1, target_prompt, 20, greedy_sampling()).tokens;
    }
    {
        auto eng2 = open_engine(make_batch_options(ple_strong_path, 1));
        ref_alt = run_generate(*eng2, alt_tail_prompt, 20, greedy_sampling()).tokens;
    }
    SEPPIA_TEST_CHECK(ref_target != ref_alt);

    std::vector<int32_t> neighbor_a = make_synth_ids(5501, 64);
    neighbor_a.push_back(k_ple_eos);
    neighbor_a.push_back(777);
    std::vector<int32_t> neighbor_b = make_synth_ids(6602, 110);
    neighbor_b.push_back(9999);
    neighbor_b.push_back(12345);

    auto bat_eng = open_engine(make_batch_options(ple_strong_path, 4));
    const std::array<BatchReqSpec, 2> pair_a = {{
        {neighbor_a, 24},
        {target_prompt, 20},
    }};
    const std::vector<GenOut> out_a = run_concurrent_batch(*bat_eng, pair_a);
    SEPPIA_TEST_CHECK(out_a[1].tokens == ref_target);

    auto bat_eng2 = open_engine(make_batch_options(ple_strong_path, 4));
    const std::array<BatchReqSpec, 3> pair_b = {{
        {neighbor_b, 24},
        {target_prompt, 20},
        {alt_tail_prompt, 20},
    }};
    const std::vector<GenOut> out_b = run_concurrent_batch(*bat_eng2, pair_b);
    SEPPIA_TEST_CHECK(out_b[1].tokens == ref_target);
    SEPPIA_TEST_CHECK(out_b[2].tokens == ref_alt);

    std::printf(
        "PASS [e2e PLE 3-gram boundary isolation] active PLE effect verified & zero cross-slot "
        "3-gram bleed\n");
}

void test_e2e_intra_gpu_checkpoint_fork(const std::filesystem::path& model_path) {
    const std::vector<int32_t> shared_a = make_synth_ids(7100, 256);
    const std::vector<int32_t> q1 = make_synth_ids(7101, 48);
    const std::vector<int32_t> q2 = make_synth_ids(7102, 72);

    std::vector<int32_t> a_plus_q1 = shared_a;
    a_plus_q1.insert(a_plus_q1.end(), q1.begin(), q1.end());
    std::vector<int32_t> a_plus_q2 = shared_a;
    a_plus_q2.insert(a_plus_q2.end(), q2.begin(), q2.end());

    const Sampling greedy = greedy_sampling();
    std::vector<int32_t> ref_a;
    std::vector<int32_t> ref_aq1;
    std::vector<int32_t> ref_aq2;
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref_a = run_generate(*e, shared_a, 24, greedy).tokens;
    }
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref_aq1 = run_generate(*e, a_plus_q1, 20, greedy).tokens;
    }
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref_aq2 = run_generate(*e, a_plus_q2, 20, greedy).tokens;
    }

    auto eng = open_engine(make_batch_options(model_path, 4, 256));
    const int h0 = eng->begin_request(Prompt{shared_a, {}}, 24, greedy, {});
    SEPPIA_TEST_EQ(h0, 0);

    std::vector<int32_t> out0;
    std::vector<EngineSlotStep> steps;
    while (out0.size() < 4) {
        const std::array<int, 1> act = {h0};
        eng->step_requests(act, steps);
        SEPPIA_TEST_EQ(steps.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(!steps[0].failure.has_value());
        out0.insert(out0.end(), steps[0].tokens.begin(), steps[0].tokens.end());
        SEPPIA_TEST_CHECK(!steps[0].finished);
    }

    std::atomic<int> reused1{-1};
    std::atomic<int> reused2{-1};
    const int h1 = eng->begin_request(Prompt{a_plus_q1, {}}, 20, greedy, {}, {}, &reused1);
    const int h2 = eng->begin_request(Prompt{a_plus_q2, {}}, 20, greedy, {}, {}, &reused2);
    SEPPIA_TEST_CHECK(h1 != h0 && h2 != h0 && h1 != h2);
    SEPPIA_TEST_EQ(reused1.load(), static_cast<int>(shared_a.size()));
    SEPPIA_TEST_EQ(reused2.load(), static_cast<int>(shared_a.size()));

    std::vector<int32_t> out1;
    std::vector<int32_t> out2;
    GenerateStats st1{};
    GenerateStats st2{};
    std::array<bool, 3> done = {false, false, false};
    const std::array<int, 3> handles = {h0, h1, h2};

    int guard_iters = 0;
    for (;;) {
        std::vector<int> act;
        for (std::size_t i = 0; i < 3; ++i) {
            if (!done[i]) act.push_back(handles[i]);
        }
        if (act.empty()) break;
        SEPPIA_TEST_CHECK(++guard_iters < 1024);

        eng->step_requests(act, steps);
        for (const EngineSlotStep& s : steps) {
            SEPPIA_TEST_CHECK(!s.failure.has_value());
            if (s.slot_handle == h0) {
                out0.insert(out0.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h0, false);
                    done[0] = true;
                }
            } else if (s.slot_handle == h1) {
                out1.insert(out1.end(), s.tokens.begin(), s.tokens.end());
                st1 = s.stats;
                if (s.finished) {
                    eng->release_request(h1, false);
                    done[1] = true;
                }
            } else if (s.slot_handle == h2) {
                out2.insert(out2.end(), s.tokens.begin(), s.tokens.end());
                st2 = s.stats;
                if (s.finished) {
                    eng->release_request(h2, false);
                    done[2] = true;
                }
            }
        }
    }

    SEPPIA_TEST_CHECK(st1.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_CHECK(st2.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(st1.reused_tokens, static_cast<int>(shared_a.size()));
    SEPPIA_TEST_EQ(st2.reused_tokens, static_cast<int>(shared_a.size()));
    SEPPIA_TEST_CHECK(out0 == ref_a);
    SEPPIA_TEST_CHECK(out1 == ref_aq1);
    SEPPIA_TEST_CHECK(out2 == ref_aq2);

    std::printf(
        "PASS [e2e intra-GPU HBM2e clone_slot_checkpoint] busy slot0 + concurrent A+Q1 & A+Q2 "
        "reuse=checkpoint reused=%zu exact\n",
        shared_a.size());
}

void test_e2e_cooperative_shared_prefix_fork_waves(const std::filesystem::path& model_path) {
    const std::vector<int32_t> shared_p = make_synth_ids(9500, 1024);
    const std::array<int, 4> w1_suf_lens = {64, 80, 96, 112};
    const std::array<int, 4> w2_suf_lens = {72, 88, 104, 120};
    const Sampling greedy = greedy_sampling();

    std::array<BatchReqSpec, 4> w1_specs{};
    std::array<BatchReqSpec, 4> w2_specs{};
    std::array<std::vector<int32_t>, 4> ref_w1{};
    std::array<std::vector<int32_t>, 4> ref_w2{};

    auto make_fork_opt = [&](int max_batch) {
        Options o = make_batch_options(model_path, max_batch, 256, 2048);
        o.overrides.kv = kv::Format::seal4;
        return o;
    };
    for (std::size_t i = 0; i < 4; ++i) {
        const std::vector<int32_t> s1 =
            make_synth_ids(1110 + static_cast<uint64_t>(i) * 37, w1_suf_lens[i]);
        w1_specs[i].prompt = shared_p;
        w1_specs[i].prompt.insert(w1_specs[i].prompt.end(), s1.begin(), s1.end());
        w1_specs[i].max_new_tokens = 16;

        const std::vector<int32_t> s2 =
            make_synth_ids(1310 + static_cast<uint64_t>(i) * 41, w2_suf_lens[i]);
        w2_specs[i].prompt = shared_p;
        w2_specs[i].prompt.insert(w2_specs[i].prompt.end(), s2.begin(), s2.end());
        w2_specs[i].max_new_tokens = 16;

        {
            auto e = open_engine(make_fork_opt(1));
            ref_w1[i] = run_generate(*e, w1_specs[i].prompt, w1_specs[i].max_new_tokens, greedy)
                            .tokens;
        }
        {
            auto e = open_engine(make_fork_opt(1));
            ref_w2[i] = run_generate(*e, w2_specs[i].prompt, w2_specs[i].max_new_tokens, greedy)
                            .tokens;
        }
    }

    std::vector<int32_t> ref_exact;
    {
        auto e = open_engine(make_fork_opt(1));
        ref_exact = run_generate(*e, shared_p, 16, greedy).tokens;
    }

    auto eng = open_engine(make_fork_opt(4));

    perf::state().reset();
    const std::vector<GenOut> got_w1 = run_concurrent_batch(*eng, w1_specs);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
    int w1_forked_peers = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        SEPPIA_TEST_CHECK(got_w1[i].tokens == ref_w1[i]);
        if (got_w1[i].stats.reuse == ReuseMode::checkpoint &&
            got_w1[i].stats.reused_tokens >= 1024) {
            ++w1_forked_peers;
        }
    }
    SEPPIA_TEST_EQ(w1_forked_peers, 3);

    perf::state().reset();
    const std::vector<GenOut> got_w2 = run_concurrent_batch(*eng, w2_specs);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
    for (std::size_t i = 0; i < 4; ++i) {
        SEPPIA_TEST_CHECK(got_w2[i].tokens == ref_w2[i]);
        SEPPIA_TEST_CHECK(got_w2[i].stats.reuse == ReuseMode::checkpoint);
        SEPPIA_TEST_CHECK(got_w2[i].stats.reused_tokens >= 1024);
    }

    const GenOut got_exact = run_generate(*eng, shared_p, 16, greedy);
    SEPPIA_TEST_EQ(got_exact.stats.reused_tokens, 0);
    SEPPIA_TEST_CHECK(got_exact.tokens == ref_exact);

    std::printf(
        "PASS [e2e cooperative shared-prefix fork Wave1+Wave2] wave1_peers=3/3 wave2_hits=4/4 "
        "exact_len_guard=OK 100%% greedy-exact\n");
}

void test_e2e_srpf_chunked_prefill_interleaving(const std::filesystem::path& model_path) {
    const std::vector<int32_t> p0 = make_synth_ids(8201, 128);
    const std::vector<int32_t> p1 = make_synth_ids(8202, 1024);
    const Sampling greedy = greedy_sampling();

    std::vector<int32_t> ref0;
    std::vector<int32_t> ref1;
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref0 = run_generate(*e, p0, 28, greedy).tokens;
    }
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref1 = run_generate(*e, p1, 20, greedy).tokens;
    }

    perf::state().reset();
    auto eng = open_engine(make_batch_options(model_path, 4, 256));
    const int h0 = eng->begin_request(Prompt{p0, {}}, 28, greedy, {});
    SEPPIA_TEST_EQ(h0, 0);

    std::vector<int32_t> out0;
    std::vector<EngineSlotStep> steps;
    while (out0.size() < 2) {
        const std::array<int, 1> act = {h0};
        eng->step_requests(act, steps);
        SEPPIA_TEST_CHECK(!steps[0].failure.has_value());
        out0.insert(out0.end(), steps[0].tokens.begin(), steps[0].tokens.end());
    }

    const int h1 = eng->begin_request(Prompt{p1, {}}, 20, greedy, {});
    SEPPIA_TEST_EQ(h1, 1);

    std::vector<int32_t> out1;
    bool d0 = false;
    bool d1 = false;
    int prefill_interleaved_steps = 0;
    int slot0_tokens_during_prefill = 0;
    bool slot1_prefill_completed = false;

    int guard_iters = 0;
    while (!d0 || !d1) {
        SEPPIA_TEST_CHECK(++guard_iters < 1024);
        std::vector<int> act;
        if (!d0) act.push_back(h0);
        if (!d1) act.push_back(h1);

        eng->step_requests(act, steps);
        int s0_delta = 0;
        bool s1_was_prefilling = !slot1_prefill_completed;
        for (const EngineSlotStep& s : steps) {
            SEPPIA_TEST_CHECK(!s.failure.has_value());
            if (s.slot_handle == h0) {
                s0_delta = static_cast<int>(s.tokens.size());
                out0.insert(out0.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h0, false);
                    d0 = true;
                }
            } else if (s.slot_handle == h1) {
                if (s.prefill_done) slot1_prefill_completed = true;
                out1.insert(out1.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h1, false);
                    d1 = true;
                }
            }
        }
        if (s1_was_prefilling) {
            ++prefill_interleaved_steps;
            slot0_tokens_during_prefill += s0_delta;
        }
    }

    SEPPIA_TEST_EQ(prefill_interleaved_steps, 4);
    SEPPIA_TEST_CHECK(slot0_tokens_during_prefill >= 6);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
    SEPPIA_TEST_CHECK(out0 == ref0);
    SEPPIA_TEST_CHECK(out1 == ref1);

    std::printf(
        "PASS [e2e SRPF slice=256 x 4 interleaved prefill] prefill_slices=%d "
        "slot0_decoded_during_prefill=%d decode_graph=ON 100%% exact\n",
        prefill_interleaved_steps, slot0_tokens_during_prefill);
}

void test_e2e_slot_scoped_cancellation(const std::filesystem::path& model_path) {
    const std::vector<int32_t> p0 = make_synth_ids(1037, 112);
    const std::vector<int32_t> p1 = make_synth_ids(9302, 140);
    const std::vector<int32_t> p2 = make_synth_ids(9303, 96);
    const std::vector<int32_t> p3 = make_synth_ids(9304, 104);
    const Sampling greedy = greedy_sampling();

    std::vector<int32_t> ref0;
    std::vector<int32_t> ref2;
    std::vector<int32_t> ref3;
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref0 = run_generate(*e, p0, 28, greedy).tokens;
    }
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref2 = run_generate(*e, p2, 28, greedy).tokens;
    }
    {
        auto e = open_engine(make_batch_options(model_path, 1));
        ref3 = run_generate(*e, p3, 18, greedy).tokens;
    }

    auto eng = open_engine(make_batch_options(model_path, 4));
    std::atomic<bool> cancel_flag{false};
    const int h0 = eng->begin_request(Prompt{p0, {}}, 28, greedy, {});
    const int h1 =
        eng->begin_request(Prompt{p1, {}}, 28, greedy, {}, CancelToken{&cancel_flag});
    const int h2 = eng->begin_request(Prompt{p2, {}}, 28, greedy, {});
    SEPPIA_TEST_EQ(h0, 0);
    SEPPIA_TEST_EQ(h1, 1);
    SEPPIA_TEST_EQ(h2, 2);

    std::vector<int32_t> out0;
    std::vector<int32_t> out1;
    std::vector<int32_t> out2;
    std::vector<EngineSlotStep> steps;

    while (out0.size() < 6 || out1.size() < 6 || out2.size() < 6) {
        const std::array<int, 3> act = {h0, h1, h2};
        eng->step_requests(act, steps);
        for (const EngineSlotStep& s : steps) {
            SEPPIA_TEST_CHECK(!s.failure.has_value());
            if (s.slot_handle == h0) out0.insert(out0.end(), s.tokens.begin(), s.tokens.end());
            if (s.slot_handle == h1) out1.insert(out1.end(), s.tokens.begin(), s.tokens.end());
            if (s.slot_handle == h2) out2.insert(out2.end(), s.tokens.begin(), s.tokens.end());
        }
    }

    cancel_flag.store(true, std::memory_order_release);
    {
        const std::array<int, 3> act = {h0, h1, h2};
        eng->step_requests(act, steps);
        bool saw_cancel = false;
        for (const EngineSlotStep& s : steps) {
            SEPPIA_TEST_CHECK(!s.failure.has_value());
            if (s.slot_handle == h0) out0.insert(out0.end(), s.tokens.begin(), s.tokens.end());
            if (s.slot_handle == h2) out2.insert(out2.end(), s.tokens.begin(), s.tokens.end());
            if (s.slot_handle == h1) {
                SEPPIA_TEST_CHECK(s.finished);
                SEPPIA_TEST_CHECK(s.stats.finish == FinishReason::cancelled);
                eng->release_request(h1, true);
                saw_cancel = true;
            }
        }
        SEPPIA_TEST_CHECK(saw_cancel);
    }

    const int h3 = eng->begin_request(Prompt{p3, {}}, 18, greedy, {});
    std::vector<int32_t> out3;
    bool d0 = false;
    bool d2 = false;
    bool d3 = false;
    int guard_iters = 0;
    while (!d0 || !d2 || !d3) {
        SEPPIA_TEST_CHECK(++guard_iters < 1024);
        std::vector<int> act;
        if (!d0) act.push_back(h0);
        if (!d2) act.push_back(h2);
        if (!d3) act.push_back(h3);

        eng->step_requests(act, steps);
        for (const EngineSlotStep& s : steps) {
            SEPPIA_TEST_CHECK(!s.failure.has_value());
            if (s.slot_handle == h0) {
                out0.insert(out0.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h0, false);
                    d0 = true;
                }
            } else if (s.slot_handle == h2) {
                out2.insert(out2.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h2, false);
                    d2 = true;
                }
            } else if (s.slot_handle == h3) {
                out3.insert(out3.end(), s.tokens.begin(), s.tokens.end());
                if (s.finished) {
                    eng->release_request(h3, false);
                    d3 = true;
                }
            }
        }
    }

    SEPPIA_TEST_CHECK(out0 == ref0);
    SEPPIA_TEST_CHECK(out2 == ref2);
    SEPPIA_TEST_CHECK(out3 == ref3);

    Options rt_opt = make_batch_options(model_path, 4);
    const gpu::Facts facts = gpu::read(0);
    const ResolvedOptions resolved = resolve_options(rt_opt, facts);
    register_builtin_models();
    const models::RuntimeConfig rcfg = make_runtime_config(resolved, facts, true, false);
    auto rt = models::open_model(rcfg, edit::Plan{});
    rt->finalize_ctx_and_graphs(2048);

    rt->begin_slot_prefill(0, models::PrefillRequest{p0, {}, 0, false, {}});
    rt->begin_slot_prefill(1, models::PrefillRequest{p1, {}, 0, false, {}});
    while (!rt->advance_slot_prefill(0, 128).done) {}
    (void)rt->advance_slot_prefill(1, 64);
    rt->abort_slot(1);
    rt->reset_slot(1);

    std::vector<int32_t> rt_out0;
    models::SlotStepResult sr0 = rt->begin_slot_decode(0, 12, greedy, p0, {});
    rt_out0.insert(rt_out0.end(), sr0.emitted().begin(), sr0.emitted().end());
    while (!sr0.finished) {
        const std::array<int, 1> s_arr = {0};
        std::array<models::SlotStepResult, 1> r_arr{};
        rt->step_decode_batch(s_arr, r_arr);
        sr0 = r_arr[0];
        rt_out0.insert(rt_out0.end(), sr0.emitted().begin(), sr0.emitted().end());
    }
    SEPPIA_TEST_CHECK(std::equal(rt_out0.begin(), rt_out0.end(), ref0.begin()));

    std::printf(
        "PASS [e2e slot-scoped cancellation + abort_slot] cancelled slot1 mid-decode & recycled "
        "cleanly; slot0/slot2/recycled exact\n");
}

class ScriptedRepeatPenaltyDrafter final : public draft::Drafter {
  public:
    ScriptedRepeatPenaltyDrafter(std::vector<int32_t> truth, std::vector<int32_t> prompt)
        : truth_(std::move(truth)), prompt_(std::move(prompt)), dev_tokens_(4) {}

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 3; }
    uint64_t fingerprint_hash() const noexcept override { return 0xFA17D4F2ULL; }
    draft::Proposal proposal_buffers() const noexcept override {
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = dev_tokens_.get();
        p.max_tokens = 3;
        p.host_count = 0;
        return p;
    }

    void reset(Stream) override { round_ = 0; }
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int token_pos, float, uint64_t, Stream stream) override {
        return emit_for_idx(token_pos - static_cast<int>(prompt_.size()) + 1, stream);
    }
    draft::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                            const uint16_t*, int first_verified_pos, float, uint64_t,
                            Stream stream) override {
        const int next_idx =
            (first_verified_pos - static_cast<int>(prompt_.size())) +
            static_cast<int>(verified_tokens.size());
        return emit_for_idx(next_idx, stream);
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

  private:
    draft::Proposal emit_for_idx(int idx, Stream stream) {
        draft::Proposal p = proposal_buffers();
        const int r = round_++;
        auto safe_truth = [&](int off) -> int32_t {
            const int i = std::clamp(idx + off, 0, static_cast<int>(truth_.size()) - 1);
            return truth_[static_cast<std::size_t>(i)];
        };
        std::vector<int32_t> toks;
        if (r == 0) {
            const int32_t t = safe_truth(0);
            toks = {t, t, t};
        } else if (r == 1) {
            const int32_t t0 = safe_truth(0);
            const int32_t t1 = safe_truth(1);
            toks = {t0, t1, t1};
        } else if (r == 2) {
            const int32_t pt = prompt_[5 % prompt_.size()];
            toks = {pt, pt, pt};
        } else if (r == 3) {
            toks = {};
        } else if (r == 4) {
            toks = {safe_truth(0), safe_truth(1), safe_truth(2)};
        } else {
            const int32_t t = safe_truth(0);
            toks = {t, t, (t + 17) % k_vocab};
        }
        p.host_count = static_cast<int>(toks.size());
        if (!toks.empty()) {
            std::copy(toks.begin(), toks.end(), host_tokens_.begin());
            CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.get(), host_tokens_.data(),
                                       toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_download(stream);
        }
        return p;
    }

    std::vector<int32_t> truth_;
    std::vector<int32_t> prompt_;
    DeviceArray<int32_t> dev_tokens_;
    std::array<int32_t, 4> host_tokens_{};
    int round_ = 0;
};

void test_e2e_fused_argmax_penalty_parity(const std::filesystem::path& model_path) {
    std::vector<int32_t> prompt = make_synth_ids(2711, 140);
    constexpr int k_gen = 16;

    Sampling pen_sampling{};
    pen_sampling.temperature = 0.0f;
    pen_sampling.repetition_penalty = 8.0f;
    pen_sampling.frequency_penalty = 4.0f;
    pen_sampling.presence_penalty = 4.0f;
    const kq::head::PenaltyParams head_pen{
        pen_sampling.presence_penalty, pen_sampling.frequency_penalty,
        pen_sampling.repetition_penalty};

    auto open_single_rt = [&](bool enable_spec, draft::Drafter* drafter = nullptr) {
        Options opt = make_batch_options(model_path, 1);
        if (enable_spec) opt.overrides.drafter = draft::Kind::dflash2;
        const gpu::Facts facts = gpu::read(0);
        const ResolvedOptions resolved = resolve_options(opt, facts);
        register_builtin_models();
        const models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, enable_spec);
        auto rt = models::open_model(cfg, edit::Plan{});
        if (drafter != nullptr) rt->bind_drafter(drafter);
        rt->finalize_ctx_and_graphs(2048);
        return rt;
    };

    std::vector<int32_t> unpen_truth;
    {
        auto eng = open_engine(make_batch_options(model_path, 1));
        for (int attempt = 0; attempt < 8; ++attempt) {
            unpen_truth = run_generate(*eng, prompt, k_gen, greedy_sampling()).tokens;
            bool hits = false;
            for (std::size_t i = 0; i < unpen_truth.size() && !hits; ++i) {
                if (std::find(prompt.begin(), prompt.end(), unpen_truth[i]) != prompt.end()) {
                    hits = true;
                }
                for (std::size_t j = 0; j < i && !hits; ++j) {
                    if (unpen_truth[j] == unpen_truth[i]) hits = true;
                }
            }
            if (hits) break;
            prompt.insert(prompt.begin(), unpen_truth.begin(), unpen_truth.end());
        }
    }

    std::vector<int32_t> full_oracle;
    {
        validate::LogitsSession sess(make_batch_options(model_path, 1));
        std::vector<uint32_t> pen_state(k_vocab, 0u);
        for (int32_t id : prompt) {
            if (id >= 0 && id < k_vocab) pen_state[static_cast<std::size_t>(id)] |= 0x80000000u;
        }
        DeviceArray<uint32_t> d_pen(pen_state);
        DeviceArray<float> d_logits(k_vocab);
        DeviceArray<int32_t> d_tok(1);
        cuda::OwnedStream st = cuda::OwnedStream::create();

        std::vector<float> logits = sess.prefill_logits(prompt);
        int pos = static_cast<int>(prompt.size());
        for (int step = 0; step < k_gen; ++step) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits.get(), logits.data(), k_vocab * sizeof(float),
                                       cudaMemcpyHostToDevice, st.get()));
            kq::head::apply_penalties(d_logits.get(), 1, k_vocab, k_vocab, d_pen.get(), nullptr,
                                      head_pen, st.get());
            cuda::sync_download(st.get());
            const std::vector<float> pen_logits = d_logits.download();
            const int32_t best = static_cast<int32_t>(
                std::max_element(pen_logits.begin(), pen_logits.end()) - pen_logits.begin());
            full_oracle.push_back(best);
            if (step + 1 < k_gen) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok.get(), &best, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st.get()));
                kq::head::add_generated_tokens(d_pen.get(), k_vocab, d_tok.get(), 1, st.get());
                cuda::sync_download(st.get());
                logits = sess.decode_logits(best, pos++);
            }
        }
    }
    SEPPIA_TEST_EQ(full_oracle.size(), static_cast<std::size_t>(k_gen));
    SEPPIA_TEST_CHECK(full_oracle != unpen_truth);

    {
        auto rt = open_single_rt(false);
        const models::PrefillResult pre = rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
        std::vector<int32_t> plain_toks;
        perf::state().reset();
        (void)rt->run_plain_decode(
            pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, pen_sampling, {},
            [&](std::span<const int32_t> chunk) {
                plain_toks.insert(plain_toks.end(), chunk.begin(), chunk.end());
                return true;
            },
            CancelToken{}, prompt);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        SEPPIA_TEST_CHECK(plain_toks == full_oracle);

        Sampling topk1_pen = pen_sampling;
        topk1_pen.temperature = 0.7f;
        topk1_pen.top_k = 1;
        topk1_pen.seed = 42ULL;
        rt->reset_state();
        const models::PrefillResult pre2 =
            rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
        std::vector<int32_t> topk1_toks;
        perf::state().reset();
        (void)rt->run_plain_decode(
            pre2.last_logits_dev, static_cast<int>(prompt.size()), k_gen, topk1_pen, {},
            [&](std::span<const int32_t> chunk) {
                topk1_toks.insert(topk1_toks.end(), chunk.begin(), chunk.end());
                return true;
            },
            CancelToken{}, prompt);
        SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);
        SEPPIA_TEST_CHECK(topk1_toks == full_oracle);
    }

    {
        ScriptedRepeatPenaltyDrafter drafter(full_oracle, prompt);
        auto rt = open_single_rt(true, &drafter);
        const models::PrefillResult pre =
            rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}}, &drafter);
        std::vector<int32_t> spec_toks;
        perf::state().reset();
        const models::SpecStats st = rt->run_spec_decode(
            pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, pen_sampling, {}, drafter,
            [&](std::span<const int32_t> chunk) {
                spec_toks.insert(spec_toks.end(), chunk.begin(), chunk.end());
                return true;
            },
            CancelToken{}, prompt);
        rt->bind_drafter(nullptr);
        SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
        SEPPIA_TEST_CHECK(st.accepted_tokens > 0);
        SEPPIA_TEST_CHECK(spec_toks == full_oracle);
    }

    {
        auto rt_full = open_single_rt(false);
        (void)rt_full->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
        const std::array<int32_t, 4> batch_rep = {
            full_oracle[0], full_oracle[1], full_oracle[1], full_oracle[1]};
        rt_full->set_inputs(batch_rep, static_cast<int>(prompt.size()));
        const float* full_m4_dev = rt_full->run_step(4);

        const Stream s = rt_full->stream();
        DeviceArray<float> d_logits(4u * k_vocab);
        CUDA_CHECK(cudaMemcpyAsync(d_logits.get(), full_m4_dev, 4u * k_vocab * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        std::vector<uint32_t> pen_state(k_vocab, 0u);
        for (int32_t id : prompt) {
            if (id >= 0 && id < k_vocab) pen_state[static_cast<std::size_t>(id)] |= 0x80000000u;
        }
        pen_state[static_cast<std::size_t>(full_oracle[0])] += 1u;
        DeviceArray<uint32_t> d_pen(pen_state);
        const std::array<int32_t, 3> drafts = {full_oracle[1], full_oracle[1], full_oracle[1]};
        DeviceArray<int32_t> d_drafts(std::span<const int32_t>(drafts.data(), drafts.size()));
        kq::head::apply_penalties(d_logits.get(), 4, k_vocab, k_vocab, d_pen.get(), d_drafts.get(),
                                  head_pen, s);
        cuda::sync_download(s);
        const std::vector<float> got_m4 = d_logits.download();
        const auto row_argmax = [&](int r) {
            const auto begin = got_m4.begin() + static_cast<std::ptrdiff_t>(r * k_vocab);
            return static_cast<int32_t>(std::max_element(begin, begin + k_vocab) - begin);
        };
        SEPPIA_TEST_EQ(row_argmax(0), full_oracle[1]);
        SEPPIA_TEST_EQ(row_argmax(1), full_oracle[2]);
    }

    std::printf("PASS [e2e HeadMode::fused_argmax vs full_logits+penalties] m=1 + m=4 repeated "
                "drafts 100%% exact (graphs=ON)\n");
}

}

}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("model_batch_parity", [] {
        GpuContext ctx;
        std::printf("Running model_batch_parity on %s (sm_%d%d, %d SMs)\n", ctx.facts.name.data(),
                    ctx.facts.cc_major, ctx.facts.cc_minor, ctx.facts.sms);

        test_batched_dense_gemv_swiglu_head(ctx);
        test_batched_router_256_fused(ctx);
        test_batched_gqa_qsa_heterogeneous(ctx);
        test_batched_gdn_conv_recurrent_replay(ctx);
        test_batched_qwen4_ple_snap_penalties(ctx);
        test_fused_argmax_penalty_kernel_parity(ctx);

        const seppia::test::TempDir synth_dir("seppia_batch_parity_gguf");
        const std::filesystem::path model_path =
            synth::write_synthetic_qwen4_ple_gguf(synth_dir.path());

        synth::test_e2e_greedy_token_and_scheduler_parity(model_path);
        synth::test_e2e_fused_argmax_penalty_parity(model_path);
        synth::test_e2e_spec_batch_dynamic_m_stride_and_skip_draft(model_path);
        synth::test_e2e_intra_gpu_checkpoint_fork(model_path);
        synth::test_e2e_cooperative_shared_prefix_fork_waves(model_path);
        synth::test_e2e_srpf_chunked_prefill_interleaving(model_path);
        synth::test_e2e_slot_scoped_cancellation(model_path);

        const seppia::test::TempDir ple_dir("seppia_batch_parity_ple_iso");
        synth::test_e2e_ple_3gram_boundary_isolation(ple_dir.path());

        std::printf("PASS model_batch_parity: ALL L0/L1 batched kernel & LiveEngine checks passed\n");
    });
}
