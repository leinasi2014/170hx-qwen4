#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "models/common/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace kq = seppia::kernels;

namespace {

constexpr int k_hidden = 2048;
constexpr int k_inter_full = 512;
constexpr int k_experts = 256;
constexpr int k_alloc = 12;
constexpr int k_topk = 8;

constexpr moe::Shape make_shape(int inter) noexcept {
    return moe::Shape{
        .hidden = k_hidden,
        .inter = inter,
        .experts = k_experts,
        .top_k = k_topk,
        .softcap_act = false,
    };
}

constexpr moe::Shape k_shape_full = make_shape(k_inter_full);

struct Raw {
    weights::ExpertFormat fmt = weights::ExpertFormat::bf16;
    int rows = 0;
    int cols = 0;
    std::size_t row_bytes = 0;
    std::vector<uint8_t> bytes;
};

weights::Storage storage_of(weights::ExpertFormat f) {
    switch (f) {
        case weights::ExpertFormat::bf16: return weights::Storage::bf16;
        case weights::ExpertFormat::q8_0: return weights::Storage::q8_0;
        case weights::ExpertFormat::q4_k: return weights::Storage::q4_k;
        case weights::ExpertFormat::iq4_xs: return weights::Storage::iq4_xs;
        default: throw std::invalid_argument("kernels_moe_tp: unsupported test format");
    }
}

std::string fmt_name(weights::ExpertFormat f) {
    const auto n = weights::name_of(f);
    return std::string(n.data(), n.size());
}

std::size_t row_bytes_of(weights::ExpertFormat f, int cols) {
    return weights::storage_bytes(storage_of(f), static_cast<std::size_t>(cols)).value();
}

void fill_row(Rng& rng, weights::ExpertFormat f, int cols, double sd, uint8_t* rp) {
    if (f == weights::ExpertFormat::bf16) {
        const std::vector<float> v = randn_bf16(rng, static_cast<std::size_t>(cols), sd);
        const auto bf = to_bf16(v);
        std::memcpy(rp, bf.data(), bf.size() * 2);
    } else if (f == weights::ExpertFormat::q8_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ8_0 blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            for (int j = 0; j < 32; ++j) {
                blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    } else if (f == weights::ExpertFormat::q4_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ4_K blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
            blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
            for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    } else {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ4_XS blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 128.0 * rng.uniform(0.5, 1.5)));
            blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    }
}

Raw make_raw(Rng& rng, weights::ExpertFormat f, int rows, int cols, double sd) {
    Raw r;
    r.fmt = f;
    r.rows = rows;
    r.cols = cols;
    r.row_bytes = row_bytes_of(f, cols);
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * rows * r.row_bytes);
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_alloc) * rows; ++i) {
        fill_row(rng, f, cols, sd, r.bytes.data() + i * r.row_bytes);
    }
    return r;
}

std::vector<float> decode(const Raw& r) {
    std::vector<float> out(static_cast<std::size_t>(k_alloc) * r.rows * r.cols);
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_alloc) * r.rows; ++i) {
        const uint8_t* rp = r.bytes.data() + i * r.row_bytes;
        if (r.fmt == weights::ExpertFormat::bf16) {
            for (int c = 0; c < r.cols; ++c) {
                uint16_t bits = 0;
                std::memcpy(&bits, rp + static_cast<std::size_t>(c) * 2, 2);
                out[i * r.cols + c] = bf16_to_f32(bits);
            }
        } else {
            model::dequant_row_f32(storage_of(r.fmt), rp, r.cols, &out[i * r.cols]);
        }
        for (int c = 0; c < r.cols; ++c) out[i * r.cols + c] = round_bf16_f32(out[i * r.cols + c]);
    }
    return out;
}

Raw slice_w13(const Raw& full, weights::GateUpLayout layout, int shard, int tp) {
    const int inter_s = k_inter_full / tp;
    Raw r;
    r.fmt = full.fmt;
    r.rows = 2 * inter_s;
    r.cols = full.cols;
    r.row_bytes = full.row_bytes;
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * r.rows * r.row_bytes);
    for (int e = 0; e < k_alloc; ++e) {
        for (int row = 0; row < r.rows; ++row) {
            int src = 0;
            if (layout == weights::GateUpLayout::split) {
                src = row < inter_s ? shard * inter_s + row
                                    : k_inter_full + shard * inter_s + (row - inter_s);
            } else {
                src = 2 * shard * inter_s + row;
            }
            std::memcpy(r.bytes.data() + (static_cast<std::size_t>(e) * r.rows + row) * r.row_bytes,
                        full.bytes.data() + (static_cast<std::size_t>(e) * full.rows + src) * full.row_bytes,
                        r.row_bytes);
        }
    }
    return r;
}

Raw slice_w2(const Raw& full, int shard, int tp) {
    const int inter_s = k_inter_full / tp;
    Raw r;
    r.fmt = full.fmt;
    r.rows = full.rows;
    r.cols = inter_s;
    r.row_bytes = row_bytes_of(full.fmt, inter_s);
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * r.rows * r.row_bytes);
    for (std::size_t row = 0; row < static_cast<std::size_t>(k_alloc) * r.rows; ++row) {
        std::memcpy(r.bytes.data() + row * r.row_bytes,
                    full.bytes.data() + row * full.row_bytes + static_cast<std::size_t>(shard) * r.row_bytes,
                    r.row_bytes);
    }
    return r;
}

struct DevExpert {
    DeviceArray<uint8_t> w13;
    std::optional<DeviceArray<uint8_t>> w13_sc;
    DeviceArray<uint8_t> w2;
    std::optional<DeviceArray<uint8_t>> w2_sc;
    weights::Expert desc{};

    static void load_part(const GpuContext& ctx, const Raw& r, bool split_q8,
                          DeviceArray<uint8_t>& dst, std::optional<DeviceArray<uint8_t>>& sc,
                          const void*& out_w, const void*& out_sc) {
        if (split_q8 && r.fmt == weights::ExpertFormat::q8_0) {
            const std::size_t n_blk =
                static_cast<std::size_t>(k_alloc) * r.rows * static_cast<std::size_t>(r.cols / 32);
            DeviceArray<uint8_t> raw_dev(r.bytes);
            dst = DeviceArray<uint8_t>(moe::q8_0_split_qs_bytes(n_blk));
            sc.emplace(moe::q8_0_split_ds_bytes(n_blk));
            moe::split_q8_0_experts(raw_dev.get(), n_blk, dst.get(), sc->get(), ctx.stream.get());
            ctx.sync();
            out_w = dst.get();
            out_sc = sc->get();
            return;
        }
        dst = DeviceArray<uint8_t>(r.bytes);
        out_w = dst.get();
        out_sc = nullptr;
    }

    DevExpert(const GpuContext& ctx, const Raw& a, const Raw& b, weights::GateUpLayout layout,
              bool split_q8 = false) {
        load_part(ctx, a, split_q8, w13, w13_sc, desc.w13, desc.w13_scale);
        load_part(ctx, b, split_q8, w2, w2_sc, desc.w2, desc.w2_scale);
        desc.w13_format = a.fmt;
        desc.w2_format = b.fmt;
        desc.gate_up = layout;
    }
};

struct Stats {
    double rel_l2 = 0.0;
    double max_rel = 0.0;
};

Stats compare(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0, worst = 0.0, big = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            return {std::numeric_limits<double>::quiet_NaN(),
                    std::numeric_limits<double>::quiet_NaN()};
        }
        const double d = static_cast<double>(got[i]) - want[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
        worst = std::max(worst, std::fabs(d));
        big = std::max(big, static_cast<double>(std::fabs(want[i])));
    }
    return {std::sqrt(num / std::max(1e-30, den)), worst / std::max(1e-30, big)};
}

std::vector<int32_t> make_routing(Rng& rng, int m) {
    std::vector<int32_t> idx;
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(k_alloc);
        std::iota(p.begin(), p.end(), 0);
        for (int k = k_alloc - 1; k > 0; --k) std::swap(p[k], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        idx.insert(idx.end(), p.begin(), p.begin() + k_topk);
    }
    return idx;
}

bool eight_bit(weights::ExpertFormat f) {
    return f == weights::ExpertFormat::q4_k || f == weights::ExpertFormat::iq4_xs;
}

struct Bars {
    double l2;
    double max_rel;
};

bool judge(const char* what, const Stats& s, const Bars& bars) {
    const bool ok = std::isfinite(s.rel_l2) && std::isfinite(s.max_rel) &&
                    s.rel_l2 < bars.l2 && s.max_rel < bars.max_rel;
    std::printf("%s %-58s rel_l2=%.5f (bar %.4f) max_err/max|ref|=%.5f (bar %.4f)\n", ok ? "PASS" : "FAIL",
                what, s.rel_l2, bars.l2, s.max_rel, bars.max_rel);
    return ok;
}

struct ShardSet {
    int tp = 0;
    int inter_shard = 0;
    Raw w13_full;
    Raw w2_full;
    std::vector<Raw> w13_s;
    std::vector<Raw> w2_s;
    std::vector<std::vector<float>> dec13_s;
    std::vector<std::vector<float>> dec2_s;
};

ShardSet make_shards(Rng& rng, weights::ExpertFormat up_fmt, weights::ExpertFormat dn_fmt,
                     weights::GateUpLayout layout, int tp) {
    ShardSet p;
    p.tp = tp;
    p.inter_shard = k_inter_full / tp;
    p.w13_full = make_raw(rng, up_fmt, 2 * k_inter_full, k_hidden, 0.03);
    p.w2_full = make_raw(rng, dn_fmt, k_hidden, k_inter_full, 0.03);
    p.w13_s.resize(static_cast<std::size_t>(tp));
    p.w2_s.resize(static_cast<std::size_t>(tp));
    p.dec13_s.resize(static_cast<std::size_t>(tp));
    p.dec2_s.resize(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) {
        p.w13_s[s] = slice_w13(p.w13_full, layout, s, tp);
        p.w2_s[s] = slice_w2(p.w2_full, s, tp);
        p.dec13_s[s] = decode(p.w13_s[s]);
        p.dec2_s[s] = decode(p.w2_s[s]);
    }
    return p;
}

double swiglu(double g, double u) { return g / (1.0 + std::exp(-g)) * u; }

bool test_decode(const GpuContext& ctx, Rng& rng, const ShardSet& p, weights::GateUpLayout layout,
                 int m, bool split_q8 = false) {
    const int tp = p.tp;
    const int inter_s = p.inter_shard;
    const moe::Shape shape_s = make_shape(inter_s);
    const bool split = layout == weights::GateUpLayout::split;
    const DevExpert full(ctx, p.w13_full, p.w2_full, layout, split_q8);
    std::vector<DevExpert> shards;
    shards.reserve(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) shards.emplace_back(ctx, p.w13_s[s], p.w2_s[s], layout, split_q8);
    const weights::ExpertFormat uf = p.w13_full.fmt;
    const weights::ExpertFormat df = p.w2_full.fmt;
    const bool lossy = eight_bit(uf) || eight_bit(df);
    const Bars bf16_bars = tp == 4 ? Bars{0.006, 0.025} : Bars{0.004, 0.02};
    const Bars decode_bars =
        split_q8 ? (lossy ? Bars{0.02, 0.06} : Bars{0.01, 0.04})
                 : (lossy ? Bars{0.02, 0.06} : bf16_bars);
    const std::string tag = "TP=" + std::to_string(tp) + " " + fmt_name(uf) + "/" + fmt_name(df) +
                            (split_q8 ? " q8split" : "") + (split ? " split" : " interleaved") +
                            " M=" + std::to_string(m);
    const std::string inter_tag = "i=" + std::to_string(inter_s);

    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int32_t> didx(idx);
    const std::size_t pairs = static_cast<std::size_t>(m) * k_topk;

    DeviceArray<uint16_t> act_full(pairs * k_inter_full);
    moe::up(dx.get(), m, didx.get(), full.desc, act_full.get(), ctx.facts, ctx.paths,
            ctx.stream.get(), k_shape_full);
    std::vector<DeviceArray<uint16_t>> act_shards;
    act_shards.reserve(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) {
        act_shards.emplace_back(pairs * static_cast<std::size_t>(inter_s));
        moe::up(dx.get(), m, didx.get(), shards[s].desc, act_shards[s].get(), ctx.facts, ctx.paths,
                ctx.stream.get(), shape_s);
    }
    ctx.sync();
    const auto a_full = bf16_download(act_full);
    std::vector<std::vector<float>> a_s(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) a_s[s] = bf16_download(act_shards[s]);

    std::vector<float> cat(a_full.size());
    for (std::size_t pr = 0; pr < pairs; ++pr) {
        for (int s = 0; s < tp; ++s) {
            for (int i = 0; i < inter_s; ++i) {
                cat[pr * k_inter_full + static_cast<std::size_t>(s) * inter_s + i] =
                    a_s[s][pr * static_cast<std::size_t>(inter_s) + i];
            }
        }
    }
    bool ok = judge((tag + " up: shards vs inter=512").c_str(), compare(cat, a_full), decode_bars);

    std::vector<float> got_s(pairs * static_cast<std::size_t>(k_inter_full));
    std::vector<float> ref_cpu(got_s.size());
    for (int s = 0; s < tp; ++s) {
        const std::vector<float>& dec = p.dec13_s[s];
        const auto& got = a_s[s];
        for (int mi = 0; mi < m; ++mi) {
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
                const std::size_t pr = static_cast<std::size_t>(mi) * k_topk + k;
                for (int i = 0; i < inter_s; ++i) {
                    const int gr = split ? i : 2 * i;
                    const int ur = split ? inter_s + i : 2 * i + 1;
                    const float* grow =
                        &dec[(static_cast<std::size_t>(e) * 2 * inter_s + gr) * k_hidden];
                    const float* urow =
                        &dec[(static_cast<std::size_t>(e) * 2 * inter_s + ur) * k_hidden];
                    double g = 0.0, u = 0.0;
                    for (int c = 0; c < k_hidden; ++c) {
                        const double xv = x[static_cast<std::size_t>(mi) * k_hidden + c];
                        g += static_cast<double>(grow[c]) * xv;
                        u += static_cast<double>(urow[c]) * xv;
                    }
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(s) * pairs + pr) * inter_s + i;
                    ref_cpu[dst_i] = static_cast<float>(swiglu(g, u));
                    got_s[dst_i] = got[pr * static_cast<std::size_t>(inter_s) + i];
                }
            }
        }
    }
    ok &= judge((tag + " up " + inter_tag + " vs CPU FP64 oracle").c_str(), compare(got_s, ref_cpu),
                decode_bars);

    const std::vector<float> act2 = randn_bf16(rng, pairs * k_inter_full, 0.5);
    std::vector<float> wts(pairs);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 1.0));
    DeviceArray<uint16_t> dact_full(to_bf16(act2));
    DeviceArray<float> dwts(wts);
    const moe::WorkspaceBytes wbf = moe::workspace_bytes(ctx.facts, ctx.paths, 8, 256, k_shape_full);
    const moe::WorkspaceBytes wbs = moe::workspace_bytes(ctx.facts, ctx.paths, 8, 256, shape_s);
    DeviceArray<uint8_t> scratch_f(wbf.scratch_bytes), scratch_s(wbs.scratch_bytes);
    DeviceArray<uint32_t> counters_f(std::max<std::size_t>(wbf.counter_bytes / 4, 64)),
        counters_s(std::max<std::size_t>(wbs.counter_bytes / 4, 64));
    const moe::Workspace ws_f{scratch_f.get(), scratch_f.bytes(), counters_f.get(), counters_f.bytes()};
    const moe::Workspace ws_s{scratch_s.get(), scratch_s.bytes(), counters_s.get(), counters_s.bytes()};
    DeviceArray<float> out_full(static_cast<std::size_t>(m) * k_hidden);
    moe::down(dact_full.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr, out_full.get(), nullptr,
              ws_f, ctx.facts, ctx.paths, ctx.stream.get(), k_shape_full);
    std::vector<DeviceArray<float>> out_shards;
    out_shards.reserve(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) {
        out_shards.emplace_back(static_cast<std::size_t>(m) * k_hidden);
        std::vector<float> slice(pairs * static_cast<std::size_t>(inter_s));
        for (std::size_t pr = 0; pr < pairs; ++pr) {
            for (int i = 0; i < inter_s; ++i) {
                slice[pr * static_cast<std::size_t>(inter_s) + i] =
                    act2[pr * k_inter_full + static_cast<std::size_t>(s) * inter_s + i];
            }
        }
        DeviceArray<uint16_t> dact_s(to_bf16(slice));
        moe::down(dact_s.get(), m, didx.get(), dwts.get(), shards[s].desc, nullptr, nullptr,
                  out_shards[s].get(), nullptr, ws_s, ctx.facts, ctx.paths, ctx.stream.get(), shape_s);
        ctx.sync();
    }
    ctx.sync();
    const auto o_full = out_full.download();
    std::vector<std::vector<float>> o_s(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) o_s[s] = out_shards[s].download();
    std::vector<float> sum(o_full.size(), 0.0f);
    for (int s = 0; s < tp; ++s) {
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += o_s[s][i];
    }
    ok &= judge((tag + " down: sum(shards) vs inter=512").c_str(), compare(sum, o_full), decode_bars);

    if (split_q8) {
        const DevExpert raw_full(ctx, p.w13_full, p.w2_full, layout, false);
        DeviceArray<uint16_t> act_raw(pairs * k_inter_full);
        DeviceArray<float> out_raw(static_cast<std::size_t>(m) * k_hidden);
        moe::up(dx.get(), m, didx.get(), raw_full.desc, act_raw.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), k_shape_full);
        moe::down(dact_full.get(), m, didx.get(), dwts.get(), raw_full.desc, nullptr, nullptr,
                  out_raw.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                  k_shape_full);
        ctx.sync();
        ok &= judge((tag + " up: split vs unsplit q8_0").c_str(),
                    compare(a_full, bf16_download(act_raw)), decode_bars);
        ok &= judge((tag + " down: split vs unsplit q8_0").c_str(),
                    compare(o_full, out_raw.download()), decode_bars);

        if (uf == weights::ExpertFormat::q8_0 && df == weights::ExpertFormat::q8_0) {
            const bool fused_ok = moe::supports_q8_fused_up_down(full.desc, k_shape_full) &&
                                  moe::supports_q8_fused_up_down(shards[0].desc, shape_s);
            ok &= fused_ok;
            if (fused_ok) {
                DeviceArray<int8_t> dx_i8(static_cast<std::size_t>(m) * k_hidden);
                DeviceArray<float> dx_ds(static_cast<std::size_t>(m) * (k_hidden / 32) * 2);
                moe::quantize_q8(dx.get(), m, k_hidden, dx_i8.get(), dx_ds.get(), ctx.stream.get());
                const auto* x_q8_qs = reinterpret_cast<const int32_t*>(dx_i8.get());
                const float* x_q8_ds = dx_ds.get();
                const std::size_t out_n = static_cast<std::size_t>(m) * k_hidden;

                if (m == 1) {
                    std::vector<uint16_t> nan_f(pairs * k_inter_full, 0x7FC0u);
                    std::vector<uint16_t> nan_s(pairs * static_cast<std::size_t>(inter_s), 0x7FC0u);
                    DeviceArray<uint16_t> dnan_f(nan_f), dnan_s(nan_s);
                    DeviceArray<uint16_t> du_f(pairs * k_inter_full),
                        du_s0(pairs * static_cast<std::size_t>(inter_s));
                    DeviceArray<float> df_fused(out_n), df_unfused(out_n), ds0_unfused(out_n);

                    moe::up(dx.get(), m, didx.get(), full.desc, dnan_f.get(), ctx.facts, ctx.paths,
                            ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, ws_f.scratch);
                    moe::down(dnan_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                              df_fused.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                              k_shape_full, true);

                    moe::up(dx.get(), m, didx.get(), full.desc, du_f.get(), ctx.facts, ctx.paths,
                            ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, nullptr);
                    moe::down(du_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                              df_unfused.get(), nullptr, ws_f, ctx.facts, ctx.paths,
                              ctx.stream.get(), k_shape_full, false);

                    moe::up(dx.get(), m, didx.get(), shards[0].desc, du_s0.get(), ctx.facts,
                            ctx.paths, ctx.stream.get(), shape_s, x_q8_qs, x_q8_ds, nullptr);
                    moe::down(du_s0.get(), m, didx.get(), dwts.get(), shards[0].desc, nullptr,
                              nullptr, ds0_unfused.get(), nullptr, ws_s, ctx.facts, ctx.paths,
                              ctx.stream.get(), shape_s, false);

                    std::vector<DeviceArray<float>> ds_fused;
                    ds_fused.reserve(static_cast<std::size_t>(tp));
                    for (int s = 0; s < tp; ++s) {
                        ds_fused.emplace_back(out_n);
                        moe::up(dx.get(), m, didx.get(), shards[s].desc, dnan_s.get(), ctx.facts,
                                ctx.paths, ctx.stream.get(), shape_s, x_q8_qs, x_q8_ds,
                                ws_s.scratch);
                        moe::down(dnan_s.get(), m, didx.get(), dwts.get(), shards[s].desc, nullptr,
                                  nullptr, ds_fused[s].get(), nullptr, ws_s, ctx.facts, ctx.paths,
                                  ctx.stream.get(), shape_s, true);
                    }
                    ctx.sync();

                    const auto ff = df_fused.download();
                    const auto fu = df_unfused.download();
                    const auto s0u = ds0_unfused.download();
                    std::vector<float> s0f;
                    std::vector<float> fsum(ff.size(), 0.0f);
                    for (int s = 0; s < tp; ++s) {
                        const auto sf = ds_fused[s].download();
                        if (s == 0) s0f = sf;
                        for (std::size_t i = 0; i < fsum.size(); ++i) fsum[i] += sf[i];
                    }
                    const Bars fused_bars{1e-4, 5e-4};
                    ok &= judge((tag + " fused Q8 i=512 vs unfused").c_str(), compare(ff, fu),
                                fused_bars);
                    ok &= judge((tag + " fused Q8 " + inter_tag + " vs unfused").c_str(),
                                compare(s0f, s0u), fused_bars);
                    ok &= judge((tag + " fused Q8 sum(shards) vs i=512").c_str(),
                                compare(fsum, ff), decode_bars);
                } else {
                    DeviceArray<uint16_t> du_f(pairs * k_inter_full),
                        du_s(pairs * static_cast<std::size_t>(inter_s));
                    DeviceArray<float> df_preq(out_n);
                    moe::up(dx.get(), m, didx.get(), full.desc, du_f.get(), ctx.facts, ctx.paths,
                            ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, nullptr);
                    moe::down(du_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                              df_preq.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                              k_shape_full, false);

                    std::vector<DeviceArray<float>> ds_preq;
                    ds_preq.reserve(static_cast<std::size_t>(tp));
                    for (int s = 0; s < tp; ++s) {
                        ds_preq.emplace_back(out_n);
                        moe::up(dx.get(), m, didx.get(), shards[s].desc, du_s.get(), ctx.facts,
                                ctx.paths, ctx.stream.get(), shape_s, x_q8_qs, x_q8_ds, nullptr);
                        moe::down(du_s.get(), m, didx.get(), dwts.get(), shards[s].desc, nullptr,
                                  nullptr, ds_preq[s].get(), nullptr, ws_s, ctx.facts, ctx.paths,
                                  ctx.stream.get(), shape_s, false);
                    }
                    ctx.sync();

                    const auto fp = df_preq.download();
                    std::vector<float> psum(fp.size(), 0.0f);
                    for (int s = 0; s < tp; ++s) {
                        const auto sp = ds_preq[s].download();
                        for (std::size_t i = 0; i < psum.size(); ++i) psum[i] += sp[i];
                    }
                    ok &= judge((tag + " preq Q8 sum(shards) vs i=512").c_str(), compare(psum, fp),
                                decode_bars);
                }
            }
        }
    }

    std::vector<float> ref_down(o_s[0].size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_hidden; ++c) {
            double acc = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const std::size_t pr = static_cast<std::size_t>(mi) * k_topk + k;
                const int e = idx[pr];
                const float* row =
                    &p.dec2_s[0][(static_cast<std::size_t>(e) * k_hidden + c) * inter_s];
                double y = 0.0;
                for (int i = 0; i < inter_s; ++i) {
                    y += static_cast<double>(row[i]) * act2[pr * k_inter_full + i];
                }
                acc += static_cast<double>(wts[pr]) * y;
            }
            ref_down[static_cast<std::size_t>(mi) * k_hidden + c] = static_cast<float>(acc);
        }
    }
    ok &= judge((tag + " down " + inter_tag + " (shard 0) vs CPU FP64 oracle").c_str(),
                compare(o_s[0], ref_down), decode_bars);
    return ok;
}

struct PrefillRun {
    std::vector<float> out;
    std::vector<int32_t> idx;
};

PrefillRun run_prefill(const GpuContext& ctx, const DevExpert& ex, const moe::Shape& shape,
                       const std::vector<float>& logits, const std::vector<float>& bias,
                       const std::vector<float>& x, int tokens, bool q8_path) {
    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_experts);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * shape.inter),
        d_down(static_cast<std::size_t>(tokens) * k_topk * shape.hidden),
        d_out(static_cast<std::size_t>(tokens) * shape.hidden);
    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens, shape);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / 4, 64));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, shape);
    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(), ctx.stream.get(), shape);
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    if (q8_path) {
        DeviceArray<int8_t> x_i8(static_cast<std::size_t>(tokens) * shape.hidden),
            a_i8(static_cast<std::size_t>(tokens) * k_topk * shape.inter);
        DeviceArray<float> x_ds(static_cast<std::size_t>(tokens) * (shape.hidden / 32) * 2),
            a_ds(static_cast<std::size_t>(tokens) * k_topk * (shape.inter / 32) * 2);
        moe::quantize_q8(d_x.get(), tokens, shape.hidden, x_i8.get(), x_ds.get(), ctx.stream.get());
        moe::wgemm_gate_up_q8(ex.desc, x_i8.get(), x_ds.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
        moe::quantize_q8(d_act.get(), tokens * k_topk, shape.inter, a_i8.get(), a_ds.get(), ctx.stream.get());
        moe::wgemm_down_q8(ex.desc, a_i8.get(), a_ds.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    } else {
        moe::wgemm_gate_up(ex.desc, d_x.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
        moe::wgemm_down(ex.desc, d_act.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    }
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get(), shape);
    ctx.sync();
    return {bf16_download(d_out), d_idx.download()};
}

std::vector<int32_t> cpu_topk(const std::vector<float>& logits, const std::vector<float>& bias, int tokens) {
    std::vector<int32_t> out;
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_experts);
        std::iota(order.begin(), order.end(), 0);
        auto score = [&](int e) {
            return 1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * k_experts + e]))) + bias[e];
        };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score(a) > score(b); });
        std::vector<int> top(order.begin(), order.begin() + k_topk);
        std::sort(top.begin(), top.end());
        out.insert(out.end(), top.begin(), top.end());
    }
    return out;
}

std::vector<int32_t> sorted_rows(std::vector<int32_t> idx) {
    for (std::size_t t = 0; t < idx.size() / k_topk; ++t) std::sort(idx.begin() + t * k_topk, idx.begin() + (t + 1) * k_topk);
    return idx;
}

bool test_prefill(const GpuContext& ctx, Rng& rng, const ShardSet& p, weights::GateUpLayout layout,
                  int tokens, bool q8_path, bool split_q8 = false) {
    const int tp = p.tp;
    const moe::Shape shape_s = make_shape(p.inter_shard);
    const bool split = layout == weights::GateUpLayout::split;
    const DevExpert full(ctx, p.w13_full, p.w2_full, layout, split_q8);
    std::vector<DevExpert> shards;
    shards.reserve(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) shards.emplace_back(ctx, p.w13_s[s], p.w2_s[s], layout, split_q8);
    const bool lossy = eight_bit(p.w13_full.fmt) || eight_bit(p.w2_full.fmt);
    const std::string tag = "TP=" + std::to_string(tp) + " " + fmt_name(p.w13_full.fmt) + "/" +
                            fmt_name(p.w2_full.fmt) + (split_q8 ? " q8split" : "") +
                            (split ? " split" : " interleaved") + " T=" + std::to_string(tokens) +
                            (q8_path ? " q8-act" : " bf16-act");

    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_experts);
    std::vector<float> bias(k_experts, -1e30f);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_alloc; ++e) bias[e] = static_cast<float>(rng.uniform(-0.1, 0.1));
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hidden, 1.0);

    const PrefillRun rf = run_prefill(ctx, full, k_shape_full, logits, bias, x, tokens, q8_path);
    std::vector<PrefillRun> rs;
    rs.reserve(static_cast<std::size_t>(tp));
    for (int s = 0; s < tp; ++s) {
        rs.push_back(run_prefill(ctx, shards[s], shape_s, logits, bias, x, tokens, q8_path));
    }

    std::vector<float> sum(rf.out.size(), 0.0f);
    for (int s = 0; s < tp; ++s) {
        for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += rs[s].out[i];
    }
    const Bars bf16_bars = tp == 4 ? Bars{0.015, 0.03} : Bars{0.01, 0.02};
    const Bars prefill_bars =
        lossy ? Bars{0.03, 0.08} : (q8_path ? Bars{0.01, 0.04} : bf16_bars);
    bool ok = judge((tag + " prefill: sum(shards) vs inter=512").c_str(), compare(sum, rf.out),
                    prefill_bars);
    if (split_q8) {
        const DevExpert raw_full(ctx, p.w13_full, p.w2_full, layout, false);
        const PrefillRun rr = run_prefill(ctx, raw_full, k_shape_full, logits, bias, x, tokens, q8_path);
        ok &= judge((tag + " prefill: split vs unsplit").c_str(), compare(rf.out, rr.out),
                    Bars{1e-5, 1e-4});
        if (q8_path) {
            const PrefillRun rb =
                run_prefill(ctx, raw_full, k_shape_full, logits, bias, x, tokens, false);
            ok &= judge((tag + " prefill: split q8 vs unsplit bf16 (2-stage)").c_str(),
                        compare(rf.out, rb.out), lossy ? Bars{0.03, 0.08} : Bars{0.015, 0.04});
        }
    }
    const std::vector<int32_t> want = cpu_topk(logits, bias, tokens);
    bool same = sorted_rows(rf.idx) == want;
    for (int s = 0; s < tp; ++s) same &= (sorted_rows(rs[s].idx) == want);
    std::printf("%s %-58s top-8 identical across full/shards and CPU: %d tokens\n",
                same ? "PASS" : "FAIL", (tag + " routing").c_str(), tokens);
    return ok && same;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_tp", [] {
        const GpuContext ctx;
        Rng rng(0x7a11c0deULL);
        struct Combo {
            weights::ExpertFormat up;
            weights::ExpertFormat dn;
            bool split_q8;
        };
        const Combo combos[] = {
            {weights::ExpertFormat::bf16, weights::ExpertFormat::bf16, false},
            {weights::ExpertFormat::q8_0, weights::ExpertFormat::q8_0, false},
            {weights::ExpertFormat::q8_0, weights::ExpertFormat::q8_0, true},
            {weights::ExpertFormat::iq4_xs, weights::ExpertFormat::q4_k, false},
            {weights::ExpertFormat::q4_k, weights::ExpertFormat::q8_0, false},
            {weights::ExpertFormat::q4_k, weights::ExpertFormat::q8_0, true},
        };
        bool ok = true;
        for (const int tp : {2, 4}) {
            const int inter_s = k_inter_full / tp;
            const moe::Shape shape_s = make_shape(inter_s);
            for (const Combo& c : combos) {
                if (tp == 4 && eight_bit(c.dn)) continue;
                for (const auto layout :
                     {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                    const ShardSet p = make_shards(rng, c.up, c.dn, layout, tp);
                    for (const int m : {1, 2, 4, 8}) {
                        ok &= test_decode(ctx, rng, p, layout, m, c.split_q8);
                    }
                    for (const int t : {16, 64, 130, 700}) {
                        ok &= test_prefill(ctx, rng, p, layout, t, false, c.split_q8);
                        if (moe::wgemm_q8_supported(c.up, layout, true, ctx.facts, shape_s) &&
                            moe::wgemm_q8_supported(c.dn, weights::GateUpLayout::interleaved, false,
                                                    ctx.facts, shape_s)) {
                            ok &= test_prefill(ctx, rng, p, layout, t, true, c.split_q8);
                        }
                    }
                }
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
