#include "l0_common.h"

#include "kernels/head/head.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace head = seppia::kernels::head;

namespace {

constexpr int k_vocab = seppia::models::inkling2::k_vocab_unpadded;
constexpr int k_vocab_stride = seppia::models::inkling2::k_vocab_padded;

head::Workspace alloc_ws(int max_m, DeviceArray<uint8_t>& scratch, DeviceArray<uint32_t>& counters) {
    const head::WorkspaceBytes wb = head::workspace_bytes(max_m);
    scratch = DeviceArray<uint8_t>(wb.scratch_bytes);
    counters = DeviceArray<uint32_t>(wb.counter_bytes / sizeof(uint32_t));
    return head::Workspace{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
}

float apply_softcap(float x, float softcap) noexcept {
    return softcap > 0.0f ? (std::tanh(x / softcap) * softcap) : x;
}

std::vector<double> probs_oracle(const std::vector<float>& logits, int n,
                                 const head::SamplingParams& p) {
    const float inv_t = 1.0f / p.temperature;
    std::vector<float> z(n);
    for (int i = 0; i < n; ++i) z[i] = apply_softcap(logits[i], p.softcap) * inv_t;

    float kth = -INFINITY;
    if (p.top_k > 0 && p.top_k < n) {
        std::vector<float> s(z);
        std::nth_element(s.begin(), s.begin() + (p.top_k - 1), s.end(), std::greater<float>());
        kth = s[p.top_k - 1];
    }
    double mx = -INFINITY;
    for (float v : z) mx = std::max(mx, static_cast<double>(v));
    const double z_mp = (p.min_p > 0.0f) ? (mx + std::log(static_cast<double>(p.min_p))) : -INFINITY;
    const double eff_kth = std::max(static_cast<double>(kth), z_mp);
    std::vector<double> pr(n, 0.0);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (static_cast<double>(z[i]) >= eff_kth) {
            pr[i] = std::exp(static_cast<double>(z[i]) - mx);
            sum += pr[i];
        }
    }
    for (double& v : pr) v /= sum;
    if (p.top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[a] > z[b]; });
        double cum = 0.0;
        float last = NAN;
        for (int i : order) {
            if (cum > p.top_p && z[i] != last) {
                pr[i] = 0.0;
                continue;
            }
            cum += pr[i];
            last = z[i];
        }
        double kept = 0.0;
        for (double v : pr) kept += v;
        for (double& v : pr) v /= kept;
    }
    return pr;
}

bool test_argmax(const GpuContext& ctx, Rng& rng) {
    const int rows = 9;
    std::vector<float> l(static_cast<std::size_t>(rows) * k_vocab_stride, -100.0f);
    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) l[static_cast<std::size_t>(r) * k_vocab_stride + v] = static_cast<float>(rng.normal() * 2.0);
    }
    l[777] = 50.0f;
    l[123] = 50.0f;
    l[static_cast<std::size_t>(1) * k_vocab_stride + (k_vocab - 1)] = 60.0f;
    l[static_cast<std::size_t>(4) * k_vocab_stride + 999] = 40.0f;
    l[static_cast<std::size_t>(4) * k_vocab_stride + 77] = 40.0f;

    DeviceArray<float> dl(l);
    DeviceArray<int32_t> out9(rows), out8(8);
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);

    head::argmax(dl.get(), rows, k_vocab, k_vocab_stride, out9.get(), ws, ctx.stream.get());
    head::argmax(dl.get(), 8, k_vocab, k_vocab_stride, out8.get(), ws, ctx.stream.get());
    ctx.sync();

    const auto g9 = out9.download();
    const auto g8 = out8.download();
    bool ok = (g9[0] == 123 && g9[1] == k_vocab - 1 && g9[4] == 77);
    for (int r = 0; r < 8; ++r) ok &= (g8[r] == g9[r]);
    std::printf("%s argmax (float4 padded stride, fast vs single-CTA)\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_probs_and_softcap(const GpuContext& ctx, Rng& rng) {
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    bool ok = true;

    const head::SamplingParams cases[] = {
        {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f},
        {.temperature = 0.8f, .top_k = 50, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.0f},
        {.temperature = 1.0f, .top_k = 0, .top_p = 0.9f, .softcap = 30.0f, .min_p = 0.0f},
        {.temperature = 0.7f, .top_k = 40, .top_p = 0.85f, .softcap = 30.0f, .min_p = 0.0f},
        {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f, .min_p = 0.05f},
        {.temperature = 0.8f, .top_k = 50, .top_p = 0.9f, .softcap = 0.0f, .min_p = 0.10f},
        {.temperature = 0.7f, .top_k = 0, .top_p = 1.0f, .softcap = 0.0f, .min_p = 1.0f},
    };
    for (const auto& p : cases) {
        std::vector<float> l = randn(rng, k_vocab, 4.0);
        for (int i = 0; i < 40; ++i) l[rng.next() % k_vocab] = static_cast<float>(12.0 + rng.normal() * 5.0);
        DeviceArray<float> dl(l), dp(k_vocab);
        head::sampling_probs(dl.get(), 1, k_vocab, k_vocab, p, dp.get(), ws, ctx.stream.get());
        ctx.sync();
        const auto got = dp.download();
        const auto ref = probs_oracle(l, k_vocab, p);
        double max_err = 0.0, sum = 0.0;
        std::size_t support_diff = 0;
        for (int i = 0; i < k_vocab; ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            sum += got[i];
            support_diff += ((got[i] > 0.0f) != (ref[i] > 0.0));
        }
        const bool pass = (max_err < 1e-5 && std::fabs(sum - 1.0) < 1e-4 && support_diff == 0);
        std::printf("%s sampling_probs T=%.2f k=%d p=%.2f cap=%.1f mp=%.2f: max_err=%.2e sum=%.6f supp=%zu\n",
                    pass ? "PASS" : "FAIL", p.temperature, p.top_k, p.top_p, p.softcap, p.min_p,
                    max_err, sum, support_diff);
        ok &= pass;
    }
    {
        const int rows = 9;
        const head::SamplingParams p{0.8f, 40, 0.9f, 0.0f, 0.05f};
        std::vector<float> l = randn(rng, static_cast<std::size_t>(rows) * k_vocab, 4.0);
        DeviceArray<float> dl(l), dp(static_cast<std::size_t>(rows) * k_vocab);
        head::sampling_probs(dl.get(), rows, k_vocab, k_vocab, p, dp.get(), ws, ctx.stream.get());
        ctx.sync();
        const auto got = dp.download();
        double max_err = 0.0;
        std::size_t supp_diff = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> row(l.begin() + static_cast<std::ptrdiff_t>(r) * k_vocab,
                                   l.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_vocab);
            const auto ref = probs_oracle(row, k_vocab, p);
            for (int i = 0; i < k_vocab; ++i) {
                const float g = got[static_cast<std::size_t>(r) * k_vocab + i];
                max_err = std::max(max_err, std::fabs(g - ref[i]));
                supp_diff += ((g > 0.0f) != (ref[i] > 0.0));
            }
        }
        const bool pass = (max_err < 1e-5 && supp_diff == 0);
        std::printf("%s sampling_probs single-CTA rows=%d mp=%.2f: max_err=%.2e supp=%zu\n",
                    pass ? "PASS" : "FAIL", rows, p.min_p, max_err, supp_diff);
        ok &= pass;
    }
    return ok;
}

bool test_sample_seed_and_uniform(const GpuContext& ctx, Rng& rng) {
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);

    std::vector<float> l = randn(rng, static_cast<std::size_t>(2) * k_vocab_stride, 2.0);
    DeviceArray<float> dl(l);
    DeviceArray<int32_t> a(2), b(2), c(2), d(2), e(2);
    head::SamplerRng r1{7, 0}, r2{7, 0}, r3{7, 0};

    head::argmax(dl.get(), 2, k_vocab, k_vocab_stride, a.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.0f, 0, 1.0f, 30.0f, 0.0f}, r1, b.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {1.0f, 1, 1.0f, 30.0f, 0.0f}, r1, c.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f, 0.0f}, r2, d.get(), ws, ctx.stream.get());
    head::sample(dl.get(), 2, k_vocab, k_vocab_stride, {0.8f, 40, 0.9f, 30.0f, 0.0f}, r3, e.get(), ws, ctx.stream.get());

    const int n_u = 50000;
    DeviceArray<float> du(n_u);
    head::SamplerRng ru{99, 5};
    head::uniform(n_u, ru, du.get(), ctx.stream.get());
    ctx.sync();

    const auto u = du.download();
    double mean = 0.0;
    bool in_range = true;
    for (float v : u) {
        mean += v / n_u;
        in_range &= (v >= 0.0f && v < 1.0f);
    }
    const bool ok = (a.download() == b.download() && a.download() == c.download() &&
                     d.download() == e.download() && r1.counter == 0 && r2.counter == 1 &&
                     ru.counter == 6 && in_range && std::fabs(mean - 0.5) < 0.006);
    std::printf("%s sample greedy/top-1/seed determinism & uniform (mean=%.4f)\n", ok ? "PASS" : "FAIL", mean);
    return ok;
}

bool test_verify_accept(const GpuContext& ctx, Rng& rng) {
    constexpr int k_v = 16;
    constexpr int k_m = 4;
    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    DeviceArray<float> probs_dev(head::verify_probs_bytes(8, k_v) / sizeof(float));
    DeviceArray<float> resid_dev(head::verify_resid_bytes(k_v) / sizeof(float));
    head::VerifyScratch vsc{probs_dev.get(), resid_dev.get(), nullptr, nullptr};

    bool ok = true;

    {
        std::vector<float> tgt(k_m * k_v, -10.0f);
        tgt[0 * k_v + 3] = 5.0f;
        tgt[1 * k_v + 7] = 5.0f;
        tgt[2 * k_v + 2] = 5.0f;
        tgt[3 * k_v + 9] = 5.0f;
        const std::vector<int32_t> drafts = {3, 7, 11};
        DeviceArray<float> dtgt(tgt), dlogits(std::vector<float>(3 * k_v, -10.0f));
        DeviceArray<int32_t> ddrafts(drafts), dcnt(std::vector<int32_t>{3});
        DeviceArray<head::AcceptResult> dout(1);
        head::SamplerRng sr{1, 0};

        for (draft::Mode mode : {draft::Mode::distribution, draft::Mode::greedy_only}) {
            draft::Proposal prop{};
            prop.mode = mode;
            prop.tokens_dev = ddrafts.get();
            prop.logits_dev = (mode == draft::Mode::distribution) ? dlogits.get() : nullptr;
            prop.count_dev = dcnt.get();
            prop.logits_stride_elems = k_v;
            prop.max_tokens = 3;
            head::verify_accept(dtgt.get(), k_m, k_v, k_v, prop, {0.0f, 0, 1.0f, 0.0f, 0.0f}, sr, vsc,
                                dout.get(), ws, ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            ok &= (res.accepted == 2 && res.next == 2);
        }
    }

    {
        const int trials = 12000;
        std::vector<double> target_p0(k_v), target_p1(k_v);
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < k_v; ++i) {
            target_p0[i] = (i == 5) ? 0.05 : (0.1 + 0.05 * (i % 4));
            target_p1[i] = 0.1 + 0.03 * i;
            s0 += target_p0[i];
            s1 += target_p1[i];
        }
        for (int i = 0; i < k_v; ++i) {
            target_p0[i] /= s0;
            target_p1[i] /= s1;
        }
        std::vector<float> tgt(2 * k_v);
        for (int i = 0; i < k_v; ++i) {
            tgt[i] = static_cast<float>(std::log(target_p0[i]));
            tgt[k_v + i] = static_cast<float>(std::log(target_p1[i]));
        }
        const int32_t d0 = 4;
        DeviceArray<float> dtgt(tgt);
        DeviceArray<int32_t> ddrafts(std::vector<int32_t>{d0});
        DeviceArray<head::AcceptResult> dout(trials);
        draft::Proposal prop{};
        prop.mode = draft::Mode::greedy_only;
        prop.tokens_dev = ddrafts.get();
        prop.logits_dev = nullptr;
        prop.max_tokens = 1;

        head::SamplerRng sr{4242, 0};
        for (int t = 0; t < trials; ++t) {
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {1.0f, 0, 1.0f, 0.0f, 0.0f}, sr, vsc,
                                dout.get() + t, ws, ctx.stream.get());
        }
        ctx.sync();
        const auto res = dout.download();
        std::vector<long> counts0(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            if (res[t].accepted == 1) {
                ++counts0[d0];
                ++acc_cnt;
            } else {
                SEPPIA_TEST_CHECK(res[t].next != d0);
                ++counts0[res[t].next];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(target_p0[d0] * (1.0 - target_p0[d0]) / trials);
        ok &= (std::fabs(acc_rate - target_p0[d0]) <= 5.0 * acc_sd + 1e-9);
        double max_z = 0.0;
        for (int i = 0; i < k_v; ++i) {
            const double freq = static_cast<double>(counts0[i]) / trials;
            const double sd = std::sqrt(target_p0[i] * (1.0 - target_p0[i]) / trials + 1e-12);
            max_z = std::max(max_z, std::fabs(freq - target_p0[i]) / sd);
        }
        std::printf("%s verify_accept greedy_only point-mass T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    (ok && max_z < 5.0) ? "PASS" : "FAIL", acc_rate, target_p0[d0], max_z);
        ok &= (max_z < 5.0);
    }

    {
        const int trials = 8000;
        std::vector<float> tgt(2 * k_v), dlog(k_v);
        for (int i = 0; i < k_v; ++i) {
            tgt[i] = static_cast<float>(rng.normal() * 1.2);
            tgt[k_v + i] = static_cast<float>(rng.normal() * 1.2);
            dlog[i] = static_cast<float>(rng.normal() * 1.2);
        }
        const auto p0 = probs_oracle(std::vector<float>(tgt.begin(), tgt.begin() + k_v), k_v, {0.9f, 0, 1.0f, 0.0f, 0.0f});
        const auto q0 = probs_oracle(dlog, k_v, {0.9f, 0, 1.0f, 0.0f, 0.0f});
        double expect_acc = 0.0;
        for (int i = 0; i < k_v; ++i) expect_acc += std::min(p0[i], q0[i]);

        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::AcceptResult> dout(trials);
        draft::Proposal prop{};
        prop.mode = draft::Mode::distribution;
        prop.tokens_dev = ddraft.get();
        prop.logits_dev = ddlog.get();
        prop.logits_stride_elems = k_v;
        prop.max_tokens = 1;

        head::SamplerRng sr{777, 0};
        std::vector<long> counts(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            double u = rng.uniform();
            int32_t tok = 0;
            for (int i = 0; i < k_v; ++i) {
                if (u < q0[i]) { tok = i; break; }
                u -= q0[i];
            }
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {0.9f, 0, 1.0f, 0.0f, 0.0f}, sr, vsc,
                                dout.get() + t, ws, ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[t];
            if (res.accepted == 1) {
                ++acc_cnt;
                ++counts[tok];
            } else {
                ++counts[res.next];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials);
        double max_z = 0.0;
        for (int i = 0; i < k_v; ++i) {
            const double freq = static_cast<double>(counts[i]) / trials;
            const double sd = std::sqrt(p0[i] * (1.0 - p0[i]) / trials + 1e-12);
            max_z = std::max(max_z, std::fabs(freq - p0[i]) / sd);
        }
        const bool pass = (std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 && max_z < 5.0);
        std::printf("%s verify_accept distribution T>0: acc=%.4f (want %.4f) max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", acc_rate, expect_acc, max_z);
        ok &= pass;
    }

    {
        const int trials = 8000;
        std::vector<float> tgt(2 * k_v), dlog(k_v);
        for (int i = 0; i < k_v; ++i) {
            tgt[i] = static_cast<float>(rng.normal() * 1.5);
            tgt[k_v + i] = static_cast<float>(rng.normal() * 1.5);
            dlog[i] = static_cast<float>(rng.normal() * 1.2);
        }
        const head::SamplingParams tgt_p{0.9f, 4, 0.85f, 30.0f, 0.05f};
        const head::SamplingParams draft_p{0.9f, 0, 1.0f, 0.0f, 0.0f};
        const auto p0 = probs_oracle(std::vector<float>(tgt.begin(), tgt.begin() + k_v), k_v, tgt_p);
        const auto q0 = probs_oracle(dlog, k_v, draft_p);
        double expect_acc = 0.0;
        for (int i = 0; i < k_v; ++i) expect_acc += std::min(p0[i], q0[i]);

        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        DeviceArray<int32_t> ddraft(1);
        DeviceArray<head::AcceptResult> dout(1);
        draft::Proposal prop{};
        prop.mode = draft::Mode::distribution;
        prop.tokens_dev = ddraft.get();
        prop.logits_dev = ddlog.get();
        prop.logits_stride_elems = k_v;
        prop.max_tokens = 1;

        head::SamplerRng sr{888, 0};
        std::vector<long> counts(k_v, 0);
        int acc_cnt = 0;
        for (int t = 0; t < trials; ++t) {
            double u = rng.uniform();
            int32_t tok = 0;
            for (int i = 0; i < k_v; ++i) {
                if (u < q0[i]) { tok = i; break; }
                u -= q0[i];
            }
            ddraft.upload(std::vector<int32_t>{tok});
            head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, tgt_p, sr, vsc,
                                dout.get(), ws, ctx.stream.get());
            ctx.sync();
            const auto res = dout.download()[0];
            if (res.accepted == 1) {
                ++acc_cnt;
                ++counts[tok];
            } else {
                ++counts[res.next];
            }
        }
        const double acc_rate = static_cast<double>(acc_cnt) / trials;
        const double acc_sd = std::sqrt(expect_acc * (1.0 - expect_acc) / trials + 1e-12);
        double max_z = 0.0;
        for (int i = 0; i < k_v; ++i) {
            const double freq = static_cast<double>(counts[i]) / trials;
            const double sd = std::sqrt(p0[i] * (1.0 - p0[i]) / trials + 1e-12);
            max_z = std::max(max_z, std::fabs(freq - p0[i]) / sd);
        }
        const bool pass = (std::fabs(acc_rate - expect_acc) <= 5.0 * acc_sd + 1e-9 && max_z < 5.0);
        std::printf("%s verify_accept distribution truncated-target/untruncated-draft: acc=%.4f (want %.4f) max_z=%.2f\n",
                    pass ? "PASS" : "FAIL", acc_rate, expect_acc, max_z);
        ok &= pass;
    }

    {
        std::vector<float> tgt(2 * k_v, -5.0f), dlog(k_v, 0.0f);
        tgt[3] = 5.0f;
        tgt[k_v + 4] = 5.0f;
        DeviceArray<float> dtgt(tgt), ddlog(dlog);
        DeviceArray<head::AcceptResult> dout(1);
        head::SamplerRng sr{123, 0};
        for (int32_t bad_tok : {-1, k_v + 7}) {
            DeviceArray<int32_t> ddraft(std::vector<int32_t>{bad_tok});
            for (draft::Mode mode : {draft::Mode::distribution, draft::Mode::greedy_only}) {
                draft::Proposal prop{};
                prop.mode = mode;
                prop.tokens_dev = ddraft.get();
                prop.logits_dev = (mode == draft::Mode::distribution) ? ddlog.get() : nullptr;
                prop.logits_stride_elems = k_v;
                prop.max_tokens = 1;
                head::verify_accept(dtgt.get(), 2, k_v, k_v, prop, {1.0f, 0, 1.0f, 0.0f, 0.0f}, sr,
                                    vsc, dout.get(), ws, ctx.stream.get());
                ctx.sync();
                const auto res = dout.download()[0];
                ok &= (res.accepted == 0 && res.next >= 0 && res.next < k_v);
            }
        }
        std::printf("%s verify_accept OOB draft bounds guard\n", ok ? "PASS" : "FAIL");
    }

    return ok;
}

bool test_radix_nonfinite_safety(const GpuContext& ctx, Rng& rng) {
    constexpr int k_v = 1024;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    bool ok = true;

    const head::SamplingParams cases[] = {
        {1.0f, 0, 1.0f, 0.0f, 0.0f},
        {0.8f, 32, 0.9f, 0.0f, 0.05f},
        {0.9f, 16, 0.85f, 30.0f, 0.05f},
    };

    for (const int rows : {4, 9}) {
        std::vector<float> logits(static_cast<std::size_t>(rows) * k_v);
        for (int r = 0; r < rows; ++r) {
            float* row = logits.data() + static_cast<std::size_t>(r) * k_v;
            if (r % 4 == 0) {
                for (int i = 0; i < k_v; ++i) row[i] = static_cast<float>(rng.normal() * 2.0);
                row[0] = qnan;
                row[1] = qnan;
                row[513] = qnan;
                row[7] = 10.0f;
            } else if (r % 4 == 1) {
                std::fill(row, row + k_v, ninf);
            } else if (r % 4 == 2) {
                std::fill(row, row + k_v, qnan);
            } else {
                for (int i = 0; i < k_v; ++i) row[i] = static_cast<float>(rng.normal());
                row[5] = pinf;
                row[19] = pinf;
            }
        }
        DeviceArray<float> dl(logits);
        DeviceArray<float> dp(static_cast<std::size_t>(rows) * k_v);
        DeviceArray<int32_t> dout(rows);
        head::SamplerRng sr{2026, 0};

        for (const auto& p : cases) {
            head::sampling_probs(dl.get(), rows, k_v, k_v, p, dp.get(), ws, ctx.stream.get());
            head::sample(dl.get(), rows, k_v, k_v, p, sr, dout.get(), ws, ctx.stream.get());
            ctx.sync();

            const auto probs = dp.download();
            const auto toks = dout.download();
            for (int r = 0; r < rows; ++r) {
                ok &= (toks[r] >= 0 && toks[r] < k_v);
                const float* pr = probs.data() + static_cast<std::size_t>(r) * k_v;
                double sum = 0.0;
                for (int i = 0; i < k_v; ++i) {
                    ok &= (std::isfinite(pr[i]) && pr[i] >= 0.0f);
                    sum += pr[i];
                }
                if (r % 4 == 0) {
                    ok &= (pr[0] == 0.0f && pr[1] == 0.0f && pr[513] == 0.0f);
                    ok &= (std::fabs(sum - 1.0) < 1e-3);
                    ok &= (toks[r] != 0 && toks[r] != 1 && toks[r] != 513);
                } else if (r % 4 == 3 && p.softcap == 0.0f) {
                    ok &= (std::fabs(pr[5] - 0.5) < 1e-4 && std::fabs(pr[19] - 0.5) < 1e-4);
                    ok &= (toks[r] == 5 || toks[r] == 19);
                }
            }
        }
    }
    std::printf("%s radix non-finite (NaN / +Inf / all -Inf) safety\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_penalties(const GpuContext& ctx, Rng& rng) {
    constexpr int k_rows = 4;
    std::vector<float> logits(static_cast<std::size_t>(k_rows) * k_vocab_stride);
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) {
            logits[static_cast<std::size_t>(r) * k_vocab_stride + v] = static_cast<float>(rng.normal() * 3.0);
        }
    }
    const std::vector<int32_t> prompt_toks = {5, 17, 42, 5, -1, k_vocab + 10};
    const std::vector<int32_t> gen_toks = {17, 99, 99};
    const std::vector<int32_t> draft_toks = {99, 100, 99};
    const head::PenaltyParams pen{1.25f, 0.35f, 1.5f};

    std::vector<float> ref = logits;
    std::vector<bool> in_prompt(k_vocab, false);
    std::vector<int> base_cnt(k_vocab, 0);
    for (int32_t t : prompt_toks) {
        if (t >= 0 && t < k_vocab) in_prompt[static_cast<std::size_t>(t)] = true;
    }
    for (int32_t t : gen_toks) {
        if (t >= 0 && t < k_vocab) ++base_cnt[static_cast<std::size_t>(t)];
    }
    for (int v = 0; v < k_vocab; ++v) {
        int cnt = base_cnt[static_cast<std::size_t>(v)];
        for (int r = 0; r < k_rows; ++r) {
            if (r > 0 && draft_toks[static_cast<std::size_t>(r - 1)] == v) ++cnt;
            if (!in_prompt[static_cast<std::size_t>(v)] && cnt == 0) continue;
            float& x = ref[static_cast<std::size_t>(r) * k_vocab_stride + v];
            x = (x > 0.0f) ? (x / pen.repetition) : (x * pen.repetition);
            if (cnt > 0) x -= pen.presence + pen.frequency * static_cast<float>(cnt);
        }
    }

    DeviceArray<uint32_t> dstate(std::vector<uint32_t>(k_vocab, 0u));
    DeviceArray<int32_t> dprompt(prompt_toks), dgen(gen_toks), ddraft(draft_toks);
    DeviceArray<float> dlogits(logits);
    head::mark_prompt_tokens(dstate.get(), k_vocab, dprompt.get(), static_cast<int>(prompt_toks.size()),
                             ctx.stream.get());
    head::add_generated_tokens(dstate.get(), k_vocab, dgen.get(), static_cast<int>(gen_toks.size()),
                               ctx.stream.get());
    head::apply_penalties(dlogits.get(), k_rows, k_vocab, k_vocab_stride, dstate.get(), ddraft.get(),
                          pen, ctx.stream.get());
    ctx.sync();

    const auto got = dlogits.download();
    double max_err = 0.0;
    for (int r = 0; r < k_rows; ++r) {
        for (int v = 0; v < k_vocab; ++v) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_vocab_stride + v;
            max_err = std::max(max_err, std::fabs(static_cast<double>(got[idx]) - static_cast<double>(ref[idx])));
        }
    }
    bool ok = (max_err < 1e-5);
    std::printf("%s apply_penalties (prompt+gen+multi-row spec draft): max_err=%.2e\n",
                ok ? "PASS" : "FAIL", max_err);
    return ok;
}

bool test_radix_publication_stress(const GpuContext& ctx) {
    constexpr int k_prod_vocab = 151936;
    constexpr int k_iters = 64;
    const head::SamplingParams p{1.0f, 20, 0.95f, 0.0f, 0.0f};

    std::vector<float> base_row(k_prod_vocab);
    for (int v = 0; v < k_prod_vocab; ++v) {
        base_row[static_cast<std::size_t>(v)] =
            static_cast<float>(-6.0 + 1.5 * std::sin(static_cast<double>(v) * 0.013));
    }

    const double top_probs[20] = {
        0.220, 0.160, 0.120, 0.100, 0.080, 0.065, 0.055, 0.045, 0.035, 0.030,
        0.024, 0.0155, 0.0145, 0.010, 0.008, 0.006, 0.005, 0.004, 0.002, 0.001,
    };
    for (int i = 0; i < 20; ++i) {
        const int idx = ((i * 7573) + 193 + (i % 7) * 511) % k_prod_vocab;
        base_row[static_cast<std::size_t>(idx)] = static_cast<float>(10.0 + std::log(top_probs[i]));
    }
    const auto ref = probs_oracle(base_row, k_prod_vocab, p);
    int oracle_support = 0;
    for (int v = 0; v < k_prod_vocab; ++v) {
        if (ref[static_cast<std::size_t>(v)] > 0.0) ++oracle_support;
    }
    SEPPIA_TEST_CHECK(oracle_support >= 11 && oracle_support <= 14);

    DeviceArray<uint8_t> sc;
    DeviceArray<uint32_t> ct;
    const head::Workspace ws = alloc_ws(8, sc, ct);
    bool ok = true;
    head::SamplerRng sr{20261218ULL, 0ULL};

    for (const int rows : {1, 2, 4, 8}) {
        std::vector<float> logits(static_cast<std::size_t>(rows) * k_prod_vocab);
        for (int r = 0; r < rows; ++r) {
            std::copy(base_row.begin(), base_row.end(),
                      logits.begin() + static_cast<std::ptrdiff_t>(r) * k_prod_vocab);
        }
        DeviceArray<float> dl(logits);
        DeviceArray<float> dp(static_cast<std::size_t>(rows) * k_prod_vocab);
        DeviceArray<int32_t> dout(rows);

        for (int it = 0; it < k_iters; ++it) {
            head::sampling_probs(dl.get(), rows, k_prod_vocab, k_prod_vocab, p, dp.get(), ws,
                                 ctx.stream.get());
            head::sample(dl.get(), rows, k_prod_vocab, k_prod_vocab, p, sr, dout.get(), ws,
                         ctx.stream.get());
            ctx.sync();

            const auto got = dp.download();
            const auto toks = dout.download();
            for (int r = 0; r < rows; ++r) {
                const int32_t tok = toks[static_cast<std::size_t>(r)];
                ok &= (tok >= 0 && tok < k_prod_vocab && ref[static_cast<std::size_t>(tok)] > 0.0);
                const float* row_p = got.data() + static_cast<std::size_t>(r) * k_prod_vocab;
                double max_err = 0.0;
                double sum = 0.0;
                std::size_t supp_diff = 0;
                for (int v = 0; v < k_prod_vocab; ++v) {
                    const float g = row_p[v];
                    max_err = std::max(max_err, std::fabs(static_cast<double>(g) - ref[static_cast<std::size_t>(v)]));
                    sum += static_cast<double>(g);
                    supp_diff += ((g > 0.0f) != (ref[static_cast<std::size_t>(v)] > 0.0));
                    if (r > 0) ok &= (g == got[static_cast<std::size_t>(v)]);
                }
                ok &= (max_err < 1e-5 && std::fabs(sum - 1.0) < 1e-4 && supp_diff == 0);
                if (!ok) {
                    std::printf("FAIL radix_publication_stress M=%d iter=%d row=%d: max_err=%.2e sum=%.6f supp_diff=%zu tok=%d\n",
                                rows, it, r, max_err, sum, supp_diff, tok);
                    return false;
                }
            }
        }
    }
    std::printf("%s radix_publication_stress vocab=%d T=1.0 k=20 p=0.95 M=1,2,4,8 x %d iters (supp=%d)\n",
                ok ? "PASS" : "FAIL", k_prod_vocab, k_iters, oracle_support);
    return ok;
}

uint64_t host_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double host_uniform_f64(uint64_t seed, uint64_t counter, uint32_t row, uint32_t index) {
    const uint64_t k = host_splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    const uint64_t r = host_splitmix64(k ^ ((static_cast<uint64_t>(row) << 32) | index)) >> 11;
    return static_cast<double>(r) * (1.0 / 9007199254740992.0);
}

head::TreeVerifyResult cpu_tree_specinfer_oracle(
    const std::vector<int32_t>& target_ids, const std::vector<float>& target_probs, int top_k,
    const std::vector<int32_t>& tree_tokens, const std::vector<int32_t>& tree_parents,
    const std::vector<float>& draft_probs, bool draft_by_parent, int n, uint64_t seed,
    uint64_t counter) {
    head::TreeVerifyResult res{};
    res.accepted_path_nodes[0] = 0;
    int cur = 0;
    int depth = 0;
    for (;;) {
        std::vector<double> p(static_cast<std::size_t>(top_k), 0.0);
        double z = 0.0;
        for (int j = 0; j < top_k; ++j) {
            const double w = static_cast<double>(target_probs[static_cast<std::size_t>(cur) * top_k + j]);
            if (std::isfinite(w) && w > 0.0) {
                p[static_cast<std::size_t>(j)] = w;
                z += w;
            }
        }
        if (z > 0.0) {
            for (double& v : p) v /= z;
        } else {
            p[0] = 1.0;
        }

        std::vector<int> children;
        for (int c = cur + 1; c < n; ++c) {
            if (tree_parents[static_cast<std::size_t>(c)] == cur) children.push_back(c);
        }

        int accepted_child = -1;
        for (std::size_t ci = 0; ci < children.size(); ++ci) {
            const int c = children[ci];
            const int32_t tok = tree_tokens[static_cast<std::size_t>(c)];
            const int drow = draft_by_parent ? cur : c;
            double pt = 0.0;
            double qt = 0.0;
            std::vector<double> q(static_cast<std::size_t>(top_k), 0.0);
            for (int j = 0; j < top_k; ++j) {
                const double qv = static_cast<double>(draft_probs[static_cast<std::size_t>(drow) * top_k + j]);
                q[static_cast<std::size_t>(j)] = (std::isfinite(qv) && qv > 0.0) ? qv : 0.0;
                if (target_ids[static_cast<std::size_t>(cur) * top_k + j] == tok) {
                    pt += p[static_cast<std::size_t>(j)];
                    qt += q[static_cast<std::size_t>(j)];
                }
            }
            const double u =
                host_uniform_f64(seed, counter, static_cast<uint32_t>(depth), static_cast<uint32_t>(ci));
            if (qt > 0.0 && u * qt < pt) {
                accepted_child = c;
                break;
            }
            double zr = 0.0;
            std::vector<double> r(static_cast<std::size_t>(top_k), 0.0);
            for (int j = 0; j < top_k; ++j) {
                r[static_cast<std::size_t>(j)] = std::max(0.0, p[static_cast<std::size_t>(j)] - q[static_cast<std::size_t>(j)]);
                zr += r[static_cast<std::size_t>(j)];
            }
            if (!(zr > 0.0)) break;
            for (int j = 0; j < top_k; ++j) p[static_cast<std::size_t>(j)] = r[static_cast<std::size_t>(j)] / zr;
        }

        if (accepted_child >= 0) {
            res.accepted_tokens[depth] = tree_tokens[static_cast<std::size_t>(accepted_child)];
            ++depth;
            res.accepted_path_nodes[depth] = accepted_child;
            cur = accepted_child;
        } else {
            const double u = host_uniform_f64(seed, counter, static_cast<uint32_t>(depth), 0xFFFFFFFFu);
            double acc = 0.0;
            int32_t bonus = target_ids[static_cast<std::size_t>(cur) * top_k];
            for (int j = 0; j < top_k; ++j) {
                if (p[static_cast<std::size_t>(j)] > 0.0) {
                    bonus = target_ids[static_cast<std::size_t>(cur) * top_k + j];
                    acc += p[static_cast<std::size_t>(j)];
                    if (u < acc) break;
                }
            }
            res.accepted_count = depth;
            res.path_len = depth + 1;
            res.bonus_token = bonus;
            res.accepted_tokens[depth] = bonus;
            return res;
        }
    }
}

bool test_verify_tree_kernels(const GpuContext& ctx) {
    bool ok = true;

    {
        const std::vector<int32_t> parents{-1, 0, 0, 1, 1, 2, 5};
        const std::vector<int32_t> tokens{0, 10, 20, 30, 40, 50, 60};
        const std::vector<int32_t> argmax{20, 30, 50, 70, 80, 60, 99};
        DeviceArray<int32_t> d_p(parents), d_t(tokens), d_a(argmax);
        DeviceArray<head::TreeVerifyResult> d_out(1);

        head::VerifyTreeGreedyArgs ga{};
        ga.target_argmax_dev = d_a.get();
        ga.tree_tokens_dev = d_t.get();
        ga.tree_parents_dev = d_p.get();
        ga.num_nodes = static_cast<int>(parents.size());
        ga.out = d_out.get();
        head::verify_tree_greedy(ga, ctx.stream.get());
        ctx.sync();

        const auto r = d_out.download()[0];
        const bool pass = (r.accepted_count == 3) && (r.path_len == 4) && (r.bonus_token == 99) &&
                          (r.accepted_path_nodes[0] == 0) && (r.accepted_path_nodes[1] == 2) &&
                          (r.accepted_path_nodes[2] == 5) && (r.accepted_path_nodes[3] == 6) &&
                          (r.accepted_tokens[0] == 20) && (r.accepted_tokens[1] == 50) &&
                          (r.accepted_tokens[2] == 60) && (r.accepted_tokens[3] == 99);
        std::printf("%s verify_tree_greedy (argmax): acc=%d path_len=%d bonus=%d\n",
                    pass ? "PASS" : "FAIL", r.accepted_count, r.path_len, r.bonus_token);
        ok &= pass;

        constexpr int k_v = 128;
        std::vector<float> logits(parents.size() * k_v, -5.0f);
        for (std::size_t i = 0; i < parents.size(); ++i) {
            logits[i * k_v + static_cast<std::size_t>(argmax[i])] = 5.0f;
        }
        DeviceArray<float> d_logits(logits);
        head::VerifyTreeGreedyArgs gl{};
        gl.target_logits_dev = d_logits.get();
        gl.vocab = k_v;
        gl.logits_stride_elems = k_v;
        gl.tree_tokens_dev = d_t.get();
        gl.tree_parents_dev = d_p.get();
        gl.num_nodes = static_cast<int>(parents.size());
        gl.out = d_out.get();
        head::verify_tree_greedy(gl, ctx.stream.get());
        ctx.sync();
        const auto rl = d_out.download()[0];
        const bool pass_l = (std::memcmp(&r, &rl, sizeof(r)) == 0);
        std::printf("%s verify_tree_greedy (logits): exact=%d\n", pass_l ? "PASS" : "FAIL",
                    int(pass_l));
        ok &= pass_l;
    }

    {
        constexpr int k_n = 7;
        constexpr int k_k = 6;
        const std::vector<int32_t> parents{-1, 0, 0, 1, 1, 2, 2};
        const std::vector<int32_t> tokens{0, 100, 101, 102, 103, 104, 105};
        std::vector<int32_t> tids(k_n * k_k);
        std::vector<float> tprobs(k_n * k_k);
        std::vector<float> dprobs(k_n * k_k, 0.0f);
        const std::array<float, k_k> p_root{0.35f, 0.25f, 0.15f, 0.12f, 0.08f, 0.05f};
        const std::array<float, k_k> q_c1{0.50f, 0.20f, 0.10f, 0.10f, 0.05f, 0.05f};
        const std::array<float, k_k> q_c2{0.15f, 0.45f, 0.15f, 0.10f, 0.10f, 0.05f};
        for (int node = 0; node < k_n; ++node) {
            for (int j = 0; j < k_k; ++j) {
                tids[static_cast<std::size_t>(node) * k_k + j] = 100 + j;
                tprobs[static_cast<std::size_t>(node) * k_k + j] = p_root[static_cast<std::size_t>(j)];
            }
        }
        for (int j = 0; j < k_k; ++j) {
            dprobs[1 * k_k + j] = q_c1[static_cast<std::size_t>(j)];
            dprobs[2 * k_k + j] = q_c2[static_cast<std::size_t>(j)];
            for (int c = 3; c < k_n; ++c) {
                dprobs[static_cast<std::size_t>(c) * k_k + j] = q_c1[static_cast<std::size_t>(j)];
            }
        }

        DeviceArray<int32_t> d_tids(tids), d_toks(tokens), d_par(parents);
        DeviceArray<float> d_tp(tprobs), d_dp(dprobs);
        DeviceArray<head::TreeVerifyResult> d_out(1);
        DeviceArray<uint64_t> d_ctr(std::vector<uint64_t>{0});

        bool det_ok = true;
        for (uint64_t c = 0; c < 100; ++c) {
            d_ctr.upload(std::vector<uint64_t>{c});
            head::VerifyTreeStochasticTopkArgs sa{};
            sa.target_topk_ids_dev = d_tids.get();
            sa.target_topk_probs_dev = d_tp.get();
            sa.top_k = k_k;
            sa.tree_tokens_dev = d_toks.get();
            sa.tree_parents_dev = d_par.get();
            sa.draft_probs_dev = d_dp.get();
            sa.num_nodes = k_n;
            sa.rng_seed = 0xCAFEBABE12345678ULL;
            sa.rng_counter_dev = d_ctr.get();
            sa.out = d_out.get();
            head::verify_tree_stochastic_topk(sa, ctx.stream.get());
            ctx.sync();
            const auto got = d_out.download()[0];
            const auto ref = cpu_tree_specinfer_oracle(tids, tprobs, k_k, tokens, parents, dprobs,
                                                       false, k_n, sa.rng_seed, c);
            if (got.accepted_count != ref.accepted_count || got.path_len != ref.path_len ||
                got.bonus_token != ref.bonus_token) {
                det_ok = false;
            }
            for (int k = 0; k < ref.path_len; ++k) {
                if (got.accepted_path_nodes[k] != ref.accepted_path_nodes[k] ||
                    got.accepted_tokens[k] != ref.accepted_tokens[k]) {
                    det_ok = false;
                }
            }
        }
        std::printf("%s verify_tree_stochastic_topk SpecInfer deterministic oracle (100 seeds): "
                    "exact=%d\n",
                    det_ok ? "PASS" : "FAIL", int(det_ok));
        ok &= det_ok;

        constexpr int k_trials = 16000;
        std::array<int, k_k> hist{};
        Rng h_rng(98765);
        std::vector<int32_t> t_toks_batch(k_n, 0);
        std::vector<int32_t> b_parents(k_n);
        std::vector<int32_t> b_tids(k_n * k_k);
        std::vector<float> b_tp(k_n * k_k);
        std::vector<float> b_dp(k_n * k_k);
        constexpr int k_b = 64;
        std::vector<int32_t> all_toks(static_cast<std::size_t>(k_b) * k_n);
        std::vector<int32_t> all_par(static_cast<std::size_t>(k_b) * k_n);
        std::vector<int32_t> all_tids(static_cast<std::size_t>(k_b) * k_n * k_k);
        std::vector<float> all_tp(static_cast<std::size_t>(k_b) * k_n * k_k);
        std::vector<float> all_dp(static_cast<std::size_t>(k_b) * k_n * k_k);
        std::vector<uint64_t> all_seeds(k_b);
        std::vector<uint64_t> all_ctrs(k_b);

        for (int b = 0; b < k_b; ++b) {
            std::copy(parents.begin(), parents.end(),
                      all_par.begin() + static_cast<std::ptrdiff_t>(b * k_n));
            std::copy(tids.begin(), tids.end(),
                      all_tids.begin() + static_cast<std::ptrdiff_t>(b * k_n * k_k));
            std::copy(tprobs.begin(), tprobs.end(),
                      all_tp.begin() + static_cast<std::ptrdiff_t>(b * k_n * k_k));
            std::copy(dprobs.begin(), dprobs.end(),
                      all_dp.begin() + static_cast<std::ptrdiff_t>(b * k_n * k_k));
            all_seeds[static_cast<std::size_t>(b)] = 0x1111222233334444ULL + b * 97ULL;
        }

        auto sample_from = [&](const std::array<float, k_k>& dist) -> int32_t {
            const double u = static_cast<double>(h_rng.next() >> 11) * (1.0 / 9007199254740992.0);
            double acc = 0.0;
            for (int j = 0; j < k_k; ++j) {
                acc += static_cast<double>(dist[static_cast<std::size_t>(j)]);
                if (u < acc) return 100 + j;
            }
            return 100 + k_k - 1;
        };

        DeviceArray<int32_t> db_par(all_par), db_tids(all_tids);
        DeviceArray<float> db_tp(all_tp), db_dp(all_dp);
        DeviceArray<uint64_t> db_seeds(all_seeds);
        DeviceArray<int32_t> db_toks(all_toks.size());
        DeviceArray<uint64_t> db_ctrs(k_b);
        DeviceArray<head::TreeVerifyResult> db_out(k_b);

        for (int base = 0; base < k_trials; base += k_b) {
            for (int b = 0; b < k_b; ++b) {
                const std::size_t off = static_cast<std::size_t>(b) * k_n;
                all_toks[off + 0] = 0;
                all_toks[off + 1] = sample_from(q_c1);
                all_toks[off + 2] = sample_from(q_c2);
                all_toks[off + 3] = sample_from(q_c1);
                all_toks[off + 4] = sample_from(q_c1);
                all_toks[off + 5] = sample_from(q_c1);
                all_toks[off + 6] = sample_from(q_c1);
                all_ctrs[static_cast<std::size_t>(b)] = static_cast<uint64_t>(base + b);
            }
            db_toks.upload(all_toks);
            db_ctrs.upload(all_ctrs);

            head::VerifyTreeStochasticBatchedArgs ba{};
            ba.target_topk_ids_dev = db_tids.get();
            ba.target_topk_probs_dev = db_tp.get();
            ba.top_k = k_k;
            ba.tree_tokens_dev = db_toks.get();
            ba.tree_parents_dev = db_par.get();
            ba.draft_probs_dev = db_dp.get();
            ba.rng_seeds_dev = db_seeds.get();
            ba.rng_counters_dev = db_ctrs.get();
            ba.b_bucket = k_b;
            ba.m_stride = k_n;
            ba.out = db_out.get();
            head::verify_tree_stochastic_batched(ba, ctx.stream.get());
            ctx.sync();

            const auto res_vec = db_out.download();
            for (int b = 0; b < k_b; ++b) {
                const int idx = res_vec[static_cast<std::size_t>(b)].accepted_tokens[0] - 100;
                SEPPIA_TEST_CHECK(idx >= 0 && idx < k_k);
                ++hist[static_cast<std::size_t>(idx)];
            }
        }

        double max_z = 0.0;
        double max_diff = 0.0;
        for (int j = 0; j < k_k; ++j) {
            const double p_exp = static_cast<double>(p_root[static_cast<std::size_t>(j)]);
            const double p_emp = static_cast<double>(hist[static_cast<std::size_t>(j)]) / k_trials;
            const double se = std::sqrt(p_exp * (1.0 - p_exp) / k_trials);
            max_z = std::max(max_z, std::fabs(p_emp - p_exp) / se);
            max_diff = std::max(max_diff, std::fabs(p_emp - p_exp));
        }
        const bool stat_ok = (max_z < 4.5 && max_diff < 0.015);
        std::printf("%s verify_tree_stochastic SpecInfer lossless (%d trials): max_diff=%.4f "
                    "max_z=%.2f\n",
                    stat_ok ? "PASS" : "FAIL", k_trials, max_diff, max_z);
        ok &= stat_ok;
    }

    {
        constexpr int k_n = 5;
        constexpr int k_v = 16;
        const std::vector<int32_t> parents{-1, 0, 0, 1, 2};
        std::vector<float> logits(k_n * k_v, -10.0f);
        std::array<double, k_v> p_exp{};
        double sum_e = 0.0;
        for (int v = 0; v < k_v; ++v) {
            const float lv = 2.0f - 0.35f * static_cast<float>(v);
            for (int i = 0; i < k_n; ++i) logits[static_cast<std::size_t>(i) * k_v + v] = lv;
            p_exp[static_cast<std::size_t>(v)] = std::exp(static_cast<double>(lv));
            sum_e += p_exp[static_cast<std::size_t>(v)];
        }
        for (double& p : p_exp) p /= sum_e;

        std::vector<float> q_row(k_v, 1.0f / static_cast<float>(k_v));
        std::vector<float> dprobs(k_n * k_v);
        for (int i = 0; i < k_n; ++i) {
            std::copy(q_row.begin(), q_row.end(),
                      dprobs.begin() + static_cast<std::ptrdiff_t>(i * k_v));
        }
        DeviceArray<float> d_logits(logits), d_dp(dprobs), d_resid(k_v);
        DeviceArray<int32_t> d_par(parents), d_toks(k_n);
        DeviceArray<head::TreeVerifyResult> d_out(1);

        Rng h_rng(24680);
        constexpr int k_trials = 2000;
        std::array<int, k_v> hist{};
        for (int t = 0; t < k_trials; ++t) {
            std::vector<int32_t> toks{0, static_cast<int32_t>(h_rng.next() % k_v),
                                      static_cast<int32_t>(h_rng.next() % k_v),
                                      static_cast<int32_t>(h_rng.next() % k_v),
                                      static_cast<int32_t>(h_rng.next() % k_v)};
            d_toks.upload(toks);
            head::VerifyTreeStochasticArgs fa{};
            fa.target_logits_dev = d_logits.get();
            fa.vocab = k_v;
            fa.target_stride_elems = k_v;
            fa.params.temperature = 1.0f;
            fa.tree_tokens_dev = d_toks.get();
            fa.tree_parents_dev = d_par.get();
            fa.draft_probs_dev = d_dp.get();
            fa.draft_stride_elems = k_v;
            fa.draft_probs_indexed_by_parent = true;
            fa.num_nodes = k_n;
            fa.rng_seed = 0xFEEDFACE00000001ULL;
            fa.rng_counter = static_cast<uint64_t>(t);
            fa.scratch_resid_f32 = d_resid.get();
            fa.out = d_out.get();
            head::verify_tree_stochastic(fa, ctx.stream.get());
            ctx.sync();
            const auto r = d_out.download()[0];
            SEPPIA_TEST_CHECK(r.accepted_tokens[0] >= 0 && r.accepted_tokens[0] < k_v);
            ++hist[static_cast<std::size_t>(r.accepted_tokens[0])];
        }
        double max_z = 0.0;
        for (int v = 0; v < k_v; ++v) {
            const double pe = p_exp[static_cast<std::size_t>(v)];
            const double pm = static_cast<double>(hist[static_cast<std::size_t>(v)]) / k_trials;
            const double se = std::sqrt(pe * (1.0 - pe) / k_trials);
            max_z = std::max(max_z, std::fabs(pm - pe) / se);
        }
        const bool full_ok = (max_z < 4.5);
        std::printf("%s verify_tree_stochastic full-logits (%d trials): max_z=%.2f\n",
                    full_ok ? "PASS" : "FAIL", k_trials, max_z);
        ok &= full_ok;
    }

    {
        constexpr int k_b = 4;
        constexpr int k_m = 6;
        const std::vector<int32_t> b_par{
            -1, 0, 1, 0, 3, 4,
            -1, 0, 0, 1, 2, -1,
            -1, 0, 1, 2, 3, 4,
            -1, 0, 1, 2, -1, -1,
        };
        const std::vector<int32_t> b_tok{
            0, 10, 20, 30, 40, 50,
            0, 11, 22, 33, 44, 0,
            0, 1, 2, 3, 4, 5,
            0, 7, 8, 9, 0, 0,
        };
        const std::vector<int32_t> b_arg{
            30, 0, 0, 40, 50, 99,
            22, 0, 44, 0, 77, 0,
            1, 2, 3, 4, 5, 6,
            7, 8, 55, 0, 0, 0,
        };
        const std::vector<int32_t> b_n{6, 5, 6, 4};
        const std::vector<int32_t> b_act{1, 1, 0, 1};
        DeviceArray<int32_t> d_p(b_par), d_t(b_tok), d_a(b_arg), d_n(b_n), d_act(b_act);
        DeviceArray<head::TreeVerifyResult> d_out(k_b);
        head::VerifyTreeGreedyBatchedArgs bg{};
        bg.target_argmax_dev = d_a.get();
        bg.tree_tokens_dev = d_t.get();
        bg.tree_parents_dev = d_p.get();
        bg.num_nodes_dev = d_n.get();
        bg.active_dev = d_act.get();
        bg.b_bucket = k_b;
        bg.m_stride = k_m;
        bg.out = d_out.get();
        head::verify_tree_greedy_batched(bg, ctx.stream.get());
        ctx.sync();
        const auto res = d_out.download();
        const bool g_ok =
            res[0].accepted_count == 3 && res[0].path_len == 4 && res[0].bonus_token == 99 &&
            res[0].accepted_path_nodes[1] == 3 && res[0].accepted_path_nodes[3] == 5 &&
            res[1].accepted_count == 2 && res[1].path_len == 3 && res[1].bonus_token == 77 &&
            res[1].accepted_path_nodes[1] == 2 && res[1].accepted_path_nodes[2] == 4 &&
            res[2].accepted_count == 0 && res[2].path_len == 0 &&
            res[3].accepted_count == 2 && res[3].path_len == 3 && res[3].bonus_token == 55;
        std::printf("%s verify_tree_greedy_batched B=4 (mixed active): exact=%d\n",
                    g_ok ? "PASS" : "FAIL", int(g_ok));
        ok &= g_ok;
    }

    {
        constexpr int k_b = 2;
        constexpr int k_m = 4;
        constexpr int k_k = 4;
        const std::vector<int32_t> par{-1, 0, 0, 1, -1, 0, 0, 1};
        const std::vector<int32_t> tok{0, 10, 11, 12, 0, 10, 11, 12};
        const std::vector<int32_t> tids{
            10, 11, 12, 13, 12, 10, 11, 13, 13, 10, 11, 12, 13, 12, 11, 10,
            11, 10, 12, 13, 12, 10, 11, 13, 13, 10, 11, 12, 13, 12, 11, 10,
        };
        const std::vector<float> tprobs{
            0.55f, 0.25f, 0.15f, 0.05f, 0.70f, 0.15f, 0.10f, 0.05f,
            0.60f, 0.20f, 0.10f, 0.10f, 0.80f, 0.10f, 0.05f, 0.05f,
            0.55f, 0.25f, 0.15f, 0.05f, 0.70f, 0.15f, 0.10f, 0.05f,
            0.60f, 0.20f, 0.10f, 0.10f, 0.80f, 0.10f, 0.05f, 0.05f,
        };
        const std::vector<int32_t> dids{
            13, 12, 11, 10, 13, 12, 11, 10, 13, 12, 11, 10, 13, 12, 11, 10,
        };
        const std::vector<float> dprobs{
            0.10f, 0.20f, 0.30f, 0.40f, 0.10f, 0.20f, 0.30f, 0.40f,
            0.10f, 0.20f, 0.30f, 0.40f, 0.10f, 0.20f, 0.30f, 0.40f,
        };
        DeviceArray<int32_t> d_tids(tids), d_tok(tok), d_par(par), d_dids(dids);
        DeviceArray<float> d_tp(tprobs), d_dp(dprobs);
        DeviceArray<float> d_temps(std::vector<float>{0.0f, 1.0f});
        DeviceArray<uint64_t> d_seeds(std::vector<uint64_t>{123ULL, 456ULL});
        DeviceArray<uint64_t> d_ctrs(std::vector<uint64_t>{0ULL, 7ULL});
        DeviceArray<head::TreeVerifyResult> d_out_b(k_b), d_out_s(1);

        head::VerifyTreeStochasticBatchedArgs sb{};
        sb.target_topk_ids_dev = d_tids.get();
        sb.target_topk_probs_dev = d_tp.get();
        sb.top_k = k_k;
        sb.tree_tokens_dev = d_tok.get();
        sb.tree_parents_dev = d_par.get();
        sb.draft_probs_dev = nullptr;
        sb.temperatures_dev = d_temps.get();
        sb.rng_seeds_dev = d_seeds.get();
        sb.rng_counters_dev = d_ctrs.get();
        sb.b_bucket = k_b;
        sb.m_stride = k_m;
        sb.out = d_out_b.get();
        head::verify_tree_stochastic_batched(sb, ctx.stream.get());

        head::VerifyTreeStochasticTopkArgs sa{};
        sa.target_topk_ids_dev = d_tids.get();
        sa.target_topk_probs_dev = d_tp.get();
        sa.top_k = k_k;
        sa.tree_tokens_dev = d_tok.get();
        sa.tree_parents_dev = d_par.get();
        sa.draft_probs_dev = d_dp.get();
        sa.draft_topk_ids_dev = d_dids.get();
        sa.draft_top_k = k_k;
        sa.draft_probs_indexed_by_parent = true;
        sa.num_nodes = k_m;
        sa.rng_seed = 789ULL;
        sa.rng_counter = 3ULL;
        sa.out = d_out_s.get();
        head::verify_tree_stochastic_topk(sa, ctx.stream.get());
        ctx.sync();

        const auto rb = d_out_b.download();
        const auto rs = d_out_s.download()[0];
        const bool m_ok =
            rb[0].accepted_count == 2 && rb[0].path_len == 3 && rb[0].bonus_token == 13 &&
            rb[0].accepted_path_nodes[1] == 1 && rb[0].accepted_path_nodes[2] == 3 &&
            rb[1].path_len >= 1 && rb[1].path_len <= k_m &&
            rs.path_len >= 1 && rs.path_len <= k_m &&
            rs.accepted_tokens[0] >= 10 && rs.accepted_tokens[0] <= 13;
        std::printf("%s verify_tree_stochastic mixed-T/target-coupling/draft_ids: exact=%d\n",
                    m_ok ? "PASS" : "FAIL", int(m_ok));
        ok &= m_ok;
    }

    {
        constexpr int k_n = 8;
        constexpr int k_v = 65536;
        constexpr int k_top = 20;
        const std::vector<int32_t> parents{-1, 0, 1, 2, 0, 1, 4, 2};
        const std::vector<int32_t> tokens{0, 1001, 2002, 3003, 4004, 5005, 6006, 7007};
        std::vector<float> logits(static_cast<std::size_t>(k_n) * k_v, -20.0f);
        for (int r = 0; r < k_n; ++r) {
            if (r == 0) {
                for (int v = 0; v < k_v; ++v) {
                    logits[static_cast<std::size_t>(r) * k_v + v] =
                        -10.0f + static_cast<float>(v) * 1e-4f;
                }
                logits[0 * k_v + 1001] = 12.0f;
                logits[0 * k_v + 4004] = 11.5f;
                logits[0 * k_v + 77] = std::numeric_limits<float>::quiet_NaN();
            } else {
                for (int j = 0; j < 32; ++j) {
                    const int id = (r * 1000 + j * 13) % k_v;
                    logits[static_cast<std::size_t>(r) * k_v + id] = 8.0f - 0.15f * j;
                }
                logits[static_cast<std::size_t>(r) * k_v + 2002] = 10.0f;
                logits[static_cast<std::size_t>(r) * k_v + 3003] = 9.8f;
            }
        }
        DeviceArray<float> d_logits(logits);
        DeviceArray<int32_t> d_par(parents), d_tok(tokens);
        DeviceArray<float> d_resid(k_v);
        DeviceArray<uint64_t> d_seed(std::vector<uint64_t>{0x123456789ABCDEF0ULL});
        DeviceArray<uint64_t> d_ctr(std::vector<uint64_t>{42ULL});
        DeviceArray<head::TreeVerifyResult> d_out_dev(1), d_out_host(1), d_out_graph(1);

        head::SamplingParams sp{};
        sp.temperature = 0.6f;
        sp.top_k = k_top;
        sp.top_p = 0.90f;
        sp.min_p = 0.05f;
        sp.softcap = 30.0f;

        head::VerifyTreeStochasticArgs fa{};
        fa.target_logits_dev = d_logits.get();
        fa.vocab = k_v;
        fa.target_stride_elems = k_v;
        fa.params = sp;
        fa.tree_tokens_dev = d_tok.get();
        fa.tree_parents_dev = d_par.get();
        fa.num_nodes = k_n;
        fa.rng_seed = 0x123456789ABCDEF0ULL;
        fa.rng_counter = 42ULL;
        fa.scratch_resid_f32 = d_resid.get();
        fa.out = d_out_host.get();
        head::verify_tree_stochastic(fa, ctx.stream.get());

        fa.rng_seed = 0ULL;
        fa.rng_seed_dev = d_seed.get();
        fa.rng_counter = 0ULL;
        fa.rng_counter_dev = d_ctr.get();
        fa.out = d_out_dev.get();
        head::verify_tree_stochastic(fa, ctx.stream.get());

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        SEPPIA_TEST_CHECK(
            cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeThreadLocal) ==
            cudaSuccess);
        fa.out = d_out_graph.get();
        head::verify_tree_stochastic(fa, ctx.stream.get());
        SEPPIA_TEST_CHECK(cudaStreamEndCapture(ctx.stream.get(), &gr) == cudaSuccess);
        SEPPIA_TEST_CHECK(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess);
        SEPPIA_TEST_CHECK(cudaGraphLaunch(gx, ctx.stream.get()) == cudaSuccess);
        ctx.sync();

        const auto rh = d_out_host.download()[0];
        const auto rd = d_out_dev.download()[0];
        const auto rg = d_out_graph.download()[0];
        bool fast_ok = (std::memcmp(&rh, &rd, sizeof(rh)) == 0) &&
                       (std::memcmp(&rh, &rg, sizeof(rh)) == 0) &&
                       (rh.accepted_tokens[0] == 1001 || rh.accepted_tokens[0] == 4004);

        const uint64_t seed2 = 0xFEDCBA9876543210ULL;
        d_seed.upload(std::vector<uint64_t>{seed2});
        SEPPIA_TEST_CHECK(cudaGraphLaunch(gx, ctx.stream.get()) == cudaSuccess);
        fa.rng_seed = seed2;
        fa.rng_seed_dev = nullptr;
        fa.rng_counter = 42ULL;
        fa.rng_counter_dev = nullptr;
        fa.out = d_out_host.get();
        head::verify_tree_stochastic(fa, ctx.stream.get());
        ctx.sync();
        cudaGraphExecDestroy(gx);
        cudaGraphDestroy(gr);

        const auto rh2 = d_out_host.download()[0];
        const auto rg2 = d_out_graph.download()[0];
        fast_ok &= (std::memcmp(&rh2, &rg2, sizeof(rh2)) == 0);

        constexpr int k_tk = 6;
        const std::vector<int32_t> l_ids{10, 11, 12, 13, 14, 15};
        const std::vector<float> l_vals{5.0f, 4.4f, 3.8f, 1.0f, -2.0f, -5.0f};
        std::vector<int32_t> all_lids(k_n * k_tk);
        std::vector<float> all_lvals(k_n * k_tk);
        for (int r = 0; r < k_n; ++r) {
            std::copy(l_ids.begin(), l_ids.end(), all_lids.begin() + r * k_tk);
            std::copy(l_vals.begin(), l_vals.end(), all_lvals.begin() + r * k_tk);
        }
        DeviceArray<int32_t> d_lids(all_lids);
        DeviceArray<float> d_lvals(all_lvals);
        DeviceArray<float> d_ref_probs(k_tk);
        const head::WorkspaceBytes wb = head::workspace_bytes(1);
        DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
        DeviceArray<uint32_t> d_wcnt(std::vector<uint32_t>(wb.counter_bytes / sizeof(uint32_t), 0u));
        head::Workspace hws{d_ws.get(), wb.scratch_bytes, d_wcnt.get(), wb.counter_bytes};
        head::SamplingParams lsp{};
        lsp.temperature = 0.6f;
        lsp.top_k = k_tk;
        lsp.top_p = 0.85f;
        lsp.min_p = 0.05f;
        lsp.softcap = 30.0f;
        head::sampling_probs(d_lvals.get(), 1, k_tk, k_tk, lsp, d_ref_probs.get(), hws,
                             ctx.stream.get());
        ctx.sync();
        const auto ref_p = d_ref_probs.download();
        std::vector<float> all_ref_p(k_n * k_tk);
        for (int r = 0; r < k_n; ++r) {
            std::copy(ref_p.begin(), ref_p.end(), all_ref_p.begin() + r * k_tk);
        }
        DeviceArray<float> d_all_ref_p(all_ref_p);
        DeviceArray<int32_t> d_ltok(std::vector<int32_t>{0, 10, 11, 12, 10, 11, 12, 13});
        bool logit_topk_ok = true;
        for (uint64_t c = 0; c < 64; ++c) {
            head::VerifyTreeStochasticTopkArgs a_log{};
            a_log.target_topk_ids_dev = d_lids.get();
            a_log.target_topk_probs_dev = d_lvals.get();
            a_log.top_k = k_tk;
            a_log.tree_tokens_dev = d_ltok.get();
            a_log.tree_parents_dev = d_par.get();
            a_log.num_nodes = k_n;
            a_log.rng_seed_dev = d_seed.get();
            a_log.rng_counter = c;
            a_log.out = d_out_dev.get();
            a_log.input_is_logits = true;
            a_log.params = lsp;
            head::verify_tree_stochastic_topk(a_log, ctx.stream.get());

            head::VerifyTreeStochasticTopkArgs a_prb{};
            a_prb.target_topk_ids_dev = d_lids.get();
            a_prb.target_topk_probs_dev = d_all_ref_p.get();
            a_prb.top_k = k_tk;
            a_prb.tree_tokens_dev = d_ltok.get();
            a_prb.tree_parents_dev = d_par.get();
            a_prb.num_nodes = k_n;
            a_prb.rng_seed = seed2;
            a_prb.rng_counter = c;
            a_prb.out = d_out_host.get();
            head::verify_tree_stochastic_topk(a_prb, ctx.stream.get());
            ctx.sync();
            const auto r1 = d_out_dev.download()[0];
            const auto r2 = d_out_host.download()[0];
            if (r1.accepted_count != r2.accepted_count || r1.path_len != r2.path_len ||
                r1.bonus_token != r2.bonus_token) {
                logit_topk_ok = false;
            }
            for (int pi = 0; pi < r1.path_len && logit_topk_ok; ++pi) {
                if (r1.accepted_path_nodes[pi] != r2.accepted_path_nodes[pi] ||
                    r1.accepted_tokens[pi] != r2.accepted_tokens[pi]) {
                    logit_topk_ok = false;
                }
            }
        }
        std::printf("%s verify_tree_stochastic fast-topk(64K)+rng_seed_dev+input_is_logits: "
                    "fast=%d logit_topk=%d\n",
                    (fast_ok && logit_topk_ok) ? "PASS" : "FAIL", int(fast_ok), int(logit_topk_ok));
        ok &= fast_ok && logit_topk_ok;
    }

    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_head_sample", [] {
        GpuContext ctx;
        Rng rng(2026);
        bool ok = true;
        ok &= test_argmax(ctx, rng);
        ok &= test_probs_and_softcap(ctx, rng);
        ok &= test_sample_seed_and_uniform(ctx, rng);
        ok &= test_verify_accept(ctx, rng);
        ok &= test_radix_nonfinite_safety(ctx, rng);
        ok &= test_penalties(ctx, rng);
        ok &= test_radix_publication_stress(ctx);
        ok &= test_verify_tree_kernels(ctx);
        SEPPIA_TEST_CHECK(ok);
    });
}
