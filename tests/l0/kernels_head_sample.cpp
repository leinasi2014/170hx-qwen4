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
        SEPPIA_TEST_CHECK(ok);
    });
}
