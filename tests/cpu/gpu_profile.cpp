#include "core/host/perf.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
    f.persisting_l2_max_bytes = 3ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_4090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.l2_bytes = 72ULL << 20;
    f.persisting_l2_max_bytes = 48ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 24ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = false;
    return f;
}

seppia::gpu::Facts make_5090(bool sm120a) {
    seppia::gpu::Facts f{};
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.l2_bytes = 96ULL << 20;
    f.persisting_l2_max_bytes = 60ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 32ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = true;
    f.has_clusters = false;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = sm120a;
    return f;
}

seppia::gpu::Facts make_cmp170hx() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 0;
    f.sms = 70;
    f.l2_bytes = 40ULL << 20;
    f.persisting_l2_max_bytes = 30ULL << 20;
    f.access_policy_max_window_bytes = 128ULL << 20;
    f.vram_bytes = 64ULL << 30;
    f.cuda_runtime_version = 12080;
    f.cuda_driver_version = 12080;
    f.has_fp8 = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    return f;
}

}  // namespace

int main() {
    return seppia::test::run("gpu_profile", [] {
    using namespace seppia;
    using namespace seppia::gpu;

    const Facts f3090 = make_3090();
    const Facts f4090 = make_4090();
    const Facts f5090 = make_5090(true);
    const Facts f5090_no120a = make_5090(false);

    SEPPIA_TEST_CHECK(is_supported(kv::Format::fp8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::DenseFormat::fp8, f3090));
    SEPPIA_TEST_CHECK(is_supported(weights::ExpertFormat::nvfp4, f3090));

    {
        const Profile p = pick(f3090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(!p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::off);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f3090));
    }

    {
        const Profile p = pick(f4090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 512000}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 2048);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(p.is_embed_host);
        SEPPIA_TEST_CHECK(!p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.sliding_prefill == SlidingPrefillPath::split_1024_l2);
        SEPPIA_TEST_CHECK(p.precision.paths.prefill_gemm == PrefillGemmPath::pinned_algo);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f4090));
    }

    {
        const Facts fcmp = make_cmp170hx();
        const Profile p = pick(fcmp, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::auto_fit, 131072}));
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, fcmp));

        Overrides ov{};
        ov.kv = kv::Format::k8v4;
        SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, ov).precision.kv == kv::Format::k8v4);
    }

    {
        const Profile p = pick(f5090, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::tested);
        SEPPIA_TEST_CHECK(p.precision.dense == weights::DenseFormat::fp8);
        SEPPIA_TEST_CHECK(p.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.ctx == (CtxLimit{CtxMode::fixed, 262144}));
        SEPPIA_TEST_CHECK(p.prefill_chunk_tokens == 3072);
        SEPPIA_TEST_CHECK(p.drafter == draft::Kind::dspark);
        SEPPIA_TEST_CHECK(!p.is_embed_host);
        SEPPIA_TEST_CHECK(p.has_vision);
        SEPPIA_TEST_CHECK(p.precision.paths.moe_mma == MoeMmaPath::block_scaled_120a);
        SEPPIA_TEST_CHECK(p.precision.paths.pdl == PdlMode::on);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p.precision.paths.l2_persist == L2PersistMode::active_state);
        SEPPIA_TEST_CHECK(p.precision.paths.gates_router == GatesRouterPath::non_coop);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, f5090));

        const Profile p_no120a = pick(f5090_no120a, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p_no120a.precision.paths.moe_mma == MoeMmaPath::bf16_dequant);
    }

    {
        const Profile p3090_none = pick(f3090, Preset::none);
        SEPPIA_TEST_CHECK(p3090_none.precision.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(p3090_none.precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(p3090_none.ctx == (CtxLimit{CtxMode::fixed, 65536}));
        SEPPIA_TEST_CHECK(p3090_none.has_vision);

        const Profile p4090_none = pick(f4090, Preset::none);
        SEPPIA_TEST_CHECK(p4090_none.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(p4090_none.has_vision);
    }

    {
        const ModelConfig q4 = ModelConfig::qwen4_35b_a3b();
        const Facts fcmp = make_cmp170hx();
        SEPPIA_TEST_CHECK(pick(f3090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f5090, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, {}, q4).precision.kv == kv::Format::seal4);
        SEPPIA_TEST_CHECK(pick(f3090, Preset::none, {}, q4).precision.kv == kv::Format::int8);
        SEPPIA_TEST_CHECK(pick(f4090, Preset::none, {}, q4).precision.kv == kv::Format::fp8);

        for (kv::Format explicit_kv : {kv::Format::fp8, kv::Format::bf16, kv::Format::seal42}) {
            Overrides ov{};
            ov.kv = explicit_kv;
            SEPPIA_TEST_CHECK(pick(fcmp, Preset::auto_pick, ov, q4).precision.kv == explicit_kv);
        }
    }

    {
        Facts h100{};
        h100.cc_major = 9;
        h100.cc_minor = 0;
        h100.sms = 132;
        h100.vram_bytes = 80ULL << 30;
        h100.has_fp8 = true;
        h100.has_clusters = true;
        h100.has_pdl = true;
        h100.has_l2_evict_first = true;
        h100.has_coop_launch = true;
        const Profile p = pick(h100, Preset::auto_pick);
        SEPPIA_TEST_CHECK(p.support == Support::untested);
        SEPPIA_TEST_CHECK(is_supported(p.precision.paths, h100));
    }

    {
        Overrides bad_pdl{};
        bad_pdl.paths.pdl = PdlMode::on;
        SEPPIA_TEST_THROWS((void)pick(f3090, Preset::rtx_3090, bad_pdl);, std::invalid_argument);

        Overrides bad_cluster{};
        bad_cluster.paths.attn = AttnPath::cluster_reduce;
        SEPPIA_TEST_THROWS((void)pick(f5090, Preset::rtx_5090, bad_cluster);, std::invalid_argument);

        Overrides bad_mma{};
        bad_mma.paths.moe_mma = MoeMmaPath::block_scaled_120a;
        SEPPIA_TEST_THROWS((void)pick(f4090, Preset::rtx_4090, bad_mma);, std::invalid_argument);

        Paths bad_l2_persist = pick(f3090, Preset::rtx_3090).precision.paths;
        bad_l2_persist.l2_persist = L2PersistMode::active_state;
        SEPPIA_TEST_CHECK(!is_supported(bad_l2_persist, f3090));
    }

    {
        constexpr std::array<std::pair<int, int>, 6> k_sms = {{
            {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0},
        }};
        constexpr std::array<int, 4> k_cudas = {12000, 12040, 12080, 13040};
        for (const auto& [cc_maj, cc_min] : k_sms) {
            for (const int rt : k_cudas) {
                for (const int drv : k_cudas) {
                    Facts cf{};
                    compute_facts_flags(
                        cf, FactsFlagInput{
                                .cc_major = cc_maj,
                                .cc_minor = cc_min,
                                .cuda_runtime_version = rt,
                                .cuda_driver_version = drv,
                                .has_coop_launch = true,
                                .has_cluster_attr = (cc_maj >= 9),
                                .has_graph_conditionals_compiled = true,
                                .has_sm120a_image = (cc_maj == 12),
                            });
                    const int cc = cc_maj * 10 + cc_min;
                    SEPPIA_TEST_EQ(cf.has_fp8, cc >= 89);
                    SEPPIA_TEST_EQ(cf.has_pdl, cc >= 90);
                    SEPPIA_TEST_EQ(cf.has_clusters, cc >= 90);
                    SEPPIA_TEST_EQ(cf.has_l2_evict_first, cc >= 80 && rt >= 12040 && drv >= 12040);
                    SEPPIA_TEST_EQ(cf.has_graph_conditionals, rt >= 12080 && drv >= 12080);
                    SEPPIA_TEST_EQ(cf.has_block_scaled_mma, cc_maj == 12);
                }
            }
        }
    }

    {
        const Facts fcmp = make_cmp170hx();
        const Profile p_cmp = pick(fcmp, Preset::auto_pick, {}, ModelConfig::qwen4_35b_a3b());
        SEPPIA_TEST_CHECK(p_cmp.precision.paths.l2_hints == L2HintMode::evict_first);
        SEPPIA_TEST_CHECK(p_cmp.precision.paths.l2_persist == L2PersistMode::active_state);

        Facts min_ok = fcmp;
        min_ok.l2_bytes = 32ULL << 20;
        min_ok.persisting_l2_max_bytes = 16ULL << 20;
        SEPPIA_TEST_CHECK(supports_l2_persist(min_ok));
        SEPPIA_TEST_CHECK(pick(min_ok, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::active_state);

        Facts low_l2 = min_ok;
        low_l2.l2_bytes = 31ULL << 20;
        SEPPIA_TEST_CHECK(!supports_l2_persist(low_l2));
        SEPPIA_TEST_CHECK(pick(low_l2, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::off);

        Facts low_persist = min_ok;
        low_persist.persisting_l2_max_bytes = 15ULL << 20;
        SEPPIA_TEST_CHECK(!supports_l2_persist(low_persist));
        SEPPIA_TEST_CHECK(pick(low_persist, Preset::auto_pick).precision.paths.l2_persist ==
                          L2PersistMode::off);

        SEPPIA_TEST_CHECK(pick(fcmp, Preset::none).precision.paths.l2_persist ==
                          L2PersistMode::off);

        SEPPIA_TEST_EQ(max_l2_persist_budget(fcmp), fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_EQ(max_l2_persist_budget(f3090), std::size_t{0});

        const L2PersistPlan small_plan = plan_l2_persist(fcmp, p_cmp.precision.paths, 16ULL << 20);
        SEPPIA_TEST_CHECK(small_plan.enabled());
        SEPPIA_TEST_EQ(small_plan.partition_bytes, std::size_t{16} << 20);
        SEPPIA_TEST_EQ(small_plan.window_bytes, std::size_t{16} << 20);
        SEPPIA_TEST_CHECK(std::fabs(small_plan.hit_ratio - 1.0f) < 1e-6f);

        const L2PersistPlan exact_plan =
            plan_l2_persist(fcmp, p_cmp.precision.paths, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_CHECK(exact_plan.enabled());
        SEPPIA_TEST_EQ(exact_plan.partition_bytes, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_EQ(exact_plan.window_bytes, fcmp.persisting_l2_max_bytes);
        SEPPIA_TEST_CHECK(std::fabs(exact_plan.hit_ratio - 1.0f) < 1e-6f);

        SEPPIA_TEST_CHECK(
            !plan_l2_persist(fcmp, p_cmp.precision.paths, fcmp.persisting_l2_max_bytes + 1u)
                 .enabled());

        const std::size_t q4_slot_bytes = 63ULL << 20;
        SEPPIA_TEST_CHECK(!plan_l2_persist(fcmp, p_cmp.precision.paths, q4_slot_bytes).enabled());
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(fcmp, p_cmp.precision.paths, q4_slot_bytes * 3u).enabled());

        Facts full_persist_l2 = min_ok;
        full_persist_l2.persisting_l2_max_bytes = full_persist_l2.l2_bytes;
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(full_persist_l2, p_cmp.precision.paths, 30ULL << 20).enabled());
        SEPPIA_TEST_CHECK(
            plan_l2_persist(full_persist_l2, p_cmp.precision.paths, 28ULL << 20).enabled());

        Facts narrow_win = fcmp;
        narrow_win.access_policy_max_window_bytes = 20ULL << 20;
        SEPPIA_TEST_EQ(max_l2_persist_budget(narrow_win), std::size_t{20} << 20);
        SEPPIA_TEST_CHECK(
            !plan_l2_persist(narrow_win, p_cmp.precision.paths, 24ULL << 20).enabled());
        SEPPIA_TEST_CHECK(
            plan_l2_persist(narrow_win, p_cmp.precision.paths, 20ULL << 20).enabled());

        SEPPIA_TEST_CHECK(!plan_l2_persist(fcmp, p_cmp.precision.paths, 0).enabled());
        SEPPIA_TEST_CHECK(!plan_l2_persist(f3090, p_cmp.precision.paths, 16ULL << 20).enabled());

        perf::State ps{};
        ps.l2_hints.hit(true);
        ps.l2_persist.hit(true);
        const perf::EmitLines lines = ps.take_emit(perf::Summary{});
        SEPPIA_TEST_CHECK(lines.summary.find("l2_hints=ON") != std::string::npos);
        SEPPIA_TEST_CHECK(lines.summary.find("l2_persist=ON") != std::string::npos);
        SEPPIA_TEST_CHECK(lines.warning.empty());
        ps.reset();
        SEPPIA_TEST_CHECK(!ps.l2_persist.seen);

        ps.l2_hints.hit(true);
        ps.l2_persist.hit(false, "working set exceeds persist limit", false);
        const perf::EmitLines off_lines = ps.take_emit(perf::Summary{});
        SEPPIA_TEST_CHECK(off_lines.summary.find("l2_persist=OFF(working set exceeds persist limit)") !=
                          std::string::npos);
        SEPPIA_TEST_CHECK(off_lines.warning.empty());
        ps.reset();
    }

    {
        const std::size_t one_block = kv::total_bytes(kv::Format::k8v4, 16);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 512000) == 160);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 159) == 159);
        SEPPIA_TEST_CHECK(fit_ctx(one_block * 10 + 1024, 1024, kv::Format::k8v4, 161) == 160);
        SEPPIA_TEST_CHECK(fit_ctx(1024, 2048, kv::Format::k8v4, 512000) == 0);
        const int fitted = fit_ctx(6ULL << 30, 512ULL << 20, kv::Format::k8v4, 512000);
        SEPPIA_TEST_CHECK(fitted > 0 && fitted <= 512000);
        SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, fitted) <= (6ULL << 30) - (512ULL << 20));

        ModelConfig llama32{};
        llama32.num_layers = 32;
        llama32.q_heads = 32;
        llama32.kv_heads = 8;
        llama32.head_dim = 128;
        const std::size_t llama_block = kv::total_bytes(kv::Format::k8v4, 16, llama32);
        SEPPIA_TEST_CHECK(llama_block == one_block * 4);
        SEPPIA_TEST_CHECK(fit_ctx(llama_block * 5 + 1024, 1024, kv::Format::k8v4, 512000, llama32) == 80);
    }

    {
        Precision pr{};
        pr.dense = weights::DenseFormat::q4_k;
        pr.w13_expert = weights::ExpertFormat::q4_k;
        pr.w2_expert = weights::ExpertFormat::q6_k;
        pr.kv = kv::Format::k8v4;
        const std::string desc = describe(pr);
        SEPPIA_TEST_CHECK(desc.find("q4_k/q6_k") != std::string::npos);
        SEPPIA_TEST_CHECK(desc.find("k8v4") != std::string::npos);
    }

    });
}
