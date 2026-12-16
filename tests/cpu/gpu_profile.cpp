#include "seppia/gpu.h"
#include "test_support.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

seppia::gpu::Facts make_3090() {
    seppia::gpu::Facts f{};
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.l2_bytes = 6ULL << 20;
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
    f.vram_bytes = 64ULL << 30;
    f.cuda_runtime_version = 12040;
    f.cuda_driver_version = 12040;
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
