#include "cli/args.h"
#include "core/host/os.h"
#include "engine/host/options.h"
#include "test_support.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;

gpu::Facts make_4090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 4090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 8;
    f.cc_minor = 9;
    f.sms = 128;
    f.vram_bytes = std::size_t{24} << 30;
    f.has_fp8 = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    return f;
}

gpu::Facts make_3090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 3090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 8;
    f.cc_minor = 6;
    f.sms = 82;
    f.vram_bytes = std::size_t{24} << 30;
    f.has_fp8 = false;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    return f;
}

gpu::Facts make_5090_facts() {
    gpu::Facts f{};
    const char* name = "NVIDIA GeForce RTX 5090";
    for (std::size_t i = 0; name[i] != '\0'; ++i) f.name[i] = name[i];
    f.cc_major = 12;
    f.cc_minor = 0;
    f.sms = 170;
    f.vram_bytes = std::size_t{32} << 30;
    f.has_fp8 = true;
    f.has_pdl = true;
    f.has_l2_evict_first = true;
    f.has_coop_launch = true;
    f.has_graph_conditionals = true;
    f.has_block_scaled_mma = true;
    return f;
}

void test_ctx_and_budget_parsers() {
    const auto a = parse_ctx_limit("auto");
    SEPPIA_TEST_CHECK(a.mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(a.tokens, 512000);

    const auto a2 = parse_ctx_limit("auto:131072");
    SEPPIA_TEST_CHECK(a2.mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(a2.tokens, 131072);

    const auto f = parse_ctx_limit("65536");
    SEPPIA_TEST_CHECK(f.mode == gpu::CtxMode::fixed);
    SEPPIA_TEST_EQ(f.tokens, 65536);

    SEPPIA_TEST_THROWS(parse_ctx_limit("0"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("-16"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("auto:0"), std::invalid_argument);
    SEPPIA_TEST_THROWS(parse_ctx_limit("bogus"), std::invalid_argument);

    tier::Settings t{};
    parse_host_budget("off", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::disabled);
    SEPPIA_TEST_EQ(t.host_budget_bytes, std::size_t{0});

    parse_host_budget("auto", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::auto_size);

    parse_host_budget("16G", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(t.host_budget_bytes, std::size_t{16} << 30);

    parse_host_budget("0", t);
    SEPPIA_TEST_CHECK(t.host_mode == tier::HostMode::disabled);

    SEPPIA_TEST_THROWS(parse_host_budget("not-a-size", t), std::invalid_argument);
}

void test_env_parsing() {
    test::ScopedEnv e_model("SEPPIA_MODEL", "/tmp/inkling-test");
    test::ScopedEnv e_vision_path("SEPPIA_VISION_PATH", "/tmp/mmproj.gguf");
    test::ScopedEnv e_dev("SEPPIA_DEVICE", "1");
    test::ScopedEnv e_profile("SEPPIA_PROFILE", "4090");
    test::ScopedEnv e_dense("SEPPIA_DENSE", "int8");
    test::ScopedEnv e_kv("SEPPIA_KV", "k8v4");
    test::ScopedEnv e_ctx("SEPPIA_CTX", "auto:262144");
    test::ScopedEnv e_chunk("SEPPIA_PREFILL_CHUNK", "1024");
    test::ScopedEnv e_drafter("SEPPIA_DRAFTER", "dspark");
    test::ScopedEnv e_dtok("SEPPIA_DRAFT_TOKENS", "5");
    test::ScopedEnv e_conf("SEPPIA_MIN_CONFIDENCE", "0.75");
    test::ScopedEnv e_embed("SEPPIA_EMBED_HOST", "true");
    test::ScopedEnv e_vis("SEPPIA_VISION", "false");
    test::ScopedEnv e_steer("SEPPIA_STEER_SCALE", "1.5");
    test::ScopedEnv e_host("SEPPIA_KV_HOST_BUDGET", "8G");
    test::ScopedEnv e_disk_dir("SEPPIA_KV_DISK_DIR", "/tmp/kv-disk");
    test::ScopedEnv e_disk_b("SEPPIA_KV_DISK_BUDGET", "64G");
    test::ScopedEnv e_park("SEPPIA_MIN_PARK_TOKENS", "512");
    test::ScopedEnv e_graphs("SEPPIA_CUDA_GRAPHS", "0");

    const Options opt = options_from_env();
    SEPPIA_TEST_EQ(opt.model_path.string(), std::string("/tmp/inkling-test"));
    SEPPIA_TEST_CHECK(opt.vision_path.has_value());
    SEPPIA_TEST_EQ(opt.vision_path->string(), std::string("/tmp/mmproj.gguf"));
    SEPPIA_TEST_EQ(opt.device_index, 1);
    SEPPIA_TEST_CHECK(opt.preset == gpu::Preset::rtx_4090);
    SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8);
    SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::k8v4);
    SEPPIA_TEST_CHECK(opt.overrides.ctx.has_value());
    SEPPIA_TEST_CHECK(opt.overrides.ctx->mode == gpu::CtxMode::auto_fit);
    SEPPIA_TEST_EQ(opt.overrides.ctx->tokens, 262144);
    SEPPIA_TEST_EQ(opt.overrides.prefill_chunk_tokens.value_or(0), 1024);
    SEPPIA_TEST_CHECK(opt.overrides.drafter == draft::Kind::dspark);
    SEPPIA_TEST_EQ(opt.drafter.max_tokens, 5);
    SEPPIA_TEST_NEAR(opt.drafter.min_confidence, 0.75, 1e-6);
    SEPPIA_TEST_CHECK(opt.drafter.min_confidence_explicit);
    SEPPIA_TEST_CHECK(opt.overrides.is_embed_host == true);
    SEPPIA_TEST_CHECK(opt.overrides.has_vision == false);
    SEPPIA_TEST_NEAR(opt.edit.steer_scale, 1.5, 1e-6);
    SEPPIA_TEST_CHECK(opt.tier.host_mode == tier::HostMode::fixed_bytes);
    SEPPIA_TEST_EQ(opt.tier.host_budget_bytes, std::size_t{8} << 30);
    SEPPIA_TEST_CHECK(opt.tier.disk_dir.has_value());
    SEPPIA_TEST_EQ(opt.tier.disk_dir->string(), std::string("/tmp/kv-disk"));
    SEPPIA_TEST_EQ(opt.tier.disk_budget_bytes.value_or(0), std::size_t{64} << 30);
    SEPPIA_TEST_EQ(opt.tier.min_park_tokens, 512);
    SEPPIA_TEST_CHECK(!opt.use_cuda_graphs);

    test::ScopedEnv e_bad("SEPPIA_PROFILE", "bogus");
    SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
}

void test_validation_and_resolve() {
    {
        Options bad;
        bad.device_index = -1;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.drafter.min_confidence = 1.5f;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.drafter.max_tokens = 0;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
        bad.drafter.max_tokens = 17;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.tier.host_mode = tier::HostMode::fixed_bytes;
        bad.tier.host_budget_bytes = 0;
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }
    {
        Options bad;
        bad.edit.steer_scale = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_THROWS(validate_options(bad), std::invalid_argument);
    }

    const gpu::Facts f4090 = make_4090_facts();
    const gpu::Facts f3090 = make_3090_facts();
    const gpu::Facts f5090 = make_5090_facts();

    {
        Options none_opt;
        none_opt.preset = gpu::Preset::none;
        const ResolvedOptions res = resolve_options(none_opt, f4090);
        SEPPIA_TEST_CHECK(res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::fp8);
    }
    {
        Options none_3090;
        none_3090.preset = gpu::Preset::none;
        none_3090.overrides.has_vision = false;
        const ResolvedOptions res = resolve_options(none_3090, f3090);
        SEPPIA_TEST_CHECK(!res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::int8);
    }
    {
        Options auto_5090;
        auto_5090.preset = gpu::Preset::auto_pick;
        const ResolvedOptions res = resolve_options(auto_5090, f5090);
        SEPPIA_TEST_CHECK(res.profile.has_vision);
        SEPPIA_TEST_CHECK(res.profile.precision.dense == weights::DenseFormat::fp8);
        SEPPIA_TEST_CHECK(res.profile.precision.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(res.weight_policy.wproj[0] == weights::DenseFormat::fp8);
    }
}

}  // namespace

void test_cli_quant_flags() {
    auto parse_args = [](std::initializer_list<const char*> args) {
        std::vector<std::string> storage(args.begin(), args.end());
        std::vector<char*> argv;
        argv.reserve(storage.size());
        for (std::string& s : storage) argv.push_back(s.data());
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        return cli::build_engine_options(ap, flags);
    };

    {
        const Options opt = parse_args(
            {"seppia", "model", "--quant", "dense=int8", "--quant", "kv=k8v4", "--quant", "vision=fp8"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::int8);
        SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::k8v4);
        SEPPIA_TEST_CHECK(opt.overrides.vision == gpu::VisionFormat::fp8);
    }
    {
        const Options opt = parse_args(
            {"seppia", "model", "--quant=dense=bf16,kv=fp8,vision=bf16"});
        SEPPIA_TEST_CHECK(opt.overrides.dense == weights::DenseFormat::bf16);
        SEPPIA_TEST_CHECK(opt.overrides.kv == kv::Format::fp8);
        SEPPIA_TEST_CHECK(opt.overrides.vision == gpu::VisionFormat::bf16);
    }
    {
        const Options opt_tq4 = parse_args({"seppia", "model", "--quant", "kv=tq4"});
        SEPPIA_TEST_CHECK(opt_tq4.overrides.kv == kv::Format::tq4);
        const Options opt_tq3 = parse_args({"seppia", "model", "--quant", "kv=tq3"});
        SEPPIA_TEST_CHECK(opt_tq3.overrides.kv == kv::Format::tq3);

        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        const std::string h = ap.help();
        SEPPIA_TEST_CHECK(h.find("tq4") != std::string::npos);
        SEPPIA_TEST_CHECK(h.find("tq3") != std::string::npos);
    }
    {
        const gpu::Facts f3090 = make_3090_facts();
        const gpu::Facts f4090 = make_4090_facts();
        Options o_auto = parse_args({"seppia", "model", "--quant", "vision=auto"});
        SEPPIA_TEST_CHECK(resolve_options(o_auto, f4090).profile.precision.vision == gpu::VisionFormat::int8);
        SEPPIA_TEST_CHECK(resolve_options(o_auto, f3090).profile.precision.vision == gpu::VisionFormat::int8);

        Options o_fp8 = parse_args({"seppia", "model", "--quant", "vision=fp8"});
        SEPPIA_TEST_THROWS((void)resolve_options(o_fp8, f3090), std::invalid_argument);
    }
    {
        const Options opt_mtp = parse_args({"seppia", "model", "--drafter", "mtp"});
        SEPPIA_TEST_CHECK(opt_mtp.overrides.drafter == draft::Kind::mtp);
        validate_options(opt_mtp);
        const Options opt_df = parse_args(
            {"seppia", "model", "--drafter", "dflash2", "--drafter-path", "/tmp/dflash2"});
        SEPPIA_TEST_CHECK(opt_df.overrides.drafter == draft::Kind::dflash2);
        SEPPIA_TEST_CHECK(opt_df.drafter.weights_path == std::filesystem::path("/tmp/dflash2"));
        SEPPIA_TEST_CHECK(!opt_df.drafter.min_confidence_explicit);
        SEPPIA_TEST_EQ(opt_df.drafter.max_tokens, 7);
        const Options opt_d4 = parse_args(
            {"seppia", "model", "--quant", "draft=int4", "--draft-tokens", "4",
             "--min-confidence", "0.35"});
        SEPPIA_TEST_CHECK(opt_d4.overrides.draft == weights::DenseFormat::int4);
        SEPPIA_TEST_EQ(opt_d4.drafter.max_tokens, 4);
        SEPPIA_TEST_CHECK(opt_d4.drafter.min_confidence_explicit);
        SEPPIA_TEST_NEAR(opt_d4.drafter.min_confidence, 0.35f, 1e-6);
        validate_options(opt_d4);
        {
            test::ScopedEnv e_dtok("SEPPIA_DRAFT_TOKENS", "3");
            test::ScopedEnv e_mc("SEPPIA_MIN_CONFIDENCE", "0.8");
            const Options from_env = parse_args({"seppia", "model"});
            SEPPIA_TEST_EQ(from_env.drafter.max_tokens, 3);
            SEPPIA_TEST_CHECK(from_env.drafter.min_confidence_explicit);
            SEPPIA_TEST_NEAR(from_env.drafter.min_confidence, 0.8f, 1e-6);
            const Options cli_override =
                parse_args({"seppia", "model", "--draft-tokens", "16", "--min-confidence", "0"});
            SEPPIA_TEST_EQ(cli_override.drafter.max_tokens, 16);
            SEPPIA_TEST_CHECK(cli_override.drafter.min_confidence_explicit);
            SEPPIA_TEST_NEAR(cli_override.drafter.min_confidence, 0.0f, 1e-6);
        }
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "0"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "17"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "-2"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--draft-tokens", "abc"}),
                           std::exception);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--min-confidence", "-0.1"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--min-confidence", "1.1"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--quant", "draft=fp8"}),
                           std::invalid_argument);

        const Options opt_suf = parse_args(
            {"seppia", "model", "--drafter", "suffix", "--suffix-corpus", "/tmp/corpus.bin"});
        SEPPIA_TEST_CHECK(opt_suf.overrides.drafter == draft::Kind::suffix);
        SEPPIA_TEST_CHECK(opt_suf.drafter.suffix_corpus_path == std::filesystem::path("/tmp/corpus.bin"));

        const Options opt_hyb = parse_args({"seppia", "model", "--drafter", "hybrid",
                                            "--suffix-corpus", "/tmp/c2.bin",
                                            "--draft-shortlist", "/tmp/sl.bin"});
        SEPPIA_TEST_CHECK(opt_hyb.overrides.drafter == draft::Kind::hybrid);
        SEPPIA_TEST_CHECK(opt_hyb.drafter.suffix_corpus_path == std::filesystem::path("/tmp/c2.bin"));
        SEPPIA_TEST_CHECK(opt_hyb.drafter.shortlist_path == std::filesystem::path("/tmp/sl.bin"));
    }
    for (const auto bad : std::vector<std::initializer_list<const char*>>{
             {"seppia", "model", "--drafter", "ngram"},
             {"seppia", "model", "--dense", "int8"},
             {"seppia", "model", "--kv", "k8v4"},
             {"seppia", "model", "--quant", "bad=fp8"},
             {"seppia", "model", "--quant", "vision=q4_0"},
             {"seppia", "model", "--quant", "dense"},
         }) {
        SEPPIA_TEST_THROWS((void)parse_args(bad), std::exception);
    }
}

void test_multi_device_options() {
    const std::vector<int> two = parse_device_list("devices", " 0, 1 ");
    SEPPIA_TEST_EQ(two.size(), std::size_t{2});
    SEPPIA_TEST_EQ(two[0], 0);
    SEPPIA_TEST_EQ(two[1], 1);
    SEPPIA_TEST_THROWS((void)parse_device_list("devices", ""), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_device_list("devices", "0,0"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_device_list("devices", "0,"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_device_list("devices", "-1"), std::invalid_argument);
    SEPPIA_TEST_THROWS((void)parse_device_list("devices", "a"), std::invalid_argument);

    {
        Options single;
        single.device_index = 2;
        SEPPIA_TEST_EQ(resolved_devices(single).size(), std::size_t{1});
        SEPPIA_TEST_EQ(resolved_devices(single)[0], 2);
        validate_options(single);
    }
    {
        Options pp;
        pp.devices = {0, 1};
        pp.parallel = ParallelMode::pp;
        validate_options(pp);
        SEPPIA_TEST_EQ(resolved_devices(pp)[1], 1);
    }
    {
        Options pp_one;
        pp_one.parallel = ParallelMode::pp;
        SEPPIA_TEST_THROWS(validate_options(pp_one), std::invalid_argument);
        Options pp_three;
        pp_three.devices = {0, 1, 2};
        pp_three.parallel = ParallelMode::pp;
        SEPPIA_TEST_THROWS(validate_options(pp_three), std::invalid_argument);
        Options none_two;
        none_two.devices = {0, 1};
        SEPPIA_TEST_THROWS(validate_options(none_two), std::invalid_argument);
        Options tp;
        tp.devices = {0, 1};
        tp.parallel = ParallelMode::tp;
        validate_options(tp);
        Options tp_four;
        tp_four.devices = {0, 1, 2, 3};
        tp_four.parallel = ParallelMode::tp;
        validate_options(tp_four);
        Options tp_one;
        tp_one.parallel = ParallelMode::tp;
        SEPPIA_TEST_THROWS(validate_options(tp_one), std::invalid_argument);
        Options tp_three;
        tp_three.devices = {0, 1, 2};
        tp_three.parallel = ParallelMode::tp;
        SEPPIA_TEST_THROWS(validate_options(tp_three), std::invalid_argument);
        Options tp_five;
        tp_five.devices = {0, 1, 2, 3, 4};
        tp_five.parallel = ParallelMode::tp;
        SEPPIA_TEST_THROWS(validate_options(tp_five), std::invalid_argument);
    }
    {
        test::ScopedEnv e_devices("SEPPIA_DEVICES", "1,0");
        test::ScopedEnv e_parallel("SEPPIA_PARALLEL", "pp");
        test::ScopedEnv e_ar("SEPPIA_ALLREDUCE", "bounce");
        const Options opt = options_from_env();
        SEPPIA_TEST_EQ(opt.devices.size(), std::size_t{2});
        SEPPIA_TEST_EQ(opt.devices[0], 1);
        SEPPIA_TEST_CHECK(opt.parallel == ParallelMode::pp);
        SEPPIA_TEST_CHECK(opt.allreduce == AllReduceMode::bounce);
        test::ScopedEnv e_ar_direct("SEPPIA_ALLREDUCE", "direct");
        SEPPIA_TEST_CHECK(options_from_env().allreduce == AllReduceMode::direct);
        test::ScopedEnv e_bad_ar("SEPPIA_ALLREDUCE", "ring");
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
        test::ScopedEnv e_ar_ok("SEPPIA_ALLREDUCE", "auto");
        test::ScopedEnv e_bad("SEPPIA_PARALLEL", "ring");
        SEPPIA_TEST_THROWS(options_from_env(), std::invalid_argument);
    }

    auto parse_args = [](std::initializer_list<const char*> args) {
        std::vector<std::string> storage(args.begin(), args.end());
        std::vector<char*> argv;
        for (std::string& s : storage) argv.push_back(s.data());
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        ap.parse_or_throw(static_cast<int>(argv.size()), argv.data());
        return cli::build_engine_options(ap, flags);
    };
    {
        const Options opt =
            parse_args({"seppia", "model", "--devices", "0,1", "--parallel", "pp"});
        SEPPIA_TEST_EQ(opt.devices.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(opt.parallel == ParallelMode::pp);
        const Options plain = parse_args({"seppia", "model"});
        SEPPIA_TEST_CHECK(plain.devices.empty());
        SEPPIA_TEST_CHECK(plain.parallel == ParallelMode::none);
        const Options tp_opt =
            parse_args({"seppia", "model", "--parallel", "tp", "--devices", "0,1"});
        SEPPIA_TEST_EQ(tp_opt.devices.size(), std::size_t{2});
        SEPPIA_TEST_CHECK(tp_opt.parallel == ParallelMode::tp);
        const Options tp4_opt =
            parse_args({"seppia", "model", "--parallel", "tp", "--devices", "0,1,2,3"});
        SEPPIA_TEST_EQ(tp4_opt.devices.size(), std::size_t{4});
        SEPPIA_TEST_CHECK(tp4_opt.parallel == ParallelMode::tp);
        validate_options(tp4_opt);
        SEPPIA_TEST_THROWS(
            (void)parse_args({"seppia", "model", "--parallel", "tp", "--devices", "0,1,2"}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--parallel", "tp"}),
                           std::invalid_argument);
        SEPPIA_TEST_THROWS((void)parse_args({"seppia", "model", "--devices", "0,1"}),
                           std::invalid_argument);
    }
}

void test_decode_plan_monotonic() {
    constexpr int k_ctx = 1024;
    int prev_budget = k_ctx;
    for (int rem = 12; rem >= 1; --rem) {
        const int prompt_tokens = k_ctx - rem;
        const DecodePlan p = plan_decode(prompt_tokens, k_ctx, 100, 0, true);
        SEPPIA_TEST_EQ(p.budget, rem);
        SEPPIA_TEST_CHECK(p.hit_ctx_cap);
        SEPPIA_TEST_EQ(p.use_spec, rem > 1);
        SEPPIA_TEST_CHECK(p.budget < prev_budget);
        prev_budget = p.budget;

        if (p.use_spec) {
            const int rem_ctx = k_ctx - prompt_tokens;
            const int rem_gen = p.budget - 1;
            const int max_k = std::min({7, rem_ctx - 1, rem_gen - 1});
            SEPPIA_TEST_CHECK(max_k >= 0);
            SEPPIA_TEST_CHECK(prompt_tokens + max_k + 1 <= k_ctx);
        }
    }

    const DecodePlan exact = plan_decode(k_ctx - 9, k_ctx, 9, 0, true);
    SEPPIA_TEST_EQ(exact.budget, 9);
    SEPPIA_TEST_CHECK(!exact.hit_ctx_cap);
    SEPPIA_TEST_CHECK(exact.use_spec);

    const DecodePlan forced = plan_decode(64, k_ctx, 32, 5, true);
    SEPPIA_TEST_EQ(forced.budget, 5);
    SEPPIA_TEST_CHECK(!forced.hit_ctx_cap);
    SEPPIA_TEST_CHECK(forced.use_spec);

    const DecodePlan forced_one = plan_decode(64, k_ctx, 32, 1, true);
    SEPPIA_TEST_EQ(forced_one.budget, 1);
    SEPPIA_TEST_CHECK(!forced_one.use_spec);

    const DecodePlan zero = plan_decode(64, k_ctx, 0, 0, true);
    SEPPIA_TEST_EQ(zero.budget, 0);
    SEPPIA_TEST_CHECK(!zero.hit_ctx_cap);
    SEPPIA_TEST_CHECK(!zero.use_spec);
}

void test_qwen4_resolve_options_seal4_default() {
    const test::TempDir dir("seppia_qwen4_opt_seal4");
    {
        std::ofstream f(dir.path() / "config.json");
        f << R"({"model_type":"qwen4","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32})";
    }
    const gpu::Facts f4090 = make_4090_facts();
    Options auto_opt{};
    auto_opt.model_path = dir.path();
    SEPPIA_TEST_CHECK(resolve_options(auto_opt, f4090).profile.precision.kv == kv::Format::seal4);

    Options explicit_bf16 = auto_opt;
    explicit_bf16.overrides.kv = kv::Format::bf16;
    SEPPIA_TEST_CHECK(resolve_options(explicit_bf16, f4090).profile.precision.kv ==
                      kv::Format::bf16);

    Options preset_none = auto_opt;
    preset_none.preset = gpu::Preset::none;
    SEPPIA_TEST_CHECK(resolve_options(preset_none, f4090).profile.precision.kv == kv::Format::fp8);
}

int main() {
    return seppia::test::run("engine_options", [] {
        test_ctx_and_budget_parsers();
        test_env_parsing();
        test_validation_and_resolve();
        test_cli_quant_flags();
        test_multi_device_options();
        test_decode_plan_monotonic();
        test_qwen4_resolve_options_seal4_default();
    });
}
