#include "models/common/dflash2.h"
#ifdef SEPPIA_HAS_CUDA
#include "kernels/dense/dense.h"
#endif
#include "seppia/draft.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;

constexpr const char* k_qwen4_dflash2_json = R"({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "rope_theta": 10000000,
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default"
  },
  "attention_sink_bias": false,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16"
})";

constexpr const char* k_inkling_dflash2_json = R"({
  "architectures": ["DFlash2DraftModel"],
  "attention_bias": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]
  },
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})";

void test_enum_and_config() {
    static_assert(draft::name_of(draft::Kind::dflash2) == "dflash2");
    static_assert(draft::parse("dflash2") == draft::Kind::dflash2);

    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    SEPPIA_TEST_EQ(cfg.hidden_size, 2304);
    SEPPIA_TEST_EQ(cfg.intermediate_size, 6912);
    SEPPIA_TEST_EQ(cfg.num_layers, 5);
    SEPPIA_TEST_EQ(cfg.num_attention_heads, 32);
    SEPPIA_TEST_EQ(cfg.num_kv_heads, 8);
    SEPPIA_TEST_EQ(cfg.head_dim, 128);
    SEPPIA_TEST_EQ(cfg.vocab_size, 201024);
    SEPPIA_TEST_EQ(cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(!cfg.is_causal);
    SEPPIA_TEST_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
    SEPPIA_TEST_NEAR(cfg.rope_theta, 10000.0, 1e-6);
    SEPPIA_TEST_EQ(cfg.block_size, 8);
    SEPPIA_TEST_EQ(cfg.num_draft_tokens(), 7);
    SEPPIA_TEST_EQ(cfg.mask_token_id, 200056);
    SEPPIA_TEST_EQ(cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(cfg.conv_num_groups(), 144);
    SEPPIA_TEST_EQ(cfg.conv_proj_out(), 576);
    SEPPIA_TEST_EQ(cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(cfg.final_logit_softcapping, 30.0, 1e-6);
    SEPPIA_TEST_CHECK(cfg.softcap_mode == SoftcapMode::after_correction);
    SEPPIA_TEST_EQ(cfg.num_taps(), 4);
    SEPPIA_TEST_EQ(cfg.effective_ring_slots(65536), 2048);

    if (const char* env_dir = std::getenv("SEPPIA_TEST_INKLING_DFLASH2_DIR");
        env_dir != nullptr && env_dir[0] != '\0') {
        const std::filesystem::path real_dir(env_dir);
        if (std::filesystem::exists(real_dir / "config.json")) {
            SEPPIA_TEST_CHECK(is_dflash2_checkpoint(real_dir));
            SEPPIA_TEST_CHECK(is_dflash2_checkpoint(real_dir / "config.json"));
            const Config disk_cfg = load_config(real_dir);
            SEPPIA_TEST_EQ(disk_cfg.hidden_size, 2304);
            SEPPIA_TEST_EQ(disk_cfg.num_layers, 5);
            SEPPIA_TEST_EQ(disk_cfg.mask_token_id, 200056);
            SEPPIA_TEST_CHECK(disk_cfg.softcap_mode == SoftcapMode::after_correction);
        }
    }

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    SEPPIA_TEST_EQ(q4_cfg.hidden_size, 2048);
    SEPPIA_TEST_EQ(q4_cfg.intermediate_size, 6144);
    SEPPIA_TEST_EQ(q4_cfg.num_layers, 5);
    SEPPIA_TEST_EQ(q4_cfg.num_attention_heads, 16);
    SEPPIA_TEST_EQ(q4_cfg.num_kv_heads, 2);
    SEPPIA_TEST_EQ(q4_cfg.head_dim, 128);
    SEPPIA_TEST_EQ(q4_cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(q4_cfg.sliding_window, 2048);
    SEPPIA_TEST_CHECK(q4_cfg.use_sliding_window);
    SEPPIA_TEST_CHECK(q4_cfg.is_causal);
    SEPPIA_TEST_NEAR(q4_cfg.rope_theta, 1e7, 1.0);
    SEPPIA_TEST_EQ(q4_cfg.block_size, 8);
    SEPPIA_TEST_EQ(q4_cfg.mask_token_id, 248077);
    SEPPIA_TEST_EQ(q4_cfg.conv_kernel_size, 2);
    SEPPIA_TEST_EQ(q4_cfg.conv_group_size, 16);
    SEPPIA_TEST_EQ(q4_cfg.conv_proj_out(), 512);
    SEPPIA_TEST_EQ(q4_cfg.selector_rank, 256);
    SEPPIA_TEST_EQ(q4_cfg.selector_top_k, 16);
    SEPPIA_TEST_NEAR(q4_cfg.final_logit_softcapping, 0.0, 1e-6);
    SEPPIA_TEST_EQ(q4_cfg.num_taps(), 5);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[0], 19);
    SEPPIA_TEST_EQ(q4_cfg.target_layer_ids[4], 35);

    if (const char* env_q4_dir = std::getenv("SEPPIA_TEST_QWEN4_DFLASH2_DIR");
        env_q4_dir != nullptr && env_q4_dir[0] != '\0') {
        const std::filesystem::path q4_dir(env_q4_dir);
        if (std::filesystem::exists(q4_dir / "config.json")) {
            SEPPIA_TEST_CHECK(is_dflash2_checkpoint(q4_dir));
            const Config disk_q4 = load_config(q4_dir);
            SEPPIA_TEST_EQ(disk_q4.hidden_size, 2048);
            SEPPIA_TEST_EQ(disk_q4.intermediate_size, 6144);
            SEPPIA_TEST_EQ(disk_q4.vocab_size, 248320);
            SEPPIA_TEST_EQ(disk_q4.mask_token_id, 248077);
            SEPPIA_TEST_CHECK(disk_q4.is_causal);
            SEPPIA_TEST_NEAR(disk_q4.final_logit_softcapping, 0.0, 1e-6);
            SEPPIA_TEST_EQ(disk_q4.num_taps(), 5);
            SEPPIA_TEST_EQ(disk_q4.target_layer_ids[0], 19);
            SEPPIA_TEST_EQ(disk_q4.target_layer_ids[4], 35);
        }
    }
}

void test_settings_resolution() {
    const draft::Settings def{};
    SEPPIA_TEST_NEAR(resolve_min_confidence(def), dflash2::k_default_min_confidence, 1e-6);
    SEPPIA_TEST_EQ(def.max_tokens, 7);

    draft::Settings exp_default{};
    exp_default.min_confidence = 0.8f;
    exp_default.min_confidence_explicit = true;
    SEPPIA_TEST_NEAR(resolve_min_confidence(exp_default), 0.8f, 1e-6);

    draft::Settings exp_zero{};
    exp_zero.min_confidence = 0.0f;
    exp_zero.min_confidence_explicit = true;
    SEPPIA_TEST_NEAR(resolve_min_confidence(exp_zero), 0.0f, 1e-6);

    draft::Settings exp_mid{};
    exp_mid.min_confidence = 0.35f;
    exp_mid.min_confidence_explicit = true;
    SEPPIA_TEST_NEAR(resolve_min_confidence(exp_mid), 0.35f, 1e-6);

    draft::Settings prog{};
    prog.min_confidence = 0.45f;
    prog.min_confidence_explicit = false;
    SEPPIA_TEST_NEAR(resolve_min_confidence(prog), 0.45f, 1e-6);
}

void test_checkpoint_detection() {
    test::TempDir tmp("dflash2_detect");
    const std::filesystem::path df_dir = tmp.path() / "df";
    const std::filesystem::path other_dir = tmp.path() / "other";
    std::filesystem::create_directories(df_dir);
    std::filesystem::create_directories(other_dir);

    {
        std::ofstream out(df_dir / "config.json");
        out << k_inkling_dflash2_json;
    }
    {
        std::ofstream out(other_dir / "config.json");
        out << R"({"architectures":["Inkling2ForCausalLM"],"hidden_size":2304})";
    }
    {
        std::ofstream out(tmp.path() / "mtp.safetensors");
        out << "stub";
    }

    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir));
    SEPPIA_TEST_CHECK(is_dflash2_checkpoint(df_dir / "config.json"));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(other_dir));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.path() / "mtp.safetensors"));
    SEPPIA_TEST_CHECK(!is_dflash2_checkpoint(tmp.path() / "nonexistent"));
}

class FallbackBatchDrafter final : public draft::Drafter {
  public:
    struct Call {
        bool is_finish = false;
        int slot = -1;
        int pos = -1;
        std::size_t tok_count = 0;
        float temp = 0.0f;
        uint64_t seed = 0;
    };

    std::vector<Call> calls;

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 1u; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    bool supports_multi_slot() const noexcept override { return true; }
    int num_slots() const noexcept override { return 4; }
    void configure_slots(int, Stream) override {}
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

    draft::Proposal advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                 const int32_t*, const uint16_t*, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream) override {
        calls.push_back(Call{false, slot, first_verified_pos, verified_tokens.size(), temperature,
                             seed});
        return {};
    }

    void finish_round_slot(int slot, std::span<const int32_t> accepted_tokens, const int32_t*,
                           const uint16_t*, int first_accepted_pos, Stream) override {
        calls.push_back(Call{true, slot, first_accepted_pos, accepted_tokens.size(), 0.0f, 0u});
    }
};

void test_batch_advance_default_fallback() {
    FallbackBatchDrafter d;
    const std::array<int32_t, 3> t0{10, 11, 12};
    const std::array<int32_t, 1> t1{20};
    const std::array<int32_t, 2> t2{30, 31};
    const std::array<draft::BatchAdvanceReq, 3> reqs{{
        {0, t0, nullptr, nullptr, 5, 0.7f, 42u, false},
        {1, t1, nullptr, nullptr, 9, 0.0f, 0u, true},
        {2, t2, nullptr, nullptr, 13, 0.0f, 0u, true},
    }};
    d.advance_batch(reqs, nullptr);
    SEPPIA_TEST_EQ(d.calls.size(), std::size_t{3});
    SEPPIA_TEST_CHECK(!d.calls[0].is_finish);
    SEPPIA_TEST_EQ(d.calls[0].slot, 0);
    SEPPIA_TEST_EQ(d.calls[0].pos, 5);
    SEPPIA_TEST_EQ(d.calls[0].tok_count, std::size_t{3});
    SEPPIA_TEST_NEAR(d.calls[0].temp, 0.7f, 1e-6);
    SEPPIA_TEST_EQ(d.calls[0].seed, uint64_t{42});

    SEPPIA_TEST_CHECK(d.calls[1].is_finish);
    SEPPIA_TEST_EQ(d.calls[1].slot, 1);
    SEPPIA_TEST_EQ(d.calls[1].pos, 9);
    SEPPIA_TEST_EQ(d.calls[1].tok_count, std::size_t{0});

    SEPPIA_TEST_CHECK(d.calls[2].is_finish);
    SEPPIA_TEST_EQ(d.calls[2].slot, 2);
    SEPPIA_TEST_EQ(d.calls[2].pos, 13);
    SEPPIA_TEST_EQ(d.calls[2].tok_count, std::size_t{1});
}

#ifdef SEPPIA_HAS_CUDA
void test_nn_ctx_measure_sizing() {
    const Config cfg = parse_config_json(k_inkling_dflash2_json);
    const std::size_t draft_bf16 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::bf16, 200064);
    const std::size_t draft_int8 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int8, 200064);
    const std::size_t draft_int4 =
        measure_draft_scratch_bytes(cfg, weights::DenseFormat::int4, 200064);
    const std::size_t commit_bf16 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t commit_int8 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    const std::size_t commit_int4 =
        measure_commit_scratch_bytes(cfg, weights::DenseFormat::int4, k_ctx_chunk_rows);

    SEPPIA_TEST_CHECK(draft_bf16 > (256u << 10) && draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(draft_int8 == draft_bf16);
    SEPPIA_TEST_CHECK(draft_int4 <= draft_bf16);
    SEPPIA_TEST_CHECK(commit_int4 >= commit_bf16 && commit_int4 < (128u << 20));
    SEPPIA_TEST_CHECK(commit_bf16 > (4u << 20) && commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(commit_int8 >= commit_bf16 && commit_int8 < (128u << 20));
    SEPPIA_TEST_EQ(draft_bf16 % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(commit_int8 % 256u, std::size_t{0});

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_o{nullptr, nullptr, nullptr, nullptr, 2304, 4096, 0, fmt};
        const weights::Dense w_d{nullptr, nullptr, nullptr, nullptr, 2304, 6912, 0, fmt};
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 200064, 2304, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_o, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_d, 8));
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_o, 7, 16));
        SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_h, 9, 16));
    }
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(200064),
                   seppia::kernels::dense::k_gemv_topk_max_blocks);
    SEPPIA_TEST_EQ(seppia::kernels::dense::gemv_topk_blocks(100), 2);

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const std::size_t q4_draft_bf16 =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, 248320,
                                    weights::DenseFormat::bf16);
    const std::size_t q4_draft_q6k =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, 248320,
                                    weights::DenseFormat::q6_k);
    const std::size_t q4_commit_bf16 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, k_ctx_chunk_rows);
    const std::size_t q4_commit_int8 =
        measure_commit_scratch_bytes(q4_cfg, weights::DenseFormat::int8, k_ctx_chunk_rows);
    SEPPIA_TEST_CHECK(q4_draft_bf16 > (256u << 10) && q4_draft_bf16 < (8u << 20));
    SEPPIA_TEST_CHECK(q4_draft_q6k > (256u << 10) && q4_draft_q6k < (4u << 20));
    SEPPIA_TEST_CHECK(q4_commit_bf16 > (4u << 20) && q4_commit_bf16 < (64u << 20));
    SEPPIA_TEST_CHECK(q4_commit_int8 >= q4_commit_bf16 && q4_commit_int8 < (128u << 20));

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                                     weights::DenseFormat::int8}) {
        const weights::Dense w_h{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0, fmt};
        SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_h, 7, 16));
    }
    const weights::Dense w_q6k{nullptr, nullptr, nullptr, nullptr, 248320, 2048, 0,
                               weights::DenseFormat::q6_k};
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q6k_lm_head_topk(w_q6k, 7, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv(w_q6k, 7));
    const weights::Dense w_i4{nullptr, nullptr, nullptr, nullptr, 2048, 10240, 128,
                              weights::DenseFormat::int4};
    const weights::Dense w_i4_g32{nullptr, nullptr, nullptr, nullptr, 12288, 2048, 32,
                                  weights::DenseFormat::int4};
    const weights::Dense w_i4_odd{nullptr, nullptr, nullptr, nullptr, 1025, 2048, 32,
                                  weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 8));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4, 64));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv(w_i4, 65));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4_g32, 8));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv(w_i4_g32, 64));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_i4_g32, 8));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_gemv_swiglu(w_i4_g32, 64));
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_int4_gemv_swiglu(w_i4_odd, 8));

    const std::size_t small_bf16 =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::bf16, 256);
    const std::size_t small_int4 =
        measure_draft_scratch_bytes(q4_cfg, weights::DenseFormat::int4, 256);
    SEPPIA_TEST_CHECK(small_int4 < small_bf16);

    for (weights::DenseFormat fmt : {weights::DenseFormat::bf16, weights::DenseFormat::int8,
                                     weights::DenseFormat::q8_0, weights::DenseFormat::q6_k,
                                     weights::DenseFormat::q4_k, weights::DenseFormat::mxfp4}) {
        const int grp = (fmt == weights::DenseFormat::q8_0) ? 32 : 0;
        const weights::Dense wh{nullptr, nullptr, nullptr, nullptr, 248320, 2048, grp, fmt};
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_compact_q4_head(wh));
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(wh, 7, 16));
        SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(wh, 28, 16));
        SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(wh, 65, 16));
        SEPPIA_TEST_CHECK(!dflash2::kernels::supports_q4_lm_head_topk(wh, 7, 33));
    }
    const int32_t dummy_map = 0;
    const weights::Dense wh_mapped{nullptr, nullptr, nullptr, &dummy_map, 248320, 2048, 0,
                                   weights::DenseFormat::bf16};
    SEPPIA_TEST_CHECK(!dflash2::kernels::supports_compact_q4_head(wh_mapped));
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_q4_lm_head_topk(wh_mapped, 7, 16));

    const std::size_t q4_draft_compact = measure_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::int4, 248320, weights::DenseFormat::q8_0, true);
    const std::size_t q4_bat_draft_compact = measure_batched_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::int4, 248320, weights::DenseFormat::q8_0,
        k_max_draft_wave_slots, 0, true);
    const std::size_t q4_bat_draft_q6k = measure_batched_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::int4, 248320, weights::DenseFormat::q6_k,
        k_max_draft_wave_slots);
    const std::size_t q4_bat_commit_int4 = measure_batched_commit_scratch_bytes(
        q4_cfg, weights::DenseFormat::int4, k_max_batch_commit_rows);
    const std::size_t q4_bat_draft_bf16 = measure_batched_draft_scratch_bytes(
        q4_cfg, weights::DenseFormat::bf16, 248320, weights::DenseFormat::bf16,
        k_max_draft_wave_slots);
    SEPPIA_TEST_CHECK(q4_draft_compact > (256u << 10) && q4_draft_compact < (4u << 20));
    SEPPIA_TEST_CHECK(q4_bat_draft_compact > (512u << 10) &&
                      q4_bat_draft_compact < q4_bat_draft_q6k);
    SEPPIA_TEST_EQ(q4_draft_compact % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(q4_bat_draft_compact % 256u, std::size_t{0});
    SEPPIA_TEST_CHECK(q4_bat_draft_q6k > (20u << 20) && q4_bat_draft_q6k < (48u << 20));
    SEPPIA_TEST_CHECK(q4_bat_draft_bf16 >= q4_draft_bf16 && q4_bat_draft_bf16 < (48u << 20));
    SEPPIA_TEST_CHECK(q4_bat_commit_int4 > (1u << 20) && q4_bat_commit_int4 < (32u << 20));
    SEPPIA_TEST_EQ(q4_bat_draft_q6k % 256u, std::size_t{0});
    SEPPIA_TEST_EQ(q4_bat_commit_int4 % 256u, std::size_t{0});
    SEPPIA_TEST_CHECK(q4_bat_draft_q6k <= q4_commit_int8);
}
#endif

void test_shortlist_and_q4_planning() {
    const ShortlistTierPlan q4_plan = plan_shortlist_tiers(248320, 16);
    SEPPIA_TEST_EQ(q4_plan.count, 4);
    SEPPIA_TEST_EQ(q4_plan.vocabs[0], 32768);
    SEPPIA_TEST_EQ(q4_plan.vocabs[1], 65536);
    SEPPIA_TEST_EQ(q4_plan.vocabs[2], 155648);
    SEPPIA_TEST_EQ(q4_plan.vocabs[3], 248320);

    const ShortlistTierPlan ink_plan = plan_shortlist_tiers(201024, 16);
    SEPPIA_TEST_EQ(ink_plan.count, 4);
    SEPPIA_TEST_EQ(ink_plan.vocabs[0], 32768);
    SEPPIA_TEST_EQ(ink_plan.vocabs[1], 65536);
    SEPPIA_TEST_EQ(ink_plan.vocabs[2], 131072);
    SEPPIA_TEST_EQ(ink_plan.vocabs[3], 201024);

    const ShortlistTierPlan exact_plan = plan_shortlist_tiers(32768, 16);
    SEPPIA_TEST_EQ(exact_plan.count, 1);
    SEPPIA_TEST_EQ(exact_plan.vocabs[0], 32768);

    const ShortlistTierPlan small_plan = plan_shortlist_tiers(256, 16);
    SEPPIA_TEST_EQ(small_plan.count, 1);
    SEPPIA_TEST_EQ(small_plan.vocabs[0], 256);

    const ShortlistTierPlan empty_plan = plan_shortlist_tiers(0, 16);
    SEPPIA_TEST_EQ(empty_plan.count, 0);

    SEPPIA_TEST_EQ(q4_lm_head_bytes(32768, 2048), std::size_t{2048} * 64u * k_q4_tile_bytes);
    SEPPIA_TEST_EQ(q4_lm_head_bytes(17, 2048), std::size_t{2} * 64u * k_q4_tile_bytes);
    SEPPIA_TEST_EQ(q4_lm_head_bytes(0, 2048), std::size_t{0});
    SEPPIA_TEST_EQ(q4_lm_head_bytes(32, 30), std::size_t{0});

    SEPPIA_TEST_EQ(q4_topk_blocks(0), 0);
    SEPPIA_TEST_EQ(q4_topk_blocks(16), 1);
    SEPPIA_TEST_EQ(q4_topk_blocks(17), 2);
    SEPPIA_TEST_EQ(q4_topk_blocks(32768), k_q4_topk_max_blocks);

    SEPPIA_TEST_EQ(q4_hot_tail_blocks(0), 0);
    SEPPIA_TEST_EQ(q4_hot_tail_blocks(4), 1);
    SEPPIA_TEST_EQ(q4_hot_tail_blocks(5), 2);
    SEPPIA_TEST_EQ(q4_hot_tail_blocks(512), 128);
    SEPPIA_TEST_EQ(q4_hot_tail_blocks(1024), 128);

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const std::size_t t0_bytes = q4_lm_head_bytes(32768, 2048);
    SEPPIA_TEST_CHECK(should_build_compact_q4(64u * k_gib, 4u * k_gib, t0_bytes));
    const std::size_t exact_fit = k_gib + t0_bytes + k_compact_q4_vram_headroom_bytes;
    SEPPIA_TEST_CHECK(should_build_compact_q4(exact_fit, k_gib, t0_bytes));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(exact_fit - 1u, k_gib, t0_bytes));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(64u * k_gib, 4u * k_gib, 0u));
    SEPPIA_TEST_CHECK(!should_build_compact_q4(k_gib, 2u * k_gib, t0_bytes));
}

void test_codebook_auto_vram_policy() {
    const CodebookLayout bf16 = plan_codebook_layout(248320, 256, weights::DenseFormat::bf16);
    const CodebookLayout i8 = plan_codebook_layout(248320, 256, weights::DenseFormat::int8);
    const CodebookLayout i4 = plan_codebook_layout(248320, 256, weights::DenseFormat::int4);
    SEPPIA_TEST_EQ(bf16.scale_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(bf16.data_bytes, std::size_t{248320} * 256u * 2u);
    SEPPIA_TEST_EQ(bf16.pred_data_off_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(bf16.succ_data_off_bytes % k_slot_align, std::size_t{0});
    SEPPIA_TEST_CHECK(bf16.succ_data_off_bytes >= bf16.data_bytes);

    SEPPIA_TEST_EQ(i8.data_bytes, std::size_t{248320} * 256u);
    SEPPIA_TEST_EQ(i8.scale_bytes, std::size_t{248320} * sizeof(float));
    SEPPIA_TEST_EQ(i8.pred_scale_off_bytes % k_slot_align, std::size_t{0});
    SEPPIA_TEST_EQ(i8.succ_scale_off_bytes % k_slot_align, std::size_t{0});

    SEPPIA_TEST_EQ(i4.data_bytes, std::size_t{248320} * 128u);
    SEPPIA_TEST_EQ(i4.scale_bytes, std::size_t{248320} * 2u * sizeof(uint16_t));
    SEPPIA_TEST_CHECK(i4.total_bytes < i8.total_bytes && i8.total_bytes < bf16.total_bytes);

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const std::size_t base = 400u << 20;
    const std::size_t cb = i4.total_bytes;
    SEPPIA_TEST_CHECK(should_use_host_codebooks(true, 64u * k_gib, 0u, base, cb));
    SEPPIA_TEST_CHECK(!should_use_host_codebooks(false, 0u, k_gib, base, cb));
    SEPPIA_TEST_CHECK(!should_use_host_codebooks(std::nullopt, 20u * k_gib, k_gib, base, cb));
    const std::size_t exact = k_gib + base + cb + k_codebook_vram_headroom_bytes;
    SEPPIA_TEST_CHECK(!should_use_host_codebooks(std::nullopt, exact, k_gib, base, cb));
    SEPPIA_TEST_CHECK(should_use_host_codebooks(std::nullopt, exact - 1u, k_gib, base, cb));
    SEPPIA_TEST_CHECK(should_use_host_codebooks(std::nullopt, k_gib / 2u, k_gib, base, cb));
    SEPPIA_TEST_CHECK(!should_use_host_codebooks(std::nullopt, 0u, k_gib, base, 0u));

    const Config q4_cfg = parse_config_json(k_qwen4_dflash2_json);
    const std::size_t with_cb =
        estimate_dflash2_vram_bytes(q4_cfg, weights::DenseFormat::int4, 8192, false, 1);
    const std::size_t without_cb =
        estimate_dflash2_vram_bytes(q4_cfg, weights::DenseFormat::int4, 8192, true, 1);
    SEPPIA_TEST_EQ(with_cb - without_cb, i4.total_bytes);
}

void test_tree_spec_host_invariants() {
    static_assert(sizeof(TreeSpec) == 912u);
    static_assert(alignof(TreeSpec) == 16u);
    SEPPIA_TEST_EQ(offsetof(TreeSpec, attn_mask), std::size_t{0});
    SEPPIA_TEST_EQ(offsetof(TreeSpec, tokens), std::size_t{512});
    SEPPIA_TEST_EQ(offsetof(TreeSpec, parent), std::size_t{768});
    SEPPIA_TEST_EQ(offsetof(TreeSpec, depth), std::size_t{832});
    SEPPIA_TEST_EQ(offsetof(TreeSpec, count), std::size_t{896});
    SEPPIA_TEST_EQ(offsetof(TreeSpec, max_depth), std::size_t{900});

    for (int n : {1, 5, 8, 16}) {
        std::vector<int32_t> toks(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) toks[static_cast<std::size_t>(i)] = 100 + i * 7;
        const TreeSpec ts = make_linear_tree_spec(n, toks);
        SEPPIA_TEST_CHECK(validate_tree_spec(ts));
        SEPPIA_TEST_EQ(ts.count, n);
        SEPPIA_TEST_EQ(ts.max_depth, n - 1);
        SEPPIA_TEST_EQ(ts.parent[0], int8_t{-1});
        SEPPIA_TEST_EQ(ts.depth[0], int8_t{0});
        for (int i = 0; i < n; ++i) {
            SEPPIA_TEST_EQ(ts.tokens[i], toks[static_cast<std::size_t>(i)]);
            SEPPIA_TEST_EQ(ts.attn_mask[i], prefix_bitmask_u64(i + 1));
        }
        for (int i = n; i < k_max_tree_nodes; ++i) {
            SEPPIA_TEST_EQ(ts.parent[i], int8_t{-1});
            SEPPIA_TEST_EQ(ts.attn_mask[i], uint64_t{0});
        }
    }

    const TreeSpec base = make_linear_tree_spec(8);
    {
        TreeSpec bad = base;
        bad.count = 0;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.count = k_max_tree_nodes + 1;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.parent[0] = 0;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.parent[3] = 3;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.depth[3] = 5;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.attn_mask[3] ^= 1ULL;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.max_depth = 2;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.parent[8] = 0;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
    {
        TreeSpec bad = base;
        bad.attn_mask[8] = 1ULL;
        SEPPIA_TEST_CHECK(!validate_tree_spec(bad));
    }
}

}

int main() {
    return seppia::test::run("models_dflash2", [] {
        test_enum_and_config();
        test_settings_resolution();
        test_checkpoint_detection();
        test_batch_advance_default_fallback();
        test_shortlist_and_q4_planning();
        test_codebook_auto_vram_policy();
        test_tree_spec_host_invariants();
#ifdef SEPPIA_HAS_CUDA
        test_nn_ctx_measure_sizing();
#endif
    });
}
