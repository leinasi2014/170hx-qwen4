#include "core/host/os.h"
#include "models/common/registry.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
namespace q4 = seppia::models::qwen4;

void write_u32(std::vector<std::byte>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_u64(std::vector<std::byte>& buf, uint64_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_f32(std::vector<std::byte>& buf, float v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
}

void write_gguf_str(std::vector<std::byte>& buf, std::string_view s) {
    write_u64(buf, static_cast<uint64_t>(s.size()));
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    buf.insert(buf.end(), p, p + s.size());
}

void write_kv_str(std::vector<std::byte>& buf, std::string_view k, std::string_view v) {
    write_gguf_str(buf, k);
    write_u32(buf, 8u);
    write_gguf_str(buf, v);
}

void write_kv_u32(std::vector<std::byte>& buf, std::string_view k, uint32_t v) {
    write_gguf_str(buf, k);
    write_u32(buf, 4u);
    write_u32(buf, v);
}

void write_kv_f32(std::vector<std::byte>& buf, std::string_view k, float v) {
    write_gguf_str(buf, k);
    write_u32(buf, 6u);
    write_f32(buf, v);
}

void write_kv_u32_arr(std::vector<std::byte>& buf, std::string_view k,
                      std::span<const uint32_t> vals) {
    write_gguf_str(buf, k);
    write_u32(buf, 9u);
    write_u32(buf, 4u);
    write_u64(buf, static_cast<uint64_t>(vals.size()));
    for (uint32_t v : vals) write_u32(buf, v);
}

void write_kv_u64_arr(std::vector<std::byte>& buf, std::string_view k,
                      std::span<const uint64_t> vals) {
    write_gguf_str(buf, k);
    write_u32(buf, 9u);
    write_u32(buf, 10u);
    write_u64(buf, static_cast<uint64_t>(vals.size()));
    for (uint64_t v : vals) write_u64(buf, v);
}

void write_kv_i64_arr(std::vector<std::byte>& buf, std::string_view k,
                      std::span<const int64_t> vals) {
    write_gguf_str(buf, k);
    write_u32(buf, 9u);
    write_u32(buf, 11u);
    write_u64(buf, static_cast<uint64_t>(vals.size()));
    for (int64_t v : vals) write_u64(buf, static_cast<uint64_t>(v));
}

void write_ple_meta_gguf(const std::filesystem::path& path, std::span<const uint64_t> offs,
                         std::span<const uint64_t> vocs, bool signed_i64 = false) {
    std::vector<std::byte> buf;
    const char magic[5] = "GGUF";
    buf.insert(buf.end(), reinterpret_cast<const std::byte*>(magic),
               reinterpret_cast<const std::byte*>(magic) + 4);
    write_u32(buf, 3u);
    write_u64(buf, 0u);
    write_u64(buf, 3u);

    write_kv_str(buf, "general.architecture", "qwen4exp");
    if (signed_i64) {
        std::vector<int64_t> ioffs(offs.size()), ivocs(vocs.size());
        for (std::size_t i = 0; i < offs.size(); ++i) ioffs[i] = static_cast<int64_t>(offs[i]);
        for (std::size_t i = 0; i < vocs.size(); ++i) ivocs[i] = static_cast<int64_t>(vocs[i]);
        write_kv_i64_arr(buf, "qwen4exp.ple.head_offsets", ioffs);
        write_kv_i64_arr(buf, "qwen4exp.ple.head_vocab_sizes", ivocs);
    } else {
        write_kv_u64_arr(buf, "qwen4exp.ple.head_offsets", offs);
        write_kv_u64_arr(buf, "qwen4exp.ple.head_vocab_sizes", vocs);
    }

    while ((buf.size() % 32) != 0) buf.push_back(std::byte{0});
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void write_synthetic_qwen4_gguf(const std::filesystem::path& path) {
    std::vector<std::byte> buf;
    const char magic[5] = "GGUF";
    buf.insert(buf.end(), reinterpret_cast<const std::byte*>(magic),
               reinterpret_cast<const std::byte*>(magic) + 4);
    write_u32(buf, 3u);
    write_u64(buf, 0u);
    write_u64(buf, 27u);

    write_kv_str(buf, "general.architecture", "qwen4exp");
    write_kv_u32(buf, "qwen4exp.embedding_length", 2048);
    write_kv_u32(buf, "qwen4exp.block_count", 40);
    write_kv_u32(buf, "qwen4exp.attention.head_count", 16);
    write_kv_u32(buf, "qwen4exp.attention.head_count_kv", 2);
    write_kv_u32(buf, "qwen4exp.attention.key_length", 256);
    write_kv_u32(buf, "qwen4exp.expert_feed_forward_length", 512);
    write_kv_u32(buf, "qwen4exp.expert_shared_feed_forward_length", 512);
    write_kv_u32(buf, "qwen4exp.expert_count", 256);
    write_kv_u32(buf, "qwen4exp.expert_used_count", 8);
    write_kv_u32(buf, "qwen4exp.vocab_size", 248320);
    write_kv_u32(buf, "qwen4exp.rope.dimension_count", 64);
    write_kv_f32(buf, "qwen4exp.rope.freq_base", 10000000.0f);
    write_kv_f32(buf, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    write_kv_u32(buf, "qwen4exp.full_attention_interval", 4);
    write_kv_u32(buf, "qwen4exp.hyper_connection.count", 4);
    write_kv_u32(buf, "qwen4exp.hyper_connection.low_rank", 256);
    write_kv_u32(buf, "qwen4exp.ssm.group_count", 16);
    write_kv_u32(buf, "qwen4exp.ssm.time_step_rank", 32);
    write_kv_u32(buf, "qwen4exp.ssm.state_size", 128);
    write_kv_u32(buf, "qwen4exp.ssm.conv_kernel", 4);
    write_kv_u32(buf, "qwen4exp.attention.indexer.head_count", 4);
    write_kv_u32(buf, "qwen4exp.attention.indexer.key_length", 128);
    write_kv_u32(buf, "qwen4exp.attention.indexer.top_k", 2048);
    const std::array<uint32_t, 4> cr{0, 0, 0, 4};
    write_kv_u32_arr(buf, "qwen4exp.attention.compress_ratios", cr);
    const std::array<uint32_t, 1> ple_l{1};
    write_kv_u32_arr(buf, "qwen4exp.ple.layers", ple_l);
    write_kv_u32(buf, "qwen4exp.embedding_length_per_layer_input", 128);

    while ((buf.size() % 32) != 0) buf.push_back(std::byte{0});
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void verify_qwen4_config(const ModelConfig& cfg) {
    SEPPIA_TEST_EQ(cfg.hidden, 2048);
    SEPPIA_TEST_EQ(cfg.num_layers, 40);
    SEPPIA_TEST_EQ(cfg.full_visits, 10);
    SEPPIA_TEST_EQ(cfg.q_heads, 16);
    SEPPIA_TEST_EQ(cfg.kv_heads, 2);
    SEPPIA_TEST_EQ(cfg.head_dim, 256);
    SEPPIA_TEST_EQ(cfg.rotary_dim, 64);
    SEPPIA_TEST_EQ(cfg.inter_size, 512);
    SEPPIA_TEST_EQ(cfg.shared_inter_size, 512);
    SEPPIA_TEST_EQ(cfg.experts, 256);
    SEPPIA_TEST_EQ(cfg.top_k, 8);
    SEPPIA_TEST_EQ(cfg.vocab_size, 248320);
    SEPPIA_TEST_EQ(cfg.hc_count, 4);
    SEPPIA_TEST_EQ(cfg.hc_lowrank, 256);
    SEPPIA_TEST_EQ(cfg.full_attn_interval, 4);
    SEPPIA_TEST_EQ(cfg.gdn_k_heads, 16);
    SEPPIA_TEST_EQ(cfg.gdn_v_heads, 32);
    SEPPIA_TEST_EQ(cfg.gdn_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.gdn_conv_k, 4);
    SEPPIA_TEST_EQ(cfg.indexer_q_heads, 4);
    SEPPIA_TEST_EQ(cfg.indexer_head_dim, 128);
    SEPPIA_TEST_EQ(cfg.indexer_budget, 2048);
    SEPPIA_TEST_EQ(cfg.indexer_compress_ratio, 4);
    SEPPIA_TEST_EQ(cfg.ple_layer_idx, 1);
    SEPPIA_TEST_EQ(cfg.ple_embed_dim, 2048);
    SEPPIA_TEST_EQ(cfg.ple_ngram_size, 3);
    SEPPIA_TEST_EQ(cfg.ple_heads_per_ngram, 8);
    SEPPIA_TEST_EQ(cfg.ple_conv_k, 4);
    SEPPIA_TEST_CHECK(cfg.rope_theta > 9999000.0f && cfg.rope_theta < 10001000.0f);
    SEPPIA_TEST_CHECK(cfg.rms_norm_eps > 0.9e-6f && cfg.rms_norm_eps < 1.1e-6f);
}

void test_classify_and_detect() {
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4_moe_text") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4moe") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("qwen4exp") == models::ArchFamily::qwen4);
    SEPPIA_TEST_CHECK(models::classify_arch("Qwen4MoeForConditionalGeneration") ==
                      models::ArchFamily::qwen4);

    if (const char* env_meta = std::getenv("SEPPIA_TEST_QWEN4_META_DIR");
        env_meta != nullptr && env_meta[0] != '\0') {
        const std::filesystem::path real_meta(env_meta);
        if (std::filesystem::is_regular_file(real_meta / "config.json")) {
            const models::DetectedModel det = models::detect_model(real_meta);
            SEPPIA_TEST_CHECK(det.family == models::ArchFamily::qwen4);
            verify_qwen4_config(det.config);
            SEPPIA_TEST_EQ(det.config.ple_eos_token_id, 248044);
            SEPPIA_TEST_EQ(det.config.ple_image_token_id, 248056);
        }
    }

    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() /
        ("seppia_qwen4_test_" + std::to_string(os::process_id()));
    std::filesystem::create_directories(tmp);
    const std::filesystem::path gguf_path = tmp / "qwen4_synth.gguf";
    write_synthetic_qwen4_gguf(gguf_path);
    const models::DetectedModel gg = models::detect_model(gguf_path);
    SEPPIA_TEST_CHECK(gg.family == models::ArchFamily::qwen4);
    verify_qwen4_config(gg.config);
    std::filesystem::remove_all(tmp);
}

void test_layer_pattern() {
    int n_full = 0;
    int n_gdn = 0;
    for (int l = 0; l < 40; ++l) {
        if (q4::is_full_attn(l)) {
            SEPPIA_TEST_EQ(q4::full_attn_index(l), n_full);
            SEPPIA_TEST_EQ((l + 1) % 4, 0);
            ++n_full;
        } else {
            SEPPIA_TEST_EQ(q4::gdn_index(l), n_gdn);
            ++n_gdn;
        }
    }
    SEPPIA_TEST_EQ(n_full, 10);
    SEPPIA_TEST_EQ(n_gdn, 30);
}

void test_ple_hash_parity() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);
    SEPPIA_TEST_EQ(pp.n_heads, 16);
    SEPPIA_TEST_EQ(pp.head_dim, 128);
    SEPPIA_TEST_EQ(pp.multipliers[0], 29530122731463ULL);
    SEPPIA_TEST_EQ(pp.multipliers[1], 34567581377701ULL);
    SEPPIA_TEST_EQ(pp.multipliers[2], 28039637850985ULL);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[0], 10000019u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[1], 10000079u);
    SEPPIA_TEST_EQ(pp.head_vocab_sizes[15], 10000339u);
    SEPPIA_TEST_EQ(pp.head_offsets[0], 0u);
    SEPPIA_TEST_EQ(pp.head_offsets[1], 10000019u);
    SEPPIA_TEST_EQ(pp.head_offsets[15], 150002747u);
    SEPPIA_TEST_EQ(pp.total_rows, 160003584ULL);

    const std::array<int32_t, 6> toks{100, 200, 300, 248044, 400, 500};
    std::array<int32_t, 6 * 16> rows{};
    q4::hash_tokens(pp, toks, {}, rows);

    SEPPIA_TEST_EQ(rows[0 * 16 + 0], 2913731);
    SEPPIA_TEST_EQ(rows[0 * 16 + 7], 79490590);
    SEPPIA_TEST_EQ(rows[0 * 16 + 8], 81114071);
    SEPPIA_TEST_EQ(rows[0 * 16 + 15], 150935214);

    SEPPIA_TEST_EQ(rows[1 * 16 + 0], 681080);
    SEPPIA_TEST_EQ(rows[1 * 16 + 15], 153009237);

    SEPPIA_TEST_EQ(rows[2 * 16 + 0], 7521405);
    SEPPIA_TEST_EQ(rows[2 * 16 + 15], 155698908);

    SEPPIA_TEST_EQ(rows[3 * 16 + 0], 6455991);
    SEPPIA_TEST_EQ(rows[3 * 16 + 15], 156871535);

    SEPPIA_TEST_EQ(rows[4 * 16 + 0], 2397995);
    SEPPIA_TEST_EQ(rows[4 * 16 + 15], 156627850);

    SEPPIA_TEST_EQ(rows[5 * 16 + 0], 822562);
    SEPPIA_TEST_EQ(rows[5 * 16 + 15], 154627477);

    std::array<int32_t, 6 * 16> step_rows{};
    for (std::size_t i = 0; i < toks.size(); ++i) {
        const std::span<const int32_t> prev(toks.data(), i);
        const std::span<const int32_t> cur(toks.data() + i, 1);
        const std::span<int32_t> dst(step_rows.data() + i * 16, 16);
        q4::hash_tokens(pp, cur, prev, dst);
    }
    SEPPIA_TEST_CHECK(step_rows == rows);
}

void test_memory_math_and_profiles() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const std::size_t gdn_b = q4::gdn_state_bytes(cfg);
    SEPPIA_TEST_EQ(gdn_b, std::size_t{30} * (3 * 8192 + 32 * 128 * 128) * sizeof(float));

    const std::size_t ple_conv_b = q4::ple_conv_state_bytes(cfg);
    SEPPIA_TEST_EQ(ple_conv_b, std::size_t{9} * 8192 * sizeof(float));

    const std::size_t kv_bf16 = q4::kv_cache_bytes(kv::Format::bf16, 4096, cfg);
    const std::size_t kv_fp8 = q4::kv_cache_bytes(kv::Format::fp8, 4096, cfg);
    const std::size_t kv_seal2 = q4::kv_cache_bytes(kv::Format::seal2, 4096, cfg);
    SEPPIA_TEST_EQ(kv_bf16, std::size_t{10} * 4096 * 2 * 256 * 2 * 2);
    SEPPIA_TEST_EQ(kv_fp8, kv_bf16 / 2);
    SEPPIA_TEST_CHECK(kv_seal2 < kv_fp8);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::int8) == kv::Format::fp8);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::bf16) == kv::Format::bf16);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::fp8) == kv::Format::fp8);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::seal4) == kv::Format::seal4);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::seal42) == kv::Format::seal42);
    SEPPIA_TEST_CHECK(q4::resolve_kv_format(kv::Format::seal2) == kv::Format::seal2);

    const std::size_t qsa_b = q4::qsa_index_bytes(65536, cfg);
    SEPPIA_TEST_EQ(qsa_b, std::size_t{10} * (4 * 128 * sizeof(float) + 16384 * 128));

    gpu::Facts f3090{};
    f3090.cc_major = 8;
    f3090.cc_minor = 6;
    f3090.sms = 82;
    f3090.vram_bytes = std::size_t{24} << 30;
    f3090.l2_bytes = std::size_t{6} << 20;
    f3090.has_fp8 = false;
    const gpu::Profile p3090 = gpu::pick(f3090, gpu::Preset::auto_pick, {}, cfg);
    SEPPIA_TEST_CHECK(p3090.precision.dense == weights::DenseFormat::int8);
    SEPPIA_TEST_CHECK(p3090.precision.kv == kv::Format::seal4);

    gpu::Facts f4090 = f3090;
    f4090.cc_minor = 9;
    f4090.sms = 128;
    f4090.l2_bytes = std::size_t{72} << 20;
    f4090.has_fp8 = true;
    SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::auto_pick, {}, cfg).precision.kv ==
                      kv::Format::seal4);

    gpu::Facts f5090 = f4090;
    f5090.cc_major = 12;
    f5090.cc_minor = 0;
    f5090.sms = 170;
    f5090.vram_bytes = std::size_t{32} << 30;
    f5090.l2_bytes = std::size_t{96} << 20;
    SEPPIA_TEST_CHECK(gpu::pick(f5090, gpu::Preset::auto_pick, {}, cfg).precision.kv ==
                      kv::Format::seal4);

    gpu::Facts fcmp{};
    fcmp.cc_major = 8;
    fcmp.cc_minor = 0;
    fcmp.sms = 70;
    fcmp.vram_bytes = std::size_t{64} << 30;
    fcmp.l2_bytes = std::size_t{40} << 20;
    fcmp.has_fp8 = false;
    SEPPIA_TEST_CHECK(gpu::pick(fcmp, gpu::Preset::auto_pick, {}, cfg).precision.kv ==
                      kv::Format::seal4);

    for (kv::Format explicit_kv : {kv::Format::fp8, kv::Format::bf16, kv::Format::seal42}) {
        gpu::Overrides ov{};
        ov.kv = explicit_kv;
        SEPPIA_TEST_CHECK(gpu::pick(fcmp, gpu::Preset::auto_pick, ov, cfg).precision.kv ==
                          explicit_kv);
        SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::auto_pick, ov, cfg).precision.kv ==
                          explicit_kv);
    }

    SEPPIA_TEST_CHECK(gpu::pick(f3090, gpu::Preset::none, {}, cfg).precision.kv ==
                      kv::Format::int8);
    SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::none, {}, cfg).precision.kv ==
                      kv::Format::fp8);

    const ModelConfig ink = ModelConfig::inkling2_mini();
    SEPPIA_TEST_CHECK(gpu::pick(f3090, gpu::Preset::auto_pick, {}, ink).precision.kv ==
                      kv::Format::k8v4);
    SEPPIA_TEST_CHECK(gpu::pick(f4090, gpu::Preset::auto_pick, {}, ink).precision.kv ==
                      kv::Format::k8v4);
    SEPPIA_TEST_CHECK(gpu::pick(f5090, gpu::Preset::auto_pick, {}, ink).precision.kv ==
                      kv::Format::fp8);
    SEPPIA_TEST_CHECK(gpu::pick(fcmp, gpu::Preset::auto_pick, {}, ink).precision.kv ==
                      kv::Format::int8);

    const models::RuntimeConfig default_rcfg{};
    SEPPIA_TEST_CHECK(default_rcfg.preset == gpu::Preset::auto_pick);
    SEPPIA_TEST_CHECK(!default_rcfg.kv_explicit);

    const int fitted_4090 = gpu::fit_ctx(std::size_t{4} << 30, std::size_t{320} << 20,
                                         kv::Format::seal2, 131072, cfg);
    SEPPIA_TEST_EQ(fitted_4090, 131072);
    const int fitted_seal4_1m = gpu::fit_ctx(std::size_t{8} << 30, std::size_t{512} << 20,
                                             kv::Format::seal4, 1048576, cfg);
    SEPPIA_TEST_EQ(fitted_seal4_1m, 1048576);
}

void test_ple_host_table_gather_and_pretouch() {
    const seppia::test::TempDir tmp("seppia_ple_test");
    const std::filesystem::path st_path = tmp.child("model.safetensors");

    constexpr int k_rows = 32;
    constexpr int k_cols = 128;
    const std::size_t data_bytes = static_cast<std::size_t>(k_rows) * k_cols * sizeof(uint16_t);
    const std::string header =
        "{\"model.layers.1.ple.ple_embedding.ngram_embedding.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[32,128],\"data_offsets\":[0," +
        std::to_string(data_bytes) + "]}}";
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    std::vector<uint16_t> raw(static_cast<std::size_t>(k_rows) * k_cols);
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_cols; ++c) {
            raw[static_cast<std::size_t>(r) * k_cols + c] =
                static_cast<uint16_t>((r << 8) | (c & 0xFF));
        }
    }
    {
        std::ofstream out(st_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(raw.data()),
                  static_cast<std::streamsize>(data_bytes));
    }

    const checkpoint::Bundle bundle(tmp.path());
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    q4::PleParams pp = q4::PleParams::from_config(cfg);
    for (int h = 0; h < pp.n_heads; ++h) {
        pp.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(h * 2);
        pp.head_vocab_sizes[static_cast<std::size_t>(h)] = 2u;
    }
    pp.total_rows = k_rows;

    q4::PleHostTable table;
    SEPPIA_TEST_CHECK(table.load_from_bundle(pp, bundle));
    SEPPIA_TEST_EQ(table.total_rows(), uint64_t{k_rows});
    SEPPIA_TEST_EQ(table.row_bytes(), static_cast<std::size_t>(k_cols) * sizeof(uint16_t));

    const std::array<int32_t, 5> ids{31, 0, 17, 5, 29};
    table.gather_rows_raw(ids, nullptr);

    std::vector<uint16_t> gathered(ids.size() * k_cols, 0);
    table.gather_rows_raw(ids, reinterpret_cast<std::byte*>(gathered.data()));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (int c = 0; c < k_cols; ++c) {
            const uint16_t expect = static_cast<uint16_t>((ids[i] << 8) | (c & 0xFF));
            SEPPIA_TEST_EQ(gathered[i * k_cols + c], expect);
        }
    }

    q4::PleParams oob_pp = pp;
    oob_pp.head_offsets[15] = 31u;
    oob_pp.head_vocab_sizes[15] = 2u;
    q4::PleHostTable bad_table;
    SEPPIA_TEST_THROWS((void)bad_table.load_from_bundle(oob_pp, bundle), std::runtime_error);
    SEPPIA_TEST_CHECK(!bad_table.loaded());

    const q4::PleParams huge_pp = q4::PleParams::from_config(cfg);
    SEPPIA_TEST_THROWS((void)bad_table.load_from_bundle(huge_pp, bundle), std::runtime_error);
    SEPPIA_TEST_CHECK(!bad_table.loaded());

    std::vector<int32_t> mt_ids(2048, 0);
    for (std::size_t i = 0; i < mt_ids.size(); ++i) {
        mt_ids[i] = static_cast<int32_t>(i % k_rows);
    }
    std::vector<uint16_t> mt_out(mt_ids.size() * k_cols, 0);
    table.gather_rows_raw(mt_ids, reinterpret_cast<std::byte*>(mt_out.data()));
    SEPPIA_TEST_EQ(mt_out[1500 * k_cols + 7], static_cast<uint16_t>(((1500 % k_rows) << 8) | 7));

    mt_ids[1500] = k_rows;
    SEPPIA_TEST_THROWS(table.gather_rows_raw(mt_ids, reinterpret_cast<std::byte*>(mt_out.data())),
                       std::runtime_error);
    mt_ids[1500] = -1;
    SEPPIA_TEST_THROWS(table.gather_rows_raw(mt_ids, reinterpret_cast<std::byte*>(mt_out.data())),
                       std::runtime_error);
    mt_ids[1500] = 0;
    mt_ids[10] = k_rows + 5;
    SEPPIA_TEST_THROWS(table.gather_rows_raw(mt_ids, reinterpret_cast<std::byte*>(mt_out.data())),
                       std::runtime_error);
}

void test_ple_malformed_metadata_rejected() {
    const seppia::test::TempDir tmp("seppia_ple_malformed");
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();

    auto make_valid = [] {
        std::array<uint64_t, 16> offs{};
        std::array<uint64_t, 16> vocs{};
        for (std::size_t h = 0; h < 16; ++h) {
            offs[h] = h * 4ULL;
            vocs[h] = 4ULL;
        }
        return std::pair{offs, vocs};
    };

    {
        auto [offs, vocs] = make_valid();
        const auto p = tmp.child("valid.gguf");
        write_ple_meta_gguf(p, offs, vocs);
        const checkpoint::Bundle b(p);
        const q4::PleParams pp = q4::PleParams::from_bundle(cfg, b);
        SEPPIA_TEST_EQ(pp.total_rows, 64ULL);
        SEPPIA_TEST_EQ(pp.head_offsets[15], 60u);
        SEPPIA_TEST_EQ(pp.head_vocab_sizes[15], 4u);
    }

    {
        auto [offs, vocs] = make_valid();
        vocs[3] = 0ULL;
        const auto p = tmp.child("zero_vocab.gguf");
        write_ple_meta_gguf(p, offs, vocs);
        const checkpoint::Bundle b(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, b), std::runtime_error);
    }

    {
        auto [offs, vocs] = make_valid();
        vocs[0] = uint64_t{1} << 32;
        const auto p = tmp.child("narrow_zero_vocab.gguf");
        write_ple_meta_gguf(p, offs, vocs);
        const checkpoint::Bundle b(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, b), std::runtime_error);
    }

    {
        auto [offs, vocs] = make_valid();
        offs[2] = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) - 8ULL;
        vocs[2] = 32ULL;
        const auto p = tmp.child("i32_range_overflow.gguf");
        write_ple_meta_gguf(p, offs, vocs);
        const checkpoint::Bundle b(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, b), std::runtime_error);
    }

    {
        auto [offs, vocs] = make_valid();
        offs[5] = std::numeric_limits<uint64_t>::max() - 4ULL;
        vocs[5] = 16ULL;
        const auto p = tmp.child("u64_add_overflow.gguf");
        write_ple_meta_gguf(p, offs, vocs);
        const checkpoint::Bundle b(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, b), std::runtime_error);
    }

    {
        auto [offs, vocs] = make_valid();
        offs[1] = static_cast<uint64_t>(int64_t{-1});
        const auto p = tmp.child("neg_offset.gguf");
        write_ple_meta_gguf(p, offs, vocs, true);
        const checkpoint::Bundle b(p);
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_bundle(cfg, b), std::runtime_error);
    }

    {
        q4::PleParams bad = q4::PleParams::from_config(cfg);
        bad.head_vocab_sizes[0] = 0u;
        const std::array<int32_t, 2> toks{10, 20};
        std::array<int32_t, 32> rows{};
        SEPPIA_TEST_THROWS(q4::hash_tokens(bad, toks, {}, rows), std::runtime_error);
    }

    {
        ModelConfig ovf_cfg = cfg;
        ovf_cfg.ple_ngram_size = 4;
        ovf_cfg.ple_heads_per_ngram = 1431655766;
        SEPPIA_TEST_THROWS((void)q4::PleParams::from_config(ovf_cfg), std::runtime_error);

        q4::PleParams bad_ovf = q4::PleParams::from_config(cfg);
        bad_ovf.ngram_size = 4;
        bad_ovf.heads_per_ngram = 1431655766;
        bad_ovf.n_heads = 2;
        bad_ovf.head_dim = bad_ovf.embed_dim / 2;
        const std::array<int32_t, 2> toks{10, 20};
        std::array<int32_t, 32> rows{};
        SEPPIA_TEST_THROWS(q4::hash_tokens(bad_ovf, toks, {}, rows), std::runtime_error);

        q4::PleParams bad_dim = q4::PleParams::from_config(cfg);
        bad_dim.ngram_size = 2;
        bad_dim.heads_per_ngram = 2;
        bad_dim.n_heads = 2;
        bad_dim.head_dim = 1073741825;
        bad_dim.embed_dim = 2;
        SEPPIA_TEST_THROWS(q4::hash_tokens(bad_dim, toks, {}, rows), std::runtime_error);
    }
}

void test_batch_stride_and_draft_cap() {
    static_assert(q4::k_qwen4_batch_m_budget == 8);
    static_assert(q4::bucket_batch_size(1) == 1);
    static_assert(q4::bucket_batch_size(2) == 2);
    static_assert(q4::bucket_batch_size(3) == 4);
    static_assert(q4::bucket_batch_size(4) == 4);
    static_assert(q4::bucket_batch_size(5) == 8);
    static_assert(q4::bucket_batch_size(8) == 8);

    static_assert(q4::batch_draft_cap(1) == 7);
    static_assert(q4::batch_draft_cap(2) == 3);
    static_assert(q4::batch_draft_cap(4) == 1);
    static_assert(q4::batch_draft_cap(8) == 0);

    static_assert(q4::bucket_m_stride(1) == 1);
    static_assert(q4::bucket_m_stride(2) == 2);
    static_assert(q4::bucket_m_stride(3) == 4);
    static_assert(q4::bucket_m_stride(4) == 4);
    static_assert(q4::bucket_m_stride(5) == 8);
    static_assert(q4::bucket_m_stride(8) == 8);

    for (int active_b = 2; active_b <= 8; ++active_b) {
        const int bb = q4::bucket_batch_size(active_b);
        const int cap = q4::batch_draft_cap(bb);
        const int ms = q4::bucket_m_stride(cap + 1);
        SEPPIA_TEST_CHECK(bb * ms <= q4::k_qwen4_batch_m_budget);
    }
}

}

int main() {
    test_classify_and_detect();
    test_layer_pattern();
    test_batch_stride_and_draft_cap();
    test_ple_hash_parity();
    test_ple_host_table_gather_and_pretouch();
    test_ple_malformed_metadata_rejected();
    test_memory_math_and_profiles();
    return 0;
}
