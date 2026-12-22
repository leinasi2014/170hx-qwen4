#include "core/host/os.h"
#include "core/host/perf.h"
#include "models/common/registry.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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
    static_assert(q4::bucket_batch_size(3) == 3);
    static_assert(q4::bucket_batch_size(4) == 4);
    static_assert(q4::bucket_batch_size(5) == 8);
    static_assert(q4::bucket_batch_size(8) == 8);

    static_assert(q4::batch_draft_cap(1) == 7);
    static_assert(q4::batch_draft_cap(2) == 3);
    static_assert(q4::batch_draft_cap(3) == 1);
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

void write_ple_q8_0_gguf(const std::filesystem::path& path, int rows, int head_dim,
                         std::span<const std::byte> payload) {
    std::vector<std::byte> buf;
    const char magic[5] = "GGUF";
    buf.insert(buf.end(), reinterpret_cast<const std::byte*>(magic),
               reinterpret_cast<const std::byte*>(magic) + 4);
    write_u32(buf, 3u);
    write_u64(buf, 1u);
    write_u64(buf, 1u);

    write_kv_str(buf, "general.architecture", "qwen4exp");

    write_gguf_str(buf, "per_layer_token_embd.weight");
    write_u32(buf, 2u);
    write_u64(buf, static_cast<uint64_t>(head_dim));
    write_u64(buf, static_cast<uint64_t>(rows));
    write_u32(buf, 8u);
    write_u64(buf, 0u);

    while ((buf.size() % 32) != 0) buf.push_back(std::byte{0});
    buf.insert(buf.end(), payload.begin(), payload.end());
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void test_ple_hash_tree_and_storage_matrix() {
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    const q4::PleParams pp = q4::PleParams::from_config(cfg);

    const std::array<int32_t, 5> toks{100, 200, 300, 400, 500};
    const std::array<int32_t, 2> prev{10, 20};
    const std::array<int8_t, 5> linear_parents{-1, 0, 1, 2, 3};
    std::array<int32_t, 5 * 16> linear_rows{};
    std::array<int32_t, 5 * 16> tree_linear_rows{};
    q4::hash_tokens(pp, toks, prev, linear_rows);
    q4::hash_tokens(pp, toks, prev, tree_linear_rows, linear_parents);
    SEPPIA_TEST_CHECK(linear_rows == tree_linear_rows);

    const std::array<int8_t, 5> branch_parents{-1, 0, 0, 1, 2};
    std::array<int32_t, 5 * 16> branch_rows{};
    q4::hash_tokens(pp, toks, prev, branch_rows, branch_parents);

    auto check_branch = [&](int node, std::span<const int32_t> path) {
        std::vector<int32_t> ref(path.size() * 16);
        q4::hash_tokens(pp, path, prev, ref);
        const std::size_t ref_off = (path.size() - 1) * 16;
        for (int h = 0; h < 16; ++h) {
            SEPPIA_TEST_EQ(branch_rows[static_cast<std::size_t>(node) * 16 + h],
                           ref[ref_off + static_cast<std::size_t>(h)]);
        }
    };
    check_branch(0, std::array<int32_t, 1>{100});
    check_branch(1, std::array<int32_t, 2>{100, 200});
    check_branch(2, std::array<int32_t, 2>{100, 300});
    check_branch(3, std::array<int32_t, 3>{100, 200, 400});
    check_branch(4, std::array<int32_t, 3>{100, 300, 500});

    const std::array<int8_t, 2> short_parents{-1, 0};
    SEPPIA_TEST_THROWS(q4::hash_tokens(pp, toks, prev, branch_rows, short_parents),
                       std::runtime_error);

    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::f32));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::f16));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::bf16));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::fp8_e4m3));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::q4_0));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::q5_0));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::q8_0));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::iq4_nl));
    SEPPIA_TEST_CHECK(q4::supports_ple_uva_storage(weights::Storage::mxfp4));
    SEPPIA_TEST_CHECK(!q4::supports_ple_uva_storage(weights::Storage::q4_k));
    SEPPIA_TEST_CHECK(!q4::supports_ple_uva_storage(weights::Storage::q6_k));

    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::q8_0, 128), std::size_t{136});
    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::q5_0, 128), std::size_t{88});
    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::q4_0, 128), std::size_t{72});
    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::iq4_nl, 128), std::size_t{72});
    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::mxfp4, 128), std::size_t{68});
    SEPPIA_TEST_EQ(q4::storage_row_bytes(weights::Storage::bf16, 128), std::size_t{256});
    SEPPIA_TEST_THROWS((void)q4::storage_row_bytes(weights::Storage::q8_0, 16), std::runtime_error);
}

struct MockUvaTracker {
    int register_calls = 0;
    int shared_rw_calls = 0;
    int unregister_calls = 0;
    bool fail_register = false;
    bool fail_shared_rw = false;
    bool last_already_resident = false;
    void* last_base = nullptr;
    std::size_t last_bytes = 0;
    void* fake_dev_base = nullptr;
};

MockUvaTracker* g_mock_uva = nullptr;

bool mock_uva_register(void* aligned_base, std::size_t aligned_bytes, std::size_t,
                       void** out_dev_base, std::string* out_reason) noexcept {
    if (g_mock_uva == nullptr) return false;
    ++g_mock_uva->register_calls;
    g_mock_uva->last_base = aligned_base;
    g_mock_uva->last_bytes = aligned_bytes;
    if (g_mock_uva->fail_register) {
        if (out_reason != nullptr) *out_reason = "synthetic EPERM";
        return false;
    }
    *out_dev_base = g_mock_uva->fake_dev_base;
    return true;
}

bool mock_uva_register_shared_rw(void* aligned_base, std::size_t aligned_bytes, std::size_t,
                                 bool already_resident, void** out_dev_base,
                                 std::string* out_reason) noexcept {
    if (g_mock_uva == nullptr) return false;
    ++g_mock_uva->shared_rw_calls;
    g_mock_uva->last_already_resident = already_resident;
    g_mock_uva->last_base = aligned_base;
    g_mock_uva->last_bytes = aligned_bytes;
    if (g_mock_uva->fail_shared_rw) {
        if (out_reason != nullptr) *out_reason = "synthetic shm pin fail";
        return false;
    }
    *out_dev_base = aligned_base;
    return true;
}

void mock_uva_unregister(void* aligned_base) noexcept {
    if (g_mock_uva == nullptr) return;
    if (aligned_base != nullptr) {
        ++g_mock_uva->unregister_calls;
    }
}

#ifdef __linux__
struct ConcurrentShmUvaTracker {
    std::atomic<int> reg_in_flight{0};
    std::atomic<int> max_reg_in_flight{0};
    std::atomic<int> unreg_in_flight{0};
    std::atomic<int> max_unreg_in_flight{0};
    std::atomic<int> pop_calls{0};
    std::atomic<int> attach_calls{0};
    std::atomic<int> unreg_calls{0};
};

ConcurrentShmUvaTracker* g_concurrent_shm = nullptr;

void record_atomic_max(std::atomic<int>& dst, int val) noexcept {
    int prev = dst.load(std::memory_order_relaxed);
    while (val > prev && !dst.compare_exchange_weak(prev, val, std::memory_order_relaxed)) {
    }
}

bool concurrent_uva_register_readonly(void*, std::size_t, std::size_t, void**,
                                      std::string* out_reason) noexcept {
    if (out_reason != nullptr) *out_reason = "synthetic EPERM";
    return false;
}

bool concurrent_uva_register_shared_rw(void* aligned_base, std::size_t, std::size_t,
                                       bool already_resident, void** out_dev_base,
                                       std::string*) noexcept {
    if (g_concurrent_shm == nullptr) return false;
    const int cur = g_concurrent_shm->reg_in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
    record_atomic_max(g_concurrent_shm->max_reg_in_flight, cur);
    if (already_resident) {
        g_concurrent_shm->attach_calls.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_concurrent_shm->pop_calls.fetch_add(1, std::memory_order_relaxed);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    g_concurrent_shm->reg_in_flight.fetch_sub(1, std::memory_order_acq_rel);
    *out_dev_base = aligned_base;
    return true;
}

void concurrent_uva_unregister(void* aligned_base) noexcept {
    if (g_concurrent_shm == nullptr || aligned_base == nullptr) return;
    const int cur = g_concurrent_shm->unreg_in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
    record_atomic_max(g_concurrent_shm->max_unreg_in_flight, cur);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    g_concurrent_shm->unreg_in_flight.fetch_sub(1, std::memory_order_acq_rel);
    g_concurrent_shm->unreg_calls.fetch_add(1, std::memory_order_relaxed);
}
#endif

void test_ple_shared_mmap_uva_registration() {
    const seppia::test::TempDir tmp("seppia_ple_uva_test");
    const std::filesystem::path gguf_path = tmp.child("ple_q8_0.gguf");

    constexpr int k_rows = 32;
    constexpr int k_cols = 128;
    constexpr std::size_t k_row_bytes = 136;
    std::vector<std::byte> payload(static_cast<std::size_t>(k_rows) * k_row_bytes);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::byte>((i * 37u + 11u) & 0xFFu);
    }
    write_ple_q8_0_gguf(gguf_path, k_rows, k_cols, payload);

    const checkpoint::Bundle bundle(gguf_path);
    const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
    q4::PleParams pp = q4::PleParams::from_config(cfg);
    for (int h = 0; h < pp.n_heads; ++h) {
        pp.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(h * 2);
        pp.head_vocab_sizes[static_cast<std::size_t>(h)] = 2u;
    }
    pp.total_rows = k_rows;

    MockUvaTracker tracker{};
    g_mock_uva = &tracker;
    const q4::PleUvaBackend mock_backend{&mock_uva_register, nullptr, &mock_uva_unregister};

    {
        q4::PleHostTable table;
        SEPPIA_TEST_CHECK(table.load_from_bundle(pp, bundle));
        SEPPIA_TEST_CHECK(table.loaded());
        SEPPIA_TEST_CHECK(table.is_single_shard());
        SEPPIA_TEST_CHECK(table.storage() == weights::Storage::q8_0);
        SEPPIA_TEST_EQ(table.row_bytes(), k_row_bytes);
        SEPPIA_TEST_EQ(table.total_bytes(), static_cast<std::size_t>(k_rows) * k_row_bytes);

        const auto reg = table.uva_region();
        SEPPIA_TEST_CHECK(reg.has_value());
        const std::size_t page = os::page_size_bytes();
        SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(reg->aligned_base) % page, std::size_t{0});
        SEPPIA_TEST_EQ(reg->aligned_bytes % page, std::size_t{0});
        SEPPIA_TEST_CHECK(reg->page_offset > 0 && reg->page_offset < page);
        SEPPIA_TEST_CHECK(static_cast<const std::byte*>(reg->aligned_base) + reg->page_offset ==
                          reg->data);
        SEPPIA_TEST_EQ(reg->bytes, table.total_bytes());

        std::vector<std::byte> fake_dev_buf(reg->aligned_bytes);
        tracker.fake_dev_base = fake_dev_buf.data();

        SEPPIA_TEST_CHECK(!table.enable_uva(false, 0, &mock_backend));
        SEPPIA_TEST_EQ(tracker.register_calls, 0);
        SEPPIA_TEST_CHECK(!table.uva_enabled());

        perf::state().reset();
        SEPPIA_TEST_CHECK(!table.enable_uva(true, std::numeric_limits<std::size_t>::max() / 2,
                                            &mock_backend));
        SEPPIA_TEST_EQ(tracker.register_calls, 0);
        SEPPIA_TEST_CHECK(!table.uva_enabled());

        tracker.fail_register = true;
        SEPPIA_TEST_CHECK(!table.enable_uva(true, 1, &mock_backend));
        SEPPIA_TEST_EQ(tracker.register_calls, 1);
        SEPPIA_TEST_EQ(tracker.unregister_calls, 0);
        SEPPIA_TEST_CHECK(!table.uva_enabled());
        {
            std::lock_guard<std::mutex> lk(perf::state().notes_mu);
            SEPPIA_TEST_CHECK(perf::state().notes.contains("ple_uva_fallback"));
        }
        perf::state().reset();

        tracker.fail_register = false;
        SEPPIA_TEST_CHECK(table.enable_uva(true, 1, &mock_backend));
        SEPPIA_TEST_CHECK(table.uva_enabled());
        SEPPIA_TEST_EQ(tracker.register_calls, 2);
        SEPPIA_TEST_EQ(table.uva_registered_bytes(), reg->aligned_bytes);
        SEPPIA_TEST_CHECK(table.uva_device_ptr() == fake_dev_buf.data() + reg->page_offset);

        SEPPIA_TEST_CHECK(table.enable_uva(true, 1, &mock_backend));
        SEPPIA_TEST_EQ(tracker.register_calls, 2);

        q4::PleHostTable moved_ctor(std::move(table));
        SEPPIA_TEST_CHECK(!table.uva_enabled());
        SEPPIA_TEST_CHECK(moved_ctor.uva_enabled());
        SEPPIA_TEST_CHECK(moved_ctor.uva_device_ptr() == fake_dev_buf.data() + reg->page_offset);
        SEPPIA_TEST_EQ(tracker.unregister_calls, 0);

        q4::PleHostTable moved_assign;
        moved_assign = std::move(moved_ctor);
        SEPPIA_TEST_CHECK(!moved_ctor.uva_enabled());
        SEPPIA_TEST_CHECK(moved_assign.uva_enabled());
        SEPPIA_TEST_EQ(tracker.unregister_calls, 0);

        const std::array<int32_t, 3> ids{0, 15, 31};
        std::vector<std::byte> out(ids.size() * k_row_bytes);
        moved_assign.gather_rows_raw(ids, out.data());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const std::size_t src_off = static_cast<std::size_t>(ids[i]) * k_row_bytes;
            SEPPIA_TEST_EQ(std::memcmp(out.data() + i * k_row_bytes, payload.data() + src_off,
                                       k_row_bytes),
                           0);
        }
    }
    SEPPIA_TEST_EQ(tracker.unregister_calls, 1);

    const std::filesystem::path st_dir = tmp.child("sharded_st");
    std::filesystem::create_directories(st_dir);
    constexpr int k_half_rows = 16;
    const std::size_t shard_bytes = static_cast<std::size_t>(k_half_rows) * k_cols * sizeof(uint16_t);
    std::vector<uint16_t> zeros(static_cast<std::size_t>(k_half_rows) * k_cols, 0);
    for (int s = 0; s < 2; ++s) {
        const std::string hdr =
            "{\"model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) +
            ".weight\":{\"dtype\":\"BF16\",\"shape\":[16,128],\"data_offsets\":[0," +
            std::to_string(shard_bytes) + "]}}";
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream out(st_dir / ("shard_" + std::to_string(s) + ".safetensors"),
                          std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(shard_bytes));
    }
    {
        const std::string idx_json =
            "{\"weight_map\":{"
            "\"model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"shard_0.safetensors\","
            "\"model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight\":\"shard_1.safetensors\""
            "}}";
        std::ofstream idx(st_dir / "model.safetensors.index.json", std::ios::binary);
        idx.write(idx_json.data(), static_cast<std::streamsize>(idx_json.size()));
    }
    const checkpoint::Bundle sharded_bundle(st_dir);
    q4::PleHostTable sharded_table;
    SEPPIA_TEST_CHECK(sharded_table.load_from_bundle(pp, sharded_bundle));
    SEPPIA_TEST_CHECK(!sharded_table.is_single_shard());
    SEPPIA_TEST_CHECK(!sharded_table.uva_region().has_value());
    const int before_sharded_reg = tracker.register_calls;
    SEPPIA_TEST_CHECK(!sharded_table.enable_uva(true, 1, &mock_backend));
    SEPPIA_TEST_EQ(tracker.register_calls, before_sharded_reg);
    SEPPIA_TEST_CHECK(!sharded_table.uva_enabled());

#ifdef __linux__
    {
        const q4::PleUvaBackend shm_fallback_backend{
            &mock_uva_register, &mock_uva_register_shared_rw, &mock_uva_unregister};
        tracker.fail_register = true;
        tracker.fail_shared_rw = false;
        tracker.shared_rw_calls = 0;
        tracker.unregister_calls = 0;

        std::string shm_path;
        {
            q4::PleHostTable t1;
            SEPPIA_TEST_CHECK(t1.load_from_bundle(pp, bundle));
            SEPPIA_TEST_CHECK(t1.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(t1.uva_enabled());
            SEPPIA_TEST_CHECK(t1.uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, 1);
            SEPPIA_TEST_CHECK(!tracker.last_already_resident);
            shm_path = t1.uva_shm_path();
            SEPPIA_TEST_CHECK(!shm_path.empty() && std::filesystem::exists(shm_path));
            SEPPIA_TEST_EQ(std::memcmp(t1.uva_device_ptr(), payload.data(), payload.size()), 0);

            q4::PleHostTable t2;
            SEPPIA_TEST_CHECK(t2.load_from_bundle(pp, bundle));
            const std::size_t avail_now = os::ram_available_bytes();
            const std::size_t tight_headroom = avail_now + (std::size_t{64} << 20);
            const int reg_before_t2 = tracker.register_calls;
            SEPPIA_TEST_CHECK(t2.enable_uva(true, tight_headroom, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(t2.uva_enabled());
            SEPPIA_TEST_CHECK(t2.uva_uses_shared_shm());
            if (os::ram_total_bytes() > 0) {
                SEPPIA_TEST_EQ(tracker.register_calls, reg_before_t2);
            }
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, 2);
            SEPPIA_TEST_CHECK(tracker.last_already_resident);
            SEPPIA_TEST_EQ(t2.uva_shm_path(), shm_path);
            SEPPIA_TEST_EQ(std::memcmp(t2.uva_device_ptr(), payload.data(), payload.size()), 0);

            t1.disable_uva();
            SEPPIA_TEST_CHECK(std::filesystem::exists(shm_path));
            SEPPIA_TEST_EQ(tracker.unregister_calls, 1);
        }
        SEPPIA_TEST_EQ(tracker.unregister_calls, 2);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path + ".lock"));

        q4::PleHostTable t3;
        SEPPIA_TEST_CHECK(t3.load_from_bundle(pp, bundle));
        if (os::ram_total_bytes() > 0) {
            const std::size_t cold_tight = os::ram_available_bytes() + (std::size_t{64} << 20);
            const int rw_before_t3 = tracker.shared_rw_calls;
            SEPPIA_TEST_CHECK(!t3.enable_uva(true, cold_tight, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(!t3.uva_enabled());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, rw_before_t3);
            SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path));
            SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path + ".lock"));
        }

        ConcurrentShmUvaTracker conc{};
        g_concurrent_shm = &conc;
        const q4::PleUvaBackend conc_backend{&concurrent_uva_register_readonly,
                                             &concurrent_uva_register_shared_rw,
                                             &concurrent_uva_unregister};
        constexpr int k_workers = 4;
        std::array<q4::PleHostTable, k_workers> tables;
        for (int i = 0; i < k_workers; ++i) {
            SEPPIA_TEST_CHECK(tables[static_cast<std::size_t>(i)].load_from_bundle(pp, bundle));
        }
        std::atomic<int> ready_count{0};
        std::atomic<bool> go{false};
        std::array<bool, k_workers> ok{};
        std::vector<std::thread> threads;
        threads.reserve(k_workers);
        for (int i = 0; i < k_workers; ++i) {
            threads.emplace_back([&, i]() {
                ready_count.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                ok[static_cast<std::size_t>(i)] =
                    tables[static_cast<std::size_t>(i)].enable_uva(true, 1, &conc_backend);
            });
        }
        while (ready_count.load(std::memory_order_acquire) < k_workers) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : threads) th.join();
        threads.clear();

        for (int i = 0; i < k_workers; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            SEPPIA_TEST_CHECK(ok[idx]);
            SEPPIA_TEST_CHECK(tables[idx].uva_enabled());
            SEPPIA_TEST_CHECK(tables[idx].uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tables[idx].uva_shm_path(), shm_path);
            SEPPIA_TEST_EQ(std::memcmp(tables[idx].uva_device_ptr(), payload.data(), payload.size()),
                           0);
        }
        SEPPIA_TEST_EQ(conc.pop_calls.load(), 1);
        SEPPIA_TEST_EQ(conc.attach_calls.load(), k_workers - 1);
        SEPPIA_TEST_EQ(conc.max_reg_in_flight.load(), 1);

        ready_count.store(0, std::memory_order_relaxed);
        go.store(false, std::memory_order_relaxed);
        for (int i = 0; i < k_workers; ++i) {
            threads.emplace_back([&, i]() {
                ready_count.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                tables[static_cast<std::size_t>(i)].disable_uva();
            });
        }
        while (ready_count.load(std::memory_order_acquire) < k_workers) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& th : threads) th.join();

        SEPPIA_TEST_EQ(conc.unreg_calls.load(), k_workers);
        SEPPIA_TEST_EQ(conc.max_unreg_in_flight.load(), 1);
        SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path + ".lock"));
        g_concurrent_shm = nullptr;

        struct ShmCleanup {
            std::vector<std::string> paths;
            int open_fd = -1;
            ~ShmCleanup() noexcept {
                if (open_fd >= 0) (void)::close(open_fd);
                for (const std::string& p : paths) {
                    (void)::unlink(p.c_str());
                }
            }
        } cleanup{};

        const std::string lock_path = shm_path + ".lock";
        cleanup.paths.push_back(shm_path);
        cleanup.paths.push_back(lock_path);

        const std::filesystem::path decoy_path = tmp.child("shm_symlink_target");
        {
            std::ofstream decoy(decoy_path, std::ios::binary);
            decoy.write("DECOY", 5);
        }
        SEPPIA_TEST_EQ(::chmod(decoy_path.c_str(), 0600), 0);

        auto create_file_with_mode = [](const std::string& path, mode_t mode) {
            (void)::unlink(path.c_str());
            const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            SEPPIA_TEST_CHECK(fd >= 0);
            SEPPIA_TEST_EQ(::chmod(path.c_str(), mode), 0);
            const char byte = 0x5A;
            SEPPIA_TEST_EQ(static_cast<long>(::write(fd, &byte, 1)), 1L);
            (void)::close(fd);
        };

        SEPPIA_TEST_EQ(::symlink(decoy_path.c_str(), shm_path.c_str()), 0);
        {
            q4::PleHostTable t_sym;
            SEPPIA_TEST_CHECK(t_sym.load_from_bundle(pp, bundle));
            const int rw_before = tracker.shared_rw_calls;
            SEPPIA_TEST_CHECK(!t_sym.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(!t_sym.uva_enabled());
            SEPPIA_TEST_CHECK(!t_sym.uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, rw_before);
            SEPPIA_TEST_EQ(std::filesystem::file_size(decoy_path), std::uintmax_t{5});
        }
        (void)::unlink(shm_path.c_str());
        (void)::unlink(lock_path.c_str());

        SEPPIA_TEST_EQ(::symlink(decoy_path.c_str(), lock_path.c_str()), 0);
        {
            q4::PleHostTable t_lsym;
            SEPPIA_TEST_CHECK(t_lsym.load_from_bundle(pp, bundle));
            const int rw_before = tracker.shared_rw_calls;
            SEPPIA_TEST_CHECK(!t_lsym.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(!t_lsym.uva_enabled());
            SEPPIA_TEST_CHECK(!t_lsym.uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, rw_before);
            SEPPIA_TEST_EQ(std::filesystem::file_size(decoy_path), std::uintmax_t{5});
        }
        (void)::unlink(lock_path.c_str());

        create_file_with_mode(shm_path, 0644);
        {
            q4::PleHostTable t_mode;
            SEPPIA_TEST_CHECK(t_mode.load_from_bundle(pp, bundle));
            const int rw_before = tracker.shared_rw_calls;
            SEPPIA_TEST_CHECK(!t_mode.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(!t_mode.uva_enabled());
            SEPPIA_TEST_CHECK(!t_mode.uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, rw_before);
        }
        (void)::unlink(shm_path.c_str());
        (void)::unlink(lock_path.c_str());

        create_file_with_mode(lock_path, 0640);
        {
            q4::PleHostTable t_lmode;
            SEPPIA_TEST_CHECK(t_lmode.load_from_bundle(pp, bundle));
            const int rw_before = tracker.shared_rw_calls;
            SEPPIA_TEST_CHECK(!t_lmode.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(!t_lmode.uva_enabled());
            SEPPIA_TEST_CHECK(!t_lmode.uva_uses_shared_shm());
            SEPPIA_TEST_EQ(tracker.shared_rw_calls, rw_before);
        }
        (void)::unlink(lock_path.c_str());

        {
            q4::PleHostTable t_reset_guard;
            SEPPIA_TEST_CHECK(t_reset_guard.load_from_bundle(pp, bundle));
            SEPPIA_TEST_CHECK(t_reset_guard.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_EQ(::chmod(lock_path.c_str(), 0644), 0);
            t_reset_guard.disable_uva();
            SEPPIA_TEST_CHECK(std::filesystem::exists(shm_path));
        }
        (void)::unlink(shm_path.c_str());
        (void)::unlink(lock_path.c_str());

        const std::string uid_prefix =
            "/dev/shm/seppia_ple_" + std::to_string(static_cast<unsigned long>(::geteuid())) + "_";
        const std::string pid_tag = std::to_string(os::process_id());
        const std::string orphan_data = uid_prefix + "orphanpair" + pid_tag;
        const std::string orphan_lock = orphan_data + ".lock";
        const std::string orphan_nolock = uid_prefix + "orphannolock" + pid_tag;
        const std::string orphan_only_lock = uid_prefix + "orphanonlylock" + pid_tag + ".lock";
        const std::string live_data = uid_prefix + "liveheld" + pid_tag;
        const std::string live_lock = live_data + ".lock";
        const std::string bad_mode_entry = uid_prefix + "badmode" + pid_tag;
        cleanup.paths.push_back(orphan_data);
        cleanup.paths.push_back(orphan_lock);
        cleanup.paths.push_back(orphan_nolock);
        cleanup.paths.push_back(orphan_nolock + ".lock");
        cleanup.paths.push_back(orphan_only_lock);
        cleanup.paths.push_back(live_data);
        cleanup.paths.push_back(live_lock);
        cleanup.paths.push_back(bad_mode_entry);

        create_file_with_mode(orphan_data, 0600);
        create_file_with_mode(orphan_lock, 0600);
        create_file_with_mode(orphan_nolock, 0600);
        create_file_with_mode(orphan_only_lock, 0600);
        create_file_with_mode(bad_mode_entry, 0644);
        create_file_with_mode(live_lock, 0600);
        (void)::unlink(live_data.c_str());
        cleanup.open_fd = ::open(live_data.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        SEPPIA_TEST_CHECK(cleanup.open_fd >= 0);
        SEPPIA_TEST_EQ(::flock(cleanup.open_fd, LOCK_SH), 0);

        {
            q4::PleHostTable t_sweep;
            SEPPIA_TEST_CHECK(t_sweep.load_from_bundle(pp, bundle));
            SEPPIA_TEST_CHECK(t_sweep.enable_uva(true, 1, &shm_fallback_backend));
            SEPPIA_TEST_CHECK(t_sweep.uva_enabled());
            SEPPIA_TEST_CHECK(t_sweep.uva_uses_shared_shm());
            SEPPIA_TEST_CHECK(!std::filesystem::exists(orphan_data));
            SEPPIA_TEST_CHECK(!std::filesystem::exists(orphan_lock));
            SEPPIA_TEST_CHECK(!std::filesystem::exists(orphan_nolock));
            SEPPIA_TEST_CHECK(!std::filesystem::exists(orphan_nolock + ".lock"));
            SEPPIA_TEST_CHECK(!std::filesystem::exists(orphan_only_lock));
            SEPPIA_TEST_CHECK(std::filesystem::exists(live_data));
            SEPPIA_TEST_CHECK(std::filesystem::exists(live_lock));
            SEPPIA_TEST_CHECK(std::filesystem::exists(bad_mode_entry));
            t_sweep.disable_uva();
        }
        SEPPIA_TEST_CHECK(!std::filesystem::exists(shm_path));
        SEPPIA_TEST_CHECK(!std::filesystem::exists(lock_path));
    }
#endif

    perf::state().reset();
    g_mock_uva = nullptr;
}

void test_ple_prefetch_worker_lifecycle() {
    const seppia::test::TempDir tmp("seppia_ple_prefetch_test");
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

    q4::PleHostTable tbl;
    SEPPIA_TEST_CHECK(tbl.load_from_bundle(pp, bundle));

    constexpr int k_batch_rows = 64;
    const std::size_t slot_bytes = static_cast<std::size_t>(k_batch_rows) * tbl.row_bytes();
    std::array<std::vector<std::byte>, 2> host_slots{std::vector<std::byte>(slot_bytes),
                                                     std::vector<std::byte>(slot_bytes)};
    std::array<std::vector<std::byte>, 2> dev_slots{std::vector<std::byte>(slot_bytes),
                                                    std::vector<std::byte>(slot_bytes)};

    {
        q4::PlePrefetchWorker worker;
        auto submit_chunk = [&](int slot, int chunk_idx) {
            std::vector<int32_t> ids(k_batch_rows);
            for (int i = 0; i < k_batch_rows; ++i) {
                ids[static_cast<std::size_t>(i)] = (chunk_idx * 7 + i * 3) % k_rows;
            }
            const auto s = static_cast<std::size_t>(slot);
            q4::PlePrefetchJob job{slot, &tbl, ids, host_slots[s].data(),
                                   [&host_slots, s] {
                                       std::fill(host_slots[s].begin(), host_slots[s].end(),
                                                 std::byte{0xAA});
                                   },
                                   [&host_slots, &dev_slots, s] {
                                       std::memcpy(dev_slots[s].data(), host_slots[s].data(),
                                                   host_slots[s].size());
                                   }};
            worker.submit(std::move(job));
            return ids;
        };

        std::array<std::vector<int32_t>, 2> expected_ids;
        expected_ids[0] = submit_chunk(0, 0);
        for (int chunk = 0; chunk < 16; ++chunk) {
            const int cur = chunk & 1;
            worker.wait_slot(cur);
            if (chunk + 1 < 16) {
                expected_ids[static_cast<std::size_t>(cur ^ 1)] = submit_chunk(cur ^ 1, chunk + 1);
            }
            const auto* got =
                reinterpret_cast<const uint16_t*>(dev_slots[static_cast<std::size_t>(cur)].data());
            const auto& ids = expected_ids[static_cast<std::size_t>(cur)];
            for (int i = 0; i < k_batch_rows; ++i) {
                for (int c = 0; c < k_cols; ++c) {
                    SEPPIA_TEST_EQ(
                        got[static_cast<std::size_t>(i) * k_cols + c],
                        static_cast<uint16_t>((ids[static_cast<std::size_t>(i)] << 8) | (c & 0xFF)));
                }
            }
        }
        worker.drain();

        auto run_cancel_case = [&](bool noexcept_cancel) {
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool slot0_entered = false;
            bool release_slot0 = false;
            std::atomic<int> slot1_ran{0};

            worker.submit(q4::PlePrefetchJob{
                0, &tbl, {1, 2, 3}, host_slots[0].data(),
                [&] {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    slot0_entered = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release_slot0; });
                },
                {}});
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return slot0_entered; });
            }

            std::shared_ptr<void> unblock_on_drop(nullptr, [&](void*) {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_slot0 = true;
                gate_cv.notify_all();
            });
            worker.submit(q4::PlePrefetchJob{
                1, &tbl, {4, 5, 6}, host_slots[1].data(), {},
                [&, guard = std::move(unblock_on_drop)] {
                    (void)guard;
                    slot1_ran.fetch_add(1, std::memory_order_relaxed);
                }});
            if (noexcept_cancel) {
                worker.cancel_noexcept();
            } else {
                worker.cancel_pending();
            }
            SEPPIA_TEST_EQ(slot1_ran.load(std::memory_order_acquire), 0);
        };
        run_cancel_case(false);
        run_cancel_case(true);

        worker.submit(q4::PlePrefetchJob{0, &tbl, {k_rows + 5}, host_slots[0].data(), {}, {}});
        SEPPIA_TEST_THROWS(worker.wait_slot(0), std::exception);

        worker.submit(q4::PlePrefetchJob{
            1, &tbl, {0}, host_slots[1].data(), {},
            [] { throw std::runtime_error("synthetic dma error"); }});
        SEPPIA_TEST_THROWS(worker.drain(), std::runtime_error);

        const auto ok_ids = submit_chunk(0, 3);
        worker.wait_slot(0);
        SEPPIA_TEST_EQ(reinterpret_cast<const uint16_t*>(dev_slots[0].data())[0],
                       static_cast<uint16_t>(ok_ids[0] << 8));
        SEPPIA_TEST_THROWS(worker.wait_slot(2), std::exception);
    }

    for (int iter = 0; iter < 32; ++iter) {
        q4::PlePrefetchWorker ephemeral;
        const int s = iter & 1;
        ephemeral.submit(q4::PlePrefetchJob{
            s, &tbl, {iter % k_rows, (iter + 1) % k_rows},
            host_slots[static_cast<std::size_t>(s)].data(), {}, {}});
    }
}

}

int main() {
    test_classify_and_detect();
    test_layer_pattern();
    test_batch_stride_and_draft_cap();
    test_ple_hash_parity();
    test_ple_hash_tree_and_storage_matrix();
    test_ple_host_table_gather_and_pretouch();
    test_ple_shared_mmap_uva_registration();
    test_ple_prefetch_worker_lifecycle();
    test_ple_malformed_metadata_rejected();
    test_memory_math_and_profiles();
    return 0;
}
