#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/peer.h"
#include "core/cuda/stream.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "engine/cuda/slot_pool.h"
#include "engine/cuda/validate.h"
#include "engine/host/options.h"
#include "kernels/head/head.h"
#include "l1_common.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "seppia/draft.h"
#include "seppia/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l1;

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
constexpr int k_gdn_k_heads = 16;
constexpr int k_gdn_v_heads = 32;
constexpr int k_gdn_head_dim = 128;
constexpr int k_gdn_conv_k = 4;

constexpr std::array<int, 5> k_tap_layers = {3, 4, 5, 6, 7};
constexpr int k_dflash_layers = 1;
constexpr int k_dflash_inter = 512;
constexpr int k_dflash_q_heads = 16;
constexpr int k_dflash_kv_heads = 2;
constexpr int k_dflash_head_dim = 128;
constexpr int k_dflash_block_size = 4;
constexpr int32_t k_dflash_mask_token = 16300;
constexpr int k_dflash_conv_k = 2;
constexpr int k_dflash_conv_group = 16;
constexpr int k_dflash_rank = 128;
constexpr int k_dflash_top_k = 16;

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
    float amplitude = 0.035f;
    float offset = 0.0f;
    uint64_t seed = 0;
    std::string alias_of;

    int64_t numel() const noexcept {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafetensorsFile {
  public:
    explicit SafetensorsFile(uint64_t seed_base = 0x5eed0000ULL) : seed_base_(seed_base) {}

    void add(std::string name, std::vector<int64_t> shape, float amplitude = 0.035f,
             float offset = 0.0f) {
        TensorSpec t;
        t.name = std::move(name);
        t.shape = std::move(shape);
        t.amplitude = amplitude;
        t.offset = offset;
        t.seed = math::splitmix64(seed_base_ + specs_.size());
        specs_.push_back(std::move(t));
    }

    void add_alias(std::string name, std::vector<int64_t> shape, std::string target) {
        add(std::move(name), std::move(shape));
        specs_.back().alias_of = std::move(target);
    }

    void write(const std::filesystem::path& path) const {
        std::string header = "{";
        uint64_t offset = 0;
        std::map<std::string, uint64_t> placed;
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            const TensorSpec& t = specs_[i];
            const uint64_t bytes = static_cast<uint64_t>(t.numel()) * 2;
            const bool aliased = !t.alias_of.empty();
            const uint64_t begin = aliased ? placed.at(t.alias_of) : offset;
            placed[t.name] = begin;
            if (i > 0) header += ",";
            header += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (std::size_t d = 0; d < t.shape.size(); ++d) {
                if (d > 0) header += ",";
                header += std::to_string(t.shape[d]);
            }
            header += "],\"data_offsets\":[" + std::to_string(begin) + "," +
                      std::to_string(begin + bytes) + "]}";
            if (!aliased) offset += bytes;
        }
        header += "}";
        while (header.size() % 8 != 0) header += ' ';

        std::ofstream out(path, std::ios::binary);
        SEPPIA_TEST_CHECK(out.good());
        const uint64_t header_len = header.size();
        out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));

        std::vector<uint16_t> buf;
        for (const TensorSpec& t : specs_) {
            if (!t.alias_of.empty()) continue;
            const int64_t n = t.numel();
            constexpr int64_t k_block = int64_t{1} << 20;
            for (int64_t base = 0; base < n; base += k_block) {
                const int64_t cnt = std::min(k_block, n - base);
                buf.resize(static_cast<std::size_t>(cnt));
                for (int64_t i = 0; i < cnt; ++i) {
                    const uint64_t h = math::splitmix64(t.seed + static_cast<uint64_t>(base + i));
                    const float u = static_cast<float>(h >> 40) / 16777216.0f;
                    buf[static_cast<std::size_t>(i)] =
                        f32_to_bf16(t.offset + t.amplitude * (2.0f * u - 1.0f));
                }
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size() * sizeof(uint16_t)));
            }
        }
        SEPPIA_TEST_CHECK(out.good());
    }

  private:
    uint64_t seed_base_ = 0x5eed0000ULL;
    std::vector<TensorSpec> specs_;
};

void add_hc(SafetensorsFile& f, const std::string& p, bool with_inject) {
    f.add(p + "hc_norm.weight", {k_hc_dim}, 0.02f, 0.0f);
    f.add(p + "input_mix_weight_down.weight", {k_hc_lowrank, k_hc_dim}, 0.02f);
    f.add(p + "input_mix_weight_up.weight", {k_hc_dim, k_hc_lowrank}, 0.02f);
    if (with_inject) f.add(p + "block_inject_weight.weight", {k_hc_count, k_hc_dim}, 0.02f);
}

void write_synthetic_checkpoint(const std::filesystem::path& dir) {
    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\"model_type\":\"qwen4_moe\",\"hidden_size\":" << k_hidden
            << ",\"num_hidden_layers\":" << k_layers << ",\"num_attention_heads\":" << k_q_heads
            << ",\"num_key_value_heads\":" << k_kv_heads << ",\"head_dim\":" << k_head_dim
            << ",\"moe_intermediate_size\":" << k_moe_inter << ",\"num_experts\":" << k_experts
            << ",\"num_experts_per_tok\":" << k_top_k << ",\"vocab_size\":" << k_vocab
            << ",\"shared_expert_intermediate_size\":" << k_moe_inter
            << ",\"full_attention_interval\":" << k_full_interval
            << ",\"ple_layer_ids\":[],\"rms_norm_eps\":1e-6}";
    }
    SafetensorsFile f;
    f.add("model.embed_tokens.weight", {k_vocab, k_hidden}, 0.05f);
    add_hc(f, "model.hyper_connection_mixer.", false);
    const int gdn_key = k_gdn_k_heads * k_gdn_head_dim;
    const int gdn_val = k_gdn_v_heads * k_gdn_head_dim;
    const int gdn_qkv = 2 * gdn_key + gdn_val;
    for (int il = 0; il < k_layers; ++il) {
        const std::string lp = "model.layers." + std::to_string(il) + ".";
        add_hc(f, lp + "attn_hyper_connection.", true);
        add_hc(f, lp + "mlp_hyper_connection.", true);
        if ((il + 1) % k_full_interval == 0) {
            const std::string ap = lp + "self_attn.";
            f.add(ap + "q_proj.weight", {k_q_heads * k_head_dim * 2, k_hidden});
            f.add(ap + "k_proj.weight", {k_kv_heads * k_head_dim, k_hidden});
            f.add(ap + "v_proj.weight", {k_kv_heads * k_head_dim, k_hidden});
            f.add(ap + "o_proj.weight", {k_hidden, k_q_heads * k_head_dim});
            f.add(ap + "q_norm.weight", {k_head_dim}, 0.02f);
            f.add(ap + "k_norm.weight", {k_head_dim}, 0.02f);
            f.add(ap + "indexer.index_qk_proj.weight",
                  {(k_idx_q_heads + k_idx_kv_heads) * k_idx_head_dim, k_hidden});
            f.add(ap + "indexer.q_layernorm.weight", {k_idx_head_dim}, 0.02f);
            f.add(ap + "indexer.k_layernorm.weight", {k_idx_head_dim}, 0.02f);
        } else {
            const std::string gp = lp + "linear_attn.";
            f.add(gp + "in_proj_qkv.weight", {gdn_qkv, k_hidden});
            f.add(gp + "in_proj_z.weight", {gdn_val, k_hidden});
            f.add(gp + "in_proj_b.weight", {k_gdn_v_heads, k_hidden});
            f.add(gp + "in_proj_a.weight", {k_gdn_v_heads, k_hidden});
            f.add(gp + "conv1d.weight", {gdn_qkv, 1, k_gdn_conv_k}, 0.3f);
            f.add(gp + "A_log", {k_gdn_v_heads}, 0.1f, 0.5f);
            f.add(gp + "dt_bias", {k_gdn_v_heads}, 0.1f);
            f.add(gp + "norm.weight", {k_gdn_head_dim}, 0.02f, 1.0f);
            f.add(gp + "out_proj.weight", {k_hidden, gdn_val});
        }
        const std::string mp = lp + "mlp.";
        f.add(mp + "gate.weight", {k_experts, k_hidden}, 0.05f);
        const std::string first_mp = "model.layers.0.mlp.";
        if (il == 0) {
            f.add(mp + "experts.gate_up_proj", {k_experts, 2 * k_moe_inter, k_hidden});
            f.add(mp + "experts.down_proj", {k_experts, k_hidden, k_moe_inter});
        } else {
            f.add_alias(mp + "experts.gate_up_proj", {k_experts, 2 * k_moe_inter, k_hidden},
                        first_mp + "experts.gate_up_proj");
            f.add_alias(mp + "experts.down_proj", {k_experts, k_hidden, k_moe_inter},
                        first_mp + "experts.down_proj");
        }
        f.add(mp + "shared_expert.gate_proj.weight", {k_moe_inter, k_hidden});
        f.add(mp + "shared_expert.up_proj.weight", {k_moe_inter, k_hidden});
        f.add(mp + "shared_expert.down_proj.weight", {k_hidden, k_moe_inter});
        f.add(mp + "shared_expert_gate.weight", {1, k_hidden}, 0.05f);
    }
    f.write(dir / "model.safetensors");
}

void write_synthetic_dflash2(const std::filesystem::path& dir) {
    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\""
            << ",\"hidden_size\":" << k_hidden << ",\"intermediate_size\":" << k_dflash_inter
            << ",\"num_hidden_layers\":" << k_dflash_layers
            << ",\"num_attention_heads\":" << k_dflash_q_heads
            << ",\"num_key_value_heads\":" << k_dflash_kv_heads
            << ",\"head_dim\":" << k_dflash_head_dim << ",\"vocab_size\":" << k_vocab
            << ",\"sliding_window\":2048,\"use_sliding_window\":true,\"is_causal\":true"
            << ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000000"
            << ",\"dflash_config\":{\"block_size\":" << k_dflash_block_size
            << ",\"mask_token_id\":" << k_dflash_mask_token
            << ",\"conv_kernel_size\":" << k_dflash_conv_k
            << ",\"conv_group_size\":" << k_dflash_conv_group
            << ",\"selector_rank\":" << k_dflash_rank
            << ",\"selector_top_k\":" << k_dflash_top_k
            << ",\"output_multiplier\":1.0,\"target_layer_ids\":[";
        for (std::size_t i = 0; i < k_tap_layers.size(); ++i) {
            if (i > 0) cfg << ",";
            cfg << k_tap_layers[i];
        }
        cfg << "]}}";
    }
    SafetensorsFile f(0xdf1a5200ULL);
    const int num_taps = static_cast<int>(k_tap_layers.size());
    const int q_dim = k_dflash_q_heads * k_dflash_head_dim;
    const int kv_dim = k_dflash_kv_heads * k_dflash_head_dim;
    const int conv_proj = 2 * k_dflash_conv_k * (k_hidden / k_dflash_conv_group);
    f.add("fc.weight", {k_hidden, num_taps * k_hidden}, 0.02f);
    f.add("hidden_norm.weight", {k_hidden}, 0.02f, 1.0f);
    f.add("norm.weight", {k_hidden}, 0.02f, 1.0f);
    f.add("candidate_selector.hidden_projection.weight", {k_dflash_rank, k_hidden}, 0.02f);
    f.add("candidate_selector.predecessor_codebook", {k_vocab, k_dflash_rank}, 0.02f);
    f.add("candidate_selector.successor_codebook", {k_vocab, k_dflash_rank}, 0.02f);
    for (int l = 0; l < k_dflash_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        f.add(p + "input_layernorm.weight", {k_hidden}, 0.02f, 1.0f);
        f.add(p + "post_attention_layernorm.weight", {k_hidden}, 0.02f, 1.0f);
        f.add(p + "self_attn.q_norm.weight", {k_dflash_head_dim}, 0.02f, 1.0f);
        f.add(p + "self_attn.k_norm.weight", {k_dflash_head_dim}, 0.02f, 1.0f);
        f.add(p + "self_attn.q_proj.weight", {q_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.k_proj.weight", {kv_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.v_proj.weight", {kv_dim, k_hidden}, 0.02f);
        f.add(p + "self_attn.o_proj.weight", {k_hidden, q_dim}, 0.02f);
        f.add(p + "mlp.gate_proj.weight", {k_dflash_inter, k_hidden}, 0.02f);
        f.add(p + "mlp.up_proj.weight", {k_dflash_inter, k_hidden}, 0.02f);
        f.add(p + "mlp.down_proj.weight", {k_hidden, k_dflash_inter}, 0.02f);
        f.add(p + "attention_conv.base_kernel", {2, k_dflash_conv_k, k_hidden}, 0.02f);
        f.add(p + "attention_conv.kernel_projection.weight", {conv_proj, k_hidden}, 0.02f);
        f.add(p + "mlp_conv.base_kernel", {2, k_dflash_conv_k, k_hidden}, 0.02f);
        f.add(p + "mlp_conv.kernel_projection.weight", {conv_proj, k_hidden}, 0.02f);
    }
    f.write(dir / "model.safetensors");
}

Options synthetic_options(const std::filesystem::path& dir, bool graphs, bool pp) {
    Options opt = make_base_options(dir, 2048, graphs, false);
    opt.overrides.prefill_chunk_tokens = 96;
    if (pp) {
        opt.devices = {0, 1};
        opt.parallel = ParallelMode::pp;
    }
    return opt;
}

std::vector<int32_t> synth_ids(uint64_t seed, int n) {
    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(500 + (s % (k_vocab - 1000)));
    }
    return ids;
}

int argmax_of(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return worst;
}

double logits_spread(const std::vector<float>& v) {
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    return static_cast<double>(*hi - *lo);
}

void compare_logits(const std::filesystem::path& dir, bool graphs) {
    const std::vector<int32_t> prompt = synth_ids(41, 300);
    std::vector<std::vector<float>> single_logits;
    std::vector<int32_t> fed;
    {
        validate::LogitsSession s(synthetic_options(dir, graphs, false));
        single_logits.push_back(s.prefill_logits(prompt));
        int pos = static_cast<int>(prompt.size());
        for (int step = 0; step < 6; ++step) {
            const int32_t tok = static_cast<int32_t>(argmax_of(single_logits.back()));
            fed.push_back(tok);
            single_logits.push_back(s.decode_logits(tok, pos++));
        }
    }
    std::vector<std::vector<float>> pp_logits;
    {
        validate::LogitsSession s(synthetic_options(dir, graphs, true));
        pp_logits.push_back(s.prefill_logits(prompt));
        int pos = static_cast<int>(prompt.size());
        for (const int32_t tok : fed) pp_logits.push_back(s.decode_logits(tok, pos++));
    }
    SEPPIA_TEST_EQ(single_logits.size(), pp_logits.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < single_logits.size(); ++i) {
        const double spread = logits_spread(single_logits[i]);
        std::printf("  position %zu: logits spread=%.4f argmax=%d\n", i, spread,
                    argmax_of(single_logits[i]));
        SEPPIA_TEST_CHECK(spread > 1e-3);
        const double diff = max_abs_diff(single_logits[i], pp_logits[i]);
        worst = std::max(worst, diff);
        SEPPIA_TEST_CHECK(diff < 1e-2);
        SEPPIA_TEST_EQ(argmax_of(single_logits[i]), argmax_of(pp_logits[i]));
    }
    std::printf("PASS logits graphs=%d: %zu positions, max|single-pp|=%.3e (spread %.3f)\n",
                graphs ? 1 : 0, single_logits.size(), worst, logits_spread(single_logits[0]));
}

GenOut generate_with(Engine& e, const std::vector<int32_t>& ids, int n) {
    return run_generate(e, ids, n, greedy_sampling());
}

struct TurnPrompts {
    std::vector<int32_t> repeated;
    std::vector<int32_t> extended;
    std::vector<int32_t> diverged;
};

TurnPrompts make_turn_prompts() {
    const std::vector<int32_t> base = synth_ids(77, 200);
    TurnPrompts p;
    for (int r = 0; r < 4; ++r) {
        p.repeated.insert(p.repeated.end(), base.begin(), base.begin() + 48);
    }
    p.extended = p.repeated;
    p.extended.insert(p.extended.end(), base.begin() + 100, base.begin() + 130);
    p.diverged.assign(p.repeated.begin(), p.repeated.begin() + 150);
    p.diverged.insert(p.diverged.end(), base.begin() + 150, base.begin() + 170);
    return p;
}

std::vector<GenOut> compare_plain_generation(const std::filesystem::path& dir, bool graphs) {
    const TurnPrompts p = make_turn_prompts();
    auto run = [&](bool pp) {
        auto engine = open_engine(synthetic_options(dir, graphs, pp));
        std::vector<GenOut> outs;
        outs.push_back(generate_with(*engine, p.repeated, 40));
        outs.push_back(generate_with(*engine, p.extended, 24));
        outs.push_back(generate_with(*engine, p.diverged, 24));
        outs.push_back(generate_with(*engine, p.repeated, 24));
        return outs;
    };
    const std::vector<GenOut> single = run(false);
    const std::vector<GenOut> pp = run(true);
    SEPPIA_TEST_EQ(single.size(), pp.size());
    for (std::size_t i = 0; i < single.size(); ++i) {
        SEPPIA_TEST_CHECK(!single[i].tokens.empty());
        SEPPIA_TEST_CHECK(single[i].tokens == pp[i].tokens);
        SEPPIA_TEST_EQ(static_cast<int>(single[i].stats.reuse), static_cast<int>(pp[i].stats.reuse));
    }
    std::printf("PASS plain generation graphs=%d: reuse modes", graphs ? 1 : 0);
    for (const GenOut& g : pp) std::printf(" %s", std::string(name_of(g.stats.reuse)).c_str());
    std::printf("\n");
    return single;
}

void verify_greedy_parity(const std::filesystem::path& dir, std::span<const int32_t> prompt,
                          std::span<const int32_t> spec_tokens,
                          std::span<const int32_t> plain_tokens,
                          std::unique_ptr<validate::LogitsSession>& session) {
    const std::size_t n = std::min(spec_tokens.size(), plain_tokens.size());
    if (std::equal(spec_tokens.begin(), spec_tokens.begin() + static_cast<std::ptrdiff_t>(n),
                   plain_tokens.begin())) {
        return;
    }
    if (!session) session = std::make_unique<validate::LogitsSession>(synthetic_options(dir, true, false));
    std::vector<float> logits = session->prefill_logits(prompt);
    for (std::size_t k = 0; k < n; ++k) {
        if (k > 0) {
            logits = session->decode_logits(spec_tokens[k - 1], static_cast<int>(prompt.size() + k - 1));
        }
        const auto best_it = std::max_element(logits.begin(), logits.end());
        const int32_t best = static_cast<int32_t>(best_it - logits.begin());
        if (best == spec_tokens[k]) continue;
        const double gap = static_cast<double>(*best_it) -
                           static_cast<double>(logits[static_cast<std::size_t>(spec_tokens[k])]);
        std::printf("  dflash2 vs m=1 near-tie at step %zu: best=%d spec=%d gap=%.4f\n", k, best,
                    spec_tokens[k], gap);
        SEPPIA_TEST_CHECK(gap <= 0.05);
    }
}

void compare_dflash2_generation(const std::filesystem::path& dir,
                                const std::filesystem::path& dflash_dir, bool graphs,
                                bool auto_detect, const std::vector<GenOut>& greedy_ref) {
    const TurnPrompts p = make_turn_prompts();
    const std::array<std::span<const int32_t>, 4> prompts = {
        p.repeated, p.extended, p.diverged, p.repeated};
    auto run = [&](bool pp) {
        Options opt = synthetic_options(dir, graphs, pp);
        if (auto_detect) {
            opt.preset = gpu::Preset::none;
            opt.overrides.drafter = std::nullopt;
        } else {
            opt.overrides.drafter = draft::Kind::dflash2;
        }
        opt.drafter.weights_path = dflash_dir;
        opt.drafter.max_tokens = k_dflash_block_size - 1;
        opt.drafter.min_confidence = 0.0f;
        opt.drafter.min_confidence_explicit = true;
        auto engine = open_engine(opt);
        SEPPIA_TEST_EQ(static_cast<int>(engine->live_stats().drafter),
                       static_cast<int>(draft::Kind::dflash2));
        std::vector<GenOut> outs;
        outs.push_back(generate_with(*engine, p.repeated, 32));
        outs.push_back(generate_with(*engine, p.extended, 20));
        outs.push_back(generate_with(*engine, p.diverged, 20));
        outs.push_back(generate_with(*engine, p.repeated, 20));
        return outs;
    };
    const std::vector<GenOut> single = run(false);
    const std::vector<GenOut> pp = run(true);
    SEPPIA_TEST_EQ(single.size(), pp.size());
    std::unique_ptr<validate::LogitsSession> oracle;
    int rounds = 0;
    int accepted = 0;
    for (std::size_t i = 0; i < single.size(); ++i) {
        SEPPIA_TEST_CHECK(!single[i].tokens.empty());
        SEPPIA_TEST_CHECK(single[i].tokens == pp[i].tokens);
        SEPPIA_TEST_EQ(static_cast<int>(single[i].stats.reuse), static_cast<int>(pp[i].stats.reuse));
        SEPPIA_TEST_EQ(single[i].stats.spec_rounds, pp[i].stats.spec_rounds);
        SEPPIA_TEST_EQ(single[i].stats.spec_accepted_tokens, pp[i].stats.spec_accepted_tokens);
        if (!auto_detect && i < greedy_ref.size()) {
            verify_greedy_parity(dir, prompts[i], single[i].tokens, greedy_ref[i].tokens, oracle);
        }
        rounds += pp[i].stats.spec_rounds;
        accepted += pp[i].stats.spec_accepted_tokens;
    }
    SEPPIA_TEST_CHECK(rounds > 0);
    std::printf("PASS dflash2 graphs=%d auto=%d: reuse modes", graphs ? 1 : 0, auto_detect ? 1 : 0);
    for (const GenOut& g : pp) std::printf(" %s", std::string(name_of(g.stats.reuse)).c_str());
    std::printf(", spec rounds=%d accepted=%d\n", rounds, accepted);
}

class TapProbeDrafter final : public draft::Drafter {
  public:
    TapProbeDrafter(int device, std::vector<std::vector<int32_t>> scripted)
        : device_(device), scripted_(std::move(scripted)) {
        const cuda::ScopedDevice guard(device_);
        dev_tokens_ = cuda::DeviceBuffer(static_cast<std::size_t>(k_dflash_block_size) * sizeof(int32_t));
    }

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return k_tap_layers; }
    int max_tokens() const noexcept override { return k_dflash_block_size - 1; }
    uint64_t fingerprint_hash() const noexcept override { return 0x7a9001ULL; }

    draft::Proposal proposal_buffers() const noexcept override {
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = static_cast<const int32_t*>(dev_tokens_.data());
        p.max_tokens = k_dflash_block_size - 1;
        p.host_count = 0;
        return p;
    }

    void reset(Stream) override {
        prefill_taps_.clear();
        decode_taps_.clear();
        round_ = 0;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        SEPPIA_TEST_CHECK(!tokens.empty() && taps_bf16_dev != nullptr);
        const std::size_t row_elems = k_tap_layers.size() * static_cast<std::size_t>(k_hidden);
        SEPPIA_TEST_EQ(prefill_taps_.size(), static_cast<std::size_t>(start_token_pos) * row_elems);
        capture_taps(taps_bf16_dev, static_cast<int>(tokens.size()), stream, prefill_taps_);
    }

    draft::Proposal propose(int32_t, int, float, uint64_t, Stream stream) override {
        return emit_scripted(stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens, const int32_t*,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos, float,
                            uint64_t, Stream stream) override {
        SEPPIA_TEST_CHECK(!verified_tokens.empty() && verified_taps_bf16_dev != nullptr &&
                          first_verified_pos >= 1);
        capture_taps(verified_taps_bf16_dev, static_cast<int>(verified_tokens.size()), stream,
                     decode_taps_);
        return emit_scripted(stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t*,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        SEPPIA_TEST_CHECK(verified_taps_bf16_dev != nullptr && first_accepted_pos >= 1);
        capture_taps(verified_taps_bf16_dev, static_cast<int>(accepted_tokens.size()) + 1, stream,
                     decode_taps_);
    }

    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

    const std::vector<uint16_t>& prefill_taps() const noexcept { return prefill_taps_; }
    const std::vector<uint16_t>& decode_taps() const noexcept { return decode_taps_; }

  private:
    draft::Proposal emit_scripted(Stream stream) {
        draft::Proposal p = proposal_buffers();
        if (round_ >= scripted_.size() || scripted_[round_].empty()) {
            ++round_;
            p.host_count = 0;
            return p;
        }
        const std::vector<int32_t>& toks = scripted_[round_++];
        const int k = static_cast<int>(toks.size());
        SEPPIA_TEST_CHECK(k <= k_dflash_block_size - 1);
        const cuda::ScopedDevice guard(device_);
        CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), toks.data(),
                                   static_cast<std::size_t>(k) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        p.host_count = k;
        return p;
    }

    void capture_taps(const uint16_t* taps_dev, int rows, Stream stream,
                      std::vector<uint16_t>& dst) {
        const std::size_t elems =
            static_cast<std::size_t>(rows) * k_tap_layers.size() * static_cast<std::size_t>(k_hidden);
        const std::size_t base = dst.size();
        dst.resize(base + elems);
        const cuda::ScopedDevice guard(device_);
        CUDA_CHECK(cudaMemcpyAsync(dst.data() + base, taps_dev, elems * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);
    }

    int device_ = 0;
    cuda::DeviceBuffer dev_tokens_;
    std::vector<std::vector<int32_t>> scripted_;
    std::size_t round_ = 0;
    std::vector<uint16_t> prefill_taps_;
    std::vector<uint16_t> decode_taps_;
};

void verify_tap_buffers(const char* tag, const std::vector<uint16_t>& single_taps,
                        const std::vector<uint16_t>& pp_taps, int rows) {
    const std::size_t n_taps = k_tap_layers.size();
    const std::size_t expect = static_cast<std::size_t>(rows) * n_taps * static_cast<std::size_t>(k_hidden);
    SEPPIA_TEST_EQ(single_taps.size(), expect);
    SEPPIA_TEST_EQ(pp_taps.size(), expect);

    double overall_worst = 0.0;
    for (std::size_t slot = 0; slot < n_taps; ++slot) {
        float lo = 1e30f;
        float hi = -1e30f;
        double slot_worst = 0.0;
        for (int r = 0; r < rows; ++r) {
            const std::size_t off =
                (static_cast<std::size_t>(r) * n_taps + slot) * static_cast<std::size_t>(k_hidden);
            for (int d = 0; d < k_hidden; ++d) {
                const float a = bf16_to_f32(single_taps[off + static_cast<std::size_t>(d)]);
                const float b = bf16_to_f32(pp_taps[off + static_cast<std::size_t>(d)]);
                SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(b));
                lo = std::min(lo, a);
                hi = std::max(hi, a);
                slot_worst = std::max(slot_worst, static_cast<double>(std::fabs(a - b)));
            }
        }
        SEPPIA_TEST_CHECK(static_cast<double>(hi - lo) > 1e-3);
        SEPPIA_TEST_CHECK(slot_worst < 1e-2);
        overall_worst = std::max(overall_worst, slot_worst);
    }
    std::printf("PASS %s taps: rows=%d slots=%zu (incl GPU0 boundary layer %d), max|single-pp|=%.3e\n",
                tag, rows, n_taps, k_tap_layers[0], overall_worst);
}

void compare_taps_and_spec_rollback(const std::filesystem::path& dir) {
    const std::vector<int32_t> prompt = synth_ids(99, 220);
    constexpr int k_gen = 12;

    std::vector<int32_t> truth;
    {
        auto eng = open_engine(synthetic_options(dir, true, false));
        truth = generate_with(*eng, prompt, k_gen).tokens;
    }
    SEPPIA_TEST_EQ(truth.size(), static_cast<std::size_t>(k_gen));
    auto wrong_tok = [](int32_t t) noexcept -> int32_t { return (t + 777) % (k_vocab - 100) + 10; };

    const std::vector<std::vector<int32_t>> scripted = {
        {truth[1], truth[2], wrong_tok(truth[3])},
        {wrong_tok(truth[4]), wrong_tok(truth[5]), wrong_tok(truth[6])},
        {truth[5], truth[6], truth[7]},
        {truth[9], wrong_tok(truth[10])},
    };

    struct RunResult {
        std::vector<int32_t> tokens;
        models::SpecStats stats{};
        std::vector<uint16_t> prefill_taps;
        std::vector<uint16_t> decode_taps;
    };

    auto run = [&](bool pp) -> RunResult {
        Options opt = synthetic_options(dir, true, pp);
        opt.overrides.drafter = draft::Kind::dflash2;
        const std::vector<int> devs = resolved_devices(opt);
        CUDA_CHECK(cudaSetDevice(devs.front()));
        const gpu::Facts facts = gpu::read(devs.front());
        const ResolvedOptions resolved = resolve_options(opt, facts);
        register_builtin_models();
        const models::RuntimeConfig cfg = make_runtime_config(resolved, facts, false, true);
        auto rt = models::open_model(cfg, edit::Plan{});
        const int hd = rt->head_device() >= 0 ? rt->head_device() : devs.front();
        CUDA_CHECK(cudaSetDevice(hd));

        TapProbeDrafter probe(hd, scripted);
        rt->bind_drafter(&probe);
        rt->finalize_ctx_and_graphs(2048);

        const models::PrefillRequest req{
            .tokens = prompt,
            .images = {},
            .start_pos = 0,
            .record_taps = true,
            .cancel = {},
        };
        const models::PrefillResult pre = rt->prefill(req, &probe);
        RunResult out;
        out.stats = rt->run_spec_decode(
            pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, greedy_sampling(), {},
            probe,
            [&](std::span<const int32_t> chunk) {
                out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
                return true;
            },
            CancelToken{});
        cuda::sync_download(rt->stream());
        out.prefill_taps = probe.prefill_taps();
        out.decode_taps = probe.decode_taps();
        return out;
    };

    const RunResult single = run(false);
    const RunResult pp = run(true);
    SEPPIA_TEST_CHECK(single.tokens == truth);
    SEPPIA_TEST_CHECK(pp.tokens == truth);
    SEPPIA_TEST_EQ(single.stats.rounds, pp.stats.rounds);
    SEPPIA_TEST_EQ(single.stats.accepted_tokens, pp.stats.accepted_tokens);
    SEPPIA_TEST_EQ(pp.stats.accepted_tokens, 6);
    verify_tap_buffers("prefill", single.prefill_taps, pp.prefill_taps,
                       static_cast<int>(prompt.size()));
    verify_tap_buffers("decode_spec", single.decode_taps, pp.decode_taps, k_gen - 1);
    std::printf("PASS spec rollback+taps: rounds=%d accepted=%d/%d (partial+zero+full verified)\n",
                pp.stats.rounds, pp.stats.accepted_tokens, k_gen - 1);
}

class RepeatPenaltyDrafter final : public draft::Drafter {
  public:
    RepeatPenaltyDrafter(int device, std::vector<int32_t> truth, std::vector<int32_t> prompt)
        : device_(device), truth_(std::move(truth)), prompt_(std::move(prompt)) {
        const cuda::ScopedDevice guard(device_);
        dev_tokens_ =
            cuda::DeviceBuffer(static_cast<std::size_t>(k_dflash_block_size) * sizeof(int32_t));
    }

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return k_dflash_block_size - 1; }
    uint64_t fingerprint_hash() const noexcept override { return 0xFA179901ULL; }

    draft::Proposal proposal_buffers() const noexcept override {
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = static_cast<const int32_t*>(dev_tokens_.data());
        p.max_tokens = k_dflash_block_size - 1;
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
        const int next_idx = (first_verified_pos - static_cast<int>(prompt_.size())) +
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
            const cuda::ScopedDevice guard(device_);
            CUDA_CHECK(cudaMemcpyAsync(dev_tokens_.data(), host_tokens_.data(),
                                       toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_download(stream);
        }
        return p;
    }

    int device_ = 0;
    std::vector<int32_t> truth_;
    std::vector<int32_t> prompt_;
    cuda::DeviceBuffer dev_tokens_;
    std::array<int32_t, k_dflash_block_size> host_tokens_{};
    int round_ = 0;
};

void compare_fused_argmax_penalties(const std::filesystem::path& dir) {
    std::vector<int32_t> prompt = synth_ids(131, 180);
    constexpr int k_gen = 16;

    Sampling pen_sampling{};
    pen_sampling.temperature = 0.0f;
    pen_sampling.repetition_penalty = 8.0f;
    pen_sampling.frequency_penalty = 4.0f;
    pen_sampling.presence_penalty = 4.0f;
    const kernels::head::PenaltyParams head_pen{
        pen_sampling.presence_penalty, pen_sampling.frequency_penalty,
        pen_sampling.repetition_penalty};

    std::vector<int32_t> unpen_truth;
    {
        auto eng = open_engine(synthetic_options(dir, true, false));
        for (int attempt = 0; attempt < 8; ++attempt) {
            unpen_truth = generate_with(*eng, prompt, k_gen).tokens;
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
        validate::LogitsSession sess(synthetic_options(dir, true, false));
        const cuda::ScopedDevice guard(0);
        std::vector<uint32_t> pen_state(static_cast<std::size_t>(k_vocab), 0u);
        for (int32_t id : prompt) {
            if (id >= 0 && id < k_vocab) pen_state[static_cast<std::size_t>(id)] |= 0x80000000u;
        }
        cuda::DeviceBuffer d_pen(static_cast<std::size_t>(k_vocab) * sizeof(uint32_t));
        cuda::DeviceBuffer d_logits(static_cast<std::size_t>(k_vocab) * sizeof(float));
        cuda::DeviceBuffer d_tok(sizeof(int32_t));
        cuda::OwnedStream st = cuda::OwnedStream::create();
        CUDA_CHECK(cudaMemcpyAsync(d_pen.data(), pen_state.data(),
                                   pen_state.size() * sizeof(uint32_t), cudaMemcpyHostToDevice,
                                   st.get()));

        std::vector<float> logits = sess.prefill_logits(prompt);
        std::vector<float> pen_logits(static_cast<std::size_t>(k_vocab));
        int pos = static_cast<int>(prompt.size());
        for (int step = 0; step < k_gen; ++step) {
            CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), logits.data(),
                                       static_cast<std::size_t>(k_vocab) * sizeof(float),
                                       cudaMemcpyHostToDevice, st.get()));
            kernels::head::apply_penalties(static_cast<float*>(d_logits.data()), 1, k_vocab,
                                           k_vocab, static_cast<const uint32_t*>(d_pen.data()),
                                           nullptr, head_pen, st.get());
            CUDA_CHECK(cudaMemcpyAsync(pen_logits.data(), d_logits.data(),
                                       static_cast<std::size_t>(k_vocab) * sizeof(float),
                                       cudaMemcpyDeviceToHost, st.get()));
            cuda::sync_download(st.get());
            const int32_t best = static_cast<int32_t>(argmax_of(pen_logits));
            full_oracle.push_back(best);
            if (step + 1 < k_gen) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok.data(), &best, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, st.get()));
                kernels::head::add_generated_tokens(static_cast<uint32_t*>(d_pen.data()), k_vocab,
                                                    static_cast<const int32_t*>(d_tok.data()), 1,
                                                    st.get());
                cuda::sync_download(st.get());
                logits = sess.decode_logits(best, pos++);
            }
        }
    }
    SEPPIA_TEST_EQ(full_oracle.size(), static_cast<std::size_t>(k_gen));
    SEPPIA_TEST_CHECK(full_oracle != unpen_truth);

    struct ModeResult {
        std::vector<int32_t> plain_toks;
        std::vector<int32_t> topk1_toks;
        std::vector<int32_t> spec_toks;
        models::SpecStats spec_stats{};
        std::array<int32_t, 4> full_m4_argmax{};
    };

    auto run_mode = [&](bool pp) -> ModeResult {
        auto open_rt = [&](bool enable_spec) {
            Options opt = synthetic_options(dir, true, pp);
            if (enable_spec) opt.overrides.drafter = draft::Kind::dflash2;
            const std::vector<int> devs = resolved_devices(opt);
            const cuda::ScopedDevice dev0_guard(devs.front());
            const gpu::Facts facts = gpu::read(devs.front());
            const ResolvedOptions resolved = resolve_options(opt, facts);
            register_builtin_models();
            const models::RuntimeConfig cfg =
                make_runtime_config(resolved, facts, false, enable_spec);
            return models::open_model(cfg, edit::Plan{});
        };

        ModeResult res;
        {
            auto rt = open_rt(false);
            const int hd = rt->head_device() >= 0 ? rt->head_device() : 0;
            const cuda::ScopedDevice head_guard(hd);
            rt->finalize_ctx_and_graphs(2048);

            const models::PrefillResult pre =
                rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
            perf::state().reset();
            (void)rt->run_plain_decode(
                pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, pen_sampling, {},
                [&](std::span<const int32_t> chunk) {
                    res.plain_toks.insert(res.plain_toks.end(), chunk.begin(), chunk.end());
                    return true;
                },
                CancelToken{}, prompt);
            SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);

            Sampling topk1_pen = pen_sampling;
            topk1_pen.temperature = 0.7f;
            topk1_pen.top_k = 1;
            topk1_pen.seed = 42ULL;
            rt->reset_state();
            const models::PrefillResult pre2 =
                rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
            perf::state().reset();
            (void)rt->run_plain_decode(
                pre2.last_logits_dev, static_cast<int>(prompt.size()), k_gen, topk1_pen, {},
                [&](std::span<const int32_t> chunk) {
                    res.topk1_toks.insert(res.topk1_toks.end(), chunk.begin(), chunk.end());
                    return true;
                },
                CancelToken{}, prompt);
            SEPPIA_TEST_CHECK(perf::state().decode_graph.seen && !perf::state().decode_graph.off);

            rt->reset_state();
            (void)rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}});
            const std::array<int32_t, 4> batch_rep = {
                full_oracle[0], full_oracle[1], full_oracle[1], full_oracle[1]};
            rt->set_inputs(batch_rep, static_cast<int>(prompt.size()));
            const float* full_m4_dev = rt->run_step(4);

            const Stream s = rt->stream();
            const std::size_t m4_elems = 4u * static_cast<std::size_t>(k_vocab);
            cuda::DeviceBuffer d_logits(m4_elems * sizeof(float));
            CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), full_m4_dev, m4_elems * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
            std::vector<uint32_t> pen_state(static_cast<std::size_t>(k_vocab), 0u);
            for (int32_t id : prompt) {
                if (id >= 0 && id < k_vocab) {
                    pen_state[static_cast<std::size_t>(id)] |= 0x80000000u;
                }
            }
            pen_state[static_cast<std::size_t>(full_oracle[0])] += 1u;
            cuda::DeviceBuffer d_pen(pen_state.size() * sizeof(uint32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_pen.data(), pen_state.data(),
                                       pen_state.size() * sizeof(uint32_t), cudaMemcpyHostToDevice,
                                       s));
            const std::array<int32_t, 3> drafts = {full_oracle[1], full_oracle[1], full_oracle[1]};
            cuda::DeviceBuffer d_drafts(drafts.size() * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(d_drafts.data(), drafts.data(),
                                       drafts.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            kernels::head::apply_penalties(static_cast<float*>(d_logits.data()), 4, k_vocab,
                                           k_vocab, static_cast<const uint32_t*>(d_pen.data()),
                                           static_cast<const int32_t*>(d_drafts.data()), head_pen,
                                           s);
            std::vector<float> got_m4(m4_elems);
            CUDA_CHECK(cudaMemcpyAsync(got_m4.data(), d_logits.data(), m4_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            for (int r = 0; r < 4; ++r) {
                const auto begin = got_m4.begin() + static_cast<std::ptrdiff_t>(r * k_vocab);
                res.full_m4_argmax[static_cast<std::size_t>(r)] =
                    static_cast<int32_t>(std::max_element(begin, begin + k_vocab) - begin);
            }
        }
        {
            auto rt = open_rt(true);
            const int hd = rt->head_device() >= 0 ? rt->head_device() : 0;
            const cuda::ScopedDevice head_guard(hd);
            RepeatPenaltyDrafter drafter(hd, full_oracle, prompt);
            rt->bind_drafter(&drafter);
            rt->finalize_ctx_and_graphs(2048);

            const models::PrefillResult pre =
                rt->prefill(models::PrefillRequest{prompt, {}, 0, false, {}}, &drafter);
            perf::state().reset();
            res.spec_stats = rt->run_spec_decode(
                pre.last_logits_dev, static_cast<int>(prompt.size()), k_gen, pen_sampling, {},
                drafter,
                [&](std::span<const int32_t> chunk) {
                    res.spec_toks.insert(res.spec_toks.end(), chunk.begin(), chunk.end());
                    return true;
                },
                CancelToken{}, prompt);
            rt->bind_drafter(nullptr);
            SEPPIA_TEST_CHECK(perf::state().spec_graph.seen && !perf::state().spec_graph.off);
        }
        return res;
    };

    const ModeResult single = run_mode(false);
    const ModeResult pp = run_mode(true);

    SEPPIA_TEST_CHECK(single.plain_toks == full_oracle);
    SEPPIA_TEST_CHECK(pp.plain_toks == full_oracle);
    SEPPIA_TEST_CHECK(single.topk1_toks == full_oracle);
    SEPPIA_TEST_CHECK(pp.topk1_toks == full_oracle);
    SEPPIA_TEST_CHECK(single.spec_toks == full_oracle);
    SEPPIA_TEST_CHECK(pp.spec_toks == full_oracle);
    SEPPIA_TEST_EQ(single.spec_stats.rounds, pp.spec_stats.rounds);
    SEPPIA_TEST_EQ(single.spec_stats.accepted_tokens, pp.spec_stats.accepted_tokens);
    SEPPIA_TEST_CHECK(pp.spec_stats.accepted_tokens > 0);
    SEPPIA_TEST_EQ(single.full_m4_argmax[0], full_oracle[1]);
    SEPPIA_TEST_EQ(single.full_m4_argmax[1], full_oracle[2]);
    SEPPIA_TEST_CHECK(single.full_m4_argmax == pp.full_m4_argmax);

    std::printf(
        "PASS fused_argmax penalties (single + PP): m=1 & m=4 repeated drafts exact vs "
        "full_logits+apply_penalties, rounds=%d accepted=%d\n",
        pp.spec_stats.rounds, pp.spec_stats.accepted_tokens);
}

}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        std::printf("SKIP: needs 2 CUDA devices (found %d)\n", count);
        return seppia::test::k_skip_code;
    }
    return seppia::test::run("model_pp_synthetic", [] {
        const seppia::test::TempDir dir("seppia_pp_synth");
        const seppia::test::TempDir dflash_dir("seppia_pp_dflash2");
        write_synthetic_checkpoint(dir.path());
        write_synthetic_dflash2(dflash_dir.path());

        compare_logits(dir.path(), true);
        compare_logits(dir.path(), false);
        const std::vector<GenOut> greedy = compare_plain_generation(dir.path(), true);
        compare_taps_and_spec_rollback(dir.path());
        compare_fused_argmax_penalties(dir.path());
        compare_dflash2_generation(dir.path(), dflash_dir.path(), true, false, greedy);
        compare_dflash2_generation(dir.path(), dflash_dir.path(), false, true, greedy);
    });
}
