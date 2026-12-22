#include "models/common/dflash2.h"

#include "core/host/check.h"
#include "core/host/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace seppia::dflash2 {
namespace {

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch == "DFlash2DraftModel" || arch == "DFlash2BeamDraftModel" ||
           arch == "MiniMaxDFlash2DraftModel";
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    SEPPIA_CHECK(in.good(), "dflash2: failed to open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
}

constexpr std::size_t dense_matrix_bytes(int rows, int cols, weights::DenseFormat fmt,
                                         int int4_group_elems = 128) noexcept {
    if (rows <= 0 || cols <= 0) return 0u;
    const std::size_t r = static_cast<std::size_t>(rows);
    const std::size_t c = static_cast<std::size_t>(cols);
    if (fmt == weights::DenseFormat::bf16) {
        return align_slot_bytes(r * c * sizeof(uint16_t));
    }
    if (fmt == weights::DenseFormat::int4) {
        const std::size_t grp = (int4_group_elems == 32) ? 32u : 128u;
        const std::size_t q_bytes = align_slot_bytes(r * (c / 2u));
        const std::size_t s_bytes = align_slot_bytes(r * (c / grp) * sizeof(uint16_t));
        return q_bytes + s_bytes;
    }
    return align_slot_bytes(r * c) + align_slot_bytes(r * sizeof(float));
}

}

int Config::effective_ring_slots(int max_ctx_tokens) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (use_sliding_window && sliding_window > 0) return sliding_window;
    return base;
}

int Config::effective_ring_slots(int max_ctx_tokens, int num_slots) const noexcept {
    const int single = effective_ring_slots(max_ctx_tokens);
    if (num_slots <= 1) return single;
    const int cap =
        (sliding_window > 0) ? std::min(sliding_window, k_multi_slot_max_ring) : k_multi_slot_max_ring;
    const int base = std::min(std::max(max_ctx_tokens, block_size), single);
    return std::max(block_size, std::min(base, cap));
}

CodebookLayout plan_codebook_layout(int vocab_size, int selector_rank,
                                    weights::DenseFormat fmt) noexcept {
    CodebookLayout out{};
    if (vocab_size <= 0 || selector_rank <= 0) return out;
    const std::size_t r = static_cast<std::size_t>(vocab_size);
    const std::size_t c = static_cast<std::size_t>(selector_rank);
    if (fmt == weights::DenseFormat::bf16) {
        out.data_bytes = r * c * sizeof(uint16_t);
        out.scale_bytes = 0u;
    } else if (fmt == weights::DenseFormat::int4 && (selector_rank % 128) == 0) {
        out.data_bytes = r * (c / 2u);
        out.scale_bytes = r * (c / 128u) * sizeof(uint16_t);
    } else {
        out.data_bytes = r * c;
        out.scale_bytes = r * sizeof(float);
    }
    std::size_t off = 0u;
    out.pred_data_off_bytes = off;
    off += align_slot_bytes(out.data_bytes);
    if (out.scale_bytes > 0u) {
        out.pred_scale_off_bytes = off;
        off += align_slot_bytes(out.scale_bytes);
    }
    out.succ_data_off_bytes = off;
    off += align_slot_bytes(out.data_bytes);
    if (out.scale_bytes > 0u) {
        out.succ_scale_off_bytes = off;
        off += align_slot_bytes(out.scale_bytes);
    }
    out.total_bytes = off;
    return out;
}

std::size_t estimate_dflash2_vram_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        int max_ctx_tokens, bool exclude_codebooks,
                                        int num_slots) noexcept {
    const int slots = std::max(1, num_slots);
    const int hidden = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_proj = cfg.conv_proj_out();
    const int heavy_grp = (weight_format == weights::DenseFormat::int4) ? 32 : 128;

    std::size_t total = 0u;
    total += dense_matrix_bytes(hidden, tap_cols, weight_format, 128);
    total += align_slot_bytes(static_cast<std::size_t>(hidden) * sizeof(uint16_t)) * 2u;
    total += dense_matrix_bytes(cfg.selector_rank, hidden, weight_format, 128);

    if (!exclude_codebooks) {
        const weights::DenseFormat cb_fmt =
            (weight_format == weights::DenseFormat::int4 && (cfg.selector_rank % 128) == 0)
                ? weights::DenseFormat::int4
                : (weight_format == weights::DenseFormat::bf16 ? weights::DenseFormat::bf16
                                                               : weights::DenseFormat::int8);
        total += plan_codebook_layout(cfg.vocab_size, cfg.selector_rank, cb_fmt).total_bytes;
    }

    std::size_t per_layer = 0u;
    per_layer += align_slot_bytes(static_cast<std::size_t>(hidden) * sizeof(uint16_t)) * 2u;
    per_layer += align_slot_bytes(static_cast<std::size_t>(cfg.head_dim) * sizeof(uint16_t)) * 2u;
    per_layer += dense_matrix_bytes(q_dim + 2 * kv_dim, hidden, weight_format, 128);
    per_layer += dense_matrix_bytes(hidden, q_dim, weight_format, heavy_grp);
    per_layer += dense_matrix_bytes(2 * inter, hidden, weight_format, heavy_grp);
    per_layer += dense_matrix_bytes(hidden, inter, weight_format, heavy_grp);
    if (conv_taps > 0) {
        per_layer += align_slot_bytes(static_cast<std::size_t>(2 * conv_taps) *
                                      static_cast<std::size_t>(hidden) * sizeof(uint16_t)) *
                     2u;
        per_layer += dense_matrix_bytes(conv_proj, hidden, weight_format, 128) * 2u;
    }
    total += static_cast<std::size_t>(cfg.num_layers) * per_layer;
    total += static_cast<std::size_t>(slots) * per_slot_state_bytes(cfg, max_ctx_tokens, slots);
    return total;
}

std::size_t per_slot_kv_ring_bytes(const Config& cfg, int max_ctx_tokens, int num_slots) noexcept {
    const int ring_slots = cfg.effective_ring_slots(max_ctx_tokens, num_slots);
    const std::size_t layer_kv_bytes = static_cast<std::size_t>(ring_slots) *
                                       static_cast<std::size_t>(cfg.kv_dim()) * sizeof(uint16_t);
    return static_cast<std::size_t>(cfg.num_layers) * 2u * layer_kv_bytes;
}

std::size_t per_slot_state_bytes(const Config& cfg, int max_ctx_tokens, int num_slots,
                                 bool embed_on_host) noexcept {
    const std::size_t kv_bytes = per_slot_kv_ring_bytes(cfg, max_ctx_tokens, num_slots);
    const std::size_t kv_aligned = align_slot_bytes(kv_bytes);
    const std::size_t ckpt_aligned = align_slot_bytes(kv_bytes);
    const std::size_t params_aligned = align_slot_bytes(sizeof(DeviceParams));
    const int stage_rows = std::max(cfg.block_size, k_max_dflash_tree_nodes);
    const std::size_t commit_taps_bytes = static_cast<std::size_t>(stage_rows) *
                                          static_cast<std::size_t>(cfg.num_taps()) *
                                          static_cast<std::size_t>(cfg.hidden_size) *
                                          sizeof(uint16_t);
    const std::size_t commit_taps_aligned = align_slot_bytes(commit_taps_bytes);
    const std::size_t embed_bytes =
        embed_on_host ? (static_cast<std::size_t>(cfg.block_size) *
                         static_cast<std::size_t>(cfg.hidden_size) * sizeof(uint16_t))
                      : 0u;
    const std::size_t embed_aligned = align_slot_bytes(embed_bytes);
    return kv_aligned + ckpt_aligned + params_aligned + commit_taps_aligned + embed_aligned;
}

TreeSpec make_linear_tree_spec(int num_nodes, std::span<const int32_t> tokens) noexcept {
    TreeSpec ts{};
    const int n = std::clamp(num_nodes, 1, k_max_tree_nodes);
    ts.count = n;
    ts.max_depth = n - 1;
    for (int i = 0; i < k_max_tree_nodes; ++i) {
        if (i < n) {
            const int par = (i == 0) ? -1 : (i - 1);
            ts.parent[i] = static_cast<int8_t>(par);
            ts.depth[i] = static_cast<int8_t>(i);
            ts.attn_mask[i] = prefix_bitmask_u64(i + 1);
            ts.tokens[i] =
                (static_cast<std::size_t>(i) < tokens.size()) ? tokens[static_cast<std::size_t>(i)] : 0;
        } else {
            ts.parent[i] = -1;
            ts.depth[i] = 0;
            ts.attn_mask[i] = 0ULL;
            ts.tokens[i] = 0;
        }
    }
    return ts;
}

bool validate_tree_spec(const TreeSpec& spec) noexcept {
    if (spec.count < 1 || spec.count > k_max_tree_nodes) return false;
    if (spec.parent[0] != -1 || spec.depth[0] != 0 || spec.attn_mask[0] != 1ULL) return false;

    int max_dep = 0;
    for (int i = 1; i < spec.count; ++i) {
        const int p = static_cast<int>(spec.parent[i]);
        const int d = static_cast<int>(spec.depth[i]);
        if (p < 0 || p >= i) return false;
        if (d != static_cast<int>(spec.depth[p]) + 1) return false;
        const uint64_t want_mask = spec.attn_mask[p] | (uint64_t{1} << i);
        if (spec.attn_mask[i] != want_mask) return false;
        if (d > max_dep) max_dep = d;
    }
    if (spec.max_depth != max_dep) return false;
    for (int i = spec.count; i < k_max_tree_nodes; ++i) {
        if (spec.parent[i] != -1 || spec.depth[i] != 0 || spec.attn_mask[i] != 0ULL) return false;
    }
    return true;
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0, "dflash2: intermediate_size must be positive");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty(), "dflash2: target_layer_ids must not be empty");
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end());
    Config cfg{};
    cfg.hidden_size = j.at("hidden_size").get<int>();
    cfg.intermediate_size = j.at("intermediate_size").get<int>();
    cfg.num_layers = j.at("num_hidden_layers").get<int>();
    cfg.num_attention_heads = j.at("num_attention_heads").get<int>();
    cfg.num_kv_heads = json_opt<int>(j, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim =
        json_opt<int>(j, "head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = json_opt<int>(j, "num_target_layers", 0);
    cfg.sliding_window = json_opt<int>(j, "sliding_window", 0);
    cfg.use_sliding_window = json_opt<bool>(j, "use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = json_opt<bool>(j, "is_causal", false);
    cfg.rms_norm_eps = json_opt<float>(j, "rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta") &&
        !j["rope_parameters"]["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta") && !j["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = json_opt<int>(dc, "block_size", json_opt<int>(j, "block_size", 8));
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = json_opt<int>(dc, "conv_kernel_size", 0);
    cfg.conv_group_size = json_opt<int>(dc, "conv_group_size", 0);
    cfg.selector_rank = json_opt<int>(dc, "selector_rank", 0);
    cfg.selector_top_k = json_opt<int>(dc, "selector_top_k", 16);
    cfg.final_logit_softcapping = json_opt<float>(dc, "final_logit_softcapping", 0.0f);
    cfg.output_multiplier = json_opt<float>(dc, "output_multiplier", 1.0f);
    cfg.shift_label = json_opt<bool>(dc, "shift_label", false);
    cfg.valid_vocab_size = json_opt<int>(dc, "valid_vocab_size", 0);
    if (cfg.num_target_layers == 0) {
        cfg.num_target_layers = json_opt<int>(dc, "num_target_layers", 0);
    }
    const std::string mode =
        json_opt<std::string>(dc, "selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode '" + mode + "'");
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_dir) {
    return parse_config_json(read_text_file(checkpoint_dir / "config.json"));
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    std::filesystem::path dir = path;
    if (std::filesystem::is_regular_file(path, ec)) {
        dir = path.parent_path();
    }
    if (!std::filesystem::is_directory(dir, ec)) return std::nullopt;
    if (!std::filesystem::is_regular_file(dir / "config.json", ec)) return std::nullopt;
    return dir;
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    const auto dir = resolve_checkpoint_dir(path);
    if (!dir.has_value()) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(read_text_file(*dir / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

}
