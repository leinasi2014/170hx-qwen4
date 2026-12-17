#include "engine/host/options.h"

#include "core/host/os.h"
#include "core/host/parse.h"
#include "models/common/registry.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia {
namespace {

constexpr int k_default_auto_ctx_cap_tokens = 512000;
constexpr int k_max_draft_tokens = 16;

constexpr std::pair<std::string_view, gpu::L2HintMode> k_l2_hint_names[] = {
    {"off", gpu::L2HintMode::off},
    {"evict_first", gpu::L2HintMode::evict_first},
};

constexpr std::pair<std::string_view, gpu::PdlMode> k_pdl_names[] = {
    {"off", gpu::PdlMode::off},
    {"on", gpu::PdlMode::on},
};

constexpr std::pair<std::string_view, gpu::MoeMmaPath> k_moe_mma_names[] = {
    {"bf16_dequant", gpu::MoeMmaPath::bf16_dequant},
    {"block_scaled_120a", gpu::MoeMmaPath::block_scaled_120a},
};

bool parse_env_bool(const char* name) {
    const std::optional<bool> parsed = env::flag(name);
    if (!parsed.has_value()) {
        parse::fail(name, env::str(name), "expected boolean (0/1, true/false, on/off, yes/no)");
    }
    return *parsed;
}

template <class Target, class ParseFn>
void apply_env_enum(const char* name, Target& dst, ParseFn parse_fn, std::string_view err_msg) {
    if (const std::string v = env::str(name); !v.empty()) {
        const auto parsed = parse_fn(parse::ascii_lower(parse::trim_ascii(v)));
        if (!parsed.has_value()) parse::fail(name, v, err_msg);
        dst = *parsed;
    }
}

template <class Target, class Table>
void apply_env_named(const char* name, Target& dst, const Table& table) {
    if (const std::string v = env::str(name); !v.empty()) {
        const std::string lower = parse::ascii_lower(parse::trim_ascii(v));
        dst = parse::named(name, v, table, lower);
    }
}

std::string first_non_empty_env(const char* a, const char* b) {
    if (std::string v = env::str(a); !v.empty()) return v;
    return env::str(b);
}

std::optional<AllReduceMode> parse_allreduce_mode(std::string_view lower) noexcept {
    if (lower == "auto") return AllReduceMode::auto_pick;
    if (lower == "direct" || lower == "direct_p2p") return AllReduceMode::direct;
    if (lower == "bounce" || lower == "host_bounce") return AllReduceMode::bounce;
    return std::nullopt;
}

void validate_parallel(const Options& options) {
    const std::vector<int> devices = resolved_devices(options);
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i] < 0) throw std::invalid_argument("devices must be non-negative");
        for (std::size_t j = i + 1; j < devices.size(); ++j) {
            if (devices[i] == devices[j]) throw std::invalid_argument("devices must be distinct");
        }
    }
    switch (options.parallel) {
        case ParallelMode::none:
            if (devices.size() != 1) {
                throw std::invalid_argument("--devices with several GPUs requires --parallel pp or tp");
            }
            return;
        case ParallelMode::pp:
            if (devices.size() != 2) {
                throw std::invalid_argument("--parallel pp requires exactly 2 devices, got " +
                                            std::to_string(devices.size()));
            }
            return;
        case ParallelMode::tp:
            if (devices.size() != 2 && devices.size() != 4) {
                throw std::invalid_argument("--parallel tp requires 2 or 4 devices, got " +
                                            std::to_string(devices.size()));
            }
            return;
    }
}

}  // namespace

gpu::CtxLimit parse_ctx_limit(std::string_view spec) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("ctx", spec, "empty context limit");
    if (lower == "auto") {
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, k_default_auto_ctx_cap_tokens};
    }
    if (lower.starts_with("auto:")) {
        const std::string_view cap_str = std::string_view(lower).substr(5);
        const int cap = parse::number<int>("ctx", spec, cap_str);
        if (cap <= 0) parse::fail("ctx", spec, "auto cap must be positive");
        return gpu::CtxLimit{gpu::CtxMode::auto_fit, cap};
    }
    const int tokens = parse::number<int>("ctx", spec, lower);
    if (tokens <= 0) parse::fail("ctx", spec, "must be positive or 'auto'");
    return gpu::CtxLimit{gpu::CtxMode::fixed, tokens};
}

void parse_host_budget(std::string_view spec, tier::Settings& tier) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail("kv_host_budget", spec, "empty budget");
    if (lower == "auto") {
        tier.host_mode = tier::HostMode::auto_size;
        tier.host_budget_bytes = 0;
        return;
    }
    if (lower == "off" || lower == "none" || lower == "0") {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    const std::size_t bytes = parse::bytes("kv_host_budget", spec);
    if (bytes == 0) {
        tier.host_mode = tier::HostMode::disabled;
        tier.host_budget_bytes = 0;
        return;
    }
    tier.host_mode = tier::HostMode::fixed_bytes;
    tier.host_budget_bytes = bytes;
}

std::vector<int> parse_device_list(std::string_view name, std::string_view spec) {
    std::vector<int> out;
    std::string_view rest = parse::trim_ascii(spec);
    if (rest.empty()) parse::fail(name, spec, "empty device list");
    while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        const std::string_view item = parse::trim_ascii(rest.substr(0, comma));
        const int id = parse::number<int>(name, spec, item);
        if (id < 0) parse::fail(name, spec, "device index must be non-negative");
        for (const int seen : out) {
            if (seen == id) parse::fail(name, spec, "duplicate device index");
        }
        out.push_back(id);
        if (comma == std::string_view::npos) break;
        rest = rest.substr(comma + 1);
        if (rest.empty()) parse::fail(name, spec, "trailing comma in device list");
    }
    return out;
}

std::vector<int> resolved_devices(const Options& options) {
    if (options.devices.empty()) return {options.device_index};
    return options.devices;
}

Options options_from_env(Options base) {
    if (base.model_path.empty()) {
        const std::string model = first_non_empty_env("SEPPIA_MODEL", "SEPPIA_MODEL_PATH");
        if (!model.empty()) base.model_path = model;
    }
    if (!base.vision_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_VISION_PATH"); !v.empty()) base.vision_path = v;
    }
    if (!base.ple_path.has_value()) {
        if (const std::string v = env::str("SEPPIA_PLE_PATH"); !v.empty()) base.ple_path = v;
    }
    if (const std::string v = env::str("SEPPIA_DEVICE"); !v.empty()) {
        base.device_index = parse::number<int>("SEPPIA_DEVICE", v, v);
    }
    if (const std::string v = env::str("SEPPIA_DEVICES"); !v.empty()) {
        base.devices = parse_device_list("SEPPIA_DEVICES", v);
    }
    apply_env_named("SEPPIA_PARALLEL", base.parallel, k_parallel_names);
    apply_env_enum("SEPPIA_ALLREDUCE", base.allreduce, parse_allreduce_mode,
                   "must be one of auto, direct, bounce");
    apply_env_enum("SEPPIA_PROFILE", base.preset, gpu::parse,
                   "must be one of auto, 3090, 4090, 5090, none");
    apply_env_enum("SEPPIA_DENSE", base.overrides.dense, weights::parse_dense,
                   "unknown dense weight format");
    apply_env_enum("SEPPIA_DRAFT_QUANT", base.overrides.draft, weights::parse_dense,
                   "unknown draft weight format");
    apply_env_enum("SEPPIA_KV", base.overrides.kv, kv::parse, "unknown KV format");
    apply_env_enum("SEPPIA_VISION_QUANT", base.overrides.vision, gpu::parse_vision,
                   "unknown vision format");
    if (const std::string v = env::str("SEPPIA_CTX"); !v.empty()) {
        base.overrides.ctx = parse_ctx_limit(v);
    }
    if (const std::string v = env::str("SEPPIA_MAX_BATCH"); !v.empty()) {
        base.max_batch = parse::number<int>("SEPPIA_MAX_BATCH", v, v);
    }
    if (const std::string v = env::str("SEPPIA_PREFILL_CHUNK"); !v.empty()) {
        base.overrides.prefill_chunk_tokens = parse::number<int>("SEPPIA_PREFILL_CHUNK", v, v);
    }
    if (const std::string v = env::str("SEPPIA_PREFILL_SLICE"); !v.empty()) {
        base.prefill_slice_tokens = parse::number<int>("SEPPIA_PREFILL_SLICE", v, v);
    }
    apply_env_enum("SEPPIA_DRAFTER", base.overrides.drafter, draft::parse,
                   "must be one of none, dspark, dflash2, mtp, suffix, hybrid");
    if (const std::string v = env::str("SEPPIA_DRAFTER_PATH"); !v.empty()) {
        base.drafter.weights_path = v;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_SHORTLIST"); !v.empty()) {
        base.drafter.shortlist_path = v;
    }
    if (const std::string v = env::str("SEPPIA_SUFFIX_CORPUS"); !v.empty()) {
        base.drafter.suffix_corpus_path = v;
    }
    if (const std::string v = env::str("SEPPIA_DRAFT_TOKENS"); !v.empty()) {
        base.drafter.max_tokens = parse::number<int>("SEPPIA_DRAFT_TOKENS", v, v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_CONFIDENCE"); !v.empty()) {
        base.drafter.min_confidence = parse::number<float>("SEPPIA_MIN_CONFIDENCE", v, v);
        base.drafter.min_confidence_explicit = true;
    }
    if (!env::str("SEPPIA_EMBED_HOST").empty()) {
        base.overrides.is_embed_host = parse_env_bool("SEPPIA_EMBED_HOST");
    }
    if (!env::str("SEPPIA_VISION").empty()) {
        base.overrides.has_vision = parse_env_bool("SEPPIA_VISION");
    }
    if (const std::string v = env::str("SEPPIA_LAYER_POLICY"); !v.empty()) {
        auto saved_dir = base.weight_overrides.quant_override_dir;
        base.weight_overrides = weights::parse_overrides(v);
        if (!base.weight_overrides.quant_override_dir.has_value()) {
            base.weight_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (const std::string v = env::str("SEPPIA_QUANT_OVERRIDE_DIR"); !v.empty()) {
        base.weight_overrides.quant_override_dir = v;
    }
    if (const std::string v = env::str("SEPPIA_ABLATE"); !v.empty()) {
        base.edit.ablation_path = v;
    }
    if (const std::string v = env::str("SEPPIA_STEER"); !v.empty()) {
        base.edit.steer_path = v;
    }
    if (const std::string v = env::str("SEPPIA_STEER_SCALE"); !v.empty()) {
        base.edit.steer_scale = parse::number<float>("SEPPIA_STEER_SCALE", v, v);
    }
    if (const std::string v = env::str("SEPPIA_KV_HOST_BUDGET"); !v.empty()) {
        parse_host_budget(v, base.tier);
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_DIR"); !v.empty()) {
        base.tier.disk_dir = v;
    }
    if (const std::string v = env::str("SEPPIA_KV_DISK_BUDGET"); !v.empty()) {
        base.tier.disk_budget_bytes = parse::bytes("SEPPIA_KV_DISK_BUDGET", v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_PARK_TOKENS"); !v.empty()) {
        base.tier.min_park_tokens = parse::number<int>("SEPPIA_MIN_PARK_TOKENS", v, v);
    }
    if (const std::string v = env::str("SEPPIA_MIN_PARK_DELTA_TOKENS"); !v.empty()) {
        base.tier.min_park_delta_tokens = parse::number<int>("SEPPIA_MIN_PARK_DELTA_TOKENS", v, v);
    }
    if (!env::str("SEPPIA_CUDA_GRAPHS").empty()) {
        base.use_cuda_graphs = parse_env_bool("SEPPIA_CUDA_GRAPHS");
    }
    if (!env::str("SEPPIA_PRUNED_UNEMBED").empty()) {
        base.use_pruned_unembed = parse_env_bool("SEPPIA_PRUNED_UNEMBED");
    }
    apply_env_named("SEPPIA_L2_HINTS", base.overrides.paths.l2_hints, k_l2_hint_names);
    apply_env_named("SEPPIA_PDL", base.overrides.paths.pdl, k_pdl_names);
    apply_env_named("SEPPIA_MOE_MMA", base.overrides.paths.moe_mma, k_moe_mma_names);
    return base;
}

void validate_options(const Options& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be non-negative");
    }
    if (options.max_batch < 1 || options.max_batch > k_max_batch_limit) {
        throw std::invalid_argument("max_batch must be in [1, 8]");
    }
    if (options.prefill_slice_tokens < k_min_prefill_slice_tokens) {
        throw std::invalid_argument("prefill_slice_tokens must be >= 256");
    }
    validate_parallel(options);
    if (options.overrides.ctx.has_value() && options.overrides.ctx->tokens <= 0) {
        throw std::invalid_argument("ctx tokens must be positive");
    }
    if (options.overrides.prefill_chunk_tokens.has_value() && *options.overrides.prefill_chunk_tokens <= 0) {
        throw std::invalid_argument("prefill_chunk_tokens must be positive");
    }
    if (options.overrides.draft.has_value()) {
        const weights::DenseFormat df = *options.overrides.draft;
        if (df != weights::DenseFormat::int4 && df != weights::DenseFormat::int8 &&
            df != weights::DenseFormat::bf16) {
            throw std::invalid_argument("overrides.draft must be int4, int8, or bf16");
        }
    }
    if (!std::isfinite(options.drafter.min_confidence) ||
        options.drafter.min_confidence < 0.0f || options.drafter.min_confidence > 1.0f) {
        throw std::invalid_argument("drafter.min_confidence must be in [0, 1]");
    }
    if (options.drafter.max_tokens < 1 || options.drafter.max_tokens > k_max_draft_tokens) {
        throw std::invalid_argument("drafter.max_tokens must be in [1, 16]");
    }
    if (options.tier.min_park_tokens < 0) {
        throw std::invalid_argument("tier.min_park_tokens must be non-negative");
    }
    if (options.tier.min_park_delta_tokens < 0) {
        throw std::invalid_argument("tier.min_park_delta_tokens must be non-negative");
    }
    if (options.tier.host_mode == tier::HostMode::fixed_bytes && options.tier.host_budget_bytes == 0) {
        throw std::invalid_argument("tier.host_budget_bytes must be positive for fixed_bytes mode");
    }
    if (options.tier.disk_budget_bytes.has_value() && *options.tier.disk_budget_bytes == 0) {
        throw std::invalid_argument("tier.disk_budget_bytes must be positive when set");
    }
    if (!std::isfinite(options.edit.steer_scale)) {
        throw std::invalid_argument("edit.steer_scale must be finite");
    }
}

ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts) {
    validate_options(options);
    ModelConfig model_cfg = ModelConfig::inkling2_mini();
    std::error_code ec;
    if (!options.model_path.empty() && std::filesystem::exists(options.model_path, ec) && !ec) {
        const models::DetectedModel det = models::detect_model(options.model_path);
        if (det.config.hidden > 0) model_cfg = det.config;
    }
    const gpu::Profile profile = gpu::pick(facts, options.preset, options.overrides, model_cfg);
    const weights::Policy policy =
        weights::resolve(profile.precision.dense, profile.is_embed_host, options.weight_overrides);
    return ResolvedOptions{options, profile, policy};
}

DecodePlan plan_decode(int prompt_tokens, int max_ctx, int max_new_tokens,
                       std::size_t forced_tokens, bool has_drafter) noexcept {
    int budget = std::max(0, max_new_tokens);
    if (forced_tokens > 0) {
        const int forced_cap =
            forced_tokens > static_cast<std::size_t>(std::numeric_limits<int>::max())
                ? std::numeric_limits<int>::max()
                : static_cast<int>(forced_tokens);
        budget = std::min(budget, forced_cap);
    }
    const int ctx_budget = std::max(0, max_ctx - prompt_tokens);
    const bool hit_ctx_cap = budget > ctx_budget;
    if (hit_ctx_cap) budget = ctx_budget;
    const bool use_spec = has_drafter && budget > 1;
    return DecodePlan{budget, hit_ctx_cap, use_spec};
}

}  // namespace seppia
