#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::gpu {

struct Facts {
    std::array<char, 128> name{};
    int cc_major = 0;
    int cc_minor = 0;
    int sms = 0;
    int smem_per_sm_bytes = 0;
    int smem_block_bytes = 0;
    int smem_block_optin_bytes = 0;
    int sm_clock_khz = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    std::size_t l2_bytes = 0;
    std::size_t persisting_l2_max_bytes = 0;
    std::size_t access_policy_max_window_bytes = 0;
    std::size_t vram_bytes = 0;
    std::size_t mem_bw_gbps = 0;
    bool has_fp8 = false;
    bool has_clusters = false;
    bool has_pdl = false;
    bool has_l2_evict_first = false;
    bool has_coop_launch = false;
    bool has_graph_conditionals = false;
    bool has_block_scaled_mma = false;

    constexpr int cc() const noexcept { return cc_major * 10 + cc_minor; }
};

enum class AttnPath : uint8_t { atomic_reduce, cluster_reduce };
enum class DenseM1Path : uint8_t { cuda_core, tensor_core };
enum class MoeDownPath : uint8_t { fused_persistent, split_k };
enum class MoeMmaPath : uint8_t { bf16_dequant, block_scaled_120a };
enum class PrefillGemmPath : uint8_t { heuristic, pinned_algo };
enum class SlidingPrefillPath : uint8_t { whole_chunk, split_1024_l2 };
enum class GatesRouterPath : uint8_t { coop_grid, non_coop, cluster_reduce };
enum class L2HintMode : uint8_t { off, evict_first };
enum class L2PersistMode : uint8_t { off, active_state };
enum class PdlMode : uint8_t { off, on };
enum class VisionFormat : uint8_t { auto_pick, bf16, fp8, int8, int4 };

struct Paths {
    AttnPath attn = AttnPath::atomic_reduce;
    DenseM1Path dense_m1 = DenseM1Path::cuda_core;
    MoeDownPath moe_down_nvfp4 = MoeDownPath::split_k;
    MoeDownPath moe_down_mxfp8 = MoeDownPath::fused_persistent;
    MoeMmaPath moe_mma = MoeMmaPath::bf16_dequant;
    PrefillGemmPath prefill_gemm = PrefillGemmPath::heuristic;
    SlidingPrefillPath sliding_prefill = SlidingPrefillPath::whole_chunk;
    GatesRouterPath gates_router = GatesRouterPath::non_coop;
    L2HintMode l2_hints = L2HintMode::off;
    L2PersistMode l2_persist = L2PersistMode::off;
    PdlMode pdl = PdlMode::off;

    constexpr bool operator==(const Paths&) const noexcept = default;
};

inline constexpr int k_l2_hints_min_runtime = 12040;
inline constexpr std::size_t k_min_l2_persist_cache_bytes = std::size_t{32} << 20;
inline constexpr std::size_t k_min_l2_persist_max_bytes = std::size_t{16} << 20;

constexpr bool supports_l2_persist(const Facts& facts) noexcept {
    return facts.l2_bytes >= k_min_l2_persist_cache_bytes &&
           facts.persisting_l2_max_bytes >= k_min_l2_persist_max_bytes;
}

constexpr std::size_t max_l2_persist_budget(const Facts& facts) noexcept {
    if (!supports_l2_persist(facts)) return 0;
    const std::size_t l2_cap =
        (facts.l2_bytes / 10u) * 9u + ((facts.l2_bytes % 10u) * 9u) / 10u;
    std::size_t limit =
        facts.persisting_l2_max_bytes < l2_cap ? facts.persisting_l2_max_bytes : l2_cap;
    if (facts.access_policy_max_window_bytes > 0 &&
        facts.access_policy_max_window_bytes < limit) {
        limit = facts.access_policy_max_window_bytes;
    }
    return limit;
}

struct L2PersistPlan {
    std::size_t partition_bytes = 0;
    std::size_t window_bytes = 0;
    float hit_ratio = 0.0f;

    constexpr bool enabled() const noexcept { return partition_bytes > 0 && window_bytes > 0; }
};

constexpr L2PersistPlan plan_l2_persist(const Facts& facts, const Paths& paths,
                                        std::size_t state_bytes) noexcept {
    if (paths.l2_persist != L2PersistMode::active_state || state_bytes == 0) {
        return {};
    }
    const std::size_t budget = max_l2_persist_budget(facts);
    if (budget == 0 || state_bytes > budget) {
        return {};
    }
    return L2PersistPlan{state_bytes, state_bytes, 1.0f};
}

struct FactsFlagInput {
    int cc_major = 0;
    int cc_minor = 0;
    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
    bool has_coop_launch = false;
    bool has_cluster_attr = false;
    bool has_graph_conditionals_compiled = false;
    bool has_sm120a_image = false;
};

void compute_facts_flags(Facts& facts, const FactsFlagInput& in) noexcept;

static_assert(std::is_trivially_copyable_v<Facts>);
static_assert(std::is_trivially_copyable_v<Paths>);
static_assert(std::is_trivially_copyable_v<L2PersistPlan>);
static_assert(std::is_trivially_copyable_v<FactsFlagInput>);
static_assert(!std::is_polymorphic_v<FactsFlagInput>);

}  // namespace seppia::gpu
