#pragma once

#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef SEPPIA_HAS_CUDA
#include "core/cuda/graph.h"
#include "core/cuda/heap.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "models/common/graph.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/rope.h"
#include <cuda_bf16.h>
#endif

namespace seppia::dflash2 {

inline constexpr int k_max_block_size = 16;
inline constexpr int k_max_top_k = 32;
inline constexpr int k_max_selector_rank = 1024;
inline constexpr int k_max_conv_taps = 4;
inline constexpr int k_ctx_chunk_rows = 256;
inline constexpr int k_topk_chunks = 32;
inline constexpr int k_q6k_topk_max_blocks = 512;
inline constexpr std::size_t k_q4_tile_bytes = 288;
inline constexpr int k_q4_topk_max_blocks = 256;
inline constexpr int k_q4_max_top_k = 32;
inline constexpr int k_shortlist_tier0 = 32768;
inline constexpr int k_shortlist_hot_slots = 512;
inline constexpr int k_max_shortlist_tiers = 4;
inline constexpr std::size_t k_compact_q4_vram_headroom_bytes = std::size_t{256} << 20;
inline constexpr std::size_t k_codebook_vram_headroom_bytes = std::size_t{512} << 20;
inline constexpr int k_max_slots = 8;
inline constexpr int k_max_batch_commit_rows = 64;
inline constexpr int k_max_draft_wave_slots = 4;
inline constexpr int k_multi_slot_max_ring = 2048;
inline constexpr int k_batch_desc_ring = 16;
inline constexpr std::size_t k_max_batch_graphs = 64;
inline constexpr std::size_t k_slot_align = 256;
inline constexpr int k_max_tree_nodes = 64;
inline constexpr int k_max_dflash_tree_nodes = 16;
inline constexpr int k_max_tree_probes = 4;
inline constexpr float k_draft_temp_scale = 0.80f;

static_assert((k_shortlist_hot_slots & (k_shortlist_hot_slots - 1)) == 0);
static_assert(k_max_tree_nodes == 64);
static_assert(k_max_dflash_tree_nodes <= k_max_tree_nodes);

constexpr std::size_t align_slot_bytes(std::size_t bytes) noexcept {
    return (bytes + (k_slot_align - 1u)) & ~(k_slot_align - 1u);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint64_t prefix_bitmask_u64(int count) noexcept {
    if (count <= 0) return 0ULL;
    if (count >= 64) return ~uint64_t{0};
    return (uint64_t{1} << count) - 1ULL;
}

constexpr int q6k_topk_blocks(int valid_vocab) noexcept {
    if (valid_vocab <= 0) return 0;
    const int tiles = (valid_vocab + 7) / 8;
    return tiles < k_q6k_topk_max_blocks ? tiles : k_q6k_topk_max_blocks;
}

constexpr std::size_t q4_lm_head_bytes(int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 0;
    return static_cast<std::size_t>((rows + 15) / 16) * static_cast<std::size_t>(cols / 32) *
           k_q4_tile_bytes;
}

constexpr int q4_topk_blocks(int prefix_vocab) noexcept {
    if (prefix_vocab <= 0) return 0;
    const int tiles = (prefix_vocab + 15) / 16;
    return tiles < k_q4_topk_max_blocks ? tiles : k_q4_topk_max_blocks;
}

constexpr int q4_hot_tail_blocks(int hot_count) noexcept {
    if (hot_count <= 0) return 0;
    const int blocks = (hot_count + 3) / 4;
    return blocks < 128 ? blocks : 128;
}

struct ShortlistTierPlan {
    std::array<int, k_max_shortlist_tiers> vocabs{};
    int count = 0;
};

constexpr ShortlistTierPlan plan_shortlist_tiers(int valid_vocab, int selector_top_k) noexcept {
    ShortlistTierPlan plan{};
    if (valid_vocab <= 0) return plan;
    constexpr int k_min_margin = 4096;
    constexpr int k_min_step = 8192;
    constexpr int k_align = 4096;
    const bool can_prune = (valid_vocab > k_shortlist_tier0 + k_min_margin) &&
                           (k_shortlist_tier0 > k_shortlist_hot_slots + selector_top_k);
    if (!can_prune) {
        plan.vocabs[0] = valid_vocab;
        plan.count = 1;
        return plan;
    }
    auto push_tier = [&](int v) {
        if (plan.count >= k_max_shortlist_tiers - 1) return;
        if (v <= k_shortlist_hot_slots + selector_top_k) return;
        if (v > valid_vocab - k_min_margin) return;
        if (plan.count > 0 &&
            v < plan.vocabs[static_cast<std::size_t>(plan.count - 1)] + k_min_step) {
            return;
        }
        plan.vocabs[static_cast<std::size_t>(plan.count++)] = v;
    };
    const int t0 = k_shortlist_tier0;
    const int t1 = t0 * 2;
    push_tier(t0);
    push_tier(t1);
    const int prev = plan.vocabs[static_cast<std::size_t>(plan.count - 1)];
    const int mid = ((prev + valid_vocab) / 2) & ~(k_align - 1);
    push_tier(mid);
    plan.vocabs[static_cast<std::size_t>(plan.count++)] = valid_vocab;
    return plan;
}

constexpr bool should_build_compact_q4(std::size_t avail_vram_bytes,
                                       std::size_t vram_reserve_bytes,
                                       std::size_t compact_q4_bytes) noexcept {
    if (compact_q4_bytes == 0) return false;
    std::size_t rem = avail_vram_bytes;
    for (const std::size_t need :
         {vram_reserve_bytes, compact_q4_bytes, k_compact_q4_vram_headroom_bytes}) {
        if (rem < need) return false;
        rem -= need;
    }
    return true;
}

struct CodebookLayout {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t pred_data_off_bytes = 0;
    std::size_t pred_scale_off_bytes = 0;
    std::size_t succ_data_off_bytes = 0;
    std::size_t succ_scale_off_bytes = 0;
    std::size_t total_bytes = 0;
};

constexpr bool should_use_host_codebooks(std::optional<bool> host_codebooks_opt,
                                         std::size_t avail_vram_bytes,
                                         std::size_t vram_reserve_bytes,
                                         std::size_t dflash_base_bytes,
                                         std::size_t codebook_bytes) noexcept {
    if (host_codebooks_opt.has_value()) return *host_codebooks_opt;
    if (codebook_bytes == 0) return false;
    std::size_t rem = avail_vram_bytes;
    for (const std::size_t need : {vram_reserve_bytes, dflash_base_bytes, codebook_bytes,
                                   k_codebook_vram_headroom_bytes}) {
        if (rem < need) return true;
        rem -= need;
    }
    return false;
}

struct LoadOptions {
    std::optional<bool> host_codebooks;
    std::size_t vram_reserve_bytes = 0;
};

enum class SoftcapMode : uint8_t {
    before_correction = 0,
    after_correction = 1,
};

struct Config {
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_attention_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int valid_vocab_size = 0;
    int num_target_layers = 0;
    int sliding_window = 0;
    bool use_sliding_window = false;
    bool is_causal = false;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;

    int block_size = 8;
    int32_t mask_token_id = 0;
    int conv_kernel_size = 0;
    int conv_group_size = 0;
    int selector_rank = 0;
    int selector_top_k = 16;
    float final_logit_softcapping = 0.0f;
    float output_multiplier = 1.0f;
    SoftcapMode softcap_mode = SoftcapMode::before_correction;
    bool shift_label = false;
    std::vector<int> target_layer_ids;

    int num_taps() const noexcept { return static_cast<int>(target_layer_ids.size()); }
    int num_draft_tokens() const noexcept { return block_size > 1 ? block_size - 1 : 0; }
    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_kv_heads * head_dim; }
    int conv_num_groups() const noexcept {
        return conv_group_size > 0 ? hidden_size / conv_group_size : 0;
    }
    int conv_proj_out() const noexcept { return 2 * conv_kernel_size * conv_num_groups(); }
    int effective_ring_slots(int max_ctx_tokens) const noexcept;
    int effective_ring_slots(int max_ctx_tokens, int num_slots) const noexcept;
    void validate() const;
};

struct TreeConfig {
    bool enabled = false;
    int target_nodes = 0;
    int evict_nodes = 0;
    float temp = 1.25f;
    float depth_decay = 0.95f;
    int max_width = 4;
};

struct alignas(16) TreeSpec {
    uint64_t attn_mask[k_max_tree_nodes];
    int32_t tokens[k_max_tree_nodes];
    int8_t parent[k_max_tree_nodes];
    int8_t depth[k_max_tree_nodes];
    int32_t count;
    int32_t max_depth;
    uint32_t pad[2];
};

static_assert(std::is_trivially_copyable_v<TreeSpec>);
static_assert(!std::is_polymorphic_v<TreeSpec>);
static_assert(sizeof(TreeSpec) == 912u);
static_assert((sizeof(TreeSpec) % 16u) == 0u);
static_assert(sizeof(TreeSpec) <= 1024u);

struct TreeDraftMeta {
    int32_t probe_count;
    int8_t probe_nodes[k_max_tree_probes];
    float probe_exp_tokens[k_max_tree_probes];
    float exp_spine;
    float deep_prob;
    int32_t spine_len;
    int32_t spine_tokens[k_max_tree_nodes];
};

static_assert(std::is_trivially_copyable_v<TreeDraftMeta>);
static_assert(!std::is_polymorphic_v<TreeDraftMeta>);

struct SuffixHint {
    int32_t match_len;
    int32_t count;
    int32_t tokens[k_max_block_size];
};

static_assert(std::is_trivially_copyable_v<SuffixHint>);
static_assert(!std::is_polymorphic_v<SuffixHint>);

struct alignas(16) DeviceParams {
    int32_t block_ids[k_max_block_size];
    int64_t prefix_len;
    int64_t commit_start_pos;
    int64_t rope_pos_offset;
    float temperature;
    uint32_t pad_a;
    uint64_t seed;
    int32_t draft_tokens[k_max_block_size];
    float draft_confidences[k_max_block_size];
    int32_t draft_count;
    float tree_temp;
    float tree_depth_decay;
    int32_t tree_max_width;
    int32_t tree_target_nodes;
    int32_t tree_evict_nodes;
    SuffixHint suffix_hint;
    TreeSpec tree_spec;
    TreeSpec tree_spec_evict;
    TreeDraftMeta tree_meta;
};

static_assert(std::is_trivially_copyable_v<DeviceParams>);
static_assert(!std::is_polymorphic_v<DeviceParams>);

Config parse_config_json(std::string_view json_text);
Config load_config(const std::filesystem::path& checkpoint_dir);
std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path);
bool is_dflash2_checkpoint(const std::filesystem::path& path);
CodebookLayout plan_codebook_layout(int vocab_size, int selector_rank,
                                    weights::DenseFormat fmt) noexcept;
std::size_t estimate_dflash2_vram_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        int max_ctx_tokens, bool exclude_codebooks = false,
                                        int num_slots = 1) noexcept;
std::size_t per_slot_kv_ring_bytes(const Config& cfg, int max_ctx_tokens,
                                   int num_slots = 1) noexcept;
std::size_t per_slot_state_bytes(const Config& cfg, int max_ctx_tokens, int num_slots = 1,
                                 bool embed_on_host = false) noexcept;
TreeSpec make_linear_tree_spec(int num_nodes, std::span<const int32_t> tokens = {}) noexcept;
bool validate_tree_spec(const TreeSpec& spec) noexcept;

inline constexpr float k_default_min_confidence = 0.40f;

inline constexpr float resolve_min_confidence(const draft::Settings& settings) noexcept {
    float v = k_default_min_confidence;
    if (settings.min_confidence_explicit) {
        v = settings.min_confidence;
    } else {
        const float diff = settings.min_confidence - 0.8f;
        if (diff > 1e-6f || diff < -1e-6f) v = settings.min_confidence;
    }
    return v > 0.0f ? v : 0.0f;
}

#ifdef SEPPIA_HAS_CUDA

struct LayerWeights {
    nn::RmsNorm<__nv_bfloat16> input_norm{};
    nn::RmsNorm<__nv_bfloat16> post_attn_norm{};
    nn::RmsNorm<__nv_bfloat16> q_norm{};
    nn::RmsNorm<__nv_bfloat16> k_norm{};
    nn::Linear qkv_proj{};
    nn::Linear kv_proj{};
    nn::Linear o_proj{};
    nn::Mlp mlp{};
    nn::Linear attn_conv_proj{};
    nn::Linear mlp_conv_proj{};
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
};

static_assert(std::is_trivially_copyable_v<LayerWeights>);
static_assert(!std::is_polymorphic_v<LayerWeights>);

struct LayerKvRing {
    __nv_bfloat16* k = nullptr;
    __nv_bfloat16* v = nullptr;
};

static_assert(std::is_trivially_copyable_v<LayerKvRing>);
static_assert(!std::is_polymorphic_v<LayerKvRing>);

struct TreeProposal {
    const TreeSpec* tree_spec_dev = nullptr;
    const TreeSpec* tree_spec_evict_dev = nullptr;
    const TreeDraftMeta* tree_meta_dev = nullptr;
    const int32_t* tokens_dev = nullptr;
    const float* confidences_dev = nullptr;
    const int32_t* count_dev = nullptr;
    int max_nodes = 0;
    int evict_nodes = 0;
};

struct BatchTreeReq {
    int slot = 0;
    int32_t anchor_token = 0;
    const int32_t* anchor_dev = nullptr;
    int token_pos = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
    int target_nodes = 8;
    float tree_temp = 0.0f;
    float depth_decay = 0.95f;
    int max_width = 4;
};

namespace kernels {

struct alignas(64) BatchCommitDevDesc {
    const __nv_bfloat16* src_taps[k_max_slots];
    __nv_bfloat16* kv_ring_base[k_max_slots];
    int64_t start_pos[k_max_slots];
    uint8_t row_slot[k_max_batch_commit_rows];
    uint8_t row_local[k_max_batch_commit_rows];
};

static_assert(std::is_trivially_copyable_v<BatchCommitDevDesc>);
static_assert(!std::is_polymorphic_v<BatchCommitDevDesc>);
static_assert((sizeof(BatchCommitDevDesc) % 64u) == 0u);

struct alignas(64) BatchDraftWaveDesc {
    DeviceParams* params[k_max_draft_wave_slots];
    const int32_t* anchor_dev[k_max_draft_wave_slots];
    const __nv_bfloat16* kv_ring_base[k_max_draft_wave_slots];
    const __nv_bfloat16* embed_stage[k_max_draft_wave_slots];
    int64_t prefix_len[k_max_draft_wave_slots];
    uint64_t seed[k_max_draft_wave_slots];
    int32_t anchor_token[k_max_draft_wave_slots];
    float temperature[k_max_draft_wave_slots];
    int32_t slot_cap[k_max_draft_wave_slots];
    int32_t tree_target_nodes[k_max_draft_wave_slots];
    float tree_temp[k_max_draft_wave_slots];
    float tree_depth_decay[k_max_draft_wave_slots];
    int32_t tree_max_width[k_max_draft_wave_slots];
    uint32_t pad[4];
};

static_assert(std::is_trivially_copyable_v<BatchDraftWaveDesc>);
static_assert(!std::is_polymorphic_v<BatchDraftWaveDesc>);
static_assert((sizeof(BatchDraftWaveDesc) % 64u) == 0u);

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                uint64_t seed, Stream stream, int64_t rope_pos_offset = 0, float tree_temp = 0.0f,
                float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                int32_t tree_target_nodes = 0, int32_t tree_evict_nodes = 0,
                SuffixHint suffix_hint = {}, int32_t vocab_size = 0);

void set_params_dev(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                    int32_t mask_token_id, int block_size, int64_t prefix_len_scalar,
                    const int64_t* prefix_len_dev, float temperature, uint64_t seed, Stream stream,
                    int64_t rope_pos_offset = 0, float tree_temp = 0.0f,
                    float tree_depth_decay = 0.95f, int32_t tree_max_width = 4,
                    int32_t tree_target_nodes = 0, int32_t tree_evict_nodes = 0,
                    SuffixHint suffix_hint = {}, int32_t vocab_size = 0,
                    const uint64_t* seed_dev = nullptr);

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream);

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        uint64_t seed, Stream stream, int64_t rope_pos_offset = 0,
                        float tree_temp = 0.0f, float tree_depth_decay = 0.95f,
                        int32_t tree_max_width = 4, int32_t tree_target_nodes = 0,
                        int32_t tree_evict_nodes = 0, SuffixHint suffix_hint = {},
                        int32_t vocab_size = 0);

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept;
bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept;

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream);

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream);

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, Stream stream, bool use_l2 = false);

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, Stream stream, bool use_l2 = false);

bool supports_compact_q4_head(const weights::Dense& w) noexcept;
bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream);

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids, Stream stream,
                     bool use_l2 = false);

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept;

void q6k_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream, bool use_l2 = false);

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream);

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int tokens, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_len_dev,
                         int64_t prefix_len, Stream stream,
                         const int64_t* rope_pos_offset_dev = nullptr);

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream, const int32_t* valid_rows_dev = nullptr);

void gather_tree_taps_dev(const __nv_bfloat16* src_taps, const int32_t* path_indices_dev,
                          const int32_t* valid_rows_dev, __nv_bfloat16* dst_taps, int max_rows,
                          int tap_cols, Stream stream);

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream);

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream);

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
               int tokens, int q_dim, int kv_dim, Stream stream);

void split_kv(const __nv_bfloat16* kv, __nv_bfloat16* k, __nv_bfloat16* v, int tokens, int kv_dim,
              Stream stream);

void store_ring_kv(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_ring,
                   __nv_bfloat16* v_ring, int tokens, int64_t start_pos, int ring_slots,
                   int kv_dim, Stream stream);

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream);

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map = nullptr);

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map = nullptr);

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, const uint64_t* seed_dev, uint64_t seed, int slots,
                   int top_k, int rank, float post_softcap, int32_t* draft_tokens_out,
                   int32_t* draft_count_out, float* draft_confidences_out, float conf_threshold,
                   Stream stream);

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int pred_slots, int top_k, int rank,
                   float post_softcap, Stream stream);

void gather_pred_hidden_batched(const __nv_bfloat16* h_in, __nv_bfloat16* pred_out, int batch_size,
                                int block_size, int pred_offset, int num_pred, int hidden,
                                Stream stream);

void pack_commit_taps_batched_dev(const BatchCommitDevDesc* desc_dev, __nv_bfloat16* dst_taps,
                                  int total_rows, int tap_cols, Stream stream);

void fused_kv_norm_rope_store_batched_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                          const BatchCommitDevDesc* desc_dev,
                                          std::size_t layer_k_off_elems,
                                          std::size_t layer_v_off_elems, int total_rows,
                                          int kv_heads, int head_dim, float rms_norm_eps,
                                          float rope_theta, int ring_slots, Stream stream);

void write_batch_commit_desc_dev(BatchCommitDevDesc* dst_dev, const BatchCommitDevDesc& desc,
                                 Stream stream);

void write_batch_draft_wave_desc_dev(BatchDraftWaveDesc* dst_dev, const BatchDraftWaveDesc& desc,
                                     Stream stream);

void set_batch_draft_params_dev(const BatchDraftWaveDesc* desc_dev, int batch_size,
                                int32_t mask_token_id, int block_size, int pred_k,
                                int32_t* block_ids_out, Stream stream, int32_t vocab_size = 0);

void gather_embed_stage_batched_dev(const BatchDraftWaveDesc* desc_dev, __nv_bfloat16* residual,
                                    int batch_size, int block_size, int hidden, Stream stream);

void fused_qkv_norm_rope_batched_dev(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                     const __nv_bfloat16* k_norm_w, __nv_bfloat16* q,
                                     __nv_bfloat16* k, __nv_bfloat16* v, int batch_size,
                                     int block_size, int q_heads, int kv_heads, int head_dim,
                                     float rms_norm_eps, float rope_theta,
                                     const BatchDraftWaveDesc* desc_dev, Stream stream);

void block_attention_batched_dev(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                 const __nv_bfloat16* v_blk, const BatchDraftWaveDesc* desc_dev,
                                 std::size_t layer_k_off_elems, std::size_t layer_v_off_elems,
                                 __nv_bfloat16* out, int batch_size, int block_size, int q_heads,
                                 int kv_heads, int head_dim, int ring_slots, int sliding_window,
                                 bool is_causal, Stream stream);

void selector_walk_batched_dev(const int32_t* cand_ids, const float* unary_logits,
                               const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                               const weights::Dense& succ_codebook,
                               const BatchDraftWaveDesc* desc_dev, int batch_size, int slots,
                               int top_k, int rank, float post_softcap, bool write_confidences,
                               float conf_threshold, Stream stream);

void selector_tree_batched_dev(const int32_t* cand_ids, const float* unary_logits,
                               const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                               const weights::Dense& succ_codebook,
                               const BatchDraftWaveDesc* desc_dev, int batch_size, int pred_slots,
                               int top_k, int rank, float post_softcap, Stream stream);

}

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        int unembed_rows,
                                        weights::DenseFormat unembed_format = weights::DenseFormat::bf16,
                                        bool with_compact_q4 = false);

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                         int max_chunk_rows = k_ctx_chunk_rows);

std::size_t measure_batched_draft_scratch_bytes(
    const Config& cfg, weights::DenseFormat weight_format, int unembed_rows,
    weights::DenseFormat unembed_format = weights::DenseFormat::bf16,
    int max_wave_slots = k_max_draft_wave_slots, int max_tokens = 0,
    bool with_compact_q4 = false);

std::size_t measure_batched_commit_scratch_bytes(const Config& cfg,
                                                 weights::DenseFormat weight_format,
                                                 int max_total_rows = k_max_batch_commit_rows);

class DFlash2 final : public draft::Drafter {
  public:
    struct DraftIo {
        const __nv_bfloat16* pred_hidden = nullptr;
        int32_t* cand_ids = nullptr;
        float* unary_logits = nullptr;
        const __nv_bfloat16* h_sel = nullptr;
    };

    struct ShortlistTier {
        int vocab = 0;
        int hot_offset = 0;
        int32_t* row_map_dev = nullptr;
        uint64_t synced_gen = 0;
    };

    struct SlotState {
        std::byte* kv_ring_base = nullptr;
        std::byte* checkpoint_buf = nullptr;
        DeviceParams* params_dev = nullptr;
        __nv_bfloat16* embed_stage_dev = nullptr;
        __nv_bfloat16* commit_taps_stage_dev = nullptr;
        std::vector<LayerKvRing> layer_rings;

        int length = 0;
        int checkpoint_length = 0;
        int proposal_max_tokens = 0;
        bool has_checkpoint = false;
        std::vector<int32_t> ckpt_ctx_tokens;

        DraftIo draft_io{};
        std::array<cuda::Graph, k_max_shortlist_tiers> draft_graphs{};
        std::array<cuda::Graph, k_max_shortlist_tiers> draft_tree_graphs{};
        cuda::Graph draft_post_graph{};
        std::array<cuda::Graph, k_max_block_size> commit_graphs{};
        bool graph_ready = false;
    };

    static std::size_t per_slot_state_bytes(const Config& cfg, int max_ctx_tokens,
                                            int num_slots = 1,
                                            bool embed_on_host = false) noexcept {
        return seppia::dflash2::per_slot_state_bytes(cfg, max_ctx_tokens, num_slots, embed_on_host);
    }

    DFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
            const std::filesystem::path& model_path, const draft::SharedWeights& shared_weights,
            int max_ctx_tokens, Stream stream, LoadOptions load_opts = {});
    ~DFlash2() noexcept override;

    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override {
        return cfg_.target_layer_ids;
    }
    int max_tokens() const noexcept override { return max_tokens_; }
    float resolved_min_confidence() const noexcept override { return min_confidence_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_hash_; }
    draft::Proposal proposal_buffers() const noexcept override;

    bool supports_multi_slot() const noexcept override { return true; }
    int num_slots() const noexcept override { return static_cast<int>(slots_.size()); }
    void configure_slots(int slots, Stream stream) override;
    std::size_t extra_slot_vram_bytes(int max_ctx_tokens) const noexcept override;
    std::size_t extra_slots_vram_bytes(int total_slots,
                                       int max_ctx_tokens) const noexcept override;
    draft::Proposal proposal_buffers_slot(int slot) const override;

    void reset(Stream stream) override;
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override;

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override;
    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

    void reset_slot(int slot, Stream stream) override;
    void note_prompt_slot(int slot, std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) override;
    draft::Proposal propose_slot(int slot, int32_t anchor_token, int token_pos, float temperature,
                                 uint64_t seed, Stream stream) override;
    draft::Proposal advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                 const int32_t* verified_tokens_dev,
                                 const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream stream) override;
    void finish_round_slot(int slot, std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) override;
    void advance_batch(std::span<const draft::BatchAdvanceReq> reqs, Stream stream) override;

    void save_checkpoint_slot(int slot, Stream stream) override;
    void restore_checkpoint_slot(int slot, Stream stream) override;
    void clone_checkpoint_slot(int src_slot, int dst_slot, Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans_slot(int slot) const override;
    std::vector<DeviceSpan> checkpoint_write_spans_slot(int slot) override;
    std::span<const int32_t> context_tokens_slot(int slot) const override;
    void adopt_checkpoint_slot(int slot, std::span<const int32_t> ctx_tokens,
                               Stream stream) override;

    const Config& config() const noexcept { return cfg_; }
    int ring_slots() const noexcept { return ring_slots_; }
    std::size_t kv_ring_bytes() const noexcept { return kv_ring_bytes_; }
    std::size_t slot_vram_bytes() const noexcept { return per_slot_bytes_; }
    std::size_t scratch_bytes() const noexcept { return scratch_bytes_; }
    std::size_t heap_bytes() const noexcept { return heap_.used_bytes(); }
    bool codebooks_on_host() const noexcept { return codebooks_on_host_; }
    std::size_t codebook_bytes() const noexcept { return codebook_bytes_; }
    int compact_q4_vocab() const noexcept { return compact_q4_vocab_; }
    int num_shortlist_tiers() const noexcept { return num_tiers_; }
    int active_shortlist_tier() const noexcept { return active_tier_; }
    int length() const noexcept { return slots_.empty() ? 0 : slots_[0].length; }
    int slot_length(int slot) const;
    void set_slot_length(int slot, int length);
    void observe_tokens(std::span<const int32_t> tokens) noexcept;
    void sync_shortlist(Stream stream) { sync_active_shortlist(stream); }

    bool supports_tree_mode() const noexcept override { return !shared_.sharded_unembed; }
    void configure_tree(const TreeConfig& cfg) noexcept;
    const TreeConfig& tree_config() const noexcept { return tree_cfg_; }
    void set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept override;
    TreeProposal tree_proposal_buffers() const noexcept;
    TreeProposal tree_proposal_buffers_slot(int slot) const;

    TreeProposal propose_tree_dev(int32_t anchor_token, const int32_t* anchor_dev,
                                  int64_t token_pos, const int64_t* token_pos_dev,
                                  float temperature, uint64_t seed, Stream stream, int slot = 0,
                                  const TreeConfig* override_cfg = nullptr,
                                  int64_t rope_pos_offset = 0,
                                  const uint64_t* seed_dev = nullptr);

    void propose_batch_tree_dev(std::span<const BatchTreeReq> reqs, Stream stream);

    int cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset, float temperature,
                             uint64_t seed, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream stream) override;
    int cascade_draft_tokens_slot(int slot, int32_t anchor_token, int base_pos, int rope_offset,
                                  float temperature, uint64_t seed, std::span<int32_t> out_tokens,
                                  std::span<float> out_confs, Stream stream);

    draft::Proposal cascade_draft_dev(int32_t anchor_token, const int32_t* anchor_dev, int base_pos,
                                      int rope_offset, float temperature, uint64_t seed,
                                      Stream stream, int slot = 0);

    void commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream);
    void commit_taps_only_slot(int slot, const uint16_t* taps_bf16_dev, int rows, int start_pos,
                               Stream stream);
    void commit_tree_taps_dev(const uint16_t* tree_taps_bf16_dev, const int32_t* path_indices_dev,
                              const int32_t* valid_rows_dev, int max_rows, int64_t start_pos,
                              const int64_t* start_pos_dev, Stream stream, int slot = 0);
    draft::Proposal override_proposal(std::span<const int32_t> tokens, Stream stream);
    draft::Proposal override_proposal_slot(int slot, std::span<const int32_t> tokens,
                                           Stream stream, int max_tokens_cap = 0);

  private:
    struct BatchCommitKey {
        int total_rows = 0;
        Stream stream = nullptr;
        bool operator==(const BatchCommitKey&) const noexcept = default;
    };

    struct BatchDraftKey {
        int wave_n = 0;
        int pred_k = 0;
        int shortlist_tier = 0;
        bool tree_mode = false;
        Stream stream = nullptr;
        bool operator==(const BatchDraftKey&) const noexcept = default;
    };

    struct BatchDraftPayload {
        DraftIo io{};
        bool uses_topk_fallback = false;
        bool uses_dequant_fallback = false;
    };

    void check_slot(int slot) const;
    int resolved_tree_target_nodes(const TreeConfig& cfg) const noexcept;
    int resolved_tree_evict_nodes(const TreeConfig& cfg, int target_nodes) const noexcept;
    draft::Proposal make_proposal(const SlotState& s) const noexcept;
    TreeProposal make_tree_proposal(const SlotState& s, const TreeConfig& cfg) const noexcept;
    void update_fingerprint() noexcept;
    void init_shortlist(Stream stream);
    void sync_active_shortlist(Stream stream);
    void rebuild_hot_mask() noexcept;
    void reset_shortlist_state() noexcept;
    bool tier_uses_compact_q4(int tier_idx) const noexcept;
    void init_batch_desc_staging();
    void drain_desc_rings() noexcept;
    void stage_commit_desc(const kernels::BatchCommitDevDesc& desc, Stream stream);
    void stage_wave_desc(const kernels::BatchDraftWaveDesc& desc, Stream stream);
    void allocate_slots(int slots, Stream stream);
    void run_draft_pass(int slot, nn::Ctx& c, int tier_idx, bool tree_mode = false,
                        bool skip_unembed = false, DraftIo* out_io = nullptr,
                        bool emit_notes = true) const;
    void run_draft_post(int slot, const DraftIo& io, Stream stream) const;
    void run_sharded_draft_tail(int slot, const DraftIo& io, Stream stream, bool use_graph) const;
    void run_commit_chunk(int slot, nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                          const int64_t* start_pos_dev, int64_t start_pos,
                          const int32_t* valid_rows_dev = nullptr) const;
    void run_batched_commit(std::span<const draft::BatchAdvanceReq> reqs, int total_rows,
                            Stream stream);
    void run_batched_draft_pass(int wave_n, int pred_k, int tier_idx, bool tree_mode,
                                bool skip_unembed, DraftIo* out_io, bool emit_notes,
                                Stream stream) const;
    void run_batched_draft_wave(int wave_n, int pred_k, bool tree_mode,
                                const kernels::BatchDraftWaveDesc& desc, Stream stream);
    void run_batched_draft_post(const DraftIo& io, int wave_n, int pred_k, Stream stream) const;
    void run_sharded_batched_unembed(const DraftIo& io, int total_pred, Stream stream,
                                     bool use_graph) const;
    void run_sharded_batched_tail(const BatchDraftKey& key, const DraftIo& io, int wave_n,
                                  int pred_k, Stream stream);
    void dispatch_draft_wave(std::span<const draft::BatchAdvanceReq> reqs,
                             std::span<const int> wave_indices, Stream stream);
    void launch_draft_graph(int slot, int tier_idx, bool tree_mode, Stream stream);
    void launch_draft(int slot, int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                      float temperature, uint64_t seed, Stream stream, int64_t rope_pos_offset = 0);
    void ensure_graphs(Stream stream);

    Config cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    bool use_cuda_graphs_ = true;
    bool draft_uses_topk_fallback_ = false;
    bool draft_uses_dequant_fallback_ = false;
    weights::DenseFormat weight_format_ = weights::DenseFormat::bf16;
    int heavy_int4_group_elems_ = 128;
    float min_confidence_ = 0.0f;
    int max_ctx_tokens_ = 0;
    int ring_slots_ = 0;
    int max_tokens_ = 0;
    int valid_vocab_ = 0;
    uint64_t fingerprint_hash_ = 0;
    Stream last_stream_ = nullptr;
    std::size_t vram_reserve_bytes_ = 0;

    cuda::Heap heap_;
    cuda::MappedHost codebooks_host_;
    bool codebooks_on_host_ = false;
    std::size_t codebook_bytes_ = 0;

    draft::SharedWeights shared_{};
    nn::Linear fc_{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm_{};
    nn::RmsNorm<__nv_bfloat16> final_norm_{};
    nn::RoPE rope_{};
    nn::Linear selector_proj_{};
    weights::Dense pred_codebook_{};
    weights::Dense succ_codebook_{};
    std::vector<LayerWeights> layers_;

    cuda::DeviceBuffer compact_q4_buf_;
    int compact_q4_vocab_ = 0;
    int32_t* shortlist_map_dev_ = nullptr;
    cuda::PinnedHost shortlist_hot_pinned_;
    int shortlist_pin_phase_ = 0;
    std::array<cuda::Event, 2> shortlist_pin_done_{};
    std::array<bool, 2> shortlist_pin_in_flight_{};
    std::array<ShortlistTier, k_max_shortlist_tiers> tiers_{};
    int num_tiers_ = 0;
    int active_tier_ = 0;
    std::array<std::array<int32_t, k_shortlist_hot_slots>, k_max_shortlist_tiers> hot_ring_{};
    std::array<int, k_max_shortlist_tiers> hot_cursor_{};
    std::array<uint64_t, k_max_shortlist_tiers> hot_gen_{};
    std::vector<uint8_t> hot_mask_;
    std::array<uint32_t, k_max_shortlist_tiers> miss_mask_{};
    int obs_count_ = 0;
    int win_pos_ = 0;

    TreeConfig tree_cfg_{};
    SuffixHint suffix_hint_{};
    cuda::PinnedHost cascade_io_pinned_;

    void* scratch_base_ = nullptr;
    std::size_t scratch_bytes_ = 0;
    cuda::DeviceBuffer batch_scratch_;
    void* batch_scratch_base_ = nullptr;
    std::size_t batch_scratch_bytes_ = 0;
    std::size_t batch_scratch_need_bytes_ = 0;
    std::size_t kv_ring_bytes_ = 0;
    std::size_t per_slot_bytes_ = 0;
    bool embed_on_host_ = false;

    cuda::DeviceBuffer slots_arena_;
    std::vector<SlotState> slots_;

    cuda::DeviceBuffer batch_desc_dev_;
    kernels::BatchCommitDevDesc* dev_commit_desc_ = nullptr;
    kernels::BatchDraftWaveDesc* dev_wave_desc_ = nullptr;
    cuda::PinnedHost batch_desc_host_;
    kernels::BatchCommitDevDesc* host_commit_desc_ring_ = nullptr;
    kernels::BatchDraftWaveDesc* host_wave_desc_ring_ = nullptr;
    int commit_desc_ring_slot_ = 0;
    int wave_desc_ring_slot_ = 0;
    std::array<cuda::Event, k_batch_desc_ring> commit_desc_done_{};
    std::array<bool, k_batch_desc_ring> commit_desc_in_flight_{};
    std::array<cuda::Event, k_batch_desc_ring> wave_desc_done_{};
    std::array<bool, k_batch_desc_ring> wave_desc_in_flight_{};
    model::GraphCache<BatchCommitKey, std::monostate, k_max_batch_graphs> batch_commit_graphs_;
    model::GraphCache<BatchDraftKey, BatchDraftPayload, k_max_batch_graphs> batch_draft_graphs_;
    model::GraphCache<BatchDraftKey, std::monostate, k_max_batch_graphs> batch_draft_post_graphs_;
};

std::unique_ptr<draft::Drafter> make_dflash2(const draft::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const draft::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream);

std::unique_ptr<draft::Drafter> make_hybrid_dflash2(const draft::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const draft::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream);

#endif

}
