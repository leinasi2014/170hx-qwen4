#pragma once

#include "seppia/kv.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::attn {

inline constexpr int k_gqa_max_m = 8;
inline constexpr int k_gqa_max_tree_m = 16;
inline constexpr int k_gqa_max_seal_step_m = 128;
inline constexpr int k_max_batch_lanes = 8;
inline constexpr int k_gqa_head_dim = 256;
inline constexpr int k_gqa_seal_halves = 2;
inline constexpr int k_gqa_max_splits = 64;
inline constexpr int k_qsa_head_dim = 128;
inline constexpr int k_qsa_compress_ratio = 4;
inline constexpr int k_qsa_max_top_blocks = 512;

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int qsa_committed_blocks(int64_t p0, int mi, int r, bool deferred) noexcept {
    return static_cast<int>((deferred ? p0 : (p0 + mi + 1)) / r);
}

struct GqaShape {
    int q_heads = 16;
    int kv_heads = 2;
    int head_dim = k_gqa_head_dim;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
    constexpr int seal_halves() const noexcept { return head_dim / 128; }
};
static_assert(std::is_trivially_copyable_v<GqaShape>);
static_assert(!std::is_polymorphic_v<GqaShape>);

constexpr int gqa_seal_k_bits(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::seal4:
        case kv::Format::seal42: return 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal2:  return 2;
        default:                 return 0;
    }
}

constexpr int gqa_seal_v_bits(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::seal4:  return 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal42:
        case kv::Format::seal2:  return 2;
        default:                 return 0;
    }
}

constexpr std::size_t gqa_seal_k_block_bytes(kv::Format fmt, int head_dim = k_gqa_head_dim) noexcept {
    const int b = gqa_seal_k_bits(fmt);
    if (b <= 0 || head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * static_cast<std::size_t>(b * 256 + 32);
}

constexpr std::size_t gqa_seal_v_block_bytes(kv::Format fmt, int head_dim = k_gqa_head_dim) noexcept {
    const int b = gqa_seal_v_bits(fmt);
    if (b <= 0 || head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * static_cast<std::size_t>(b * 256 + 32);
}

constexpr std::size_t gqa_seal_aux_block_bytes(int head_dim = k_gqa_head_dim) noexcept {
    if (head_dim <= 0 || (head_dim % 128) != 0) return 0;
    return static_cast<std::size_t>(head_dim / 128) * std::size_t{144};
}

constexpr std::size_t gqa_seal_sink_bytes(int kv_heads, int head_dim = k_gqa_head_dim) noexcept {
    return static_cast<std::size_t>(kv_heads) * kv::k_seal_sink_tokens *
           static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
}

constexpr std::size_t gqa_seal_win_bytes(int kv_heads, int head_dim = k_gqa_head_dim) noexcept {
    return static_cast<std::size_t>(kv_heads) * kv::k_seal_ring_tokens *
           static_cast<std::size_t>(head_dim) * sizeof(uint16_t);
}

struct GqaPackKv {
    kv::Format format = kv::Format::bf16;
    const void* k = nullptr;
    const void* v = nullptr;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaPackKv>);
static_assert(!std::is_polymorphic_v<GqaPackKv>);

void gqa_pack_kv(const GqaPackKv& args, Stream stream);

struct GqaSealStep {
    kv::Format format = kv::Format::seal2;
    const int64_t* pos = nullptr;
    int m = 1;
    int layers = 1;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    const void* k_win[kv::k_max_full_visits]{};
    const void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealStep>);
static_assert(!std::is_polymorphic_v<GqaSealStep>);

void gqa_seal_step(const GqaSealStep& args, Stream stream);

struct GqaSealBlocks {
    kv::Format format = kv::Format::seal2;
    int64_t b_start = 0;
    int n_blocks = 0;
    int layers = 1;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* aux_cache[kv::k_max_full_visits]{};
    const void* k_win[kv::k_max_full_visits]{};
    const void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaSealBlocks>);
static_assert(!std::is_polymorphic_v<GqaSealBlocks>);

void gqa_seal_blocks(const GqaSealBlocks& args, Stream stream);

struct QsaIndexAppend {
    const void* k_raw = nullptr;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int tokens = 0;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    float* k_raw_tail = nullptr;
    uint8_t* k_pool_fp8 = nullptr;
    float* k_raw_tail_snap = nullptr;
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppend>);
static_assert(!std::is_polymorphic_v<QsaIndexAppend>);

void qsa_index_append(const QsaIndexAppend& args, Stream stream);

struct QsaIndexSelect {
    const void* q_idx = nullptr;
    const uint8_t* k_pool_fp8 = nullptr;
    int m = 1;
    int q_heads = 4;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int max_blocks = 0;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    int32_t* selected_blocks = nullptr;
    int32_t* selected_counts = nullptr;
    int max_blocks_hint = 0;
    void* topk_scratch = nullptr;
    std::size_t topk_scratch_bytes = 0;
    bool committed_only = false;
};
static_assert(std::is_trivially_copyable_v<QsaIndexSelect>);
static_assert(!std::is_polymorphic_v<QsaIndexSelect>);

struct QsaSelectTopk {
    const float* scores = nullptr;
    int m = 1;
    int compress_ratio = k_qsa_compress_ratio;
    int top_blocks = 512;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int max_blocks = 0;
    int32_t* selected_blocks = nullptr;
    int32_t* selected_counts = nullptr;
    void* topk_scratch = nullptr;
    std::size_t topk_scratch_bytes = 0;
    bool committed_only = false;
};
static_assert(std::is_trivially_copyable_v<QsaSelectTopk>);
static_assert(!std::is_polymorphic_v<QsaSelectTopk>);

inline constexpr int k_qsa_u16_min_m = 64;
inline constexpr int k_qsa_u16_max_q_heads = 4;
inline constexpr int k_qsa_u16_max_top_blocks = k_qsa_max_top_blocks;

constexpr std::size_t qsa_prefill_u16_row_bytes(int max_blocks) noexcept {
    if (max_blocks <= 0) return 0;
    return static_cast<std::size_t>((max_blocks + 7) & ~7) * sizeof(uint16_t);
}

std::size_t qsa_select_topk_scratch_bytes(int max_m, int top_blocks) noexcept;
std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept;
void qsa_select_topk(const QsaSelectTopk& args, Stream stream);
void qsa_index_select(const QsaIndexSelect& args, Stream stream);

struct GqaDecode {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    int m = 1;
    kv::Format format = kv::Format::bf16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* aux_cache = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    int max_ctx_tokens = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    float scale = 0.0f;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    void* out = nullptr;
    GqaShape shape{};
    int32_t* out_q8_qs = nullptr;
    float* out_q8_ds = nullptr;
    void* sparse_union_scratch = nullptr;
    std::size_t sparse_union_scratch_bytes = 0;
    const uint64_t* tree_ancestor_masks = nullptr;
    const int32_t* tree_depths = nullptr;
};
static_assert(std::is_trivially_copyable_v<GqaDecode>);
static_assert(!std::is_polymorphic_v<GqaDecode>);

constexpr std::size_t gqa_sparse_union_scratch_bytes(int max_m, int max_top_blocks) noexcept {
    if (max_m <= 1 || max_top_blocks <= 0) return 0;
    const std::size_t cap =
        static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_top_blocks) +
        static_cast<std::size_t>(max_m);
    const std::size_t blocks_bytes = (cap * sizeof(int32_t) + 255u) & ~std::size_t{255};
    const std::size_t masks_bytes = (cap * sizeof(uint8_t) + 255u) & ~std::size_t{255};
    return blocks_bytes + masks_bytes + std::size_t{256};
}

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape = {}) noexcept;
void gqa_decode(const GqaDecode& args, Stream stream);

struct GqaPrefill {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    kv::Format format = kv::Format::bf16;
    const void* k_cache = nullptr;
    const void* v_cache = nullptr;
    const void* aux_cache = nullptr;
    const void* k_sink = nullptr;
    const void* v_sink = nullptr;
    const void* k_win = nullptr;
    const void* v_win = nullptr;
    int tokens = 0;
    int pos0 = 0;
    int kv_len = 0;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    float scale = 0.0f;
    void* out = nullptr;
    GqaShape shape{};
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<GqaPrefill>);
static_assert(!std::is_polymorphic_v<GqaPrefill>);

inline constexpr int k_gqa_prefill_unpack_max_kv = 2097152;

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape = {},
                                      int max_tokens = 2048) noexcept;
void gqa_prefill(const GqaPrefill& args, Stream stream);

struct AttnSlotPointers {
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    void* qsa_pool_fp8 = nullptr;
    float* qsa_k_tail = nullptr;
    float* qsa_k_tail_snap = nullptr;
};
static_assert(std::is_trivially_copyable_v<AttnSlotPointers>);
static_assert(!std::is_polymorphic_v<AttnSlotPointers>);

struct AttnLaneControl {
    int32_t phys_slot = 0;
    int32_t active = 0;
    int64_t pos0 = 0;
    int64_t rope_pos = 0;
    int32_t m_valid = 0;
    int32_t qsa_blocks = 0;
    int32_t eff_splits = 0;
    int32_t accepted_idx = 0;
};
static_assert(std::is_trivially_copyable_v<AttnLaneControl>);
static_assert(!std::is_polymorphic_v<AttnLaneControl>);

void gqa_warmup_smem_attributes(kv::Format fmt, const GqaShape& shape = {});

struct QsaQkvPrepBatched {
    const void* q_in = nullptr;
    const void* k_in = nullptr;
    const void* v_in = nullptr;
    int q_in_row_stride = 0;
    int k_in_row_stride = 0;
    int v_in_row_stride = 0;
    int q_in_head_stride = 0;
    int k_in_head_stride = 0;
    int v_in_head_stride = 0;
    const float* q_norm_weight = nullptr;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int b_bucket = 1;
    int m_stride = 1;
    const AttnLaneControl* lanes_dev = nullptr;
    void* q_out = nullptr;
    void* k_out = nullptr;
    void* v_out = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<QsaQkvPrepBatched>);
static_assert(!std::is_polymorphic_v<QsaQkvPrepBatched>);

void qsa_qkv_prep_batched(const QsaQkvPrepBatched& args, Stream stream);

struct QsaIdxPrepBatched {
    const void* q_in = nullptr;
    const void* k_in = nullptr;
    int q_in_row_stride = 0;
    int k_in_row_stride = 0;
    int q_in_head_stride = 0;
    const float* q_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int q_heads = 4;
    int head_dim = k_qsa_head_dim;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int b_bucket = 1;
    int m_stride = 1;
    const AttnLaneControl* lanes_dev = nullptr;
    void* q_out = nullptr;
    void* k_out = nullptr;
};
static_assert(std::is_trivially_copyable_v<QsaIdxPrepBatched>);
static_assert(!std::is_polymorphic_v<QsaIdxPrepBatched>);

void qsa_idx_prep_batched(const QsaIdxPrepBatched& args, Stream stream);

struct GqaPackKvBatched {
    kv::Format format = kv::Format::bf16;
    const void* k = nullptr;
    const void* v = nullptr;
    int k_row_stride = 0;
    int v_row_stride = 0;
    int b_bucket = 1;
    int m_stride = 1;
    const AttnLaneControl* lanes_dev = nullptr;
    const AttnSlotPointers* slots_dev = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaPackKvBatched>);
static_assert(!std::is_polymorphic_v<GqaPackKvBatched>);

void gqa_pack_kv_batched(const GqaPackKvBatched& args, Stream stream);

struct QsaIndexAppendBatched {
    const void* k_raw = nullptr;
    int k_raw_row_stride = 0;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int b_bucket = 1;
    int m_stride = 1;
    const AttnLaneControl* lanes_dev = nullptr;
    const AttnSlotPointers* slots_dev = nullptr;
    bool record_tail_snap = false;
};
static_assert(std::is_trivially_copyable_v<QsaIndexAppendBatched>);
static_assert(!std::is_polymorphic_v<QsaIndexAppendBatched>);

void qsa_index_append_only_batched(const QsaIndexAppendBatched& args, Stream stream);

struct QsaIndexSelectBatched {
    const void* q_idx = nullptr;
    int q_idx_row_stride = 0;
    const void* k_raw = nullptr;
    int k_raw_row_stride = 0;
    const float* k_norm_weight = nullptr;
    float norm_eps = 1e-6f;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int b_bucket = 1;
    int m_stride = 1;
    int q_heads = 4;
    int head_dim = k_qsa_head_dim;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    int max_qsa_blocks = 0;
    const AttnLaneControl* lanes_dev = nullptr;
    const AttnSlotPointers* slots_dev = nullptr;
    bool record_tail_snap = false;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    int32_t* selected_blocks = nullptr;
    int32_t* selected_counts = nullptr;
    bool committed_only = false;
};
static_assert(std::is_trivially_copyable_v<QsaIndexSelectBatched>);
static_assert(!std::is_polymorphic_v<QsaIndexSelectBatched>);

std::size_t qsa_batch_index_select_scratch_bytes(int max_batch, int max_m, int max_blocks) noexcept;
void qsa_index_select_batched(const QsaIndexSelectBatched& args, Stream stream);

struct GqaDecodeBatched {
    const void* q = nullptr;
    const void* gate = nullptr;
    int gate_head_stride = 0;
    int gate_row_stride = 0;
    int b_bucket = 1;
    int m_stride = 1;
    kv::Format format = kv::Format::bf16;
    const AttnLaneControl* lanes_dev = nullptr;
    const AttnSlotPointers* slots_dev = nullptr;
    int max_ctx_tokens = 0;
    bool sparse_qsa = true;
    const int32_t* selected_blocks = nullptr;
    int top_blocks = 0;
    int compress_ratio = k_qsa_compress_ratio;
    int budget_tokens = 2048;
    int max_splits = 0;
    float scale = 0.0f;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    void* out = nullptr;
    GqaShape shape{};
    int32_t* out_q8_qs = nullptr;
    float* out_q8_ds = nullptr;
    void* sparse_union_scratch = nullptr;
    std::size_t sparse_union_scratch_bytes = 0;
    const uint64_t* tree_ancestor_masks = nullptr;
    const int32_t* tree_depths = nullptr;
    int tree_stride = 0;
};
static_assert(std::is_trivially_copyable_v<GqaDecodeBatched>);
static_assert(!std::is_polymorphic_v<GqaDecodeBatched>);

constexpr std::size_t gqa_batch_sparse_union_scratch_bytes(int max_batch, int max_m,
                                                           int max_top_blocks) noexcept {
    if (max_batch <= 0) return 0;
    return static_cast<std::size_t>(max_batch) *
           gqa_sparse_union_scratch_bytes(max_m, max_top_blocks);
}

std::size_t gqa_batch_decode_scratch_bytes(int max_batch, int max_m,
                                           const GqaShape& shape = {}) noexcept;
void gqa_decode_batched(const GqaDecodeBatched& args, Stream stream);

struct GqaCompactTreeKv {
    kv::Format format = kv::Format::bf16;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const int32_t* path_nodes_dev = nullptr;
    const int32_t* path_len_dev = nullptr;
    int path_len = 0;
    int max_nodes = 0;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactTreeKv>);
static_assert(!std::is_polymorphic_v<GqaCompactTreeKv>);

struct GqaCompactTreeKvMulti {
    kv::Format format = kv::Format::bf16;
    int64_t pos0 = 0;
    const int64_t* pos_dev = nullptr;
    const int32_t* path_nodes_dev = nullptr;
    const int32_t* path_len_dev = nullptr;
    int path_len = 0;
    int max_nodes = 0;
    int layers = 1;
    void* k_cache[kv::k_max_full_visits]{};
    void* v_cache[kv::k_max_full_visits]{};
    void* k_sink[kv::k_max_full_visits]{};
    void* v_sink[kv::k_max_full_visits]{};
    void* k_win[kv::k_max_full_visits]{};
    void* v_win[kv::k_max_full_visits]{};
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactTreeKvMulti>);
static_assert(!std::is_polymorphic_v<GqaCompactTreeKvMulti>);

struct GqaCompactTreeKvBatched {
    kv::Format format = kv::Format::bf16;
    int b_bucket = 1;
    int m_stride = 1;
    int path_stride = 0;
    const AttnLaneControl* lanes_dev = nullptr;
    const AttnSlotPointers* slots_dev = nullptr;
    const int32_t* path_nodes_dev = nullptr;
    const int32_t* path_lens_dev = nullptr;
    GqaShape shape{};
};
static_assert(std::is_trivially_copyable_v<GqaCompactTreeKvBatched>);
static_assert(!std::is_polymorphic_v<GqaCompactTreeKvBatched>);

void gqa_compact_tree_kv(const GqaCompactTreeKv& args, Stream stream);
void gqa_compact_tree_kv_multi(const GqaCompactTreeKvMulti& args, Stream stream);
void gqa_compact_tree_kv_batched(const GqaCompactTreeKvBatched& args, Stream stream);

}
