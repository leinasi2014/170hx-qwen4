#pragma once

#include "core/cuda/allreduce.h"
#include "kernels/head/head.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {

inline constexpr int k_max_batch = 8;
inline constexpr int k_max_lane_m = 8;
inline constexpr int k_qwen4_max_tree_nodes = 16;
inline constexpr int k_hc_int8_max_m = k_max_batch * k_max_lane_m;
inline constexpr int k_hc_down_max_rows = 260;
inline constexpr int k_hc_down_max_row_blocks = (k_hc_down_max_rows + 15) / 16;
inline constexpr int k_hc_down_split_k = 4;

constexpr std::size_t hc_split_partial_bytes(int max_m) noexcept {
    if (max_m <= 0) return 0;
    const std::size_t m_tiles = static_cast<std::size_t>((max_m + 7) / 8);
    return m_tiles * static_cast<std::size_t>(k_hc_down_max_row_blocks) *
           static_cast<std::size_t>(k_hc_down_split_k) * 128u * sizeof(float);
}

constexpr std::size_t hc_split_done_bytes(int max_m) noexcept {
    if (max_m <= 0) return 0;
    const std::size_t m_tiles = static_cast<std::size_t>((max_m + 7) / 8);
    return m_tiles * static_cast<std::size_t>(k_hc_down_max_row_blocks) * sizeof(uint32_t);
}

struct alignas(32) Qwen4BatchLaneDesc {
    int32_t phys_slot = 0;
    int32_t active = 0;
    int64_t pos0 = 0;
    int64_t rope_pos = 0;
    int32_t m_valid = 0;
    int32_t accepted_idx = -1;
};
static_assert(sizeof(Qwen4BatchLaneDesc) == 32);
static_assert(std::is_trivially_copyable_v<Qwen4BatchLaneDesc>);
static_assert(!std::is_polymorphic_v<Qwen4BatchLaneDesc>);

struct alignas(16) PenaltyParams {
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
};
static_assert(sizeof(PenaltyParams) == 16);
static_assert(std::is_trivially_copyable_v<PenaltyParams>);
static_assert(!std::is_polymorphic_v<PenaltyParams>);

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_down_inject_silu_int8(const weights::Dense& w, const __nv_bfloat16* xn,
                              __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                              int hc_count, bool merged_inject, bool evict_first,
                              float* split_partial, uint32_t* split_done, cudaStream_t stream);

bool hc_up_pre_mix_int8(const weights::Dense& w_up, const __nv_bfloat16* lo,
                        const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                        int hc_count, bool evict_first, cudaStream_t stream,
                        uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                        int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool allreduce_hc_post_combine(const cuda::AllReduceRankView& ar_view, __nv_bfloat16* hc_state,
                               const float* block_f32, const __nv_bfloat16* block_bf16,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

void add_gated_shared_bf16(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                           const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                           __nv_bfloat16* out_bf16, int tokens, int hidden, cudaStream_t stream);

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::size_t count, cudaStream_t stream);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream, const int32_t* tree_depths_dev = nullptr);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int32_t* tree_depths_dev = nullptr);

void gdn_conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                             const float* state_in, float* state_out, __nv_bfloat16* out,
                             int tokens, int channels, int conv_k, cudaStream_t stream,
                             float* state_snapshots = nullptr, int commit_tokens = -1);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void gdn_rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                        int z_row_stride, const float* weight, int tokens,
                                        int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                        cudaStream_t stream);

bool gdn_rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                           int z_row_stride, const float* weight, int tokens,
                                           int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                           int32_t* q8_qs, float* q8_ds, cudaStream_t stream);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1);

struct PleDeviceParams {
    uint64_t multipliers[k_max_ple_ngram]{};
    uint32_t head_vocab_sizes[k_max_ple_heads]{};
    uint32_t head_offsets[k_max_ple_heads]{};
    uint64_t total_rows = 0;
    int ngram_size = 0;
    int heads_per_ngram = 0;
    int n_heads = 0;
    int head_dim = 0;
    int32_t eos_token_id = 0;
    int32_t fallback_token_id = 0;
    float fp8_scale = 1.0f;
};
static_assert(std::is_trivially_copyable_v<PleDeviceParams>);
static_assert(!std::is_polymorphic_v<PleDeviceParams>);

using ::seppia::models::qwen4::supports_ple_uva_storage;

inline PleDeviceParams make_ple_device_params(const PleParams& pp, uint64_t total_rows,
                                              float fp8_scale = 1.0f) noexcept {
    PleDeviceParams dp{};
    for (int i = 0; i < k_max_ple_ngram; ++i) {
        dp.multipliers[i] = pp.multipliers[static_cast<std::size_t>(i)];
    }
    for (int h = 0; h < k_max_ple_heads; ++h) {
        dp.head_vocab_sizes[h] = pp.head_vocab_sizes[static_cast<std::size_t>(h)];
        dp.head_offsets[h] = pp.head_offsets[static_cast<std::size_t>(h)];
    }
    dp.total_rows = total_rows;
    dp.ngram_size = pp.ngram_size;
    dp.heads_per_ngram = pp.heads_per_ngram;
    dp.n_heads = pp.n_heads;
    dp.head_dim = pp.head_dim;
    dp.eos_token_id = pp.eos_token_id;
    dp.fallback_token_id = pp.image_token_id != 0 ? pp.image_token_id : pp.eos_token_id;
    dp.fp8_scale = fp8_scale;
    return dp;
}

inline PleDeviceParams make_ple_device_params(const PleHostTable& table) noexcept {
    return make_ple_device_params(table.params(), table.total_rows(), table.fp8_scale());
}

const PleUvaBackend& ple_uva_cuda_backend() noexcept;

bool enable_ple_uva(PleHostTable& table, bool allow = true,
                    std::size_t headroom_bytes = 0) noexcept;

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream);

void ple_uva_gather_dequant_slots(weights::Storage storage, const void* table_dev,
                                  const PleDeviceParams& params, const int32_t* tokens_dev,
                                  const int32_t* prev_tokens_dev, int prev_stride_elems,
                                  const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                                  __nv_bfloat16* out_bf16, cudaStream_t stream,
                                  bool index_prev_by_phys_slot = false,
                                  const int8_t* lane_tree_parents_dev = nullptr,
                                  int tree_stride_elems = 0);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream);

struct SnapCopyDesc {
    const float* snap_base;
    float* dst;
    uint32_t elems;
};
static_assert(std::is_trivially_copyable_v<SnapCopyDesc>);
static_assert(!std::is_polymorphic_v<SnapCopyDesc>);

void commit_snap_states_batched(const SnapCopyDesc* descs_dev, int count, int accepted_idx,
                                const int32_t* accepted_idx_dev, cudaStream_t stream);

void commit_snap_states_batched(const SnapCopyDesc* slot_descs_dev, int descs_per_slot,
                                const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                cudaStream_t stream,
                                const int32_t* accepted_idx_dev = nullptr);

void ple_dilated_conv1d_batched(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                const float* conv_w, float* const* slot_states_dev,
                                float* const* slot_snaps_dev, __nv_bfloat16* hc_state,
                                const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                                int channels, int conv_k, int dilation, bool record_snapshots,
                                cudaStream_t stream, std::size_t state_offset_elems = 0,
                                std::size_t snap_offset_elems = 0);

void qsa_qkv_prep_bf16_batched(const __nv_bfloat16* qg, int qg_row_stride,
                               const __nv_bfloat16* k_src, int k_row_stride,
                               const __nv_bfloat16* v_src, int v_row_stride,
                               const float* q_norm_w, const float* k_norm_w,
                               __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                               __nv_bfloat16* v_out, const Qwen4BatchLaneDesc* lanes_dev,
                               int b_bucket, int m_stride, int q_heads, int kv_heads,
                               int head_dim, int rotary_dim, float eps, float rope_theta,
                               bool apply_rope, cudaStream_t stream,
                               const int32_t* lane_tree_depths_dev = nullptr,
                               int tree_stride_elems = 0);

void qsa_idx_prep_bf16_batched(const __nv_bfloat16* qk_src, int src_row_stride,
                               const float* q_norm_w, __nv_bfloat16* q_out,
                               __nv_bfloat16* k_out, const Qwen4BatchLaneDesc* lanes_dev,
                               int b_bucket, int m_stride, int idx_q_heads, int idx_kv_heads,
                               int head_dim, int rotary_dim, float eps, float rope_theta,
                               bool prepare_q, bool copy_k, cudaStream_t stream,
                               const int32_t* lane_tree_depths_dev = nullptr,
                               int tree_stride_elems = 0);

void gdn_conv1d_silu_strided_batched(const __nv_bfloat16* x, int x_row_stride,
                                     const float* weight, float* const* slot_states_dev,
                                     float* const* slot_snaps_dev, __nv_bfloat16* out,
                                     const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                     int m_stride, int channels, int conv_k,
                                     bool record_snapshots, cudaStream_t stream,
                                     std::size_t state_offset_elems = 0,
                                     std::size_t snap_offset_elems = 0);

void apply_penalties_batched(float* logits, const uint32_t* penalty_state,
                             const PenaltyParams* params_dev,
                             const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                             int vocab_size, cudaStream_t stream,
                             const int32_t* step_tokens_dev = nullptr, int step_token_start = 1);

void record_penalty_tokens_batched(uint32_t* penalty_state, const int32_t* tokens_dev,
                                   const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                   int m_stride, int vocab_size, cudaStream_t stream,
                                   bool clamp_to_accepted = false);

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream);

struct alignas(8) ValId {
    float val = 0.0f;
    int32_t id = 0x7FFFFFFF;
};
static_assert(sizeof(ValId) == 8 && alignof(ValId) == 8);
static_assert(std::is_trivially_copyable_v<ValId>);
static_assert(!std::is_polymorphic_v<ValId>);

struct alignas(16) ShardedVerifyStats {
    float row_max[k_max_lane_m]{};
    float row_sum[k_max_lane_m]{};
    float draft_z[k_max_lane_m]{};
    int32_t has_draft[k_max_lane_m]{};
};
static_assert(sizeof(ShardedVerifyStats) == 128 && alignof(ShardedVerifyStats) == 16);
static_assert(std::is_trivially_copyable_v<ShardedVerifyStats>);
static_assert(!std::is_polymorphic_v<ShardedVerifyStats>);

struct alignas(16) ShardedRejectInfo {
    int32_t accepted = 0;
    int32_t reject_tok = -1;
    int32_t pad[2]{};
};
static_assert(sizeof(ShardedRejectInfo) == 16 && alignof(ShardedRejectInfo) == 16);
static_assert(std::is_trivially_copyable_v<ShardedRejectInfo>);
static_assert(!std::is_polymorphic_v<ShardedRejectInfo>);

void reduce_topk1_shard(const float* stage_vals, const int32_t* stage_ids, int rows, int n_blocks,
                        ValId* out_best, cudaStream_t stream);

void reduce_topk1_argmax(const float* stage_vals, const int32_t* stage_ids, int rows, int n_blocks,
                         int32_t* out_argmax, cudaStream_t stream);

void argmax_shard_with_val(const float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                           const uint32_t* pen_state, const int32_t* draft_tokens,
                           const float* pen_cfg_dev, ValId* out_best, cudaStream_t stream);

void reduce_sharded_argmax(const ValId* best0, const ValId* peer_bests, int num_ranks, int rows,
                           int32_t* out_argmax, cudaStream_t stream);

void sharded_mark_prompt_tokens(uint32_t* pen_state, int vocab_loc, int32_t row_offset,
                                const int32_t* tokens_dev, int count, cudaStream_t stream);

void sharded_add_generated_tokens(uint32_t* pen_state, int vocab_loc, int32_t row_offset,
                                  const int32_t* tokens_dev, int count, cudaStream_t stream);

void sharded_apply_penalties(float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                             const uint32_t* pen_state, const int32_t* draft_tokens,
                             const float* pen_cfg_dev, cudaStream_t stream);

void sharded_verify_stats(const float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                          const int32_t* drafts_dev, int n_drafts, float inv_t,
                          ShardedVerifyStats* out_stats, cudaStream_t stream);

void sharded_verify_decide(const ShardedVerifyStats* stats0, const ShardedVerifyStats* peer_stats,
                           int num_ranks, const int32_t* drafts_dev, const int32_t* count_dev,
                           int n_cap, int vocab, uint64_t seed, uint64_t u_counter,
                           ShardedRejectInfo* out_info, int32_t* out_accepted_dev,
                           cudaStream_t stream);

void sharded_gumbel_max(const float* logits_shard, int vocab_loc, int32_t row_offset,
                        const ShardedRejectInfo* reject_info_dev, int fixed_row, float inv_t,
                        uint64_t seed, uint64_t counter, ValId* out_best, cudaStream_t stream);

void sharded_verify_finalize_next(const ValId* best0, const ValId* peer_bests, int num_ranks,
                                  const ShardedRejectInfo* reject_info_dev, int32_t* out_next_dev,
                                  cudaStream_t stream);

inline constexpr int k_sharded_topk_max = 32;

void sharded_topk_from_logits(const float* logits_shard, int rows, int vocab_loc,
                              int32_t row_offset, int top_k, ValId* out_topk, cudaStream_t stream);

void sharded_topk_sample_step1(const ValId* local0, const ValId* peers, int num_ranks, int top_k,
                               float inv_t, float top_p, float log_min_p, uint64_t seed,
                               uint64_t counter, int32_t* out_token, cudaStream_t stream);

void sharded_topk_verify_decide(const ValId* local0, const ValId* peers, int num_ranks, int m,
                                int top_k, const int32_t* drafts_dev, const int32_t* count_dev,
                                int k_draft, int vocab, float inv_t, float top_p, float log_min_p,
                                uint64_t seed, uint64_t u_counter, uint64_t g_counter,
                                kernels::head::AcceptResult* out_accept, cudaStream_t stream);

void interleave_logit_shards(const float* shard0, const float* peer_shards, int num_ranks,
                             float* dst, int rows, int vocab_loc, cudaStream_t stream);

void pack_val_id(const float* vals, const int32_t* ids, ValId* out, int count, cudaStream_t stream,
                 int32_t id_offset = 0);

void fill_empty_val_id(ValId* out, int count, cudaStream_t stream);

void pack_topk_chunks(const float* vals0, const int32_t* ids0, const ValId* peer_chunks,
                      int num_ranks, float* out_vals, int32_t* out_ids, int rows, int top_k,
                      cudaStream_t stream);

enum class HcPrefillQuant : uint8_t {
    none = 0,
    fp8 = 1,
    int8 = 2,
};

struct HcReadPrefillArgs {
    __nv_bfloat16* hc_state = nullptr;
    const __nv_bfloat16* hc_state_ro = nullptr;
    int tokens = 0;
    int hidden = 0;
    int hc_count = 0;
    float eps = 1e-6f;
    const __nv_bfloat16* block_bf16 = nullptr;
    const __nv_bfloat16* moe_down_bf16 = nullptr;
    const float* moe_wts = nullptr;
    int moe_top_k = 0;
    const __nv_bfloat16* shared_out = nullptr;
    const __nv_bfloat16* shared_gate_logit = nullptr;
    const float* inject_in = nullptr;
    const float* cvec_dir = nullptr;
    const float* next_norm_w = nullptr;
    weights::Dense next_inject{};
    float* rs_out = nullptr;
    __nv_bfloat16* xn_bf16_out = nullptr;
    void* xq_out = nullptr;
    float* xs_out = nullptr;
    float* next_inject_out = nullptr;
    HcPrefillQuant quant_mode = HcPrefillQuant::none;
};
static_assert(std::is_trivially_copyable_v<HcReadPrefillArgs>);
static_assert(!std::is_polymorphic_v<HcReadPrefillArgs>);

bool supports_hc_read_prefill(int hidden, int hc_count) noexcept;

bool supports_hc_read_inject(const weights::Dense& w, int hc_count, int hidden) noexcept;

void hc_read_prefill(const HcReadPrefillArgs& args, cudaStream_t stream);

void hc_silu_div_quant(const __nv_bfloat16* raw_lo, int src_stride, void* lq_out, float* ls_out,
                       float* inject_out, int tokens, int lo_dim, int hc_count, bool merged_inject,
                       bool is_fp8, cudaStream_t stream);

bool supports_hc_up_pre_mix_prefill(const weights::Dense& w_up, int hidden, int hc_count,
                                    int hc_lowrank, const gpu::Facts& facts) noexcept;

void hc_up_pre_mix_prefill(const void* lo_q, const float* lo_s, const weights::Dense& w_up,
                           const __nv_bfloat16* hc_state, const float* rs, const float* norm_w,
                           __nv_bfloat16* mixed_out, int tokens, int hidden, int hc_count,
                           int hc_lowrank, cudaStream_t stream, uint16_t* taps = nullptr,
                           int num_taps = 0, int tap_slot = -1, bool w_sign_mag = true);

struct SoloStepArgs {
    int64_t verify_pos[2]{};
    int64_t commit_pos0 = 0;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float softcap = 0.0f;
    int32_t ple_prev[k_max_ple_ngram]{};
    int32_t ple_prev_count = 0;
    int32_t pad = 0;
};
static_assert(std::is_trivially_copyable_v<SoloStepArgs>);
static_assert(!std::is_polymorphic_v<SoloStepArgs>);

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream);

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const Qwen4BatchLaneDesc* lanes_dev,
                             int b_bucket, int m_stride, int cols, cudaStream_t stream);

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream);

void ple_dilated_conv1d_tree(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                             const float* conv_w, const float* state_in, __nv_bfloat16* hc_state,
                             __nv_bfloat16* conv_in_stash, const int8_t* tree_parents_dev,
                             int tokens, int channels, int conv_k, int dilation,
                             cudaStream_t stream);

void ple_dilated_conv1d_commit_tree(const __nv_bfloat16* conv_in_stash, float* state, int channels,
                                    const int32_t* path_nodes_dev, int path_len,
                                    const int32_t* path_len_dev, cudaStream_t stream,
                                    int max_nodes = k_qwen4_max_tree_nodes);

void ple_dilated_conv1d_tree_batched(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                     const float* conv_w, float* const* slot_states_dev,
                                     __nv_bfloat16* hc_state, __nv_bfloat16* conv_in_stash,
                                     const Qwen4BatchLaneDesc* lanes_dev,
                                     const int8_t* lane_tree_parents_dev, int tree_stride_elems,
                                     int b_bucket, int m_stride, int channels, int conv_k,
                                     int dilation, cudaStream_t stream,
                                     std::size_t state_offset_elems = 0);

void ple_dilated_conv1d_commit_tree_batched(
    const __nv_bfloat16* conv_in_stash, float* const* slot_states_dev,
    const Qwen4BatchLaneDesc* lanes_dev, const int32_t* lane_path_nodes_dev, int path_stride_elems,
    const int32_t* lane_path_len_dev, int b_bucket, int m_stride, int channels,
    cudaStream_t stream, std::size_t state_offset_elems = 0);

void gather_tree_taps_bf16(const uint16_t* src_taps, uint16_t* dst_taps,
                           const int32_t* path_nodes_dev, int max_path_len,
                           const int32_t* path_len_dev, int row_elems, cudaStream_t stream);

void gather_tree_taps_batched_bf16(const uint16_t* src_taps, uint16_t* dst_taps,
                                   const Qwen4BatchLaneDesc* lanes_dev,
                                   const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                   const int32_t* lane_path_len_dev, int b_bucket, int m_stride,
                                   int max_path_len, int row_elems, cudaStream_t stream);

void commit_snap_states_tree(const SnapCopyDesc* descs_dev, int count,
                             const int32_t* path_nodes_dev, const int32_t* path_len_dev,
                             int max_nodes, cudaStream_t stream);

void commit_snap_states_tree_batched(const SnapCopyDesc* slot_descs_dev, int descs_per_slot,
                                     const Qwen4BatchLaneDesc* lanes_dev,
                                     const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                     const int32_t* lane_path_len_dev, int b_bucket, int max_nodes,
                                     cudaStream_t stream);

void prepare_next_solo_step_desc(int64_t* dev_pos, int32_t* dev_ple_prev, int ple_prev_count,
                                 int32_t* dev_tokens, const int32_t* verify_tokens_dev,
                                 const int32_t* path_nodes_dev, const int32_t* path_len_dev,
                                 const int32_t* bonus_token_dev, int max_nodes,
                                 cudaStream_t stream);

void prepare_next_batch_lanes_desc(Qwen4BatchLaneDesc* lanes_dev, int32_t* ple_prev_dev,
                                   int prev_stride_elems, int ple_prev_count, int32_t* tokens_dev,
                                   const int32_t* verify_tokens_dev,
                                   const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                   const int32_t* lane_path_len_dev,
                                   const int32_t* bonus_tokens_dev, int b_bucket, int m_stride,
                                   int max_nodes, cudaStream_t stream,
                                   bool index_prev_by_phys_slot = false);

void patch_batch_tree_tokens(int32_t* batch_tokens_dev, int8_t* batch_tree_parents_dev,
                             int32_t* batch_tree_depths_dev, int tree_stride_elems,
                             Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                             const int32_t* src_tokens_dev, const int8_t* src_parents_dev,
                             const int32_t* src_depths_dev, const int32_t* src_counts_dev,
                             int src_stride_elems, cudaStream_t stream);

}
