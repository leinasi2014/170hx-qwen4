#pragma once

#include "core/cuda/allreduce.h"
#include "core/cuda/arena.h"
#include "core/cuda/heap.h"
#include "core/cuda/l2_window.h"
#include "core/cuda/memory.h"
#include "core/cuda/peer.h"
#include "core/cuda/stream.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "models/common/dflash2.h"
#include "models/common/graph.h"
#include "models/common/head_policy.h"
#include "models/common/model.h"
#include "models/common/pruned_head.h"
#include "models/common/spec_policy.h"
#include "models/common/suffix.h"
#include "models/qwen4/arch.h"
#include "models/qwen4/ple.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/vision.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

namespace seppia::models::qwen4 {

struct HcWeights {
    const float* norm = nullptr;
    weights::Dense down{};
    weights::Dense up{};
    weights::Dense inject{};
    weights::Dense down_inject{};

    bool has_merged_down_inject() const noexcept { return down_inject.data != nullptr; }
    bool has_inject() const noexcept { return down_inject.data != nullptr || inject.data != nullptr; }
};

struct GdnWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense qkv_z{};
    weights::Dense b{};
    weights::Dense a{};
    weights::Dense ba{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    weights::Dense out{};
    bool a_is_neg_exp = false;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

struct QsaWeights {
    weights::Dense q{};
    weights::Dense k{};
    weights::Dense v{};
    weights::Dense qkv{};
    weights::Dense o{};
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    weights::Dense idx_q{};
    weights::Dense idx_k{};
    weights::Dense idx_qk{};
    const float* idx_q_norm = nullptr;
    const float* idx_k_norm = nullptr;
};

struct PleWeights {
    weights::Dense key{};
    weights::Dense value{};
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const float* conv_w = nullptr;

    bool valid() const noexcept { return key.data != nullptr && value.data != nullptr; }
};

struct MoeWeights {
    const __nv_bfloat16* router_w = nullptr;
    weights::Expert experts{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
};

struct LayerWeights {
    int idx = 0;
    bool full_attn = false;
    bool has_ple = false;
    HcWeights hc_attn{};
    HcWeights hc_mlp{};
    GdnWeights gdn{};
    QsaWeights qsa{};
    PleWeights ple{};
    MoeWeights moe{};
};

inline constexpr int k_max_stages = 4;

struct StageSpec {
    int device = 0;
    int layer_begin = 0;
    int layer_end = 0;
    int rank = 0;
    int tp_size = 1;
    bool front = false;
    bool head = false;
};

struct StageWeights {
    cuda::Heap heap;
    weights::Dense embed{};
    HcWeights hc_head{};
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;
};

inline bool can_shard_head(const ModelConfig& model, int tp_size) noexcept {
    if ((tp_size != 2 && tp_size != 4) || model.vocab_size <= 0 ||
        (model.vocab_size % tp_size) != 0) {
        return false;
    }
    return ((model.vocab_size / tp_size) % 4) == 0;
}

struct Weights {
    std::vector<StageWeights> stages;
    cuda::MappedHost embed_mapped;
    cuda::PinnedHost embed_pinned;
    weights::Dense embed{};
    weights::Dense head_embed{};
    bool embed_on_host = false;

    HcWeights hc_head{};
    weights::Dense lm_head{};

    PleHostTable ple_table;
    kernels_q4::PleDeviceParams ple_dev_params{};
    const void* ple_uva_dev_ptr = nullptr;
    bool has_ple_table = false;
    bool has_mtp_tensors = false;

    weights::Policy resolved_policy{};
    uint64_t hash = 0;
};

struct CheckpointMeta {
    int64_t rope_pos_delta = 0;
    int32_t pos = 0;
    int32_t tail_len = 0;
    int32_t tail_tokens[k_max_ple_ngram]{};
};
static_assert(std::is_trivially_copyable_v<CheckpointMeta>);

inline constexpr int k_input_stage_slots = 16;

struct alignas(64) InputStageSlot {
    int32_t tokens[k_max_decode_m]{};
    int64_t pos[2]{};
    int32_t ple_prev[k_max_ple_ngram]{};
};
static_assert(std::is_trivially_copyable_v<InputStageSlot>);
static_assert(sizeof(InputStageSlot) == 64);

struct alignas(64) BatchInputStageSlot {
    kernels::attn::AttnLaneControl attn_lanes[kernels_q4::k_max_batch]{};
    kernels::gdn::BatchLaneControl gdn_lanes[kernels_q4::k_max_batch]{};
    kernels_q4::Qwen4BatchLaneDesc q4_lanes[kernels_q4::k_max_batch]{};
    kernels_q4::PenaltyParams pen_params[kernels_q4::k_max_batch]{};
    int32_t tokens[kernels_q4::k_hc_int8_max_m]{};
    int32_t ple_prev[kernels_q4::k_max_batch * k_max_ple_ngram]{};
};
static_assert(std::is_trivially_copyable_v<BatchInputStageSlot>);

struct alignas(64) BatchCommitStageSlot {
    kernels::gdn::BatchLaneControl gdn_lanes[kernels_q4::k_max_batch]{};
    kernels_q4::Qwen4BatchLaneDesc q4_lanes[kernels_q4::k_max_batch]{};
    int32_t tokens[kernels_q4::k_hc_int8_max_m]{};
};
static_assert(std::is_trivially_copyable_v<BatchCommitStageSlot>);

inline constexpr int k_max_prefill_chunk = 4096;
inline constexpr int k_wide_verify_max_m = draft::k_suffix_wide_max_tokens + 1;
inline constexpr int k_ple_uva_prefill_direct_max = 256;
inline constexpr int k_max_solo_tree_nodes = kernels_q4::k_qwen4_max_tree_nodes;
inline constexpr int k_hc_prefill_min_tokens = 64;

inline dflash2::TreeSpec trim_tree_prefix(const dflash2::TreeSpec& src, int target_count) noexcept {
    dflash2::TreeSpec out{};
    for (int i = 0; i < dflash2::k_max_tree_nodes; ++i) {
        out.parent[i] = -1;
        out.depth[i] = 0;
        out.attn_mask[i] = 0ULL;
        out.tokens[i] = 0;
    }
    const int src_n = std::clamp(src.count, 1, dflash2::k_max_tree_nodes);
    const int n = std::clamp(target_count, 1, src_n);
    if (n == src_n) {
        out.count = n;
        int max_d = 0;
        const uint64_t keep_mask = dflash2::prefix_bitmask_u64(n);
        for (int i = 0; i < n; ++i) {
            out.parent[i] = src.parent[i];
            out.depth[i] = src.depth[i];
            out.attn_mask[i] = src.attn_mask[i] & keep_mask;
            out.tokens[i] = src.tokens[i];
            max_d = std::max(max_d, static_cast<int>(out.depth[i]));
        }
        out.max_depth = max_d;
        return out;
    }
    std::array<int8_t, dflash2::k_max_tree_nodes> old_to_new{};
    old_to_new.fill(-1);
    std::array<int8_t, dflash2::k_max_tree_nodes> stk{};
    int top = 0;
    int out_n = 0;
    stk[static_cast<std::size_t>(top++)] = 0;
    while (top > 0 && out_n < n) {
        const int u = static_cast<int>(stk[static_cast<std::size_t>(--top)]);
        const int ni = out_n++;
        old_to_new[static_cast<std::size_t>(u)] = static_cast<int8_t>(ni);
        out.tokens[ni] = src.tokens[u];
        if (ni == 0) {
            out.parent[0] = -1;
            out.depth[0] = 0;
            out.attn_mask[0] = 1ULL;
        } else {
            const int op = static_cast<int>(src.parent[u]);
            const int np =
                (op >= 0 && op < src_n) ? static_cast<int>(old_to_new[static_cast<std::size_t>(op)]) : 0;
            out.parent[ni] = static_cast<int8_t>(np);
            out.depth[ni] = static_cast<int8_t>(static_cast<int>(out.depth[np]) + 1);
            out.attn_mask[ni] = out.attn_mask[np] | (uint64_t{1} << ni);
        }
        for (int c = u + 1; c < src_n; ++c) {
            if (static_cast<int>(src.parent[c]) == u && top < dflash2::k_max_tree_nodes) {
                stk[static_cast<std::size_t>(top++)] = static_cast<int8_t>(c);
            }
        }
    }
    out.count = out_n;
    int max_d = 0;
    for (int i = 0; i < out_n; ++i) {
        max_d = std::max(max_d, static_cast<int>(out.depth[i]));
    }
    out.max_depth = max_d;
    return out;
}

inline bool is_linear_tree_spec(const dflash2::TreeSpec& ts) noexcept {
    if (ts.count <= 0 || ts.count > dflash2::k_max_tree_nodes || ts.parent[0] != -1) return false;
    for (int i = 1; i < ts.count; ++i) {
        if (static_cast<int>(ts.parent[i]) != i - 1) return false;
    }
    return true;
}

inline dflash2::TreeConfig resolve_solo_tree_config(dflash2::DFlash2& df) noexcept {
    const dflash2::TreeConfig cur = df.tree_config();
    dflash2::TreeConfig cfg = cur;
    cfg.enabled = true;
    const int max_tree_n = std::min({8, df.config().block_size, df.max_tokens() + 1});
    if (cfg.target_nodes <= 0 || cfg.target_nodes > max_tree_n) cfg.target_nodes = max_tree_n;
    if (max_tree_n < 4) {
        cfg.max_width = 1;
        cfg.evict_nodes = 0;
    } else {
        if (cfg.evict_nodes <= 0 && cfg.target_nodes >= 8) cfg.evict_nodes = 5;
        if (cfg.evict_nodes >= cfg.target_nodes) cfg.evict_nodes = 0;
    }
    if (cfg.enabled != cur.enabled || cfg.target_nodes != cur.target_nodes ||
        cfg.evict_nodes != cur.evict_nodes || cfg.max_width != cur.max_width) {
        df.configure_tree(cfg);
    }
    return cfg;
}

struct alignas(64) SoloTreeStageSlot {
    kernels_q4::SoloStepArgs args{};
    int32_t tokens[k_max_solo_tree_nodes]{};
    int8_t parents_i8[k_max_solo_tree_nodes]{};
    int32_t parents_i32[k_max_solo_tree_nodes]{};
    int32_t depths_i32[k_max_solo_tree_nodes]{};
    uint64_t attn_masks[k_max_solo_tree_nodes]{};
    int32_t prev_path_nodes[k_max_solo_tree_nodes]{};
    int32_t prev_path_len = 0;
    int32_t num_nodes = 0;
    uint64_t rng_counter = 0;
    uint64_t draft_seed = 0;
};
static_assert(std::is_trivially_copyable_v<SoloTreeStageSlot>);

struct alignas(64) BatchTreeStageSlot {
    int8_t parents_i8[kernels_q4::k_hc_int8_max_m]{};
    int32_t parents_i32[kernels_q4::k_hc_int8_max_m]{};
    int32_t depths_i32[kernels_q4::k_hc_int8_max_m]{};
    uint64_t attn_masks[kernels_q4::k_hc_int8_max_m]{};
    int32_t num_nodes[kernels_q4::k_max_batch]{};
    int32_t active[kernels_q4::k_max_batch]{};
};
static_assert(std::is_trivially_copyable_v<BatchTreeStageSlot>);

struct alignas(64) BatchTreeCommitSlot {
    kernels::attn::AttnLaneControl attn_lanes[kernels_q4::k_max_batch]{};
    kernels::gdn::BatchLaneControl gdn_lanes[kernels_q4::k_max_batch]{};
    kernels_q4::Qwen4BatchLaneDesc q4_lanes[kernels_q4::k_max_batch]{};
    int32_t path_nodes[kernels_q4::k_hc_int8_max_m]{};
    int32_t path_lens[kernels_q4::k_max_batch]{};
};
static_assert(std::is_trivially_copyable_v<BatchTreeCommitSlot>);

struct PendingSoloGdnFold {
    bool active = false;
    int slot = 0;
    uint8_t stash_bank = 0;
    uint8_t conv_bank = 0;
    int max_nodes = 0;
    int path_len = 0;
    std::array<int32_t, k_max_solo_tree_nodes> path_nodes{};
};

struct HcPrefillCache {
    float* rs = nullptr;
    __nv_bfloat16* xn_bf16 = nullptr;
    void* xq = nullptr;
    float* xs = nullptr;
    std::array<float*, 2> inject_buf{};
    int inject_idx = 0;
    int tokens = 0;
    int m_pad = 0;
    kernels_q4::HcPrefillQuant quant_mode = kernels_q4::HcPrefillQuant::none;
    kernels_q4::HcPrefillQuant ready_quant = kernels_q4::HcPrefillQuant::none;
    bool active = false;
    bool has_valid_read = false;
    bool has_xn_bf16 = false;
    bool has_inject = false;

    float* cur_inject() const noexcept { return inject_buf[static_cast<std::size_t>(inject_idx)]; }
    float* next_inject() const noexcept {
        return inject_buf[static_cast<std::size_t>(inject_idx ^ 1)];
    }
    void advance_inject() noexcept { inject_idx ^= 1; }
    void invalidate() noexcept {
        has_valid_read = false;
        has_xn_bf16 = false;
        has_inject = false;
        ready_quant = kernels_q4::HcPrefillQuant::none;
    }
};

struct TreeRunCtx {
    bool active = false;
    bool batched = false;
    int slot = 0;
    int tree_stride = 0;
    uint8_t gdn_stash_bank = 0;
    uint8_t gdn_conv_in_bank = 0;
    uint8_t gdn_conv_out_bank = 0;
    bool use_deferred_fold = false;
    bool gdn_linear_fast = false;
    int prev_max_nodes = 0;
    const int32_t* prev_path_nodes_dev = nullptr;
    const int32_t* prev_path_len_dev = nullptr;
    const int32_t* tokens_dev = nullptr;
    const int8_t* parents_i8_dev = nullptr;
    const int32_t* parents_i32_dev = nullptr;
    const int32_t* depths_i32_dev = nullptr;
    const uint64_t* attn_masks_dev = nullptr;
};

enum class HeadMode : uint8_t {
    full_logits = 0,
    sharded_logits = 1,
    sharded_argmax = 2,
    fused_argmax = 3,
    pruned_argmax = 4,
    pruned_topk = 5,
};

struct GraphKey {
    int m = 1;
    int part = 0;
    int qsa_block_bucket = 0;
    uint8_t b_bucket = 1;
    HeadMode head_mode = HeadMode::full_logits;
    uint8_t top_k = 0;
    bool snapshots = false;
    bool sparse_qsa = false;
    bool with_penalty = false;
    bool tree_mode = false;
    bool operator==(const GraphKey&) const noexcept = default;
};

struct SoloMegaGraphKey {
    const void* drafter_ptr = nullptr;
    const void* drafter_spec_dev = nullptr;
    int m = 1;
    int qsa_block_bucket = 0;
    int slot = 0;
    int drafter_tier = 0;
    int tree_target_nodes = 0;
    int tree_evict_nodes = 0;
    int prev_max_nodes = 0;
    HeadMode head_mode = HeadMode::full_logits;
    uint8_t top_k = 0;
    uint8_t gdn_fold_mode = 0;
    bool gdn_linear_fast = false;
    bool sparse_qsa = false;
    bool stochastic = false;
    bool has_taps = false;
    bool fuse_draft = false;
    uint32_t temp_bits = 0;
    uint32_t top_p_bits = 0;
    uint32_t min_p_bits = 0;
    uint32_t softcap_bits = 0;
    uint32_t draft_temp_bits = 0;
    uint32_t tree_temp_bits = 0;
    uint32_t tree_depth_decay_bits = 0;
    int tree_max_width = 0;
    bool operator==(const SoloMegaGraphKey&) const noexcept = default;
};

struct QsaTreeCommitKey {
    int slot = 0;
    int keep_len = 0;
    bool operator==(const QsaTreeCommitKey&) const noexcept = default;
};

struct ShardedUnembedKey {
    const void* pred_hidden = nullptr;
    int32_t* cand_ids = nullptr;
    float* unary_logits = nullptr;
    Stream stream0 = nullptr;
    int rows = 0;
    int valid_vocab = 0;
    int top_k = 0;
    uint32_t mult_bits = 0;
    uint32_t cap_bits = 0;
    bool operator==(const ShardedUnembedKey&) const noexcept = default;
};

struct ShardedUnembedState {
    std::array<cuda::DeviceBuffer, k_max_stages> buf;
    std::array<__nv_bfloat16*, k_max_stages> recv_hidden{};
    std::array<float*, k_max_stages> stage_vals{};
    std::array<int32_t*, k_max_stages> stage_ids{};
    std::array<float*, k_max_stages> local_vals{};
    std::array<int32_t*, k_max_stages> local_ids{};
    std::array<kernels_q4::ValId*, k_max_stages> send_buf{};
    kernels_q4::ValId* peer_buf0 = nullptr;
    float* merge_vals0 = nullptr;
    int32_t* merge_ids0 = nullptr;
    std::array<float*, k_max_stages> fallback_logits{};
    int max_rows = 0;
    int max_top_k = 0;
    int max_blocks = 0;
    int vocab_loc = 0;
    std::array<std::unique_ptr<model::GraphCache<ShardedUnembedKey, std::monostate, 16>>,
               k_max_stages>
        graphs;
};

inline constexpr std::size_t gdn_ver_ba_a_offset(int v_heads,
                                                 int max_rows = k_max_decode_m) noexcept {
    return (static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(v_heads) + 7u) &
           ~std::size_t{7u};
}

inline constexpr int sealed_blocks_at(int pos) noexcept {
    return std::max(kv::k_seal_sink_tokens, pos - kv::k_seal_distance_tokens) /
           kv::k_seal_block_tokens;
}

struct StageSlotState {
    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};

    float* qsa_k_tail[kv::k_max_full_visits]{};
    float* qsa_k_tail_snap[kv::k_max_full_visits]{};
    uint8_t* qsa_k_pool[kv::k_max_full_visits]{};

    std::vector<float*> gdn_conv;
    std::vector<float*> gdn_rec;
    std::vector<float*> gdn_conv_snap;
    std::byte* gdn_base = nullptr;
    std::size_t gdn_bytes = 0;

    float* ple_conv = nullptr;
    float* ple_conv_snap = nullptr;
    std::size_t ple_bytes = 0;

    void* ckpt_base = nullptr;
    void* ckpt_gdn = nullptr;
    void* ckpt_ple = nullptr;
    void* ckpt_qsa_tail = nullptr;
    std::vector<void*> ckpt_k_sink;
    std::vector<void*> ckpt_v_sink;
    std::vector<void*> ckpt_k_win;
    std::vector<void*> ckpt_v_win;
};

struct StageState {
    int stage_idx = 0;
    StageSpec spec{};
    bool front = false;
    bool head = false;
    std::vector<int> full_layers;
    std::vector<int> gdn_layers;

    cuda::OwnedStream stream;
    cuda::OwnedStream aux_stream;
    mutable cuda::Event aux_fork_event;
    mutable cuda::Event aux_join_event;
    std::unique_ptr<model::GraphCache<GraphKey, std::monostate, 320>> graphs;
    std::unique_ptr<model::GraphCache<SoloMegaGraphKey, std::monostate, 128>> solo_mega_graphs;
    std::unique_ptr<model::GraphCache<QsaTreeCommitKey, std::monostate, 64>> solo_qsa_commit_graphs;

    cuda::Arena kv_arena;
    cuda::Arena qsa_arena;
    cuda::Arena gdn_arena;
    cuda::Arena snap_arena;
    cuda::Arena ple_state_arena;
    cuda::Arena slot_tables_arena;

    std::vector<StageSlotState> slots;

    void* kv_k[kv::k_max_full_visits]{};
    void* kv_v[kv::k_max_full_visits]{};
    void* kv_aux[kv::k_max_full_visits]{};
    void* kv_k_sink[kv::k_max_full_visits]{};
    void* kv_v_sink[kv::k_max_full_visits]{};
    void* kv_k_win[kv::k_max_full_visits]{};
    void* kv_v_win[kv::k_max_full_visits]{};

    float* qsa_k_tail[kv::k_max_full_visits]{};
    float* qsa_k_tail_snap[kv::k_max_full_visits]{};
    uint8_t* qsa_k_pool[kv::k_max_full_visits]{};

    std::vector<float*> gdn_conv;
    std::vector<float*> gdn_rec;
    std::vector<float*> gdn_conv_snap;
    std::vector<__nv_bfloat16*> gdn_ver_conv_out;
    std::vector<__nv_bfloat16*> gdn_ver_ba;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_ver_conv_out_bank;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_ver_conv_in_bank;
    std::array<std::vector<__nv_bfloat16*>, 2> gdn_ver_ba_bank;
    std::array<int, 2> gdn_ver_ba_max_rows{};
    std::vector<float*> solo_gdn_conv_alt;
    std::vector<float**> d_slot_gdn_rec_ptrs;
    std::vector<float**> d_slot_gdn_conv_ptrs;
    kernels::gdn::ReplayCommitParams gdn_replay_params{};
    kernels::gdn::BatchReplayCommitParams gdn_batch_replay_params{};
    std::array<kernels::gdn::TreeReplayCommitParams, 2> gdn_tree_replay_params{};
    kernels::gdn::BatchTreeReplayCommitParams gdn_batch_tree_replay_params{};
    __nv_bfloat16* ple_conv_in_stash = nullptr;
    __nv_bfloat16* tree_k_idx_stash[kv::k_max_full_visits]{};
    __nv_bfloat16* tree_k_idx_gathered = nullptr;
    uint16_t* dev_batch_taps_gathered = nullptr;
    kernels_q4::SnapCopyDesc* d_snap_copy_descs = nullptr;
    kernels_q4::SnapCopyDesc* d_batch_snap_descs = nullptr;
    int snap_copy_count = 0;

    kernels::attn::AttnSlotPointers* d_attn_slots[kv::k_max_full_visits]{};
    std::vector<kernels::gdn::BatchSlotPointers*> d_gdn_slots;
    const kernels::gdn::BatchSlotPointers* const* d_gdn_slots_table = nullptr;
    std::vector<float**> d_gdn_conv_states;
    std::vector<float**> d_gdn_conv_snaps;
    float** d_ple_conv_states = nullptr;
    float** d_ple_conv_snaps = nullptr;

    float* ple_conv = nullptr;
    float* ple_conv_snap = nullptr;
    cuda::OwnedStream ple_copy_stream;
    cuda::Event ple_ready_event;
    cuda::Event ple_consumed_event;
    std::array<cuda::Event, 2> ple_host_done;
    std::array<bool, 2> ple_host_in_flight = {false, false};
    bool ple_dev_in_use = false;
    cuda::DeviceBuffer ple_dev_raw;

    std::array<cuda::Event, 2> prefill_ple_ready_event;
    std::array<cuda::Event, 2> prefill_ple_consumed_event;
    std::array<cuda::Event, 2> prefill_ple_host_done;
    std::array<bool, 2> prefill_ple_host_in_flight = {false, false};
    std::array<bool, 2> prefill_ple_dev_in_use = {false, false};
    std::array<cuda::DeviceBuffer, 2> prefill_ple_dev_raw;

    cuda::Arena checkpoint_arena;
    void* ckpt_gdn = nullptr;
    void* ckpt_ple = nullptr;
    void* ckpt_qsa_tail = nullptr;
    std::size_t kv_sink_bytes = 0;
    std::size_t kv_win_bytes = 0;
    std::vector<void*> ckpt_k_sink;
    std::vector<void*> ckpt_v_sink;
    std::vector<void*> ckpt_k_win;
    std::vector<void*> ckpt_v_win;
    std::size_t ckpt_bytes = 0;

    cuda::Arena fixed_io_arena;
    std::array<cuda::Event, k_input_stage_slots> input_h2d_done;
    std::array<bool, k_input_stage_slots> input_h2d_in_flight{};
    std::array<cuda::Event, k_input_stage_slots> batch_input_h2d_done;
    std::array<bool, k_input_stage_slots> batch_input_h2d_in_flight{};
    std::array<cuda::Event, k_input_stage_slots> batch_commit_h2d_done;
    std::array<bool, k_input_stage_slots> batch_commit_h2d_in_flight{};
    std::array<cuda::Event, k_input_stage_slots> solo_tree_h2d_done;
    std::array<bool, k_input_stage_slots> solo_tree_h2d_in_flight{};
    std::array<cuda::Event, k_input_stage_slots> batch_tree_h2d_done;
    std::array<bool, k_input_stage_slots> batch_tree_h2d_in_flight{};
    std::array<cuda::Event, k_input_stage_slots> batch_tree_commit_h2d_done;
    std::array<bool, k_input_stage_slots> batch_tree_commit_h2d_in_flight{};
    cuda::Event solo_flush_h2d_done;
    bool solo_flush_h2d_in_flight = false;
    cuda::Event penalty_h2d_done;
    bool penalty_h2d_in_flight = false;
    BatchInputStageSlot* dev_batch_input = nullptr;
    BatchCommitStageSlot* dev_batch_commit = nullptr;
    SoloTreeStageSlot* dev_solo_tree = nullptr;
    BatchTreeStageSlot* dev_batch_tree = nullptr;
    BatchTreeCommitSlot* dev_batch_tree_commit = nullptr;
    kernels::head::TreeVerifyResult* dev_tree_verify = nullptr;
    int32_t* dev_flush_path_nodes = nullptr;
    int32_t* dev_tokens = nullptr;
    int64_t* dev_pos = nullptr;
    int32_t* dev_ple_prev = nullptr;
    int32_t* gdn_head_counters = nullptr;
    std::size_t gdn_head_counter_bytes = 0;
    __nv_bfloat16* dev_embed_stage = nullptr;
    __nv_bfloat16* dev_hc_mid = nullptr;
    void* moe_scratch = nullptr;
    std::size_t moe_scratch_bytes = 0;
    uint32_t* moe_counters = nullptr;
    std::size_t moe_counter_bytes = 0;
    void* router_scratch = nullptr;
    std::size_t router_scratch_bytes = 0;
    uint32_t* router_counters = nullptr;
    std::size_t router_counter_bytes = 0;
    float* hc_split_partial = nullptr;
    uint32_t* hc_split_done = nullptr;
    std::size_t hc_split_done_bytes = 0;
    void* qsa_union_scratch = nullptr;
    std::size_t qsa_union_scratch_bytes = 0;

    float* dev_logits_shard = nullptr;
    kernels_q4::ValId* dev_head_best = nullptr;
    kernels_q4::ValId* dev_peer_best = nullptr;
    kernels_q4::ValId* dev_topk_local = nullptr;
    kernels_q4::ValId* dev_topk_peers = nullptr;
    kernels_q4::ShardedVerifyStats* dev_verify_stats = nullptr;
    kernels_q4::ShardedVerifyStats* dev_peer_verify_stats = nullptr;
    kernels_q4::ShardedRejectInfo* dev_reject_info = nullptr;
    uint32_t* dev_penalty_state = nullptr;
    int32_t* dev_penalty_tokens = nullptr;
    float* dev_pen_cfg = nullptr;

    cuda::Arena decode_scratch;
    cuda::Arena prefill_scratch;

    cuda::L2PersistPartition l2_persist_partition;

    int num_full() const noexcept { return static_cast<int>(full_layers.size()); }
    int num_gdn() const noexcept { return static_cast<int>(gdn_layers.size()); }
    bool owns(int layer) const noexcept { return layer >= spec.layer_begin && layer < spec.layer_end; }
};

struct DecodeSegment {
    int stage = 0;
    int begin = 0;
    int end = 0;
    bool first = false;
    bool last = false;
};

struct EncodedPromptImage {
    int begin = 0;
    int end = 0;
    cuda::DeviceBuffer emb;
};

struct SlotPrefillState {
    bool active = false;
    std::vector<int32_t> tokens;
    std::vector<int32_t> sanitized_tokens;
    std::vector<int32_t> mrope_thw;
    std::vector<EncodedPromptImage> encoded_imgs;
    bool has_images = false;
    int start_pos = 0;
    int cursor = 0;
    bool record_taps = false;
    draft::Drafter* drafter = nullptr;

    void clear() noexcept {
        active = false;
        tokens.clear();
        sanitized_tokens.clear();
        mrope_thw.clear();
        encoded_imgs.clear();
        has_images = false;
        start_pos = 0;
        cursor = 0;
        record_taps = false;
        drafter = nullptr;
    }
};

struct SlotDecodeState {
    bool active = false;
    bool finished = true;
    int max_new_tokens = 0;
    int generated = 0;
    bool greedy = true;
    kernels::head::SamplingParams samp{};
    kernels::head::PenaltyParams pen{};
    kernels::head::SamplerRng rng{};
    std::vector<int32_t> stop_ids;
    draft::Drafter* drafter = nullptr;
    bool use_spec = false;
    bool drafter_synced = true;
    bool has_pending_proposal = false;
    draft::Proposal pending_prop{};
    int32_t pending_anchor = 0;
    int pending_draft_count = 0;
    std::array<int32_t, k_max_decode_m> pending_tokens{};
    bool has_pending_tree = false;
    bool has_pending_tree_evict = false;
    bool has_pending_tree_meta = false;
    bool pending_tree_on_device = false;
    dflash2::TreeSpec pending_tree_spec{};
    dflash2::TreeSpec pending_tree_evict{};
    dflash2::TreeDraftMeta pending_tree_meta{};
    uint64_t mega_draft_seed = 0;

    void clear() noexcept {
        active = false;
        finished = true;
        max_new_tokens = 0;
        generated = 0;
        greedy = true;
        samp = {};
        pen = {};
        rng = {};
        stop_ids.clear();
        drafter = nullptr;
        use_spec = false;
        drafter_synced = true;
        has_pending_proposal = false;
        pending_prop = {};
        pending_anchor = 0;
        pending_draft_count = 0;
        pending_tokens.fill(0);
        has_pending_tree = false;
        has_pending_tree_evict = false;
        has_pending_tree_meta = false;
        pending_tree_on_device = false;
        pending_tree_spec = {};
        pending_tree_evict = {};
        pending_tree_meta = {};
        mega_draft_seed = 0;
    }
};

struct SlotState {
    float* ckpt_logits = nullptr;
    CheckpointMeta* ckpt_meta = nullptr;
    float* first_logits_dev = nullptr;
    uint32_t* dev_penalty_state = nullptr;
    std::vector<int32_t> token_history;
    std::vector<int32_t> ckpt_token_history;
    std::array<int32_t, 2> prev_tokens{0, 0};
    int prev_tokens_len = 0;
    std::array<int32_t, 2> ckpt_prev_tokens{0, 0};
    int ckpt_prev_tokens_len = 0;
    int cur_pos = 0;
    int sealed_blocks = kv::k_seal_sink_tokens / kv::k_seal_block_tokens;
    int ckpt_pos = 0;
    int64_t rope_pos_delta = 0;
    int64_t ckpt_rope_pos_delta = 0;
    bool ckpt_meta_dirty = false;
    bool has_first_logits = false;
    draft::ConsensusSuffix suffix{draft::k_slot_suffix_hist_tokens};
    draft::SuffixAimd suffix_aimd{};
    draft::DraftPolicy draft_policy{};
    SlotPrefillState prefill;
    SlotDecodeState decode;
};

struct State {
    kv::Format kv_fmt = kv::Format::fp8;
    int max_ctx = 0;
    int max_qsa_blocks = 0;
    int num_full = 0;
    int num_gdn = 0;
    int head_stage_idx = 0;
    bool has_ple = false;
    int num_slots = 1;
    int dummy_slot = 1;
    int max_decode_rows = k_max_decode_m;
    int prefill_chunk_cap = 2048;
    int pruned_head_max_rows = 0;
    model::PrunedHead pruned_head;

    std::vector<StageState> stages;
    std::vector<SlotState> slots;

    float* ckpt_logits = nullptr;
    CheckpointMeta* ckpt_meta = nullptr;

    __nv_bfloat16* dev_hc_mid = nullptr;
    float* dev_logits = nullptr;
    float* dev_logits_peer = nullptr;
    float* prefill_dev_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    int32_t* dev_topk_ids = nullptr;
    float* dev_topk_vals = nullptr;
    kernels::head::AcceptResult* dev_accept = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    float* verify_probs = nullptr;
    float* verify_resid = nullptr;
    int32_t* dev_prop_tokens = nullptr;
    uint16_t* dev_taps = nullptr;
    uint32_t* dev_penalty_state = nullptr;
    int32_t* dev_penalty_tokens = nullptr;
    static constexpr int k_penalty_chunk = 1024;

    std::array<cuda::PinnedHost, 2> ple_host_ring;
    int ple_ring_slot = 0;
    int ple_max_stage_tokens = 0;
    std::size_t ple_row_bytes = 0;
    std::vector<int32_t> ple_row_ids;

    std::array<cuda::PinnedHost, 2> prefill_ple_ring;
    int prefill_ple_max_stage_tokens = 0;
    PlePrefetchWorker ple_prefetch;

    cuda::PinnedHost io_pinned;
    InputStageSlot* host_input_ring_pinned = nullptr;
    int input_ring_slot = 0;
    BatchInputStageSlot* host_batch_input_ring_pinned = nullptr;
    int batch_input_ring_slot = 0;
    BatchCommitStageSlot* host_batch_commit_ring_pinned = nullptr;
    int batch_commit_ring_slot = 0;
    SoloTreeStageSlot* host_solo_tree_ring_pinned = nullptr;
    int solo_tree_ring_slot = 0;
    BatchTreeStageSlot* host_batch_tree_ring_pinned = nullptr;
    int batch_tree_ring_slot = 0;
    BatchTreeCommitSlot* host_batch_tree_commit_ring_pinned = nullptr;
    int batch_tree_commit_ring_slot = 0;
    kernels::head::TreeVerifyResult* host_tree_verify_pinned = nullptr;
    dflash2::TreeSpec* host_tree_spec_pinned = nullptr;
    dflash2::TreeSpec* host_tree_evict_pinned = nullptr;
    dflash2::TreeDraftMeta* host_tree_meta_pinned = nullptr;
    int32_t* host_flush_path_pinned = nullptr;
    PendingSoloGdnFold pending_gdn_fold{};
    int32_t* host_out_token_pinned = nullptr;
    int32_t* host_topk_ids_pinned = nullptr;
    float* host_topk_vals_pinned = nullptr;
    kernels::head::AcceptResult* host_accept_pinned = nullptr;
    int32_t* host_draft_count_pinned = nullptr;
    int32_t* host_draft_tokens_pinned = nullptr;
    int32_t* host_penalty_tokens_pinned = nullptr;
    float* host_pen_cfg_pinned = nullptr;
    CheckpointMeta* host_ckpt_meta_pinned = nullptr;
    cuda::Event ckpt_meta_h2d_done;
    bool ckpt_meta_h2d_pending = false;
    std::vector<int32_t> token_history;
    std::vector<int32_t> ckpt_token_history;
    int cur_pos = 0;
    int sealed_blocks = kv::k_seal_sink_tokens / kv::k_seal_block_tokens;
    int ckpt_pos = 0;
    int64_t rope_pos_delta = 0;
    int64_t ckpt_rope_pos_delta = 0;
    bool ckpt_meta_dirty = false;
    int last_set_m = 1;
    std::array<int32_t, k_max_decode_m> last_set_tokens{};

    StageState& front() noexcept { return stages.front(); }
    StageState& head() noexcept { return stages[static_cast<std::size_t>(head_stage_idx)]; }
    const StageState& front() const noexcept { return stages.front(); }
    const StageState& head() const noexcept { return stages[static_cast<std::size_t>(head_stage_idx)]; }
    std::size_t checkpoint_bytes() const noexcept {
        std::size_t total = 0;
        for (const StageState& s : stages) total += s.ckpt_bytes;
        return total;
    }
};

struct TpPool {
    static constexpr int k_max_workers = k_max_stages - 1;

    std::array<std::thread, k_max_workers> threads;
    std::array<std::exception_ptr, k_max_workers> errors{};
    int num_workers = 0;

    void (*invoker)(const void*, int) = nullptr;
    const void* fn_ctx = nullptr;
    int active_workers = 0;

    std::atomic<uint64_t> epoch{0};
    std::atomic<int> remaining{0};
    std::atomic<bool> stop{false};
    std::atomic<int> sleeping{0};

    std::mutex wake_mu;
    std::condition_variable wake_cv;

    TpPool() = default;
    ~TpPool() noexcept { shutdown(); }
    TpPool(const TpPool&) = delete;
    TpPool& operator=(const TpPool&) = delete;

    void start(int num_ranks);
    void shutdown() noexcept;

    template <class Fn>
    void run_all(int n, Fn&& fn) {
        if (n <= 1) {
            if (n == 1) fn(0);
            return;
        }
        const int w_cnt = n - 1;
        if (w_cnt > num_workers) {
            throw std::logic_error("qwen4::TpPool::run_all: requested ranks exceed pool size");
        }
        using FnT = std::remove_reference_t<Fn>;
        invoker = [](const void* ctx, int rank) {
            (*static_cast<FnT*>(const_cast<void*>(ctx)))(rank);
        };
        fn_ctx = static_cast<const void*>(std::addressof(fn));
        active_workers = w_cnt;
        for (int w = 0; w < num_workers; ++w) errors[static_cast<std::size_t>(w)] = nullptr;
        remaining.store(num_workers, std::memory_order_relaxed);
        const uint64_t next_epoch = epoch.load(std::memory_order_relaxed) + 1u;
        epoch.store(next_epoch, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(wake_mu);
            wake_cv.notify_all();
        }

        std::exception_ptr err0;
        try {
            fn(0);
        } catch (...) {
            err0 = std::current_exception();
        }

        while (remaining.load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }

        if (err0) std::rethrow_exception(err0);
        for (int w = 0; w < w_cnt; ++w) {
            if (errors[static_cast<std::size_t>(w)]) {
                std::exception_ptr err = errors[static_cast<std::size_t>(w)];
                errors[static_cast<std::size_t>(w)] = nullptr;
                std::rethrow_exception(err);
            }
        }
    }
};

ModelConfig local_model_config(const ModelConfig& full, int tp_size);

std::vector<StageSpec> plan_stages(const RuntimeConfig& cfg, const ModelConfig& model);

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      std::span<const StageSpec> stages,
                                      std::span<const Stream> streams);

class Qwen4Runtime final : public ModelRuntime {
  public:
    Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Qwen4Runtime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return state_->head().stream.get(); }
    void drain_all() noexcept override;
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override {
        return weights_->resolved_policy;
    }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    int vocab_size() const noexcept override { return model_.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return state_->kv_fmt; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    int vision_tile_px() const noexcept override { return vk::k_tile; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override;
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_decode_m; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    int head_device() const noexcept override { return state_->head().spec.device; }
    std::vector<DeviceShare> device_shares() const override;

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel,
                               std::span<const int32_t> prompt_ids = {}) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {}) override;

    std::size_t checkpoint_bytes() const noexcept override { return state_->checkpoint_bytes(); }
    std::size_t full_rows_bytes(int tokens) const noexcept override;
    void save_device_checkpoint() override;
    void restore_device_checkpoint() override;
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override;
    std::vector<DeviceSpan> park_write_spans(int tokens) override;
    const float* checkpoint_logits_dev() const noexcept override { return state_->ckpt_logits; }

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

    bool supports_continuous_batch() const noexcept override;
    int num_slots() const noexcept override { return num_slots_; }
    std::size_t multi_slot_overhead_bytes(int slots) const noexcept override;

    void reset_slot(int slot) override;
    void save_slot_checkpoint(int slot) override;
    void restore_slot_checkpoint(int slot) override;
    void clone_slot_checkpoint(int src_slot, int dst_slot, int prefix_tokens) override;
    void clone_slot_live(int src_slot, int dst_slot, int prefix_tokens) override;
    std::vector<ConstDeviceSpan> slot_checkpoint_read_spans(int slot,
                                                            int prefix_tokens) const override;
    std::vector<DeviceSpan> slot_checkpoint_write_spans(int slot, int prefix_tokens) override;
    void adopt_slot_checkpoint(int slot, int prefix_tokens) override;
    const float* slot_checkpoint_logits_dev(int slot) const override;

    void begin_slot_prefill(int slot, const PrefillRequest& req,
                            draft::Drafter* drafter = nullptr) override;
    PrefillSliceStatus advance_slot_prefill(int slot, int max_slice_tokens,
                                            CancelToken cancel = {}) override;
    SlotStepResult begin_slot_decode(int slot, int max_new_tokens, const Sampling& sampling,
                                     std::span<const int32_t> prompt_ids,
                                     std::span<const int32_t> stop_ids,
                                     draft::Drafter* drafter = nullptr,
                                     CancelToken cancel = {}) override;
    void step_decode_batch(std::span<const int> active_slots,
                           std::span<SlotStepResult> results) override;
    void abort_slot(int slot, draft::Drafter* drafter = nullptr) override;

  private:
    friend class MtpDrafter;

    nn::Linear make_linear(const weights::Dense& w) const noexcept;
    nn::LmHead make_lm_head() const noexcept;
    nn::LmHead make_stage_lm_head(int stage_idx) const noexcept;
    struct QuantAct {
        const void* data = nullptr;
        const float* scales = nullptr;
        int rows = 0;
        int m_pad = 0;
        int cols = 0;
        bool is_fp8 = false;
        bool active = false;
        bool valid() const noexcept { return active; }
    };

    int prefill_chunk_cap() const noexcept;
    QuantAct prepare_prefill_act(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                                 std::initializer_list<const weights::Dense*> ws) const;
    void run_linear_bf16(nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x,
                         nn::Tensor<__nv_bfloat16> out,
                         const QuantAct* prefill_act = nullptr,
                         bool* out_deferred_bf16 = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                              nn::Tensor<const __nv_bfloat16> x,
                                              const QuantAct* prefill_act = nullptr) const;
    void run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                  nn::Tensor<const __nv_bfloat16> x,
                                  nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                  const QuantAct* prefill_act = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_linear_bf16_prepared(
        nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
        const QuantAct* prefill_act = nullptr) const;
    bool is_tp() const noexcept { return cfg_.parallel == ParallelMode::tp; }
    int tp_size() const noexcept {
        if (!is_tp()) return 1;
        if (state_ != nullptr && !state_->stages.empty()) {
            return static_cast<int>(state_->stages.size());
        }
        return static_cast<int>(cfg_.devices.size());
    }
    bool is_sharded_head() const noexcept { return can_shard_head(model_, tp_size()); }
    bool has_ple_uva() const noexcept {
        return !is_tp() && state_ != nullptr && state_->has_ple && weights_ != nullptr &&
               weights_->ple_uva_dev_ptr != nullptr;
    }
    bool supports_device_drafts() const noexcept {
        return weights_ != nullptr && !weights_->embed_on_host &&
               (state_ == nullptr || !state_->has_ple || has_ple_uva());
    }
    bool can_fuse_unsharded_argmax(int m) const noexcept {
        if (is_sharded_head() || m < 1 || m > k_max_decode_m || weights_ == nullptr) return false;
        return kernels::dense::supports_gemv_topk(weights_->lm_head, m, 1);
    }
    HeadMode select_unsharded_head_mode(int m, bool greedy, int top_k,
                                        bool with_penalty) const noexcept;
    void init_pruned_head();
    static int32_t sample_topk_host(const int32_t* ids, const float* vals, int top_k,
                                    const kernels::head::SamplingParams& params,
                                    kernels::head::SamplerRng& rng) noexcept;
    static kernels::head::AcceptResult verify_accept_topk_host(
        const int32_t* topk_ids, const float* topk_vals, int m, int top_k, int row_stride_k,
        std::span<const int32_t> drafts, const kernels::head::SamplingParams& params,
        kernels::head::SamplerRng& rng) noexcept;
    static kernels::head::TreeVerifyResult verify_tree_topk_host(
        const int32_t* topk_ids, const float* topk_vals, int num_nodes, int top_k, int row_stride_k,
        const int32_t* tree_tokens, const int32_t* tree_parents,
        const kernels::head::SamplingParams& params, kernels::head::SamplerRng& rng) noexcept;
    static void pack_ple_prev(int32_t* dst, int n_prev,
                              std::span<const int32_t> prev_span) noexcept;
    bool can_use_hc_prefill(int tokens) const noexcept;
    HcPrefillCache alloc_hc_prefill_cache(nn::Ctx& c, int tokens,
                                          nn::Tensor<__nv_bfloat16> hc_norm) const;
    const HcWeights* next_layer_hc(const StageState& st, int layer_idx, int end_layer,
                                   bool fuse_head_norm) const noexcept;
    void flush_pending_solo_gdn_fold();
    bool can_solo_tree_dflash2(draft::Drafter* drafter, bool with_penalty,
                               bool is_forced) const noexcept;
    bool run_solo_tree_step(int slot, dflash2::DFlash2& df, const kernels::head::SamplingParams& samp,
                            kernels::head::SamplerRng& rng, std::span<const int32_t> stop_ids,
                            int max_new_tokens, int& generated, int32_t& anchor,
                            draft::DraftPolicy& policy, bool& has_pending_tree,
                            bool& has_pending_evict, bool& has_pending_meta,
                            dflash2::TreeSpec& pending_spec, dflash2::TreeSpec& pending_evict,
                            dflash2::TreeDraftMeta& pending_meta, uint64_t& draft_seed,
                            uint64_t mega_draft_seed, SlotStepResult& out_res, bool& out_hit_stop,
                            bool& out_hit_len, bool& out_hit_ctx, bool force_flush_on_exit);
    bool try_step_batch_tree(std::span<const int> run_slots, std::span<const int> run_out_idx,
                             int active_B, std::span<SlotStepResult> results);
    int head_vocab_loc() const noexcept {
        return is_sharded_head() ? (model_.vocab_size / tp_size()) : model_.vocab_size;
    }
    void init_sharded_unembed();
    void gather_sharded_logits(int m, float* dst_logits_rank0);
    void sharded_lm_head_logits(const __nv_bfloat16* final_h_rank0, int rows,
                                float* dst_logits_rank0, Stream stream) const;
    static void sharded_unembed_thunk(const void* ctx, const void* pred_hidden_bf16_dev, int rows,
                                      int valid_vocab, int top_k, float output_multiplier,
                                      float pre_cap, int32_t* cand_ids_out,
                                      float* unary_logits_out, Stream stream, bool use_graph);
    void sharded_unembed_topk(const void* pred_hidden_bf16_dev, int rows, int valid_vocab,
                              int top_k, float output_multiplier, float pre_cap,
                              int32_t* cand_ids_out, float* unary_logits_out, Stream stream,
                              bool use_graph) const;
    void wait_penalty_h2d_all();
    void drain_non_head_streams();
    void init_penalties_all(const kernels::head::PenaltyParams& pen,
                            std::span<const int32_t> prompt_ids);
    void record_generated_all(std::span<const int32_t> toks);
    void run_sharded_step1(int32_t tok, int pos, bool greedy, bool temp_only,
                           const kernels::head::PenaltyParams& pen,
                           const kernels::head::SamplingParams& params,
                           kernels::head::SamplerRng& rng);
    void run_sharded_verify_temp(int m, const draft::Proposal& clipped,
                                 const kernels::head::PenaltyParams& pen, float temperature,
                                 kernels::head::SamplerRng& rng);
    void run_sharded_sample_step1(const kernels::head::PenaltyParams& pen, float temperature,
                                  kernels::head::SamplerRng& rng);
    void run_sharded_topk_verify(int m, const draft::Proposal& clipped,
                                 const kernels::head::PenaltyParams& pen,
                                 const kernels::head::SamplingParams& params,
                                 kernels::head::SamplerRng& rng);
    void run_sharded_topk_sample_step1(const kernels::head::PenaltyParams& pen,
                                       const kernels::head::SamplingParams& params,
                                       kernels::head::SamplerRng& rng);
    void check_allreduce() const;
    void clear_graphs() noexcept;
    void require_valid_slot(int slot, const char* fn) const;
    void sync_slot0_to_legacy() noexcept;
    void sync_legacy_to_slot0() noexcept;

    const float* next_layer_norm_w(const StageState& st, int layer_idx, int end_layer,
                                   bool fuse_head_norm) const noexcept;
    bool next_layer_wants_hc_q8(const StageState& st, int layer_idx, int end_layer,
                                bool fuse_head_norm, int tokens) const noexcept;

    void plan_segments();
    void allocate_stage_state(StageState& st, int ctx_tokens);
    void allocate_state(int ctx_tokens);
    std::size_t measure_stage_prefill_scratch(const StageState& st, int chunk_cap) const;
    std::size_t measure_stage_prefill_peak(const StageState& st, int chunk_cap) const;
    std::size_t measure_stage_wide_verify_scratch(const StageState& st) const;
    void allocate_stage_scratch(StageState& st, int chunk_cap);
    void allocate_scratch();
    void stage_ple_async(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens);
    void submit_ple_prefetch(int pref_slot, std::span<const int32_t> tokens,
                             std::span<const int32_t> prev_tokens);
    void finish_ple_prefetch_h2d(int pref_slot, int n_tokens);
    void stage_ple_batch_async(int b_bucket, int m_stride, const BatchInputStageSlot& batch_slot);
    void stage_embed_if_host(std::span<const int32_t> tokens);

    struct WideVerifyResult {
        int accepted = 0;
        int32_t next_tok = 0;
        const uint16_t* taps_dev = nullptr;
        int b_end_sealed = 0;
    };
    struct WideVerifyState {
        void* win_bak_base = nullptr;
        std::size_t win_layer_bytes = 0;
        float* qsa_tail_bak = nullptr;
        __nv_bfloat16* k_idx_stash = nullptr;
        __nv_bfloat16* ple_xnorm = nullptr;
        __nv_bfloat16* gdn_qkv_stash = nullptr;
        __nv_bfloat16* gdn_ba_stash = nullptr;
        uint16_t* taps_dev = nullptr;
        __nv_bfloat16* hc_state_dev = nullptr;
        int m = 0;
        int round_pos = 0;
        int slot = 0;
        int b_end_sealed = 0;
        bool saved_seal_win = false;
        std::size_t commit_ws_offset = 0;
    };
    bool can_wide_suffix_verify(bool with_penalty, bool has_images) const noexcept;
    int wide_verify_min_draft() const noexcept;
    int wide_verify_max_draft() const noexcept;
    WideVerifyResult run_wide_suffix_verify(int slot, std::span<const int32_t> batch_tokens,
                                            int round_pos, bool record_taps,
                                            WideVerifyState& out_state);
    void commit_wide_suffix_verify(const WideVerifyState& ws, int keep_n);

    nn::Tensor<__nv_bfloat16> run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                         nn::Tensor<const __nv_bfloat16> hc_state,
                                         nn::Tensor<const __nv_bfloat16> pre_normed,
                                         float* inject_out, bool xn_q8_ready, bool emit_x_q8,
                                         uint16_t* taps, int num_taps, int tap_slot,
                                         bool& x_q8_ready, const StageState* st = nullptr,
                                         HcPrefillCache* hc_cache = nullptr) const;
    void run_ple_layer(nn::Ctx& c, const StageState& st, const LayerWeights& lw,
                       nn::Tensor<__nv_bfloat16> hc_state, int tokens, bool is_prefill,
                       bool record_snapshots, int b_bucket = 1, int m_stride = 1, int slot = 0,
                       int prefill_ple_slot = -1, const int32_t* uva_tok_dev = nullptr,
                       const int32_t* uva_prev_dev = nullptr,
                       __nv_bfloat16* wide_xnorm_stash = nullptr,
                       const TreeRunCtx* tree = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_gdn_layer(nn::Ctx& c, const StageState& st,
                                            const LayerWeights& lw, int gdn_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            bool is_prefill, bool record_snapshots,
                                            int b_bucket = 1, int m_stride = 1, int slot = 0,
                                            __nv_bfloat16* wide_qkv_stash = nullptr,
                                            __nv_bfloat16* wide_ba_stash = nullptr,
                                            const TreeRunCtx* tree = nullptr) const;
    nn::Tensor<__nv_bfloat16> run_qsa_layer(nn::Ctx& c, const StageState& st,
                                            const LayerWeights& lw, int full_idx,
                                            nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                            int pos0, const int64_t* pos_dev,
                                            const int32_t* mrope_thw, bool is_prefill,
                                            bool sparse_qsa, bool record_snapshots,
                                            int qsa_block_bucket = 0, int b_bucket = 1,
                                            int m_stride = 1, int slot = 0,
                                            __nv_bfloat16* wide_k_idx_stash = nullptr,
                                            const TreeRunCtx* tree = nullptr) const;
    void run_moe_and_combine(nn::Ctx& c, const StageState& st, const LayerWeights& lw,
                             nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                             nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                             const float* next_norm_w, nn::Tensor<__nv_bfloat16> hc_norm_out,
                             bool want_next_hc_q8, bool& next_hc_q8_ready, bool is_prefill,
                             bool use_tp = false, HcPrefillCache* hc_cache = nullptr,
                             const HcWeights* next_hc = nullptr) const;
    void run_layer(nn::Ctx& c, const StageState& st, int layer_idx,
                   nn::Tensor<__nv_bfloat16> hc_state, nn::Tensor<__nv_bfloat16> hc_norm,
                   bool& hc_norm_valid, bool& hc_q8_valid, const float* next_norm_w,
                   bool want_next_hc_q8, int pos0, const int64_t* pos_dev,
                   const int32_t* mrope_thw, bool is_prefill, bool sparse_qsa,
                   bool record_snapshots, uint16_t* taps_out, int qsa_block_bucket = 0,
                   int b_bucket = 1, int m_stride = 1, int slot = 0, int prefill_ple_slot = -1,
                   const int32_t* uva_tok_dev = nullptr, const int32_t* uva_prev_dev = nullptr,
                   const WideVerifyState* wide_stash = nullptr,
                   HcPrefillCache* hc_cache = nullptr, const HcWeights* next_hc = nullptr,
                   const TreeRunCtx* tree = nullptr) const;

    void emit_decode_segment(nn::Ctx& c, const StageState& st, const DecodeSegment& seg, int m,
                             bool record_snapshots, bool sparse_qsa, int qsa_block_bucket = 0,
                             int b_bucket = 1, HeadMode head_mode = HeadMode::full_logits,
                             bool with_penalty = false, int top_k = 0,
                             const TreeRunCtx* tree = nullptr) const;
    void run_decode_segment(StageState& st, int seg_index, const DecodeSegment& seg, int m,
                            bool use_graph, bool record_snapshots, bool sparse_qsa,
                            int qsa_block_bucket, bool& graph_ok, const char*& graph_err,
                            int b_bucket = 1, HeadMode head_mode = HeadMode::full_logits,
                            bool with_penalty = false, int top_k = 0,
                            const TreeRunCtx* tree = nullptr);
    void transfer_hc(int from_stage, int rows);
    const float* run_decode_impl(int m, bool allow_graph, bool record_snapshots,
                                 HeadMode head_mode = HeadMode::full_logits,
                                 bool with_penalty = false, int top_k = 0);
    const float* run_decode_batch_impl(int b_bucket, int m_stride,
                                       const BatchInputStageSlot& batch_slot, bool allow_graph,
                                       bool record_snapshots, int max_end_pos, bool& out_graph_ok,
                                       const char*& out_graph_err,
                                       HeadMode head_mode = HeadMode::full_logits, int top_k = 0,
                                       const BatchTreeStageSlot* batch_tree = nullptr);
    void commit_verify_to(int accepted_idx);
    void seal_committed_blocks(int committed_pos);
    void seal_slot_committed_blocks(int slot, int committed_pos);
    void commit_solo_tree_qsa_ple(int slot, int round_pos, int keep_len, int max_nodes,
                                  const int32_t* path_nodes_dev);
    void emit_solo_tree_compact_kv(const StageState& st, int slot, int max_nodes,
                                   const int32_t* path_nodes_dev, const int32_t* path_len_dev,
                                   Stream s) const;

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    ModelConfig local_model_{};
    edit::Plan edit_plan_{};
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> tap_slot_;
    int num_taps_ = 0;
    bool wants_raw_hc_ = false;
    std::vector<int> verify_widths_;
    std::vector<DecodeSegment> segments_;
    int ple_split_segment_ = -1;
    std::vector<cuda::PeerLink> links_;
    std::vector<cuda::PeerLink> vision_links_;
    mutable std::vector<cuda::PeerLink> tp_logit_links_;
    cuda::AllReduce ar_;
    mutable ShardedUnembedState sharded_unembed_;
    mutable TpPool tp_pool_;
    draft::DraftPolicy batch_draft_policy_{};
    bool graphs_enabled_ = true;
    int num_slots_ = 1;
};

}
