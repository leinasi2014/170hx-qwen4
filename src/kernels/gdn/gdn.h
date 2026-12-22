#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {

enum class HeadMap : uint8_t {
    grouped = 0,
    tiled = 1,
};

enum class GateAct : uint8_t {
    sigmoid = 0,
    silu = 1,
};

struct Shape {
    int k_heads = 16;
    int v_heads = 32;
    int head_dim = 128;
    int conv_k = 4;
    float rms_eps = 1e-6f;
    HeadMap head_map = HeadMap::grouped;
    bool persist_state_l2 = false;
    GateAct gate_act = GateAct::sigmoid;

    [[nodiscard]] constexpr int key_dim() const noexcept { return k_heads * head_dim; }
    [[nodiscard]] constexpr int value_dim() const noexcept { return v_heads * head_dim; }
    [[nodiscard]] constexpr int qkv_dim() const noexcept { return 2 * key_dim() + value_dim(); }
    [[nodiscard]] constexpr int v_per_k() const noexcept { return v_heads / k_heads; }
    [[nodiscard]] constexpr int conv_state_rows() const noexcept { return conv_k - 1; }
    [[nodiscard]] constexpr std::size_t conv_state_elems() const noexcept {
        return static_cast<std::size_t>(conv_state_rows()) * static_cast<std::size_t>(qkv_dim());
    }
    [[nodiscard]] constexpr std::size_t recurrent_state_elems() const noexcept {
        return static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(head_dim) *
               static_cast<std::size_t>(head_dim);
    }
};

static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(!std::is_polymorphic_v<Shape>);

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(32) BatchSlotPointers {
    float* conv_state = nullptr;
    float* rec_state = nullptr;
    float* conv_snap = nullptr;
};

struct alignas(32) BatchLaneControl {
    int32_t phys_slot = 0;
    int32_t active = 0;
    int32_t m_valid = 0;
    int32_t accepted_idx = -1;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

static_assert(std::is_trivially_copyable_v<BatchSlotPointers>);
static_assert(!std::is_polymorphic_v<BatchSlotPointers>);
static_assert(std::is_trivially_copyable_v<BatchLaneControl>);
static_assert(!std::is_polymorphic_v<BatchLaneControl>);

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots = nullptr, int commit_tokens = -1);

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, float* state_snapshots = nullptr, int commit_tokens = -1);

void conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                         const float* state_in, float* state_out, __nv_bfloat16* out, int tokens,
                         int channels, int conv_k, cudaStream_t stream,
                         float* state_snapshots = nullptr, int commit_tokens = -1);

void conv1d_silu_batched(const __nv_bfloat16* x, const float* weight,
                         const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                         __nv_bfloat16* out, int b_bucket, int m_stride, int channels, int conv_k,
                         cudaStream_t stream, bool save_snapshots = true,
                         bool update_state = true);

void conv1d_silu_batched(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                         const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                         __nv_bfloat16* out, int b_bucket, int m_stride, int channels, int conv_k,
                         cudaStream_t stream, bool save_snapshots = true,
                         bool update_state = true);

void conv1d_commit_batched(const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           int b_bucket, int m_stride, int channels, int conv_k,
                           cudaStream_t stream, const int32_t* accepted_idx_dev = nullptr);

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp = false);

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots = nullptr,
                    int commit_tokens = -1);

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream,
                    float* state_snapshots = nullptr, int commit_tokens = -1);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots = nullptr, int commit_tokens = -1,
                          int ba_stride = 0);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots = nullptr, int commit_tokens = -1,
                          int ba_stride = 0);

bool recurrent_step_fused_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    float* state_out, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    cudaStream_t stream, float* state_snapshots = nullptr, int commit_tokens = -1,
    int ba_stride = 0);

bool recurrent_step_conv_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* head_counters, cudaStream_t stream);

bool recurrent_step_conv_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    cudaStream_t stream);

bool conv1d_recurrent_verify_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, cudaStream_t stream, int ba_stride = 0);

struct ReplayCommitParams {
    Shape shape;
    int num_layers = 0;
    int ba_stride = 0;
    bool a_is_neg_exp = false;
    float* const* states_dev = nullptr;
    const __nv_bfloat16* const* conv_out_dev = nullptr;
    const __nv_bfloat16* const* a_dev = nullptr;
    const __nv_bfloat16* const* b_dev = nullptr;
    const float* const* a_log_dev = nullptr;
    const float* const* dt_bias_dev = nullptr;
    const int32_t* ba_stride_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<ReplayCommitParams>);
static_assert(!std::is_polymorphic_v<ReplayCommitParams>);

void commit_replay_ssm(const ReplayCommitParams& params, int commit_len,
                       const int32_t* commit_len_dev, cudaStream_t stream);

inline constexpr int k_max_tree_verify_tokens = 16;
inline constexpr int k_max_batched_tree_tokens = 8;

struct TreeDeferredFold {
    const float* conv_state_prev = nullptr;
    float* conv_state_out = nullptr;
    const __nv_bfloat16* prev_conv_in = nullptr;
    const __nv_bfloat16* prev_conv_out = nullptr;
    const __nv_bfloat16* prev_a = nullptr;
    const __nv_bfloat16* prev_b = nullptr;
    int prev_ba_stride = 0;
    const int32_t* prev_path_nodes_dev = nullptr;
    const int32_t* prev_path_len_dev = nullptr;
    int prev_path_len = 0;
    int prev_max_nodes = 0;
};

static_assert(std::is_trivially_copyable_v<TreeDeferredFold>);
static_assert(!std::is_polymorphic_v<TreeDeferredFold>);

struct TreeReplayCommitParams {
    Shape shape;
    int num_layers = 0;
    int max_nodes = 0;
    int ba_stride = 0;
    bool a_is_neg_exp = false;
    bool commit_conv = false;
    float* const* rec_states_dev = nullptr;
    float* const* conv_states_dev = nullptr;
    const float* const* conv_snapshots_dev = nullptr;
    const __nv_bfloat16* const* conv_in_dev = nullptr;
    const __nv_bfloat16* const* conv_out_dev = nullptr;
    const __nv_bfloat16* const* a_dev = nullptr;
    const __nv_bfloat16* const* b_dev = nullptr;
    const float* const* a_log_dev = nullptr;
    const float* const* dt_bias_dev = nullptr;
    const int32_t* ba_stride_dev = nullptr;
    const int32_t* path_nodes_dev = nullptr;
    const int32_t* path_len_dev = nullptr;
    int path_len = 0;
};

static_assert(std::is_trivially_copyable_v<TreeReplayCommitParams>);
static_assert(!std::is_polymorphic_v<TreeReplayCommitParams>);

bool conv1d_recurrent_verify_tree_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const int32_t* tree_parents_dev,
    cudaStream_t stream, int ba_stride = 0);

bool conv1d_recurrent_verify_tree_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const TreeDeferredFold& fold, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_io,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const int32_t* tree_parents_dev,
    cudaStream_t stream, int ba_stride = 0);

void commit_replay_tree(const TreeReplayCommitParams& params, cudaStream_t stream);

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state = true);

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, __nv_bfloat16* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state = true);

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            float* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state = true, int ba_stride = 0);

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            __nv_bfloat16* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state = true, int ba_stride = 0);

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                                  int m_stride, cudaStream_t stream, bool update_state = true,
                                  int ba_stride = 0);

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, __nv_bfloat16* out,
                                  int b_bucket, int m_stride, cudaStream_t stream,
                                  bool update_state = true, int ba_stride = 0);

bool recurrent_step_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
    const BatchLaneControl* lanes_dev, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int b_bucket, int m_stride,
    cudaStream_t stream, bool update_state = true, int ba_stride = 0);

bool conv1d_recurrent_verify_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
    const BatchLaneControl* lanes_dev, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int b_bucket, int m_stride,
    cudaStream_t stream, bool save_conv_snapshots = true, int ba_stride = 0);

struct BatchReplayCommitParams {
    Shape shape;
    int num_layers = 0;
    int b_bucket = 0;
    int m_stride = 0;
    int ba_stride = 0;
    bool a_is_neg_exp = false;
    bool commit_conv_snap = false;
    const BatchSlotPointers* const* slots_dev = nullptr;
    const BatchLaneControl* lanes_dev = nullptr;
    const int32_t* accepted_idx_dev = nullptr;
    const __nv_bfloat16* const* conv_out_dev = nullptr;
    const __nv_bfloat16* const* a_dev = nullptr;
    const __nv_bfloat16* const* b_dev = nullptr;
    const float* const* a_log_dev = nullptr;
    const float* const* dt_bias_dev = nullptr;
    const int32_t* ba_stride_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<BatchReplayCommitParams>);
static_assert(!std::is_polymorphic_v<BatchReplayCommitParams>);

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const float* g, const float* beta,
                           const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           int b_bucket, int m_stride, cudaStream_t stream,
                           const int32_t* accepted_idx_dev = nullptr);

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const __nv_bfloat16* a,
                           const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                           bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                           const BatchLaneControl* lanes_dev, int b_bucket, int m_stride,
                           cudaStream_t stream, const int32_t* accepted_idx_dev = nullptr,
                           int ba_stride = 0);

void commit_replay_batched(const BatchReplayCommitParams& params, cudaStream_t stream);

struct BatchTreeReplayCommitParams {
    Shape shape;
    int num_layers = 0;
    int b_bucket = 0;
    int m_stride = 0;
    int path_stride = 0;
    int ba_stride = 0;
    bool a_is_neg_exp = false;
    bool commit_conv = false;
    const BatchSlotPointers* const* slots_dev = nullptr;
    const BatchLaneControl* lanes_dev = nullptr;
    const int32_t* path_nodes_dev = nullptr;
    const int32_t* path_lens_dev = nullptr;
    const __nv_bfloat16* const* conv_in_dev = nullptr;
    const __nv_bfloat16* const* conv_out_dev = nullptr;
    const __nv_bfloat16* const* a_dev = nullptr;
    const __nv_bfloat16* const* b_dev = nullptr;
    const float* const* a_log_dev = nullptr;
    const float* const* dt_bias_dev = nullptr;
    const int32_t* ba_stride_dev = nullptr;
};

static_assert(std::is_trivially_copyable_v<BatchTreeReplayCommitParams>);
static_assert(!std::is_polymorphic_v<BatchTreeReplayCommitParams>);

bool conv1d_recurrent_verify_tree_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a,
    const __nv_bfloat16* b, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, const __nv_bfloat16* z,
    int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
    int b_bucket, int m_stride, const int32_t* tree_parents_dev, cudaStream_t stream,
    bool save_conv_snapshots = true, int ba_stride = 0, int tree_stride = 0);

void commit_replay_tree_batched(const BatchTreeReplayCommitParams& params, cudaStream_t stream);

[[nodiscard]] std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept;

struct PrefillConvArgs {
    const __nv_bfloat16* qkv = nullptr;
    int qkv_stride = 0;
    const float* conv_w = nullptr;
    const float* conv_state_in = nullptr;
    float* conv_state_out = nullptr;
    const __nv_bfloat16* a = nullptr;
    const __nv_bfloat16* b = nullptr;
    int ba_stride = 0;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    bool a_is_neg_exp = false;
    const float* state_in = nullptr;
    float* state_out = nullptr;
    __nv_bfloat16* out = nullptr;
    int tokens = 0;
    int sms = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
};

static_assert(std::is_trivially_copyable_v<PrefillConvArgs>);
static_assert(!std::is_polymorphic_v<PrefillConvArgs>);

[[nodiscard]] std::size_t prefill_conv_workspace_bytes(const Shape& shape, int tokens) noexcept;

void prefill_conv(const Shape& shape, const PrefillConvArgs& args, cudaStream_t stream);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace = nullptr, std::size_t workspace_bytes = 0);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace = nullptr,
             std::size_t workspace_bytes = 0);

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const float* weight, int rows,
                            int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream,
                            GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const float* x, const __nv_bfloat16* z, const __nv_bfloat16* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                            int rows, int head_dim, float eps, __nv_bfloat16* out,
                            cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid(const __nv_bfloat16* x, const __nv_bfloat16* z,
                            const __nv_bfloat16* weight, int rows, int head_dim, float eps,
                            __nv_bfloat16* out, cudaStream_t stream,
                            GateAct gate_act = GateAct::sigmoid);

bool rms_norm_gated_sigmoid_q8(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                               int rows, int head_dim, float eps, __nv_bfloat16* out,
                               int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                               GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                    int z_row_stride, const float* weight, int tokens, int v_heads,
                                    int head_dim, float eps, __nv_bfloat16* out,
                                    cudaStream_t stream, GateAct gate_act = GateAct::sigmoid);

bool rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                       int32_t* q8_qs, float* q8_ds, cudaStream_t stream,
                                       GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_quant_fp8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                      int z_row_stride, const float* weight, int tokens,
                                      int padded_tokens, int v_heads, int head_dim, float eps,
                                      uint8_t* out_fp8, float* out_scales, cudaStream_t stream,
                                      GateAct gate_act = GateAct::sigmoid);

void rms_norm_gated_sigmoid_quant_int8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                       int z_row_stride, const float* weight, int tokens,
                                       int v_heads, int head_dim, float eps, int8_t* out_i8,
                                       float* out_scales, cudaStream_t stream,
                                       GateAct gate_act = GateAct::sigmoid);

}  // namespace seppia::kernels::gdn
