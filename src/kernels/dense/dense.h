#pragma once

#include "seppia/edit_visit.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_batched_decode_m = 64;
inline constexpr int k_max_mix_blocks = 5;
inline constexpr int k_max_mix_queries = 4;
inline constexpr int k_max_gates = 3;
inline constexpr int k_gate_rank = 64;
inline constexpr int k_head_hidden = 2304;
inline constexpr int k_gemv_topk_max_k = 32;
inline constexpr int k_gemv_topk_max_blocks = 512;

struct WorkspaceBytes {
    std::size_t scratch_bytes = 0;
    std::size_t counter_bytes = 0;
};

struct Workspace {
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    uint32_t* counters = nullptr;
    std::size_t counter_bytes = 0;
};

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m,
                               int experts = 128);

void proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments, int nseg,
          float* out, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
               float* conv_state, float* out, float* conv_hist, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream);

void proj_conv_tree(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                    float* conv_state, float* out, float* conv_hist, const uint8_t* tree_mask,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void head(const void* x_bf16, int m, const weights::Dense& w, float* out, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream);

bool supports_gemv(const weights::Dense& w, int rows) noexcept;

enum class DenseEpilogueKind : uint8_t { none = 0, add_residual = 1 };

struct DenseEpilogue {
    DenseEpilogueKind kind = DenseEpilogueKind::none;
    float act_clamp = 0.0f;
};
static_assert(std::is_trivially_copyable_v<DenseEpilogue>);
static_assert(!std::is_polymorphic_v<DenseEpilogue>);

void gemv(const void* x_bf16, int m, int k, const weights::Dense& w, float* out,
          const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void gemv_bf16(const void* x_bf16, int m, int k, const weights::Dense& w, void* out_bf16,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
               DenseEpilogue epi = {});

struct Q8Scratch {
    int32_t* qs = nullptr;
    float* ds = nullptr;
};

constexpr bool q8_1_needs_sum(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::q4_k || fmt == weights::DenseFormat::q5_k;
}

void ensure_q8_scratch(Stream stream);

Q8Scratch q8_1_scratch();
Q8Scratch q8_1_scratch(Stream stream);

bool can_prepare_q8_1(const weights::Dense& w, int m) noexcept;

bool supports_inline_small_k_q8_split(const weights::Dense& w, int m) noexcept;

void prepare_q8_1(const void* x_bf16, int m, int cols, bool needs_sum, Stream stream);

void gemv_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w,
                        void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream);

bool supports_gemv_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                          int m) noexcept;

void gemv_swiglu_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w_gate,
                               const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream);

constexpr int gemv_topk_blocks(int valid_rows) noexcept {
    if (valid_rows <= 0) return 0;
    const int tiles = (valid_rows + 63) / 64;
    return tiles < k_gemv_topk_max_blocks ? tiles : k_gemv_topk_max_blocks;
}

struct GemvTopkPenalty {
    const uint32_t* state = nullptr;
    const int32_t* draft_tokens = nullptr;
    const float* params_dev = nullptr;
    float repetition = 1.0f;
    float frequency = 0.0f;
    float presence = 0.0f;
};

bool supports_gemv_topk(const weights::Dense& w, int m, int top_k) noexcept;

void gemv_topk(const void* x_bf16, int m, int k, const weights::Dense& w, int valid_rows, int top_k,
               float* stage_vals, int32_t* stage_ids, const gpu::Facts& facts,
               const gpu::Paths& paths, Stream stream, int32_t row_offset = 0,
               const GemvTopkPenalty* penalty = nullptr);

void dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream);

void dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales, Stream stream);

void dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales, int pad_rows,
                       Stream stream);

struct W8A8Gemm {
    const void* x_i8 = nullptr;
    int ldx = 0;
    const void* w_i8 = nullptr;
    int ldw = 0;
    const float* x_scales = nullptr;
    const float* w_scales = nullptr;
    void* y_bf16 = nullptr;
    int ldy = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    bool w_sign_mag = false;
};
static_assert(std::is_trivially_copyable_v<W8A8Gemm>);
static_assert(!std::is_polymorphic_v<W8A8Gemm>);

bool supports_w8a8_gemm(int m, int n, int k, int ldx, int ldw, int ldy,
                        const gpu::Facts& facts) noexcept;

void w8a8_gemm(const W8A8Gemm& args, const gpu::Facts& facts, Stream stream);

void quantize_fp8_rows(const void* w_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                       Stream stream);

void quantize_int8_rows(const void* w_bf16, int rows, int cols, void* out_int8, float* out_scales,
                        Stream stream);

void split_q8_0(const void* src_raw, std::size_t num_blocks, void* dst_qs, void* dst_ds,
                Stream stream);

struct MixRowCopy {
    const float* src = nullptr;
    int64_t src_stride = 0;
    float* dst = nullptr;
    int64_t dst_stride = 0;
    int cols = 0;
};

struct Mix {
    const float* const* blocks = nullptr;
    int nblocks = 0;
    const float* base = nullptr;
    const float* write = nullptr;
    edit::Visit visit{};
    float* partial_out = nullptr;
    const float* queries = nullptr;
    int queries_count = 1;
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    void* new_bf16 = nullptr;
    int64_t new_bf16_stride = 0;
    void* out_copy = nullptr;
    int64_t out_copy_stride = 0;
    MixRowCopy copies[2]{};
    int m = 1;
    int hidden = 2304;
};

void mix(const Mix& args, const gpu::Paths& paths, Stream stream);

void mix_pair(const Mix& primary, const Mix& msg, const gpu::Paths& paths, Stream stream);

void embed(const int64_t* tokens, int m, const void* table_bf16, const float* norm_w, float* out,
           const gpu::Paths& paths, Stream stream, int hidden = 2304);

void embed(const int64_t* tokens, int m, const weights::Dense& table, const float* norm_w,
           float* out, const gpu::Paths& paths, Stream stream);

struct Gates {
    const float* h = nullptr;
    bool h_shared = false;
    const float* msg = nullptr;
    int num_gates = 1;
    int m = 1;
    const void* w_down = nullptr;
    const void* w_forget = nullptr;
    const void* w_gain = nullptr;
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    int hidden = 2304;
    Workspace workspace{};
};

void gates(const Gates& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct Router {
    const void* x_bf16 = nullptr;
    int m = 1;
    const void* w_bf16 = nullptr;
    const float* bias = nullptr;
    int* idx = nullptr;
    float* wts = nullptr;
    int hidden = 2304;
    int experts = 128;
    int top_k = 8;
    Workspace workspace{};
    bool use_softmax = false;
    const void* extra_row_w_bf16 = nullptr;
    void* extra_row_out_bf16 = nullptr;
    const int32_t* active_rows_dev = nullptr;
};

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void mix_router(const Mix& mix_args, const Router& router_args, const gpu::Facts& facts,
                const gpu::Paths& paths, Stream stream);

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream);

struct GateRows {
    const float* h[k_max_gates]{};
    const float* msg[k_max_gates]{};
};

void rms_norm(const float* x, const float* norm_w, int rows, int cols, void* out_bf16,
              float* out_f32, Stream stream);

void static_conv(const void* x_bf16, int ld, int tokens, int cols, const float* w,
                 const float* state, float* out, Stream stream);

void conv_state_update(float* state, const void* x_bf16, int ld, int tokens, int cols,
                       Stream stream);

void gate_inputs(const GateRows& rows, int num_gates, int tokens, void* gin_bf16, Stream stream);

void gate_apply(const float* h, const float* msg, const float* f, const float* g,
                const float* norm_w, int tokens, void* out_bf16, Stream stream);

void block_residual_prefill(const Mix& args, Stream stream);

void widen_ids(const int32_t* in, int tokens, int64_t* out, int32_t negative_as, Stream stream);

void put_rows(const void* src_bf16, int count, float* dst, Stream stream);

void store_tap(const float* x, int tokens, void* out_bf16, int64_t out_stride, Stream stream);

void head_logits(const void* x_bf16, const weights::Dense& w, float* out, Stream stream);

void quantize_act_fp8(const void* x_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                      Stream stream);

void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream);

void scale_bf16_rows_cols(void* y_bf16, int ldy, const float* row_scales, const float* col_scales,
                          int rows, int cols, Stream stream);

void scale_wproj_bf16(void* proj_bf16, int ldy, const float* row_scales, int row_stride,
                      const float* col_scales, int rows, int cols, Stream stream);

void scale_i32_to_bf16(const int32_t* src_i32, int src_ld, void* dst_bf16, int dst_ld,
                       const float* row_scales, const float* col_scales, int rows, int cols,
                       Stream stream);

void unpack_int8_rows(const weights::Dense& w, int8_t* out_i8, int pad_rows, Stream stream);

void unpack_int8_to_fp8(const weights::Dense& w, void* out_fp8, Stream stream);

}  // namespace seppia::kernels::dense
