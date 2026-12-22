#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

std::optional<weights::DenseFormat> ple_storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::DenseFormat::bf16;
        case weights::Storage::q4_0:   return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0:   return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0:   return weights::DenseFormat::q8_0;
        case weights::Storage::q4_k:   return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k:   return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k:   return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::DenseFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

template <class Fp8Fn, class Q8Fn, class Int8Fn, class Bf16Fn>
void run_moe_prefill_stage(nn::Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                           weights::GateUpLayout layout, bool is_gate_up, const uint16_t* in_bf16,
                           int q_rows, int q_cols, int tokens,
                           const kernels::moe::RouteWork& work, uint16_t* out_bf16,
                           const gpu::Facts& facts, const kernels::moe::Shape& shape, Fp8Fn fp8_fn,
                           Q8Fn q8_fn, Int8Fn int8_fn, Bf16Fn bf16_fn) {
    const bool use_fp8 =
        kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_q8 =
        !use_fp8 && kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_int8 =
        !use_fp8 && !use_q8 && !facts.has_fp8 &&
        kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, facts, shape);
    auto tmp = c.scope();
    if (use_fp8) {
        auto q_codes = c.alloc<uint8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        fp8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
    } else if (use_q8) {
        auto q_codes = c.alloc<int8_t>(q_rows, q_cols);
        auto q_ds = c.alloc<float>(q_rows, (q_cols / 32) * 2);
        if (c.is_measuring()) return;
        kernels::moe::quantize_q8(in_bf16, q_rows, q_cols, q_codes.data, q_ds.data, c.stream);
        q8_fn(experts, q_codes.data, q_ds.data, tokens, work, out_bf16, facts, c.stream);
    } else if (use_int8) {
        auto q_codes = c.alloc<int8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        int8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
    } else {
        if (c.is_measuring()) return;
        bf16_fn(experts, in_bf16, tokens, work, out_bf16, facts, c.stream);
    }
}

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_batched_decode_m) {
        return false;
    }
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batched_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) return true;
    }
    return false;
}

bool expert_wants_preq_x(const weights::Expert& expert, const kernels::moe::Shape& shape,
                         int tokens) noexcept {
    if (tokens < 1 || tokens > kernels::moe::k_max_decode_m) return false;
    if (shape.hidden != 2048 || (shape.hidden & 255) != 0 ||
        (shape.inter != 512 && shape.inter != 256 && shape.inter != 128) ||
        shape.experts != 256 || shape.top_k != 8) {
        return false;
    }
    return expert.w13_format == weights::ExpertFormat::q8_0 && expert.w13 != nullptr &&
           expert.w13_scale != nullptr &&
           ((reinterpret_cast<std::uintptr_t>(expert.w13) & 15u) == 0u) &&
           ((reinterpret_cast<std::uintptr_t>(expert.w13_scale) & 3u) == 0u);
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batched_decode_m) return false;
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return kernels::dense::can_prepare_q8_1(w, tokens);
}

bool can_prefill_w8a8(const weights::Dense& w, int m, const gpu::Facts& facts) noexcept {
    if (facts.has_fp8 || facts.cc_major < 8) return false;
    if (!kernels::dense::supports_w8a8_gemm(m, w.rows, w.cols, w.cols, w.cols, w.rows, facts)) {
        return false;
    }
    if (w.row_map != nullptr || w.rows < 256 || w.cols < 512) return false;
    if (w.format == weights::DenseFormat::int8) {
        return w.zeros == nullptr && w.group_elems == 0 &&
               (w.data == nullptr ||
                (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u));
    }
    if (w.format == weights::DenseFormat::q8_0) {
        return w.cols >= 1024 && w.scales != nullptr &&
               (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
    }
    return m > kernels::dense::k_max_batched_decode_m && can_prefill_quant_dense(w, m);
}

struct PlePrefetchGuard {
    PlePrefetchWorker* worker = nullptr;
    ~PlePrefetchGuard() noexcept {
        if (worker != nullptr) worker->cancel_noexcept();
    }
};

int compute_qsa_block_bucket(int cur_pos, int m, int compress_ratio, int max_blocks) noexcept {
    if (max_blocks <= 0 || compress_ratio <= 0) return 0;
    const int needed = math::ceil_div(cur_pos + m, compress_ratio);
    int b = 4096;
    while (b < needed && b < max_blocks) {
        if (b > max_blocks / 2) return max_blocks;
        b <<= 1;
    }
    return std::min(b, max_blocks);
}

bool slice_hc_down_inject(const weights::Dense& w, int hc_lowrank, int hc_count,
                          weights::Dense& down_out, weights::Dense& inject_out) noexcept {
    if (w.data == nullptr || w.rows != hc_lowrank + hc_count || w.cols <= 0 ||
        w.row_map != nullptr || w.zeros != nullptr || w.group_elems != 0) {
        return false;
    }
    const auto* base = static_cast<const std::byte*>(w.data);
    down_out = w;
    down_out.rows = hc_lowrank;
    inject_out = w;
    inject_out.rows = hc_count;
    if (w.format == weights::DenseFormat::bf16) {
        inject_out.data = base + static_cast<std::size_t>(hc_lowrank) *
                                     static_cast<std::size_t>(w.cols) * sizeof(uint16_t);
        inject_out.scales = nullptr;
        return true;
    }
    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        if (w.scales == nullptr) return false;
        inject_out.data =
            base + static_cast<std::size_t>(hc_lowrank) * static_cast<std::size_t>(w.cols);
        inject_out.scales = static_cast<const float*>(w.scales) + hc_lowrank;
        return true;
    }
    if (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr && (w.cols % 32) == 0) {
        inject_out.data =
            base + static_cast<std::size_t>(hc_lowrank) * static_cast<std::size_t>(w.cols);
        inject_out.scales = static_cast<const uint16_t*>(w.scales) +
                            static_cast<std::size_t>(hc_lowrank) *
                                static_cast<std::size_t>(w.cols / 32);
        return true;
    }
    return false;
}

struct HcNextPlan {
    kernels_q4::HcPrefillQuant quant = kernels_q4::HcPrefillQuant::none;
    bool fuse_inject = false;
    bool need_xn_bf16 = true;
    weights::Dense inject_w{};
};

HcNextPlan plan_hc_next_read(const HcWeights* hc, bool need_inject, int tokens, int hidden,
                             int hc_count, int hc_lowrank, kernels_q4::HcPrefillQuant cache_quant,
                             const gpu::Facts& facts) noexcept {
    HcNextPlan plan{};
    if (hc == nullptr) return plan;

    weights::Dense down_w{};
    if (hc->has_merged_down_inject()) {
        weights::Dense down_only{};
        weights::Dense inj_only{};
        const bool sliced =
            slice_hc_down_inject(hc->down_inject, hc_lowrank, hc_count, down_only, inj_only);
        if (need_inject && sliced && kernels_q4::supports_hc_read_inject(inj_only, hc_count, hidden)) {
            plan.fuse_inject = true;
            plan.inject_w = inj_only;
            down_w = down_only;
        } else if (!need_inject && sliced) {
            down_w = down_only;
        } else {
            down_w = hc->down_inject;
        }
    } else {
        down_w = hc->down;
        if (need_inject && kernels_q4::supports_hc_read_inject(hc->inject, hc_count, hidden)) {
            plan.fuse_inject = true;
            plan.inject_w = hc->inject;
        }
    }

    if (cache_quant == kernels_q4::HcPrefillQuant::fp8 &&
        !kernels::dense::supports_gemv(down_w, tokens) && can_prefill_quant_dense(down_w, tokens)) {
        plan.quant = kernels_q4::HcPrefillQuant::fp8;
    } else if (cache_quant == kernels_q4::HcPrefillQuant::int8 &&
               !kernels::dense::supports_gemv(down_w, tokens) &&
               can_prefill_w8a8(down_w, tokens, facts)) {
        plan.quant = kernels_q4::HcPrefillQuant::int8;
    }

    const bool can_up_fuse =
        kernels_q4::supports_hc_up_pre_mix_prefill(hc->up, hidden, hc_count, hc_lowrank, facts) &&
        (plan.fuse_inject || !need_inject || hc->has_merged_down_inject());
    const bool need_sep_inject = need_inject && !plan.fuse_inject && !hc->has_merged_down_inject() &&
                                 hc->inject.data != nullptr;
    plan.need_xn_bf16 =
        (plan.quant == kernels_q4::HcPrefillQuant::none) || !can_up_fuse || need_sep_inject;
    return plan;
}

}

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &cfg_.facts;
    lin.paths = &cfg_.profile.precision.paths;
    return lin;
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    nn::LmHead head{};
    head.w = weights_->lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

nn::LmHead Qwen4Runtime::make_stage_lm_head(int stage_idx) const noexcept {
    nn::LmHead head{};
    head.w = weights_->stages[static_cast<std::size_t>(stage_idx)].lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

void Qwen4Runtime::pack_ple_prev(int32_t* dst, int n_prev,
                                 std::span<const int32_t> prev_span) noexcept {
    if (dst == nullptr || n_prev <= 0) return;
    const int take = std::min(n_prev, static_cast<int>(prev_span.size()));
    const int pad = n_prev - take;
    for (int i = 0; i < pad; ++i) dst[i] = -1;
    for (int i = 0; i < take; ++i) {
        dst[pad + i] = prev_span[prev_span.size() - static_cast<std::size_t>(take) +
                                 static_cast<std::size_t>(i)];
    }
}

int Qwen4Runtime::prefill_chunk_cap() const noexcept {
    if (state_ != nullptr && state_->prefill_chunk_cap > 0) return state_->prefill_chunk_cap;
    int cap = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, k_max_prefill_chunk));
    if (state_ != nullptr && state_->has_ple) {
        const int ple_cap = state_->prefill_ple_max_stage_tokens > 0
                                ? state_->prefill_ple_max_stage_tokens
                                : state_->ple_max_stage_tokens;
        if (ple_cap > 0) cap = std::min(cap, ple_cap);
    }
    return cap;
}

Qwen4Runtime::QuantAct Qwen4Runtime::prepare_prefill_act(
    nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
    std::initializer_list<const weights::Dense*> ws) const {
    QuantAct act{};
    if (x.rows < 64 || x.cols < 256 || (x.cols % 16) != 0) return act;
    const bool use_fp8 = cfg_.facts.has_fp8;
    const bool use_int8 = !use_fp8 && cfg_.facts.cc_major >= 8 &&
                          x.rows > kernels::dense::k_max_batched_decode_m && (x.cols % 32) == 0;
    if (!use_fp8 && !use_int8) return act;

    int eligible = 0;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        const bool ok = use_fp8 ? can_prefill_quant_dense(*w, x.rows)
                                : can_prefill_w8a8(*w, x.rows, cfg_.facts);
        if (ok) ++eligible;
    }
    if (eligible < 2) return act;

    act.rows = x.rows;
    act.cols = x.cols;
    act.is_fp8 = use_fp8;
    act.active = true;
    if (use_fp8) {
        const int m_pad = math::align_up(x.rows, 16);
        act.m_pad = m_pad;
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        act.data = x_fp8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8.data + static_cast<std::size_t>(x.rows) * x.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * x.cols, c.stream));
            }
        }
    } else {
        act.m_pad = x.rows;
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_scales = c.alloc<float>(x.rows, 1);
        act.data = x_i8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
    }
    return act;
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out,
                                   const QuantAct* prefill_act,
                                   bool* out_deferred_bf16) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                  cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (can_prefill_quant_dense(w, x.rows) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        auto w_fp8 = c.alloc<uint8_t>(n_pad, w.cols);
        auto w_scales = c.alloc<float>(n_pad, 1);
        nn::Tensor<uint8_t> x_fp8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_fp8_local = c.alloc<uint8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        const bool need_y_pad = (m_pad != x.rows) || (n_pad != w.rows);
        auto y_pad = (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, n_pad) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) {
            if (out_deferred_bf16 != nullptr) {
                auto fb_sc = c.scope();
                make_linear(w).forward(c, x, out);
            }
            return;
        }
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8_local.data,
                                             x_scales_local.data, c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8_local.data + static_cast<std::size_t>(x.rows) * w.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * w.cols, c.stream));
            }
        }
        kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
        if (n_pad != w.rows) {
            CUDA_CHECK(cudaMemsetAsync(
                w_fp8.data + static_cast<std::size_t>(w.rows) * w.cols, 0,
                static_cast<std::size_t>(n_pad - w.rows) * w.cols, c.stream));
            CUDA_CHECK(cudaMemsetAsync(w_scales.data + w.rows, 0,
                                       static_cast<std::size_t>(n_pad - w.rows) * sizeof(float),
                                       c.stream));
        }
        const bool ok = kernels::blas::fp8_gemm(
            x_q_ptr, w.cols, w_fp8.data, w.cols, y_pad.data, n_pad, false, m_pad, n_pad, w.cols,
            false, blas_ws.data, blas_ws.bytes, c.stream, cfg_.profile.precision.paths.prefill_gemm,
            cfg_.facts.sms);
        if (ok) {
            if (!need_y_pad && (w.rows % 8) == 0) {
                kernels::dense::scale_bf16_rows_cols(out.data, w.rows, x_s_ptr, w_scales.data,
                                                     x.rows, w.rows, c.stream);
            } else {
                kernels_q4::scale_bf16_unpad(y_pad.data, n_pad, out.data, w.rows, x_s_ptr,
                                             w_scales.data, x.rows, w.rows, c.stream);
            }
            return;
        }
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
        if (out_deferred_bf16 != nullptr && x.data == nullptr) {
            *out_deferred_bf16 = true;
            return;
        }
    } else if (can_prefill_w8a8(w, x.rows, cfg_.facts)) {
        auto sc = c.scope();
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             !prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->m_pad == x.rows && prefill_act->cols == w.cols;
        const bool direct_i8 = (w.format == weights::DenseFormat::int8 && w.row_map == nullptr);
        const bool unpack_direct_i8 = direct_i8 && x.rows >= 1024;
        const bool direct_q8 = (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr);
        nn::Tensor<int8_t> w_i8{};
        if (!direct_i8 || unpack_direct_i8) w_i8 = c.alloc<int8_t>(w.rows, w.cols);
        nn::Tensor<float> w_scales_buf{};
        if (!direct_i8) w_scales_buf = c.alloc<float>(w.rows, 1);
        nn::Tensor<int8_t> x_i8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_i8_local = c.alloc<int8_t>(x.rows, w.cols);
            x_scales_local = c.alloc<float>(x.rows, 1);
        }
        if (direct_i8) {
            if (unpack_direct_i8 && !c.is_measuring()) {
                kernels::dense::unpack_int8_rows(w, w_i8.data, w.rows, c.stream);
            }
        } else if (direct_q8) {
            if (!c.is_measuring()) {
                kernels::dense::dequant_int8_rows(w, w_i8.data, w_scales_buf.data, w.rows,
                                                  c.stream);
            }
        } else {
            auto dq_sc = c.scope();
            auto w_bf16 = c.alloc<__nv_bfloat16>(w.rows, w.cols);
            if (!c.is_measuring()) {
                kernels::dense::dequant_rows(w, w_bf16.data, c.stream);
                kernels::dense::quantize_act_int8(w_bf16.data, 1, w.rows, w.rows, w.cols, w_i8.data,
                                                  w_scales_buf.data, c.stream);
            }
        }
        if (c.is_measuring()) return;
        const void* const w_i8_ptr = (direct_i8 && !unpack_direct_i8) ? w.data : w_i8.data;
        const float* const w_scales_ptr =
            direct_i8 ? static_cast<const float*>(w.scales) : w_scales_buf.data;
        const void* const x_i8_ptr = reuse_x ? prefill_act->data : x_i8_local.data;
        const float* const x_scales_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, w.cols, x_i8_local.data,
                                              x_scales_local.data, c.stream);
        }
        kernels::dense::w8a8_gemm(
            kernels::dense::W8A8Gemm{
                .x_i8 = x_i8_ptr,
                .ldx = w.cols,
                .w_i8 = w_i8_ptr,
                .ldw = w.cols,
                .x_scales = x_scales_ptr,
                .w_scales = w_scales_ptr,
                .y_bf16 = out.data,
                .ldy = w.rows,
                .m = x.rows,
                .n = w.rows,
                .k = w.cols,
                .w_sign_mag = direct_i8 && !unpack_direct_i8,
            },
            cfg_.facts, c.stream);
        return;
    }
    if (!c.is_measuring() && x.rows <= kernels::dense::k_max_batched_decode_m &&
        (w.format != weights::DenseFormat::bf16 || w.row_map != nullptr)) {
        perf::state().note(
            "dequant_fallback",
            "qwen4::run_linear_bf16 fell back to BF16 dequant_rows for batched decode");
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x,
                                                        const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out, prefill_act);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const QuantAct* prefill_act) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream);
        return;
    }
    run_linear_bf16(c, w, x, out, prefill_act);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(const StageState& st, int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw =
            weights_->stages[static_cast<std::size_t>(st.stage_idx)].layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : nlw.hc_attn.norm;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return weights_->stages[static_cast<std::size_t>(st.stage_idx)].hc_head.norm;
    }
    return nullptr;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(const StageState& st, int layer_idx, int end_layer,
                                          bool fuse_head_norm, int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw =
            weights_->stages[static_cast<std::size_t>(st.stage_idx)].layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return hc_down_is_dp4a(weights_->stages[static_cast<std::size_t>(st.stage_idx)].hc_head,
                               tokens);
    }
    return false;
}

bool Qwen4Runtime::can_use_hc_prefill(int tokens) const noexcept {
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    return tokens >= k_hc_prefill_min_tokens &&
           kernels_q4::supports_hc_read_prefill(model_.hidden, hc_count) && hc_lowrank == 256;
}

HcPrefillCache Qwen4Runtime::alloc_hc_prefill_cache(nn::Ctx& c, int tokens,
                                                    nn::Tensor<__nv_bfloat16> hc_norm) const {
    HcPrefillCache cache{};
    if (!can_use_hc_prefill(tokens)) return cache;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;
    cache.active = true;
    cache.tokens = tokens;
    cache.xn_bf16 = hc_norm.data;
    cache.rs = c.alloc<float>(tokens, hc_count).data;
    cache.inject_buf[0] = c.alloc<float>(tokens, hc_count).data;
    cache.inject_buf[1] = c.alloc<float>(tokens, hc_count).data;
    if (cfg_.facts.has_fp8) {
        cache.quant_mode = kernels_q4::HcPrefillQuant::fp8;
        cache.m_pad = math::align_up(tokens, 16);
    } else if (cfg_.facts.cc_major >= 8 && tokens > kernels::dense::k_max_batched_decode_m) {
        cache.quant_mode = kernels_q4::HcPrefillQuant::int8;
        cache.m_pad = tokens;
    } else {
        cache.quant_mode = kernels_q4::HcPrefillQuant::none;
        cache.m_pad = tokens;
    }
    if (cache.quant_mode != kernels_q4::HcPrefillQuant::none) {
        auto xq = c.alloc<uint8_t>(cache.m_pad, hc_dim);
        auto xs = c.alloc<float>(cache.m_pad, 1);
        cache.xq = xq.data;
        cache.xs = xs.data;
        if (!c.is_measuring() && cache.quant_mode == kernels_q4::HcPrefillQuant::fp8 &&
            cache.m_pad > tokens) {
            CUDA_CHECK(cudaMemsetAsync(
                xq.data + static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hc_dim), 0,
                static_cast<std::size_t>(cache.m_pad - tokens) * static_cast<std::size_t>(hc_dim),
                c.stream));
            CUDA_CHECK(cudaMemsetAsync(
                xs.data + tokens, 0,
                static_cast<std::size_t>(cache.m_pad - tokens) * sizeof(float), c.stream));
        }
    }
    return cache;
}

const HcWeights* Qwen4Runtime::next_layer_hc(const StageState& st, int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw =
            weights_->stages[static_cast<std::size_t>(st.stage_idx)]
                .layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : &nlw.hc_attn;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return &weights_->stages[static_cast<std::size_t>(st.stage_idx)].hc_head;
    }
    return nullptr;
}

void Qwen4Runtime::flush_pending_solo_gdn_fold() {
    if (state_ == nullptr || !state_->pending_gdn_fold.active) return;
    const PendingSoloGdnFold pf = state_->pending_gdn_fold;
    state_->pending_gdn_fold.active = false;
    if (pf.path_len <= 0 || state_->stages.size() != 1) return;
    StageState& st = state_->stages[0];
    const int ng = st.num_gdn();
    if (ng <= 0) return;
    const cuda::ScopedDevice guard(st.spec.device);
    const Stream s = st.stream.get();
    if (st.solo_flush_h2d_in_flight && st.solo_flush_h2d_done) {
        st.solo_flush_h2d_done.sync();
        st.solo_flush_h2d_in_flight = false;
    }
    const int n_nodes = std::clamp(pf.path_len, 1, k_max_solo_tree_nodes);
    std::memcpy(state_->host_flush_path_pinned, pf.path_nodes.data(),
                static_cast<std::size_t>(n_nodes) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_path_nodes, state_->host_flush_path_pinned,
                               static_cast<std::size_t>(n_nodes) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    st.solo_flush_h2d_done.record(s);
    st.solo_flush_h2d_in_flight = true;

    const auto sl_idx = static_cast<std::size_t>(pf.slot);
    const StageSlotState& ss = st.slots[sl_idx];
    const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
    const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
    const int gdn_ck = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k;
    const int qkv_dim = 2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd;
    const std::size_t conv_bytes = static_cast<std::size_t>(std::max(1, gdn_ck - 1)) *
                                   static_cast<std::size_t>(qkv_dim) * sizeof(float);
    if (pf.conv_bank == 1u) {
        const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
        for (int i = 0; i < ng; ++i) {
            const auto gi = static_cast<std::size_t>(
                gdn_index(st.gdn_layers[static_cast<std::size_t>(i)], iv));
            CUDA_CHECK(cudaMemcpyAsync(ss.gdn_conv[gi], st.solo_gdn_conv_alt[gi], conv_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
    }
    kernels::gdn::TreeReplayCommitParams p =
        st.gdn_tree_replay_params[static_cast<std::size_t>(pf.stash_bank)];
    p.rec_states_dev = st.d_slot_gdn_rec_ptrs[sl_idx];
    p.conv_states_dev = st.d_slot_gdn_conv_ptrs[sl_idx];
    p.max_nodes = std::max(pf.max_nodes, n_nodes);
    p.commit_conv = true;
    p.path_nodes_dev = st.dev_flush_path_nodes;
    p.path_len_dev = nullptr;
    p.path_len = n_nodes;
    kernels::gdn::commit_replay_tree(p, s);
}

void Qwen4Runtime::emit_solo_tree_compact_kv(const StageState& st, int slot, int max_nodes,
                                             const int32_t* path_nodes_dev,
                                             const int32_t* path_len_dev, Stream s) const {
    const int nf = st.num_full();
    if (nf <= 0 || max_nodes <= 1) return;
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const kernels::attn::GqaShape shape{
        .q_heads = local_model_.q_heads,
        .kv_heads = local_model_.kv_heads,
        .head_dim = local_model_.head_dim,
    };
    const StageSlotState& ss = st.slots[static_cast<std::size_t>(slot)];
    for (int base = 0; base < nf; base += kv::k_max_full_visits) {
        const int count = std::min(kv::k_max_full_visits, nf - base);
        kernels::attn::GqaCompactTreeKvMulti cmp{};
        cmp.format = state_->kv_fmt;
        cmp.pos0 = 0;
        cmp.pos_dev = st.dev_pos;
        cmp.path_nodes_dev = path_nodes_dev;
        cmp.path_len_dev = path_len_dev;
        cmp.max_nodes = max_nodes;
        cmp.layers = count;
        for (int i = 0; i < count; ++i) {
            const auto f = static_cast<std::size_t>(
                full_attn_index(st.full_layers[static_cast<std::size_t>(base + i)], iv));
            cmp.k_cache[i] = ss.kv_k[f];
            cmp.v_cache[i] = ss.kv_v[f];
            cmp.k_sink[i] = ss.kv_k_sink[f];
            cmp.v_sink[i] = ss.kv_v_sink[f];
            cmp.k_win[i] = ss.kv_k_win[f];
            cmp.v_win[i] = ss.kv_v_win[f];
        }
        cmp.shape = shape;
        kernels::attn::gqa_compact_tree_kv_multi(cmp, s);
    }
}

void Qwen4Runtime::commit_solo_tree_qsa_ple(int slot, int round_pos, int keep_len, int max_nodes,
                                            const int32_t* path_nodes_dev) {
    if (keep_len <= 0 || state_->stages.size() != 1) return;
    StageState& st = state_->stages[0];
    const cuda::ScopedDevice guard(st.spec.device);
    const Stream s = st.stream.get();
    const auto sl_idx = static_cast<std::size_t>(slot);
    const StageSlotState& ss = st.slots[sl_idx];
    const StageWeights& sw = weights_->stages[0];
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    const int nf = st.num_full();
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_kv = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int row_elems = idx_kv * idx_hd;

    auto emit_commit = [&](const int64_t* pos_dev_ptr, int64_t pos_host, int ple_max_nodes) {
        if (state_->has_ple && st.ple_conv_in_stash != nullptr && ss.ple_conv != nullptr) {
            kernels_q4::ple_dilated_conv1d_commit_tree(st.ple_conv_in_stash, ss.ple_conv, hc_dim,
                                                       path_nodes_dev, keep_len, nullptr, s,
                                                       ple_max_nodes);
        }
        if (nf > 0 && st.tree_k_idx_gathered != nullptr) {
            for (int i = 0; i < nf; ++i) {
                const int il = st.full_layers[static_cast<std::size_t>(i)];
                const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
                const auto f = static_cast<std::size_t>(full_attn_index(il, iv));
                if (st.tree_k_idx_stash[f] == nullptr) continue;
                kernels_q4::gather_tree_taps_bf16(
                    reinterpret_cast<const uint16_t*>(st.tree_k_idx_stash[f]),
                    reinterpret_cast<uint16_t*>(st.tree_k_idx_gathered), path_nodes_dev, keep_len,
                    nullptr, row_elems, s);
                kernels::attn::QsaIndexAppend app{};
                app.k_raw = st.tree_k_idx_gathered;
                app.k_norm_weight = lw.qsa.idx_k_norm;
                app.norm_eps = model_.rms_norm_eps;
                app.rotary_dim = rotary_dim;
                app.rope_theta = model_.rope_theta;
                app.head_dim = idx_hd;
                app.compress_ratio = ratio;
                app.tokens = keep_len;
                app.pos0 = pos_dev_ptr != nullptr ? 0 : pos_host;
                app.pos_dev = pos_dev_ptr;
                app.k_raw_tail = ss.qsa_k_tail[f];
                app.k_pool_fp8 = ss.qsa_k_pool[f];
                app.k_raw_tail_snap = nullptr;
                kernels::attn::qsa_index_append(app, s);
            }
        }
    };

    const bool can_graph = graphs_enabled_ && st.solo_qsa_commit_graphs != nullptr &&
                           st.dev_solo_tree != nullptr && st.dev_tree_verify != nullptr &&
                           path_nodes_dev == st.dev_tree_verify[0].accepted_path_nodes &&
                           keep_len <= k_max_solo_tree_nodes;
    if (can_graph) {
        const QsaTreeCommitKey ckey{.slot = slot, .keep_len = keep_len};
        const auto r = model::capture_or_replay(*st.solo_qsa_commit_graphs, ckey, s, [&] {
            emit_commit(&st.dev_solo_tree->args.commit_pos0, 0, k_max_solo_tree_nodes);
        });
        if (r.status == model::GraphReplay::fallback) {
            perf::state().note("qsa_tree_commit_graph_fallback",
                               r.error ? r.error : "capture_fallback");
            emit_commit(nullptr, round_pos, std::max(max_nodes, keep_len));
        }
    } else {
        emit_commit(nullptr, round_pos, std::max(max_nodes, keep_len));
    }
}

void Qwen4Runtime::stage_ple_async(std::span<const int32_t> tokens,
                                   std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    state_->ple_row_ids.resize(n_rows);
    hash_tokens(pp, tokens, prev_tokens, state_->ple_row_ids);

    const std::size_t slot = static_cast<std::size_t>(state_->ple_ring_slot);
    state_->ple_ring_slot ^= 1;
    for (StageState& st : state_->stages) {
        if (!st.front || !st.ple_host_in_flight[slot]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        st.ple_host_done[slot].sync();
        st.ple_host_in_flight[slot] = false;
    }
    std::byte* host_dst = state_->ple_host_ring[slot].data();
    weights_->ple_table.gather_rows_raw(state_->ple_row_ids, host_dst);

    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    for (StageState& st : state_->stages) {
        if (!st.front) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        if (st.ple_dev_in_use) {
            st.ple_consumed_event.wait(st.ple_copy_stream.get());
            st.ple_dev_in_use = false;
        }
        st.ple_dev_raw.copy_from_host_async(host_dst, copy_bytes, st.ple_copy_stream.get());
        st.ple_ready_event.record(st.ple_copy_stream.get());
        st.ple_host_done[slot].record(st.ple_copy_stream.get());
        st.ple_host_in_flight[slot] = true;
    }
}

void Qwen4Runtime::submit_ple_prefetch(int pref_slot, std::span<const int32_t> tokens,
                                       std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    SEPPIA_CHECK(pref_slot == 0 || pref_slot == 1, "qwen4::submit_ple_prefetch: invalid slot");
    const auto su = static_cast<std::size_t>(pref_slot);
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->prefill_ple_max_stage_tokens,
                 "qwen4: prefill PLE token chunk exceeds staging capacity");
    for (StageState& st : state_->stages) {
        if (!st.front || !st.prefill_ple_host_in_flight[su]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        st.prefill_ple_host_done[su].sync();
        st.prefill_ple_host_in_flight[su] = false;
    }
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    std::vector<int32_t> row_ids(n_rows);
    hash_tokens(pp, tokens, prev_tokens, row_ids);
    state_->ple_prefetch.submit(PlePrefetchJob{
        .slot = pref_slot,
        .table = &weights_->ple_table,
        .row_ids = std::move(row_ids),
        .host_dst = state_->prefill_ple_ring[su].data(),
        .before_gather = {},
        .after_gather = {},
    });
}

void Qwen4Runtime::finish_ple_prefetch_h2d(int pref_slot, int n_tokens) {
    if (!state_->has_ple || n_tokens <= 0) return;
    SEPPIA_CHECK(pref_slot == 0 || pref_slot == 1,
                 "qwen4::finish_ple_prefetch_h2d: invalid slot");
    const auto su = static_cast<std::size_t>(pref_slot);
    state_->ple_prefetch.wait_slot(pref_slot);
    const PleParams& pp = weights_->ple_table.params();
    const std::size_t copy_bytes =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(pp.n_heads) *
        state_->ple_row_bytes;
    const std::byte* const host_src = state_->prefill_ple_ring[su].data();
    for (StageState& st : state_->stages) {
        if (!st.front || !st.prefill_ple_dev_raw[su]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        if (st.prefill_ple_dev_in_use[su]) {
            st.prefill_ple_consumed_event[su].wait(st.ple_copy_stream.get());
            st.prefill_ple_dev_in_use[su] = false;
        }
        st.prefill_ple_dev_raw[su].copy_from_host_async(host_src, copy_bytes,
                                                        st.ple_copy_stream.get());
        st.prefill_ple_ready_event[su].record(st.ple_copy_stream.get());
        st.prefill_ple_host_done[su].record(st.ple_copy_stream.get());
        st.prefill_ple_host_in_flight[su] = true;
    }
}

void Qwen4Runtime::stage_ple_batch_async(int b_bucket, int m_stride,
                                         const BatchInputStageSlot& batch_slot) {
    if (!state_->has_ple || b_bucket <= 0 || m_stride <= 0) return;
    SEPPIA_CHECK(b_bucket <= kernels_q4::k_max_batch && m_stride <= k_max_decode_m,
                 "qwen4::stage_ple_batch_async: batch shape out of range");
    const int total_tokens = b_bucket * m_stride;
    SEPPIA_CHECK(total_tokens <= state_->ple_max_stage_tokens,
                 "qwen4::stage_ple_batch_async: exceeds PLE staging capacity");
    const PleParams& pp = weights_->ple_table.params();
    const std::size_t heads = static_cast<std::size_t>(pp.n_heads);
    const std::size_t per_tok_bytes = heads * state_->ple_row_bytes;
    const std::size_t total_rows = static_cast<std::size_t>(total_tokens) * heads;
    state_->ple_row_ids.resize(total_rows);

    const std::size_t slot = static_cast<std::size_t>(state_->ple_ring_slot);
    state_->ple_ring_slot ^= 1;
    for (StageState& st : state_->stages) {
        if (!st.front || !st.ple_host_in_flight[slot]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        st.ple_host_done[slot].sync();
        st.ple_host_in_flight[slot] = false;
    }
    std::byte* const host_dst = state_->ple_host_ring[slot].data();
    const int max_prev = std::max(0, pp.ngram_size - 1);

    for (int b = 0; b < b_bucket; ++b) {
        const kernels_q4::Qwen4BatchLaneDesc& lane = batch_slot.q4_lanes[b];
        const int m_valid = lane.active ? std::clamp(lane.m_valid, 0, m_stride) : 0;
        std::byte* const lane_dst =
            host_dst + static_cast<std::size_t>(b * m_stride) * per_tok_bytes;
        if (m_valid > 0) {
            SEPPIA_CHECK(lane.phys_slot >= 0 &&
                             static_cast<std::size_t>(lane.phys_slot) < state_->slots.size(),
                         "qwen4::stage_ple_batch_async: invalid phys_slot");
            const SlotState& ss = state_->slots[static_cast<std::size_t>(lane.phys_slot)];
            const int prev_len =
                std::clamp(ss.prev_tokens_len, 0, static_cast<int>(ss.prev_tokens.size()));
            std::span<const int32_t> prev_span{};
            if (prev_len > 0) {
                const int take = std::min(max_prev, prev_len);
                prev_span = std::span<const int32_t>(ss.prev_tokens.data() + (prev_len - take),
                                                     static_cast<std::size_t>(take));
            } else if (!ss.token_history.empty()) {
                const int hist_len = static_cast<int>(ss.token_history.size());
                const int take = std::min(max_prev, hist_len);
                prev_span = std::span<const int32_t>(ss.token_history.data() + (hist_len - take),
                                                     static_cast<std::size_t>(take));
            }
            const std::span<const int32_t> lane_toks(batch_slot.tokens + b * m_stride,
                                                     static_cast<std::size_t>(m_valid));
            const std::span<int32_t> lane_ids(
                state_->ple_row_ids.data() + static_cast<std::size_t>(b * m_stride) * heads,
                static_cast<std::size_t>(m_valid) * heads);
            hash_tokens(pp, lane_toks, prev_span, lane_ids);
            weights_->ple_table.gather_rows_raw(lane_ids, lane_dst);
        }
        if (m_valid < m_stride) {
            std::memset(lane_dst + static_cast<std::size_t>(m_valid) * per_tok_bytes, 0,
                        static_cast<std::size_t>(m_stride - m_valid) * per_tok_bytes);
        }
    }

    const std::size_t copy_bytes = static_cast<std::size_t>(total_tokens) * per_tok_bytes;
    for (StageState& st : state_->stages) {
        if (!st.front) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        if (st.ple_dev_in_use) {
            st.ple_consumed_event.wait(st.ple_copy_stream.get());
            st.ple_dev_in_use = false;
        }
        st.ple_dev_raw.copy_from_host_async(host_dst, copy_bytes, st.ple_copy_stream.get());
        st.ple_ready_event.record(st.ple_copy_stream.get());
        st.ple_host_done[slot].record(st.ple_copy_stream.get());
        st.ple_host_in_flight[slot] = true;
    }
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->max_decode_rows &&
                     n_tokens <= kernels::dense::k_max_batched_decode_m,
                 "qwen4: host embed stage exceeds max_decode_rows");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
    }
    if (n_tokens == 1) {
        const std::byte* const row_src = base + static_cast<std::size_t>(tokens[0]) * rb;
        for (const StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            CUDA_CHECK(cudaMemcpyAsync(st.dev_embed_stage, row_src, rb, cudaMemcpyHostToDevice,
                                       st.stream.get()));
        }
        return;
    }

    struct HostEmbedRingSlot {
        cuda::PinnedHost buf;
        std::array<cuda::Event, k_max_stages> done{};
        std::array<int, k_max_stages> dev{};
        std::array<bool, k_max_stages> in_flight{};
        int count = 0;
    };
    struct HostEmbedRing {
        std::mutex mu;
        std::array<HostEmbedRingSlot, k_input_stage_slots> slots{};
        std::size_t next = 0;
    };
    static HostEmbedRing* const ring = new HostEmbedRing();

    const std::size_t copy_bytes = static_cast<std::size_t>(n_tokens) * rb;
    const std::size_t cap_bytes =
        static_cast<std::size_t>(kernels::dense::k_max_batched_decode_m) * rb;
    std::lock_guard<std::mutex> lock(ring->mu);
    HostEmbedRingSlot& slot = ring->slots[ring->next];
    ring->next = (ring->next + 1) % k_input_stage_slots;

    for (int k = 0; k < slot.count; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        if (!slot.in_flight[ku]) continue;
        const cuda::ScopedDevice guard(slot.dev[ku]);
        slot.done[ku].sync();
        slot.in_flight[ku] = false;
    }
    slot.count = 0;

    if (slot.buf.bytes() < cap_bytes) {
        const cuda::ScopedDevice guard(state_->front().spec.device);
        auto pinned = cuda::try_pin(cap_bytes);
        if (!pinned) {
            perf::state().note("pageable_h2d", "host embedding staging buffer unpinned");
        }
        slot.buf = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(cap_bytes);
    }
    std::byte* const dst = slot.buf.data();
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        std::memcpy(dst + static_cast<std::size_t>(i) * rb,
                    base + static_cast<std::size_t>(id) * rb, rb);
    }
    for (const StageState& st : state_->stages) {
        if (!st.front) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        CUDA_CHECK(cudaMemcpyAsync(st.dev_embed_stage, dst, copy_bytes, cudaMemcpyHostToDevice,
                                   st.stream.get()));
        if (slot.count < k_max_stages) {
            const auto ku = static_cast<std::size_t>(slot.count++);
            if (!slot.done[ku] || slot.dev[ku] != st.spec.device) {
                slot.done[ku] = cuda::Event::create();
                slot.dev[ku] = st.spec.device;
            }
            slot.done[ku].record(st.stream.get());
            slot.in_flight[ku] = true;
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready,
                                                   const StageState* st,
                                                   HcPrefillCache* hc_cache) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    if (hc_cache != nullptr && hc_cache->active && tokens == hc_cache->tokens) {
        const HcNextPlan plan = plan_hc_next_read(&hc, inject_out != nullptr, tokens, hidden,
                                                  hc_count, hc_lowrank, hc_cache->quant_mode,
                                                  cfg_.facts);
        const bool need_read =
            !hc_cache->has_valid_read ||
            (inject_out != nullptr && plan.fuse_inject && !hc_cache->has_inject) ||
            (plan.need_xn_bf16 && !hc_cache->has_xn_bf16) ||
            (plan.quant != kernels_q4::HcPrefillQuant::none && hc_cache->ready_quant != plan.quant);
        if (need_read) {
            if (!c.is_measuring()) {
                kernels_q4::HcReadPrefillArgs ra{};
                ra.hc_state_ro = hc_state.data;
                ra.tokens = tokens;
                ra.hidden = hidden;
                ra.hc_count = hc_count;
                ra.eps = model_.rms_norm_eps;
                ra.next_norm_w = hc.norm;
                ra.rs_out = hc_cache->rs;
                ra.xn_bf16_out = plan.need_xn_bf16 ? hc_cache->xn_bf16 : nullptr;
                ra.xq_out = (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xq : nullptr;
                ra.xs_out = (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xs : nullptr;
                ra.quant_mode = plan.quant;
                if (inject_out != nullptr && plan.fuse_inject) {
                    ra.next_inject = plan.inject_w;
                    ra.next_inject_out = inject_out;
                }
                kernels_q4::hc_read_prefill(ra, c.stream);
            }
            hc_cache->has_valid_read = true;
            hc_cache->has_xn_bf16 = plan.need_xn_bf16;
            hc_cache->has_inject = (inject_out != nullptr && plan.fuse_inject);
            hc_cache->ready_quant = plan.quant;
        }

        const bool inject_ready = (inject_out != nullptr && hc_cache->has_inject);
        weights::Dense down_w{};
        bool merged_inj_in_raw = false;
        if (hc.has_merged_down_inject()) {
            weights::Dense down_only{};
            weights::Dense inj_only{};
            const bool sliced =
                slice_hc_down_inject(hc.down_inject, hc_lowrank, hc_count, down_only, inj_only);
            if (sliced && (inject_ready || inject_out == nullptr)) {
                down_w = down_only;
            } else {
                down_w = hc.down_inject;
                merged_inj_in_raw = (inject_out != nullptr);
            }
        } else {
            down_w = hc.down;
        }

        QuantAct qx_hc{};
        if (hc_cache->ready_quant != kernels_q4::HcPrefillQuant::none && hc_cache->xq != nullptr &&
            hc_cache->xs != nullptr) {
            qx_hc = QuantAct{
                hc_cache->xq,
                hc_cache->xs,
                tokens,
                hc_cache->m_pad,
                hc_dim,
                hc_cache->ready_quant == kernels_q4::HcPrefillQuant::fp8,
                true,
            };
        }
        nn::Tensor<const __nv_bfloat16> xn_view{
            hc_cache->has_xn_bf16 ? hc_cache->xn_bf16 : nullptr, tokens, hc_dim};
        auto raw_lo = c.alloc<__nv_bfloat16>(tokens, down_w.rows);
        bool need_bf16_fallback = false;
        run_linear_bf16(c, down_w, xn_view, raw_lo, qx_hc.valid() ? &qx_hc : nullptr,
                        !hc_cache->has_xn_bf16 ? &need_bf16_fallback : nullptr);
        if (need_bf16_fallback && !c.is_measuring()) {
            kernels_q4::grouped_rms_norm_bf16(hc_state.data, hc.norm, hc_cache->xn_bf16, tokens,
                                              hc_count, hidden, model_.rms_norm_eps, c.stream);
            hc_cache->has_xn_bf16 = true;
            xn_view = {hc_cache->xn_bf16, tokens, hc_dim};
            make_linear(down_w).forward(c, xn_view, raw_lo);
        }

        const bool can_up_fuse =
            kernels_q4::supports_hc_up_pre_mix_prefill(hc.up, hidden, hc_count, hc_lowrank,
                                                       cfg_.facts) &&
            (inject_ready || inject_out == nullptr || hc.has_merged_down_inject());
        if (can_up_fuse) {
            if (hc.up.format == weights::DenseFormat::bf16) {
                auto lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
                if (!c.is_measuring()) {
                    kernels_q4::hc_silu_div_and_inject(
                        raw_lo.data, nullptr, lo.data, merged_inj_in_raw ? inject_out : nullptr,
                        tokens, hc_lowrank, hc_count, merged_inj_in_raw, c.stream);
                    kernels_q4::hc_up_pre_mix_prefill(
                        lo.data, nullptr, hc.up, hc_state.data, hc_cache->rs, hc.norm, mixed.data,
                        tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps, tap_slot,
                        false);
                }
            } else {
                const bool is_fp8 = (hc.up.format == weights::DenseFormat::fp8);
                auto lo_q = c.alloc<uint8_t>(tokens, hc_lowrank);
                auto lo_s = c.alloc<float>(tokens, 1);
                if (!c.is_measuring()) {
                    kernels_q4::hc_silu_div_quant(
                        raw_lo.data, raw_lo.cols, lo_q.data, lo_s.data,
                        merged_inj_in_raw ? inject_out : nullptr, tokens, hc_lowrank, hc_count,
                        merged_inj_in_raw, is_fp8, c.stream);
                    kernels_q4::hc_up_pre_mix_prefill(
                        lo_q.data, lo_s.data, hc.up, hc_state.data, hc_cache->rs, hc.norm,
                        mixed.data, tokens, hidden, hc_count, hc_lowrank, c.stream, taps, num_taps,
                        tap_slot, !is_fp8);
                }
            }
            return mixed;
        }

        if (!hc_cache->has_xn_bf16 && !c.is_measuring()) {
            kernels_q4::grouped_rms_norm_bf16(hc_state.data, hc.norm, hc_cache->xn_bf16, tokens,
                                              hc_count, hidden, model_.rms_norm_eps, c.stream);
            hc_cache->has_xn_bf16 = true;
            xn_view = {hc_cache->xn_bf16, tokens, hc_dim};
        }
        auto lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        nn::Tensor<__nv_bfloat16> raw_inj{};
        if (!hc.has_merged_down_inject() && inject_out != nullptr && !inject_ready &&
            hc.inject.data != nullptr) {
            raw_inj = run_linear_bf16(c, hc.inject, xn_view, qx_hc.valid() ? &qx_hc : nullptr);
        }
        if (!c.is_measuring()) {
            kernels_q4::hc_silu_div_and_inject(
                raw_lo.data, raw_inj.data, lo.data,
                (merged_inj_in_raw || raw_inj.data != nullptr) ? inject_out : nullptr, tokens,
                hc_lowrank, hc_count, merged_inj_in_raw, c.stream);
        }
        auto gate = run_linear_bf16(c, hc.up, lo);
        if (!c.is_measuring()) {
            kernels_q4::hc_pre_mix(xn_view.data, gate.data, mixed.data, tokens, hidden, hc_count,
                                   c.stream, taps, num_taps, tap_slot);
        }
        return mixed;
    }

    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    if (pre_normed.rows == 0) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        if (!c.is_measuring()) {
            kernels_q4::grouped_rms_norm_bf16(hc_state.data, hc.norm, xn_buf.data, tokens, hc_count,
                                              hidden, model_.rms_norm_eps, c.stream);
        }
        xn = xn_buf;
    }

    auto lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
    bool lo_q8 = false;
    const bool want_lo_q8 = !c.is_measuring() && kernels::dense::can_prepare_q8_1(hc.up, tokens);
    const kernels::dense::Q8Scratch q8 =
        (want_lo_q8 || (emit_x_q8 && !c.is_measuring())) ? kernels::dense::q8_1_scratch(c.stream)
                                                         : kernels::dense::Q8Scratch{};
    const bool evict_first =
        (cfg_.profile.precision.paths.l2_hints == gpu::L2HintMode::evict_first) &&
        cfg_.facts.has_l2_evict_first;

    float* const hc_partial = st ? st->hc_split_partial : nullptr;
    uint32_t* const hc_done = st ? st->hc_split_done : nullptr;
    bool fused_down = false;
    if (!c.is_measuring() && !want_lo_q8 && tokens <= kernels::dense::k_max_batched_decode_m) {
        if (hc.has_merged_down_inject()) {
            fused_down = kernels_q4::hc_down_inject_silu_int8(
                hc.down_inject, xn.data, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                evict_first, hc_partial, hc_done, c.stream);
        } else if (inject_out == nullptr) {
            fused_down = kernels_q4::hc_down_inject_silu_int8(
                hc.down, xn.data, lo.data, nullptr, tokens, hc_lowrank, hc_count, false,
                evict_first, hc_partial, hc_done, c.stream);
        }
    }
    if (!fused_down) {
        if (hc.has_merged_down_inject()) {
            auto raw = run_linear_bf16_prepared(c, hc.down_inject, xn, q8_xn);
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw.data, nullptr, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                    c.stream, want_lo_q8 ? q8.qs : nullptr, want_lo_q8 ? q8.ds : nullptr);
            }
        } else {
            if (!q8_xn && inject_out != nullptr && hc.inject.data != nullptr) {
                q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
            }
            const QuantAct qx_hc =
                (inject_out != nullptr && hc.inject.data != nullptr)
                    ? prepare_prefill_act(c, xn, {&hc.down, &hc.inject})
                    : QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, hc.down, xn, q8_xn, &qx_hc);
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (inject_out != nullptr && hc.inject.data != nullptr) {
                raw_inj = run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc);
            }
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    false, c.stream, want_lo_q8 ? q8.qs : nullptr, want_lo_q8 ? q8.ds : nullptr);
            }
        }
    }

    bool fused_up = false;
    if (!c.is_measuring() && tokens <= kernels::dense::k_max_batched_decode_m) {
        const bool want_q8 = emit_x_q8 && ((hidden & 255) == 0) && (q8.qs != nullptr) &&
                             (q8.ds != nullptr);
        fused_up = kernels_q4::hc_up_pre_mix_int8(
            hc.up, lo.data, xn.data, mixed.data, tokens, hidden, hc_count, evict_first, c.stream,
            taps, num_taps, tap_slot, want_q8 ? q8.qs : nullptr, want_q8 ? q8.ds : nullptr);
        if (fused_up) x_q8_ready = want_q8;
    }
    if (!fused_up) {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8);
        if (!c.is_measuring()) {
            x_q8_ready = kernels_q4::hc_pre_mix(
                xn.data, gate.data, mixed.data, tokens, hidden, hc_count, c.stream, taps, num_taps,
                tap_slot, emit_x_q8 ? q8.qs : nullptr, emit_x_q8 ? q8.ds : nullptr);
        }
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const StageState& st, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens, bool is_prefill,
                                 bool record_snapshots, int b_bucket, int m_stride, int slot,
                                 int prefill_ple_slot, const int32_t* uva_tok_dev,
                                 const int32_t* uva_prev_dev, __nv_bfloat16* wide_xnorm_stash,
                                 const TreeRunCtx* tree) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const bool tree_active = (tree != nullptr && tree->active && !is_prefill);

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        const bool use_uva_now = has_ple_uva() && (!is_prefill || uva_tok_dev != nullptr);
        if (use_uva_now) {
            const weights::Storage pst = weights_->ple_table.storage();
            if (!is_prefill && b_bucket >= 1) {
                SEPPIA_CHECK(tokens == b_bucket * m_stride && st.dev_batch_input != nullptr,
                             "qwen4::run_ple_layer: invalid batched UVA PLE input");
                kernels_q4::ple_uva_gather_dequant_slots(
                    pst, weights_->ple_uva_dev_ptr, weights_->ple_dev_params,
                    st.dev_batch_input->tokens, st.dev_batch_input->ple_prev, k_max_ple_ngram,
                    st.dev_batch_input->q4_lanes, b_bucket, m_stride, ple_emb.data, c.stream,
                    false, tree_active ? tree->parents_i8_dev : nullptr,
                    tree_active ? tree->tree_stride : 0);
            } else if (!is_prefill) {
                const int32_t* const tok_ptr =
                    (tree_active && tree->tokens_dev != nullptr) ? tree->tokens_dev : st.dev_tokens;
                kernels_q4::ple_uva_gather_dequant(
                    pst, weights_->ple_uva_dev_ptr, weights_->ple_dev_params, tok_ptr,
                    st.dev_ple_prev, tree_active ? tree->parents_i8_dev : nullptr, tokens,
                    ple_emb.data, c.stream);
            } else {
                kernels_q4::ple_uva_gather_dequant(
                    pst, weights_->ple_uva_dev_ptr, weights_->ple_dev_params, uva_tok_dev,
                    uva_prev_dev, nullptr, tokens, ple_emb.data, c.stream);
            }
        } else {
            const void* raw_ple = st.ple_dev_raw.data();
            if (prefill_ple_slot >= 0 && prefill_ple_slot < 2 &&
                st.prefill_ple_dev_raw[static_cast<std::size_t>(prefill_ple_slot)]) {
                raw_ple = st.prefill_ple_dev_raw[static_cast<std::size_t>(prefill_ple_slot)].data();
            }
            const weights::Storage pst = weights_->ple_table.storage();
            if (const auto dfmt = ple_storage_to_dense(pst); dfmt.has_value()) {
                weights::Dense raw_d{raw_ple,             nullptr,     nullptr, nullptr,
                                     tokens * pp.n_heads, pp.head_dim, 0,       *dfmt};
                kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
            } else {
                kernels_q4::dequant_ple_scalar(raw_ple, pst, weights_->ple_table.fp8_scale(),
                                               tokens * pp.embed_dim, ple_emb.data, c.stream);
            }
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);

    if (!c.is_measuring()) {
        const bool verify_stage = record_snapshots && !is_prefill;
        const bool wide_ro = (wide_xnorm_stash != nullptr);
        kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count,
                                          hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count,
                                   hidden, c.stream);
        kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        if (wide_ro) {
            CUDA_CHECK(cudaMemcpyAsync(
                wide_xnorm_stash, gated_norm.data,
                static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hc_dim) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
        }
        const bool batched = !is_prefill && b_bucket >= 1;
        if (tree_active && batched) {
            SEPPIA_CHECK(tokens == b_bucket * m_stride && st.d_ple_conv_states != nullptr &&
                             st.dev_batch_input != nullptr && st.ple_conv_in_stash != nullptr &&
                             tree->parents_i8_dev != nullptr,
                         "qwen4::run_ple_layer: invalid batched tree PLE state");
            kernels_q4::ple_dilated_conv1d_tree_batched(
                gated_norm.data, gated.data, lw.ple.conv_w, st.d_ple_conv_states, hc_state.data,
                st.ple_conv_in_stash, st.dev_batch_input->q4_lanes, tree->parents_i8_dev,
                tree->tree_stride, b_bucket, m_stride, hc_dim, pp.conv_k, pp.ngram_size, c.stream);
        } else if (tree_active) {
            const bool use_slot =
                slot >= 0 && static_cast<std::size_t>(slot) < st.slots.size() &&
                st.slots[static_cast<std::size_t>(slot)].ple_conv != nullptr;
            SEPPIA_CHECK((use_slot || slot == 0) && st.ple_conv_in_stash != nullptr &&
                             tree->parents_i8_dev != nullptr,
                         "qwen4::run_ple_layer: invalid solo tree PLE state");
            float* const ple_conv =
                use_slot ? st.slots[static_cast<std::size_t>(slot)].ple_conv : st.ple_conv;
            kernels_q4::ple_dilated_conv1d_tree(
                gated_norm.data, gated.data, lw.ple.conv_w, ple_conv, hc_state.data,
                st.ple_conv_in_stash, tree->parents_i8_dev, tokens, hc_dim, pp.conv_k,
                pp.ngram_size, c.stream);
        } else if (batched) {
            SEPPIA_CHECK(tokens == b_bucket * m_stride &&
                             st.d_ple_conv_states != nullptr && st.dev_batch_input != nullptr &&
                             (!verify_stage || st.d_ple_conv_snaps != nullptr),
                         "qwen4::run_ple_layer: invalid batched PLE state");
            kernels_q4::ple_dilated_conv1d_batched(
                gated_norm.data, gated.data, lw.ple.conv_w, st.d_ple_conv_states,
                verify_stage ? st.d_ple_conv_snaps : nullptr, hc_state.data,
                st.dev_batch_input->q4_lanes, b_bucket, m_stride, hc_dim, pp.conv_k,
                pp.ngram_size, verify_stage, c.stream);
        } else {
            const bool use_slot =
                slot >= 0 && static_cast<std::size_t>(slot) < st.slots.size() &&
                st.slots[static_cast<std::size_t>(slot)].ple_conv != nullptr;
            SEPPIA_CHECK(use_slot || slot == 0, "qwen4::run_ple_layer: invalid slot");
            float* const ple_conv =
                use_slot ? st.slots[static_cast<std::size_t>(slot)].ple_conv : st.ple_conv;
            float* const ple_conv_snap =
                use_slot ? st.slots[static_cast<std::size_t>(slot)].ple_conv_snap
                         : st.ple_conv_snap;
            if (verify_stage) {
                SEPPIA_CHECK(ple_conv_snap != nullptr,
                             "qwen4::run_ple_layer: missing ple_conv_snap");
            }
            kernels_q4::ple_dilated_conv1d_silu_add(
                gated_norm.data, gated.data, lw.ple.conv_w, ple_conv,
                (verify_stage || wide_ro) ? nullptr : ple_conv, hc_state.data, tokens, hc_dim,
                pp.conv_k, pp.ngram_size, c.stream, verify_stage ? ple_conv_snap : nullptr,
                (verify_stage || wide_ro) ? 0 : -1);
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(nn::Ctx& c, const StageState& st,
                                                      const LayerWeights& lw, int gdn_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, bool is_prefill,
                                                      bool record_snapshots, int b_bucket,
                                                      int m_stride, int slot,
                                                      __nv_bfloat16* wide_qkv_stash,
                                                      __nv_bfloat16* wide_ba_stash,
                                                      const TreeRunCtx* tree) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const kernels::gdn::Shape shape{
        .k_heads = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads,
        .v_heads = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads,
        .head_dim = local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim,
        .conv_k = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = lw.gdn.head_map,
        .persist_state_l2 = st.l2_persist_partition.active(),
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                          lw.gdn.ba.data ? nullptr : &lw.gdn.a});

    const QuantAct qx_gdn =
        is_prefill ? prepare_prefill_act(c, x,
                                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                                          lw.gdn.ba.data ? nullptr : &lw.gdn.a})
                   : QuantAct{};

    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    if (merged_qkvz) {
        auto qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = qkv_dim + val_dim;
        z_stride = qkv_dim + val_dim;
    } else {
        auto qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn);
        auto z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn);
        qkv_in = qkv.data;
        z_in = z.data;
    }

    const bool batched = !is_prefill && b_bucket >= 1;
    const bool tree_active = (tree != nullptr && tree->active && !is_prefill);
    const bool verify_stage = record_snapshots && !is_prefill && !c.is_measuring();
    const bool wide_verify = (wide_qkv_stash != nullptr && wide_ba_stash != nullptr);
    const auto gi = static_cast<std::size_t>(gdn_idx);
    const auto stash_bank = static_cast<std::size_t>(tree_active ? tree->gdn_stash_bank : 0u);
    const bool use_slot =
        !c.is_measuring() && !batched && slot >= 0 &&
        static_cast<std::size_t>(slot) < st.slots.size() &&
        gi < st.slots[static_cast<std::size_t>(slot)].gdn_conv.size() &&
        st.slots[static_cast<std::size_t>(slot)].gdn_conv[gi] != nullptr;
    if (!c.is_measuring() && !batched) {
        SEPPIA_CHECK(use_slot || (slot == 0 && gi < st.gdn_conv.size() && gi < st.gdn_rec.size()),
                     "qwen4::run_gdn_layer: invalid slot");
    }
    float* const conv_s =
        (!c.is_measuring() && !batched)
            ? (use_slot ? st.slots[static_cast<std::size_t>(slot)].gdn_conv[gi] : st.gdn_conv[gi])
            : nullptr;
    float* const rec_s =
        (!c.is_measuring() && !batched)
            ? (use_slot ? st.slots[static_cast<std::size_t>(slot)].gdn_rec[gi] : st.gdn_rec[gi])
            : nullptr;
    float* const raw_conv_snap =
        (!c.is_measuring() && !batched)
            ? (use_slot ? (gi < st.slots[static_cast<std::size_t>(slot)].gdn_conv_snap.size()
                               ? st.slots[static_cast<std::size_t>(slot)].gdn_conv_snap[gi]
                               : nullptr)
                        : (gi < st.gdn_conv_snap.size() ? st.gdn_conv_snap[gi] : nullptr))
            : nullptr;
    float* const conv_snap = verify_stage ? raw_conv_snap : nullptr;
    __nv_bfloat16* const ver_conv_out_ptr =
        (!c.is_measuring() && verify_stage)
            ? (tree_active ? st.gdn_ver_conv_out_bank[stash_bank][gi] : st.gdn_ver_conv_out[gi])
            : nullptr;
    __nv_bfloat16* const ver_conv_in_ptr =
        (!c.is_measuring() && verify_stage && tree_active)
            ? st.gdn_ver_conv_in_bank[stash_bank][gi]
            : nullptr;
    __nv_bfloat16* const ver_ba_ptr =
        (!c.is_measuring() && verify_stage)
            ? (tree_active ? st.gdn_ver_ba_bank[stash_bank][gi] : st.gdn_ver_ba[gi])
            : nullptr;
    const int ver_ba_max_rows =
        tree_active ? st.gdn_ver_ba_max_rows[stash_bank] : state_->max_decode_rows;

    if (verify_stage) {
        SEPPIA_CHECK(tokens <= state_->max_decode_rows &&
                         tokens <= kernels::dense::k_max_batched_decode_m &&
                         ver_conv_out_ptr != nullptr && ver_ba_ptr != nullptr &&
                         (!tree_active || ver_conv_in_ptr != nullptr) &&
                         (batched || tree_active || conv_snap != nullptr),
                     "qwen4::run_gdn_layer: missing verify replay buffers");
    }

    const bool merged_ba = (lw.gdn.ba.data != nullptr);
    nn::Tensor<__nv_bfloat16> ba{};
    nn::Tensor<__nv_bfloat16> b{};
    nn::Tensor<__nv_bfloat16> a{};
    if (merged_ba) {
        if (verify_stage) {
            ba = {ver_ba_ptr, tokens, 2 * shape.v_heads};
            run_linear_bf16_prepared(c, lw.gdn.ba, x, ba, q8_x, &qx_gdn);
        } else {
            ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
        }
        if (tokens == 1) {
            b = {ba.data, 1, shape.v_heads};
            a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
        }
    } else {
        if (verify_stage) {
            const std::size_t a_off = gdn_ver_ba_a_offset(shape.v_heads, ver_ba_max_rows);
            b = {ver_ba_ptr, tokens, shape.v_heads};
            a = {ver_ba_ptr + a_off, tokens, shape.v_heads};
            run_linear_bf16_prepared(c, lw.gdn.b, x, b, q8_x, &qx_gdn);
            run_linear_bf16_prepared(c, lw.gdn.a, x, a, q8_x, &qx_gdn);
        } else {
            b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
            a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
        }
    }

    const __nv_bfloat16* const a_ptr =
        (merged_ba && tokens > 1) ? (ba.data ? ba.data + shape.v_heads : nullptr) : a.data;
    const __nv_bfloat16* const b_ptr = (merged_ba && tokens > 1) ? ba.data : b.data;
    const int ba_stride = (merged_ba && tokens > 1) ? (2 * shape.v_heads) : shape.v_heads;

    if (wide_verify && !c.is_measuring()) {
        const std::size_t qkv_row_bytes =
            static_cast<std::size_t>(qkv_dim) * sizeof(__nv_bfloat16);
        if (merged_qkvz && qkv_stride != qkv_dim) {
            CUDA_CHECK(cudaMemcpy2DAsync(
                wide_qkv_stash, qkv_row_bytes, qkv_in,
                static_cast<std::size_t>(qkv_stride) * sizeof(__nv_bfloat16), qkv_row_bytes,
                static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice, c.stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(wide_qkv_stash, qkv_in,
                                       static_cast<std::size_t>(tokens) * qkv_row_bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
        const std::size_t vh_tok_bytes =
            static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.v_heads) *
            sizeof(__nv_bfloat16);
        if (merged_ba) {
            CUDA_CHECK(cudaMemcpyAsync(wide_ba_stash, ba.data, 2u * vh_tok_bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(wide_ba_stash, b.data, vh_tok_bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
            CUDA_CHECK(cudaMemcpyAsync(
                wide_ba_stash +
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.v_heads),
                a.data, vh_tok_bytes, cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);

    if (is_prefill) {
        const bool can_prefill_conv =
            shape.head_dim == 128 && shape.conv_k == 4 && (qkv_stride & 3) == 0 &&
            (lw.gdn.conv_w == nullptr ||
             (reinterpret_cast<std::uintptr_t>(lw.gdn.conv_w) & 15u) == 0u);
        if (can_prefill_conv) {
            auto wy_ws = c.alloc_ws(kernels::gdn::prefill_conv_workspace_bytes(shape, tokens));
            if (!c.is_measuring()) {
                const kernels::gdn::PrefillConvArgs pca{
                    .qkv = qkv_in,
                    .qkv_stride = qkv_stride,
                    .conv_w = lw.gdn.conv_w,
                    .conv_state_in = conv_s,
                    .conv_state_out = wide_verify ? nullptr : conv_s,
                    .a = a_ptr,
                    .b = b_ptr,
                    .ba_stride = ba_stride,
                    .a_log = lw.gdn.a_log,
                    .dt_bias = lw.gdn.dt_bias,
                    .a_is_neg_exp = lw.gdn.a_is_neg_exp,
                    .state_in = rec_s,
                    .state_out = wide_verify ? nullptr : rec_s,
                    .out = core_out.data,
                    .tokens = tokens,
                    .sms = cfg_.facts.sms,
                    .workspace = wy_ws.data,
                    .workspace_bytes = wy_ws.bytes,
                };
                kernels::gdn::prefill_conv(shape, pca, c.stream);
            }
        } else {
            auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
            auto g_buf = c.alloc<float>(tokens, shape.v_heads);
            auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
            auto wy_ws = c.alloc_ws(kernels::gdn::prefill_workspace_bytes(shape, tokens));
            if (!c.is_measuring()) {
                float* const conv_out_s = wide_verify ? nullptr : conv_s;
                const int conv_commit = wide_verify ? 0 : -1;
                if (merged_qkvz && tokens > 1) {
                    kernels_q4::gdn_conv1d_silu_strided(qkv_in, qkv_stride, lw.gdn.conv_w, conv_s,
                                                        conv_out_s, qkv_conv.data, tokens, qkv_dim,
                                                        shape.conv_k, c.stream, nullptr,
                                                        conv_commit);
                } else {
                    kernels::gdn::conv1d_silu(qkv_in, lw.gdn.conv_w, conv_s, conv_out_s,
                                              qkv_conv.data, tokens, qkv_dim, shape.conv_k,
                                              c.stream, nullptr, conv_commit);
                }
                if (merged_ba && tokens > 1) {
                    kernels_q4::gdn_compute_gates_strided(
                        ba.data, 2 * shape.v_heads, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                        shape.v_heads, g_buf.data, beta_buf.data, c.stream, lw.gdn.a_is_neg_exp);
                } else {
                    kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias,
                                                tokens, shape.v_heads, g_buf.data, beta_buf.data,
                                                c.stream, lw.gdn.a_is_neg_exp);
                }
                kernels::gdn::prefill(shape, qkv_conv.data, qkv_conv.data + key_dim,
                                      qkv_conv.data + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim,
                                      g_buf.data, beta_buf.data, rec_s,
                                      wide_verify ? nullptr : rec_s, core_out.data, tokens,
                                      c.stream, wy_ws.data, wy_ws.bytes);
            }
        }

        const bool norm_quant_shape =
            shape.head_dim == 128 &&
            (shape.v_heads == 8 || shape.v_heads == 16 || shape.v_heads == 32 ||
             shape.v_heads == 64) &&
            (z_stride & 3) == 0 &&
            (lw.gdn.norm_w == nullptr ||
             (reinterpret_cast<std::uintptr_t>(lw.gdn.norm_w) & 15u) == 0u);
        const bool fuse_out_i8 = norm_quant_shape &&
                                 !kernels::dense::supports_gemv(lw.gdn.out, tokens) &&
                                 can_prefill_w8a8(lw.gdn.out, tokens, cfg_.facts);
        const bool fuse_out_fp8 = norm_quant_shape && cfg_.facts.has_fp8 &&
                                  !kernels::dense::supports_gemv(lw.gdn.out, tokens) &&
                                  can_prefill_quant_dense(lw.gdn.out, tokens);
        if (fuse_out_i8) {
            auto out_i8 = c.alloc<int8_t>(tokens, val_dim);
            auto out_sc = c.alloc<float>(tokens, 1);
            if (!c.is_measuring()) {
                kernels::gdn::rms_norm_gated_sigmoid_quant_int8(
                    core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                    shape.head_dim, shape.rms_eps, out_i8.data, out_sc.data, c.stream);
            }
            const QuantAct qx_out{out_i8.data, out_sc.data, tokens, tokens, val_dim, false, true};
            run_linear_bf16(c, lw.gdn.out, core_out, out, &qx_out);
            return out;
        }
        if (fuse_out_fp8) {
            const int m_pad = math::align_up(tokens, 16);
            auto out_fp8 = c.alloc<uint8_t>(m_pad, val_dim);
            auto out_sc = c.alloc<float>(m_pad, 1);
            if (!c.is_measuring()) {
                kernels::gdn::rms_norm_gated_sigmoid_quant_fp8(
                    core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, m_pad, shape.v_heads,
                    shape.head_dim, shape.rms_eps, out_fp8.data, out_sc.data, c.stream);
            }
            const QuantAct qx_out{out_fp8.data, out_sc.data, tokens, m_pad, val_dim, true, true};
            run_linear_bf16(c, lw.gdn.out, core_out, out, &qx_out);
            return out;
        }
        if (!c.is_measuring()) {
            if (merged_qkvz && tokens > 1) {
                kernels_q4::gdn_rms_norm_gated_sigmoid_strided(
                    core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                    shape.head_dim, shape.rms_eps, core_out.data, c.stream);
            } else {
                kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                     tokens * shape.v_heads, shape.head_dim,
                                                     shape.rms_eps, core_out.data, c.stream);
            }
        }
        run_linear_bf16(c, lw.gdn.out, core_out, out);
        return out;
    }

    const bool want_out_q8 = kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens);
    const kernels::dense::Q8Scratch q8 =
        (!c.is_measuring() && want_out_q8) ? kernels::dense::q8_1_scratch(c.stream)
                                           : kernels::dense::Q8Scratch{};
    nn::Tensor<__nv_bfloat16> qkv_conv =
        verify_stage ? nn::Tensor<__nv_bfloat16>{ver_conv_out_ptr, tokens, qkv_dim}
                     : c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    bool out_q8 = false;

    if (!c.is_measuring()) {
        const __nv_bfloat16* const q_ptr = qkv_conv.data;
        const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
        const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

        if (tree_active && batched) {
            SEPPIA_CHECK(tokens == b_bucket * m_stride && st.dev_batch_input != nullptr &&
                             gi < st.d_gdn_slots.size() && st.d_gdn_slots[gi] != nullptr &&
                             ver_conv_in_ptr != nullptr && tree->parents_i32_dev != nullptr,
                         "qwen4::run_gdn_layer: invalid batched tree GDN state");
            out_q8 = kernels::gdn::conv1d_recurrent_verify_tree_norm_gated_batched(
                shape, qkv_in, qkv_stride, lw.gdn.conv_w, ver_conv_out_ptr, ver_conv_in_ptr, a_ptr,
                b_ptr, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, st.d_gdn_slots[gi],
                st.dev_batch_input->gdn_lanes, z_in, z_stride, lw.gdn.norm_w, core_out.data,
                want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr, b_bucket, m_stride,
                tree->parents_i32_dev, c.stream, false, ba_stride, tree->tree_stride);
        } else if (tree_active) {
            SEPPIA_CHECK(ver_conv_in_ptr != nullptr && tree->parents_i32_dev != nullptr,
                         "qwen4::run_gdn_layer: invalid solo tree GDN state");
            float* const conv_bank0 = conv_s;
            float* const conv_bank1 =
                (gi < st.solo_gdn_conv_alt.size()) ? st.solo_gdn_conv_alt[gi] : nullptr;
            if (tree->use_deferred_fold) {
                const auto pb = static_cast<std::size_t>(tree->gdn_stash_bank ^ 1u);
                const float* const conv_prev =
                    (tree->gdn_conv_in_bank == 0u) ? conv_bank0 : conv_bank1;
                float* const conv_out = (tree->gdn_conv_out_bank == 0u) ? conv_bank0 : conv_bank1;
                const __nv_bfloat16* const prev_ba_base = st.gdn_ver_ba_bank[pb][gi];
                const __nv_bfloat16* const prev_b = prev_ba_base;
                const __nv_bfloat16* const prev_a =
                    merged_ba ? (prev_ba_base + shape.v_heads)
                              : (prev_ba_base +
                                 gdn_ver_ba_a_offset(shape.v_heads, st.gdn_ver_ba_max_rows[pb]));
                const kernels::gdn::TreeDeferredFold fold{
                    .conv_state_prev = conv_prev,
                    .conv_state_out = conv_out,
                    .prev_conv_in = st.gdn_ver_conv_in_bank[pb][gi],
                    .prev_conv_out = st.gdn_ver_conv_out_bank[pb][gi],
                    .prev_a = prev_a,
                    .prev_b = prev_b,
                    .prev_ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads,
                    .prev_path_nodes_dev = tree->prev_path_nodes_dev,
                    .prev_path_len_dev = tree->prev_path_len_dev,
                    .prev_path_len = 0,
                    .prev_max_nodes = tree->prev_max_nodes,
                };
                out_q8 = kernels::gdn::conv1d_recurrent_verify_tree_norm_gated(
                    shape, qkv_in, qkv_stride, lw.gdn.conv_w, fold, nullptr, ver_conv_out_ptr,
                    ver_conv_in_ptr, a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias,
                    lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w, core_out.data,
                    want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr,
                    st.gdn_head_counters, tokens, tree->parents_i32_dev, c.stream, ba_stride);
            } else {
                const float* const conv_in =
                    (tree->gdn_conv_in_bank == 0u) ? conv_bank0 : conv_bank1;
                if (tree->gdn_linear_fast) {
                    out_q8 = kernels::gdn::conv1d_recurrent_verify_norm_gated(
                        shape, qkv_in, qkv_stride, lw.gdn.conv_w, conv_in, nullptr,
                        ver_conv_out_ptr, ver_conv_in_ptr, a_ptr, b_ptr, lw.gdn.a_log,
                        lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w,
                        core_out.data, want_out_q8 ? q8.qs : nullptr,
                        want_out_q8 ? q8.ds : nullptr, st.gdn_head_counters, tokens, c.stream,
                        ba_stride);
                } else {
                    out_q8 = kernels::gdn::conv1d_recurrent_verify_tree_norm_gated(
                        shape, qkv_in, qkv_stride, lw.gdn.conv_w, conv_in, nullptr,
                        ver_conv_out_ptr, ver_conv_in_ptr, a_ptr, b_ptr, lw.gdn.a_log,
                        lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w,
                        core_out.data, want_out_q8 ? q8.qs : nullptr,
                        want_out_q8 ? q8.ds : nullptr, st.gdn_head_counters, tokens,
                        tree->parents_i32_dev, c.stream, ba_stride);
                }
            }
        } else if (batched) {
            SEPPIA_CHECK(tokens == b_bucket * m_stride && st.dev_batch_input != nullptr &&
                             gi < st.d_gdn_slots.size() && st.d_gdn_slots[gi] != nullptr,
                         "qwen4::run_gdn_layer: invalid batched GDN state");
            const bool can_fused_bat_ver =
                verify_stage && shape.head_dim == 128 && shape.conv_k == 4 &&
                (z_stride & 3) == 0 &&
                ((reinterpret_cast<std::uintptr_t>(lw.gdn.conv_w) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(z_in) & 7u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(core_out.data) & 7u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(lw.gdn.norm_w) & 15u) == 0u);
            if (can_fused_bat_ver) {
                out_q8 = kernels::gdn::conv1d_recurrent_verify_norm_gated_batched(
                    shape, qkv_in, qkv_stride, lw.gdn.conv_w, st.gdn_ver_conv_out[gi], a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, st.d_gdn_slots[gi],
                    st.dev_batch_input->gdn_lanes, z_in, z_stride, lw.gdn.norm_w, core_out.data,
                    want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr, b_bucket,
                    m_stride, c.stream, true, ba_stride);
            } else {
                if (merged_qkvz) {
                    SEPPIA_CHECK(gi < st.d_gdn_conv_states.size() &&
                                     st.d_gdn_conv_states[gi] != nullptr &&
                                     (!verify_stage || (gi < st.d_gdn_conv_snaps.size() &&
                                                        st.d_gdn_conv_snaps[gi] != nullptr)),
                                 "qwen4::run_gdn_layer: missing batched GDN conv state pointers");
                    kernels_q4::gdn_conv1d_silu_strided_batched(
                        qkv_in, qkv_stride, lw.gdn.conv_w, st.d_gdn_conv_states[gi],
                        verify_stage ? st.d_gdn_conv_snaps[gi] : nullptr, qkv_conv.data,
                        st.dev_batch_input->q4_lanes, b_bucket, m_stride, qkv_dim, shape.conv_k,
                        verify_stage, c.stream);
                } else {
                    kernels::gdn::conv1d_silu_batched(
                        qkv_in, lw.gdn.conv_w, st.d_gdn_slots[gi], st.dev_batch_input->gdn_lanes,
                        qkv_conv.data, b_bucket, m_stride, qkv_dim, shape.conv_k, c.stream,
                        verify_stage, !verify_stage);
                }
                out_q8 = kernels::gdn::recurrent_step_norm_gated_batched(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, st.d_gdn_slots[gi],
                    st.dev_batch_input->gdn_lanes, z_in, z_stride, lw.gdn.norm_w, core_out.data,
                    want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr, b_bucket,
                    m_stride, c.stream, !verify_stage, ba_stride);
            }
        } else if (verify_stage) {
            out_q8 = kernels::gdn::conv1d_recurrent_verify_norm_gated(
                shape, qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, conv_snap,
                st.gdn_ver_conv_out[gi], nullptr, a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias,
                lw.gdn.a_is_neg_exp, rec_s, z_in, z_stride, lw.gdn.norm_w, core_out.data,
                want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr, st.gdn_head_counters,
                tokens, c.stream, ba_stride);
        } else {
            bool fused_m1 = false;
            if (tokens == 1 && st.gdn_head_counters != nullptr) {
                if (want_out_q8) {
                    fused_m1 = kernels::gdn::recurrent_step_conv_norm_gated_q8(
                        shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log,
                        lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w,
                        core_out.data, q8.qs, q8.ds, st.gdn_head_counters, c.stream);
                    out_q8 = fused_m1;
                } else {
                    fused_m1 = kernels::gdn::recurrent_step_conv_norm_gated(
                        shape, qkv_in, lw.gdn.conv_w, conv_s, a_ptr, b_ptr, lw.gdn.a_log,
                        lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in, lw.gdn.norm_w,
                        core_out.data, st.gdn_head_counters, c.stream);
                }
            }
            if (!fused_m1) {
                if (merged_qkvz && tokens > 1) {
                    kernels_q4::gdn_conv1d_silu_strided(qkv_in, qkv_stride, lw.gdn.conv_w, conv_s,
                                                        conv_s, qkv_conv.data, tokens, qkv_dim,
                                                        shape.conv_k, c.stream, nullptr, -1);
                } else {
                    kernels::gdn::conv1d_silu(qkv_in, lw.gdn.conv_w, conv_s, conv_s, qkv_conv.data,
                                              tokens, qkv_dim, shape.conv_k, c.stream, nullptr, -1);
                }
                out_q8 = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr,
                    lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, z_in,
                    merged_qkvz && tokens > 1 ? z_stride : val_dim, lw.gdn.norm_w, core_out.data,
                    want_out_q8 ? q8.qs : nullptr, want_out_q8 ? q8.ds : nullptr,
                    st.gdn_head_counters, tokens, c.stream, nullptr, -1, ba_stride);
            }
        }
    }
    run_linear_bf16_prepared(c, lw.gdn.out, core_out, out, out_q8);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(nn::Ctx& c, const StageState& st,
                                                      const LayerWeights& lw, int full_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, int pos0,
                                                      const int64_t* pos_dev,
                                                      const int32_t* mrope_thw, bool is_prefill,
                                                      bool sparse_qsa, bool record_snapshots,
                                                      int qsa_block_bucket, int b_bucket,
                                                      int m_stride, int slot,
                                                      __nv_bfloat16* wide_k_idx_stash,
                                                      const TreeRunCtx* tree) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int q_heads = local_model_.q_heads;
    const int kv_heads = local_model_.kv_heads;
    const int head_dim = local_model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;
    const auto fi = static_cast<std::size_t>(full_idx);

    const bool batched = !is_prefill && b_bucket >= 1;
    const bool tree_active = (tree != nullptr && tree->active && !is_prefill);
    const bool use_slot =
        !c.is_measuring() && !batched && slot >= 0 &&
        static_cast<std::size_t>(slot) < st.slots.size() &&
        st.slots[static_cast<std::size_t>(slot)].kv_k[fi] != nullptr;
    if (!c.is_measuring() && !batched) {
        SEPPIA_CHECK(use_slot || slot == 0, "qwen4::run_qsa_layer: invalid slot");
    }
    const StageSlotState* const ss =
        use_slot ? &st.slots[static_cast<std::size_t>(slot)] : nullptr;
    void* const kv_k = ss ? ss->kv_k[fi] : st.kv_k[fi];
    void* const kv_v = ss ? ss->kv_v[fi] : st.kv_v[fi];
    void* const kv_aux = ss ? ss->kv_aux[fi] : st.kv_aux[fi];
    void* const kv_k_sink = ss ? ss->kv_k_sink[fi] : st.kv_k_sink[fi];
    void* const kv_v_sink = ss ? ss->kv_v_sink[fi] : st.kv_v_sink[fi];
    void* const kv_k_win = ss ? ss->kv_k_win[fi] : st.kv_k_win[fi];
    void* const kv_v_win = ss ? ss->kv_v_win[fi] : st.kv_v_win[fi];
    float* const qsa_k_tail = ss ? ss->qsa_k_tail[fi] : st.qsa_k_tail[fi];
    float* const qsa_k_tail_snap = ss ? ss->qsa_k_tail_snap[fi] : st.qsa_k_tail_snap[fi];
    uint8_t* const qsa_k_pool = ss ? ss->qsa_k_pool[fi] : st.qsa_k_pool[fi];

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool use_sparse =
        top_blocks > 0 && (is_prefill ? ((pos0 + tokens) > idx_budget) : sparse_qsa);
    const bool need_idx_q = use_sparse || c.is_measuring();
    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                          lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                          lw.qsa.idx_qk.data ? nullptr : &lw.qsa.idx_k});

    const QuantAct qx_qsa =
        is_prefill
            ? prepare_prefill_act(c, x,
                                  {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                   lw.qsa.idx_qk.data ? &lw.qsa.idx_qk
                                                      : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                                   lw.qsa.idx_qk.data ? nullptr : &lw.qsa.idx_k})
            : QuantAct{};

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_src_ptr = nullptr;
    const __nv_bfloat16* v_src_ptr = nullptr;
    int qg_row_stride = qg_dim;
    int k_src_stride = kv_dim;
    int v_src_stride = kv_dim;
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (merged_qkv) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        qg_ptr = qkv.data;
        k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        k_src_stride = qkv_stride;
        v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        auto qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa);
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa);
        qg_ptr = qg.data;
        k_src_ptr = k.data;
        v_src_ptr = v.data;
    }

    const int idx_q_dim = idx_q_heads * idx_hd;
    const int idx_k_dim = idx_kv_heads * idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const __nv_bfloat16* idx_src_ptr = nullptr;
    int idx_src_stride = idx_q_dim;
    nn::Tensor<__nv_bfloat16> q_idx{};
    nn::Tensor<__nv_bfloat16> k_idx{};
    if (merged_idx_qk) {
        auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
        idx_src_ptr = qk_idx.data;
        idx_src_stride = idx_q_dim + idx_k_dim;
        if (tokens == 1 && (idx_q_dim & 7) == 0) {
            if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
            k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
        } else {
            if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
            k_idx = c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
        }
    } else {
        if (need_idx_q) {
            q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
            idx_src_ptr = q_idx.data;
        }
        k_idx = run_linear_bf16_prepared(c, lw.qsa.idx_k, x, q8_x, &qx_qsa);
    }

    auto q = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    if (!c.is_measuring()) {
        if (batched) {
            SEPPIA_CHECK(tokens == b_bucket * m_stride && mrope_thw == nullptr &&
                             st.dev_batch_input != nullptr && st.d_attn_slots[fi] != nullptr,
                         "qwen4::run_qsa_layer: invalid batched QSA state");
            if (head_dim <= 256) {
                kernels_q4::qsa_qkv_prep_bf16_batched(
                    qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                    lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data,
                    st.dev_batch_input->q4_lanes, b_bucket, m_stride, q_heads, kv_heads, head_dim,
                    rotary_dim, model_.rms_norm_eps, model_.rope_theta, true, c.stream,
                    (tree_active && m_stride > 1) ? tree->depths_i32_dev : nullptr,
                    (tree_active && m_stride > 1) ? tree->tree_stride : 0);
            } else {
                kernels::attn::QsaQkvPrepBatched prep{};
                prep.q_in = qg_ptr;
                prep.k_in = k_src_ptr;
                prep.v_in = v_src_ptr;
                prep.q_in_row_stride = qg_row_stride;
                prep.k_in_row_stride = k_src_stride;
                prep.v_in_row_stride = v_src_stride;
                prep.q_in_head_stride = 2 * head_dim;
                prep.k_in_head_stride = head_dim;
                prep.v_in_head_stride = head_dim;
                prep.q_norm_weight = lw.qsa.q_norm;
                prep.k_norm_weight = lw.qsa.k_norm;
                prep.norm_eps = model_.rms_norm_eps;
                prep.rotary_dim = rotary_dim;
                prep.rope_theta = model_.rope_theta;
                prep.b_bucket = b_bucket;
                prep.m_stride = m_stride;
                prep.lanes_dev = st.dev_batch_input->attn_lanes;
                prep.q_out = q.data;
                prep.k_out = k.data;
                prep.v_out = v.data;
                prep.shape = shape;
                kernels::attn::qsa_qkv_prep_batched(prep, c.stream);
            }

            const bool direct_tree_stash =
                tree_active && merged_idx_qk && st.tree_k_idx_stash[fi] != nullptr;
            __nv_bfloat16* const k_idx_dst =
                direct_tree_stash ? st.tree_k_idx_stash[fi] : k_idx.data;
            const bool copy_k_idx = merged_idx_qk && (k_idx_dst != idx_src_ptr + idx_q_dim);
            if (use_sparse || copy_k_idx) {
                if (idx_hd <= 128) {
                    kernels_q4::qsa_idx_prep_bf16_batched(
                        idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm,
                        use_sparse ? q_idx.data : nullptr, copy_k_idx ? k_idx_dst : nullptr,
                        st.dev_batch_input->q4_lanes, b_bucket, m_stride, idx_q_heads, idx_kv_heads,
                        idx_hd, rotary_dim, model_.rms_norm_eps, model_.rope_theta, use_sparse,
                        copy_k_idx, c.stream,
                        (tree_active && m_stride > 1) ? tree->depths_i32_dev : nullptr,
                        (tree_active && m_stride > 1) ? tree->tree_stride : 0);
                } else {
                    kernels::attn::QsaIdxPrepBatched iprep{};
                    iprep.q_in = idx_src_ptr;
                    iprep.k_in = merged_idx_qk ? (idx_src_ptr + idx_q_dim) : k_idx.data;
                    iprep.q_in_row_stride = idx_src_stride;
                    iprep.k_in_row_stride = merged_idx_qk ? idx_src_stride : idx_k_dim;
                    iprep.q_in_head_stride = idx_hd;
                    iprep.q_norm_weight = lw.qsa.idx_q_norm;
                    iprep.norm_eps = model_.rms_norm_eps;
                    iprep.q_heads = idx_q_heads;
                    iprep.head_dim = idx_hd;
                    iprep.rotary_dim = rotary_dim;
                    iprep.rope_theta = model_.rope_theta;
                    iprep.b_bucket = b_bucket;
                    iprep.m_stride = m_stride;
                    iprep.lanes_dev = st.dev_batch_input->attn_lanes;
                    iprep.q_out = use_sparse ? q_idx.data : nullptr;
                    iprep.k_out = copy_k_idx ? k_idx_dst : nullptr;
                    kernels::attn::qsa_idx_prep_batched(iprep, c.stream);
                }
            }

            kernels::attn::GqaPackKvBatched pk{};
            pk.format = state_->kv_fmt;
            pk.k = k.data;
            pk.v = v.data;
            pk.k_row_stride = kv_dim;
            pk.v_row_stride = kv_dim;
            pk.b_bucket = b_bucket;
            pk.m_stride = m_stride;
            pk.lanes_dev = st.dev_batch_input->attn_lanes;
            pk.slots_dev = st.d_attn_slots[fi];
            pk.shape = shape;
            kernels::attn::gqa_pack_kv_batched(pk, c.stream);
            if (tree_active && !direct_tree_stash && st.tree_k_idx_stash[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    st.tree_k_idx_stash[fi], k_idx.data,
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(idx_k_dim) *
                        sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }
        } else {
            if (head_dim <= 256) {
                kernels_q4::qsa_qkv_prep_bf16(
                    qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                    lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data, tokens, q_heads, kv_heads,
                    head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta, pos_dev ? 0 : pos0,
                    pos_dev ? (pos_dev + 1) : nullptr, mrope_thw == nullptr, c.stream,
                    (tree_active && tokens > 1) ? tree->depths_i32_dev : nullptr);
                if (mrope_thw != nullptr) {
                    kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                       kv_heads, head_dim, rotary_dim,
                                                       model_.rope_theta, c.stream);
                }
            } else {
                if (merged_qkv && tokens > 1) {
                    auto qg_tmp = c.alloc<__nv_bfloat16>(tokens, qg_dim);
                    kernels_q4::split_qkv_bf16(qg_ptr, qg_tmp.data, k.data, v.data, tokens, qg_dim,
                                               kv_dim, kv_dim, c.stream);
                    kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q.data, tokens,
                                                  q_heads, head_dim, model_.rms_norm_eps, c.stream);
                } else {
                    kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, tokens, q_heads,
                                                  head_dim, model_.rms_norm_eps, c.stream);
                }
                kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                        model_.rms_norm_eps, k.data, c.stream);
                if (mrope_thw != nullptr) {
                    kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                       kv_heads, head_dim, rotary_dim,
                                                       model_.rope_theta, c.stream);
                } else {
                    kernels::rope::Args ra{};
                    ra.q = q.data;
                    ra.k = k.data;
                    ra.tokens = tokens;
                    ra.q_heads = q_heads;
                    ra.kv_heads = kv_heads;
                    ra.pos_offset = pos_dev ? 0 : pos0;
                    ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
                    ra.pos_stride = 0;
                    ra.params.theta = model_.rope_theta;
                    ra.params.head_dim = head_dim;
                    ra.params.rotary_dim = rotary_dim;
                    kernels::rope::apply_neox(ra, c.stream);
                }
            }

            const bool direct_tree_stash =
                tree_active && merged_idx_qk && wide_k_idx_stash == nullptr &&
                st.tree_k_idx_stash[fi] != nullptr;
            __nv_bfloat16* const k_idx_dst =
                direct_tree_stash ? st.tree_k_idx_stash[fi] : k_idx.data;
            const bool copy_k_idx = merged_idx_qk && (k_idx_dst != idx_src_ptr + idx_q_dim);
            if (idx_hd <= 128) {
                if (use_sparse || copy_k_idx) {
                    kernels_q4::qsa_idx_prep_bf16(
                        idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm,
                        use_sparse ? q_idx.data : nullptr, copy_k_idx ? k_idx_dst : nullptr,
                        tokens, idx_q_heads, idx_kv_heads, idx_hd, rotary_dim, model_.rms_norm_eps,
                        model_.rope_theta, pos_dev ? 0 : pos0, pos_dev, use_sparse, copy_k_idx,
                        c.stream, (tree_active && tokens > 1) ? tree->depths_i32_dev : nullptr);
                }
            } else {
                if (copy_k_idx) {
                    auto q_tmp = use_sparse ? q_idx : c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                    kernels_q4::split_cols_bf16(idx_src_ptr, q_tmp.data, k_idx_dst, tokens,
                                                idx_q_dim, idx_k_dim, c.stream);
                }
                if (use_sparse) {
                    kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads,
                                            idx_hd, model_.rms_norm_eps, q_idx.data, c.stream);
                    kernels::rope::Args ira{};
                    ira.q = q_idx.data;
                    ira.tokens = tokens;
                    ira.q_heads = idx_q_heads;
                    ira.pos_offset = pos_dev ? 0 : pos0;
                    ira.positions = pos_dev;
                    ira.pos_stride = 0;
                    ira.params.theta = model_.rope_theta;
                    ira.params.head_dim = idx_hd;
                    ira.params.rotary_dim = rotary_dim;
                    kernels::rope::apply_neox(ira, c.stream);
                }
            }

            if (wide_k_idx_stash != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    wide_k_idx_stash, k_idx.data,
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(idx_k_dim) *
                        sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            } else if (tree_active && !direct_tree_stash && st.tree_k_idx_stash[fi] != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    st.tree_k_idx_stash[fi], k_idx.data,
                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(idx_k_dim) *
                        sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }

            kernels::attn::GqaPackKv pk{};
            pk.format = state_->kv_fmt;
            pk.k = k.data;
            pk.v = v.data;
            pk.tokens = tokens;
            pk.pos0 = pos_dev ? 0 : pos0;
            pk.pos_dev = pos_dev;
            pk.k_cache = kv_k;
            pk.v_cache = kv_v;
            pk.aux_cache = kv_aux;
            pk.k_sink = kv_k_sink;
            pk.v_sink = kv_v_sink;
            pk.k_win = kv_k_win;
            pk.v_win = kv_v_win;
            pk.shape = shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);

            if (!tree_active) {
                kernels::attn::QsaIndexAppend app{};
                app.k_raw = k_idx.data;
                app.k_norm_weight = lw.qsa.idx_k_norm;
                app.norm_eps = model_.rms_norm_eps;
                app.rotary_dim = rotary_dim;
                app.rope_theta = model_.rope_theta;
                app.head_dim = idx_hd;
                app.compress_ratio = idx_ratio;
                app.tokens = tokens;
                app.pos0 = pos_dev ? 0 : pos0;
                app.pos_dev = pos_dev;
                app.k_raw_tail = qsa_k_tail;
                app.k_pool_fp8 = qsa_k_pool;
                app.k_raw_tail_snap = record_snapshots ? qsa_k_tail_snap : nullptr;
                kernels::attn::qsa_index_append(app, c.stream);
            }
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    const __nv_bfloat16* const gate_ptr = qg_ptr ? (qg_ptr + head_dim) : nullptr;
    const int gate_hs = 2 * head_dim;
    const int gate_rs = qg_row_stride;

    const bool qsa_o_q8 =
        !is_prefill && kernels::dense::can_prepare_q8_1(lw.qsa.o, tokens) &&
        !kernels::dense::q8_1_needs_sum(lw.qsa.o.format);

    if (!is_prefill) {
        nn::Tensor<int32_t> sel_blocks{};
        nn::Tensor<int32_t> sel_counts{};
        nn::Workspace sel_ws{};
        if (use_sparse || c.is_measuring()) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            sel_counts = c.alloc<int32_t>(tokens, 1);
            sel_ws = c.alloc_ws(batched
                                    ? kernels::attn::qsa_batch_index_select_scratch_bytes(
                                          b_bucket, m_stride, state_->max_qsa_blocks)
                                    : kernels::attn::qsa_index_select_scratch_bytes(
                                          tokens, state_->max_qsa_blocks));
        }
        auto dec_ws = c.alloc_ws(
            batched ? kernels::attn::gqa_batch_decode_scratch_bytes(b_bucket, m_stride, shape)
                    : kernels::attn::gqa_decode_scratch_bytes(tokens, shape));

        if (!c.is_measuring()) {
            if (batched) {
                if (use_sparse) {
                    kernels::attn::QsaIndexSelectBatched sel{};
                    sel.q_idx = q_idx.data;
                    sel.q_idx_row_stride = idx_q_dim;
                    sel.k_raw = tree_active ? nullptr : k_idx.data;
                    sel.k_raw_row_stride = idx_k_dim;
                    sel.k_norm_weight = lw.qsa.idx_k_norm;
                    sel.norm_eps = model_.rms_norm_eps;
                    sel.rotary_dim = rotary_dim;
                    sel.rope_theta = model_.rope_theta;
                    sel.b_bucket = b_bucket;
                    sel.m_stride = m_stride;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.max_qsa_blocks = qsa_block_bucket > 0
                                             ? std::min(qsa_block_bucket, state_->max_qsa_blocks)
                                             : state_->max_qsa_blocks;
                    sel.lanes_dev = st.dev_batch_input->attn_lanes;
                    sel.slots_dev = st.d_attn_slots[fi];
                    sel.record_tail_snap = record_snapshots && !tree_active;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks = sel_blocks.data;
                    sel.selected_counts = sel_counts.data;
                    sel.committed_only = tree_active;
                    kernels::attn::qsa_index_select_batched(sel, c.stream);
                } else if (!tree_active) {
                    kernels::attn::QsaIndexAppendBatched app{};
                    app.k_raw = k_idx.data;
                    app.k_raw_row_stride = idx_k_dim;
                    app.k_norm_weight = lw.qsa.idx_k_norm;
                    app.norm_eps = model_.rms_norm_eps;
                    app.rotary_dim = rotary_dim;
                    app.rope_theta = model_.rope_theta;
                    app.head_dim = idx_hd;
                    app.compress_ratio = idx_ratio;
                    app.b_bucket = b_bucket;
                    app.m_stride = m_stride;
                    app.lanes_dev = st.dev_batch_input->attn_lanes;
                    app.slots_dev = st.d_attn_slots[fi];
                    app.record_tail_snap = record_snapshots;
                    kernels::attn::qsa_index_append_only_batched(app, c.stream);
                }

                kernels::attn::GqaDecodeBatched dec{};
                dec.q = q.data;
                dec.gate = gate_ptr;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.b_bucket = b_bucket;
                dec.m_stride = m_stride;
                dec.format = state_->kv_fmt;
                dec.lanes_dev = st.dev_batch_input->attn_lanes;
                dec.slots_dev = st.d_attn_slots[fi];
                dec.max_ctx_tokens = state_->max_ctx;
                dec.sparse_qsa = use_sparse;
                dec.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
                dec.top_blocks = use_sparse ? top_blocks : 0;
                dec.compress_ratio = idx_ratio;
                dec.budget_tokens = idx_budget;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data;
                dec.shape = shape;
                if (use_sparse) {
                    dec.sparse_union_scratch = st.qsa_union_scratch;
                    dec.sparse_union_scratch_bytes = st.qsa_union_scratch_bytes;
                }
                if (tree_active) {
                    dec.tree_ancestor_masks = tree->attn_masks_dev;
                    dec.tree_depths = tree->depths_i32_dev;
                    dec.tree_stride = tree->tree_stride;
                }
                if (qsa_o_q8) {
                    const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch(c.stream);
                    dec.out_q8_qs = q8.qs;
                    dec.out_q8_ds = q8.ds;
                }
                kernels::attn::gqa_decode_batched(dec, c.stream);
            } else {
                if (use_sparse) {
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data;
                    sel.k_pool_fp8 = qsa_k_pool;
                    sel.m = tokens;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos_dev ? 0 : pos0;
                    sel.pos_dev = pos_dev;
                    sel.max_blocks = state_->max_qsa_blocks;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks = sel_blocks.data;
                    sel.selected_counts = sel_counts.data;
                    sel.max_blocks_hint = qsa_block_bucket;
                    sel.committed_only = tree_active;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }

                kernels::attn::GqaDecode dec{};
                dec.q = q.data;
                dec.gate = gate_ptr;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.m = tokens;
                dec.format = state_->kv_fmt;
                dec.k_cache = kv_k;
                dec.v_cache = kv_v;
                dec.aux_cache = kv_aux;
                dec.k_sink = kv_k_sink;
                dec.v_sink = kv_v_sink;
                dec.k_win = kv_k_win;
                dec.v_win = kv_v_win;
                dec.pos0 = pos_dev ? 0 : pos0;
                dec.pos_dev = pos_dev;
                dec.max_ctx_tokens = state_->max_ctx;
                dec.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
                dec.top_blocks = use_sparse ? top_blocks : 0;
                dec.compress_ratio = idx_ratio;
                dec.budget_tokens = idx_budget;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                if (dec.selected_blocks != nullptr) {
                    dec.sparse_union_scratch = st.qsa_union_scratch;
                    dec.sparse_union_scratch_bytes = st.qsa_union_scratch_bytes;
                }
                dec.out = attn_out.data;
                dec.shape = shape;
                if (tree_active) {
                    dec.tree_ancestor_masks = tree->attn_masks_dev;
                    dec.tree_depths = tree->depths_i32_dev;
                }
                if (qsa_o_q8) {
                    const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch(c.stream);
                    dec.out_q8_qs = q8.qs;
                    dec.out_q8_ds = q8.ds;
                }
                kernels::attn::gqa_decode(dec, c.stream);
            }
        }
    } else {
        constexpr int k_min_sel_slice = 16;
        constexpr std::size_t k_max_sel_scratch_bytes = std::size_t{256} << 20;
        nn::Tensor<int32_t> sel_blocks{};
        if ((use_sparse || c.is_measuring()) && top_blocks > 0) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            auto sel_sc = c.scope();
            const int blocks_for_alloc =
                c.is_measuring() ? state_->max_qsa_blocks
                                 : static_cast<int>((pos0 + tokens) / idx_ratio);
            const bool use_u16_sel =
                tokens >= kernels::attn::k_qsa_u16_min_m &&
                idx_q_heads <= kernels::attn::k_qsa_u16_max_q_heads &&
                top_blocks <= kernels::attn::k_qsa_u16_max_top_blocks;
            const std::size_t full_sel_bytes =
                use_u16_sel
                    ? (static_cast<std::size_t>(tokens) *
                       kernels::attn::qsa_prefill_u16_row_bytes(blocks_for_alloc))
                    : kernels::attn::qsa_index_select_scratch_bytes(tokens, blocks_for_alloc);
            const std::size_t min_sel_bytes = std::max(
                kernels::attn::qsa_index_select_scratch_bytes(std::min(tokens, k_min_sel_slice),
                                                              blocks_for_alloc),
                use_u16_sel
                    ? std::min(k_max_sel_scratch_bytes,
                               static_cast<std::size_t>(
                                   std::min(tokens, kernels::attn::k_qsa_u16_min_m)) *
                                   kernels::attn::qsa_prefill_u16_row_bytes(blocks_for_alloc))
                    : kernels::attn::qsa_index_select_scratch_bytes(
                          std::min(tokens, k_max_decode_m), blocks_for_alloc));
            const std::size_t sel_ws_bytes =
                std::max(min_sel_bytes, std::min(full_sel_bytes, k_max_sel_scratch_bytes));
            auto sel_ws = c.alloc_ws(sel_ws_bytes);
            if (!c.is_measuring() && use_sparse && blocks_for_alloc > 0) {
                int sel_slice = tokens;
                if (full_sel_bytes > sel_ws.bytes) {
                    const std::size_t u16_row_b =
                        kernels::attn::qsa_prefill_u16_row_bytes(blocks_for_alloc);
                    const int fit_u16 = (use_u16_sel && u16_row_b > 0)
                                            ? static_cast<int>(sel_ws.bytes / u16_row_b)
                                            : 0;
                    if (use_u16_sel && fit_u16 >= kernels::attn::k_qsa_u16_min_m) {
                        sel_slice = std::clamp(fit_u16, kernels::attn::k_qsa_u16_min_m, tokens);
                    } else {
                        const std::size_t score_row_bytes =
                            static_cast<std::size_t>(blocks_for_alloc) * sizeof(float);
                        const int fit = static_cast<int>(sel_ws.bytes / score_row_bytes);
                        sel_slice = std::clamp(fit, 1, tokens);
                    }
                    if (sel_slice >= k_min_sel_slice && sel_slice < tokens) {
                        sel_slice &= ~(k_min_sel_slice - 1);
                    }
                }
                for (int off = 0; off < tokens; off += sel_slice) {
                    const int m_sub = std::min(sel_slice, tokens - off);
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data + static_cast<std::size_t>(off) * idx_q_heads * idx_hd;
                    sel.k_pool_fp8 = qsa_k_pool;
                    sel.m = m_sub;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos0 + off;
                    sel.pos_dev = nullptr;
                    sel.max_blocks = blocks_for_alloc;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks =
                        sel_blocks.data + static_cast<std::size_t>(off) * top_blocks;
                    sel.selected_counts = nullptr;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }
            }
        }
        {
            auto pre_sc = c.scope();
            const int kv_for_alloc =
                c.is_measuring()
                    ? std::min(state_->max_ctx, kernels::attn::k_gqa_prefill_unpack_max_kv)
                    : (pos0 + tokens);
            auto pre_ws = c.alloc_ws(kernels::attn::gqa_prefill_scratch_bytes(
                state_->kv_fmt, kv_for_alloc, shape, tokens));
            if (!c.is_measuring()) {
                kernels::attn::GqaPrefill pre{};
                pre.q = q.data;
                pre.gate = gate_ptr;
                pre.gate_head_stride = gate_hs;
                pre.gate_row_stride = gate_rs;
                pre.format = state_->kv_fmt;
                pre.k_cache = kv_k;
                pre.v_cache = kv_v;
                pre.aux_cache = kv_aux;
                pre.k_sink = kv_k_sink;
                pre.v_sink = kv_v_sink;
                pre.k_win = kv_k_win;
                pre.v_win = kv_v_win;
                pre.tokens = tokens;
                pre.pos0 = pos0;
                pre.kv_len = pos0 + tokens;
                pre.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
                pre.top_blocks = use_sparse ? top_blocks : 0;
                pre.compress_ratio = idx_ratio;
                pre.budget_tokens = idx_budget;
                pre.out = attn_out.data;
                pre.shape = shape;
                pre.scratch = pre_ws.data;
                pre.scratch_bytes = pre_ws.bytes;
                kernels::attn::gqa_prefill(pre, c.stream);
            }
        }
    }

    run_linear_bf16_prepared(c, lw.qsa.o, attn_out, out, qsa_o_q8);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const StageState& st, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill, bool use_tp,
                                       HcPrefillCache* hc_cache, const HcWeights* next_hc) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const ModelConfig& mc = use_tp ? local_model_ : model_;
    const kernels::moe::Shape shape = kernels::moe::Shape::from(mc);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const bool piggyback_gate =
        !is_prefill && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    nn::Tensor<__nv_bfloat16> gate_buf{};
    nn::Tensor<__nv_bfloat16> up_buf{};
    bool q8_x_for_moe = false;
    enum class SharedAuxMode : uint8_t { none, q8_swiglu, native_gemv };
    SharedAuxMode shared_aux_mode = SharedAuxMode::none;
    {
        const bool q8_x =
            x_q8_ready ||
            prepare_shared_x(c, x,
                             {&lw.moe.shared_gate, &lw.moe.shared_up,
                              piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
        q8_x_for_moe = q8_x;
        const bool can_swiglu_weights =
            kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up, tokens);
        const bool can_swiglu = (c.is_measuring() || q8_x) && can_swiglu_weights;
        const bool router_fused_safe =
            st.router_counters != nullptr && st.router_counter_bytes >= sizeof(uint32_t) &&
            ((reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(lw.moe.router_w) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(lw.moe.shared_gate_inp.data) & 15u) == 0u);
        const bool aux_base_eligible =
            !is_prefill && piggyback_gate && tokens >= 1 &&
            tokens <= kernels::dense::k_max_batched_decode_m && router_fused_safe &&
            st.aux_stream && st.aux_fork_event && st.aux_join_event &&
            (c.is_measuring() || c.stream == st.stream.get());
        if (can_swiglu) {
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            const bool sh_down_inline_smem =
                kernels::dense::supports_inline_small_k_q8_split(lw.moe.shared_down, tokens);
            if (aux_base_eligible && sh_down_inline_smem) {
                shared_aux_mode = SharedAuxMode::q8_swiglu;
            }
            if (!c.is_measuring() && shared_aux_mode == SharedAuxMode::none) {
                kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream);
            }
            if (!piggyback_gate) {
                run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
            }
            if (is_prefill) {
                run_linear_bf16(c, lw.moe.shared_down, gate_buf, shared_out);
                gate_buf = {};
            }
        } else if (aux_base_eligible && lw.moe.shared_gate.data != nullptr &&
                   lw.moe.shared_up.data != nullptr && lw.moe.shared_down.data != nullptr &&
                   lw.moe.shared_gate.row_map == nullptr && lw.moe.shared_up.row_map == nullptr &&
                   lw.moe.shared_down.row_map == nullptr && lw.moe.shared_gate.cols == x.cols &&
                   lw.moe.shared_up.cols == x.cols &&
                   lw.moe.shared_gate.rows == lw.moe.shared_up.rows &&
                   lw.moe.shared_down.cols == lw.moe.shared_gate.rows &&
                   kernels::dense::supports_gemv(lw.moe.shared_gate, tokens) &&
                   kernels::dense::supports_gemv(lw.moe.shared_up, tokens) &&
                   kernels::dense::supports_gemv(lw.moe.shared_down, tokens)) {
            shared_aux_mode = SharedAuxMode::native_gemv;
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            up_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_up.rows);
        } else {
            auto sh_sc = c.scope();
            const QuantAct qx_sh =
                is_prefill ? prepare_prefill_act(c, x, {&lw.moe.shared_gate, &lw.moe.shared_up})
                           : QuantAct{};
            auto gb = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x, &qx_sh);
            auto up_sc = c.scope();
            auto up = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x, &qx_sh);
            if (!c.is_measuring()) {
                kernels_q4::swiglu_split_bf16(gb.data, up.data, gb.data, gb.numel(), c.stream);
            }
            if (!piggyback_gate) {
                run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
            }
            run_linear_bf16(c, lw.moe.shared_down, gb, shared_out);
            if (kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens)) {
                q8_x_for_moe = false;
            }
            gate_buf = {};
        }
    }

    auto launch_deferred_shared_aux = [&] {
        if (shared_aux_mode == SharedAuxMode::none) return;
        const Stream aux = st.aux_stream.get();
        st.aux_fork_event.record(c.stream);
        st.aux_fork_event.wait(aux);
        if (shared_aux_mode == SharedAuxMode::q8_swiglu) {
            const bool aux_needs_sum =
                kernels::dense::q8_1_needs_sum(lw.moe.shared_gate.format) ||
                kernels::dense::q8_1_needs_sum(lw.moe.shared_up.format);
            kernels::dense::prepare_q8_1(x.data, tokens, x.cols, aux_needs_sum, aux);
            kernels::dense::gemv_swiglu_bf16_prepared(
                x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                cfg_.facts, cfg_.profile.precision.paths, aux);
            kernels::dense::gemv_bf16(gate_buf.data, tokens, lw.moe.shared_down.cols,
                                      lw.moe.shared_down, shared_out.data, cfg_.facts,
                                      cfg_.profile.precision.paths, aux);
        } else {
            kernels::dense::gemv_bf16(x.data, tokens, lw.moe.shared_gate.cols, lw.moe.shared_gate,
                                      gate_buf.data, cfg_.facts, cfg_.profile.precision.paths, aux);
            kernels::dense::gemv_bf16(x.data, tokens, lw.moe.shared_up.cols, lw.moe.shared_up,
                                      up_buf.data, cfg_.facts, cfg_.profile.precision.paths, aux);
            kernels_q4::swiglu_split_bf16(gate_buf.data, up_buf.data, gate_buf.data,
                                          gate_buf.numel(), aux);
            kernels::dense::gemv_bf16(gate_buf.data, tokens, lw.moe.shared_down.cols,
                                      lw.moe.shared_down, shared_out.data, cfg_.facts,
                                      cfg_.profile.precision.paths, aux);
        }
        st.aux_join_event.record(aux);
    };

    auto launch_dense_router = [&](int32_t* idx_ptr, float* wts_ptr) {
        kernels::dense::Router rcall{};
        rcall.x_bf16 = x.data;
        rcall.m = tokens;
        rcall.w_bf16 = lw.moe.router_w;
        rcall.idx = idx_ptr;
        rcall.wts = wts_ptr;
        rcall.hidden = shape.hidden;
        rcall.experts = shape.experts;
        rcall.top_k = shape.top_k;
        rcall.workspace = kernels::dense::Workspace{
            st.router_scratch, st.router_scratch_bytes, st.router_counters,
            st.router_counter_bytes};
        rcall.use_softmax = true;
        if (piggyback_gate) {
            rcall.extra_row_w_bf16 = lw.moe.shared_gate_inp.data;
            rcall.extra_row_out_bf16 = shared_gate.data;
        }
        kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);
    };

    if (!is_prefill && tokens <= kernels::moe::k_max_decode_m) {
        auto idx = c.alloc<int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto moe_f32 = c.alloc<float>(tokens, hidden);
        const bool fuse_ar_hc = use_tp && ar_.is_p2p() && tokens >= 1 && tokens <= 8 &&
                                tokens <= ar_.max_rows() && hidden == 2048 &&
                                ar_.hidden() == 2048 && hc_count == 4;
        nn::Tensor<__nv_bfloat16> mlp_partial{};
        if (use_tp && !fuse_ar_hc) mlp_partial = c.alloc<__nv_bfloat16>(tokens, hidden);

        if (!c.is_measuring()) {
            launch_deferred_shared_aux();
            launch_dense_router(idx.data, wts.data);

            const kernels::dense::Q8Scratch x_q8 =
                q8_x_for_moe ? kernels::dense::q8_1_scratch(c.stream)
                             : kernels::dense::Q8Scratch{};
            const std::size_t q8_act_bytes =
                static_cast<std::size_t>(tokens) * shape.top_k *
                static_cast<std::size_t>(shape.inter / 32) * 48u;
            const bool fuse_q8_act =
                tokens >= 1 && tokens <= kernels::moe::k_max_decode_m && q8_x_for_moe &&
                x_q8.qs != nullptr && x_q8.ds != nullptr &&
                kernels::moe::supports_q8_fused_up_down(lw.moe.experts, shape) &&
                st.moe_scratch != nullptr &&
                (reinterpret_cast<std::uintptr_t>(st.moe_scratch) & 15u) == 0u &&
                st.moe_scratch_bytes >= q8_act_bytes;

            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<uint16_t*>(act.data);
            kernels::moe::up(x_u16, tokens, idx.data, lw.moe.experts, act_u16, cfg_.facts,
                             cfg_.profile.precision.paths, c.stream, shape,
                             q8_x_for_moe ? x_q8.qs : nullptr, q8_x_for_moe ? x_q8.ds : nullptr,
                             fuse_q8_act ? st.moe_scratch : nullptr);

            kernels::moe::Workspace mws{st.moe_scratch, st.moe_scratch_bytes, st.moe_counters,
                                        st.moe_counter_bytes};
            kernels::moe::down(act_u16, tokens, idx.data, wts.data, lw.moe.experts, nullptr,
                               nullptr, moe_f32.data, nullptr, mws, cfg_.facts,
                               cfg_.profile.precision.paths, c.stream, shape, fuse_q8_act);

            if (shared_aux_mode != SharedAuxMode::none) {
                st.aux_join_event.wait(c.stream);
            }
        }
        if (gate_buf.rows > 0 && shared_aux_mode == SharedAuxMode::none) {
            run_linear_bf16(c, lw.moe.shared_down, gate_buf, shared_out);
        }
        if (!c.is_measuring()) {
            const bool emit_q8 = want_next_hc_q8 && next_norm_w != nullptr &&
                                 hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch(c.stream) : kernels::dense::Q8Scratch{};
            if (fuse_ar_hc) {
                next_hc_q8_ready = kernels_q4::allreduce_hc_post_combine(
                    ar_.rank_view(st.spec.rank), hc_state.data, moe_f32.data, nullptr,
                    shared_out.data, shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                    emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr);
            } else if (use_tp) {
                kernels_q4::add_gated_shared_bf16(moe_f32.data, nullptr, shared_out.data,
                                                  shared_gate.data, mlp_partial.data, tokens,
                                                  hidden, c.stream);
                ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(mlp_partial.data),
                            reinterpret_cast<uint16_t*>(mlp_partial.data), tokens, c.stream);
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, nullptr, mlp_partial.data, nullptr, nullptr, inject_w,
                    next_norm_w, hc_norm_out.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                    c.stream, emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr);
            } else {
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, moe_f32.data, nullptr, shared_out.data, shared_gate.data,
                    inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                    model_.rms_norm_eps, c.stream, emit_q8 ? q8.qs : nullptr,
                    emit_q8 ? q8.ds : nullptr);
            }
        }
        return;
    }

    if (!is_prefill) {
        SEPPIA_CHECK(tokens <= kernels::dense::k_max_batched_decode_m,
                     "qwen4::run_moe_and_combine: batched decode tokens exceed 64");
        auto idx = c.alloc<int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto route_ws = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, hidden);
        auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);

        kernels::moe::RouteWork work{};
        if (!c.is_measuring()) {
            launch_deferred_shared_aux();
            launch_dense_router(idx.data, wts.data);
            kernels::moe::Workspace mws{route_ws.data, route_ws.bytes, nullptr, 0};
            work = kernels::moe::bind_route_work(mws, tokens, shape);
            kernels::moe::route(idx.data, tokens, work, c.stream);
        }

        const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
        auto* act_u16 = reinterpret_cast<uint16_t*>(act.data);
        auto* down_u16 = reinterpret_cast<uint16_t*>(down_buf.data);

        run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w13_format, lw.moe.experts.gate_up,
                              true, x_u16, tokens, shape.hidden, tokens, work, act_u16, cfg_.facts,
                              shape, kernels::moe::wgemm_gate_up_fp8,
                              kernels::moe::wgemm_gate_up_q8, kernels::moe::wgemm_gate_up_int8,
                              kernels::moe::wgemm_gate_up);
        run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w2_format,
                              weights::GateUpLayout::interleaved, false, act_u16,
                              tokens * shape.top_k, shape.inter, tokens, work, down_u16,
                              cfg_.facts, shape, kernels::moe::wgemm_down_fp8,
                              kernels::moe::wgemm_down_q8, kernels::moe::wgemm_down_int8,
                              kernels::moe::wgemm_down);

        if (!c.is_measuring() && shared_aux_mode != SharedAuxMode::none) {
            st.aux_join_event.wait(c.stream);
        }
        if (gate_buf.rows > 0 && shared_aux_mode == SharedAuxMode::none) {
            run_linear_bf16(c, lw.moe.shared_down, gate_buf, shared_out);
        }
        if (!c.is_measuring()) {
            kernels::moe::combine(down_u16, wts.data, tokens,
                                  reinterpret_cast<uint16_t*>(moe_bf16.data), c.stream, shape);
            const bool emit_q8 =
                want_next_hc_q8 && next_norm_w != nullptr && hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch(c.stream) : kernels::dense::Q8Scratch{};
            if (use_tp) {
                kernels_q4::add_gated_shared_bf16(nullptr, moe_bf16.data, shared_out.data,
                                                  shared_gate.data, moe_bf16.data, tokens, hidden,
                                                  c.stream);
                ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(moe_bf16.data),
                            reinterpret_cast<uint16_t*>(moe_bf16.data), tokens, c.stream);
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, nullptr, moe_bf16.data, nullptr, nullptr, inject_w, next_norm_w,
                    hc_norm_out.data, tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                    emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr);
            } else {
                next_hc_q8_ready = kernels_q4::hc_post_combine(
                    hc_state.data, nullptr, moe_bf16.data, shared_out.data, shared_gate.data,
                    inject_w, next_norm_w, hc_norm_out.data, tokens, hidden, hc_count,
                    model_.rms_norm_eps, c.stream, emit_q8 ? q8.qs : nullptr,
                    emit_q8 ? q8.ds : nullptr);
            }
        }
        return;
    }

    auto logits = c.alloc<float>(tokens, shape.experts);
    {
        auto bscope = c.scope();
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, hidden, lw.moe.router_w, hidden, logits.data,
                                     shape.experts, true, tokens, shape.experts, hidden,
                                     blas_ws.data, blas_ws.bytes, c.stream,
                                     cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
        }
    }

    const bool use_hc_cache =
        hc_cache != nullptr && hc_cache->active && tokens == hc_cache->tokens;
    auto idx = c.alloc<int32_t>(tokens, shape.top_k);
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto route_ws = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
    auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, hidden);
    nn::Tensor<__nv_bfloat16> moe_bf16{};
    if (use_tp || !use_hc_cache) {
        moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    }

    kernels::moe::RouteWork work{};
    if (!c.is_measuring()) {
        kernels::moe::Workspace mws{route_ws.data, route_ws.bytes, nullptr, 0};
        work = kernels::moe::bind_route_work(mws, tokens, shape);
        kernels::moe::topk(logits.data, nullptr, tokens, idx.data, wts.data, work.counts, c.stream,
                           shape, true);
        kernels::moe::route(idx.data, tokens, work, c.stream);
    }

    const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
    auto* act_u16 = reinterpret_cast<uint16_t*>(act.data);
    auto* down_u16 = reinterpret_cast<uint16_t*>(down_buf.data);

    run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w13_format, lw.moe.experts.gate_up,
                          true, x_u16, tokens, shape.hidden, tokens, work, act_u16, cfg_.facts,
                          shape, kernels::moe::wgemm_gate_up_fp8, kernels::moe::wgemm_gate_up_q8,
                          kernels::moe::wgemm_gate_up_int8, kernels::moe::wgemm_gate_up);
    run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w2_format,
                          weights::GateUpLayout::interleaved, false, act_u16, tokens * shape.top_k,
                          shape.inter, tokens, work, down_u16, cfg_.facts, shape,
                          kernels::moe::wgemm_down_fp8, kernels::moe::wgemm_down_q8,
                          kernels::moe::wgemm_down_int8, kernels::moe::wgemm_down);

    if (use_hc_cache) {
        const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
        const bool has_next = (next_hc != nullptr && next_norm_w != nullptr);
        const HcNextPlan plan =
            has_next ? plan_hc_next_read(next_hc, next_hc->has_inject(), tokens, hidden, hc_count,
                                         hc_lowrank, hc_cache->quant_mode, cfg_.facts)
                     : HcNextPlan{};
        if (!c.is_measuring()) {
            kernels_q4::HcReadPrefillArgs ra{};
            ra.hc_state = hc_state.data;
            ra.tokens = tokens;
            ra.hidden = hidden;
            ra.hc_count = hc_count;
            ra.eps = model_.rms_norm_eps;
            ra.inject_in = inject_w;
            if (use_tp) {
                kernels::moe::combine(down_u16, wts.data, tokens,
                                      reinterpret_cast<uint16_t*>(moe_bf16.data), c.stream, shape);
                kernels_q4::add_gated_shared_bf16(nullptr, moe_bf16.data, shared_out.data,
                                                  shared_gate.data, moe_bf16.data, tokens, hidden,
                                                  c.stream);
                ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(moe_bf16.data),
                            reinterpret_cast<uint16_t*>(moe_bf16.data), tokens, c.stream);
                ra.block_bf16 = moe_bf16.data;
            } else {
                ra.moe_down_bf16 = down_buf.data;
                ra.moe_wts = wts.data;
                ra.moe_top_k = shape.top_k;
                ra.shared_out = shared_out.data;
                ra.shared_gate_logit = shared_gate.data;
            }
            if (has_next) {
                ra.next_norm_w = next_norm_w;
                ra.rs_out = hc_cache->rs;
                ra.xn_bf16_out = plan.need_xn_bf16 ? hc_cache->xn_bf16 : nullptr;
                ra.xq_out =
                    (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xq : nullptr;
                ra.xs_out =
                    (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xs : nullptr;
                ra.quant_mode = plan.quant;
                if (plan.fuse_inject) {
                    ra.next_inject = plan.inject_w;
                    ra.next_inject_out = hc_cache->next_inject();
                }
            }
            kernels_q4::hc_read_prefill(ra, c.stream);
        }
        if (has_next) {
            hc_cache->advance_inject();
            hc_cache->has_valid_read = true;
            hc_cache->has_xn_bf16 = plan.need_xn_bf16;
            hc_cache->has_inject = plan.fuse_inject;
            hc_cache->ready_quant = plan.quant;
        } else {
            hc_cache->invalidate();
        }
        return;
    }

    if (!c.is_measuring()) {
        kernels::moe::combine(down_u16, wts.data, tokens,
                              reinterpret_cast<uint16_t*>(moe_bf16.data), c.stream, shape);
        if (use_tp) {
            kernels_q4::add_gated_shared_bf16(nullptr, moe_bf16.data, shared_out.data,
                                              shared_gate.data, moe_bf16.data, tokens, hidden,
                                              c.stream);
            ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(moe_bf16.data),
                        reinterpret_cast<uint16_t*>(moe_bf16.data), tokens, c.stream);
            kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, nullptr, nullptr,
                                        inject_w, next_norm_w, hc_norm_out.data, tokens, hidden,
                                        hc_count, model_.rms_norm_eps, c.stream);
        } else {
            kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                        shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                        tokens, hidden, hc_count, model_.rms_norm_eps, c.stream);
        }
    }
}

void Qwen4Runtime::run_layer(nn::Ctx& c, const StageState& st, int layer_idx,
                             nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, bool record_snapshots,
                             uint16_t* taps_out, int qsa_block_bucket, int b_bucket, int m_stride,
                             int slot, int prefill_ple_slot, const int32_t* uva_tok_dev,
                             const int32_t* uva_prev_dev, const WideVerifyState* wide_stash,
                             HcPrefillCache* hc_cache, const HcWeights* next_hc,
                             const TreeRunCtx* tree) const {
    const LayerWeights& lw =
        weights_->stages[static_cast<std::size_t>(st.stage_idx)].layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const bool use_hc_cache =
        is_prefill && hc_cache != nullptr && hc_cache->active && tokens == hc_cache->tokens;

    if (lw.has_ple) {
        run_ple_layer(c, st, lw, hc_state, tokens, is_prefill, record_snapshots, b_bucket, m_stride,
                      slot, prefill_ple_slot, uva_tok_dev, uva_prev_dev,
                      wide_stash ? wide_stash->ple_xnorm : nullptr, tree);
        hc_norm_valid = false;
        hc_q8_valid = false;
        if (use_hc_cache) hc_cache->invalidate();
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        nn::Tensor<float> inj{};
        if (!use_hc_cache) inj = c.alloc<float>(tokens, hc_count);
        float* const inj_ptr = use_hc_cache ? hc_cache->cur_inject() : inj.data;
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready, &st, use_hc_cache ? hc_cache : nullptr);
        nn::Tensor<__nv_bfloat16> attn_out{};
        if (lw.full_attn) {
            const int fi = full_attn_index(layer_idx, full_iv);
            __nv_bfloat16* k_idx_dst = nullptr;
            if (wide_stash != nullptr && wide_stash->k_idx_stash != nullptr) {
                const int idx_kv =
                    model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
                const int idx_hd =
                    model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
                k_idx_dst = wide_stash->k_idx_stash +
                            static_cast<std::size_t>(fi) * static_cast<std::size_t>(wide_stash->m) *
                                static_cast<std::size_t>(idx_kv * idx_hd);
            }
            attn_out = run_qsa_layer(c, st, lw, fi, x, x_q8_ready, pos0, pos_dev, mrope_thw,
                                     is_prefill, sparse_qsa, record_snapshots, qsa_block_bucket,
                                     b_bucket, m_stride, slot, k_idx_dst, tree);
        } else {
            const int gi = gdn_index(layer_idx, full_iv);
            __nv_bfloat16* qkv_dst = nullptr;
            __nv_bfloat16* ba_dst = nullptr;
            if (wide_stash != nullptr && wide_stash->gdn_qkv_stash != nullptr &&
                wide_stash->gdn_ba_stash != nullptr) {
                const int gdn_kh =
                    local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
                const int gdn_vh =
                    local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
                const int gdn_hd =
                    local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
                const int qkv_dim = 2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd;
                qkv_dst = wide_stash->gdn_qkv_stash +
                          static_cast<std::size_t>(gi) * static_cast<std::size_t>(wide_stash->m) *
                              static_cast<std::size_t>(qkv_dim);
                ba_dst = wide_stash->gdn_ba_stash +
                         static_cast<std::size_t>(gi) * static_cast<std::size_t>(wide_stash->m) *
                             static_cast<std::size_t>(2 * gdn_vh);
            }
            attn_out = run_gdn_layer(c, st, lw, gi, x, x_q8_ready, is_prefill, record_snapshots,
                                     b_bucket, m_stride, slot, qkv_dst, ba_dst, tree);
        }
        hc_q8_valid = false;
        if (use_hc_cache) {
            const HcNextPlan plan = plan_hc_next_read(&lw.hc_mlp, true, tokens, hidden, hc_count,
                                                      hc_lowrank, hc_cache->quant_mode, cfg_.facts);
            if (!c.is_measuring()) {
                if (is_tp()) {
                    ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(attn_out.data),
                                reinterpret_cast<uint16_t*>(attn_out.data), tokens, c.stream);
                }
                kernels_q4::HcReadPrefillArgs ra{};
                ra.hc_state = hc_state.data;
                ra.tokens = tokens;
                ra.hidden = hidden;
                ra.hc_count = hc_count;
                ra.eps = model_.rms_norm_eps;
                ra.block_bf16 = attn_out.data;
                ra.inject_in = inj_ptr;
                ra.next_norm_w = lw.hc_mlp.norm;
                ra.rs_out = hc_cache->rs;
                ra.xn_bf16_out = plan.need_xn_bf16 ? hc_cache->xn_bf16 : nullptr;
                ra.xq_out =
                    (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xq : nullptr;
                ra.xs_out =
                    (plan.quant != kernels_q4::HcPrefillQuant::none) ? hc_cache->xs : nullptr;
                ra.quant_mode = plan.quant;
                if (plan.fuse_inject) {
                    ra.next_inject = plan.inject_w;
                    ra.next_inject_out = hc_cache->next_inject();
                }
                kernels_q4::hc_read_prefill(ra, c.stream);
            }
            hc_cache->advance_inject();
            hc_cache->has_valid_read = true;
            hc_cache->has_xn_bf16 = plan.need_xn_bf16;
            hc_cache->has_inject = plan.fuse_inject;
            hc_cache->ready_quant = plan.quant;
            hc_norm_valid = plan.need_xn_bf16;
        } else {
            if (!c.is_measuring()) {
                const bool emit_mlp_q8 = !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens);
                const kernels::dense::Q8Scratch q8 =
                    emit_mlp_q8 ? kernels::dense::q8_1_scratch(c.stream)
                                : kernels::dense::Q8Scratch{};
                const bool fuse_ar_hc = is_tp() && !is_prefill && ar_.is_p2p() && tokens >= 1 &&
                                        tokens <= 8 && tokens <= ar_.max_rows() && hidden == 2048 &&
                                        ar_.hidden() == 2048 && hc_count == 4;
                if (fuse_ar_hc) {
                    hc_q8_valid = kernels_q4::allreduce_hc_post_combine(
                        ar_.rank_view(st.spec.rank), hc_state.data, nullptr, attn_out.data, nullptr,
                        nullptr, inj_ptr, lw.hc_mlp.norm, hc_norm.data, tokens, hidden, hc_count,
                        model_.rms_norm_eps, c.stream, emit_mlp_q8 ? q8.qs : nullptr,
                        emit_mlp_q8 ? q8.ds : nullptr);
                } else {
                    if (is_tp()) {
                        ar_.enqueue(st.spec.rank, reinterpret_cast<const uint16_t*>(attn_out.data),
                                    reinterpret_cast<uint16_t*>(attn_out.data), tokens, c.stream);
                    }
                    hc_q8_valid = kernels_q4::hc_post_combine(
                        hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj_ptr,
                        lw.hc_mlp.norm, hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                        c.stream, emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
                }
            }
            hc_norm_valid = true;
        }
    }

    {
        auto sc = c.scope();
        nn::Tensor<float> inj{};
        if (!use_hc_cache) inj = c.alloc<float>(tokens, hc_count);
        float* const inj_ptr = use_hc_cache ? hc_cache->cur_inject() : inj.data;
        const kernels::moe::Shape moe_shape =
            kernels::moe::Shape::from(is_tp() ? local_model_ : model_);
        const bool want_mlp_q8 =
            !is_prefill &&
            (any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up}) ||
             expert_wants_preq_x(lw.moe.experts, moe_shape, tokens));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj_ptr, hc_q8_valid, want_mlp_q8, nullptr, 0, -1, x_q8_ready, &st,
                            use_hc_cache ? hc_cache : nullptr);
        bool next_q8 = false;
        run_moe_and_combine(c, st, lw, x, x_q8_ready, hc_state, inj_ptr, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill, is_tp(), use_hc_cache ? hc_cache : nullptr,
                            next_hc);
        hc_norm_valid = use_hc_cache ? hc_cache->has_xn_bf16 : (next_norm_w != nullptr);
        hc_q8_valid = !use_hc_cache && hc_norm_valid && next_q8;
    }
}

void Qwen4Runtime::seal_slot_committed_blocks(int slot, int committed_pos) {
    require_valid_slot(slot, "qwen4::seal_slot_committed_blocks");
    if (!kv::is_sealed(state_->kv_fmt)) return;
    const int target = sealed_blocks_at(committed_pos);
    const bool has_slot_vec = static_cast<std::size_t>(slot) < state_->slots.size();
    int& cur_sealed = has_slot_vec ? state_->slots[static_cast<std::size_t>(slot)].sealed_blocks
                                   : state_->sealed_blocks;
    if (target <= cur_sealed) return;
    const int b_start = cur_sealed;
    const int n_blocks = target - b_start;
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const kernels::attn::GqaShape shape{
        .q_heads = local_model_.q_heads,
        .kv_heads = local_model_.kv_heads,
        .head_dim = local_model_.head_dim,
    };
    for (const StageState& st : state_->stages) {
        const int nf = st.num_full();
        if (nf <= 0) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        const StageSlotState* const ss =
            (static_cast<std::size_t>(slot) < st.slots.size())
                ? &st.slots[static_cast<std::size_t>(slot)]
                : nullptr;
        for (int base = 0; base < nf; base += kv::k_max_full_visits) {
            const int count = std::min(kv::k_max_full_visits, nf - base);
            kernels::attn::GqaSealBlocks seal{};
            seal.format = state_->kv_fmt;
            seal.b_start = b_start;
            seal.n_blocks = n_blocks;
            seal.layers = count;
            for (int i = 0; i < count; ++i) {
                const auto f = static_cast<std::size_t>(
                    full_attn_index(st.full_layers[static_cast<std::size_t>(base + i)], iv));
                seal.k_cache[i] = (ss && ss->kv_k[f]) ? ss->kv_k[f] : st.kv_k[f];
                seal.v_cache[i] = (ss && ss->kv_v[f]) ? ss->kv_v[f] : st.kv_v[f];
                seal.aux_cache[i] = (ss && ss->kv_aux[f]) ? ss->kv_aux[f] : st.kv_aux[f];
                seal.k_win[i] = (ss && ss->kv_k_win[f]) ? ss->kv_k_win[f] : st.kv_k_win[f];
                seal.v_win[i] = (ss && ss->kv_v_win[f]) ? ss->kv_v_win[f] : st.kv_v_win[f];
            }
            seal.shape = shape;
            kernels::attn::gqa_seal_blocks(seal, st.stream.get());
        }
    }
    cur_sealed = target;
    if (slot == 0) state_->sealed_blocks = target;
}

void Qwen4Runtime::seal_committed_blocks(int committed_pos) {
    if (!state_->slots.empty()) {
        state_->slots[0].sealed_blocks = state_->sealed_blocks;
    }
    seal_slot_committed_blocks(0, committed_pos);
    if (!state_->slots.empty()) {
        state_->sealed_blocks = state_->slots[0].sealed_blocks;
    }
}

void Qwen4Runtime::emit_decode_segment(nn::Ctx& c, const StageState& st, const DecodeSegment& seg,
                                       int m, bool record_snapshots, bool sparse_qsa,
                                       int qsa_block_bucket, int b_bucket, HeadMode head_mode,
                                       bool with_penalty, int top_k,
                                       const TreeRunCtx* tree) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const bool batched = b_bucket >= 1;
    const int m_stride = batched ? (m / b_bucket) : m;
    const bool solo_tree = (tree != nullptr && tree->active && !tree->batched);
    SEPPIA_CHECK((b_bucket == 0 && m >= 1) ||
                     (b_bucket >= 1 && m_stride >= 1 && m == b_bucket * m_stride),
                 "qwen4::emit_decode_segment: m must equal b_bucket * m_stride");

    nn::Tensor<__nv_bfloat16> hc_state{st.dev_hc_mid, m, hc_dim};
    if (seg.first) {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, m, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->stages[static_cast<std::size_t>(st.stage_idx)].embed;
            emb.paths = &cfg_.profile.precision.paths;
            const int32_t* const tok_ptr =
                (solo_tree && tree->tokens_dev != nullptr)
                    ? tree->tokens_dev
                    : ((batched && st.dev_batch_input != nullptr) ? st.dev_batch_input->tokens
                                                                  : st.dev_tokens);
            emb_out = emb(c, tok_ptr, m);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count,
                                          c.stream);
        }
    }

    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    uint16_t* const taps = st.head ? state_->dev_taps : nullptr;
    const bool shard_head = is_sharded_head();
    const bool fuse_head = seg.last && (st.head || shard_head);
    const int64_t* const pos_dev = batched ? nullptr : st.dev_pos;
    const int run_slot = solo_tree ? tree->slot : 0;
    for (int il = seg.begin; il < seg.end; ++il) {
        run_layer(c, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(st, il, seg.end, fuse_head),
                  next_layer_wants_hc_q8(st, il, seg.end, fuse_head, m), 0, pos_dev, nullptr,
                  false, sparse_qsa, record_snapshots, taps, qsa_block_bucket, b_bucket, m_stride,
                  run_slot, -1, nullptr, nullptr, nullptr, nullptr, nullptr, tree);
    }
    if (!fuse_head) return;

    const HcWeights& stage_hc_head =
        weights_->stages[static_cast<std::size_t>(st.stage_idx)].hc_head;
    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (st.head && last_slot >= 0) ? state_->dev_taps : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, stage_hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8, &st);
    if (!shard_head) {
        if (head_mode == HeadMode::pruned_argmax) {
            SEPPIA_CHECK(state_->pruned_head.ready && m <= state_->pruned_head_max_rows,
                         "qwen4::emit_decode_segment: pruned_argmax unavailable");
            if (!c.is_measuring()) {
                state_->pruned_head.argmax(final_h.data, m, state_->dev_argmax, c.stream, 0.0f);
            }
            return;
        }
        if (head_mode == HeadMode::pruned_topk) {
            SEPPIA_CHECK(state_->pruned_head.ready && m <= state_->pruned_head_max_rows &&
                             top_k >= 1 && top_k <= kernels::head::pruned::k_max_top_k,
                         "qwen4::emit_decode_segment: pruned_topk unavailable");
            if (!c.is_measuring()) {
                state_->pruned_head.topk(final_h.data, m, top_k, state_->dev_topk_ids,
                                         state_->dev_topk_vals, c.stream, false);
            }
            return;
        }
        if (head_mode == HeadMode::fused_argmax) {
            const weights::Dense& hw = weights_->lm_head;
            SEPPIA_CHECK(kernels::dense::supports_gemv_topk(hw, m, 1),
                         "qwen4::emit_decode_segment: fused_argmax requires supports_gemv_topk");
            auto hsc = c.scope();
            const int n_blocks = kernels::dense::gemv_topk_blocks(model_.vocab_size);
            auto stage_vals = c.alloc<float>(m, n_blocks);
            auto stage_ids = c.alloc<int32_t>(m, n_blocks);
            if (!c.is_measuring()) {
                kernels::dense::GemvTopkPenalty pen_arg{};
                if (with_penalty) {
                    pen_arg.state = st.dev_penalty_state;
                    pen_arg.draft_tokens = (m > 1) ? (st.dev_tokens + 1) : nullptr;
                    pen_arg.params_dev = st.dev_pen_cfg;
                }
                kernels::dense::gemv_topk(final_h.data, m, hidden, hw, model_.vocab_size, 1,
                                          stage_vals.data, stage_ids.data, cfg_.facts,
                                          cfg_.profile.precision.paths, c.stream, 0,
                                          with_penalty ? &pen_arg : nullptr);
                kernels_q4::reduce_topk1_argmax(stage_vals.data, stage_ids.data, m, n_blocks,
                                                state_->dev_argmax, c.stream);
            }
            return;
        }
        make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});
        return;
    }

    const int vocab_loc = head_vocab_loc();
    const int32_t row_off = st.spec.rank * vocab_loc;
    if (head_mode == HeadMode::sharded_argmax) {
        const weights::Dense& hw =
            weights_->stages[static_cast<std::size_t>(st.stage_idx)].lm_head;
        auto hsc = c.scope();
        if (kernels::dense::supports_gemv_topk(hw, m, 1)) {
            const int n_blocks = kernels::dense::gemv_topk_blocks(vocab_loc);
            auto stage_vals = c.alloc<float>(m, n_blocks);
            auto stage_ids = c.alloc<int32_t>(m, n_blocks);
            if (!c.is_measuring()) {
                kernels::dense::GemvTopkPenalty pen_arg{};
                if (with_penalty) {
                    pen_arg.state = st.dev_penalty_state;
                    pen_arg.draft_tokens = (m > 1) ? (st.dev_tokens + 1) : nullptr;
                    pen_arg.params_dev = st.dev_pen_cfg;
                }
                kernels::dense::gemv_topk(final_h.data, m, hidden, hw, vocab_loc, 1,
                                          stage_vals.data, stage_ids.data, cfg_.facts,
                                          cfg_.profile.precision.paths, c.stream, row_off,
                                          with_penalty ? &pen_arg : nullptr);
                kernels_q4::reduce_topk1_shard(stage_vals.data, stage_ids.data, m, n_blocks,
                                               st.dev_head_best, c.stream);
            }
        } else {
            make_stage_lm_head(st.stage_idx).forward(c, final_h, {st.dev_logits_shard, m, vocab_loc});
            if (!c.is_measuring()) {
                kernels_q4::argmax_shard_with_val(
                    st.dev_logits_shard, m, vocab_loc, row_off,
                    with_penalty ? st.dev_penalty_state : nullptr,
                    (with_penalty && m > 1) ? (st.dev_tokens + 1) : nullptr,
                    with_penalty ? st.dev_pen_cfg : nullptr, st.dev_head_best, c.stream);
            }
        }
        if (!c.is_measuring()) {
            const std::size_t best_bytes = static_cast<std::size_t>(m) * sizeof(kernels_q4::ValId);
            if (st.spec.rank > 0) {
                ar_.gather_to_rank0(st.spec.rank, st.dev_head_best, nullptr, best_bytes, c.stream);
            } else {
                ar_.gather_to_rank0(0, nullptr, st.dev_peer_best, best_bytes, c.stream);
                kernels_q4::reduce_sharded_argmax(st.dev_head_best, st.dev_peer_best, tp_size(), m,
                                                  state_->dev_argmax, c.stream);
            }
        }
        return;
    }

    make_stage_lm_head(st.stage_idx).forward(c, final_h, {st.dev_logits_shard, m, vocab_loc});
}

void Qwen4Runtime::gather_sharded_logits(int m, float* dst_logits_rank0) {
    const int tp = tp_size();
    SEPPIA_CHECK(is_sharded_head() && (tp == 2 || tp == 4) &&
                     state_->stages.size() == static_cast<std::size_t>(tp) &&
                     tp_logit_links_.size() == static_cast<std::size_t>(tp - 1),
                 "qwen4::gather_sharded_logits: requires sharded TP head");
    const StageState& st0 = state_->stages[0];
    const int vocab_loc = head_vocab_loc();
    const std::size_t shard_elems =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(vocab_loc);
    const std::size_t shard_bytes = shard_elems * sizeof(float);
    for (int r = 1; r < tp; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const StageState& st = state_->stages[ru];
        tp_logit_links_[ru - 1u].copy(st.dev_logits_shard,
                                      state_->dev_logits_peer + (ru - 1u) * shard_elems,
                                      shard_bytes, st.stream.get(), st0.stream.get());
    }
    const cuda::ScopedDevice guard(st0.spec.device);
    kernels_q4::interleave_logit_shards(st0.dev_logits_shard, state_->dev_logits_peer, tp,
                                        dst_logits_rank0, m, vocab_loc, st0.stream.get());
}

void Qwen4Runtime::transfer_hc(int from_stage, int rows) {
    const auto from = static_cast<std::size_t>(from_stage);
    StageState& src = state_->stages[from];
    StageState& dst = state_->stages[from + 1];
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const std::size_t bytes = static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(hc_count * model_.hidden) *
                              sizeof(__nv_bfloat16);
    links_[from].copy(src.dev_hc_mid, dst.dev_hc_mid, bytes, src.stream.get(), dst.stream.get());
}

void Qwen4Runtime::run_decode_segment(StageState& st, int seg_index, const DecodeSegment& seg,
                                      int m, bool use_graph, bool record_snapshots, bool sparse_qsa,
                                      int qsa_block_bucket, bool& graph_ok,
                                      const char*& graph_err, int b_bucket, HeadMode head_mode,
                                      bool with_penalty, int top_k, const TreeRunCtx* tree) {
    const cuda::ScopedDevice guard(st.spec.device);
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    bool has_full = false;
    for (int l = seg.begin; l < seg.end; ++l) {
        if (is_full_attn(l, iv)) {
            has_full = true;
            break;
        }
    }
    const bool seg_sparse = has_full && sparse_qsa;
    const int seg_qsa_bucket = seg_sparse ? qsa_block_bucket : 0;
    HeadMode eff_head = seg.last ? head_mode : HeadMode::full_logits;
    if (is_sharded_head() && seg.last && eff_head == HeadMode::full_logits) {
        eff_head = HeadMode::sharded_logits;
    }
    const bool eff_pen =
        (seg.last &&
         (eff_head == HeadMode::sharded_argmax || eff_head == HeadMode::fused_argmax))
            ? with_penalty
            : false;
    const int eff_top_k = (seg.last && eff_head == HeadMode::pruned_topk) ? top_k : 0;
    const bool tree_mode = (tree != nullptr && tree->active);
    if (use_graph) {
        kernels::dense::ensure_q8_scratch(st.stream.get());
        if (st.aux_stream) kernels::dense::ensure_q8_scratch(st.aux_stream.get());
    }
    auto emit = [&] {
        nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(),
                                  st.stream.get());
        emit_decode_segment(c, st, seg, m, record_snapshots, seg_sparse, seg_qsa_bucket, b_bucket,
                            eff_head, eff_pen, eff_top_k, tree);
    };
    if (!use_graph) {
        emit();
    } else {
        const GraphKey key{
            .m = m,
            .part = seg_index,
            .qsa_block_bucket = seg_qsa_bucket,
            .b_bucket = static_cast<uint8_t>(b_bucket),
            .head_mode = eff_head,
            .top_k = static_cast<uint8_t>(eff_top_k),
            .snapshots = record_snapshots,
            .sparse_qsa = seg_sparse,
            .with_penalty = eff_pen,
            .tree_mode = tree_mode,
        };
        const auto r = model::capture_or_replay(*st.graphs, key, st.stream.get(), emit);
        if (r.status == model::GraphReplay::fallback) {
            emit();
            graph_ok = false;
            if (graph_err == nullptr) graph_err = r.error ? r.error : "capture_fallback";
        }
    }
    if (state_->has_ple && !has_ple_uva() && st.front && seg.begin <= model_.ple_layer_idx &&
        model_.ple_layer_idx < seg.end) {
        st.ple_consumed_event.record(st.stream.get());
        st.ple_dev_in_use = true;
    }
}

const float* Qwen4Runtime::run_decode_batch_impl(int b_bucket, int m_stride,
                                                 const BatchInputStageSlot& batch_slot,
                                                 bool allow_graph, bool record_snapshots,
                                                 int max_end_pos, bool& out_graph_ok,
                                                 const char*& out_graph_err, HeadMode head_mode,
                                                 int top_k,
                                                 const BatchTreeStageSlot* batch_tree) {
    SEPPIA_CHECK((b_bucket == 1 || b_bucket == 2 || b_bucket == 3 || b_bucket == 4 ||
                  b_bucket == 8) &&
                     m_stride >= 1 && m_stride <= k_max_decode_m,
                 "qwen4::run_decode_batch_impl: invalid batch shape");
    const int m_total = b_bucket * m_stride;
    SEPPIA_CHECK(m_total <= state_->max_decode_rows &&
                     m_total <= kernels::dense::k_max_batched_decode_m,
                 "qwen4::run_decode_batch_impl: total rows exceed max_decode_rows");
    SEPPIA_CHECK(state_->host_batch_input_ring_pinned != nullptr,
                 "qwen4::run_decode_batch_impl: missing host_batch_input_ring_pinned");
    check_allreduce();

    const auto ring_slot = static_cast<std::size_t>(state_->batch_input_ring_slot);
    state_->batch_input_ring_slot = (state_->batch_input_ring_slot + 1) % k_input_stage_slots;
    for (StageState& st : state_->stages) {
        if (!st.batch_input_h2d_in_flight[ring_slot]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        st.batch_input_h2d_done[ring_slot].sync();
        st.batch_input_h2d_in_flight[ring_slot] = false;
    }
    BatchInputStageSlot* const host_slot = &state_->host_batch_input_ring_pinned[ring_slot];
    *host_slot = batch_slot;
    for (StageState& st : state_->stages) {
        SEPPIA_CHECK(st.dev_batch_input != nullptr,
                     "qwen4::run_decode_batch_impl: missing dev_batch_input");
        const cuda::ScopedDevice guard(st.spec.device);
        CUDA_CHECK(cudaMemcpyAsync(st.dev_batch_input, host_slot, sizeof(BatchInputStageSlot),
                                   cudaMemcpyHostToDevice, st.stream.get()));
        st.batch_input_h2d_done[ring_slot].record(st.stream.get());
        st.batch_input_h2d_in_flight[ring_slot] = true;
    }

    TreeRunCtx batch_tree_ctx{};
    if (batch_tree != nullptr) {
        SEPPIA_CHECK(!is_tp() && state_->stages.size() == 1 &&
                         state_->host_batch_tree_ring_pinned != nullptr &&
                         state_->stages[0].dev_batch_tree != nullptr,
                     "qwen4::run_decode_batch_impl: missing batched tree staging buffers");
        StageState& st0 = state_->stages[0];
        const cuda::ScopedDevice guard(st0.spec.device);
        const auto tr_slot = static_cast<std::size_t>(state_->batch_tree_ring_slot);
        state_->batch_tree_ring_slot = (state_->batch_tree_ring_slot + 1) % k_input_stage_slots;
        if (st0.batch_tree_h2d_in_flight[tr_slot]) {
            st0.batch_tree_h2d_done[tr_slot].sync();
            st0.batch_tree_h2d_in_flight[tr_slot] = false;
        }
        BatchTreeStageSlot* const host_tree = &state_->host_batch_tree_ring_pinned[tr_slot];
        *host_tree = *batch_tree;
        CUDA_CHECK(cudaMemcpyAsync(st0.dev_batch_tree, host_tree, sizeof(BatchTreeStageSlot),
                                   cudaMemcpyHostToDevice, st0.stream.get()));
        st0.batch_tree_h2d_done[tr_slot].record(st0.stream.get());
        st0.batch_tree_h2d_in_flight[tr_slot] = true;
        batch_tree_ctx.active = true;
        batch_tree_ctx.batched = true;
        batch_tree_ctx.tree_stride = m_stride;
        batch_tree_ctx.gdn_stash_bank = 0u;
        batch_tree_ctx.parents_i8_dev = st0.dev_batch_tree->parents_i8;
        batch_tree_ctx.parents_i32_dev = st0.dev_batch_tree->parents_i32;
        batch_tree_ctx.depths_i32_dev = st0.dev_batch_tree->depths_i32;
        batch_tree_ctx.attn_masks_dev = st0.dev_batch_tree->attn_masks;
    }
    const TreeRunCtx* const tree_ptr = batch_tree_ctx.active ? &batch_tree_ctx : nullptr;

    const std::span<const int32_t> tok_span(host_slot->tokens, static_cast<std::size_t>(m_total));
    stage_embed_if_host(tok_span);

    const bool need_staged_ple = state_->has_ple && !has_ple_uva();
    const bool has_split = need_staged_ple && model_.ple_layer_idx > 0;
    auto stage_ple_now = [&] {
        if (!need_staged_ple) return;
        stage_ple_batch_async(b_bucket, m_stride, *host_slot);
        for (StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            st.ple_ready_event.wait(st.stream.get());
        }
    };
    if (need_staged_ple && !has_split) stage_ple_now();

    const bool use_graph = allow_graph && graphs_enabled_;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool sparse_qsa = max_end_pos > idx_budget && (idx_budget / idx_ratio) > 0;
    const int qsa_block_bucket =
        sparse_qsa ? compute_qsa_block_bucket(max_end_pos, 0, idx_ratio, state_->max_qsa_blocks)
                   : 0;

    out_graph_ok = use_graph;
    out_graph_err = use_graph ? nullptr : (graphs_enabled_ ? "eager_requested" : "disabled by config");
    if (is_tp()) {
        const int tp = tp_size();
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const DecodeSegment& seg = segments_[i];
            std::array<bool, k_max_stages> ok{};
            ok.fill(true);
            std::array<const char*, k_max_stages> err{};
            tp_pool_.run_all(tp, [&](int r) {
                const auto ru = static_cast<std::size_t>(r);
                run_decode_segment(state_->stages[ru], static_cast<int>(i), seg, m_total, use_graph,
                                   record_snapshots, sparse_qsa, qsa_block_bucket, ok[ru], err[ru],
                                   b_bucket, head_mode, false, top_k);
            });
            if (use_graph) {
                for (int r = 0; r < tp; ++r) {
                    const auto ru = static_cast<std::size_t>(r);
                    out_graph_ok = out_graph_ok && ok[ru];
                    if (out_graph_err == nullptr && err[ru] != nullptr) out_graph_err = err[ru];
                }
            }
            if (static_cast<int>(i) == ple_split_segment_) stage_ple_now();
        }
        if (is_sharded_head()) gather_sharded_logits(m_total, state_->dev_logits);
        check_allreduce();
    } else {
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const DecodeSegment& seg = segments_[i];
            StageState& st = state_->stages[static_cast<std::size_t>(seg.stage)];
            bool seg_ok = true;
            const char* seg_err = nullptr;
            run_decode_segment(st, static_cast<int>(i), seg, m_total, use_graph, record_snapshots,
                               sparse_qsa, qsa_block_bucket, seg_ok, seg_err, b_bucket, head_mode,
                               false, top_k, tree_ptr);
            if (use_graph) {
                out_graph_ok = out_graph_ok && seg_ok;
                if (out_graph_err == nullptr) out_graph_err = seg_err;
            }
            if (static_cast<int>(i) == ple_split_segment_) stage_ple_now();
            if (i + 1 < segments_.size() && segments_[i + 1].stage != segments_[i].stage) {
                transfer_hc(segments_[i].stage, m_total);
            }
        }
    }

    if (use_graph) {
        if (record_snapshots) {
            perf::state().spec_graph.hit(out_graph_ok, out_graph_err);
        } else {
            perf::state().decode_graph.hit(out_graph_ok, out_graph_err);
        }
    } else if (!graphs_enabled_) {
        if (record_snapshots) {
            perf::state().spec_graph.hit(false, "disabled by config", false);
        } else {
            perf::state().decode_graph.hit(false, "disabled by config", false);
        }
    }
    return state_->dev_logits;
}

const float* Qwen4Runtime::run_decode_impl(int m, bool allow_graph, bool record_snapshots,
                                           HeadMode head_mode, bool with_penalty, int top_k) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4: decode width out of range");
    check_allreduce();

    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                            static_cast<std::size_t>(m));
    const bool need_staged_ple = state_->has_ple && !has_ple_uva();
    const bool has_split = need_staged_ple && model_.ple_layer_idx > 0;
    auto stage_ple_now = [&] {
        if (!need_staged_ple) return;
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        const int hist_len = static_cast<int>(state_->token_history.size());
        const int take = std::min(n_prev, hist_len);
        const std::span<const int32_t> prev_span(
            take > 0 ? (state_->token_history.data() + (hist_len - take)) : nullptr,
            static_cast<std::size_t>(take));
        stage_ple_async(tok_span, prev_span);
        for (StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            st.ple_ready_event.wait(st.stream.get());
        }
    };

    stage_embed_if_host(tok_span);
    if (need_staged_ple && !has_split) stage_ple_now();

    const bool use_graph = allow_graph && graphs_enabled_;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool sparse_qsa = (state_->cur_pos + m) > idx_budget && (idx_budget / idx_ratio) > 0;
    const int qsa_block_bucket =
        sparse_qsa ? compute_qsa_block_bucket(state_->cur_pos, m, idx_ratio, state_->max_qsa_blocks)
                   : 0;

    bool graph_ok = true;
    const char* graph_err = nullptr;
    if (is_tp()) {
        const int tp = tp_size();
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const DecodeSegment& seg = segments_[i];
            std::array<bool, k_max_stages> ok{};
            ok.fill(true);
            std::array<const char*, k_max_stages> err{};
            tp_pool_.run_all(tp, [&](int r) {
                const auto ru = static_cast<std::size_t>(r);
                run_decode_segment(state_->stages[ru], static_cast<int>(i), seg, m, use_graph,
                                   record_snapshots, sparse_qsa, qsa_block_bucket, ok[ru], err[ru],
                                   0, head_mode, with_penalty, top_k);
            });
            for (int r = 0; r < tp; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                graph_ok = graph_ok && ok[ru];
                if (graph_err == nullptr && err[ru] != nullptr) graph_err = err[ru];
            }
            if (static_cast<int>(i) == ple_split_segment_) stage_ple_now();
        }
        if (is_sharded_head() && head_mode == HeadMode::full_logits) {
            gather_sharded_logits(m, state_->dev_logits);
        }
        check_allreduce();
    } else {
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const DecodeSegment& seg = segments_[i];
            StageState& st = state_->stages[static_cast<std::size_t>(seg.stage)];
            run_decode_segment(st, static_cast<int>(i), seg, m, use_graph, record_snapshots,
                               sparse_qsa, qsa_block_bucket, graph_ok, graph_err, 0, head_mode,
                               with_penalty, top_k);
            if (static_cast<int>(i) == ple_split_segment_) stage_ple_now();
            if (i + 1 < segments_.size() && segments_[i + 1].stage != segments_[i].stage) {
                transfer_hc(segments_[i].stage, m);
            }
        }
    }

    if (!record_snapshots) {
        seal_committed_blocks(state_->cur_pos + m);
    }

    if (use_graph) {
        if (record_snapshots) {
            perf::state().spec_graph.hit(graph_ok, graph_err);
        } else {
            perf::state().decode_graph.hit(graph_ok, graph_err);
        }
    } else if (!graphs_enabled_) {
        if (record_snapshots) {
            perf::state().spec_graph.hit(false, "disabled by config", false);
        } else {
            perf::state().decode_graph.hit(false, "disabled by config", false);
        }
    }
    return state_->dev_logits;
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                 "qwen4::prefill: prompt exceeds max_ctx_tokens");
    flush_pending_solo_gdn_fold();
    check_allreduce();

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const bool record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;

    const int chunk_cap = prefill_chunk_cap();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    StageState& front = state_->front();

    const bool rewound = (req.start_pos < static_cast<int>(state_->token_history.size())) ||
                         (req.start_pos < state_->cur_pos);
    if (req.start_pos < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(req.start_pos));
    }
    if (req.start_pos < state_->cur_pos) {
        state_->sealed_blocks = std::min(state_->sealed_blocks, sealed_blocks_at(req.start_pos));
    }
    if (rewound && !state_->slots.empty()) {
        SlotState& s0 = state_->slots[0];
        s0.suffix.truncate(req.start_pos);
        s0.suffix_aimd.reset();
        s0.draft_policy.on_loop_recovery();
        s0.decode.has_pending_tree = false;
        s0.decode.has_pending_tree_evict = false;
        s0.decode.has_pending_tree_meta = false;
        s0.decode.pending_tree_on_device = false;
    }

    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    struct EncodedImage {
        int begin = 0;
        int end = 0;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        const cuda::ScopedDevice guard(front.spec.device);
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile);
                const int nx = math::ceil_div(im.width_px, vk::k_tile);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = p;
                mrope_thw[off + 1] = p;
                mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    PlePrefetchGuard prefetch_guard{&state_->ple_prefetch};
    const bool use_direct_uva =
        state_->has_ple && has_ple_uva() && total < k_ple_uva_prefill_direct_max;
    const bool use_prefill_ple_buf =
        state_->has_ple && !use_direct_uva && state_->prefill_ple_max_stage_tokens > 0 &&
        static_cast<bool>(front.prefill_ple_dev_raw[0]) &&
        static_cast<bool>(front.prefill_ple_dev_raw[1]);

    const int ple_n_prev =
        state_->has_ple ? std::max(0, weights_->ple_table.params().ngram_size - 1) : 0;

    auto build_prev_after = [&](std::span<const int32_t> added,
                                std::array<int32_t, k_max_ple_ngram>& buf) -> std::span<const int32_t> {
        if (ple_n_prev <= 0) return {};
        const int hist_len = static_cast<int>(state_->token_history.size());
        const int add_len = static_cast<int>(added.size());
        const int take_add = std::min(ple_n_prev, add_len);
        const int take_hist = std::min(ple_n_prev - take_add, hist_len);
        int out_n = 0;
        for (int i = 0; i < take_hist; ++i) {
            buf[static_cast<std::size_t>(out_n++)] =
                state_->token_history[static_cast<std::size_t>(hist_len - take_hist + i)];
        }
        for (int i = 0; i < take_add; ++i) {
            buf[static_cast<std::size_t>(out_n++)] =
                added[static_cast<std::size_t>(add_len - take_add + i)];
        }
        return std::span<const int32_t>(buf.data(), static_cast<std::size_t>(out_n));
    };

    int cur_ple_slot = 0;
    bool cur_ple_submitted = false;
    bool next_ple_submitted = false;
    if (use_prefill_ple_buf && total > 0) {
        const int first_n = std::min(chunk_cap, total);
        std::array<int32_t, k_max_ple_ngram> p0{};
        submit_ple_prefetch(0, req.tokens.subspan(0, static_cast<std::size_t>(first_n)),
                            build_prev_after({}, p0));
        cur_ple_submitted = true;
    }

    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) {
            sync_legacy_to_slot0();
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        next_ple_submitted = false;
        bool cur_ple_h2d_done = false;
        auto prepare_staged_ple_for_chunk = [&] {
            if (!state_->has_ple || use_direct_uva || cur_ple_h2d_done) return;
            cur_ple_h2d_done = true;
            if (use_prefill_ple_buf) {
                if (!cur_ple_submitted) {
                    std::array<int32_t, k_max_ple_ngram> pcur{};
                    submit_ple_prefetch(cur_ple_slot, chunk_toks, build_prev_after({}, pcur));
                    cur_ple_submitted = true;
                }
                finish_ple_prefetch_h2d(cur_ple_slot, n);
                if (done + n < total && !req.cancel.is_requested()) {
                    const int next_n = std::min(chunk_cap, total - (done + n));
                    std::array<int32_t, k_max_ple_ngram> pnext{};
                    submit_ple_prefetch(
                        cur_ple_slot ^ 1,
                        req.tokens.subspan(static_cast<std::size_t>(done + n),
                                           static_cast<std::size_t>(next_n)),
                        build_prev_after(chunk_toks, pnext));
                    next_ple_submitted = true;
                }
            } else {
                std::array<int32_t, k_max_ple_ngram> pcur{};
                stage_ple_async(chunk_toks, build_prev_after({}, pcur));
            }
        };

        if (state_->has_ple && !use_direct_uva && ple_layer == 0) {
            prepare_staged_ple_for_chunk();
        }

        if (is_tp()) {
            const int tp = tp_size();
            StageState& st0 = state_->stages[0];
            std::array<nn::Ctx, k_max_stages> ctxs;
            std::array<nn::Tensor<__nv_bfloat16>, k_max_stages> hc_states{};
            std::array<nn::Tensor<__nv_bfloat16>, k_max_stages> hc_norms{};
            std::array<nn::Tensor<int32_t>, k_max_stages> mropes{};
            std::array<HcPrefillCache, k_max_stages> hc_caches{};
            nn::Tensor<uint16_t> taps0{};
            for (int r = 0; r < tp; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                StageState& st = state_->stages[ru];
                const cuda::ScopedDevice guard(st.spec.device);
                ctxs[ru] = nn::Ctx::over(st.prefill_scratch.data(),
                                         st.prefill_scratch.capacity_bytes(), st.stream.get());
                hc_states[ru] = ctxs[ru].alloc<__nv_bfloat16>(n, hc_dim);
                hc_norms[ru] = ctxs[ru].alloc<__nv_bfloat16>(n, hc_dim);
                if (r == 0 && record_taps) taps0 = ctxs[0].alloc<uint16_t>(n, num_taps_ * hidden);
                if (has_images) mropes[ru] = ctxs[ru].alloc<int32_t>(n, 3);
                hc_caches[ru] = alloc_hc_prefill_cache(ctxs[ru], n, hc_norms[ru]);
            }

            auto run_embed_rank = [&](StageState& st, nn::Ctx& c,
                                      nn::Tensor<__nv_bfloat16> hc_state, bool overlay_imgs) {
                auto sc = c.scope();
                nn::Embedding emb{};
                emb.table = weights_->stages[static_cast<std::size_t>(st.stage_idx)].embed;
                emb.paths = &cfg_.profile.precision.paths;
                nn::Tensor<__nv_bfloat16> emb_out{};
                if (weights_->embed_on_host) {
                    emb_out = emb.forward_host(c, safe_toks);
                } else {
                    auto tok_dev = c.alloc<int32_t>(n, 1);
                    CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, c.stream));
                    emb_out = emb(c, tok_dev.data, n);
                }
                if (overlay_imgs) {
                    for (const EncodedImage& ei : encoded_imgs) {
                        const int ov_lo = std::max(pos0, ei.begin);
                        const int ov_hi = std::min(pos0 + n, ei.end);
                        if (ov_lo < ov_hi) {
                            const std::size_t row_bytes =
                                static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                            const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                              static_cast<std::size_t>(ov_lo - ei.begin) *
                                                  row_bytes;
                            auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                        static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(
                                dst, src, static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                    }
                }
                kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                              c.stream);
            };

            if (has_images) {
                auto sc0 = ctxs[0].scope();
                nn::Tensor<__nv_bfloat16> emb0{};
                {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    CUDA_CHECK(cudaMemcpyAsync(
                        mropes[0].data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                        static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                        st0.stream.get()));
                    nn::Embedding emb{};
                    emb.table = weights_->stages[0].embed;
                    emb.paths = &cfg_.profile.precision.paths;
                    if (weights_->embed_on_host) {
                        emb0 = emb.forward_host(ctxs[0], safe_toks);
                    } else {
                        auto tok_dev = ctxs[0].alloc<int32_t>(n, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, ctxs[0].stream));
                        emb0 = emb(ctxs[0], tok_dev.data, n);
                    }
                    for (const EncodedImage& ei : encoded_imgs) {
                        const int ov_lo = std::max(pos0, ei.begin);
                        const int ov_hi = std::min(pos0 + n, ei.end);
                        if (ov_lo < ov_hi) {
                            const std::size_t row_bytes =
                                static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                            const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                              static_cast<std::size_t>(ov_lo - ei.begin) *
                                                  row_bytes;
                            auto* dst = reinterpret_cast<std::byte*>(emb0.data) +
                                        static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(
                                dst, src, static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                cudaMemcpyDeviceToDevice, ctxs[0].stream));
                        }
                    }
                    kernels_q4::broadcast_hc_init(emb0.data, hc_states[0].data, n, hidden, hc_count,
                                                  ctxs[0].stream);
                }
                SEPPIA_CHECK(vision_links_.size() == static_cast<std::size_t>(tp - 1),
                             "qwen4::prefill: missing TP vision links");
                const std::size_t emb_bytes =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden) *
                    sizeof(__nv_bfloat16);
                for (int r = 1; r < tp; ++r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st_r = state_->stages[ru];
                    auto scr = ctxs[ru].scope();
                    auto emb_r = ctxs[ru].alloc<__nv_bfloat16>(n, hidden);
                    {
                        const cuda::ScopedDevice guard(st_r.spec.device);
                        CUDA_CHECK(cudaMemcpyAsync(
                            mropes[ru].data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                            static_cast<std::size_t>(n) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st_r.stream.get()));
                    }
                    vision_links_[ru - 1u].copy(emb0.data, emb_r.data, emb_bytes, st0.stream.get(),
                                                st_r.stream.get());
                    {
                        const cuda::ScopedDevice guard(st_r.spec.device);
                        kernels_q4::broadcast_hc_init(emb_r.data, hc_states[ru].data, n, hidden,
                                                      hc_count, ctxs[ru].stream);
                    }
                }
            } else {
                tp_pool_.run_all(tp, [&](int r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st = state_->stages[ru];
                    const cuda::ScopedDevice guard(st.spec.device);
                    run_embed_rank(st, ctxs[ru], hc_states[ru], false);
                });
            }

            std::array<bool, k_max_stages> hc_norm_valid{};
            std::array<bool, k_max_stages> hc_q8_valid{};

            auto run_tp_range = [&](int l_begin, int l_end) {
                const int pslot = use_prefill_ple_buf ? cur_ple_slot : -1;
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                tp_pool_.run_all(tp, [&](int r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st = state_->stages[ru];
                    const cuda::ScopedDevice guard(st.spec.device);
                    HcPrefillCache* const cache_ptr = hc_caches[ru].active ? &hc_caches[ru] : nullptr;
                    for (int il = l_begin; il < l_end; ++il) {
                        run_layer(ctxs[ru], st, il, hc_states[ru], hc_norms[ru], hc_norm_valid[ru],
                                  hc_q8_valid[ru], next_layer_norm_w(st, il, l_end, false), false,
                                  pos0, nullptr, has_images ? mropes[ru].data : nullptr, true,
                                  false, false, (r == 0 && record_taps) ? taps0.data : nullptr, 0,
                                  1, 1, 0, pslot, nullptr, nullptr, nullptr, cache_ptr,
                                  next_layer_hc(st, il, l_end, false));
                        if (state_->has_ple && il == ple_layer) {
                            if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                                st.prefill_ple_consumed_event[psu].record(st.stream.get());
                                st.prefill_ple_dev_in_use[psu] = true;
                            } else {
                                st.ple_consumed_event.record(st.stream.get());
                                st.ple_dev_in_use = true;
                            }
                        }
                    }
                });
            };

            auto wait_ple_ready = [&] {
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                for (StageState& st : state_->stages) {
                    if (!st.front) continue;
                    const cuda::ScopedDevice guard(st.spec.device);
                    if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                        st.prefill_ple_ready_event[psu].wait(st.stream.get());
                    } else {
                        st.ple_ready_event.wait(st.stream.get());
                    }
                }
            };

            if (state_->has_ple && ple_layer > 0) {
                run_tp_range(0, ple_layer);
                prepare_staged_ple_for_chunk();
                wait_ple_ready();
                run_tp_range(ple_layer, model_.num_layers);
            } else {
                if (state_->has_ple && ple_layer == 0) wait_ple_ready();
                run_tp_range(0, model_.num_layers);
            }

            {
                const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
                if (record_taps && last_slot >= 0) {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    bool dummy_q8 = false;
                    (void)run_hc_mix(ctxs[0], weights_->stages[0].hc_head, hc_states[0], {},
                                     nullptr, false, false, taps0.data, num_taps_, last_slot,
                                     dummy_q8, &st0, hc_caches[0].active ? &hc_caches[0] : nullptr);
                }

                if (done + n == total) {
                    if (is_sharded_head()) {
                        const int vocab_loc = head_vocab_loc();
                        tp_pool_.run_all(tp, [&](int r) {
                            const auto ru = static_cast<std::size_t>(r);
                            StageState& st = state_->stages[ru];
                            const cuda::ScopedDevice guard(st.spec.device);
                            auto last_hc = ctxs[ru].alloc<__nv_bfloat16>(1, hc_dim);
                            kernels_q4::select_row_bf16(hc_states[ru].data, n - 1, hc_dim,
                                                        last_hc.data, ctxs[ru].stream);
                            bool dummy_q8 = false;
                            auto final_h =
                                run_hc_mix(ctxs[ru], weights_->stages[ru].hc_head, last_hc, {},
                                           nullptr, false, false, nullptr, 0, -1, dummy_q8, &st);
                            float* const out_dst =
                                (r == 0) ? state_->dev_logits : st.dev_logits_shard;
                            make_stage_lm_head(r).forward(ctxs[ru], final_h,
                                                          {out_dst, 1, vocab_loc});
                        });
                        const std::size_t shard_bytes =
                            static_cast<std::size_t>(vocab_loc) * sizeof(float);
                        for (int r = 1; r < tp; ++r) {
                            const auto ru = static_cast<std::size_t>(r);
                            const StageState& st = state_->stages[ru];
                            tp_logit_links_[ru - 1u].copy(
                                st.dev_logits_shard,
                                state_->dev_logits + ru * static_cast<std::size_t>(vocab_loc),
                                shard_bytes, st.stream.get(), st0.stream.get());
                        }
                    } else {
                        const cuda::ScopedDevice guard(st0.spec.device);
                        auto last_hc = ctxs[0].alloc<__nv_bfloat16>(1, hc_dim);
                        kernels_q4::select_row_bf16(hc_states[0].data, n - 1, hc_dim, last_hc.data,
                                                    ctxs[0].stream);
                        bool dummy_q8 = false;
                        auto final_h = run_hc_mix(ctxs[0], weights_->hc_head, last_hc, {}, nullptr,
                                                  false, false, nullptr, 0, -1, dummy_q8, &st0);
                        make_lm_head().forward(ctxs[0], final_h,
                                               {state_->dev_logits, 1, model_.vocab_size});
                    }
                }

                if (active_drafter != nullptr) {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    const uint16_t* tap_ptr =
                        record_taps ? taps0.data
                                    : (wants_raw_hc_
                                           ? reinterpret_cast<const uint16_t*>(hc_states[0].data)
                                           : nullptr);
                    active_drafter->note_prompt(safe_toks, tap_ptr, pos0, ctxs[0].stream);
                }
            }
            check_allreduce();
        } else {
            const __nv_bfloat16* prev_hc = nullptr;
            Stream prev_stream = nullptr;
            for (std::size_t si = 0; si < state_->stages.size(); ++si) {
                StageState& st = state_->stages[si];
                const cuda::ScopedDevice guard(st.spec.device);
                const Stream stream = st.stream.get();
                nn::Ctx c = nn::Ctx::over(st.prefill_scratch.data(),
                                          st.prefill_scratch.capacity_bytes(), stream);
                auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
                auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
                auto taps = (st.head && record_taps) ? c.alloc<uint16_t>(n, num_taps_ * hidden)
                                                     : nn::Tensor<uint16_t>{};
                auto mrope_dev = has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
                nn::Tensor<int32_t> uva_tok_dev{};
                nn::Tensor<int32_t> uva_prev_dev{};
                if (st.front && use_direct_uva) {
                    uva_tok_dev = c.alloc<int32_t>(n, 1);
                    uva_prev_dev = c.alloc<int32_t>(k_max_ple_ngram, 1);
                    wait_penalty_h2d_all();
                    std::memcpy(state_->host_penalty_tokens_pinned, chunk_toks.data(),
                                static_cast<std::size_t>(n) * sizeof(int32_t));
                    std::array<int32_t, k_max_ple_ngram> pcur{};
                    pack_ple_prev(state_->host_penalty_tokens_pinned + n, ple_n_prev,
                                  build_prev_after({}, pcur));
                    CUDA_CHECK(cudaMemcpyAsync(uva_tok_dev.data, state_->host_penalty_tokens_pinned,
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        uva_prev_dev.data, state_->host_penalty_tokens_pinned + n,
                        static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
                    st.penalty_h2d_done.record(stream);
                    st.penalty_h2d_in_flight = true;
                }
                if (has_images) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        mrope_dev.data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                        static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream));
                }
                if (st.front) {
                    auto sc = c.scope();
                    nn::Embedding emb{};
                    emb.table = weights_->stages[si].embed;
                    emb.paths = &cfg_.profile.precision.paths;
                    nn::Tensor<__nv_bfloat16> emb_out{};
                    if (weights_->embed_on_host) {
                        emb_out = emb.forward_host(c, safe_toks);
                    } else {
                        auto tok_dev = c.alloc<int32_t>(n, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, c.stream));
                        emb_out = emb(c, tok_dev.data, n);
                    }
                    for (const EncodedImage& ei : encoded_imgs) {
                        const int ov_lo = std::max(pos0, ei.begin);
                        const int ov_hi = std::min(pos0 + n, ei.end);
                        if (ov_lo < ov_hi) {
                            const std::size_t row_bytes =
                                static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                            const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                              static_cast<std::size_t>(ov_lo - ei.begin) *
                                                  row_bytes;
                            auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                        static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(
                                dst, src, static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                    }
                    kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                                  c.stream);
                } else {
                    links_[si - 1].copy(prev_hc, hc_state.data,
                                        static_cast<std::size_t>(n) * hc_dim *
                                            sizeof(__nv_bfloat16),
                                        prev_stream, stream);
                }

                bool hc_norm_valid = false;
                bool hc_q8_valid = false;
                HcPrefillCache hc_cache = alloc_hc_prefill_cache(c, n, hc_norm);
                HcPrefillCache* const hc_cache_ptr = hc_cache.active ? &hc_cache : nullptr;
                const int pslot = use_prefill_ple_buf ? cur_ple_slot : -1;
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
                    if (st.front && state_->has_ple && !use_direct_uva && il == ple_layer) {
                        if (ple_layer > 0) prepare_staged_ple_for_chunk();
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                            st.prefill_ple_ready_event[psu].wait(stream);
                        } else {
                            st.ple_ready_event.wait(stream);
                        }
                    }
                    run_layer(c, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                              next_layer_norm_w(st, il, st.spec.layer_end, false), false, pos0,
                              nullptr, has_images ? mrope_dev.data : nullptr, true, false, false,
                              (st.head && record_taps) ? taps.data : nullptr, 0, 1, 1, 0, pslot,
                              use_direct_uva ? uva_tok_dev.data : nullptr,
                              use_direct_uva ? uva_prev_dev.data : nullptr, nullptr, hc_cache_ptr,
                              next_layer_hc(st, il, st.spec.layer_end, false));
                    if (st.front && state_->has_ple && !use_direct_uva && il == ple_layer) {
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                            st.prefill_ple_consumed_event[psu].record(stream);
                            st.prefill_ple_dev_in_use[psu] = true;
                        } else {
                            st.ple_consumed_event.record(stream);
                            st.ple_dev_in_use = true;
                        }
                    }
                }

                if (st.head) {
                    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
                    if (record_taps && last_slot >= 0) {
                        bool dummy_q8 = false;
                        (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false,
                                         false, taps.data, num_taps_, last_slot, dummy_q8, &st,
                                         hc_cache_ptr);
                    }

                    if (done + n == total) {
                        auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
                        kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data,
                                                    c.stream);
                        bool dummy_q8 = false;
                        auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr,
                                                  false, false, nullptr, 0, -1, dummy_q8, &st);
                        make_lm_head().forward(c, final_h,
                                               {state_->dev_logits, 1, model_.vocab_size});
                    }

                    if (active_drafter != nullptr) {
                        const uint16_t* tap_ptr =
                            record_taps ? taps.data
                                        : (wants_raw_hc_
                                               ? reinterpret_cast<const uint16_t*>(hc_state.data)
                                               : nullptr);
                        active_drafter->note_prompt(safe_toks, tap_ptr, pos0, c.stream);
                    }
                }
                prev_hc = hc_state.data;
                prev_stream = stream;
            }
        }

        state_->token_history.insert(state_->token_history.end(), chunk_toks.begin(),
                                     chunk_toks.end());
        if (!state_->slots.empty()) {
            state_->slots[0].suffix.append(pos0, chunk_toks);
        }
        done += n;
        state_->cur_pos = pos0 + n;
        if (kv::is_sealed(state_->kv_fmt)) {
            const int chunk_sealed =
                std::max(kv::k_seal_sink_tokens,
                         pos0 + n - kv::k_seal_distance_tokens + kv::k_seal_block_tokens - 1) /
                kv::k_seal_block_tokens;
            state_->sealed_blocks = std::max(state_->sealed_blocks, chunk_sealed);
        }
        if (use_prefill_ple_buf) {
            cur_ple_slot ^= 1;
            cur_ple_submitted = next_ple_submitted;
        }
    }

    if (has_images) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
        encoded_imgs.clear();
    }

    sync_legacy_to_slot0();
    return PrefillResult{state_->dev_logits, done, false};
}

bool Qwen4Runtime::can_wide_suffix_verify(bool with_penalty, bool has_images) const noexcept {
    if (with_penalty || has_images || is_tp() || state_ == nullptr || state_->stages.size() != 1) {
        return false;
    }
    return state_->max_ctx > k_max_decode_m;
}

int Qwen4Runtime::wide_verify_min_draft() const noexcept {
    return (model_.experts >= 64) ? 28 : draft::k_suffix_aimd_min_tokens;
}

int Qwen4Runtime::wide_verify_max_draft() const noexcept {
    int cap = draft::k_suffix_wide_max_tokens;
    if (state_ != nullptr && state_->has_ple && !has_ple_uva()) {
        cap = std::min(cap, std::max(0, state_->ple_max_stage_tokens - 1));
    }
    return cap;
}

Qwen4Runtime::WideVerifyResult Qwen4Runtime::run_wide_suffix_verify(
    int slot, std::span<const int32_t> batch_tokens, int round_pos, bool record_taps,
    WideVerifyState& out_state) {
    const int m = static_cast<int>(batch_tokens.size());
    SEPPIA_CHECK(m >= 2 && m <= k_wide_verify_max_m && state_->stages.size() == 1 && !is_tp(),
                 "qwen4::run_wide_suffix_verify: invalid wide verify shape");
    SEPPIA_CHECK(round_pos >= 0 && round_pos + m <= state_->max_ctx,
                 "qwen4::run_wide_suffix_verify: range exceeds max_ctx_tokens");
    SEPPIA_CHECK(!state_->has_ple || has_ple_uva() || m <= state_->ple_max_stage_tokens,
                 "qwen4::run_wide_suffix_verify: batch exceeds PLE staging cap");
    require_valid_slot(slot, "qwen4::run_wide_suffix_verify");

    StageState& st = state_->stages[0];
    const cuda::ScopedDevice guard(st.spec.device);
    const Stream stream = st.stream.get();
    const auto sl_idx = static_cast<std::size_t>(slot);
    const StageSlotState& ss = st.slots[sl_idx];
    const SlotState& sl = state_->slots[sl_idx];

    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int nf = st.num_full();
    const int ng = st.num_gdn();
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_kv = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
    const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
    const int qkv_dim = 2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd;
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    out_state = WideVerifyState{};
    out_state.m = m;
    out_state.round_pos = round_pos;
    out_state.slot = slot;

    nn::Ctx c =
        nn::Ctx::over(st.prefill_scratch.data(), st.prefill_scratch.capacity_bytes(), stream);
    const bool need_seal_win_bak =
        sealed && nf > 0 && st.kv_win_bytes > 0 &&
        (round_pos + m > kv::k_seal_sink_tokens + kv::k_seal_ring_tokens);
    if (sealed) {
        out_state.b_end_sealed =
            std::max(kv::k_seal_sink_tokens,
                     round_pos + m - kv::k_seal_distance_tokens + kv::k_seal_block_tokens - 1) /
            kv::k_seal_block_tokens;
    }
    if (need_seal_win_bak) {
        auto win_ws = c.alloc_ws(static_cast<std::size_t>(nf) * 2u * st.kv_win_bytes);
        out_state.win_bak_base = win_ws.data;
        out_state.win_layer_bytes = st.kv_win_bytes;
        out_state.saved_seal_win = true;
        auto* bak = static_cast<std::byte*>(out_state.win_bak_base);
        for (int i = 0; i < nf; ++i) {
            const auto f = static_cast<std::size_t>(
                full_attn_index(st.full_layers[static_cast<std::size_t>(i)], iv));
            std::byte* const dst_k = bak + static_cast<std::size_t>(i) * 2u * st.kv_win_bytes;
            std::byte* const dst_v = dst_k + st.kv_win_bytes;
            CUDA_CHECK(cudaMemcpyAsync(dst_k, ss.kv_k_win[f], st.kv_win_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_v, ss.kv_v_win[f], st.kv_win_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (nf > 0) {
        auto tail_bak = c.alloc<float>(nf, ratio * idx_hd);
        auto k_idx_st = c.alloc<__nv_bfloat16>(nf * m, idx_kv * idx_hd);
        out_state.qsa_tail_bak = tail_bak.data;
        out_state.k_idx_stash = k_idx_st.data;
        const std::size_t tail_b =
            static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
        for (int i = 0; i < nf; ++i) {
            const auto f = static_cast<std::size_t>(
                full_attn_index(st.full_layers[static_cast<std::size_t>(i)], iv));
            CUDA_CHECK(cudaMemcpyAsync(
                out_state.qsa_tail_bak + static_cast<std::size_t>(i) * ratio * idx_hd,
                ss.qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (state_->has_ple) {
        out_state.ple_xnorm = c.alloc<__nv_bfloat16>(m, hc_dim).data;
    }
    if (ng > 0) {
        out_state.gdn_qkv_stash = c.alloc<__nv_bfloat16>(ng * m, qkv_dim).data;
        out_state.gdn_ba_stash = c.alloc<__nv_bfloat16>(ng * m, 2 * gdn_vh).data;
    }

    auto hc_state = c.alloc<__nv_bfloat16>(m, hc_dim);
    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    auto taps = (record_taps && num_taps_ > 0) ? c.alloc<uint16_t>(m, num_taps_ * hidden)
                                               : nn::Tensor<uint16_t>{};
    out_state.hc_state_dev = hc_state.data;
    out_state.taps_dev = taps.data;

    const bool use_uva_ple = state_->has_ple && has_ple_uva();
    nn::Tensor<int32_t> uva_tok_dev{};
    nn::Tensor<int32_t> uva_prev_dev{};
    if (state_->has_ple) {
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        std::span<const int32_t> prev_span{};
        if (slot == 0 && !state_->token_history.empty()) {
            const int hist_len = static_cast<int>(state_->token_history.size());
            const int take = std::min(n_prev, hist_len);
            prev_span = std::span<const int32_t>(state_->token_history.data() + (hist_len - take),
                                                 static_cast<std::size_t>(take));
        } else if (!sl.token_history.empty()) {
            const int hist_len = static_cast<int>(sl.token_history.size());
            const int take = std::min(n_prev, hist_len);
            prev_span = std::span<const int32_t>(sl.token_history.data() + (hist_len - take),
                                                 static_cast<std::size_t>(take));
        } else if (sl.prev_tokens_len > 0) {
            const int take = std::min(n_prev, sl.prev_tokens_len);
            prev_span = std::span<const int32_t>(sl.prev_tokens.data() + (sl.prev_tokens_len - take),
                                                 static_cast<std::size_t>(take));
        }
        if (use_uva_ple) {
            uva_tok_dev = c.alloc<int32_t>(m, 1);
            uva_prev_dev = c.alloc<int32_t>(k_max_ple_ngram, 1);
            wait_penalty_h2d_all();
            std::memcpy(state_->host_penalty_tokens_pinned, batch_tokens.data(),
                        static_cast<std::size_t>(m) * sizeof(int32_t));
            pack_ple_prev(state_->host_penalty_tokens_pinned + m, n_prev, prev_span);
            CUDA_CHECK(cudaMemcpyAsync(uva_tok_dev.data, state_->host_penalty_tokens_pinned,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(uva_prev_dev.data, state_->host_penalty_tokens_pinned + m,
                                       static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            st.penalty_h2d_done.record(stream);
            st.penalty_h2d_in_flight = true;
        } else {
            stage_ple_async(batch_tokens, prev_span);
        }
    }

    out_state.commit_ws_offset = math::align_up(c.scratch.offset, std::size_t{256});

    {
        auto sc = c.scope();
        nn::Embedding emb{};
        emb.table = weights_->stages[0].embed;
        emb.paths = &cfg_.profile.precision.paths;
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = emb.forward_host(c, batch_tokens);
        } else if (use_uva_ple) {
            emb_out = emb(c, uva_tok_dev.data, m);
        } else {
            auto tok_dev = c.alloc<int32_t>(m, 1);
            wait_penalty_h2d_all();
            std::memcpy(state_->host_penalty_tokens_pinned, batch_tokens.data(),
                        static_cast<std::size_t>(m) * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, state_->host_penalty_tokens_pinned,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            st.penalty_h2d_done.record(stream);
            st.penalty_h2d_in_flight = true;
            emb_out = emb(c, tok_dev.data, m);
        }
        kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count, stream);
    }

    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
        if (state_->has_ple && !use_uva_ple && il == ple_layer) {
            st.ple_ready_event.wait(stream);
        }
        run_layer(c, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(st, il, st.spec.layer_end, false), false, round_pos, nullptr,
                  nullptr, true, false, false, (record_taps && num_taps_ > 0) ? taps.data : nullptr,
                  0, 1, 1, slot, -1, use_uva_ple ? uva_tok_dev.data : nullptr,
                  use_uva_ple ? uva_prev_dev.data : nullptr, &out_state);
        if (state_->has_ple && !use_uva_ple && il == ple_layer) {
            st.ple_consumed_event.record(stream);
            st.ple_dev_in_use = true;
        }
    }

    {
        auto hsc = c.scope();
        const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
        uint16_t* const head_taps =
            (record_taps && num_taps_ > 0 && last_slot >= 0) ? taps.data : nullptr;
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                  head_taps, num_taps_, last_slot, dummy_q8, &st);
        if (state_->pruned_head.ready && state_->pruned_head_max_rows > 0) {
            const int tile_max = state_->pruned_head_max_rows;
            for (int off = 0; off < m; off += tile_max) {
                const int cur = std::min(tile_max, m - off);
                state_->pruned_head.argmax(final_h.row(off), cur, state_->dev_argmax + off, stream,
                                           0.0f);
            }
        } else {
            const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                               state_->head_counters, state_->head_counter_bytes};
            nn::Sampler arg_sampler{};
            const int tile_max = std::min(m, k_max_decode_m);
            for (int off = 0; off < m; off += tile_max) {
                const int cur = std::min(tile_max, m - off);
                make_lm_head().forward(c, final_h.slice(off, cur),
                                       {state_->dev_logits, cur, model_.vocab_size});
                arg_sampler.argmax(c, {state_->dev_logits, cur, model_.vocab_size},
                                   state_->dev_argmax + off, model_.vocab_size, hws);
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    int accepted = 0;
    const int k_draft = m - 1;
    while (accepted < k_draft &&
           state_->host_out_token_pinned[accepted] ==
               batch_tokens[static_cast<std::size_t>(accepted + 1)]) {
        ++accepted;
    }
    const int32_t next_tok = state_->host_out_token_pinned[accepted];
    const uint16_t* const out_taps =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(out_state.hc_state_dev)
                      : ((record_taps && num_taps_ > 0) ? out_state.taps_dev : nullptr);
    return WideVerifyResult{accepted, next_tok, out_taps, out_state.b_end_sealed};
}

void Qwen4Runtime::commit_wide_suffix_verify(const WideVerifyState& ws, int keep_n) {
    SEPPIA_CHECK(keep_n >= 1 && keep_n <= ws.m && state_->stages.size() == 1 && !is_tp(),
                 "qwen4::commit_wide_suffix_verify: invalid commit count");
    require_valid_slot(ws.slot, "qwen4::commit_wide_suffix_verify");

    StageState& st = state_->stages[0];
    const cuda::ScopedDevice guard(st.spec.device);
    const Stream stream = st.stream.get();
    const auto sl_idx = static_cast<std::size_t>(ws.slot);
    const StageSlotState& ss = st.slots[sl_idx];
    const StageWeights& sw = weights_->stages[0];

    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ng = st.num_gdn();
    const int nf = st.num_full();

    const std::size_t cap = st.prefill_scratch.capacity_bytes();
    SEPPIA_CHECK(ws.commit_ws_offset <= cap,
                 "qwen4::commit_wide_suffix_verify: commit workspace offset out of range");
    nn::Ctx cc = nn::Ctx::over(static_cast<std::byte*>(st.prefill_scratch.data()) +
                                   ws.commit_ws_offset,
                               cap - ws.commit_ws_offset, stream);

    if (ng > 0 && ws.gdn_qkv_stash != nullptr && ws.gdn_ba_stash != nullptr) {
        auto sc = cc.scope();
        const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
        const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
        const int gdn_hd = local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
        const int gdn_ck = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k;
        const int qkv_dim = 2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd;
        const int val_dim = gdn_vh * gdn_hd;
        auto dummy_out = cc.alloc<__nv_bfloat16>(keep_n, val_dim);
        for (int i = 0; i < ng; ++i) {
            const int il = st.gdn_layers[static_cast<std::size_t>(i)];
            const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
            const auto gi = static_cast<std::size_t>(gdn_index(il, iv));
            const kernels::gdn::Shape shape{
                .k_heads = gdn_kh,
                .v_heads = gdn_vh,
                .head_dim = gdn_hd,
                .conv_k = gdn_ck,
                .rms_eps = model_.rms_norm_eps,
                .head_map = lw.gdn.head_map,
                .persist_state_l2 = st.l2_persist_partition.active(),
            };
            const __nv_bfloat16* const qkv_ptr =
                ws.gdn_qkv_stash + gi * static_cast<std::size_t>(ws.m) * qkv_dim;
            const __nv_bfloat16* const ba_base =
                ws.gdn_ba_stash + gi * static_cast<std::size_t>(ws.m) * (2 * gdn_vh);
            const bool merged_ba = (lw.gdn.ba.data != nullptr);
            const __nv_bfloat16* const b_ptr = ba_base;
            const __nv_bfloat16* const a_ptr =
                merged_ba ? (ba_base + gdn_vh)
                          : (ba_base + static_cast<std::size_t>(ws.m) * gdn_vh);
            const int ba_stride = merged_ba ? (2 * gdn_vh) : gdn_vh;
            float* const conv_s = ss.gdn_conv[gi];
            float* const rec_s = ss.gdn_rec[gi];

            const bool can_prefill_conv =
                shape.head_dim == 128 && shape.conv_k == 4 && (qkv_dim & 3) == 0 &&
                (lw.gdn.conv_w == nullptr ||
                 (reinterpret_cast<std::uintptr_t>(lw.gdn.conv_w) & 15u) == 0u);
            auto lsc = cc.scope();
            if (can_prefill_conv) {
                auto wy_ws = cc.alloc_ws(kernels::gdn::prefill_conv_workspace_bytes(shape, keep_n));
                const kernels::gdn::PrefillConvArgs pca{
                    .qkv = qkv_ptr,
                    .qkv_stride = qkv_dim,
                    .conv_w = lw.gdn.conv_w,
                    .conv_state_in = conv_s,
                    .conv_state_out = conv_s,
                    .a = a_ptr,
                    .b = b_ptr,
                    .ba_stride = ba_stride,
                    .a_log = lw.gdn.a_log,
                    .dt_bias = lw.gdn.dt_bias,
                    .a_is_neg_exp = lw.gdn.a_is_neg_exp,
                    .state_in = rec_s,
                    .state_out = rec_s,
                    .out = dummy_out.data,
                    .tokens = keep_n,
                    .sms = cfg_.facts.sms,
                    .workspace = wy_ws.data,
                    .workspace_bytes = wy_ws.bytes,
                };
                kernels::gdn::prefill_conv(shape, pca, stream);
            } else {
                auto qkv_conv = cc.alloc<__nv_bfloat16>(keep_n, qkv_dim);
                kernels::gdn::conv1d_silu(qkv_ptr, lw.gdn.conv_w, conv_s, conv_s, qkv_conv.data,
                                          keep_n, qkv_dim, gdn_ck, stream);
                const int key_dim = shape.key_dim();
                kernels::gdn::recurrent_step_fused(
                    shape, qkv_conv.data, qkv_conv.data + key_dim, qkv_conv.data + 2 * key_dim,
                    qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr, lw.gdn.a_log, lw.gdn.dt_bias,
                    lw.gdn.a_is_neg_exp, rec_s, rec_s, dummy_out.data, keep_n, stream, nullptr, -1,
                    ba_stride);
            }
        }
    }

    if (state_->has_ple && ws.ple_xnorm != nullptr && ss.ple_conv != nullptr) {
        auto sc = cc.scope();
        const LayerWeights& ple_lw = sw.layers[static_cast<std::size_t>(model_.ple_layer_idx)];
        const PleParams& pp = weights_->ple_table.params();
        auto dummy_hc = cc.alloc<__nv_bfloat16>(keep_n, hc_dim);
        kernels_q4::ple_dilated_conv1d_silu_add(ws.ple_xnorm, ws.ple_xnorm, ple_lw.ple.conv_w,
                                                ss.ple_conv, ss.ple_conv, dummy_hc.data, keep_n,
                                                hc_dim, pp.conv_k, pp.ngram_size, stream, nullptr,
                                                -1);
    }

    if (nf > 0 && keep_n < ws.m && ws.qsa_tail_bak != nullptr && ws.k_idx_stash != nullptr) {
        const int ratio =
            model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
        const int idx_kv = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
        const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
        const int rotary_dim = model_.effective_rotary_dim();
        const std::size_t tail_b =
            static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
        for (int i = 0; i < nf; ++i) {
            const int il = st.full_layers[static_cast<std::size_t>(i)];
            const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
            const auto f = static_cast<std::size_t>(full_attn_index(il, iv));
            CUDA_CHECK(cudaMemcpyAsync(
                ss.qsa_k_tail[f], ws.qsa_tail_bak + static_cast<std::size_t>(i) * ratio * idx_hd,
                tail_b, cudaMemcpyDeviceToDevice, stream));
            kernels::attn::QsaIndexAppend app{};
            app.k_raw = ws.k_idx_stash + f * static_cast<std::size_t>(ws.m) * (idx_kv * idx_hd);
            app.k_norm_weight = lw.qsa.idx_k_norm;
            app.norm_eps = model_.rms_norm_eps;
            app.rotary_dim = rotary_dim;
            app.rope_theta = model_.rope_theta;
            app.head_dim = idx_hd;
            app.compress_ratio = ratio;
            app.tokens = keep_n;
            app.pos0 = ws.round_pos;
            app.pos_dev = nullptr;
            app.k_raw_tail = ss.qsa_k_tail[f];
            app.k_pool_fp8 = ss.qsa_k_pool[f];
            app.k_raw_tail_snap = nullptr;
            kernels::attn::qsa_index_append(app, stream);
        }
    }

    if (kv::is_sealed(state_->kv_fmt)) {
        const int ring_wrap = kv::k_seal_sink_tokens + kv::k_seal_ring_tokens;
        const int rej_begin = std::max(ring_wrap, ws.round_pos + keep_n);
        const int rej_end = ws.round_pos + ws.m;
        if (ws.saved_seal_win && ws.win_bak_base != nullptr && rej_begin < rej_end) {
            const int rej_count = rej_end - rej_begin;
            const int ring_start =
                (rej_begin - kv::k_seal_sink_tokens) & (kv::k_seal_ring_tokens - 1);
            const int part1 = std::min(rej_count, kv::k_seal_ring_tokens - ring_start);
            const int part2 = rej_count - part1;
            const int kv_heads = local_model_.kv_heads;
            const std::size_t row_bytes =
                static_cast<std::size_t>(local_model_.head_dim) * sizeof(uint16_t);
            const std::size_t head_stride =
                static_cast<std::size_t>(kv::k_seal_ring_tokens) * row_bytes;
            const auto* bak = static_cast<const std::byte*>(ws.win_bak_base);
            for (int i = 0; i < nf; ++i) {
                const auto f = static_cast<std::size_t>(
                    full_attn_index(st.full_layers[static_cast<std::size_t>(i)], iv));
                const std::byte* const bak_k =
                    bak + static_cast<std::size_t>(i) * 2u * ws.win_layer_bytes;
                const std::byte* const bak_v = bak_k + ws.win_layer_bytes;
                auto* const dst_k = static_cast<std::byte*>(ss.kv_k_win[f]);
                auto* const dst_v = static_cast<std::byte*>(ss.kv_v_win[f]);
                for (int g = 0; g < kv_heads; ++g) {
                    const std::size_t g_off = static_cast<std::size_t>(g) * head_stride;
                    const std::size_t off1 = g_off + static_cast<std::size_t>(ring_start) * row_bytes;
                    const std::size_t b1 = static_cast<std::size_t>(part1) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst_k + off1, bak_k + off1, b1,
                                               cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dst_v + off1, bak_v + off1, b1,
                                               cudaMemcpyDeviceToDevice, stream));
                    if (part2 > 0) {
                        const std::size_t b2 = static_cast<std::size_t>(part2) * row_bytes;
                        CUDA_CHECK(cudaMemcpyAsync(dst_k + g_off, bak_k + g_off, b2,
                                                   cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(dst_v + g_off, bak_v + g_off, b2,
                                                   cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
        }
        SlotState& sl = state_->slots[sl_idx];
        const int prev_sealed =
            (ws.slot == 0) ? std::max(sl.sealed_blocks, state_->sealed_blocks) : sl.sealed_blocks;
        sl.sealed_blocks = std::max(prev_sealed, ws.b_end_sealed);
        if (ws.slot == 0) state_->sealed_blocks = sl.sealed_blocks;
    }
}

}
