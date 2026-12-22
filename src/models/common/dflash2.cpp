#include "models/common/dflash2.h"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/convert.h"
#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "core/host/safetensors.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/suffix.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::dflash2 {
namespace {

constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;

struct CompactQ4View {
    const void* tiles = nullptr;
    int prefix_vocab = 0;
    int tier_vocab = 0;
    const int32_t* row_map = nullptr;
};

struct DraftView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    int valid_vocab = 0;
    int max_tokens = 0;
    float min_confidence = 0.0f;
    bool tree_mode = false;
    CompactQ4View compact_q4{};
    nn::Embedding embed{};
    nn::LmHead lm_head{};
    nn::RmsNorm<__nv_bfloat16> final_norm{};
    nn::RoPE rope{};
    nn::Linear selector_proj{};
    weights::Dense pred_codebook{};
    weights::Dense succ_codebook{};
    std::span<const LayerWeights> layers;
    std::span<const LayerKvRing> kv_rings;
    DeviceParams* params = nullptr;
    const __nv_bfloat16* embed_stage_dev = nullptr;
};

struct CommitView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    nn::Linear fc{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm{};
    nn::RoPE rope{};
    std::span<const LayerWeights> layers;
    std::span<const LayerKvRing> kv_rings;
};

struct BatchedDraftView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    int valid_vocab = 0;
    int max_tokens = 0;
    float min_confidence = 0.0f;
    bool embed_on_host = false;
    bool tree_mode = false;
    CompactQ4View compact_q4{};
    nn::Embedding embed{};
    nn::LmHead lm_head{};
    nn::RmsNorm<__nv_bfloat16> final_norm{};
    nn::RoPE rope{};
    nn::Linear selector_proj{};
    weights::Dense pred_codebook{};
    weights::Dense succ_codebook{};
    std::span<const LayerWeights> layers;
};

struct BatchedCommitView {
    const Config* cfg = nullptr;
    int ring_slots = 0;
    nn::Linear fc{};
    nn::RmsNorm<__nv_bfloat16> hidden_norm{};
    nn::RoPE rope{};
    std::span<const LayerWeights> layers;
};

bool lm_head_uses_topk_fallback(const weights::Dense& hw, int num_rows, int top_k,
                                bool use_compact_q4 = false) noexcept {
    if (use_compact_q4 && kernels::supports_q4_lm_head_topk(hw, num_rows, top_k)) return false;
    return !seppia::kernels::dense::supports_gemv_topk(hw, num_rows, top_k) &&
           !kernels::supports_q6k_lm_head_topk(hw, num_rows, top_k);
}

bool lm_head_uses_dequant_fallback(const weights::Dense& hw, int num_rows, int top_k,
                                   bool use_compact_q4 = false) noexcept {
    return lm_head_uses_topk_fallback(hw, num_rows, top_k, use_compact_q4) &&
           !seppia::kernels::dense::supports_gemv(hw, num_rows) &&
           hw.format != weights::DenseFormat::bf16;
}

bool is_stream_capturing(Stream stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

void note_lm_head_fallbacks(bool topk_fallback, bool dequant_fallback) {
    if (topk_fallback) {
        perf::state().note("draft_topk_fallback",
                           "dflash2 lm_head fell back to full fp32 logits + topk_candidates");
    }
    if (dequant_fallback) {
        perf::state().note("dequant_fallback",
                           "dflash2 lm_head dequantized to bf16 for gemm");
    }
}

nn::Linear make_linear_desc(int rows, int cols, weights::DenseFormat fmt, const gpu::Facts* facts,
                            const gpu::Paths* paths, int int4_group_elems = 128) noexcept {
    nn::Linear lin{};
    const int group_elems = (fmt == weights::DenseFormat::int4) ? int4_group_elems : 0;
    lin.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, rows, cols, group_elems, fmt};
    lin.facts = facts;
    lin.paths = paths;
    lin.chunk_rows = k_ctx_chunk_rows;
    lin.blas_workspace_bytes = k_blas_ws_bytes;
    return lin;
}

bool use_l2_hints(const gpu::Facts* facts, const gpu::Paths* paths) noexcept {
    return facts != nullptr && paths != nullptr &&
           paths->l2_hints == gpu::L2HintMode::evict_first && facts->has_l2_evict_first;
}

void linear_forward(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, y.data, false, c.stream,
                                    use_l2_hints(lin.facts, lin.paths));
        }
        return;
    }
    if (seppia::kernels::dense::supports_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_bf16(x.data, x.rows, lin.in_features(), lin.w, y.data,
                                              *lin.facts, *lin.paths, c.stream);
        }
        return;
    }
    lin.forward(c, x, y);
}

void linear_add_to(const nn::Linear& lin, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                   nn::Tensor<__nv_bfloat16> h) {
    if (kernels::supports_int4_gemv(lin.w, x.rows) && !lin.has_bias()) {
        if (!c.is_measuring()) {
            kernels::int4_gemv_bf16(x.data, x.rows, lin.w, h.data, true, c.stream,
                                    use_l2_hints(lin.facts, lin.paths));
        }
        return;
    }
    lin.add_to(c, x, h);
}

void mlp_run(const nn::Mlp& mlp, nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
             nn::Tensor<__nv_bfloat16> out, bool add_to_out) {
    if (!mlp.is_split_gate() && mlp.act == nn::Activation::swiglu && !mlp.fc1.has_bias() &&
        kernels::supports_int4_gemv_swiglu(mlp.fc1.w, x.rows)) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, mlp.hidden_features());
        if (!c.is_measuring()) {
            kernels::int4_gemv_swiglu_bf16(x.data, x.rows, mlp.fc1.w, act_buf.data, c.stream,
                                           use_l2_hints(mlp.fc1.facts, mlp.fc1.paths));
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    const bool fast_fc1 = !mlp.is_split_gate() && mlp.act == nn::Activation::swiglu &&
                          (kernels::supports_int4_gemv(mlp.fc1.w, x.rows) ||
                           seppia::kernels::dense::supports_gemv(mlp.fc1.w, x.rows));
    if (fast_fc1) {
        auto scope = c.scope();
        auto act_buf = c.alloc<__nv_bfloat16>(x.rows, mlp.hidden_features());
        {
            auto fc1_scope = c.scope();
            auto fc1_out = c.alloc<__nv_bfloat16>(x.rows, mlp.fc1.out_features());
            linear_forward(mlp.fc1, c, x, fc1_out);
            if (!c.is_measuring()) {
                seppia::kernels::norm::swiglu(fc1_out.data, act_buf.data, x.rows,
                                              mlp.hidden_features(), c.stream);
            }
        }
        if (add_to_out) linear_add_to(mlp.fc2, c, act_buf, out);
        else linear_forward(mlp.fc2, c, act_buf, out);
        return;
    }
    if (add_to_out) mlp.add_to(c, x, out);
    else mlp.forward(c, x, out);
}

weights::Dense slice_dense_rows(const weights::Dense& src, int row_begin, int row_count) {
    SEPPIA_CHECK(row_begin >= 0 && row_count > 0 && row_begin + row_count <= src.rows,
                 "dflash2: dense row slice out of range");
    weights::Dense out = src;
    out.rows = row_count;
    if (src.format == weights::DenseFormat::bf16) {
        const auto* base = static_cast<const std::byte*>(src.data);
        out.data = base + static_cast<std::size_t>(row_begin) * static_cast<std::size_t>(src.cols) *
                              sizeof(uint16_t);
        out.scales = nullptr;
    } else if (src.format == weights::DenseFormat::int8) {
        const auto* base = static_cast<const std::byte*>(src.data);
        const auto* sc = static_cast<const float*>(src.scales);
        out.data = base + static_cast<std::size_t>(row_begin) * static_cast<std::size_t>(src.cols);
        out.scales = sc + row_begin;
    } else if (src.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK((src.group_elems == 128 || src.group_elems == 32) && (src.cols % 128) == 0 &&
                         src.zeros == nullptr,
                     "dflash2: int4 row slice requires symmetric group-32 or group-128 weights");
        const auto* base = static_cast<const std::byte*>(src.data);
        const auto* sc = static_cast<const uint16_t*>(src.scales);
        out.data = base + static_cast<std::size_t>(row_begin) *
                              (static_cast<std::size_t>(src.cols) / 2u);
        out.scales = sc + static_cast<std::size_t>(row_begin) *
                              (static_cast<std::size_t>(src.cols) /
                               static_cast<std::size_t>(src.group_elems));
        out.zeros = nullptr;
        out.group_elems = src.group_elems;
    } else {
        throw std::invalid_argument("dflash2: unsupported weight format for row slice");
    }
    return out;
}

void run_lm_head_topk(const Config& cfg, const nn::LmHead& lm_head, int valid_vocab, nn::Ctx& c,
                      nn::Tensor<const __nv_bfloat16> pred_hidden, nn::Tensor<int32_t> cand_ids,
                      nn::Tensor<float> unary_logits, bool emit_notes = true,
                      const CompactQ4View* compact_q4 = nullptr) {
    const int num_rows = pred_hidden.rows;
    const int hidden = cfg.hidden_size;
    const int top_k = cfg.selector_top_k;
    auto head_scope = c.scope();
    const weights::Dense& base_hw = lm_head.w;
    const float pre_cap =
        (cfg.softcap_mode == SoftcapMode::before_correction) ? cfg.final_logit_softcapping : 0.0f;

    if (compact_q4 != nullptr && compact_q4->prefix_vocab > 0 &&
        (c.is_measuring() || compact_q4->tiles != nullptr) &&
        kernels::supports_q4_lm_head_topk(base_hw, num_rows, top_k)) {
        const int prefix_vocab = compact_q4->prefix_vocab;
        const int total_vocab = (compact_q4->tier_vocab > 0) ? compact_q4->tier_vocab : valid_vocab;
        const int q4_blocks = q4_topk_blocks(prefix_vocab);
        const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
        const int total_chunks = q4_blocks + hot_blocks;
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(num_rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(num_rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(num_rows, total_chunks * top_k);
        auto stage_ids = c.alloc<int32_t>(num_rows, total_chunks * top_k);
        if (!c.is_measuring()) {
            weights::Dense hot_w = base_hw;
            hot_w.row_map = compact_q4->row_map;
            kernels::q4_lm_head_topk(pred_hidden.data, num_rows, hidden, compact_q4->tiles,
                                     prefix_vocab, hot_w, total_vocab, top_k, q8_qs.data, q8_d.data,
                                     stage_vals.data, stage_ids.data, c.stream,
                                     use_l2_hints(lm_head.facts, lm_head.paths));
            kernels::topk_merge(stage_vals.data, stage_ids.data, num_rows, total_chunks, top_k,
                                cfg.output_multiplier, pre_cap, cand_ids.data, unary_logits.data,
                                c.stream, compact_q4->row_map);
        }
        return;
    }

    weights::Dense hw = base_hw;
    int eff_vocab = valid_vocab;
    const int32_t* merge_row_map = nullptr;
    if (compact_q4 != nullptr && compact_q4->row_map != nullptr && compact_q4->tier_vocab > 0) {
        hw.row_map = compact_q4->row_map;
        hw.rows = compact_q4->tier_vocab;
        eff_vocab = compact_q4->tier_vocab;
        merge_row_map = compact_q4->row_map;
    }

    if (seppia::kernels::dense::supports_gemv_topk(hw, num_rows, top_k)) {
        const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(eff_vocab);
        auto stage_vals = c.alloc<float>(num_rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(num_rows, n_blocks * top_k);
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv_topk(pred_hidden.data, num_rows, hidden, hw, eff_vocab,
                                              top_k, stage_vals.data, stage_ids.data,
                                              *lm_head.facts, *lm_head.paths, c.stream);
            kernels::topk_merge(stage_vals.data, stage_ids.data, num_rows, n_blocks, top_k,
                                cfg.output_multiplier, pre_cap, cand_ids.data, unary_logits.data,
                                c.stream, merge_row_map);
        }
        return;
    }
    if (kernels::supports_q6k_lm_head_topk(hw, num_rows, top_k)) {
        const int n_blocks = q6k_topk_blocks(eff_vocab);
        const int n_q8_blocks = hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(num_rows, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(num_rows, n_q8_blocks);
        auto stage_vals = c.alloc<float>(num_rows, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(num_rows, n_blocks * top_k);
        if (!c.is_measuring()) {
            kernels::q6k_lm_head_topk(pred_hidden.data, num_rows, hidden, hw, eff_vocab, top_k,
                                      q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                      c.stream, use_l2_hints(lm_head.facts, lm_head.paths));
            kernels::topk_merge(stage_vals.data, stage_ids.data, num_rows, n_blocks, top_k,
                                cfg.output_multiplier, pre_cap, cand_ids.data, unary_logits.data,
                                c.stream, merge_row_map);
        }
        return;
    }

    const bool should_note = !c.is_measuring() && emit_notes && !is_stream_capturing(c.stream);
    if (should_note) {
        perf::state().note("draft_topk_fallback",
                           "dflash2 lm_head fell back to full fp32 logits + topk_candidates");
    }

    const bool use_gemv = seppia::kernels::dense::supports_gemv(hw, num_rows);
    if (!use_gemv && base_hw.format == weights::DenseFormat::bf16 && hw.row_map != nullptr) {
        hw = base_hw;
        eff_vocab = valid_vocab;
        merge_row_map = nullptr;
    }

    auto logits = c.alloc<float>(num_rows, hw.rows);
    auto stage_vals = c.alloc<float>(num_rows, k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(num_rows, k_topk_chunks * top_k);
    if (use_gemv) {
        if (!c.is_measuring()) {
            seppia::kernels::dense::gemv(pred_hidden.data, num_rows, hidden, hw, logits.data,
                                         *lm_head.facts, *lm_head.paths, c.stream);
        }
    } else {
        const bool need_dequant = hw.format != weights::DenseFormat::bf16 || hw.row_map != nullptr;
        auto w_dq = need_dequant ? c.alloc<__nv_bfloat16>(hw.rows, hw.cols)
                                 : nn::Tensor<__nv_bfloat16>{};
        auto bws = c.alloc_ws(k_blas_ws_bytes);
        if (!c.is_measuring()) {
            const void* w_bf16 = hw.data;
            if (need_dequant) {
                if (should_note) {
                    perf::state().note("dequant_fallback",
                                       "dflash2 lm_head dequantized to bf16 for gemm");
                }
                seppia::kernels::dense::dequant_rows(hw, w_dq.data, c.stream);
                w_bf16 = w_dq.data;
            }
            seppia::kernels::blas::bf16_gemm(pred_hidden.data, hidden, w_bf16, hidden, logits.data,
                                             hw.rows, true, num_rows, hw.rows, hidden, bws.data,
                                             bws.bytes, c.stream, lm_head.paths->prefill_gemm,
                                             lm_head.facts->sms);
        }
    }
    if (!c.is_measuring()) {
        kernels::topk_candidates(logits.data, num_rows, eff_vocab, logits.cols, top_k,
                                 cfg.output_multiplier, pre_cap, stage_vals.data, stage_ids.data,
                                 cand_ids.data, unary_logits.data, c.stream, merge_row_map);
    }
}

void run_draft_graph(const DraftView& v, nn::Ctx& c, bool skip_unembed = false,
                     DFlash2::DraftIo* out_io = nullptr, bool emit_notes = true) {
    const Config& cfg = *v.cfg;
    const int blk = cfg.block_size;
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_group = cfg.conv_group_size;
    const int conv_proj_out = cfg.conv_proj_out();
    const int conv_side_off = conv_taps * cfg.conv_num_groups();
    const int num_pred = (v.max_tokens > 0) ? v.max_tokens : cfg.num_draft_tokens();
    const int top_k = cfg.selector_top_k;
    const int rank = cfg.selector_rank;
    const int sliding = cfg.use_sliding_window ? cfg.sliding_window : 0;

    auto residual = c.alloc<__nv_bfloat16>(blk, hidden);
    auto h = c.alloc<__nv_bfloat16>(blk, hidden);

    if (v.embed_stage_dev != nullptr) {
        if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(
                residual.data, v.embed_stage_dev,
                static_cast<std::size_t>(blk) * static_cast<std::size_t>(hidden) *
                    sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
            if (v.embed.has_norm()) {
                seppia::kernels::norm::rms_norm(residual.data, v.embed.norm_w, blk, hidden,
                                                v.embed.norm_eps, residual.data, c.stream);
            }
        }
    } else {
        v.embed.forward(c, v.params ? v.params->block_ids : nullptr, blk, residual);
    }
    v.layers[0].input_norm.forward(c, residual, h);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];

        {
            auto attn_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(blk, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(blk, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.attn_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.attn_conv_base, h_in.data,
                                          blk, hidden, blk, conv_taps, conv_group, conv_proj_out, 0,
                                          false, c.stream);
                }
            }

            auto attn_out = c.alloc<__nv_bfloat16>(blk, q_dim);
            {
                auto qkv_scope = c.scope();
                auto q = c.alloc<__nv_bfloat16>(blk, q_dim);
                auto k = c.alloc<__nv_bfloat16>(blk, kv_dim);
                auto v_blk = c.alloc<__nv_bfloat16>(blk, kv_dim);
                {
                    auto proj_scope = c.scope();
                    auto qkv = c.alloc<__nv_bfloat16>(blk, q_dim + 2 * kv_dim);
                    linear_forward(ly.qkv_proj, c, h_in, qkv);
                    if (!c.is_measuring()) {
                        kernels::fused_qkv_norm_rope(
                            qkv.data, ly.q_norm.weight, ly.k_norm.weight, q.data, k.data,
                            v_blk.data, blk, cfg.num_attention_heads, cfg.num_kv_heads,
                            cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, &v.params->prefix_len,
                            0, c.stream, &v.params->rope_pos_offset);
                    }
                }
                if (!c.is_measuring()) {
                    const LayerKvRing& kr = v.kv_rings[static_cast<std::size_t>(l)];
                    kernels::block_attention(q.data, k.data, v_blk.data, kr.k, kr.v,
                                             attn_out.data, blk, cfg.num_attention_heads,
                                             cfg.num_kv_heads, cfg.head_dim,
                                             &v.params->prefix_len, 0, v.ring_slots, sliding,
                                             cfg.is_causal, c.stream);
                }
            }

            if (conv_taps > 0) {
                auto o_out = c.alloc<__nv_bfloat16>(blk, hidden);
                linear_forward(ly.o_proj, c, attn_out, o_out);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        o_out.data, conv_coeffs.data,
                        ly.attn_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        ly.post_attn_norm.weight, residual.data, h.data, blk, hidden, blk,
                        conv_taps, conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps,
                        c.stream);
                }
            } else {
                linear_add_to(ly.o_proj, c, attn_out, residual);
                ly.post_attn_norm.forward(c, residual, h);
            }
        }

        const __nv_bfloat16* next_norm_w =
            (l + 1 < cfg.num_layers) ? v.layers[static_cast<std::size_t>(l + 1)].input_norm.weight
                                     : v.final_norm.weight;

        {
            auto mlp_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(blk, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(blk, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.mlp_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.mlp_conv_base, h_in.data,
                                          blk, hidden, blk, conv_taps, conv_group, conv_proj_out, 0,
                                          false, c.stream);
                }
            }
            if (conv_taps > 0) {
                auto mlp_out = c.alloc<__nv_bfloat16>(blk, hidden);
                mlp_run(ly.mlp, c, h_in, mlp_out, false);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        mlp_out.data, conv_coeffs.data,
                        ly.mlp_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        next_norm_w, residual.data, h.data, blk, hidden, blk, conv_taps,
                        conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps, c.stream);
                }
            } else {
                mlp_run(ly.mlp, c, h_in, residual, true);
                if (l + 1 < cfg.num_layers) {
                    v.layers[static_cast<std::size_t>(l + 1)].input_norm.forward(c, residual, h);
                } else {
                    v.final_norm.forward(c, residual, h);
                }
            }
        }
    }
    auto pred_hidden = cfg.shift_label ? h.slice(0, num_pred) : h.slice(1, num_pred);

    auto cand_ids = c.alloc<int32_t>(num_pred, top_k);
    auto unary_logits = c.alloc<float>(num_pred, top_k);
    auto h_sel = c.alloc<__nv_bfloat16>(num_pred, rank);
    linear_forward(v.selector_proj, c, pred_hidden, h_sel);
    if (out_io != nullptr) {
        out_io->pred_hidden = pred_hidden.data;
        out_io->cand_ids = cand_ids.data;
        out_io->unary_logits = unary_logits.data;
        out_io->h_sel = h_sel.data;
    }
    if (skip_unembed) return;

    const CompactQ4View* cq_ptr =
        (v.compact_q4.prefix_vocab > 0 || v.compact_q4.row_map != nullptr) ? &v.compact_q4
                                                                           : nullptr;
    run_lm_head_topk(cfg, v.lm_head, v.valid_vocab, c, pred_hidden, cand_ids, unary_logits,
                     emit_notes, cq_ptr);

    if (!c.is_measuring()) {
        const float post_cap = (cfg.softcap_mode == SoftcapMode::after_correction)
                                   ? cfg.final_logit_softcapping
                                   : 0.0f;
        if (v.tree_mode) {
            kernels::selector_tree(cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook,
                                   v.succ_codebook, v.params, num_pred, top_k, rank, post_cap,
                                   c.stream);
        } else {
            kernels::selector_walk(
                cand_ids.data, unary_logits.data, h_sel.data, v.pred_codebook, v.succ_codebook,
                &v.params->block_ids[0], 0, &v.params->temperature, 0.0f, &v.params->seed, 0,
                num_pred, top_k, rank, post_cap, v.params->draft_tokens, &v.params->draft_count,
                (v.min_confidence > 0.0f) ? v.params->draft_confidences : nullptr, v.min_confidence,
                c.stream);
        }
    }
}

void run_commit_graph(const CommitView& v, nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                      const int64_t* start_pos_dev, int64_t start_pos,
                      const int32_t* valid_rows_dev = nullptr) {
    if (rows <= 0) return;
    const Config& cfg = *v.cfg;
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;

    auto ctx_hidden = c.alloc<__nv_bfloat16>(rows, hidden);
    {
        auto fc_scope = c.scope();
        auto proj = c.alloc<__nv_bfloat16>(rows, hidden);
        nn::Tensor<const __nv_bfloat16> taps_t{taps_bf16_dev, rows, tap_cols};
        linear_forward(v.fc, c, taps_t, proj);
        v.hidden_norm.forward(c, proj, ctx_hidden);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];
        auto kv = c.alloc<__nv_bfloat16>(rows, 2 * kv_dim);
        linear_forward(ly.kv_proj, c, ctx_hidden, kv);
        if (!c.is_measuring()) {
            const LayerKvRing& kr = v.kv_rings[static_cast<std::size_t>(l)];
            kernels::fused_kv_norm_rope_store(kv.data, ly.k_norm.weight, kr.k, kr.v, rows,
                                              cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps,
                                              cfg.rope_theta, start_pos_dev, start_pos,
                                              v.ring_slots, c.stream, valid_rows_dev);
        }
    }
}

void run_batched_commit_graph(const BatchedCommitView& v, nn::Ctx& c,
                              const kernels::BatchCommitDevDesc* desc_dev, int total_rows) {
    if (total_rows <= 0) return;
    const Config& cfg = *v.cfg;
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();
    const int tap_cols = cfg.num_taps() * hidden;
    const std::size_t layer_kv_elems =
        static_cast<std::size_t>(v.ring_slots) * static_cast<std::size_t>(kv_dim);

    auto ctx_hidden = c.alloc<__nv_bfloat16>(total_rows, hidden);
    {
        auto fc_scope = c.scope();
        auto packed_taps = c.alloc<__nv_bfloat16>(total_rows, tap_cols);
        if (!c.is_measuring()) {
            kernels::pack_commit_taps_batched_dev(desc_dev, packed_taps.data, total_rows, tap_cols,
                                                  c.stream);
        }
        auto proj = c.alloc<__nv_bfloat16>(total_rows, hidden);
        linear_forward(v.fc, c, packed_taps, proj);
        v.hidden_norm.forward(c, proj, ctx_hidden);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        auto layer_scope = c.scope();
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];
        auto kv = c.alloc<__nv_bfloat16>(total_rows, 2 * kv_dim);
        linear_forward(ly.kv_proj, c, ctx_hidden, kv);
        if (!c.is_measuring()) {
            const std::size_t k_off = static_cast<std::size_t>(l) * 2u * layer_kv_elems;
            const std::size_t v_off = k_off + layer_kv_elems;
            kernels::fused_kv_norm_rope_store_batched_dev(
                kv.data, ly.k_norm.weight, desc_dev, k_off, v_off, total_rows, cfg.num_kv_heads,
                cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, v.ring_slots, c.stream);
        }
    }
}

void run_batched_draft_graph(const BatchedDraftView& v, nn::Ctx& c, int batch_size, int pred_k,
                             const kernels::BatchDraftWaveDesc* desc_dev,
                             bool skip_unembed = false, DFlash2::DraftIo* out_io = nullptr,
                             bool emit_notes = true) {
    if (batch_size <= 0) return;
    const Config& cfg = *v.cfg;
    const int num_pred = std::clamp(
        (pred_k > 0) ? pred_k : ((v.max_tokens > 0) ? v.max_tokens : cfg.num_draft_tokens()), 1,
        cfg.num_draft_tokens());
    const int eff_blk = cfg.is_causal
                            ? std::min(cfg.block_size, cfg.shift_label ? num_pred : (num_pred + 1))
                            : cfg.block_size;
    const int total_tokens = batch_size * eff_blk;
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_taps = cfg.conv_kernel_size;
    const int conv_group = cfg.conv_group_size;
    const int conv_proj_out = cfg.conv_proj_out();
    const int conv_side_off = conv_taps * cfg.conv_num_groups();
    const int total_pred = batch_size * num_pred;
    const int top_k = cfg.selector_top_k;
    const int rank = cfg.selector_rank;
    const int sliding = cfg.use_sliding_window ? cfg.sliding_window : 0;
    const std::size_t layer_kv_elems =
        static_cast<std::size_t>(v.ring_slots) * static_cast<std::size_t>(kv_dim);

    auto residual = c.alloc<__nv_bfloat16>(total_tokens, hidden);
    auto h = c.alloc<__nv_bfloat16>(total_tokens, hidden);

    if (v.embed_on_host) {
        if (!c.is_measuring()) {
            kernels::set_batch_draft_params_dev(desc_dev, batch_size, cfg.mask_token_id, eff_blk,
                                                num_pred, nullptr, c.stream, cfg.vocab_size);
            kernels::gather_embed_stage_batched_dev(desc_dev, residual.data, batch_size, eff_blk,
                                                    hidden, c.stream);
            if (v.embed.has_norm()) {
                seppia::kernels::norm::rms_norm(residual.data, v.embed.norm_w, total_tokens, hidden,
                                                v.embed.norm_eps, residual.data, c.stream);
            }
        }
    } else {
        auto emb_scope = c.scope();
        auto block_ids = c.alloc<int32_t>(total_tokens, 1);
        if (!c.is_measuring()) {
            kernels::set_batch_draft_params_dev(desc_dev, batch_size, cfg.mask_token_id, eff_blk,
                                                num_pred, block_ids.data, c.stream, cfg.vocab_size);
        }
        v.embed.forward(c, block_ids.data, total_tokens, residual);
    }
    v.layers[0].input_norm.forward(c, residual, h);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const LayerWeights& ly = v.layers[static_cast<std::size_t>(l)];

        {
            auto attn_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_tokens, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_tokens, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.attn_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.attn_conv_base, h_in.data,
                                          total_tokens, hidden, eff_blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }

            auto attn_out = c.alloc<__nv_bfloat16>(total_tokens, q_dim);
            {
                auto qkv_scope = c.scope();
                auto q = c.alloc<__nv_bfloat16>(total_tokens, q_dim);
                auto k = c.alloc<__nv_bfloat16>(total_tokens, kv_dim);
                auto v_blk = c.alloc<__nv_bfloat16>(total_tokens, kv_dim);
                {
                    auto proj_scope = c.scope();
                    auto qkv = c.alloc<__nv_bfloat16>(total_tokens, q_dim + 2 * kv_dim);
                    linear_forward(ly.qkv_proj, c, h_in, qkv);
                    if (!c.is_measuring()) {
                        kernels::fused_qkv_norm_rope_batched_dev(
                            qkv.data, ly.q_norm.weight, ly.k_norm.weight, q.data, k.data,
                            v_blk.data, batch_size, eff_blk, cfg.num_attention_heads,
                            cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta,
                            desc_dev, c.stream);
                    }
                }
                if (!c.is_measuring()) {
                    const std::size_t k_off = static_cast<std::size_t>(l) * 2u * layer_kv_elems;
                    const std::size_t v_off = k_off + layer_kv_elems;
                    kernels::block_attention_batched_dev(
                        q.data, k.data, v_blk.data, desc_dev, k_off, v_off, attn_out.data,
                        batch_size, eff_blk, cfg.num_attention_heads, cfg.num_kv_heads,
                        cfg.head_dim, v.ring_slots, sliding, cfg.is_causal, c.stream);
                }
            }

            if (conv_taps > 0) {
                auto o_out = c.alloc<__nv_bfloat16>(total_tokens, hidden);
                linear_forward(ly.o_proj, c, attn_out, o_out);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        o_out.data, conv_coeffs.data,
                        ly.attn_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        ly.post_attn_norm.weight, residual.data, h.data, total_tokens, hidden,
                        eff_blk, conv_taps, conv_group, conv_proj_out, conv_side_off,
                        cfg.rms_norm_eps, c.stream);
                }
            } else {
                linear_add_to(ly.o_proj, c, attn_out, residual);
                ly.post_attn_norm.forward(c, residual, h);
            }
        }

        const __nv_bfloat16* next_norm_w =
            (l + 1 < cfg.num_layers) ? v.layers[static_cast<std::size_t>(l + 1)].input_norm.weight
                                     : v.final_norm.weight;

        {
            auto mlp_scope = c.scope();
            auto conv_coeffs = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_tokens, conv_proj_out)
                                               : nn::Tensor<__nv_bfloat16>{};
            auto h_in = (conv_taps > 0) ? c.alloc<__nv_bfloat16>(total_tokens, hidden) : h;
            if (conv_taps > 0) {
                linear_forward(ly.mlp_conv_proj, c, h, conv_coeffs);
                if (!c.is_measuring()) {
                    kernels::grouped_conv(h.data, conv_coeffs.data, ly.mlp_conv_base, h_in.data,
                                          total_tokens, hidden, eff_blk, conv_taps, conv_group,
                                          conv_proj_out, 0, false, c.stream);
                }
            }
            if (conv_taps > 0) {
                auto mlp_out = c.alloc<__nv_bfloat16>(total_tokens, hidden);
                mlp_run(ly.mlp, c, h_in, mlp_out, false);
                if (!c.is_measuring()) {
                    kernels::grouped_conv_add_norm(
                        mlp_out.data, conv_coeffs.data,
                        ly.mlp_conv_base + static_cast<std::size_t>(conv_taps) * hidden,
                        next_norm_w, residual.data, h.data, total_tokens, hidden, eff_blk,
                        conv_taps, conv_group, conv_proj_out, conv_side_off, cfg.rms_norm_eps,
                        c.stream);
                }
            } else {
                mlp_run(ly.mlp, c, h_in, residual, true);
                if (l + 1 < cfg.num_layers) {
                    v.layers[static_cast<std::size_t>(l + 1)].input_norm.forward(c, residual, h);
                } else {
                    v.final_norm.forward(c, residual, h);
                }
            }
        }
    }

    auto pred_hidden = c.alloc<__nv_bfloat16>(total_pred, hidden);
    if (!c.is_measuring()) {
        kernels::gather_pred_hidden_batched(h.data, pred_hidden.data, batch_size, eff_blk,
                                            cfg.shift_label ? 0 : 1, num_pred, hidden, c.stream);
    }

    auto cand_ids = c.alloc<int32_t>(total_pred, top_k);
    auto unary_logits = c.alloc<float>(total_pred, top_k);
    auto h_sel = c.alloc<__nv_bfloat16>(total_pred, rank);
    linear_forward(v.selector_proj, c, pred_hidden, h_sel);
    if (out_io != nullptr) {
        out_io->pred_hidden = pred_hidden.data;
        out_io->cand_ids = cand_ids.data;
        out_io->unary_logits = unary_logits.data;
        out_io->h_sel = h_sel.data;
    }
    if (skip_unembed) return;

    const CompactQ4View* cq_ptr =
        (v.compact_q4.prefix_vocab > 0 || v.compact_q4.row_map != nullptr) ? &v.compact_q4
                                                                           : nullptr;
    run_lm_head_topk(cfg, v.lm_head, v.valid_vocab, c, pred_hidden, cand_ids, unary_logits,
                     emit_notes, cq_ptr);

    if (!c.is_measuring()) {
        const float post_cap = (cfg.softcap_mode == SoftcapMode::after_correction)
                                   ? cfg.final_logit_softcapping
                                   : 0.0f;
        if (v.tree_mode) {
            kernels::selector_tree_batched_dev(cand_ids.data, unary_logits.data, h_sel.data,
                                               v.pred_codebook, v.succ_codebook, desc_dev,
                                               batch_size, num_pred, top_k, rank, post_cap,
                                               c.stream);
        } else {
            kernels::selector_walk_batched_dev(cand_ids.data, unary_logits.data, h_sel.data,
                                               v.pred_codebook, v.succ_codebook, desc_dev,
                                               batch_size, num_pred, top_k, rank, post_cap,
                                               v.min_confidence > 0.0f, v.min_confidence, c.stream);
        }
    }
}

safetensors::Entry require_tensor(const safetensors::Bundle& bundle, std::string_view name) {
    if (auto e = bundle.find(name)) return e;
    const std::string prefixed = std::string("model.") + std::string(name);
    if (auto e = bundle.find(prefixed)) return e;
    if (name == "fc.weight") {
        if (auto e = bundle.find("encoder.fc.weight")) return e;
    } else if (name == "hidden_norm.weight") {
        if (auto e = bundle.find("encoder.output_norm_enc.weight")) return e;
    }
    throw std::runtime_error("dflash2: missing required tensor " + std::string(name));
}

void check_shape(const safetensors::TensorInfo& info, std::initializer_list<int64_t> want) {
    SEPPIA_CHECK(info.shape.size() == want.size(),
                 "dflash2: tensor rank mismatch for " + info.name);
    std::size_t idx = 0;
    for (int64_t d : want) {
        SEPPIA_CHECK(info.shape[idx] == d, "dflash2: tensor shape mismatch for " + info.name);
        ++idx;
    }
}

void upload_tensor_as_bf16(const safetensors::Entry& e, void* dst_dev, cuda::Uploader& uploader,
                           Stream stream) {
    const weights::Storage st = e->require_storage();
    if (st == weights::Storage::bf16) {
        const cuda::UploadSlice slice{
            e.file->mapped_file(),
            e->file_offset,
            e->bytes,
            dst_dev,
            nullptr,
        };
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        return;
    }
    const std::vector<float> vals = e.file->read_f32(e->name);
    std::vector<uint16_t> bf16(vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) bf16[i] = f32_to_bf16(vals[i]);
    const cuda::UploadSlice slice{
        nullptr,
        0,
        bf16.size() * sizeof(uint16_t),
        dst_dev,
        reinterpret_cast<const std::byte*>(bf16.data()),
    };
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

weights::Dense load_stacked_dense(std::span<const safetensors::Entry> entries,
                                  std::span<const int> row_counts, int cols,
                                  weights::DenseFormat fmt, cuda::Heap& heap,
                                  cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                  Stream stream, int int4_group_elems = 128) {
    int total_rows = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        check_shape(*entries[i].tensor, {row_counts[i], cols});
        total_rows += row_counts[i];
    }
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    void* bf16_dst =
        (fmt == weights::DenseFormat::bf16) ? heap.alloc(bf16_bytes, 256) : stage.data();
    SEPPIA_CHECK(fmt == weights::DenseFormat::bf16 || stage.bytes() >= bf16_bytes,
                 "dflash2: staging buffer too small for stacked matrix");

    std::size_t off_bytes = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::size_t part_bytes = static_cast<std::size_t>(row_counts[i]) *
                                       static_cast<std::size_t>(cols) * sizeof(uint16_t);
        upload_tensor_as_bf16(entries[i], static_cast<std::byte*>(bf16_dst) + off_bytes, uploader,
                              stream);
        off_bytes += part_bytes;
    }

    if (fmt == weights::DenseFormat::bf16) {
        return weights::Dense{bf16_dst, nullptr, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::bf16};
    }
    if (fmt == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cols % 128) == 0 && (int4_group_elems == 128 || int4_group_elems == 32),
                     "dflash2: int4 weights require cols % 128 == 0 and group 32 or 128");
        const std::size_t q_bytes =
            static_cast<std::size_t>(total_rows) * (static_cast<std::size_t>(cols) / 2u);
        const std::size_t s_bytes =
            static_cast<std::size_t>(total_rows) *
            (static_cast<std::size_t>(cols) / static_cast<std::size_t>(int4_group_elems)) *
            sizeof(uint16_t);
        void* q_dst = heap.alloc(q_bytes, 256);
        void* s_dst = heap.alloc(s_bytes, 256);
        if (int4_group_elems == 32) {
            kernels::quantize_int4_g32(static_cast<const __nv_bfloat16*>(stage.data()), total_rows,
                                       cols, static_cast<uint32_t*>(q_dst),
                                       static_cast<uint16_t*>(s_dst), stream);
        } else {
            kernels::quantize_int4_g128(static_cast<const __nv_bfloat16*>(stage.data()), total_rows,
                                        cols, static_cast<uint32_t*>(q_dst),
                                        static_cast<uint16_t*>(s_dst), stream);
        }
        return weights::Dense{q_dst, s_dst, nullptr, nullptr, total_rows, cols, int4_group_elems,
                              weights::DenseFormat::int4};
    }
    SEPPIA_CHECK(fmt == weights::DenseFormat::int8,
                 "dflash2: only bf16, int8, and int4 weights supported");
    void* q_dst =
        heap.alloc(static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols), 256);
    void* s_dst = heap.alloc(static_cast<std::size_t>(total_rows) * sizeof(float), 256);
    seppia::kernels::dense::quantize_int8_rows(stage.data(), total_rows, cols,
                                               static_cast<uint8_t*>(q_dst),
                                               static_cast<float*>(s_dst), stream);
    return weights::Dense{q_dst, s_dst, nullptr, nullptr, total_rows, cols, 0,
                          weights::DenseFormat::int8};
}

weights::Dense load_dense_matrix(const safetensors::Entry& e, int rows, int cols,
                                 weights::DenseFormat fmt, cuda::Heap& heap,
                                 cuda::DeviceBuffer& stage, cuda::Uploader& uploader,
                                 Stream stream, int int4_group_elems = 128) {
    const safetensors::Entry entries[1] = {e};
    const int row_counts[1] = {rows};
    return load_stacked_dense(entries, row_counts, cols, fmt, heap, stage, uploader, stream,
                              int4_group_elems);
}

std::size_t codebook_quant_stage_bytes(int rows, int cols, weights::DenseFormat fmt) noexcept {
    const std::size_t bf16_bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const CodebookLayout cb = plan_codebook_layout(rows, cols, fmt);
    return align_slot_bytes(bf16_bytes) + align_slot_bytes(cb.data_bytes) +
           align_slot_bytes(cb.scale_bytes);
}

weights::Dense load_codebook_to_host(const safetensors::Entry& e, int rows, int cols,
                                     weights::DenseFormat fmt, std::byte* host_data_dst,
                                     std::byte* host_scale_dst, void* dev_data_dst,
                                     void* dev_scale_dst, cuda::DeviceBuffer& stage,
                                     cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, {rows, cols});
    const bool is_bf16_storage = (e->require_storage() == weights::Storage::bf16);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t row_bf16_bytes = static_cast<std::size_t>(cols) * sizeof(uint16_t);
    const std::size_t total_bf16_bytes = static_cast<std::size_t>(rows) * row_bf16_bytes;
    if (is_bf16_storage) {
        SEPPIA_CHECK(e->bytes == total_bf16_bytes, "dflash2: codebook byte size mismatch");
    }

    if (fmt == weights::DenseFormat::bf16) {
        if (is_bf16_storage) {
            uploader.read_host(host_data_dst, e.file->mapped_file(), e->file_offset,
                               total_bf16_bytes);
        } else {
            const std::vector<float> vals = e.file->read_f32(e->name);
            SEPPIA_CHECK(vals.size() == elems, "dflash2: codebook float element count mismatch");
            auto* dst_u16 = reinterpret_cast<uint16_t*>(host_data_dst);
            for (std::size_t i = 0; i < elems; ++i) dst_u16[i] = f32_to_bf16(vals[i]);
        }
        return weights::Dense{dev_data_dst, nullptr, nullptr, nullptr, rows, cols, 0, fmt};
    }

    constexpr int k_max_chunk_rows = 16384;
    const CodebookLayout row_cb = plan_codebook_layout(1, cols, fmt);
    const std::size_t per_row_bytes = row_bf16_bytes + row_cb.data_bytes + row_cb.scale_bytes;
    const std::size_t max_rows = static_cast<std::size_t>(std::min(rows, k_max_chunk_rows));
    std::size_t fit_rows = 0;
    if (codebook_quant_stage_bytes(static_cast<int>(max_rows), cols, fmt) <= stage.bytes()) {
        fit_rows = max_rows;
    } else {
        const std::size_t max_pad = 3u * (k_slot_align - 1u);
        fit_rows = stage.bytes() > max_pad ? ((stage.bytes() - max_pad) / per_row_bytes) : 0u;
        if (fit_rows == 0 && codebook_quant_stage_bytes(1, cols, fmt) <= stage.bytes()) {
            fit_rows = 1;
        }
    }
    const int chunk_rows = static_cast<int>(std::min(max_rows, fit_rows));
    SEPPIA_CHECK(chunk_rows > 0 &&
                     codebook_quant_stage_bytes(chunk_rows, cols, fmt) <= stage.bytes(),
                 "dflash2: staging buffer too small for host codebook chunk");

    std::vector<uint16_t> converted_bf16;
    if (!is_bf16_storage) {
        const std::vector<float> vals = e.file->read_f32(e->name);
        SEPPIA_CHECK(vals.size() == elems, "dflash2: codebook float element count mismatch");
        converted_bf16.resize(elems);
        for (std::size_t i = 0; i < elems; ++i) converted_bf16[i] = f32_to_bf16(vals[i]);
    }

    auto* stage_base = static_cast<std::byte*>(stage.data());
    for (int row_off = 0; row_off < rows; row_off += chunk_rows) {
        const int n = std::min(chunk_rows, rows - row_off);
        const std::size_t bf16_bytes = static_cast<std::size_t>(n) * row_bf16_bytes;
        const std::size_t q_bytes = static_cast<std::size_t>(n) * row_cb.data_bytes;
        const std::size_t s_bytes = static_cast<std::size_t>(n) * row_cb.scale_bytes;

        void* chunk_bf16 = stage_base;
        void* chunk_q = stage_base + align_slot_bytes(bf16_bytes);
        void* chunk_s = static_cast<std::byte*>(chunk_q) + align_slot_bytes(q_bytes);

        const cuda::UploadSlice slice =
            is_bf16_storage
                ? cuda::UploadSlice{e.file->mapped_file(),
                                    e->file_offset + static_cast<uint64_t>(row_off) * row_bf16_bytes,
                                    bf16_bytes, chunk_bf16, nullptr}
                : cuda::UploadSlice{nullptr, 0, bf16_bytes, chunk_bf16,
                                    reinterpret_cast<const std::byte*>(converted_bf16.data()) +
                                        static_cast<std::size_t>(row_off) * row_bf16_bytes};
        uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
        if (fmt == weights::DenseFormat::int4) {
            kernels::quantize_int4_g128(static_cast<const __nv_bfloat16*>(chunk_bf16), n, cols,
                                        static_cast<uint32_t*>(chunk_q),
                                        static_cast<uint16_t*>(chunk_s), stream);
        } else {
            seppia::kernels::dense::quantize_int8_rows(chunk_bf16, n, cols,
                                                       static_cast<uint8_t*>(chunk_q),
                                                       static_cast<float*>(chunk_s), stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            host_data_dst + static_cast<std::size_t>(row_off) * row_cb.data_bytes, chunk_q, q_bytes,
            cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            host_scale_dst + static_cast<std::size_t>(row_off) * row_cb.scale_bytes, chunk_s,
            s_bytes, cudaMemcpyDeviceToHost, stream));
        cuda::sync_setup(stream);
    }

    const int group_elems = (fmt == weights::DenseFormat::int4) ? 128 : 0;
    return weights::Dense{dev_data_dst, dev_scale_dst, nullptr, nullptr, rows, cols, group_elems,
                          fmt};
}

const __nv_bfloat16* load_bf16_tensor(const safetensors::Entry& e,
                                      std::initializer_list<int64_t> want, cuda::Heap& heap,
                                      cuda::Uploader& uploader, Stream stream) {
    check_shape(*e.tensor, want);
    std::size_t elems = 1;
    for (int64_t d : want) elems *= static_cast<std::size_t>(d);
    void* dst = heap.alloc(elems * sizeof(uint16_t), 256);
    upload_tensor_as_bf16(e, dst, uploader, stream);
    return static_cast<const __nv_bfloat16*>(dst);
}

std::filesystem::path resolve_dflash2_path(const draft::Settings& settings,
                                           const std::filesystem::path& model_path) {
    if (settings.weights_path.has_value()) {
        if (auto dir = resolve_checkpoint_dir(*settings.weights_path)) return *dir;
        throw std::runtime_error("dflash2: invalid checkpoint path " +
                                 settings.weights_path->string());
    }
    for (const auto& candidate : {model_path / "dflash2", model_path}) {
        if (is_dflash2_checkpoint(candidate)) {
            if (auto dir = resolve_checkpoint_dir(candidate)) return *dir;
        }
    }
    throw std::runtime_error(
        "dflash2: no DFlash2 checkpoint found; pass --drafter-path <dflash2-dir>");
}

class HybridDFlash2 final : public draft::Drafter {
  public:
    HybridDFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                  const std::filesystem::path& model_path,
                  const draft::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream)
        : dflash2_(settings, facts, use_cuda_graphs, model_path, shared_weights, max_ctx_tokens,
                   stream),
          suffix_template_(std::max(max_ctx_tokens, draft::k_suffix_hist_cap)) {
        if (settings.suffix_corpus_path.has_value()) {
            suffix_template_.load_corpus(*settings.suffix_corpus_path);
        }
        corpus_fingerprint_ = suffix_template_.corpus_fingerprint();
        suffixes_.assign(1u, suffix_template_);
    }

    draft::Kind kind() const noexcept override { return draft::Kind::hybrid; }
    std::string_view display_name() const noexcept override { return "DFlash2 + Suffix drafter"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override {
        return dflash2_.requested_tap_layers();
    }
    int max_tokens() const noexcept override { return dflash2_.max_tokens(); }
    float resolved_min_confidence() const noexcept override {
        return dflash2_.resolved_min_confidence();
    }
    uint64_t fingerprint_hash() const noexcept override {
        uint64_t fp = math::fnv1a64("seppia.draft.hybrid_dflash2.v1");
        fp = math::hash_combine(fp, dflash2_.fingerprint_hash());
        fp = math::hash_combine(fp, corpus_fingerprint_);
        return fp;
    }
    draft::Proposal proposal_buffers() const noexcept override {
        return dflash2_.proposal_buffers();
    }

    bool supports_multi_slot() const noexcept override { return true; }
    int num_slots() const noexcept override { return dflash2_.num_slots(); }

    void configure_slots(int slots, Stream stream) override {
        const int prev_slots = dflash2_.num_slots();
        const int prev_ring = dflash2_.ring_slots();
        dflash2_.configure_slots(slots, stream);
        if (slots != prev_slots || dflash2_.ring_slots() != prev_ring ||
            static_cast<int>(suffixes_.size()) != slots) {
            suffixes_.assign(static_cast<std::size_t>(slots), suffix_template_);
        }
    }

    std::size_t extra_slot_vram_bytes(int max_ctx_tokens) const noexcept override {
        return dflash2_.extra_slot_vram_bytes(max_ctx_tokens);
    }

    std::size_t extra_slots_vram_bytes(int total_slots,
                                       int max_ctx_tokens) const noexcept override {
        return dflash2_.extra_slots_vram_bytes(total_slots, max_ctx_tokens);
    }

    draft::Proposal proposal_buffers_slot(int slot) const override {
        check_slot(slot);
        return dflash2_.proposal_buffers_slot(slot);
    }

    void reset(Stream stream) override { reset_slot(0, stream); }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override {
        note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
    }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        return propose_slot(0, anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        return advance_slot(0, verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                            first_verified_pos, temperature, seed, stream);
    }

    void finish_round(std::span<const int32_t> accepted_tokens,
                      const int32_t* accepted_tokens_dev, const uint16_t* verified_taps_bf16_dev,
                      int first_accepted_pos, Stream stream) override {
        finish_round_slot(0, accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                          first_accepted_pos, stream);
    }

    void save_checkpoint(Stream stream) override { save_checkpoint_slot(0, stream); }

    void restore_checkpoint(Stream stream) override { restore_checkpoint_slot(0, stream); }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override {
        return checkpoint_read_spans_slot(0);
    }

    std::vector<DeviceSpan> checkpoint_write_spans() override {
        return checkpoint_write_spans_slot(0);
    }

    std::span<const int32_t> context_tokens() const noexcept override {
        return dflash2_.context_tokens();
    }

    void adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        adopt_checkpoint_slot(0, ctx_tokens, stream);
    }

    void reset_slot(int slot, Stream stream) override {
        check_slot(slot);
        dflash2_.reset_slot(slot, stream);
        suffixes_[static_cast<std::size_t>(slot)].reset();
    }

    void note_prompt_slot(int slot, std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) override {
        check_slot(slot);
        if (!tokens.empty()) {
            suffixes_[static_cast<std::size_t>(slot)].append(start_token_pos, tokens);
        }
        dflash2_.note_prompt_slot(slot, tokens, taps_bf16_dev, start_token_pos, stream);
    }

    draft::Proposal propose_slot(int slot, int32_t anchor_token, int token_pos, float temperature,
                                 uint64_t seed, Stream stream) override {
        check_slot(slot);
        auto& suffix = suffixes_[static_cast<std::size_t>(slot)];
        const int32_t anchor_arr[1] = {draft::sanitize_token_id(anchor_token)};
        suffix.append(token_pos, anchor_arr);
        if (auto match = strong_suffix_match(suffix)) {
            return dflash2_.override_proposal_slot(
                slot,
                std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
                stream);
        }
        return dflash2_.propose_slot(slot, anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                 const int32_t* verified_tokens_dev,
                                 const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream stream) override {
        check_slot(slot);
        SEPPIA_CHECK(!verified_tokens.empty(),
                     "draft::hybrid_dflash2::advance: verified_tokens is empty");
        auto& suffix = suffixes_[static_cast<std::size_t>(slot)];
        suffix.append(first_verified_pos, verified_tokens);
        if (auto match = strong_suffix_match(suffix)) {
            const int commit_rows = static_cast<int>(verified_tokens.size());
            const int commit_start = first_verified_pos - 1;
            dflash2_.commit_taps_only_slot(slot, verified_taps_bf16_dev, commit_rows, commit_start,
                                           stream);
            return dflash2_.override_proposal_slot(
                slot,
                std::span<const int32_t>(match->tokens, static_cast<std::size_t>(match->count)),
                stream);
        }
        return dflash2_.advance_slot(slot, verified_tokens, verified_tokens_dev,
                                     verified_taps_bf16_dev, first_verified_pos, temperature, seed,
                                     stream);
    }

    void finish_round_slot(int slot, std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) override {
        check_slot(slot);
        if (!accepted_tokens.empty()) {
            suffixes_[static_cast<std::size_t>(slot)].append(first_accepted_pos, accepted_tokens);
        }
        dflash2_.finish_round_slot(slot, accepted_tokens, accepted_tokens_dev,
                                   verified_taps_bf16_dev, first_accepted_pos, stream);
    }

    void advance_batch(std::span<const draft::BatchAdvanceReq> reqs, Stream stream) override {
        if (reqs.empty()) return;
        const int n = static_cast<int>(reqs.size());
        SEPPIA_CHECK(n <= k_max_slots, "draft::hybrid_dflash2::advance_batch: too many requests");

        std::array<draft::BatchAdvanceReq, k_max_slots> df_reqs{};
        std::array<std::optional<draft::SuffixMatch>, k_max_slots> overrides{};
        for (int i = 0; i < n; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const draft::BatchAdvanceReq& r = reqs[iu];
            check_slot(r.slot);
            SEPPIA_CHECK(!r.verified_tokens.empty(),
                         "draft::hybrid_dflash2::advance_batch: verified_tokens is empty");
            auto& suffix = suffixes_[static_cast<std::size_t>(r.slot)];
            suffix.append(r.first_verified_pos, r.verified_tokens);
            df_reqs[iu] = r;
            if (!r.skip_draft) {
                if (auto match = strong_suffix_match(suffix)) {
                    overrides[iu] = *match;
                    df_reqs[iu].skip_draft = true;
                }
            }
        }

        dflash2_.advance_batch(
            std::span<const draft::BatchAdvanceReq>(df_reqs.data(), static_cast<std::size_t>(n)),
            stream);

        for (int i = 0; i < n; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            if (overrides[iu].has_value()) {
                const draft::SuffixMatch& m = *overrides[iu];
                const int req_cap = reqs[iu].max_draft_tokens;
                const int count = (req_cap > 0) ? std::min(m.count, req_cap) : m.count;
                (void)dflash2_.override_proposal_slot(
                    reqs[iu].slot,
                    std::span<const int32_t>(m.tokens, static_cast<std::size_t>(count)), stream,
                    req_cap);
            }
        }
    }

    void save_checkpoint_slot(int slot, Stream stream) override {
        check_slot(slot);
        dflash2_.save_checkpoint_slot(slot, stream);
        suffixes_[static_cast<std::size_t>(slot)].save_checkpoint();
    }

    void restore_checkpoint_slot(int slot, Stream stream) override {
        check_slot(slot);
        dflash2_.restore_checkpoint_slot(slot, stream);
        suffixes_[static_cast<std::size_t>(slot)].restore_checkpoint();
    }

    void clone_checkpoint_slot(int src_slot, int dst_slot, Stream stream) override {
        check_slot(src_slot);
        check_slot(dst_slot);
        dflash2_.clone_checkpoint_slot(src_slot, dst_slot, stream);
        if (src_slot != dst_slot) {
            auto& dst = suffixes_[static_cast<std::size_t>(dst_slot)];
            dst = suffixes_[static_cast<std::size_t>(src_slot)];
            dst.restore_checkpoint();
        }
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans_slot(int slot) const override {
        check_slot(slot);
        return dflash2_.checkpoint_read_spans_slot(slot);
    }

    std::vector<DeviceSpan> checkpoint_write_spans_slot(int slot) override {
        check_slot(slot);
        return dflash2_.checkpoint_write_spans_slot(slot);
    }

    std::span<const int32_t> context_tokens_slot(int slot) const override {
        check_slot(slot);
        return dflash2_.context_tokens_slot(slot);
    }

    void adopt_checkpoint_slot(int slot, std::span<const int32_t> ctx_tokens,
                               Stream stream) override {
        check_slot(slot);
        dflash2_.adopt_checkpoint_slot(slot, ctx_tokens, stream);
        auto& suffix = suffixes_[static_cast<std::size_t>(slot)];
        suffix.reset();
        suffix.save_checkpoint();
    }

  private:
    void check_slot(int slot) const {
        SEPPIA_CHECK(slot >= 0 && slot < static_cast<int>(suffixes_.size()),
                     "draft::hybrid_dflash2: slot out of range");
    }

    std::optional<draft::SuffixMatch> strong_suffix_match(
        const draft::SuffixIndex& suffix) const noexcept {
        const draft::SuffixMatch m = suffix.lookup(dflash2_.max_tokens());
        if (m.count < 3) return std::nullopt;
        const bool strong = m.from_corpus ? (m.match_len >= 8) : (m.match_len >= 7);
        if (!strong) return std::nullopt;
        return m;
    }

    DFlash2 dflash2_;
    draft::SuffixIndex suffix_template_;
    std::vector<draft::SuffixIndex> suffixes_;
    uint64_t corpus_fingerprint_ = 0;
};

}

std::size_t measure_draft_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                        int unembed_rows, weights::DenseFormat unembed_format,
                                        bool with_compact_q4) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_proj = cfg.conv_proj_out();
    const int heavy_grp = (weight_format == weights::DenseFormat::int4) ? 32 : 128;

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    std::vector<LayerKvRing> kv_rings(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.input_norm = {nullptr, cfg.rms_norm_eps};
        ly.post_attn_norm = {nullptr, cfg.rms_norm_eps};
        ly.q_norm = {nullptr, cfg.rms_norm_eps};
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.qkv_proj = make_linear_desc(q_dim + 2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.o_proj =
            make_linear_desc(hidden, q_dim, weight_format, nullptr, nullptr, heavy_grp);
        ly.mlp.fc1 = make_linear_desc(2 * cfg.intermediate_size, hidden, weight_format, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, cfg.intermediate_size, weight_format, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;
        if (cfg.conv_kernel_size > 0) {
            ly.attn_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
            ly.mlp_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
        }
    }

    static constexpr int32_t k_sentinel_row = 0;
    DraftView dv{};
    dv.cfg = &cfg;
    dv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    dv.valid_vocab = unembed_rows;
    const ShortlistTierPlan plan = plan_shortlist_tiers(unembed_rows, cfg.selector_top_k);
    if (with_compact_q4) {
        const int tv = (plan.count > 1) ? plan.vocabs[static_cast<std::size_t>(std::min(1, plan.count - 2))]
                                        : unembed_rows;
        const int pv = (tv > k_shortlist_hot_slots) ? (tv - k_shortlist_hot_slots) : tv;
        dv.compact_q4 = CompactQ4View{nullptr, pv, tv, &k_sentinel_row};
    }
    dv.embed.table = weights::Dense{nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, hidden, 0,
                                    weights::DenseFormat::bf16};
    const int unembed_grp = (unembed_format == weights::DenseFormat::int4) ? 128 : 0;
    dv.lm_head.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, unembed_rows, hidden,
                                  unembed_grp, unembed_format};
    dv.lm_head.blas_workspace_bytes = k_blas_ws_bytes;
    dv.final_norm = {nullptr, cfg.rms_norm_eps};
    dv.rope.params.theta = cfg.rope_theta;
    dv.rope.params.head_dim = cfg.head_dim;
    dv.selector_proj = make_linear_desc(cfg.selector_rank, hidden, weight_format, nullptr, nullptr);
    dv.layers = layers;
    dv.kv_rings = kv_rings;

    nn::Ctx c = nn::Ctx::measure();
    run_draft_graph(dv, c);
    std::size_t peak = c.total_bytes();
    if (!with_compact_q4 && plan.count > 1) {
        dv.compact_q4 =
            CompactQ4View{nullptr, 0, plan.vocabs[static_cast<std::size_t>(plan.count - 2)],
                          &k_sentinel_row};
        nn::Ctx c_pruned = nn::Ctx::measure();
        run_draft_graph(dv, c_pruned);
        peak = std::max(peak, c_pruned.total_bytes());
    }
    return peak;
}

std::size_t measure_commit_scratch_bytes(const Config& cfg, weights::DenseFormat weight_format,
                                         int max_chunk_rows) {
    cfg.validate();
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    std::vector<LayerKvRing> kv_rings(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
    }

    CommitView cv{};
    cv.cfg = &cfg;
    cv.ring_slots = cfg.effective_ring_slots(cfg.block_size);
    cv.fc = make_linear_desc(hidden, cfg.num_taps() * hidden, weight_format, nullptr, nullptr);
    cv.hidden_norm = {nullptr, cfg.rms_norm_eps};
    cv.rope.params.theta = cfg.rope_theta;
    cv.rope.params.head_dim = cfg.head_dim;
    cv.layers = layers;
    cv.kv_rings = kv_rings;

    nn::Ctx c = nn::Ctx::measure();
    run_commit_graph(cv, c, nullptr, max_chunk_rows, nullptr, 0);
    return c.total_bytes();
}

std::size_t measure_batched_draft_scratch_bytes(const Config& cfg,
                                                weights::DenseFormat weight_format,
                                                int unembed_rows,
                                                weights::DenseFormat unembed_format,
                                                int max_wave_slots, int max_tokens,
                                                bool with_compact_q4) {
    cfg.validate();
    const int wave_cap = std::clamp(max_wave_slots, 1, k_max_draft_wave_slots);
    const int hidden = cfg.hidden_size;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int conv_proj = cfg.conv_proj_out();
    const int heavy_grp = (weight_format == weights::DenseFormat::int4) ? 32 : 128;

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.input_norm = {nullptr, cfg.rms_norm_eps};
        ly.post_attn_norm = {nullptr, cfg.rms_norm_eps};
        ly.q_norm = {nullptr, cfg.rms_norm_eps};
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.qkv_proj = make_linear_desc(q_dim + 2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
        ly.o_proj = make_linear_desc(hidden, q_dim, weight_format, nullptr, nullptr, heavy_grp);
        ly.mlp.fc1 = make_linear_desc(2 * cfg.intermediate_size, hidden, weight_format, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.fc2 = make_linear_desc(hidden, cfg.intermediate_size, weight_format, nullptr,
                                      nullptr, heavy_grp);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;
        if (cfg.conv_kernel_size > 0) {
            ly.attn_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
            ly.mlp_conv_proj = make_linear_desc(conv_proj, hidden, weight_format, nullptr, nullptr);
        }
    }

    static constexpr int32_t k_sentinel_row = 0;
    BatchedDraftView dv{};
    dv.cfg = &cfg;
    dv.ring_slots = cfg.effective_ring_slots(cfg.block_size, std::max(2, wave_cap));
    dv.valid_vocab = unembed_rows;
    dv.max_tokens = (max_tokens > 0) ? std::min(max_tokens, cfg.num_draft_tokens()) : 0;
    const ShortlistTierPlan plan = plan_shortlist_tiers(unembed_rows, cfg.selector_top_k);
    if (with_compact_q4) {
        const int tv = (plan.count > 1) ? plan.vocabs[static_cast<std::size_t>(std::min(1, plan.count - 2))]
                                        : unembed_rows;
        const int pv = (tv > k_shortlist_hot_slots) ? (tv - k_shortlist_hot_slots) : tv;
        dv.compact_q4 = CompactQ4View{nullptr, pv, tv, &k_sentinel_row};
    }
    dv.embed.table = weights::Dense{nullptr, nullptr, nullptr, nullptr, cfg.vocab_size, hidden, 0,
                                    weights::DenseFormat::bf16};
    const int unembed_grp = (unembed_format == weights::DenseFormat::int4) ? 128 : 0;
    dv.lm_head.w = weights::Dense{nullptr, nullptr, nullptr, nullptr, unembed_rows, hidden,
                                  unembed_grp, unembed_format};
    dv.lm_head.blas_workspace_bytes = k_blas_ws_bytes;
    dv.final_norm = {nullptr, cfg.rms_norm_eps};
    dv.rope.params.theta = cfg.rope_theta;
    dv.rope.params.head_dim = cfg.head_dim;
    dv.selector_proj = make_linear_desc(cfg.selector_rank, hidden, weight_format, nullptr, nullptr);
    dv.layers = layers;

    const int eff_max = (max_tokens > 0) ? std::clamp(max_tokens, 1, cfg.num_draft_tokens())
                                         : cfg.num_draft_tokens();
    std::size_t peak = 0;
    auto measure_wave = [&](const CompactQ4View& cq) {
        dv.compact_q4 = cq;
        for (int w = 1; w <= wave_cap; ++w) {
            {
                nn::Ctx c = nn::Ctx::measure();
                run_batched_draft_graph(dv, c, w, eff_max, nullptr);
                peak = std::max(peak, c.total_bytes());
            }
            const int fused_k = seppia::kernels::dense::k_max_decode_m / w;
            if (fused_k >= 1 && fused_k < eff_max) {
                nn::Ctx c = nn::Ctx::measure();
                run_batched_draft_graph(dv, c, w, fused_k, nullptr);
                peak = std::max(peak, c.total_bytes());
            }
        }
    };
    measure_wave(dv.compact_q4);
    if (!with_compact_q4 && plan.count > 1) {
        measure_wave(
            CompactQ4View{nullptr, 0, plan.vocabs[static_cast<std::size_t>(plan.count - 2)],
                          &k_sentinel_row});
    }
    return peak;
}

std::size_t measure_batched_commit_scratch_bytes(const Config& cfg,
                                                 weights::DenseFormat weight_format,
                                                 int max_total_rows) {
    cfg.validate();
    const int rows = std::clamp(max_total_rows, 1, k_max_batch_commit_rows);
    const int hidden = cfg.hidden_size;
    const int kv_dim = cfg.kv_dim();

    std::vector<LayerWeights> layers(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        LayerWeights& ly = layers[static_cast<std::size_t>(l)];
        ly.k_norm = {nullptr, cfg.rms_norm_eps};
        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format, nullptr, nullptr);
    }

    BatchedCommitView cv{};
    cv.cfg = &cfg;
    cv.ring_slots = cfg.effective_ring_slots(cfg.block_size, 2);
    cv.fc = make_linear_desc(hidden, cfg.num_taps() * hidden, weight_format, nullptr, nullptr);
    cv.hidden_norm = {nullptr, cfg.rms_norm_eps};
    cv.rope.params.theta = cfg.rope_theta;
    cv.rope.params.head_dim = cfg.head_dim;
    cv.layers = layers;

    nn::Ctx c = nn::Ctx::measure();
    run_batched_commit_graph(cv, c, nullptr, rows);
    return c.total_bytes();
}

DFlash2::DFlash2(const draft::Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                 const std::filesystem::path& model_path,
                 const draft::SharedWeights& shared_weights, int max_ctx_tokens, Stream stream,
                 LoadOptions load_opts)
    : facts_(facts),
      use_cuda_graphs_(use_cuda_graphs),
      weight_format_(settings.weight_format == weights::DenseFormat::int4
                         ? weights::DenseFormat::int4
                         : (settings.weight_format == weights::DenseFormat::int8
                                ? weights::DenseFormat::int8
                                : weights::DenseFormat::bf16)),
      heavy_int4_group_elems_(weight_format_ == weights::DenseFormat::int4 ? 32 : 128),
      min_confidence_(resolve_min_confidence(settings)),
      max_ctx_tokens_(max_ctx_tokens),
      last_stream_(stream),
      vram_reserve_bytes_(load_opts.vram_reserve_bytes) {
    paths_.l2_hints =
        facts_.has_l2_evict_first ? gpu::L2HintMode::evict_first : gpu::L2HintMode::off;
    paths_.pdl = facts_.has_pdl ? gpu::PdlMode::on : gpu::PdlMode::off;
    const std::filesystem::path dir = resolve_dflash2_path(settings, model_path);
    cfg_ = load_config(dir);
    max_tokens_ = std::clamp(settings.max_tokens, 1, cfg_.num_draft_tokens());

    SEPPIA_CHECK(shared_weights.embed.data != nullptr && shared_weights.unembed.data != nullptr,
                 "dflash2: missing shared target weights");
    SEPPIA_CHECK(shared_weights.embed.cols == cfg_.hidden_size &&
                     shared_weights.unembed.cols == cfg_.hidden_size,
                 "dflash2: shared target hidden_size mismatch");
    SEPPIA_CHECK(cfg_.mask_token_id < shared_weights.embed.rows,
                 "dflash2: mask_token_id exceeds target embedding rows");

    valid_vocab_ = shared_weights.sharded_unembed ? shared_weights.valid_vocab_size
                                                  : shared_weights.unembed.rows;
    if (shared_weights.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, shared_weights.valid_vocab_size);
    }
    if (cfg_.valid_vocab_size > 0) {
        valid_vocab_ = std::min(valid_vocab_, cfg_.valid_vocab_size);
    }
    SEPPIA_CHECK(valid_vocab_ >= cfg_.selector_top_k,
                 "dflash2: valid_vocab_size smaller than selector_top_k");

    shared_ = shared_weights;
    embed_on_host_ = shared_weights.embed_on_host;
    if (embed_on_host_) {
        SEPPIA_CHECK(shared_weights.embed.format == weights::DenseFormat::bf16,
                     "dflash2: host embedding requires bf16 format");
    }

    rope_.params.theta = cfg_.rope_theta;
    rope_.params.head_dim = cfg_.head_dim;

    const bool can_compact_q4 =
        !shared_.sharded_unembed && kernels::supports_compact_q4_head(shared_weights.unembed);
    std::size_t draft_ws =
        measure_draft_scratch_bytes(cfg_, weight_format_, shared_weights.unembed.rows,
                                    shared_weights.unembed.format, false);
    if (can_compact_q4) {
        draft_ws = std::max(
            draft_ws, measure_draft_scratch_bytes(cfg_, weight_format_, shared_weights.unembed.rows,
                                                  shared_weights.unembed.format, true));
    }
    const int max_wave_pred = cfg_.num_draft_tokens();
    std::size_t draft1_ws = measure_batched_draft_scratch_bytes(
        cfg_, weight_format_, shared_weights.unembed.rows, shared_weights.unembed.format, 1,
        max_wave_pred, false);
    if (can_compact_q4) {
        draft1_ws = std::max(
            draft1_ws, measure_batched_draft_scratch_bytes(
                           cfg_, weight_format_, shared_weights.unembed.rows,
                           shared_weights.unembed.format, 1, max_wave_pred, true));
    }
    const std::size_t commit_ws =
        measure_commit_scratch_bytes(cfg_, weight_format_, k_ctx_chunk_rows);
    scratch_bytes_ = std::max({draft_ws, draft1_ws, commit_ws});

    std::size_t bat_draft_ws = measure_batched_draft_scratch_bytes(
        cfg_, weight_format_, shared_weights.unembed.rows, shared_weights.unembed.format,
        k_max_draft_wave_slots, max_wave_pred, false);
    if (can_compact_q4) {
        bat_draft_ws = std::max(
            bat_draft_ws, measure_batched_draft_scratch_bytes(
                              cfg_, weight_format_, shared_weights.unembed.rows,
                              shared_weights.unembed.format, k_max_draft_wave_slots, max_wave_pred,
                              true));
    }
    const std::size_t bat_commit_ws =
        measure_batched_commit_scratch_bytes(cfg_, weight_format_, k_max_batch_commit_rows);
    const std::size_t want_batch_ws = std::max(bat_draft_ws, bat_commit_ws);
    batch_scratch_need_bytes_ = (want_batch_ws > scratch_bytes_) ? want_batch_ws : 0u;

    safetensors::Bundle bundle(dir);
    cuda::Uploader uploader;

    if (weight_format_ == weights::DenseFormat::int4) {
        SEPPIA_CHECK((cfg_.hidden_size % 128) == 0 && (cfg_.q_dim() % 128) == 0 &&
                         (cfg_.intermediate_size % 128) == 0,
                     "dflash2: int4 requires hidden, q_dim, and intermediate divisible by 128");
    }
    const weights::DenseFormat codebook_fmt =
        (weight_format_ == weights::DenseFormat::int4 && (cfg_.selector_rank % 128) == 0)
            ? weights::DenseFormat::int4
            : (weight_format_ == weights::DenseFormat::bf16 ? weights::DenseFormat::bf16
                                                            : weights::DenseFormat::int8);

    const CodebookLayout cb_layout =
        plan_codebook_layout(cfg_.vocab_size, cfg_.selector_rank, codebook_fmt);
    codebook_bytes_ = cb_layout.total_bytes;

    std::size_t avail_vram_bytes = 0;
    std::size_t total_vram_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&avail_vram_bytes, &total_vram_bytes));
    const std::size_t dflash_base_bytes =
        estimate_dflash2_vram_bytes(cfg_, weight_format_, max_ctx_tokens_, true, 1) +
        scratch_bytes_;
    const bool want_host_codebooks = should_use_host_codebooks(
        load_opts.host_codebooks, avail_vram_bytes, vram_reserve_bytes_, dflash_base_bytes,
        cb_layout.total_bytes);
    const bool is_auto_host_fallback = !load_opts.host_codebooks.has_value() && want_host_codebooks;

    if (want_host_codebooks) {
        auto mapped = cuda::try_map(cb_layout.total_bytes, os::host_pin_headroom_bytes());
        if (mapped.has_value() && mapped->device_ptr() != nullptr) {
            codebooks_host_ = std::move(*mapped);
            codebooks_on_host_ = true;
            if (is_auto_host_fallback) {
                perf::state().note(
                    "dflash2_host_codebooks",
                    "tight VRAM headroom (<512 MiB); using pinned host UVA codebooks");
                log::info("dflash2: codebooks placed on pinned host UVA (tight VRAM headroom)");
            }
        } else {
            perf::state().note("dflash2_codebook_vram",
                               "host UVA map unavailable; placing codebooks in VRAM");
            log::info("dflash2: codebooks falling back to VRAM (host UVA map unavailable)");
        }
    }

    std::size_t max_stage_bytes = 0;
    if (weight_format_ != weights::DenseFormat::bf16) {
        const std::size_t cb_bytes = static_cast<std::size_t>(cfg_.vocab_size) *
                                     static_cast<std::size_t>(cfg_.selector_rank) * sizeof(uint16_t);
        const std::size_t cb_stage_bytes =
            codebooks_on_host_
                ? std::max(codebook_quant_stage_bytes(std::min(cfg_.vocab_size, 256),
                                                      cfg_.selector_rank, codebook_fmt),
                           std::min(cb_bytes, std::size_t{16} << 20))
                : cb_bytes;
        const std::size_t gate_up_bytes = static_cast<std::size_t>(2 * cfg_.intermediate_size) *
                                          static_cast<std::size_t>(cfg_.hidden_size) *
                                          sizeof(uint16_t);
        const std::size_t fc_bytes = static_cast<std::size_t>(cfg_.hidden_size) *
                                     static_cast<std::size_t>(cfg_.num_taps() * cfg_.hidden_size) *
                                     sizeof(uint16_t);
        const std::size_t qkv_bytes =
            static_cast<std::size_t>(cfg_.q_dim() + 2 * cfg_.kv_dim()) *
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(uint16_t);
        max_stage_bytes = std::max({cb_stage_bytes, gate_up_bytes, fc_bytes, qkv_bytes});
    }
    cuda::DeviceBuffer stage(max_stage_bytes);

    const int hidden = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int q_dim = cfg_.q_dim();
    const int kv_dim = cfg_.kv_dim();
    const int tap_cols = cfg_.num_taps() * hidden;
    const int conv_taps = cfg_.conv_kernel_size;
    const int conv_proj_out = cfg_.conv_proj_out();

    fc_ = make_linear_desc(hidden, tap_cols, weight_format_, &facts_, &paths_);
    fc_.w = load_dense_matrix(require_tensor(bundle, "fc.weight"), hidden, tap_cols, weight_format_,
                              heap_, stage, uploader, stream);
    hidden_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "hidden_norm.weight"), {hidden}, heap_, uploader,
                         stream),
        cfg_.rms_norm_eps};
    final_norm_ = {
        load_bf16_tensor(require_tensor(bundle, "norm.weight"), {hidden}, heap_, uploader, stream),
        cfg_.rms_norm_eps};

    selector_proj_ = make_linear_desc(cfg_.selector_rank, hidden, weight_format_, &facts_, &paths_);
    selector_proj_.w = load_dense_matrix(
        require_tensor(bundle, "candidate_selector.hidden_projection.weight"), cfg_.selector_rank,
        hidden, weight_format_, heap_, stage, uploader, stream);

    const safetensors::Entry pred_entry =
        require_tensor(bundle, "candidate_selector.predecessor_codebook");
    const safetensors::Entry succ_entry =
        require_tensor(bundle, "candidate_selector.successor_codebook");
    if (codebooks_on_host_) {
        auto* host_base = static_cast<std::byte*>(codebooks_host_.data());
        auto* dev_base = static_cast<std::byte*>(codebooks_host_.device_ptr());
        auto load_cb = [&](const safetensors::Entry& entry, std::size_t data_off,
                           std::size_t scale_off) {
            std::byte* s_host = cb_layout.scale_bytes > 0 ? (host_base + scale_off) : nullptr;
            void* s_dev = cb_layout.scale_bytes > 0 ? (dev_base + scale_off) : nullptr;
            return load_codebook_to_host(entry, cfg_.vocab_size, cfg_.selector_rank, codebook_fmt,
                                         host_base + data_off, s_host, dev_base + data_off, s_dev,
                                         stage, uploader, stream);
        };
        pred_codebook_ =
            load_cb(pred_entry, cb_layout.pred_data_off_bytes, cb_layout.pred_scale_off_bytes);
        succ_codebook_ =
            load_cb(succ_entry, cb_layout.succ_data_off_bytes, cb_layout.succ_scale_off_bytes);
    } else {
        pred_codebook_ = load_dense_matrix(pred_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
        succ_codebook_ = load_dense_matrix(succ_entry, cfg_.vocab_size, cfg_.selector_rank,
                                           codebook_fmt, heap_, stage, uploader, stream);
    }

    layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
    scratch_base_ = heap_.alloc(scratch_bytes_, 256);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        LayerWeights& ly = layers_[static_cast<std::size_t>(l)];
        const std::string pfx = "layers." + std::to_string(l) + ".";

        ly.input_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "input_layernorm.weight"), {hidden},
                             heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.post_attn_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "post_attention_layernorm.weight"),
                             {hidden}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.q_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.q_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};
        ly.k_norm = {
            load_bf16_tensor(require_tensor(bundle, pfx + "self_attn.k_norm.weight"),
                             {cfg_.head_dim}, heap_, uploader, stream),
            cfg_.rms_norm_eps};

        const std::array<safetensors::Entry, 3> qkv_entries = {
            require_tensor(bundle, pfx + "self_attn.q_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.k_proj.weight"),
            require_tensor(bundle, pfx + "self_attn.v_proj.weight"),
        };
        const std::array<int, 3> qkv_rows = {q_dim, kv_dim, kv_dim};
        ly.qkv_proj =
            make_linear_desc(q_dim + 2 * kv_dim, hidden, weight_format_, &facts_, &paths_);
        ly.qkv_proj.w = load_stacked_dense(qkv_entries, qkv_rows, hidden, weight_format_, heap_,
                                           stage, uploader, stream);

        ly.kv_proj = make_linear_desc(2 * kv_dim, hidden, weight_format_, &facts_, &paths_);
        ly.kv_proj.w = slice_dense_rows(ly.qkv_proj.w, q_dim, 2 * kv_dim);

        ly.o_proj = make_linear_desc(hidden, q_dim, weight_format_, &facts_, &paths_,
                                     heavy_int4_group_elems_);
        ly.o_proj.w = load_dense_matrix(require_tensor(bundle, pfx + "self_attn.o_proj.weight"),
                                        hidden, q_dim, weight_format_, heap_, stage, uploader,
                                        stream, heavy_int4_group_elems_);

        const std::array<safetensors::Entry, 2> gu_entries = {
            require_tensor(bundle, pfx + "mlp.gate_proj.weight"),
            require_tensor(bundle, pfx + "mlp.up_proj.weight"),
        };
        const std::array<int, 2> gu_rows = {inter, inter};
        ly.mlp.fc1 = make_linear_desc(2 * inter, hidden, weight_format_, &facts_, &paths_,
                                      heavy_int4_group_elems_);
        ly.mlp.fc1.w = load_stacked_dense(gu_entries, gu_rows, hidden, weight_format_, heap_, stage,
                                          uploader, stream, heavy_int4_group_elems_);
        ly.mlp.fc2 = make_linear_desc(hidden, inter, weight_format_, &facts_, &paths_,
                                      heavy_int4_group_elems_);
        ly.mlp.fc2.w = load_dense_matrix(require_tensor(bundle, pfx + "mlp.down_proj.weight"),
                                         hidden, inter, weight_format_, heap_, stage, uploader,
                                         stream, heavy_int4_group_elems_);
        ly.mlp.act = nn::Activation::swiglu;
        ly.mlp.chunk_rows = k_ctx_chunk_rows;

        if (conv_taps > 0) {
            ly.attn_conv_base = load_bf16_tensor(
                require_tensor(bundle, pfx + "attention_conv.base_kernel"), {2, conv_taps, hidden},
                heap_, uploader, stream);
            ly.attn_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.attn_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "attention_conv.kernel_projection.weight"),
                conv_proj_out, hidden, weight_format_, heap_, stage, uploader, stream);

            ly.mlp_conv_base =
                load_bf16_tensor(require_tensor(bundle, pfx + "mlp_conv.base_kernel"),
                                 {2, conv_taps, hidden}, heap_, uploader, stream);
            ly.mlp_conv_proj =
                make_linear_desc(conv_proj_out, hidden, weight_format_, &facts_, &paths_);
            ly.mlp_conv_proj.w = load_dense_matrix(
                require_tensor(bundle, pfx + "mlp_conv.kernel_projection.weight"), conv_proj_out,
                hidden, weight_format_, heap_, stage, uploader, stream);
        }
    }

    {
        constexpr std::size_t k_cascade_io_bytes = 256;
        auto pinned = cuda::try_pin(k_cascade_io_bytes);
        if (!pinned) {
            perf::state().note("pageable_h2d", "dflash2 cascade io buffer unpinned");
        }
        cascade_io_pinned_ =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_cascade_io_bytes);
    }

    init_shortlist(stream);
    const bool t0_q4 = tier_uses_compact_q4(0);
    draft_uses_topk_fallback_ =
        !shared_.sharded_unembed &&
        lm_head_uses_topk_fallback(shared_.unembed, max_tokens_, cfg_.selector_top_k, t0_q4);
    draft_uses_dequant_fallback_ =
        !shared_.sharded_unembed &&
        lm_head_uses_dequant_fallback(shared_.unembed, max_tokens_, cfg_.selector_top_k, t0_q4);

    init_batch_desc_staging();
    allocate_slots(1, stream);

    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "dflash2: loaded %d layers, block=%d, max_tokens=%d, min_conf=%.2f, ring=%d, "
                  "format=%.*s, codebooks=%s(%.1f MiB), compact_q4=%d, tiers=%d, heap=%.1f MiB",
                  cfg_.num_layers, cfg_.block_size, max_tokens_,
                  static_cast<double>(min_confidence_), ring_slots_,
                  static_cast<int>(weights::name_of(weight_format_).size()),
                  weights::name_of(weight_format_).data(),
                  codebooks_on_host_ ? "host" : "vram",
                  static_cast<double>(codebook_bytes_) / (1024.0 * 1024.0), compact_q4_vocab_,
                  num_tiers_,
                  static_cast<double>(heap_.used_bytes() + slots_arena_.bytes() +
                                      compact_q4_buf_.bytes()) /
                      (1024.0 * 1024.0));
    log::info(msg);
}

DFlash2::~DFlash2() noexcept {
    drain_desc_rings();
    cuda::drain_teardown(last_stream_);
}

void DFlash2::check_slot(int slot) const {
    SEPPIA_CHECK(slot >= 0 && slot < static_cast<int>(slots_.size()),
                 "dflash2: slot out of range");
}

draft::Proposal DFlash2::make_proposal(const SlotState& s) const noexcept {
    draft::Proposal p{};
    p.mode = draft::Mode::greedy_only;
    p.tokens_dev = s.params_dev->draft_tokens;
    p.confidences_dev = (min_confidence_ > 0.0f) ? s.params_dev->draft_confidences : nullptr;
    p.count_dev = &s.params_dev->draft_count;
    p.max_tokens = (s.proposal_max_tokens > 0) ? s.proposal_max_tokens : max_tokens_;
    p.host_count = -1;
    return p;
}

void DFlash2::init_batch_desc_staging() {
    const std::size_t dev_bytes =
        sizeof(kernels::BatchCommitDevDesc) + sizeof(kernels::BatchDraftWaveDesc);
    batch_desc_dev_ = cuda::DeviceBuffer(dev_bytes);
    auto* dev_base = static_cast<std::byte*>(batch_desc_dev_.data());
    dev_commit_desc_ = reinterpret_cast<kernels::BatchCommitDevDesc*>(dev_base);
    dev_wave_desc_ = reinterpret_cast<kernels::BatchDraftWaveDesc*>(
        dev_base + sizeof(kernels::BatchCommitDevDesc));

    const std::size_t commit_ring_bytes =
        static_cast<std::size_t>(k_batch_desc_ring) * sizeof(kernels::BatchCommitDevDesc);
    const std::size_t wave_ring_bytes =
        static_cast<std::size_t>(k_batch_desc_ring) * sizeof(kernels::BatchDraftWaveDesc);
    const std::size_t host_bytes = commit_ring_bytes + wave_ring_bytes;
    auto pinned = cuda::try_pin(host_bytes);
    if (!pinned) {
        perf::state().note("pageable_h2d", "dflash2 batch descriptor staging buffer unpinned");
    }
    batch_desc_host_ = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(host_bytes);
    std::byte* host_base = batch_desc_host_.data();
    host_commit_desc_ring_ = reinterpret_cast<kernels::BatchCommitDevDesc*>(host_base);
    host_wave_desc_ring_ =
        reinterpret_cast<kernels::BatchDraftWaveDesc*>(host_base + commit_ring_bytes);

    for (auto& ev : commit_desc_done_) ev = cuda::Event::create();
    for (auto& ev : wave_desc_done_) ev = cuda::Event::create();
    commit_desc_in_flight_.fill(false);
    wave_desc_in_flight_.fill(false);
    commit_desc_ring_slot_ = 0;
    wave_desc_ring_slot_ = 0;
}

void DFlash2::drain_desc_rings() noexcept {
    for (std::size_t i = 0; i < k_batch_desc_ring; ++i) {
        if (commit_desc_in_flight_[i]) {
            commit_desc_done_[i].sync_noexcept();
            commit_desc_in_flight_[i] = false;
        }
        if (wave_desc_in_flight_[i]) {
            wave_desc_done_[i].sync_noexcept();
            wave_desc_in_flight_[i] = false;
        }
    }
    for (std::size_t i = 0; i < shortlist_pin_done_.size(); ++i) {
        if (shortlist_pin_in_flight_[i]) {
            shortlist_pin_done_[i].sync_noexcept();
            shortlist_pin_in_flight_[i] = false;
        }
    }
}

void DFlash2::stage_commit_desc(const kernels::BatchCommitDevDesc& desc, Stream stream) {
    if (is_stream_capturing(stream)) {
        kernels::write_batch_commit_desc_dev(dev_commit_desc_, desc, stream);
        return;
    }
    const auto ring_idx = static_cast<std::size_t>(commit_desc_ring_slot_);
    commit_desc_ring_slot_ = (commit_desc_ring_slot_ + 1) % k_batch_desc_ring;
    if (commit_desc_in_flight_[ring_idx]) {
        if (!commit_desc_done_[ring_idx].query()) commit_desc_done_[ring_idx].sync();
        commit_desc_in_flight_[ring_idx] = false;
    }
    host_commit_desc_ring_[ring_idx] = desc;
    CUDA_CHECK(cudaMemcpyAsync(dev_commit_desc_, &host_commit_desc_ring_[ring_idx],
                               sizeof(kernels::BatchCommitDevDesc), cudaMemcpyHostToDevice,
                               stream));
    commit_desc_done_[ring_idx].record(stream);
    commit_desc_in_flight_[ring_idx] = true;
}

void DFlash2::stage_wave_desc(const kernels::BatchDraftWaveDesc& desc, Stream stream) {
    if (is_stream_capturing(stream)) {
        kernels::write_batch_draft_wave_desc_dev(dev_wave_desc_, desc, stream);
        return;
    }
    const auto ring_idx = static_cast<std::size_t>(wave_desc_ring_slot_);
    wave_desc_ring_slot_ = (wave_desc_ring_slot_ + 1) % k_batch_desc_ring;
    if (wave_desc_in_flight_[ring_idx]) {
        if (!wave_desc_done_[ring_idx].query()) wave_desc_done_[ring_idx].sync();
        wave_desc_in_flight_[ring_idx] = false;
    }
    host_wave_desc_ring_[ring_idx] = desc;
    CUDA_CHECK(cudaMemcpyAsync(dev_wave_desc_, &host_wave_desc_ring_[ring_idx],
                               sizeof(kernels::BatchDraftWaveDesc), cudaMemcpyHostToDevice,
                               stream));
    wave_desc_done_[ring_idx].record(stream);
    wave_desc_in_flight_[ring_idx] = true;
}

void DFlash2::update_fingerprint() noexcept {
    uint64_t fp = math::fnv1a64("seppia.draft.dflash2.v1");
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.num_layers));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.hidden_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.block_size));
    fp = math::hash_combine(fp, static_cast<uint64_t>(cfg_.selector_rank));
    fp = math::hash_combine(fp, static_cast<uint64_t>(ring_slots_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(weight_format_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(heavy_int4_group_elems_));
    fp = math::hash_combine(fp, static_cast<uint64_t>(compact_q4_vocab_));
    fingerprint_hash_ = fp;
}

bool DFlash2::tier_uses_compact_q4(int tier_idx) const noexcept {
    if (compact_q4_vocab_ <= 0 || compact_q4_buf_.data() == nullptr || num_tiers_ <= 1) {
        return false;
    }
    if (tier_idx < 0 || tier_idx >= num_tiers_ - 1) return false;
    const ShortlistTier& st = tiers_[static_cast<std::size_t>(tier_idx)];
    return st.hot_offset > 0 && st.hot_offset <= compact_q4_vocab_ && st.row_map_dev != nullptr;
}

void DFlash2::init_shortlist(Stream stream) {
    num_tiers_ = 0;
    active_tier_ = 0;
    shortlist_pin_phase_ = 0;
    compact_q4_vocab_ = 0;
    compact_q4_buf_ = cuda::DeviceBuffer{};

    const ShortlistTierPlan plan =
        (!shared_.sharded_unembed && shared_.unembed.row_map == nullptr)
            ? plan_shortlist_tiers(valid_vocab_, cfg_.selector_top_k)
            : ShortlistTierPlan{{{valid_vocab_}}, 1};
    if (plan.count <= 1) {
        tiers_[0] = ShortlistTier{valid_vocab_, valid_vocab_,
                                  const_cast<int32_t*>(shared_.unembed.row_map), 0};
        num_tiers_ = 1;
        return;
    }

    const int pruned_tiers = plan.count - 1;
    std::size_t map_elems = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        const int tv = plan.vocabs[static_cast<std::size_t>(t)];
        tiers_[static_cast<std::size_t>(t)] =
            ShortlistTier{tv, tv - k_shortlist_hot_slots, nullptr, 0};
        map_elems += static_cast<std::size_t>(tv);
    }
    tiers_[static_cast<std::size_t>(pruned_tiers)] =
        ShortlistTier{valid_vocab_, valid_vocab_, nullptr, 0};
    num_tiers_ = plan.count;
    shortlist_map_dev_ =
        static_cast<int32_t*>(heap_.alloc(map_elems * sizeof(int32_t), 256));
    const std::size_t hot_pin_bytes =
        std::size_t{2} * static_cast<std::size_t>(pruned_tiers) * k_shortlist_hot_slots *
        sizeof(int32_t);
    auto pinned = cuda::try_pin(hot_pin_bytes);
    if (!pinned) {
        perf::state().note("pageable_h2d", "dflash2 shortlist hot buffer fell back to pageable");
    }
    shortlist_hot_pinned_ =
        pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(hot_pin_bytes);
    for (auto& ev : shortlist_pin_done_) ev = cuda::Event::create();
    shortlist_pin_in_flight_.fill(false);
    hot_mask_.assign(static_cast<std::size_t>(valid_vocab_), 0u);

    std::vector<int32_t> host_init(map_elems);
    std::size_t off = 0;
    for (int t = 0; t < pruned_tiers; ++t) {
        ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
        st.row_map_dev = shortlist_map_dev_ + off;
        for (int i = 0; i < st.vocab; ++i) {
            host_init[off + static_cast<std::size_t>(i)] = i;
        }
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        for (int s = 0; s < k_shortlist_hot_slots; ++s) {
            const int32_t tok = st.hot_offset + s;
            hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = tok;
            hot_mask_[static_cast<std::size_t>(tok)] |= bit;
        }
        hot_cursor_[static_cast<std::size_t>(t)] = 0;
        hot_gen_[static_cast<std::size_t>(t)] = 0;
        off += static_cast<std::size_t>(st.vocab);
    }
    CUDA_CHECK(cudaMemcpyAsync(shortlist_map_dev_, host_init.data(), map_elems * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);

    if (kernels::supports_compact_q4_head(shared_.unembed) && num_tiers_ > 1 && max_tokens_ >= 1 &&
        cfg_.selector_top_k <= k_q4_max_top_k) {
        const int pref_tier = std::min(1, num_tiers_ - 2);
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        int chosen_vocab = 0;
        std::size_t chosen_bytes = 0;
        for (int t = pref_tier; t >= 0; --t) {
            const int cand_vocab = tiers_[static_cast<std::size_t>(t)].hot_offset;
            const std::size_t cand_bytes = q4_lm_head_bytes(cand_vocab, shared_.unembed.cols);
            if (should_build_compact_q4(free_bytes, vram_reserve_bytes_, cand_bytes)) {
                chosen_vocab = cand_vocab;
                chosen_bytes = cand_bytes;
                break;
            }
        }
        if (chosen_vocab > 0) {
            compact_q4_buf_ = cuda::DeviceBuffer(chosen_bytes);
            kernels::repack_to_q4_tiles(shared_.unembed, chosen_vocab, compact_q4_buf_.data(),
                                        stream);
            compact_q4_vocab_ = chosen_vocab;
        } else {
            perf::state().note("dflash2_compact_q4_skipped_vram",
                               "tight VRAM headroom; skipping compact Q4 shortlist");
        }
    }
    cuda::sync_setup(stream);
}

void DFlash2::observe_tokens(std::span<const int32_t> tokens) noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    const int special_cut = (valid_vocab_ > 512) ? (valid_vocab_ - 512) : valid_vocab_;
    constexpr int k_ring_mask = k_shortlist_hot_slots - 1;
    for (int32_t raw_id : tokens) {
        const int32_t id = draft::sanitize_token_id(raw_id);
        if (id < 0 || id >= valid_vocab_) continue;
        const bool is_special = (id >= special_cut);
        const int slot_bit_pos = win_pos_;
        if (!is_special) {
            win_pos_ = (win_pos_ + 1) & 31;
            if (obs_count_ < 32) ++obs_count_;
        }
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            bool covered = (id < st.hot_offset);
            if (!covered) {
                const uint8_t bit = static_cast<uint8_t>(1u << t);
                covered = (hot_mask_[static_cast<std::size_t>(id)] & bit) != 0u;
                if (!covered) {
                    const int cur = hot_cursor_[static_cast<std::size_t>(t)];
                    const int32_t evicted =
                        hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)];
                    if (evicted >= 0 && evicted < valid_vocab_) {
                        hot_mask_[static_cast<std::size_t>(evicted)] &= static_cast<uint8_t>(~bit);
                    }
                    hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(cur)] = id;
                    hot_mask_[static_cast<std::size_t>(id)] |= bit;
                    hot_cursor_[static_cast<std::size_t>(t)] = (cur + 1) & k_ring_mask;
                    ++hot_gen_[static_cast<std::size_t>(t)];
                }
            }
            if (!is_special) {
                const uint32_t slot_bit = uint32_t{1} << slot_bit_pos;
                if (covered) miss_mask_[static_cast<std::size_t>(t)] &= ~slot_bit;
                else miss_mask_[static_cast<std::size_t>(t)] |= slot_bit;
            }
        }
    }

    int chosen = 0;
    if (obs_count_ >= 16) {
        for (int t = 0; t < pruned_tiers; ++t) {
            const int misses = std::popcount(miss_mask_[static_cast<std::size_t>(t)]);
            if (misses * 16 > obs_count_) chosen = t + 1;
            else break;
        }
    }
    active_tier_ = chosen;
}

void DFlash2::sync_active_shortlist(Stream stream) {
    if (num_tiers_ <= 1 || is_stream_capturing(stream)) return;
    const int t = active_tier_;
    if (t >= num_tiers_ - 1) return;
    ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
    if (st.synced_gen == hot_gen_[static_cast<std::size_t>(t)] || st.row_map_dev == nullptr) return;
    const int pruned_tiers = num_tiers_ - 1;
    const auto phase = static_cast<std::size_t>(shortlist_pin_phase_);
    shortlist_pin_phase_ ^= 1;
    if (shortlist_pin_in_flight_[phase]) {
        if (!shortlist_pin_done_[phase].query()) shortlist_pin_done_[phase].sync();
        shortlist_pin_in_flight_[phase] = false;
    }
    const std::size_t slot_idx = phase * static_cast<std::size_t>(pruned_tiers) +
                                 static_cast<std::size_t>(t);
    auto* pin = reinterpret_cast<int32_t*>(shortlist_hot_pinned_.data()) +
                slot_idx * k_shortlist_hot_slots;
    std::memcpy(pin, hot_ring_[static_cast<std::size_t>(t)].data(),
                static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.row_map_dev + st.hot_offset, pin,
                               static_cast<std::size_t>(k_shortlist_hot_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    shortlist_pin_done_[phase].record(stream);
    shortlist_pin_in_flight_[phase] = true;
    st.synced_gen = hot_gen_[static_cast<std::size_t>(t)];
}

void DFlash2::rebuild_hot_mask() noexcept {
    if (num_tiers_ <= 1) return;
    const int pruned_tiers = num_tiers_ - 1;
    std::fill(hot_mask_.begin(), hot_mask_.end(), uint8_t{0});
    for (int t = 0; t < pruned_tiers; ++t) {
        const uint8_t bit = static_cast<uint8_t>(1u << t);
        const auto& ring = hot_ring_[static_cast<std::size_t>(t)];
        for (int s = 0; s < k_shortlist_hot_slots; ++s) {
            const int32_t id = ring[static_cast<std::size_t>(s)];
            if (id >= 0 && id < valid_vocab_) {
                hot_mask_[static_cast<std::size_t>(id)] |= bit;
            }
        }
        ++hot_gen_[static_cast<std::size_t>(t)];
    }
}

void DFlash2::reset_shortlist_state() noexcept {
    obs_count_ = 0;
    win_pos_ = 0;
    miss_mask_.fill(0u);
    active_tier_ = 0;
    if (num_tiers_ > 1) {
        const int pruned_tiers = num_tiers_ - 1;
        for (int t = 0; t < pruned_tiers; ++t) {
            const ShortlistTier& st = tiers_[static_cast<std::size_t>(t)];
            for (int s = 0; s < k_shortlist_hot_slots; ++s) {
                hot_ring_[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] =
                    st.hot_offset + s;
            }
            hot_cursor_[static_cast<std::size_t>(t)] = 0;
        }
        rebuild_hot_mask();
    }
}

int DFlash2::resolved_tree_target_nodes(const TreeConfig& cfg) const noexcept {
    const int want = (cfg.target_nodes >= 4) ? cfg.target_nodes : cfg_.block_size;
    return std::clamp(want, 4, k_max_dflash_tree_nodes);
}

int DFlash2::resolved_tree_evict_nodes(const TreeConfig& cfg, int target_nodes) const noexcept {
    if (cfg.evict_nodes >= 4 && cfg.evict_nodes < target_nodes) {
        return cfg.evict_nodes;
    }
    return 0;
}

TreeProposal DFlash2::make_tree_proposal(const SlotState& s, const TreeConfig& cfg) const noexcept {
    const int target_nodes = resolved_tree_target_nodes(cfg);
    const int evict_nodes = resolved_tree_evict_nodes(cfg, target_nodes);
    TreeProposal tp{};
    tp.tree_spec_dev = &s.params_dev->tree_spec;
    tp.tree_spec_evict_dev = (evict_nodes >= 4) ? &s.params_dev->tree_spec_evict : nullptr;
    tp.tree_meta_dev = &s.params_dev->tree_meta;
    tp.tokens_dev = s.params_dev->draft_tokens;
    tp.confidences_dev = s.params_dev->draft_confidences;
    tp.count_dev = &s.params_dev->draft_count;
    tp.max_nodes = target_nodes;
    tp.evict_nodes = evict_nodes;
    return tp;
}

void DFlash2::configure_tree(const TreeConfig& cfg) noexcept { tree_cfg_ = cfg; }

void DFlash2::set_suffix_hint(int match_len, std::span<const int32_t> tokens) noexcept {
    suffix_hint_ = {};
    if (match_len <= 0 || tokens.empty()) return;
    const int count = std::min(static_cast<int>(tokens.size()), k_max_block_size);
    suffix_hint_.match_len = match_len;
    suffix_hint_.count = count;
    for (int i = 0; i < count; ++i) {
        suffix_hint_.tokens[i] = draft::sanitize_token_id(tokens[static_cast<std::size_t>(i)]);
    }
}

TreeProposal DFlash2::tree_proposal_buffers() const noexcept {
    return make_tree_proposal(slots_[0], tree_cfg_);
}

TreeProposal DFlash2::tree_proposal_buffers_slot(int slot) const {
    check_slot(slot);
    return make_tree_proposal(slots_[static_cast<std::size_t>(slot)], tree_cfg_);
}

void DFlash2::allocate_slots(int slots, Stream stream) {
    SEPPIA_CHECK(slots >= 1 && slots <= k_max_slots,
                 "dflash2::configure_slots: slots must be in [1, 8]");
    drain_desc_rings();
    if (last_stream_ != nullptr && last_stream_ != stream) {
        cuda::drain_teardown(last_stream_);
    }
    last_stream_ = stream;
    cuda::sync_setup(stream);
    batch_draft_graphs_.clear();
    batch_draft_post_graphs_.clear();
    batch_commit_graphs_.clear();
    slots_.clear();
    slots_arena_ = cuda::DeviceBuffer{};
    batch_scratch_ = cuda::DeviceBuffer{};
    batch_scratch_base_ = nullptr;
    batch_scratch_bytes_ = 0;

    ring_slots_ = cfg_.effective_ring_slots(max_ctx_tokens_, slots);
    kv_ring_bytes_ = per_slot_kv_ring_bytes(cfg_, max_ctx_tokens_, slots);
    per_slot_bytes_ = seppia::dflash2::per_slot_state_bytes(cfg_, max_ctx_tokens_, slots,
                                                            embed_on_host_);
    update_fingerprint();

    if (slots > 1) {
        const int wave_cap = std::min(slots, k_max_draft_wave_slots);
        const int max_wave_pred = cfg_.num_draft_tokens();
        std::size_t bat_draft_ws = measure_batched_draft_scratch_bytes(
            cfg_, weight_format_, shared_.unembed.rows, shared_.unembed.format, wave_cap,
            max_wave_pred, false);
        if (compact_q4_vocab_ > 0) {
            bat_draft_ws = std::max(
                bat_draft_ws, measure_batched_draft_scratch_bytes(
                                  cfg_, weight_format_, shared_.unembed.rows, shared_.unembed.format,
                                  wave_cap, max_wave_pred, true));
        }
        const std::size_t bat_commit_ws =
            measure_batched_commit_scratch_bytes(cfg_, weight_format_, k_max_batch_commit_rows);
        const std::size_t need_ws = std::max(bat_draft_ws, bat_commit_ws);
        if (need_ws > scratch_bytes_) {
            batch_scratch_ = cuda::DeviceBuffer(need_ws);
            batch_scratch_base_ = batch_scratch_.data();
            batch_scratch_bytes_ = need_ws;
        }
    }

    const std::size_t total_arena_bytes = static_cast<std::size_t>(slots) * per_slot_bytes_;
    slots_arena_ = cuda::DeviceBuffer(total_arena_bytes);
    CUDA_CHECK(cudaMemsetAsync(slots_arena_.data(), 0, total_arena_bytes, stream));

    const std::size_t layer_kv_bytes = static_cast<std::size_t>(ring_slots_) *
                                       static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(uint16_t);
    const std::size_t kv_aligned = align_slot_bytes(kv_ring_bytes_);
    const std::size_t ckpt_aligned = align_slot_bytes(kv_ring_bytes_);
    const std::size_t params_aligned = align_slot_bytes(sizeof(DeviceParams));
    const int stage_rows = std::max(cfg_.block_size, k_max_dflash_tree_nodes);
    const std::size_t commit_taps_bytes = static_cast<std::size_t>(stage_rows) *
                                          static_cast<std::size_t>(cfg_.num_taps()) *
                                          static_cast<std::size_t>(cfg_.hidden_size) *
                                          sizeof(__nv_bfloat16);
    const std::size_t commit_taps_aligned = align_slot_bytes(commit_taps_bytes);
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
    const std::size_t embed_bytes =
        embed_on_host_ ? (static_cast<std::size_t>(cfg_.block_size) * row_bytes) : 0u;
    const std::size_t embed_aligned = align_slot_bytes(embed_bytes);

    slots_ = std::vector<SlotState>(static_cast<std::size_t>(slots));
    auto* arena_base = static_cast<std::byte*>(slots_arena_.data());
    for (int s = 0; s < slots; ++s) {
        SlotState& st = slots_[static_cast<std::size_t>(s)];
        std::byte* base = arena_base + static_cast<std::size_t>(s) * per_slot_bytes_;
        std::size_t off = 0;
        st.kv_ring_base = base + off;
        off += kv_aligned;
        st.checkpoint_buf = base + off;
        off += ckpt_aligned;
        st.params_dev = reinterpret_cast<DeviceParams*>(base + off);
        off += params_aligned;
        st.commit_taps_stage_dev = reinterpret_cast<__nv_bfloat16*>(base + off);
        off += commit_taps_aligned;
        if (embed_on_host_) {
            st.embed_stage_dev = reinterpret_cast<__nv_bfloat16*>(base + off);
            off += embed_aligned;
        }
        SEPPIA_CHECK(off == per_slot_bytes_, "dflash2: slot arena layout mismatch");
        st.proposal_max_tokens = max_tokens_;

        st.layer_rings.resize(static_cast<std::size_t>(cfg_.num_layers));
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const std::size_t loff = static_cast<std::size_t>(l) * 2u * layer_kv_bytes;
            st.layer_rings[static_cast<std::size_t>(l)].k =
                reinterpret_cast<__nv_bfloat16*>(st.kv_ring_base + loff);
            st.layer_rings[static_cast<std::size_t>(l)].v =
                reinterpret_cast<__nv_bfloat16*>(st.kv_ring_base + loff + layer_kv_bytes);
        }
    }

    if (embed_on_host_) {
        const auto* mask_row = static_cast<const std::byte*>(shared_.embed.data) +
                               static_cast<std::size_t>(cfg_.mask_token_id) * row_bytes;
        for (int b = 0; b < cfg_.block_size; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(
                slots_[0].embed_stage_dev +
                    static_cast<std::size_t>(b) * static_cast<std::size_t>(cfg_.hidden_size),
                mask_row, row_bytes, cudaMemcpyHostToDevice, stream));
        }
        for (int s = 1; s < slots; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(slots_[static_cast<std::size_t>(s)].embed_stage_dev,
                                       slots_[0].embed_stage_dev, embed_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    cuda::sync_setup(stream);
    if (use_cuda_graphs_) ensure_graphs(stream);
}

void DFlash2::configure_slots(int slots, Stream stream) {
    SEPPIA_CHECK(slots >= 1 && slots <= k_max_slots,
                 "dflash2::configure_slots: slots must be in [1, 8]");
    const int want_ring = cfg_.effective_ring_slots(max_ctx_tokens_, slots);
    if (slots == static_cast<int>(slots_.size()) && want_ring == ring_slots_) {
        return;
    }
    allocate_slots(slots, stream);
}

std::size_t DFlash2::extra_slot_vram_bytes(int max_ctx_tokens) const noexcept {
    const int ctx = max_ctx_tokens > 0 ? max_ctx_tokens : max_ctx_tokens_;
    return seppia::dflash2::per_slot_state_bytes(cfg_, ctx, 2, embed_on_host_);
}

std::size_t DFlash2::extra_slots_vram_bytes(int total_slots,
                                            int max_ctx_tokens) const noexcept {
    if (total_slots <= 1) return 0u;
    const int ctx = max_ctx_tokens > 0 ? max_ctx_tokens : max_ctx_tokens_;
    const std::size_t per_slot =
        seppia::dflash2::per_slot_state_bytes(cfg_, ctx, total_slots, embed_on_host_);
    return static_cast<std::size_t>(total_slots - 1) * per_slot + batch_scratch_need_bytes_;
}

draft::Proposal DFlash2::proposal_buffers() const noexcept { return make_proposal(slots_[0]); }

draft::Proposal DFlash2::proposal_buffers_slot(int slot) const {
    check_slot(slot);
    return make_proposal(slots_[static_cast<std::size_t>(slot)]);
}

int DFlash2::slot_length(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].length;
}

void DFlash2::set_slot_length(int slot, int length) {
    check_slot(slot);
    SEPPIA_CHECK(length >= 0, "dflash2::set_slot_length: negative length");
    slots_[static_cast<std::size_t>(slot)].length = length;
}

void DFlash2::run_draft_pass(int slot, nn::Ctx& c, int tier_idx, bool tree_mode, bool skip_unembed,
                             DraftIo* out_io, bool emit_notes) const {
    const SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const int t = std::clamp(tier_idx, 0, std::max(0, num_tiers_ - 1));
    DraftView dv{};
    dv.cfg = &cfg_;
    dv.ring_slots = ring_slots_;
    dv.valid_vocab = valid_vocab_;
    dv.max_tokens = max_tokens_;
    dv.min_confidence = min_confidence_;
    dv.tree_mode = tree_mode;
    if (num_tiers_ > 1 && t < num_tiers_ - 1) {
        const ShortlistTier& tier = tiers_[static_cast<std::size_t>(t)];
        if (tier_uses_compact_q4(t)) {
            dv.compact_q4 =
                CompactQ4View{compact_q4_buf_.data(), tier.hot_offset, tier.vocab, tier.row_map_dev};
        } else {
            dv.compact_q4 = CompactQ4View{nullptr, 0, tier.vocab, tier.row_map_dev};
        }
    }
    dv.embed = {shared_.embed, shared_.embed_norm_dev, &paths_, cfg_.rms_norm_eps};
    dv.lm_head = {shared_.unembed, &facts_, &paths_, {}, k_blas_ws_bytes};
    dv.final_norm = final_norm_;
    dv.rope = rope_;
    dv.selector_proj = selector_proj_;
    dv.pred_codebook = pred_codebook_;
    dv.succ_codebook = succ_codebook_;
    dv.layers = layers_;
    dv.kv_rings = st.layer_rings;
    dv.params = st.params_dev;
    dv.embed_stage_dev = st.embed_stage_dev;
    run_draft_graph(dv, c, skip_unembed, out_io, emit_notes);
}

void DFlash2::run_draft_post(int slot, const DraftIo& io, Stream stream) const {
    const SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const int num_pred = (max_tokens_ > 0) ? max_tokens_ : cfg_.num_draft_tokens();
    const float post_cap = (cfg_.softcap_mode == SoftcapMode::after_correction)
                               ? cfg_.final_logit_softcapping
                               : 0.0f;
    kernels::selector_walk(io.cand_ids, io.unary_logits, io.h_sel, pred_codebook_, succ_codebook_,
                           &st.params_dev->block_ids[0], 0, &st.params_dev->temperature, 0.0f,
                           &st.params_dev->seed, 0, num_pred, cfg_.selector_top_k,
                           cfg_.selector_rank, post_cap, st.params_dev->draft_tokens,
                           &st.params_dev->draft_count,
                           (min_confidence_ > 0.0f) ? st.params_dev->draft_confidences : nullptr,
                           min_confidence_, stream);
}

void DFlash2::run_sharded_draft_tail(int slot, const DraftIo& io, Stream stream,
                                     bool use_graph) const {
    const float pre_cap = (cfg_.softcap_mode == SoftcapMode::before_correction)
                              ? cfg_.final_logit_softcapping
                              : 0.0f;
    shared_.sharded_unembed(io.pred_hidden, max_tokens_, valid_vocab_, cfg_.selector_top_k,
                            cfg_.output_multiplier, pre_cap, io.cand_ids, io.unary_logits, stream,
                            use_graph);
    if (use_graph) {
        slots_[static_cast<std::size_t>(slot)].draft_post_graph.launch(stream);
    } else {
        run_draft_post(slot, io, stream);
    }
}

void DFlash2::run_commit_chunk(int slot, nn::Ctx& c, const __nv_bfloat16* taps_bf16_dev, int rows,
                               const int64_t* start_pos_dev, int64_t start_pos,
                               const int32_t* valid_rows_dev) const {
    const SlotState& st = slots_[static_cast<std::size_t>(slot)];
    CommitView cv{};
    cv.cfg = &cfg_;
    cv.ring_slots = ring_slots_;
    cv.fc = fc_;
    cv.hidden_norm = hidden_norm_;
    cv.rope = rope_;
    cv.layers = layers_;
    cv.kv_rings = st.layer_rings;
    run_commit_graph(cv, c, taps_bf16_dev, rows, start_pos_dev, start_pos, valid_rows_dev);
}

void DFlash2::run_batched_commit(std::span<const draft::BatchAdvanceReq> reqs, int total_rows,
                                 Stream stream) {
    const int n = static_cast<int>(reqs.size());
    kernels::BatchCommitDevDesc desc{};
    int row_cursor = 0;
    for (int i = 0; i < n; ++i) {
        const draft::BatchAdvanceReq& r = reqs[static_cast<std::size_t>(i)];
        const int rows = static_cast<int>(r.verified_tokens.size());
        const SlotState& st = slots_[static_cast<std::size_t>(r.slot)];
        desc.src_taps[i] = reinterpret_cast<const __nv_bfloat16*>(r.verified_taps_bf16_dev);
        desc.kv_ring_base[i] = reinterpret_cast<__nv_bfloat16*>(st.kv_ring_base);
        desc.start_pos[i] = static_cast<int64_t>(r.first_verified_pos - 1);
        for (int j = 0; j < rows; ++j) {
            desc.row_slot[row_cursor + j] = static_cast<uint8_t>(i);
            desc.row_local[row_cursor + j] = static_cast<uint8_t>(j);
        }
        row_cursor += rows;
    }
    stage_commit_desc(desc, stream);

    const BatchedCommitView cv{&cfg_, ring_slots_, fc_, hidden_norm_, rope_, layers_};
    void* const ws_base = (batch_scratch_base_ != nullptr) ? batch_scratch_base_ : scratch_base_;
    const std::size_t ws_bytes =
        (batch_scratch_base_ != nullptr) ? batch_scratch_bytes_ : scratch_bytes_;
    auto exec_commit = [&]() {
        nn::Ctx c = nn::Ctx::over(ws_base, ws_bytes, stream);
        run_batched_commit_graph(cv, c, dev_commit_desc_, total_rows);
    };

    if (use_cuda_graphs_ && !is_stream_capturing(stream)) {
        seppia::kernels::dense::ensure_q8_scratch(stream);
        const auto res = model::capture_or_replay(
            batch_commit_graphs_, BatchCommitKey{total_rows, stream}, stream, exec_commit);
        if (res.status != model::GraphReplay::fallback) return;
        perf::state().note("dflash2_batch_graph_fallback",
                           res.error ? res.error
                                     : "batched commit CUDA graph capture failed; using eager path");
    }
    exec_commit();
}

void DFlash2::run_batched_draft_post(const DraftIo& io, int wave_n, int pred_k,
                                     Stream stream) const {
    const float post_cap = (cfg_.softcap_mode == SoftcapMode::after_correction)
                               ? cfg_.final_logit_softcapping
                               : 0.0f;
    kernels::selector_walk_batched_dev(io.cand_ids, io.unary_logits, io.h_sel, pred_codebook_,
                                       succ_codebook_, dev_wave_desc_, wave_n, pred_k,
                                       cfg_.selector_top_k, cfg_.selector_rank, post_cap,
                                       min_confidence_ > 0.0f, min_confidence_, stream);
}

void DFlash2::run_sharded_batched_unembed(const DraftIo& io, int total_pred, Stream stream,
                                          bool use_graph) const {
    const int hidden = cfg_.hidden_size;
    const int top_k = cfg_.selector_top_k;
    const float pre_cap = (cfg_.softcap_mode == SoftcapMode::before_correction)
                              ? cfg_.final_logit_softcapping
                              : 0.0f;
    for (int off = 0; off < total_pred; off += seppia::kernels::dense::k_max_decode_m) {
        const int chunk = std::min(seppia::kernels::dense::k_max_decode_m, total_pred - off);
        shared_.sharded_unembed(
            io.pred_hidden + static_cast<std::size_t>(off) * static_cast<std::size_t>(hidden),
            chunk, valid_vocab_, top_k, cfg_.output_multiplier, pre_cap,
            io.cand_ids + static_cast<std::size_t>(off) * static_cast<std::size_t>(top_k),
            io.unary_logits + static_cast<std::size_t>(off) * static_cast<std::size_t>(top_k),
            stream, use_graph);
    }
}

void DFlash2::run_sharded_batched_tail(const BatchDraftKey& key, const DraftIo& io, int wave_n,
                                       int pred_k, Stream stream) {
    run_sharded_batched_unembed(io, wave_n * pred_k, stream, true);
    const auto post_res = model::capture_or_replay(
        batch_draft_post_graphs_, key, stream,
        [&]() { run_batched_draft_post(io, wave_n, pred_k, stream); });
    if (post_res.status == model::GraphReplay::fallback) {
        perf::state().note("dflash2_batch_graph_fallback",
                           post_res.error
                               ? post_res.error
                               : "batched draft post CUDA graph capture failed; using eager path");
        run_batched_draft_post(io, wave_n, pred_k, stream);
    }
}

void DFlash2::run_batched_draft_pass(int wave_n, int pred_k, int tier_idx, bool tree_mode,
                                     bool skip_unembed, DraftIo* out_io, bool emit_notes,
                                     Stream stream) const {
    const int t = std::clamp(tier_idx, 0, std::max(0, num_tiers_ - 1));
    CompactQ4View cq{};
    if (num_tiers_ > 1 && t < num_tiers_ - 1) {
        const ShortlistTier& tier = tiers_[static_cast<std::size_t>(t)];
        if (tier_uses_compact_q4(t)) {
            cq = CompactQ4View{compact_q4_buf_.data(), tier.hot_offset, tier.vocab,
                               tier.row_map_dev};
        } else {
            cq = CompactQ4View{nullptr, 0, tier.vocab, tier.row_map_dev};
        }
    }
    const BatchedDraftView dv{
        &cfg_, ring_slots_, valid_vocab_, pred_k, min_confidence_, embed_on_host_, tree_mode, cq,
        {shared_.embed, shared_.embed_norm_dev, &paths_, cfg_.rms_norm_eps},
        {shared_.unembed, &facts_, &paths_, {}, k_blas_ws_bytes},
        final_norm_, rope_, selector_proj_, pred_codebook_, succ_codebook_, layers_,
    };
    void* const ws_base = (batch_scratch_base_ != nullptr) ? batch_scratch_base_ : scratch_base_;
    const std::size_t ws_bytes =
        (batch_scratch_base_ != nullptr) ? batch_scratch_bytes_ : scratch_bytes_;
    nn::Ctx c = nn::Ctx::over(ws_base, ws_bytes, stream);
    run_batched_draft_graph(dv, c, wave_n, pred_k, dev_wave_desc_, skip_unembed, out_io,
                            emit_notes);
}

void DFlash2::run_batched_draft_wave(int wave_n, int pred_k, bool tree_mode,
                                     const kernels::BatchDraftWaveDesc& desc, Stream stream) {
    stage_wave_desc(desc, stream);
    const int total_pred = wave_n * pred_k;
    const int tier_idx = active_tier_;
    const bool sharded = !tree_mode && static_cast<bool>(shared_.sharded_unembed);
    const bool capturing = is_stream_capturing(stream);
    auto run_eager = [&]() {
        DraftIo io{};
        run_batched_draft_pass(wave_n, pred_k, tier_idx, tree_mode, sharded, sharded ? &io : nullptr,
                               !capturing, stream);
        if (sharded) {
            run_sharded_batched_unembed(io, total_pred, stream, false);
            run_batched_draft_post(io, wave_n, pred_k, stream);
        }
    };
    if (!use_cuda_graphs_ || capturing) {
        run_eager();
        return;
    }

    seppia::kernels::dense::ensure_q8_scratch(stream);
    const BatchDraftKey key{wave_n, pred_k, tier_idx, tree_mode, stream};
    DraftIo captured_io{};
    const bool use_q4 = tier_uses_compact_q4(tier_idx);
    model::GraphCacheEntry<BatchDraftKey, BatchDraftPayload>* entry = nullptr;
    const auto res = model::capture_or_replay(
        batch_draft_graphs_, key, stream,
        [&]() {
            run_batched_draft_pass(wave_n, pred_k, tier_idx, tree_mode, sharded,
                                   sharded ? &captured_io : nullptr, false, stream);
        },
        [&]() {
            return BatchDraftPayload{
                captured_io,
                !sharded && lm_head_uses_topk_fallback(shared_.unembed, total_pred,
                                                       cfg_.selector_top_k, use_q4),
                !sharded && lm_head_uses_dequant_fallback(shared_.unembed, total_pred,
                                                          cfg_.selector_top_k, use_q4),
            };
        },
        &entry);
    if (res.status == model::GraphReplay::fallback) {
        perf::state().note("dflash2_batch_graph_fallback",
                           res.error
                               ? res.error
                               : "batched draft wave CUDA graph capture failed; using eager path");
        run_eager();
        return;
    }
    note_lm_head_fallbacks(entry->payload.uses_topk_fallback, entry->payload.uses_dequant_fallback);
    if (sharded) run_sharded_batched_tail(key, entry->payload.io, wave_n, pred_k, stream);
}

void DFlash2::dispatch_draft_wave(std::span<const draft::BatchAdvanceReq> reqs,
                                  std::span<const int> wave_indices, Stream stream) {
    const int wave_n = static_cast<int>(wave_indices.size());
    if (wave_n <= 0) return;

    kernels::BatchDraftWaveDesc desc{};
    int pred_k = 1;
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);

    for (int bi = 0; bi < wave_n; ++bi) {
        const draft::BatchAdvanceReq& r =
            reqs[static_cast<std::size_t>(wave_indices[static_cast<std::size_t>(bi)])];
        SlotState& st = slots_[static_cast<std::size_t>(r.slot)];
        const int commit_rows = static_cast<int>(r.verified_tokens.size());
        const int next_pos = (r.first_verified_pos - 1) + commit_rows;
        const int slot_cap =
            (r.max_draft_tokens > 0) ? std::clamp(r.max_draft_tokens, 1, max_tokens_) : max_tokens_;
        desc.slot_cap[bi] = slot_cap;
        pred_k = std::max(pred_k, slot_cap);

        desc.params[bi] = st.params_dev;
        desc.kv_ring_base[bi] = reinterpret_cast<const __nv_bfloat16*>(st.kv_ring_base);
        desc.embed_stage[bi] = st.embed_stage_dev;
        desc.prefix_len[bi] = static_cast<int64_t>(next_pos);
        desc.temperature[bi] = r.temperature;
        desc.seed[bi] = r.seed;

        if (r.verified_tokens_dev != nullptr && !embed_on_host_) {
            desc.anchor_dev[bi] = r.verified_tokens_dev + (commit_rows - 1);
            desc.anchor_token[bi] = 0;
        } else {
            const int32_t safe_anchor = draft::sanitize_token_id(r.verified_tokens.back());
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance_batch: anchor out of range");
            desc.anchor_dev[bi] = nullptr;
            desc.anchor_token[bi] = safe_anchor;
            if (embed_on_host_) {
                const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                         static_cast<std::size_t>(safe_anchor) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(st.embed_stage_dev, anchor_row, row_bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
        }
    }

    for (int bi = 0; bi < wave_n; ++bi) {
        const draft::BatchAdvanceReq& r =
            reqs[static_cast<std::size_t>(wave_indices[static_cast<std::size_t>(bi)])];
        const int eff_cap = std::min(pred_k, desc.slot_cap[bi]);
        desc.slot_cap[bi] = eff_cap;
        slots_[static_cast<std::size_t>(r.slot)].proposal_max_tokens = eff_cap;
    }

    sync_active_shortlist(stream);
    run_batched_draft_wave(wave_n, pred_k, false, desc, stream);
}

void DFlash2::launch_draft_graph(int slot, int tier_idx, bool tree_mode, Stream stream) {
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const int t = std::clamp(tier_idx, 0, std::max(0, num_tiers_ - 1));
    const auto tu = static_cast<std::size_t>(t);
    cuda::Graph& g = tree_mode ? st.draft_tree_graphs[tu] : st.draft_graphs[tu];
    if (!g.is_ready()) {
        seppia::kernels::dense::ensure_q8_scratch(stream);
        g.capture(stream, [this, slot, t, tree_mode, stream]() {
            nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
            run_draft_pass(slot, c, t, tree_mode, false, nullptr, false);
        });
        g.instantiate(stream);
    }
    const bool use_q4 = tier_uses_compact_q4(t);
    const bool topk_fb =
        !shared_.sharded_unembed &&
        lm_head_uses_topk_fallback(shared_.unembed, max_tokens_, cfg_.selector_top_k, use_q4);
    const bool dq_fb =
        !shared_.sharded_unembed &&
        lm_head_uses_dequant_fallback(shared_.unembed, max_tokens_, cfg_.selector_top_k, use_q4);
    note_lm_head_fallbacks(topk_fb, dq_fb);
    g.launch(stream);
}

void DFlash2::ensure_graphs(Stream stream) {
    if (slots_.empty()) return;
    bool all_ready = true;
    for (const auto& st : slots_) {
        if (!st.graph_ready) {
            all_ready = false;
            break;
        }
    }
    if (all_ready) return;

    const std::size_t stage_bytes = static_cast<std::size_t>(std::max(cfg_.block_size, k_max_dflash_tree_nodes)) *
                                    static_cast<std::size_t>(cfg_.num_taps()) *
                                    static_cast<std::size_t>(cfg_.hidden_size) *
                                    sizeof(__nv_bfloat16);
    SlotState& warm_slot = slots_[0];
    CUDA_CHECK(cudaMemsetAsync(warm_slot.commit_taps_stage_dev, 0, stage_bytes, stream));
    kernels::set_advance_params(warm_slot.params_dev, 0, nullptr, cfg_.mask_token_id,
                                cfg_.block_size, 0, 0, 0.0f, 0, stream);
    for (int r = 1; r <= cfg_.block_size; ++r) {
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit_chunk(0, warm, warm_slot.commit_taps_stage_dev, r,
                         &warm_slot.params_dev->commit_start_pos, 0);
    }
    seppia::kernels::dense::ensure_q8_scratch(stream);
    {
        nn::Ctx warm = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        if (shared_.sharded_unembed) {
            DraftIo warm_io{};
            run_draft_pass(0, warm, 0, false, true, &warm_io, false);
            const std::size_t n_cand = static_cast<std::size_t>(max_tokens_) *
                                       static_cast<std::size_t>(cfg_.selector_top_k);
            CUDA_CHECK(cudaMemsetAsync(warm_io.cand_ids, 0, n_cand * sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(warm_io.unary_logits, 0, n_cand * sizeof(float), stream));
            run_draft_post(0, warm_io, stream);
        } else {
            run_draft_pass(0, warm, 0, false, false, nullptr, false);
        }
    }
    cuda::sync_setup(stream);

    const int n_slots = static_cast<int>(slots_.size());
    for (int s = 0; s < n_slots; ++s) {
        SlotState& st = slots_[static_cast<std::size_t>(s)];
        if (st.graph_ready) continue;
        for (int r = 1; r <= cfg_.block_size; ++r) {
            st.commit_graphs[static_cast<std::size_t>(r - 1)].capture(
                stream, [this, s, stream, r]() {
                    const SlotState& sr = slots_[static_cast<std::size_t>(s)];
                    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                    run_commit_chunk(s, c, sr.commit_taps_stage_dev, r,
                                     &sr.params_dev->commit_start_pos, 0);
                });
            st.commit_graphs[static_cast<std::size_t>(r - 1)].instantiate(stream);
        }
        if (shared_.sharded_unembed) {
            st.draft_graphs[0].capture(stream, [this, s, stream, &st]() {
                nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                run_draft_pass(s, c, 0, false, true, &st.draft_io, false);
            });
            st.draft_graphs[0].instantiate(stream);
            st.draft_post_graph.capture(
                stream, [this, s, stream, &st]() { run_draft_post(s, st.draft_io, stream); });
            st.draft_post_graph.instantiate(stream);
        } else {
            st.draft_graphs[0].capture(stream, [this, s, stream]() {
                nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
                run_draft_pass(s, c, 0, false, false, nullptr, false);
            });
            st.draft_graphs[0].instantiate(stream);
        }
        st.graph_ready = true;
    }

    CUDA_CHECK(cudaMemsetAsync(warm_slot.kv_ring_base, 0, kv_ring_bytes_, stream));
    CUDA_CHECK(cudaMemsetAsync(warm_slot.params_dev, 0, sizeof(DeviceParams), stream));
    cuda::sync_setup(stream);
}

void DFlash2::commit_taps_only(const uint16_t* taps_bf16_dev, int rows, int start_pos,
                               Stream stream) {
    commit_taps_only_slot(0, taps_bf16_dev, rows, start_pos, stream);
}

void DFlash2::commit_taps_only_slot(int slot, const uint16_t* taps_bf16_dev, int rows,
                                    int start_pos, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr, "dflash2::commit_taps: null taps");
    SEPPIA_CHECK(start_pos >= 0, "dflash2::commit_taps: negative start_pos");

    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const std::size_t tap_stride =
        static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
    if (use_cuda_graphs_ && !is_stream_capturing(stream) && st.graph_ready &&
        rows <= cfg_.block_size && rows <= ring_slots_) {
        CUDA_CHECK(cudaMemcpyAsync(st.commit_taps_stage_dev, taps_bf16_dev,
                                   static_cast<std::size_t>(rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        kernels::set_commit_pos(st.params_dev, static_cast<int64_t>(start_pos), stream);
        st.commit_graphs[static_cast<std::size_t>(rows - 1)].launch(stream);
        st.length = start_pos + rows;
        return;
    }

    int skip = 0;
    if (rows > ring_slots_) skip = rows - ring_slots_;
    const auto* base = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);

    for (int off = skip; off < rows; off += k_ctx_chunk_rows) {
        const int n = std::min(k_ctx_chunk_rows, rows - off);
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_commit_chunk(slot, c, base + static_cast<std::size_t>(off) * tap_stride, n, nullptr,
                         static_cast<int64_t>(start_pos + off));
    }
    st.length = start_pos + rows;
}

void DFlash2::commit_tree_taps_dev(const uint16_t* tree_taps_bf16_dev,
                                   const int32_t* path_indices_dev, const int32_t* valid_rows_dev,
                                   int max_rows, int64_t start_pos, const int64_t* start_pos_dev,
                                   Stream stream, int slot) {
    check_slot(slot);
    last_stream_ = stream;
    if (max_rows <= 0) return;
    const int cap_rows = std::max(cfg_.block_size, k_max_dflash_tree_nodes);
    SEPPIA_CHECK(tree_taps_bf16_dev != nullptr && max_rows <= cap_rows,
                 "dflash2::commit_tree_taps_dev: invalid arguments");
    SEPPIA_CHECK(start_pos_dev != nullptr || start_pos >= 0,
                 "dflash2::commit_tree_taps_dev: negative start_pos");
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const int tap_cols = cfg_.num_taps() * cfg_.hidden_size;
    kernels::gather_tree_taps_dev(reinterpret_cast<const __nv_bfloat16*>(tree_taps_bf16_dev),
                                  path_indices_dev, valid_rows_dev, st.commit_taps_stage_dev,
                                  max_rows, tap_cols, stream);
    nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
    run_commit_chunk(slot, c, st.commit_taps_stage_dev, max_rows, start_pos_dev, start_pos,
                     valid_rows_dev);
}

void DFlash2::launch_draft(int slot, int32_t anchor_token, const int32_t* anchor_dev, int token_pos,
                           float temperature, uint64_t seed, Stream stream,
                           int64_t rope_pos_offset) {
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    st.proposal_max_tokens = max_tokens_;
    if (embed_on_host_) {
        SEPPIA_CHECK(anchor_dev == nullptr, "dflash2: host embedding requires host anchor token");
        const std::size_t row_bytes =
            static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
        const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                 static_cast<std::size_t>(anchor_token) * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(st.embed_stage_dev, anchor_row, row_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }
    sync_active_shortlist(stream);
    kernels::set_params(st.params_dev, anchor_token, anchor_dev, cfg_.mask_token_id,
                        cfg_.block_size, static_cast<int64_t>(token_pos), temperature, seed, stream,
                        rope_pos_offset, 0.0f, tree_cfg_.depth_decay, tree_cfg_.max_width, 0, 0, {},
                        cfg_.vocab_size);
    const bool capturing = is_stream_capturing(stream);
    if (use_cuda_graphs_ && !capturing && st.graph_ready) {
        if (shared_.sharded_unembed) {
            note_lm_head_fallbacks(draft_uses_topk_fallback_, draft_uses_dequant_fallback_);
            st.draft_graphs[0].launch(stream);
            run_sharded_draft_tail(slot, st.draft_io, stream, true);
        } else {
            launch_draft_graph(slot, active_tier_, false, stream);
        }
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        if (shared_.sharded_unembed) {
            DraftIo io{};
            run_draft_pass(slot, c, 0, false, true, &io, !capturing);
            run_sharded_draft_tail(slot, io, stream, false);
        } else {
            run_draft_pass(slot, c, active_tier_, false, false, nullptr, !capturing);
        }
    }
}

TreeProposal DFlash2::propose_tree_dev(int32_t anchor_token, const int32_t* anchor_dev,
                                       int64_t token_pos, const int64_t* token_pos_dev,
                                       float temperature, uint64_t seed, Stream stream, int slot,
                                       const TreeConfig* override_cfg, int64_t rope_pos_offset,
                                       const uint64_t* seed_dev) {
    check_slot(slot);
    SEPPIA_CHECK(supports_tree_mode(), "dflash2::propose_tree_dev: sharded unembed unsupported");
    SEPPIA_CHECK(token_pos_dev != nullptr || token_pos >= 0,
                 "dflash2::propose_tree_dev: negative token_pos");
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const TreeConfig eff_cfg = (override_cfg != nullptr) ? *override_cfg : tree_cfg_;
    const int target_nodes = resolved_tree_target_nodes(eff_cfg);
    const int evict_nodes = resolved_tree_evict_nodes(eff_cfg, target_nodes);

    int32_t safe_anchor = 0;
    if (anchor_dev == nullptr) {
        safe_anchor = draft::sanitize_token_id(anchor_token);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                     "dflash2::propose_tree_dev: anchor out of range");
        const std::array<int32_t, 1> anchor_arr{safe_anchor};
        observe_tokens(anchor_arr);
        if (embed_on_host_) {
            const std::size_t row_bytes =
                static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
            const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                     static_cast<std::size_t>(safe_anchor) * row_bytes;
            CUDA_CHECK(cudaMemcpyAsync(st.embed_stage_dev, anchor_row, row_bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
    } else {
        SEPPIA_CHECK(!embed_on_host_,
                     "dflash2::propose_tree_dev: host embedding requires host anchor token");
    }

    const SuffixHint hint = suffix_hint_;
    suffix_hint_ = {};
    sync_active_shortlist(stream);
    const float raw_temp = (temperature > 0.0f) ? temperature : 0.0f;
    kernels::set_params_dev(st.params_dev, safe_anchor, anchor_dev, cfg_.mask_token_id,
                            cfg_.block_size, token_pos, token_pos_dev, raw_temp,
                            (seed_dev != nullptr) ? uint64_t{0} : seed, stream, rope_pos_offset,
                            eff_cfg.temp, eff_cfg.depth_decay, eff_cfg.max_width, target_nodes,
                            evict_nodes, hint, cfg_.vocab_size, seed_dev);

    const bool capturing = is_stream_capturing(stream);
    if (use_cuda_graphs_ && !capturing && st.graph_ready) {
        launch_draft_graph(slot, active_tier_, true, stream);
    } else {
        nn::Ctx c = nn::Ctx::over(scratch_base_, scratch_bytes_, stream);
        run_draft_pass(slot, c, active_tier_, true, false, nullptr, !capturing);
    }
    st.proposal_max_tokens = std::min(target_nodes - 1, k_max_block_size);
    return make_tree_proposal(st, eff_cfg);
}

void DFlash2::propose_batch_tree_dev(std::span<const BatchTreeReq> reqs, Stream stream) {
    if (reqs.empty()) return;
    SEPPIA_CHECK(supports_tree_mode(),
                 "dflash2::propose_batch_tree_dev: sharded unembed unsupported");
    const int n_reqs = static_cast<int>(reqs.size());
    SEPPIA_CHECK(n_reqs <= k_max_slots, "dflash2::propose_batch_tree_dev: too many requests");

    std::array<bool, k_max_slots> seen{};
    for (int i = 0; i < n_reqs; ++i) {
        const BatchTreeReq& r = reqs[static_cast<std::size_t>(i)];
        check_slot(r.slot);
        SEPPIA_CHECK(r.token_pos >= 0, "dflash2::propose_batch_tree_dev: negative token_pos");
        SEPPIA_CHECK(!seen[static_cast<std::size_t>(r.slot)],
                     "dflash2::propose_batch_tree_dev: duplicate slot");
        seen[static_cast<std::size_t>(r.slot)] = true;
        if (r.anchor_dev == nullptr) {
            const int32_t safe_anchor = draft::sanitize_token_id(r.anchor_token);
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::propose_batch_tree_dev: anchor out of range");
            const std::array<int32_t, 1> anchor_arr{safe_anchor};
            observe_tokens(anchor_arr);
        } else {
            SEPPIA_CHECK(!embed_on_host_,
                         "dflash2::propose_batch_tree_dev: host embedding requires host anchor");
        }
    }

    last_stream_ = stream;
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);

    for (int w0 = 0; w0 < n_reqs; w0 += k_max_draft_wave_slots) {
        const int wave_n = std::min(k_max_draft_wave_slots, n_reqs - w0);
        kernels::BatchDraftWaveDesc desc{};
        int pred_k = 1;
        for (int bi = 0; bi < wave_n; ++bi) {
            const BatchTreeReq& r = reqs[static_cast<std::size_t>(w0 + bi)];
            SlotState& st = slots_[static_cast<std::size_t>(r.slot)];
            const int target_nodes =
                std::clamp(r.target_nodes > 0 ? r.target_nodes : cfg_.block_size, 4,
                           k_max_dflash_tree_nodes);
            const int slot_pred = std::clamp(target_nodes - 1, 1, cfg_.num_draft_tokens());
            pred_k = std::max(pred_k, slot_pred);

            desc.params[bi] = st.params_dev;
            desc.kv_ring_base[bi] = reinterpret_cast<const __nv_bfloat16*>(st.kv_ring_base);
            desc.embed_stage[bi] = st.embed_stage_dev;
            desc.prefix_len[bi] = static_cast<int64_t>(r.token_pos);
            desc.temperature[bi] = (r.temperature > 0.0f) ? r.temperature : 0.0f;
            desc.seed[bi] = r.seed;
            desc.slot_cap[bi] = slot_pred;
            desc.tree_target_nodes[bi] = target_nodes;
            desc.tree_temp[bi] = r.tree_temp;
            desc.tree_depth_decay[bi] = (r.depth_decay > 0.0f) ? r.depth_decay : 0.95f;
            desc.tree_max_width[bi] = (r.max_width > 0) ? r.max_width : 4;

            if (r.anchor_dev != nullptr && !embed_on_host_) {
                desc.anchor_dev[bi] = r.anchor_dev;
                desc.anchor_token[bi] = 0;
            } else {
                const int32_t safe_anchor = draft::sanitize_token_id(r.anchor_token);
                desc.anchor_dev[bi] = nullptr;
                desc.anchor_token[bi] = safe_anchor;
                if (embed_on_host_) {
                    const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                             static_cast<std::size_t>(safe_anchor) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(st.embed_stage_dev, anchor_row, row_bytes,
                                               cudaMemcpyHostToDevice, stream));
                }
            }
            st.proposal_max_tokens = std::min(target_nodes - 1, k_max_block_size);
        }
        sync_active_shortlist(stream);
        run_batched_draft_wave(wave_n, pred_k, true, desc, stream);
    }
}

draft::Proposal DFlash2::cascade_draft_dev(int32_t anchor_token, const int32_t* anchor_dev,
                                           int base_pos, int rope_offset, float temperature,
                                           uint64_t seed, Stream stream, int slot) {
    check_slot(slot);
    SEPPIA_CHECK(base_pos >= 0 && rope_offset > 0, "dflash2::cascade_draft_dev: invalid position");
    int32_t safe_anchor = 0;
    if (anchor_dev == nullptr) {
        safe_anchor = draft::sanitize_token_id(anchor_token);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                     "dflash2::cascade_draft_dev: anchor out of range");
    }
    launch_draft(slot, safe_anchor, anchor_dev, base_pos, temperature, seed, stream,
                 static_cast<int64_t>(rope_offset));
    return make_proposal(slots_[static_cast<std::size_t>(slot)]);
}

int DFlash2::cascade_draft_tokens(int32_t anchor_token, int base_pos, int rope_offset,
                                  float temperature, uint64_t seed, std::span<int32_t> out_tokens,
                                  std::span<float> out_confs, Stream stream) {
    return cascade_draft_tokens_slot(0, anchor_token, base_pos, rope_offset, temperature, seed,
                                     out_tokens, out_confs, stream);
}

int DFlash2::cascade_draft_tokens_slot(int slot, int32_t anchor_token, int base_pos,
                                       int rope_offset, float temperature, uint64_t seed,
                                       std::span<int32_t> out_tokens, std::span<float> out_confs,
                                       Stream stream) {
    check_slot(slot);
    if (cascade_io_pinned_.data() == nullptr || base_pos < 0 || rope_offset <= 0 ||
        out_tokens.empty() || out_confs.empty()) {
        return 0;
    }
    const int32_t safe_anchor = draft::sanitize_token_id(anchor_token);
    if (safe_anchor < 0 || safe_anchor >= cfg_.vocab_size) return 0;
    launch_draft(slot, safe_anchor, nullptr, base_pos, temperature, seed, stream,
                 static_cast<int64_t>(rope_offset));
    const SlotState& st = slots_[static_cast<std::size_t>(slot)];
    struct CascadeIoHost {
        int32_t draft_tokens[k_max_block_size];
        float draft_confidences[k_max_block_size];
        int32_t draft_count;
    };
    static_assert(sizeof(CascadeIoHost) <= 256u);
    auto* hio = reinterpret_cast<CascadeIoHost*>(cascade_io_pinned_.data());
    CUDA_CHECK(cudaMemcpyAsync(hio->draft_tokens, st.params_dev->draft_tokens,
                               sizeof(hio->draft_tokens), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hio->draft_confidences, st.params_dev->draft_confidences,
                               sizeof(hio->draft_confidences), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&hio->draft_count, &st.params_dev->draft_count, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    const int count = std::min({hio->draft_count, static_cast<int>(out_tokens.size()),
                                static_cast<int>(out_confs.size()), max_tokens_});
    if (count <= 0) return 0;
    for (int i = 0; i < count; ++i) {
        out_tokens[static_cast<std::size_t>(i)] = hio->draft_tokens[i];
        out_confs[static_cast<std::size_t>(i)] =
            (min_confidence_ > 0.0f) ? hio->draft_confidences[i] : 1.0f;
    }
    return count;
}

void DFlash2::reset(Stream stream) {
    reset_shortlist_state();
    suffix_hint_ = {};
    reset_slot(0, stream);
}

void DFlash2::reset_slot(int slot, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    st.length = 0;
    st.proposal_max_tokens = max_tokens_;
    CUDA_CHECK(cudaMemsetAsync(st.kv_ring_base, 0, kv_ring_bytes_, stream));
}

void DFlash2::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                          int start_token_pos, Stream stream) {
    note_prompt_slot(0, tokens, taps_bf16_dev, start_token_pos, stream);
}

void DFlash2::note_prompt_slot(int slot, std::span<const int32_t> tokens,
                               const uint16_t* taps_bf16_dev, int start_token_pos, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    if (tokens.empty()) return;
    observe_tokens(tokens);
    commit_taps_only_slot(slot, taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos,
                          stream);
}

draft::Proposal DFlash2::propose(int32_t anchor_token, int token_pos, float temperature,
                                 uint64_t seed, Stream stream) {
    return propose_slot(0, anchor_token, token_pos, temperature, seed, stream);
}

draft::Proposal DFlash2::propose_slot(int slot, int32_t anchor_token, int token_pos,
                                      float temperature, uint64_t seed, Stream stream) {
    check_slot(slot);
    const int32_t safe_anchor = draft::sanitize_token_id(anchor_token);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                 "dflash2::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "dflash2::propose: negative token_pos");
    const std::array<int32_t, 1> anchor_arr{safe_anchor};
    observe_tokens(anchor_arr);
    launch_draft(slot, safe_anchor, nullptr, token_pos, temperature, seed, stream);
    return make_proposal(slots_[static_cast<std::size_t>(slot)]);
}

draft::Proposal DFlash2::advance(std::span<const int32_t> verified_tokens,
                                 const int32_t* verified_tokens_dev,
                                 const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                 float temperature, uint64_t seed, Stream stream) {
    return advance_slot(0, verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                        first_verified_pos, temperature, seed, stream);
}

draft::Proposal DFlash2::advance_slot(int slot, std::span<const int32_t> verified_tokens,
                                      const int32_t* verified_tokens_dev,
                                      const uint16_t* verified_taps_bf16_dev,
                                      int first_verified_pos, float temperature, uint64_t seed,
                                      Stream stream) {
    check_slot(slot);
    SEPPIA_CHECK(!verified_tokens.empty(), "dflash2::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "dflash2::advance: first_verified_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "dflash2::advance: null verified taps");

    observe_tokens(verified_tokens);

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];

    if (use_cuda_graphs_ && !is_stream_capturing(stream) && st.graph_ready &&
        commit_rows <= cfg_.block_size && commit_rows <= ring_slots_) {
        const std::size_t tap_stride =
            static_cast<std::size_t>(cfg_.num_taps()) * static_cast<std::size_t>(cfg_.hidden_size);
        CUDA_CHECK(cudaMemcpyAsync(st.commit_taps_stage_dev, verified_taps_bf16_dev,
                                   static_cast<std::size_t>(commit_rows) * tap_stride *
                                       sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
        if (verified_tokens_dev != nullptr && !embed_on_host_) {
            kernels::set_advance_params(st.params_dev, 0, verified_tokens_dev + (commit_rows - 1),
                                        cfg_.mask_token_id, cfg_.block_size,
                                        static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), temperature, seed, stream,
                                        0, 0.0f, tree_cfg_.depth_decay, tree_cfg_.max_width, 0, 0,
                                        {}, cfg_.vocab_size);
        } else {
            const int32_t safe_anchor = draft::sanitize_token_id(verified_tokens.back());
            SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                         "dflash2::advance: anchor out of range");
            if (embed_on_host_) {
                const std::size_t row_bytes =
                    static_cast<std::size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16);
                const auto* anchor_row = static_cast<const std::byte*>(shared_.embed.data) +
                                         static_cast<std::size_t>(safe_anchor) * row_bytes;
                CUDA_CHECK(cudaMemcpyAsync(st.embed_stage_dev, anchor_row, row_bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
            kernels::set_advance_params(st.params_dev, safe_anchor, nullptr, cfg_.mask_token_id,
                                        cfg_.block_size, static_cast<int64_t>(commit_start),
                                        static_cast<int64_t>(next_pos), temperature, seed, stream,
                                        0, 0.0f, tree_cfg_.depth_decay, tree_cfg_.max_width, 0, 0,
                                        {}, cfg_.vocab_size);
        }
        sync_active_shortlist(stream);
        st.commit_graphs[static_cast<std::size_t>(commit_rows - 1)].launch(stream);
        if (shared_.sharded_unembed) {
            note_lm_head_fallbacks(draft_uses_topk_fallback_, draft_uses_dequant_fallback_);
            st.draft_graphs[0].launch(stream);
            run_sharded_draft_tail(slot, st.draft_io, stream, true);
        } else {
            launch_draft_graph(slot, active_tier_, false, stream);
        }
        st.length = next_pos;
        st.proposal_max_tokens = max_tokens_;
        return make_proposal(st);
    }

    commit_taps_only_slot(slot, verified_taps_bf16_dev, commit_rows, commit_start, stream);
    if (verified_tokens_dev != nullptr && !embed_on_host_) {
        launch_draft(slot, 0, verified_tokens_dev + (commit_rows - 1), next_pos, temperature, seed,
                     stream);
    } else {
        const int32_t safe_anchor = draft::sanitize_token_id(verified_tokens.back());
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                     "dflash2::advance: anchor out of range");
        launch_draft(slot, safe_anchor, nullptr, next_pos, temperature, seed, stream);
    }
    return make_proposal(st);
}

void DFlash2::finish_round(std::span<const int32_t> accepted_tokens,
                           const int32_t* accepted_tokens_dev,
                           const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                           Stream stream) {
    finish_round_slot(0, accepted_tokens, accepted_tokens_dev, verified_taps_bf16_dev,
                      first_accepted_pos, stream);
}

void DFlash2::finish_round_slot(int slot, std::span<const int32_t> accepted_tokens,
                                const int32_t* accepted_tokens_dev,
                                const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                Stream stream) {
    (void)accepted_tokens_dev;
    check_slot(slot);
    SEPPIA_CHECK(first_accepted_pos >= 1, "dflash2::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "dflash2::finish_round: null verified taps");
    if (!accepted_tokens.empty()) observe_tokens(accepted_tokens);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps_only_slot(slot, verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

void DFlash2::advance_batch(std::span<const draft::BatchAdvanceReq> reqs, Stream stream) {
    if (reqs.empty()) return;
    if (reqs.size() == 1) {
        const draft::BatchAdvanceReq& r = reqs[0];
        check_slot(r.slot);
        SEPPIA_CHECK(!r.verified_tokens.empty(),
                     "dflash2::advance_batch: verified_tokens is empty");
        SEPPIA_CHECK(r.first_verified_pos >= 1,
                     "dflash2::advance_batch: first_verified_pos must be >= 1");
        SEPPIA_CHECK(r.verified_taps_bf16_dev != nullptr,
                     "dflash2::advance_batch: null verified taps");
        if (r.skip_draft) {
            observe_tokens(r.verified_tokens);
            commit_taps_only_slot(r.slot, r.verified_taps_bf16_dev,
                                  static_cast<int>(r.verified_tokens.size()),
                                  r.first_verified_pos - 1, stream);
            return;
        }
        const int slot_cap =
            (r.max_draft_tokens > 0) ? std::clamp(r.max_draft_tokens, 1, max_tokens_) : max_tokens_;
        if (slot_cap == max_tokens_) {
            (void)advance_slot(r.slot, r.verified_tokens, r.verified_tokens_dev,
                               r.verified_taps_bf16_dev, r.first_verified_pos, r.temperature,
                               r.seed, stream);
            return;
        }
        observe_tokens(r.verified_tokens);
        commit_taps_only_slot(r.slot, r.verified_taps_bf16_dev,
                              static_cast<int>(r.verified_tokens.size()), r.first_verified_pos - 1,
                              stream);
        const std::array<int, 1> single_idx{0};
        dispatch_draft_wave(reqs, single_idx, stream);
        return;
    }

    const int n_reqs = static_cast<int>(reqs.size());
    SEPPIA_CHECK(n_reqs <= k_max_slots, "dflash2::advance_batch: too many requests");

    std::array<bool, k_max_slots> seen{};
    int total_commit = 0;
    bool can_batch_commit = true;
    std::array<int, k_max_slots> draft_indices{};
    int n_draft = 0;

    for (int i = 0; i < n_reqs; ++i) {
        const draft::BatchAdvanceReq& r = reqs[static_cast<std::size_t>(i)];
        check_slot(r.slot);
        const auto sl_u = static_cast<std::size_t>(r.slot);
        SEPPIA_CHECK(!seen[sl_u], "dflash2::advance_batch: duplicate slot");
        seen[sl_u] = true;
        SEPPIA_CHECK(!r.verified_tokens.empty(),
                     "dflash2::advance_batch: verified_tokens is empty");
        SEPPIA_CHECK(r.first_verified_pos >= 1,
                     "dflash2::advance_batch: first_verified_pos must be >= 1");
        SEPPIA_CHECK(r.verified_taps_bf16_dev != nullptr,
                     "dflash2::advance_batch: null verified taps");
        observe_tokens(r.verified_tokens);
        const int rows = static_cast<int>(r.verified_tokens.size());
        if (rows > ring_slots_) can_batch_commit = false;
        total_commit += rows;
        if (!r.skip_draft) {
            draft_indices[static_cast<std::size_t>(n_draft++)] = i;
        }
    }
    if (total_commit > k_max_batch_commit_rows) can_batch_commit = false;

    last_stream_ = stream;
    if (can_batch_commit && total_commit > 0) {
        run_batched_commit(reqs, total_commit, stream);
        for (int i = 0; i < n_reqs; ++i) {
            const draft::BatchAdvanceReq& r = reqs[static_cast<std::size_t>(i)];
            slots_[static_cast<std::size_t>(r.slot)].length =
                (r.first_verified_pos - 1) + static_cast<int>(r.verified_tokens.size());
        }
    } else {
        if (total_commit > 0) {
            perf::state().note("dflash2_advance_batch_serial_fallback",
                               "batched commit gate unmet; committing slots serially");
        }
        for (int i = 0; i < n_reqs; ++i) {
            const draft::BatchAdvanceReq& r = reqs[static_cast<std::size_t>(i)];
            commit_taps_only_slot(r.slot, r.verified_taps_bf16_dev,
                                  static_cast<int>(r.verified_tokens.size()),
                                  r.first_verified_pos - 1, stream);
        }
    }

    for (int w0 = 0; w0 < n_draft; w0 += k_max_draft_wave_slots) {
        const int wave_n = std::min(k_max_draft_wave_slots, n_draft - w0);
        if (wave_n == 1) {
            const draft::BatchAdvanceReq& r =
                reqs[static_cast<std::size_t>(draft_indices[static_cast<std::size_t>(w0)])];
            const int slot_cap = (r.max_draft_tokens > 0)
                                     ? std::clamp(r.max_draft_tokens, 1, max_tokens_)
                                     : max_tokens_;
            if (slot_cap == max_tokens_) {
                const int commit_rows = static_cast<int>(r.verified_tokens.size());
                const int next_pos = (r.first_verified_pos - 1) + commit_rows;
                if (r.verified_tokens_dev != nullptr && !embed_on_host_) {
                    launch_draft(r.slot, 0, r.verified_tokens_dev + (commit_rows - 1), next_pos,
                                 r.temperature, r.seed, stream);
                } else {
                    const int32_t safe_anchor = draft::sanitize_token_id(r.verified_tokens.back());
                    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < cfg_.vocab_size,
                                 "dflash2::advance_batch: anchor out of range");
                    launch_draft(r.slot, safe_anchor, nullptr, next_pos, r.temperature, r.seed,
                                 stream);
                }
                continue;
            }
        }
        dispatch_draft_wave(
            reqs,
            std::span<const int>(draft_indices.data() + w0, static_cast<std::size_t>(wave_n)),
            stream);
    }
}

draft::Proposal DFlash2::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    return override_proposal_slot(0, tokens, stream);
}

draft::Proposal DFlash2::override_proposal_slot(int slot, std::span<const int32_t> tokens,
                                                Stream stream, int max_tokens_cap) {
    check_slot(slot);
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    const int eff_cap =
        (max_tokens_cap > 0) ? std::clamp(max_tokens_cap, 1, max_tokens_) : max_tokens_;
    const int count = std::min(static_cast<int>(tokens.size()), eff_cap);
    kernels::override_draft_tokens(st.params_dev, tokens.data(), count, stream);
    st.proposal_max_tokens = eff_cap;
    return make_proposal(st);
}

void DFlash2::save_checkpoint(Stream stream) { save_checkpoint_slot(0, stream); }

void DFlash2::save_checkpoint_slot(int slot, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    CUDA_CHECK(cudaMemcpyAsync(st.checkpoint_buf, st.kv_ring_base, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    st.checkpoint_length = st.length;
    st.ckpt_ctx_tokens = {st.checkpoint_length};
    st.has_checkpoint = true;
}

void DFlash2::restore_checkpoint(Stream stream) { restore_checkpoint_slot(0, stream); }

void DFlash2::restore_checkpoint_slot(int slot, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    SEPPIA_CHECK(st.has_checkpoint, "dflash2::restore_checkpoint: no saved checkpoint");
    CUDA_CHECK(cudaMemcpyAsync(st.kv_ring_base, st.checkpoint_buf, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    st.length = st.checkpoint_length;
    st.proposal_max_tokens = max_tokens_;
}

void DFlash2::clone_checkpoint_slot(int src_slot, int dst_slot, Stream stream) {
    check_slot(src_slot);
    check_slot(dst_slot);
    last_stream_ = stream;
    const SlotState& src = slots_[static_cast<std::size_t>(src_slot)];
    SEPPIA_CHECK(src.has_checkpoint, "dflash2::clone_checkpoint_slot: no saved checkpoint");
    if (src_slot == dst_slot) {
        slots_[static_cast<std::size_t>(dst_slot)].proposal_max_tokens = max_tokens_;
        return;
    }
    SlotState& dst = slots_[static_cast<std::size_t>(dst_slot)];
    CUDA_CHECK(cudaMemcpyAsync(dst.checkpoint_buf, src.checkpoint_buf, kv_ring_bytes_,
                               cudaMemcpyDeviceToDevice, stream));
    dst.checkpoint_length = src.checkpoint_length;
    dst.ckpt_ctx_tokens = src.ckpt_ctx_tokens;
    dst.proposal_max_tokens = max_tokens_;
    dst.has_checkpoint = true;
}

std::vector<ConstDeviceSpan> DFlash2::checkpoint_read_spans() const {
    return checkpoint_read_spans_slot(0);
}

std::vector<ConstDeviceSpan> DFlash2::checkpoint_read_spans_slot(int slot) const {
    check_slot(slot);
    const SlotState& st = slots_[static_cast<std::size_t>(slot)];
    return {ConstDeviceSpan{st.checkpoint_buf, kv_ring_bytes_, 0, 1}};
}

std::vector<DeviceSpan> DFlash2::checkpoint_write_spans() {
    return checkpoint_write_spans_slot(0);
}

std::vector<DeviceSpan> DFlash2::checkpoint_write_spans_slot(int slot) {
    check_slot(slot);
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    return {DeviceSpan{st.checkpoint_buf, kv_ring_bytes_, 0, 1}};
}

std::span<const int32_t> DFlash2::context_tokens() const noexcept {
    return slots_[0].ckpt_ctx_tokens;
}

std::span<const int32_t> DFlash2::context_tokens_slot(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].ckpt_ctx_tokens;
}

void DFlash2::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    adopt_checkpoint_slot(0, ctx_tokens, stream);
}

void DFlash2::adopt_checkpoint_slot(int slot, std::span<const int32_t> ctx_tokens, Stream stream) {
    check_slot(slot);
    last_stream_ = stream;
    SlotState& st = slots_[static_cast<std::size_t>(slot)];
    st.checkpoint_length = ctx_tokens.empty() ? 0 : std::max(0, ctx_tokens[0]);
    st.ckpt_ctx_tokens.assign(ctx_tokens.begin(), ctx_tokens.end());
    st.proposal_max_tokens = max_tokens_;
    st.has_checkpoint = true;
}

std::unique_ptr<draft::Drafter> make_dflash2(const draft::Settings& settings,
                                             const gpu::Facts& facts, bool use_cuda_graphs,
                                             const std::filesystem::path& model_path,
                                             const draft::SharedWeights& shared_weights,
                                             int max_ctx_tokens, Stream stream) {
    return std::make_unique<DFlash2>(settings, facts, use_cuda_graphs, model_path, shared_weights,
                                     max_ctx_tokens, stream);
}

std::unique_ptr<draft::Drafter> make_hybrid_dflash2(const draft::Settings& settings,
                                                    const gpu::Facts& facts, bool use_cuda_graphs,
                                                    const std::filesystem::path& model_path,
                                                    const draft::SharedWeights& shared_weights,
                                                    int max_ctx_tokens, Stream stream) {
    return std::make_unique<HybridDFlash2>(settings, facts, use_cuda_graphs, model_path,
                                           shared_weights, max_ctx_tokens, stream);
}

}
