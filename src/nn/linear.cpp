#include "nn/linear.h"

#include "core/host/check.h"
#include "core/host/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace seppia::nn {
namespace {

enum class NormKind : std::uint8_t { none, rms_bf16, rms_f32 };
enum class OutKind : std::uint8_t { write_y, add_h };

struct LinearCall {
  NormKind norm = NormKind::none;
  const RmsNorm<__nv_bfloat16>* rms_bf16 = nullptr;
  const RmsNorm<__nv_bfloat16, float>* rms_f32 = nullptr;
  Tensor<const __nv_bfloat16> x{};
  OutKind out = OutKind::write_y;
  Tensor<__nv_bfloat16> y{};
  Tensor<__nv_bfloat16> h{};
};

int effective_chunk(int rows, int chunk_rows) noexcept {
  return (chunk_rows > 0 && chunk_rows < rows) ? chunk_rows : rows;
}

bool can_w8a8_linear(const weights::Dense& w) noexcept {
  if (w.row_map != nullptr || w.rows < 256 || (w.cols % 32) != 0) return false;
  if (w.format == weights::DenseFormat::int8) {
    return w.cols >= 512 && w.zeros == nullptr && w.group_elems == 0 &&
           (w.data == nullptr ||
            (w.scales != nullptr && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u));
  }
  if (w.format == weights::DenseFormat::q8_0) {
    return w.cols >= 1024 && w.scales != nullptr &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
  }
  return false;
}

void run_linear(const Linear& lin, Ctx& c, const LinearCall& call) {
  const int rows = call.x.rows;
  const int in_cols = lin.in_features();
  const int out_cols = lin.out_features();
  if (call.x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
  if (call.out == OutKind::write_y && (call.y.rows != rows || call.y.cols != out_cols))
    throw std::invalid_argument("Linear::forward: output shape mismatch");
  if (call.out == OutKind::add_h && (call.h.rows != rows || call.h.cols != out_cols))
    throw std::invalid_argument("Linear::add_to: hidden shape mismatch");
  if (rows <= 0 || in_cols <= 0 || out_cols <= 0) return;

  const gpu::Facts& facts = detail::resolve_facts(lin.facts);
  const gpu::Paths& paths = detail::resolve_paths(lin.paths);

  const int step = effective_chunk(rows, lin.chunk_rows);
  const bool need_norm = call.norm != NormKind::none;
  const bool use_gemv = kernels::dense::supports_gemv(lin.w, step);
  const bool use_w8a8 = !use_gemv && facts.cc_major >= 8 && can_w8a8_linear(lin.w);
  const bool w_native_i8 = use_w8a8 && (lin.w.format == weights::DenseFormat::int8);
  const bool unpack_native_i8 = w_native_i8 && step >= 1024;
  const bool need_dequant =
      !use_gemv && !use_w8a8 &&
      (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
  const bool fuse_add_h = use_gemv && (call.out == OutKind::add_h) && !lin.has_bias();
  const bool need_y_f32 = use_gemv && !fuse_add_h;
  const bool need_y_tmp =
      call.out == OutKind::add_h && !fuse_add_h && (!use_gemv || lin.has_bias());

  auto outer = c.scope();
  auto w_dequant = need_dequant ? c.alloc<__nv_bfloat16>(out_cols, in_cols) : Tensor<__nv_bfloat16>{};
  auto w_i8_buf = (use_w8a8 && (!w_native_i8 || unpack_native_i8))
                      ? c.alloc<int8_t>(out_cols, in_cols)
                      : Tensor<int8_t>{};
  auto w_i8_scales = (use_w8a8 && !w_native_i8) ? c.alloc<float>(out_cols, 1) : Tensor<float>{};
  auto blas_ws = (!use_gemv && !use_w8a8) ? c.alloc_ws(lin.blas_workspace_bytes) : Workspace{};

  const void* w_bf16 = lin.w.data;
  const void* w_i8_ptr = (w_native_i8 && !unpack_native_i8) ? lin.w.data : w_i8_buf.data;
  const float* w_i8_scales_ptr =
      w_native_i8 ? static_cast<const float*>(lin.w.scales) : w_i8_scales.data;
  if (!c.is_measuring()) {
    if (need_dequant) {
      if (rows <= kernels::dense::k_max_batched_decode_m) {
        perf::state().note("dequant_fallback",
                           "nn::Linear fell back to BF16 dequant_rows for batched decode");
      }
      kernels::dense::dequant_rows(lin.w, w_dequant.data, c.stream);
      w_bf16 = w_dequant.data;
    } else if (use_w8a8 && !w_native_i8) {
      kernels::dense::dequant_int8_rows(lin.w, w_i8_buf.data, w_i8_scales.data, out_cols, c.stream);
    } else if (unpack_native_i8) {
      kernels::dense::unpack_int8_rows(lin.w, w_i8_buf.data, out_cols, c.stream);
    }
  }

  for (int r0 = 0; r0 < rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, rows - r0);
    auto norm_tmp = need_norm ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
    auto y_f32 = need_y_f32 ? c.alloc<float>(n, out_cols) : Tensor<float>{};
    auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
    auto x_i8 = use_w8a8 ? c.alloc<int8_t>(n, in_cols) : Tensor<int8_t>{};
    auto x_scales = use_w8a8 ? c.alloc<float>(n, 1) : Tensor<float>{};
    if (c.is_measuring()) continue;

    Tensor<const __nv_bfloat16> in = call.x.slice(r0, n);
    if (call.norm == NormKind::rms_bf16) {
      call.rms_bf16->forward(c, in, norm_tmp);
      in = norm_tmp;
    } else if (call.norm == NormKind::rms_f32) {
      call.rms_f32->forward(c, in, norm_tmp);
      in = norm_tmp;
    }

    if (use_gemv) {
      if (fuse_add_h) {
        kernels::dense::gemv_bf16(
            in.data, n, in_cols, lin.w, call.h.slice(r0, n).data, facts, paths, c.stream,
            kernels::dense::DenseEpilogue{kernels::dense::DenseEpilogueKind::add_residual, 0.0f});
        continue;
      }
      kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
      if (call.out == OutKind::write_y) {
        auto dst = call.y.slice(r0, n);
        kernels::norm::f32_to_bf16(y_f32.data, dst.data, y_f32.numel(), c.stream);
        if (lin.has_bias()) kernels::norm::add_bias(dst.data, lin.bias, n, out_cols, c.stream);
      } else {
        kernels::norm::f32_to_bf16(y_f32.data, y_tmp.data, y_f32.numel(), c.stream);
        kernels::norm::add_bias(y_tmp.data, lin.bias, n, out_cols, c.stream);
        add_inplace(c, call.h.slice(r0, n), y_tmp);
      }
      continue;
    }

    Tensor<__nv_bfloat16> dst = (call.out == OutKind::write_y) ? call.y.slice(r0, n) : y_tmp;
    if (use_w8a8) {
      SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(in.data) & 15u) == 0u,
                   "Linear: W8A8 input must be 16-byte aligned");
      kernels::dense::quantize_act_int8(in.data, 1, n, n, in_cols, x_i8.data, x_scales.data,
                                        c.stream);
      kernels::dense::w8a8_gemm(
          kernels::dense::W8A8Gemm{
              .x_i8 = x_i8.data,
              .ldx = in_cols,
              .w_i8 = w_i8_ptr,
              .ldw = in_cols,
              .x_scales = x_scales.data,
              .w_scales = w_i8_scales_ptr,
              .y_bf16 = dst.data,
              .ldy = out_cols,
              .m = n,
              .n = out_cols,
              .k = in_cols,
              .w_sign_mag = w_native_i8 && !unpack_native_i8,
          },
          facts, c.stream);
    } else {
      kernels::blas::bf16_gemm(in.data, in_cols, w_bf16, in_cols, dst.data, out_cols, false, n,
                               out_cols, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                               paths.prefill_gemm, facts.sms);
    }
    if (lin.has_bias()) kernels::norm::add_bias(dst.data, lin.bias, n, out_cols, c.stream);
    if (call.out == OutKind::add_h) add_inplace(c, call.h.slice(r0, n), y_tmp);
  }
}

}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c, {.x = x, .out = OutKind::write_y, .y = y});
}

void Linear::forward_with_epilogue(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                                   kernels::dense::DenseEpilogue epi) const {
  SEPPIA_CHECK(epi.kind == kernels::dense::DenseEpilogueKind::none ||
                   epi.kind == kernels::dense::DenseEpilogueKind::add_residual,
               "Linear::forward_with_epilogue: unsupported epilogue");
  if (epi.kind == kernels::dense::DenseEpilogueKind::add_residual) {
    run_linear(*this, c, {.x = x, .out = OutKind::add_h, .h = y});
    return;
  }
  run_linear(*this, c, {.x = x, .out = OutKind::write_y, .y = y});
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                     Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c, {.x = x, .out = OutKind::add_h, .h = h});
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                    Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = x, .out = OutKind::add_h, .h = h});
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                    Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = x, .out = OutKind::add_h, .h = h});
}

}
