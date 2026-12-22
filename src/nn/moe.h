#pragma once

#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct MoE {
  weights::Expert experts{};
  const __nv_bfloat16* router_w = nullptr;
  const float* router_bias = nullptr;
  const gpu::Facts* facts = nullptr;
  const gpu::Paths* paths = nullptr;
  kernels::moe::Shape shape{};
  std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

  kernels::moe::WorkspaceBytes workspace_bytes(int max_m, int max_prefill_tokens) const noexcept;

  void route_decode(Ctx& c, Tensor<const __nv_bfloat16> x, int* idx, float* wts,
                    const kernels::dense::Workspace& router_ws = {}) const;

  void decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
              const float* conv_w, float* conv_state, float* out_f32,
              float* conv_hist_f32 = nullptr, const std::uint8_t* tree_mask = nullptr,
              const kernels::moe::Workspace& ws = {}) const;

  bool can_prefill_routed(int tokens) const noexcept;

  void prefill_routed(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                      Tensor<__nv_bfloat16> down_out, Tensor<float> wts_out,
                      const kernels::moe::Workspace& ws = {}, bool use_softmax = false) const;

  void prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
               Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws = {},
               bool use_softmax = false) const;

  Tensor<__nv_bfloat16> prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                                const kernels::moe::Workspace& ws = {},
                                bool use_softmax = false) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, x.cols);
    prefill(c, x, router_logits, out, ws, use_softmax);
    return out;
  }
};

static_assert(std::is_trivially_copyable_v<MoE>);
static_assert(!std::is_polymorphic_v<MoE>);

}
