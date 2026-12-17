#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "down_120a.cu must be compiled with sm_120a"
#endif

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

template <int kH, int kI, int kExperts>
void launch_down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out_f32, float* conv_hist_f32, const Workspace& ws, bool use_split,
                      bool evict_first, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const bool is_nvfp4 = expert.w2_format == weights::ExpertFormat::nvfp4;
    dispatch_bool(is_nvfp4, [&](auto nvfp4_c) {
        const float* wf = std::decay_t<decltype(nvfp4_c)>::value ? expert.w2_factor : nullptr;
        dispatch_evict(evict_first, [&](auto evict_c) {
            if (!use_split) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused_fast_kernel<kH, kI, kExperts,
                                               std::decay_t<decltype(nvfp4_c)>::value ? 0 : 1,
                                               std::decay_t<decltype(evict_c)>::value>,
                    dim3(D::k_down_tiles), dim3(D::k_down_warps * 32), 0, stream, enable_pdl,
                    act_bf16, idx, wts, w, sc, wf, m, conv_w, conv_state, out_f32, conv_hist_f32));
                return;
            }
            const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
            dispatch_bool(gy < m * k_topk, [&](auto loop_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_split_fast_kernel<kH, kI, kExperts,
                                               std::decay_t<decltype(nvfp4_c)>::value ? 0 : 1,
                                               std::decay_t<decltype(loop_c)>::value,
                                               std::decay_t<decltype(evict_c)>::value>,
                    dim3(D::k_down_tiles, gy), dim3(D::k_split_warps * 32), 0, stream, false,
                    act_bf16, idx, wts, w, sc, wf, m, conv_w, conv_state, out_f32, conv_hist_f32,
                    static_cast<uint16_t*>(ws.scratch), ws.counters));
            });
        });
    });
}

}  // namespace

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const Workspace& ws, bool use_split,
               bool evict_first, bool enable_pdl, const Shape& shape, Stream stream) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            launch_down_120a<2304, 1152, 128>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                              out_f32, conv_hist_f32, ws, use_split, evict_first,
                                              enable_pdl, stream);
            return;
        case TileSpec::h2048_i512_e256:
            launch_down_120a<2048, 512, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                             out_f32, conv_hist_f32, ws, use_split, evict_first,
                                             enable_pdl, stream);
            return;
        case TileSpec::h2048_i256_e256:
        case TileSpec::h2048_i128_e256:
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::down_120a: unsupported MoE shape");
            return;
    }
}

}  // namespace seppia::kernels::moe::detail
