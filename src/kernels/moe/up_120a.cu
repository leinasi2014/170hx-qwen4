#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL)
#error "up_120a.cu must be compiled with sm_120a"
#endif

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

template <int kH, int kI, int kExperts, bool k_softcap>
void launch_up_120a(const uint16_t* x_bf16, int m, const int32_t* idx,
                    const weights::Expert& expert, uint16_t* out_bf16, dim3 grid, bool split,
                    bool loop, bool evict_first, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const bool is_nvfp4 = expert.w13_format == weights::ExpertFormat::nvfp4;
    dispatch_bool(is_nvfp4, [&](auto nvfp4_c) {
        const float* wf = std::decay_t<decltype(nvfp4_c)>::value ? expert.w13_factor : nullptr;
        dispatch_bool(split, [&](auto split_c) {
            dispatch_bool(loop, [&](auto loop_c) {
                dispatch_evict(evict_first, [&](auto evict_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_fast_kernel<kH, kI, kExperts,
                                           std::decay_t<decltype(nvfp4_c)>::value ? 0 : 1,
                                           std::decay_t<decltype(split_c)>::value,
                                           std::decay_t<decltype(loop_c)>::value, k_softcap,
                                           std::decay_t<decltype(evict_c)>::value>,
                        grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x_bf16, idx, w, ws,
                        wf, m, out_bf16));
                });
            });
        });
    });
}

}  // namespace

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
             uint16_t* out_bf16, dim3 grid, bool split, bool loop, bool evict_first,
             bool enable_pdl, const Shape& shape, Stream stream) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            if (shape.softcap_act) {
                launch_up_120a<2304, 1152, 128, true>(x_bf16, m, idx, expert, out_bf16, grid, split,
                                                      loop, evict_first, enable_pdl, stream);
            } else {
                launch_up_120a<2304, 1152, 128, false>(x_bf16, m, idx, expert, out_bf16, grid,
                                                       split, loop, evict_first, enable_pdl,
                                                       stream);
            }
            return;
        case TileSpec::h2048_i512_e256:
            if (shape.softcap_act) {
                launch_up_120a<2048, 512, 256, true>(x_bf16, m, idx, expert, out_bf16, grid, split,
                                                     loop, evict_first, enable_pdl, stream);
            } else {
                launch_up_120a<2048, 512, 256, false>(x_bf16, m, idx, expert, out_bf16, grid, split,
                                                      loop, evict_first, enable_pdl, stream);
            }
            return;
        case TileSpec::h2048_i256_e256:
        case TileSpec::h2048_i128_e256:
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::up_120a: unsupported MoE shape");
            return;
    }
}

}  // namespace seppia::kernels::moe::detail
