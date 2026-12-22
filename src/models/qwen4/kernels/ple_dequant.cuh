#pragma once

#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {

template <weights::Storage k_fmt>
inline constexpr bool k_is_ple_uva_storage = supports_ple_uva_storage(k_fmt);

template <weights::Storage k_fmt>
__device__ __forceinline__ constexpr int ple_block_bytes() {
    static_assert(k_is_ple_uva_storage<k_fmt>);
    if constexpr (k_fmt == weights::Storage::f32) return 128;
    if constexpr (k_fmt == weights::Storage::f16) return 64;
    if constexpr (k_fmt == weights::Storage::bf16) return 64;
    if constexpr (k_fmt == weights::Storage::fp8_e4m3) return 32;
    if constexpr (k_fmt == weights::Storage::q8_0) return 34;
    if constexpr (k_fmt == weights::Storage::q5_0) return 22;
    if constexpr (k_fmt == weights::Storage::mxfp4) return 17;
    return 18;
}

template <weights::Storage k_fmt>
__device__ __forceinline__ __nv_bfloat16 ple_dequant_elem(const uint8_t* bp, int off,
                                                          float fp8_scale = 1.0f) {
    static_assert(k_is_ple_uva_storage<k_fmt>);
    if constexpr (k_fmt == weights::Storage::f32) {
        (void)fp8_scale;
        return __float2bfloat16_rn(__uint_as_float(kernels::load_u32_unaligned(bp + off * 4)));
    } else if constexpr (k_fmt == weights::Storage::f16) {
        (void)fp8_scale;
        return __float2bfloat16_rn(
            kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp + off * 2)));
    } else if constexpr (k_fmt == weights::Storage::bf16) {
        (void)fp8_scale;
        return __ushort_as_bfloat16(kernels::load_u16_unaligned(bp + off * 2));
    } else if constexpr (k_fmt == weights::Storage::fp8_e4m3) {
        const float2 v = kernels::fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(bp[off]));
        return __float2bfloat16_rn(v.x * fp8_scale);
    } else if constexpr (k_fmt == weights::Storage::mxfp4) {
        (void)fp8_scale;
        const float d = kernels::quant_e8m0_to_f32_half(bp[0]);
        const uint8_t qb = bp[1 + (off & 15)];
        const uint8_t nib =
            (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
        return __float2bfloat16_rn(static_cast<float>(kernels::mxfp4_value(nib)) * d);
    } else {
        (void)fp8_scale;
        const float d = kernels::quant_f16_to_f32(kernels::load_u16_unaligned(bp));
        if constexpr (k_fmt == weights::Storage::q8_0) {
            return __float2bfloat16_rn(static_cast<float>(static_cast<int8_t>(bp[2 + off])) * d);
        } else if constexpr (k_fmt == weights::Storage::q4_0) {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(static_cast<int>(nib) - 8) * d);
        } else if constexpr (k_fmt == weights::Storage::q5_0) {
            const uint32_t qh = kernels::load_u32_unaligned(bp + 2);
            const uint8_t qb = bp[6 + (off & 15)];
            const uint32_t nib =
                (off >= 16) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
            const uint32_t xh = ((qh >> off) & 1u) << 4;
            return __float2bfloat16_rn(static_cast<float>(static_cast<int>(nib | xh) - 16) * d);
        } else {
            const uint8_t qb = bp[2 + (off & 15)];
            const uint8_t nib =
                (off >= 16) ? static_cast<uint8_t>(qb >> 4) : static_cast<uint8_t>(qb & 0x0Fu);
            return __float2bfloat16_rn(static_cast<float>(kernels::iq4nl_value(nib)) * d);
        }
    }
}

template <class Dispatcher>
inline bool dispatch_ple_uva_storage(weights::Storage storage, Dispatcher&& fn) {
    switch (storage) {
        case weights::Storage::f32:
            fn.template operator()<weights::Storage::f32>();
            return true;
        case weights::Storage::f16:
            fn.template operator()<weights::Storage::f16>();
            return true;
        case weights::Storage::bf16:
            fn.template operator()<weights::Storage::bf16>();
            return true;
        case weights::Storage::fp8_e4m3:
            fn.template operator()<weights::Storage::fp8_e4m3>();
            return true;
        case weights::Storage::q4_0:
            fn.template operator()<weights::Storage::q4_0>();
            return true;
        case weights::Storage::q5_0:
            fn.template operator()<weights::Storage::q5_0>();
            return true;
        case weights::Storage::q8_0:
            fn.template operator()<weights::Storage::q8_0>();
            return true;
        case weights::Storage::iq4_nl:
            fn.template operator()<weights::Storage::iq4_nl>();
            return true;
        case weights::Storage::mxfp4:
            fn.template operator()<weights::Storage::mxfp4>();
            return true;
        default:
            return false;
    }
}

}  // namespace seppia::models::qwen4::kernels_q4
