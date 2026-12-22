#pragma once

#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"
#include "models/qwen4/arch.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace hc_prefill_detail {

constexpr int k_hc_hidden = k_hidden;
constexpr int k_hc_streams = k_hc_count;
constexpr int k_hc_width = k_hc_hidden * k_hc_streams;
constexpr int k_hc_down_rows = k_hc_lowrank;

constexpr int k_um_bm = 128;
constexpr int k_um_bd = 32;
constexpr int k_um_bn = k_hc_streams * k_um_bd;
constexpr int k_um_bk_u16 = 32;
constexpr int k_um_st = 3;
constexpr int k_um_smem_bytes = k_um_st * (k_um_bm + k_um_bn) * k_um_bk_u16 * 2;
constexpr int k_um_kt_q = (k_hc_down_rows / 2) / k_um_bk_u16;
constexpr int k_um_kt_bf16 = k_hc_down_rows / k_um_bk_u16;

static_assert(k_hc_hidden == 2048 && k_hc_streams == 4 && k_hc_down_rows == 256);
static_assert(k_hc_hidden % k_um_bd == 0);
static_assert((k_hc_down_rows / 2) % k_um_bk_u16 == 0 && k_um_kt_q >= k_um_st - 1);
static_assert(k_hc_down_rows % k_um_bk_u16 == 0 && k_um_kt_bf16 >= k_um_st - 1);

enum class HcUpMode : uint8_t {
    fp8 = 0,
    int8_sm = 1,
    int8_plain = 2,
};

enum class HcReadWrite : uint8_t {
    read_only = 0,
    write_block = 1,
    write_moe_combine = 2,
};

enum class HcReadInj : uint8_t {
    none = 0,
    bf16 = 1,
    fp8 = 2,
    int8_sm = 3,
    q8_0_split = 4,
};

inline bool aligned_2(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 1u) == 0u;
}

inline bool aligned_8(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

inline bool aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

template <int Tag, class Fn>
void set_dynamic_smem_once(Fn fn, int smem_bytes) {
    static cuda::DeviceCache<cudaError_t> attr;
    CUDA_CHECK(attr.get([fn, smem_bytes] {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        const cudaError_t err =
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&mode);
        return err;
    }));
}

__device__ __forceinline__ float hc_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hc_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int8_t hc_f32_to_i8_byte(float x, float inv_s) {
    return static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv_s))));
}

__device__ __forceinline__ uint32_t hc_f32x4_to_i8x4(float a, float b, float c, float d,
                                                     float inv_s) {
    const uint32_t b0 = static_cast<uint8_t>(hc_f32_to_i8_byte(a, inv_s));
    const uint32_t b1 = static_cast<uint8_t>(hc_f32_to_i8_byte(b, inv_s));
    const uint32_t b2 = static_cast<uint8_t>(hc_f32_to_i8_byte(c, inv_s));
    const uint32_t b3 = static_cast<uint8_t>(hc_f32_to_i8_byte(d, inv_s));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Unswizzles [m0|s2, m3|s0, m1|s3, m2|s1] sign-magnitude words to two's-complement int8x4; nz prevents -0 byte carry.
__device__ __forceinline__ uint32_t hc_i8_sm_word_to_i8x4(uint32_t word) {
    const uint32_t mags = __byte_perm(word, 0u, 0x1320u) & 0x7F7F7F7Fu;
    const uint32_t nz = (mags + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t signs = __byte_perm(word, 0u, 0x2031u) & nz;
    const uint32_t sbit = signs >> 7;
    const uint32_t mask = signs | (signs - sbit);
    return (mags ^ mask) + sbit;
}

__device__ __forceinline__ void hc_decode_e4m3x8(uint2 q, float (&w)[8]) {
    seppia::kernels::fp8x::unpack_e4m3x4(q.x, w + 0);
    seppia::kernels::fp8x::unpack_e4m3x4(q.y, w + 4);
}

__device__ __forceinline__ void hc_decode_i8_sm_x8(uint2 q, float (&w)[8]) {
    const uint32_t lo0 = seppia::kernels::i8_sm_lo_to_bf16x2(q.x);
    const uint32_t hi0 = seppia::kernels::i8_sm_hi_to_bf16x2(q.x);
    const uint32_t lo1 = seppia::kernels::i8_sm_lo_to_bf16x2(q.y);
    const uint32_t hi1 = seppia::kernels::i8_sm_hi_to_bf16x2(q.y);
    w[0] = seppia::kernels::bf16_lo_to_f32(lo0);
    w[1] = seppia::kernels::bf16_hi_to_f32(lo0);
    w[2] = seppia::kernels::bf16_lo_to_f32(hi0);
    w[3] = seppia::kernels::bf16_hi_to_f32(hi0);
    w[4] = seppia::kernels::bf16_lo_to_f32(lo1);
    w[5] = seppia::kernels::bf16_hi_to_f32(lo1);
    w[6] = seppia::kernels::bf16_lo_to_f32(hi1);
    w[7] = seppia::kernels::bf16_hi_to_f32(hi1);
}

__device__ __forceinline__ void hc_decode_i8_plain_x8(uint2 q, float (&w)[8]) {
    w[0] = static_cast<float>(static_cast<int8_t>(q.x & 0xFFu));
    w[1] = static_cast<float>(static_cast<int8_t>((q.x >> 8) & 0xFFu));
    w[2] = static_cast<float>(static_cast<int8_t>((q.x >> 16) & 0xFFu));
    w[3] = static_cast<float>(static_cast<int8_t>((q.x >> 24) & 0xFFu));
    w[4] = static_cast<float>(static_cast<int8_t>(q.y & 0xFFu));
    w[5] = static_cast<float>(static_cast<int8_t>((q.y >> 8) & 0xFFu));
    w[6] = static_cast<float>(static_cast<int8_t>((q.y >> 16) & 0xFFu));
    w[7] = static_cast<float>(static_cast<int8_t>((q.y >> 24) & 0xFFu));
}

// Swizzles 4 16B chunks per 64B tile row by ((row >> 1) & 3) for conflict-free ldmatrix.x4.
__device__ __forceinline__ int um_at(int row, int chunk) {
    return row * k_um_bk_u16 + ((chunk ^ ((row >> 1) & 3)) << 3);
}

// Maps MMA column order so each lane's two 8-col tiles (db=0,1) hold 4 contiguous output columns d..d+3.
__device__ __forceinline__ int um_col(int g) {
    const int s = g & 15;
    const int db = s >> 3;
    const int c = s & 7;
    return (g & 16) + 4 * (c >> 1) + 2 * db + (c & 1);
}

[[maybe_unused]] __device__ __forceinline__ void hc_mma_m16n8k32_e4m3(float (&d)[4],
                                                                      const uint32_t (&a)[4],
                                                                      uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(SEPPIA_HAS_SM120A)
    constexpr uint32_t k_unit_ue8m0 = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(k_unit_ue8m0),
          "r"(k_unit_ue8m0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    __trap();
#endif
}

template <bool IsFp8, bool MergedInject>
__global__ void __launch_bounds__(256)
hc_silu_div_quant_kernel(const __nv_bfloat16* __restrict__ raw_lo, int src_stride,
                         uint8_t* __restrict__ lq_out, float* __restrict__ ls_out,
                         float* __restrict__ inject_out, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= tokens) return;

    const std::size_t src_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(src_stride);
    constexpr int k_per = k_hc_down_rows / 32;
    float v[k_per];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < k_per; ++i) {
        const float x = __bfloat162float(raw_lo[src_row + i * 32 + lane]) * 0.25f;
        const float y = hc_silu_f32(x);
        v[i] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = seppia::kernels::warp_reduce_max(amax);

    const std::size_t dst_row = static_cast<std::size_t>(t) * k_hc_down_rows;
    if constexpr (IsFp8) {
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
#pragma unroll
        for (int i = 0; i < k_per; ++i) {
            lq_out[dst_row + i * 32 + lane] = seppia::kernels::fp8x::f32_to_e4m3(v[i] * inv);
        }
        if (lane == 0) ls_out[t] = scale;
    } else {
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
#pragma unroll
        for (int i = 0; i < k_per; ++i) {
            lq_out[dst_row + i * 32 + lane] = static_cast<uint8_t>(hc_f32_to_i8_byte(v[i], inv));
        }
        if (lane == 0) ls_out[t] = scale;
    }

    if constexpr (MergedInject) {
        if (inject_out != nullptr && lane < k_hc_streams) {
            const float r = __bfloat162float(raw_lo[src_row + k_hc_down_rows + lane]) * 0.25f;
            inject_out[static_cast<std::size_t>(t) * k_hc_streams + lane] =
                2.0f * hc_sigmoid_f32(r);
        }
    }
}

template <HcUpMode Mode>
__global__ void __launch_bounds__(256, 2)
hc_up_pre_mix_q_kernel(const uint8_t* __restrict__ lq, const float* __restrict__ ls,
                       const uint8_t* __restrict__ wq, const float* __restrict__ ws,
                       const __nv_bfloat16* __restrict__ hc_state, const float* __restrict__ rs,
                       const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ mixed,
                       int tokens, uint16_t* __restrict__ taps, int num_taps, int tap_slot) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    if constexpr (Mode == HcUpMode::fp8) {
        (void)lq;
        (void)ls;
        (void)wq;
        (void)ws;
        (void)hc_state;
        (void)rs;
        (void)norm_w;
        (void)mixed;
        (void)tokens;
        (void)taps;
        (void)num_taps;
        (void)tap_slot;
        __trap();
    } else
#endif
    {
        extern __shared__ uint4 um_smem_raw[];
        auto* um_smem = reinterpret_cast<uint16_t*>(um_smem_raw);
        constexpr int k_rw = k_hc_down_rows / 2;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int wm = warp & 3;
        const int wn = warp >> 2;
        const int t0 = static_cast<int>(blockIdx.y) * k_um_bm;
        const int d0 = static_cast<int>(blockIdx.x) * k_um_bd;
        const auto* a16 = reinterpret_cast<const uint16_t*>(lq);
        const auto* w16 = reinterpret_cast<const uint16_t*>(wq);
        uint16_t* as = um_smem;
        uint16_t* bs = um_smem + k_um_st * k_um_bm * k_um_bk_u16;

        auto load_stage = [&](int st, int kt) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int id = tid + i * 256;
                const int row = id >> 2;
                const int ch = id & 3;
                const bool ok = (t0 + row) < tokens;
                const std::size_t row_off =
                    ok ? (static_cast<std::size_t>(t0 + row) * k_rw) : std::size_t{0};
                seppia::kernels::cp_async16(
                    as + st * k_um_bm * k_um_bk_u16 + um_at(row, ch),
                    a16 + row_off + kt * k_um_bk_u16 + ch * 8, ok ? 16 : 0);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int id = tid + i * 256;
                const int row = id >> 2;
                const int ch = id & 3;
                const std::size_t wr = static_cast<std::size_t>(row / k_um_bd) * k_hc_hidden +
                                       static_cast<std::size_t>(d0 + um_col(row % k_um_bd));
                seppia::kernels::cp_async16(
                    bs + st * k_um_bn * k_um_bk_u16 + um_at(row, ch),
                    w16 + wr * k_rw + kt * k_um_bk_u16 + ch * 8, 16);
            }
            seppia::kernels::cp_async_commit();
        };

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int t = t0 + (id >> 2);
            if (t < tokens) {
                const auto* rp = hc_state + static_cast<std::size_t>(t) * k_hc_width +
                                 static_cast<std::size_t>(id & 3) * k_hc_hidden + d0;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(rp));
            }
        }

        using Acc = std::conditional_t<Mode == HcUpMode::fp8, float, int32_t>;
        Acc acc[2][k_hc_streams][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int c = 0; c < k_hc_streams; ++c) {
#pragma unroll
                for (int db = 0; db < 2; ++db) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = Acc{0};
                }
            }
        }

#pragma unroll
        for (int s = 0; s < k_um_st - 1; ++s) load_stage(s, s);

#pragma unroll 1
        for (int kt = 0; kt < k_um_kt_q; ++kt) {
            seppia::kernels::cp_async_wait<k_um_st - 2>();
            __syncthreads();
            if (kt + k_um_st - 1 < k_um_kt_q) {
                load_stage((kt + k_um_st - 1) % k_um_st, kt + k_um_st - 1);
            } else {
                seppia::kernels::cp_async_commit();
            }
            const uint16_t* a_s = as + (kt % k_um_st) * k_um_bm * k_um_bk_u16;
            const uint16_t* b_s = bs + (kt % k_um_st) * k_um_bn * k_um_bk_u16;
#pragma unroll
            for (int kk = 0; kk < k_um_bk_u16 / 16; ++kk) {
                uint32_t a[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    seppia::kernels::ldmatrix_x4(
                        a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
                }
#pragma unroll
                for (int c = 0; c < k_hc_streams; ++c) {
                    uint32_t b[4];
                    seppia::kernels::ldmatrix_x4(
                        b, b_s + um_at(c * k_um_bd + wn * 16 + (lane & 7) + ((lane >> 4) << 3),
                                       kk * 2 + ((lane >> 3) & 1)));
                    if constexpr (Mode == HcUpMode::int8_sm) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi) b[bi] = hc_i8_sm_word_to_i8x4(b[bi]);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                        for (int db = 0; db < 2; ++db) {
                            if constexpr (Mode == HcUpMode::fp8) {
                                hc_mma_m16n8k32_e4m3(acc[mt][c][db], a[mt], b[db * 2],
                                                     b[db * 2 + 1]);
                            } else {
                                seppia::kernels::mma_m16n8k32_s8(acc[mt][c][db], a[mt], b[db * 2],
                                                                 b[db * 2 + 1]);
                            }
                        }
                    }
                }
            }
        }

        const int g = lane >> 2;
        const int q = lane & 3;
        const int d = d0 + wn * 16 + 4 * q;
        const auto* r_u16 = reinterpret_cast<const uint16_t*>(hc_state);
        auto* m_u16 = reinterpret_cast<uint16_t*>(mixed);

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
                if (t >= tokens) continue;
                const float sa = ls[t];
                const float4 r4 = *reinterpret_cast<const float4*>(
                    rs + static_cast<std::size_t>(t) * k_hc_streams);
                const float rsc[k_hc_streams] = {r4.x, r4.y, r4.z, r4.w};
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int c = 0; c < k_hc_streams; ++c) {
                    const std::size_t col_off = static_cast<std::size_t>(c) * k_hc_hidden + d;
                    const uint2 ru = *reinterpret_cast<const uint2*>(
                        r_u16 + static_cast<std::size_t>(t) * k_hc_width + col_off);
                    const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w + col_off));
                    const float4 sw = __ldg(reinterpret_cast<const float4*>(ws + col_off));
                    const float rv4[4] = {
                        seppia::kernels::bf16_lo_to_f32(ru.x),
                        seppia::kernels::bf16_hi_to_f32(ru.x),
                        seppia::kernels::bf16_lo_to_f32(ru.y),
                        seppia::kernels::bf16_hi_to_f32(ru.y),
                    };
                    const float wv4[4] = {wv.x, wv.y, wv.z, wv.w};
                    const float sw4[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gj =
                            static_cast<float>(acc[mt][c][j >> 1][rh * 2 + (j & 1)]) * sa * sw4[j];
                        const float xj = rv4[j] * rsc[c] * wv4[j];
                        s4[j] = fmaf(xj, hc_sigmoid_f32(gj), s4[j]);
                    }
                }
                const uint2 packed = make_uint2(
                    seppia::kernels::pack_bf16x2(s4[0] * 0.25f, s4[1] * 0.25f),
                    seppia::kernels::pack_bf16x2(s4[2] * 0.25f, s4[3] * 0.25f));
                const std::size_t out_off = static_cast<std::size_t>(t) * k_hc_hidden + d;
                *reinterpret_cast<uint2*>(m_u16 + out_off) = packed;
                if (taps != nullptr) {
                    const std::size_t tap_off =
                        (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
                         static_cast<std::size_t>(tap_slot)) *
                            k_hc_hidden +
                        static_cast<std::size_t>(d);
                    *reinterpret_cast<uint2*>(taps + tap_off) = packed;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
hc_up_pre_mix_bf16_kernel(const __nv_bfloat16* __restrict__ lo,
                          const __nv_bfloat16* __restrict__ w_up,
                          const __nv_bfloat16* __restrict__ hc_state, const float* __restrict__ rs,
                          const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ mixed,
                          int tokens, uint16_t* __restrict__ taps, int num_taps, int tap_slot) {
    extern __shared__ uint4 um_smem_raw[];
    auto* um_smem = reinterpret_cast<uint16_t*>(um_smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 3;
    const int wn = warp >> 2;
    const int t0 = static_cast<int>(blockIdx.y) * k_um_bm;
    const int d0 = static_cast<int>(blockIdx.x) * k_um_bd;
    const auto* a16 = reinterpret_cast<const uint16_t*>(lo);
    const auto* w16 = reinterpret_cast<const uint16_t*>(w_up);
    uint16_t* as = um_smem;
    uint16_t* bs = um_smem + k_um_st * k_um_bm * k_um_bk_u16;

    auto load_stage = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const bool ok = (t0 + row) < tokens;
            const std::size_t row_off =
                ok ? (static_cast<std::size_t>(t0 + row) * k_hc_down_rows) : std::size_t{0};
            seppia::kernels::cp_async16(
                as + st * k_um_bm * k_um_bk_u16 + um_at(row, ch),
                a16 + row_off + kt * k_um_bk_u16 + ch * 8, ok ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const std::size_t wr = static_cast<std::size_t>(row / k_um_bd) * k_hc_hidden +
                                   static_cast<std::size_t>(d0 + um_col(row % k_um_bd));
            seppia::kernels::cp_async16(
                bs + st * k_um_bn * k_um_bk_u16 + um_at(row, ch),
                w16 + wr * k_hc_down_rows + kt * k_um_bk_u16 + ch * 8, 16);
        }
        seppia::kernels::cp_async_commit();
    };

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int t = t0 + (id >> 2);
        if (t < tokens) {
            const auto* rp = hc_state + static_cast<std::size_t>(t) * k_hc_width +
                             static_cast<std::size_t>(id & 3) * k_hc_hidden + d0;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(rp));
        }
    }

    float acc[2][k_hc_streams][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int c = 0; c < k_hc_streams; ++c) {
#pragma unroll
            for (int db = 0; db < 2; ++db) {
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int s = 0; s < k_um_st - 1; ++s) load_stage(s, s);

#pragma unroll 1
    for (int kt = 0; kt < k_um_kt_bf16; ++kt) {
        seppia::kernels::cp_async_wait<k_um_st - 2>();
        __syncthreads();
        if (kt + k_um_st - 1 < k_um_kt_bf16) {
            load_stage((kt + k_um_st - 1) % k_um_st, kt + k_um_st - 1);
        } else {
            seppia::kernels::cp_async_commit();
        }
        const uint16_t* a_s = as + (kt % k_um_st) * k_um_bm * k_um_bk_u16;
        const uint16_t* b_s = bs + (kt % k_um_st) * k_um_bn * k_um_bk_u16;
#pragma unroll
        for (int kk = 0; kk < k_um_bk_u16 / 16; ++kk) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                seppia::kernels::ldmatrix_x4(
                    a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int c = 0; c < k_hc_streams; ++c) {
                uint32_t b[4];
                seppia::kernels::ldmatrix_x4(
                    b, b_s + um_at(c * k_um_bd + wn * 16 + (lane & 7) + ((lane >> 4) << 3),
                                   kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int db = 0; db < 2; ++db) {
                        seppia::kernels::mma_m16n8k16_bf16(acc[mt][c][db], a[mt], b[db * 2],
                                                           b[db * 2 + 1]);
                    }
                }
            }
        }
    }

    const int g = lane >> 2;
    const int q = lane & 3;
    const int d = d0 + wn * 16 + 4 * q;
    const auto* r_u16 = reinterpret_cast<const uint16_t*>(hc_state);
    auto* m_u16 = reinterpret_cast<uint16_t*>(mixed);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= tokens) continue;
            const float4 r4 = *reinterpret_cast<const float4*>(
                rs + static_cast<std::size_t>(t) * k_hc_streams);
            const float rsc[k_hc_streams] = {r4.x, r4.y, r4.z, r4.w};
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < k_hc_streams; ++c) {
                const std::size_t col_off = static_cast<std::size_t>(c) * k_hc_hidden + d;
                const uint2 ru = *reinterpret_cast<const uint2*>(
                    r_u16 + static_cast<std::size_t>(t) * k_hc_width + col_off);
                const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w + col_off));
                const float rv4[4] = {
                    seppia::kernels::bf16_lo_to_f32(ru.x), seppia::kernels::bf16_hi_to_f32(ru.x),
                    seppia::kernels::bf16_lo_to_f32(ru.y), seppia::kernels::bf16_hi_to_f32(ru.y),
                };
                const float wv4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gj = acc[mt][c][j >> 1][rh * 2 + (j & 1)];
                    const float xj = rv4[j] * rsc[c] * wv4[j];
                    s4[j] = fmaf(xj, hc_sigmoid_f32(gj), s4[j]);
                }
            }
            const uint2 packed = make_uint2(
                seppia::kernels::pack_bf16x2(s4[0] * 0.25f, s4[1] * 0.25f),
                seppia::kernels::pack_bf16x2(s4[2] * 0.25f, s4[3] * 0.25f));
            const std::size_t out_off = static_cast<std::size_t>(t) * k_hc_hidden + d;
            *reinterpret_cast<uint2*>(m_u16 + out_off) = packed;
            if (taps != nullptr) {
                const std::size_t tap_off =
                    (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
                     static_cast<std::size_t>(tap_slot)) *
                        k_hc_hidden +
                    static_cast<std::size_t>(d);
                *reinterpret_cast<uint2*>(taps + tap_off) = packed;
            }
        }
    }
}

__device__ __forceinline__ uint32_t update_hc_pair(float& v0, float& v1, float b0, float b1,
                                                   float inj, float c0, float c1, bool has_cvec) {
    float a0 = fmaf(inj, b0, v0);
    float a1 = fmaf(inj, b1, v1);
    if (has_cvec) {
        a0 += c0;
        a1 += c1;
    }
    const uint16_t h0 = seppia::kernels::f32_to_bf16_bits(a0);
    const uint16_t h1 = seppia::kernels::f32_to_bf16_bits(a1);
    v0 = seppia::kernels::bf16_bits_to_f32(h0);
    v1 = seppia::kernels::bf16_bits_to_f32(h1);
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

// Staged register lifetimes (combine -> state update -> norm -> quant/inject) keep 1024-thread CTA <= 64 regs (0 spills on sm_80).
template <HcReadWrite WriteMode, HcPrefillQuant QuantMode, bool HasInj>
__global__ void __launch_bounds__(1024, 1)
hc_read_prefill_kernel(uint16_t* __restrict__ hc_state,
                       const uint16_t* __restrict__ hc_state_ro,
                       const uint16_t* __restrict__ block_bf16,
                       const uint16_t* __restrict__ moe_down, const float* __restrict__ moe_wts,
                       int moe_top_k, const uint16_t* __restrict__ shared_out,
                       const __nv_bfloat16* __restrict__ shared_gate_logit,
                       const float* __restrict__ inject_in, const float* __restrict__ cvec_dir,
                       const float* __restrict__ next_norm_w, const void* __restrict__ next_inj_w,
                       const void* __restrict__ next_inj_scales, HcReadInj inj_kind, float eps,
                       float* __restrict__ rs_out, uint16_t* __restrict__ xn_bf16_out,
                       uint8_t* __restrict__ xq_out, float* __restrict__ xs_out,
                       float* __restrict__ next_inject_out) {
    constexpr bool k_write = (WriteMode != HcReadWrite::read_only);
    constexpr bool k_comb = (WriteMode == HcReadWrite::write_moe_combine);

    __shared__ float sh_ss[32];
    __shared__ float sh_m[QuantMode != HcPrefillQuant::none ? 32 : 1];
    __shared__ float sh_d[HasInj ? k_hc_streams : 1][HasInj ? 32 : 1];
    __shared__ __align__(16) float sh_bo[k_comb ? k_hc_hidden : 1];

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    if constexpr (k_comb) {
        const int d2 = tid;
        float s0 = 0.0f;
        float s1 = 0.0f;
        bool any = false;
        if (moe_top_k == 8) {
            const auto* w4 =
                reinterpret_cast<const float4*>(moe_wts + static_cast<std::size_t>(t) * 8);
            const std::size_t base_k = static_cast<std::size_t>(t) * 8;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float4 wv = __ldg(w4 + half);
                const float ws[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t raw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = half * 4 + j;
                    raw[j] = reinterpret_cast<const uint32_t*>(
                        moe_down + (base_k + static_cast<std::size_t>(k)) * k_hc_hidden)[d2];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float wk = ws[j];
                    if (wk != 0.0f) {
                        const float p0 = __fmul_rn(seppia::kernels::bf16_lo_to_f32(raw[j]), wk);
                        const float p1 = __fmul_rn(seppia::kernels::bf16_hi_to_f32(raw[j]), wk);
                        s0 = !any ? p0 : __fadd_rn(s0, p0);
                        s1 = !any ? p1 : __fadd_rn(s1, p1);
                        any = true;
                    }
                }
            }
        } else {
            const float* tw = moe_wts + static_cast<std::size_t>(t) * moe_top_k;
            const std::size_t base_k = static_cast<std::size_t>(t) * moe_top_k;
            for (int k = 0; k < moe_top_k; ++k) {
                const float wk = __ldg(tw + k);
                if (wk != 0.0f) {
                    const uint32_t raw = reinterpret_cast<const uint32_t*>(
                        moe_down + (base_k + static_cast<std::size_t>(k)) * k_hc_hidden)[d2];
                    const float p0 = __fmul_rn(seppia::kernels::bf16_lo_to_f32(raw), wk);
                    const float p1 = __fmul_rn(seppia::kernels::bf16_hi_to_f32(raw), wk);
                    s0 = !any ? p0 : __fadd_rn(s0, p0);
                    s1 = !any ? p1 : __fadd_rn(s1, p1);
                    any = true;
                }
            }
        }
        s0 = seppia::kernels::round_bf16(s0);
        s1 = seppia::kernels::round_bf16(s1);
        if (shared_out != nullptr) {
            const float gsh =
                hc_sigmoid_f32(__bfloat162float(__ldg(shared_gate_logit + t)));
            const uint32_t shw = reinterpret_cast<const uint32_t*>(
                shared_out + static_cast<std::size_t>(t) * k_hc_hidden)[d2];
            s0 = seppia::kernels::round_bf16(fmaf(gsh, seppia::kernels::bf16_lo_to_f32(shw), s0));
            s1 = seppia::kernels::round_bf16(fmaf(gsh, seppia::kernels::bf16_hi_to_f32(shw), s1));
        }
        *reinterpret_cast<float2*>(sh_bo + d2 * 2) = make_float2(s0, s1);
        __syncthreads();
    }

    const int c = tid >> 8;
    const int gt = tid & 255;
    const int lane = tid & 31;
    const int wg = tid >> 5;
    const std::size_t row = static_cast<std::size_t>(t) * k_hc_streams + c;
    uint16_t* const r_dst = k_write ? (hc_state + row * k_hc_hidden) : nullptr;
    const uint16_t* const r_src =
        (k_write ? static_cast<const uint16_t*>(hc_state) : hc_state_ro) + row * k_hc_hidden;

    float v[8];
    seppia::kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>(r_src + gt * 8), v);

    if constexpr (k_write) {
        const float inj = __ldg(inject_in + row);
        const bool has_cv = (cvec_dir != nullptr);
        uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
        if constexpr (k_comb) {
            const float4 b0 = *reinterpret_cast<const float4*>(sh_bo + gt * 8);
            const float4 c0 = has_cv ? __ldg(reinterpret_cast<const float4*>(cvec_dir + gt * 8))
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            o0 = update_hc_pair(v[0], v[1], b0.x, b0.y, inj, c0.x, c0.y, has_cv);
            o1 = update_hc_pair(v[2], v[3], b0.z, b0.w, inj, c0.z, c0.w, has_cv);
            const float4 b1 = *reinterpret_cast<const float4*>(sh_bo + gt * 8 + 4);
            const float4 c1 = has_cv ? __ldg(reinterpret_cast<const float4*>(cvec_dir + gt * 8 + 4))
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            o2 = update_hc_pair(v[4], v[5], b1.x, b1.y, inj, c1.x, c1.y, has_cv);
            o3 = update_hc_pair(v[6], v[7], b1.z, b1.w, inj, c1.z, c1.w, has_cv);
        } else {
            const uint4 bu = *reinterpret_cast<const uint4*>(
                block_bf16 + static_cast<std::size_t>(t) * k_hc_hidden + gt * 8);
            float b0x = seppia::kernels::bf16_lo_to_f32(bu.x);
            float b0y = seppia::kernels::bf16_hi_to_f32(bu.x);
            float b0z = seppia::kernels::bf16_lo_to_f32(bu.y);
            float b0w = seppia::kernels::bf16_hi_to_f32(bu.y);
            float b1x = seppia::kernels::bf16_lo_to_f32(bu.z);
            float b1y = seppia::kernels::bf16_hi_to_f32(bu.z);
            float b1z = seppia::kernels::bf16_lo_to_f32(bu.w);
            float b1w = seppia::kernels::bf16_hi_to_f32(bu.w);
            if (shared_out != nullptr) {
                const float gsh =
                    hc_sigmoid_f32(__bfloat162float(__ldg(shared_gate_logit + t)));
                const uint4 su = *reinterpret_cast<const uint4*>(
                    shared_out + static_cast<std::size_t>(t) * k_hc_hidden + gt * 8);
                b0x = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_lo_to_f32(su.x), b0x));
                b0y = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_hi_to_f32(su.x), b0y));
                b0z = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_lo_to_f32(su.y), b0z));
                b0w = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_hi_to_f32(su.y), b0w));
                b1x = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_lo_to_f32(su.z), b1x));
                b1y = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_hi_to_f32(su.z), b1y));
                b1z = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_lo_to_f32(su.w), b1z));
                b1w = seppia::kernels::round_bf16(
                    fmaf(gsh, seppia::kernels::bf16_hi_to_f32(su.w), b1w));
            }
            const float4 c0 = has_cv ? __ldg(reinterpret_cast<const float4*>(cvec_dir + gt * 8))
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            o0 = update_hc_pair(v[0], v[1], b0x, b0y, inj, c0.x, c0.y, has_cv);
            o1 = update_hc_pair(v[2], v[3], b0z, b0w, inj, c0.z, c0.w, has_cv);
            const float4 c1 = has_cv ? __ldg(reinterpret_cast<const float4*>(cvec_dir + gt * 8 + 4))
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            o2 = update_hc_pair(v[4], v[5], b1x, b1y, inj, c1.x, c1.y, has_cv);
            o3 = update_hc_pair(v[6], v[7], b1z, b1w, inj, c1.z, c1.w, has_cv);
        }
        *reinterpret_cast<uint4*>(r_dst + gt * 8) = make_uint4(o0, o1, o2, o3);
        if (next_norm_w == nullptr) return;
    }

    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(v[e], v[e], ss);
    ss = seppia::kernels::warp_reduce_sum(ss);
    if (lane == 0) sh_ss[wg] = ss;
    __syncthreads();

    const float stream_ss = seppia::kernels::warp_reduce_sum(lane < 8 ? sh_ss[c * 8 + lane] : 0.0f);
    const float rs = rsqrtf(stream_ss / static_cast<float>(k_hc_hidden) + eps);
    if (gt == 0 && rs_out != nullptr) rs_out[row] = rs;

    const std::size_t col_off = static_cast<std::size_t>(c) * k_hc_hidden + gt * 8;
    float amax = 0.0f;
    {
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(next_norm_w + col_off));
        v[0] = v[0] * rs * w0.x;
        v[1] = v[1] * rs * w0.y;
        v[2] = v[2] * rs * w0.z;
        v[3] = v[3] * rs * w0.w;
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(next_norm_w + col_off + 4));
        v[4] = v[4] * rs * w1.x;
        v[5] = v[5] * rs * w1.y;
        v[6] = v[6] * rs * w1.z;
        v[7] = v[7] * rs * w1.w;
        if constexpr (QuantMode != HcPrefillQuant::none) {
#pragma unroll
            for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(v[e]));
        }
    }

    if (xn_bf16_out != nullptr) {
        const uint4 packed = make_uint4(
            seppia::kernels::pack_bf16x2(v[0], v[1]), seppia::kernels::pack_bf16x2(v[2], v[3]),
            seppia::kernels::pack_bf16x2(v[4], v[5]), seppia::kernels::pack_bf16x2(v[6], v[7]));
        *reinterpret_cast<uint4*>(xn_bf16_out + row * k_hc_hidden + gt * 8) = packed;
    }

    float dot[k_hc_streams] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (HasInj) {
        constexpr int k_q8_blocks_per_row = k_hc_width / 32;
        const std::size_t blk_col = col_off >> 5;
#pragma unroll
        for (int j = 0; j < k_hc_streams; ++j) {
            const std::size_t wi_off = static_cast<std::size_t>(j) * k_hc_width + col_off;
            float wf[8];
            if (inj_kind == HcReadInj::bf16) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(next_inj_w) + wi_off));
                seppia::kernels::unpack_bf16x8(u, wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[e], wf[e], dot[j]);
            } else if (inj_kind == HcReadInj::fp8) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(next_inj_w) + wi_off));
                hc_decode_e4m3x8(q, wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[e], wf[e], dot[j]);
            } else if (inj_kind == HcReadInj::int8_sm) {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(next_inj_w) + wi_off));
                hc_decode_i8_sm_x8(q, wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[e], wf[e], dot[j]);
            } else {
                const uint2 q = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const uint8_t*>(next_inj_w) + wi_off));
                hc_decode_i8_plain_x8(q, wf);
                const uint16_t d_bits = __ldg(
                    static_cast<const uint16_t*>(next_inj_scales) +
                    static_cast<std::size_t>(j) * k_q8_blocks_per_row + blk_col);
                const float d = __half2float(__ushort_as_half(d_bits));
                float acc8 = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc8 = fmaf(v[e], wf[e], acc8);
                dot[j] = fmaf(d, acc8, dot[j]);
            }
        }
    }

    if constexpr (HasInj || QuantMode != HcPrefillQuant::none) {
        if constexpr (QuantMode != HcPrefillQuant::none) {
            amax = seppia::kernels::warp_reduce_max(amax);
            if (lane == 0) sh_m[wg] = amax;
        }
        if constexpr (HasInj) {
#pragma unroll
            for (int j = 0; j < k_hc_streams; ++j) {
                const float d = seppia::kernels::warp_reduce_sum(dot[j]);
                if (lane == 0) sh_d[j][wg] = d;
            }
        }
        __syncthreads();

        if constexpr (HasInj) {
            if (wg < k_hc_streams) {
                const float total = seppia::kernels::warp_reduce_sum(sh_d[wg][lane]);
                if (lane == 0) {
                    float scale_mul = 0.25f;
                    if (inj_kind == HcReadInj::fp8) {
                        scale_mul = __ldg(static_cast<const float*>(next_inj_scales) + wg) * 0.25f;
                    } else if (inj_kind == HcReadInj::int8_sm) {
                        scale_mul = __ldg(static_cast<const float*>(next_inj_scales) + wg) *
                                    (seppia::kernels::k_int8_sm_unit * 0.25f);
                    }
                    next_inject_out[static_cast<std::size_t>(t) * k_hc_streams + wg] =
                        2.0f * hc_sigmoid_f32(total * scale_mul);
                }
            }
        }

        if constexpr (QuantMode != HcPrefillQuant::none) {
            const float tok_amax = seppia::kernels::warp_reduce_max(sh_m[lane]);
            uint8_t* const q_dst = xq_out + static_cast<std::size_t>(t) * k_hc_width + col_off;
            if constexpr (QuantMode == HcPrefillQuant::fp8) {
                const float scale = (tok_amax > 0.0f) ? (tok_amax * (1.0f / 448.0f)) : 0.0f;
                const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                const uint32_t w_lo = seppia::kernels::fp8x::f32x4_to_e4m3x4(
                    v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
                const uint32_t w_hi = seppia::kernels::fp8x::f32x4_to_e4m3x4(
                    v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
                *reinterpret_cast<uint2*>(q_dst) = make_uint2(w_lo, w_hi);
                if (tid == 0) xs_out[t] = scale;
            } else {
                const float scale = (tok_amax > 0.0f) ? (tok_amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                const uint32_t w_lo = hc_f32x4_to_i8x4(v[0], v[1], v[2], v[3], inv);
                const uint32_t w_hi = hc_f32x4_to_i8x4(v[4], v[5], v[6], v[7], inv);
                *reinterpret_cast<uint2*>(q_dst) = make_uint2(w_lo, w_hi);
                if (tid == 0) xs_out[t] = scale;
            }
        }
    }
}

template <HcReadWrite WriteMode, HcPrefillQuant QuantMode>
void launch_hc_read_prefill_impl(const HcReadPrefillArgs& a, HcReadInj inj_kind,
                                 cudaStream_t stream) {
    auto* hc_u16 = reinterpret_cast<uint16_t*>(a.hc_state);
    const auto* hc_ro_u16 = reinterpret_cast<const uint16_t*>(
        a.hc_state != nullptr ? a.hc_state : a.hc_state_ro);
    const auto* blk_u16 = reinterpret_cast<const uint16_t*>(a.block_bf16);
    const auto* down_u16 = reinterpret_cast<const uint16_t*>(a.moe_down_bf16);
    const auto* sh_u16 = reinterpret_cast<const uint16_t*>(a.shared_out);
    auto* xn_u16 = reinterpret_cast<uint16_t*>(a.xn_bf16_out);
    auto* xq_u8 = static_cast<uint8_t*>(a.xq_out);
    const void* wi_data = a.next_inject.data;
    const void* wi_scales = a.next_inject.scales;

    if (inj_kind != HcReadInj::none) {
        hc_read_prefill_kernel<WriteMode, QuantMode, true>
            <<<static_cast<unsigned>(a.tokens), 1024, 0, stream>>>(
                hc_u16, hc_ro_u16, blk_u16, down_u16, a.moe_wts, a.moe_top_k, sh_u16,
                a.shared_gate_logit, a.inject_in, a.cvec_dir, a.next_norm_w, wi_data, wi_scales,
                inj_kind, a.eps, a.rs_out, xn_u16, xq_u8, a.xs_out, a.next_inject_out);
    } else {
        hc_read_prefill_kernel<WriteMode, QuantMode, false>
            <<<static_cast<unsigned>(a.tokens), 1024, 0, stream>>>(
                hc_u16, hc_ro_u16, blk_u16, down_u16, a.moe_wts, a.moe_top_k, sh_u16,
                a.shared_gate_logit, a.inject_in, a.cvec_dir, a.next_norm_w, nullptr, nullptr,
                HcReadInj::none, a.eps, a.rs_out, xn_u16, xq_u8, a.xs_out, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <HcReadWrite WriteMode>
void dispatch_hc_read_quant(const HcReadPrefillArgs& a, HcReadInj inj_kind, cudaStream_t stream) {
    switch (a.quant_mode) {
        case HcPrefillQuant::fp8:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::fp8>(a, inj_kind, stream);
            return;
        case HcPrefillQuant::int8:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::int8>(a, inj_kind, stream);
            return;
        case HcPrefillQuant::none:
            launch_hc_read_prefill_impl<WriteMode, HcPrefillQuant::none>(a, inj_kind, stream);
            return;
    }
}

}  // namespace hc_prefill_detail

bool supports_hc_read_prefill(int hidden, int hc_count) noexcept {
    return hidden == hc_prefill_detail::k_hc_hidden && hc_count == hc_prefill_detail::k_hc_streams;
}

bool supports_hc_read_inject(const weights::Dense& w, int hc_count, int hidden) noexcept {
    if (hc_count != hc_prefill_detail::k_hc_streams || hidden != hc_prefill_detail::k_hc_hidden) {
        return false;
    }
    if (w.data == nullptr || w.rows != hc_prefill_detail::k_hc_streams ||
        w.cols != hc_prefill_detail::k_hc_width || w.row_map != nullptr || w.zeros != nullptr ||
        w.group_elems != 0 || !hc_prefill_detail::aligned_16(w.data)) {
        return false;
    }
    if (w.format == weights::DenseFormat::bf16) return true;
    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        return w.scales != nullptr;
    }
    if (w.format == weights::DenseFormat::q8_0) {
        return w.scales != nullptr && hc_prefill_detail::aligned_2(w.scales);
    }
    return false;
}

void hc_read_prefill(const HcReadPrefillArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) return;
    const bool has_comb = (args.moe_down_bf16 != nullptr);
    const bool has_block = (args.block_bf16 != nullptr);
    SEPPIA_CHECK(!(has_comb && has_block),
                 "qwen4::hc_read_prefill: block_bf16 and moe_down_bf16 are mutually exclusive");
    const bool is_write = has_comb || has_block;
    const void* const state_ptr =
        is_write ? static_cast<const void*>(args.hc_state)
                 : static_cast<const void*>(args.hc_state != nullptr ? args.hc_state
                                                                     : args.hc_state_ro);
    SEPPIA_CHECK(state_ptr != nullptr && supports_hc_read_prefill(args.hidden, args.hc_count) &&
                     hc_prefill_detail::aligned_16(state_ptr),
                 "qwen4::hc_read_prefill: invalid hc_state or shape");
    if (is_write) {
        SEPPIA_CHECK(args.inject_in != nullptr, "qwen4::hc_read_prefill: write requires inject_in");
        SEPPIA_CHECK(args.cvec_dir == nullptr || hc_prefill_detail::aligned_16(args.cvec_dir),
                     "qwen4::hc_read_prefill: cvec_dir must be 16-byte aligned");
        SEPPIA_CHECK(args.shared_out == nullptr ||
                         (args.shared_gate_logit != nullptr &&
                          hc_prefill_detail::aligned_16(args.shared_out)),
                     "qwen4::hc_read_prefill: shared_out requires shared_gate_logit and 16B align");
        if (has_comb) {
            SEPPIA_CHECK(args.moe_wts != nullptr && args.moe_top_k > 0 &&
                             hc_prefill_detail::aligned_16(args.moe_down_bf16) &&
                             (args.moe_top_k != 8 || hc_prefill_detail::aligned_16(args.moe_wts)),
                         "qwen4::hc_read_prefill: invalid MoE combine arguments");
        } else {
            SEPPIA_CHECK(hc_prefill_detail::aligned_16(args.block_bf16),
                         "qwen4::hc_read_prefill: block_bf16 must be 16-byte aligned");
        }
    } else {
        SEPPIA_CHECK(args.next_norm_w != nullptr,
                     "qwen4::hc_read_prefill: read_only requires next_norm_w");
    }

    hc_prefill_detail::HcReadInj inj_kind = hc_prefill_detail::HcReadInj::none;
    if (args.next_norm_w != nullptr) {
        SEPPIA_CHECK(hc_prefill_detail::aligned_16(args.next_norm_w),
                     "qwen4::hc_read_prefill: next_norm_w must be 16-byte aligned");
        SEPPIA_CHECK(args.xn_bf16_out == nullptr || hc_prefill_detail::aligned_16(args.xn_bf16_out),
                     "qwen4::hc_read_prefill: xn_bf16_out must be 16-byte aligned");
        if (args.quant_mode != HcPrefillQuant::none) {
            SEPPIA_CHECK(args.xq_out != nullptr && args.xs_out != nullptr &&
                             hc_prefill_detail::aligned_16(args.xq_out),
                         "qwen4::hc_read_prefill: quant mode requires aligned xq_out and xs_out");
        }
        SEPPIA_CHECK(args.next_inject_out == nullptr || args.next_inject.data != nullptr,
                     "qwen4::hc_read_prefill: next_inject_out requires next_inject.data");
        if (args.next_inject_out != nullptr) {
            SEPPIA_CHECK(supports_hc_read_inject(args.next_inject, args.hc_count, args.hidden),
                         "qwen4::hc_read_prefill: unsupported next_inject weight");
            if (args.next_inject.format == weights::DenseFormat::bf16) {
                inj_kind = hc_prefill_detail::HcReadInj::bf16;
            } else if (args.next_inject.format == weights::DenseFormat::fp8) {
                inj_kind = hc_prefill_detail::HcReadInj::fp8;
            } else if (args.next_inject.format == weights::DenseFormat::int8) {
                inj_kind = hc_prefill_detail::HcReadInj::int8_sm;
            } else {
                inj_kind = hc_prefill_detail::HcReadInj::q8_0_split;
            }
        }
    } else {
        SEPPIA_CHECK(args.quant_mode == HcPrefillQuant::none && args.next_inject_out == nullptr,
                     "qwen4::hc_read_prefill: quant/inject outputs require next_norm_w");
    }

    if (has_comb) {
        hc_prefill_detail::dispatch_hc_read_quant<hc_prefill_detail::HcReadWrite::write_moe_combine>(
            args, inj_kind, stream);
    } else if (has_block) {
        hc_prefill_detail::dispatch_hc_read_quant<hc_prefill_detail::HcReadWrite::write_block>(
            args, inj_kind, stream);
    } else {
        hc_prefill_detail::dispatch_hc_read_quant<hc_prefill_detail::HcReadWrite::read_only>(
            args, inj_kind, stream);
    }
}

void hc_silu_div_quant(const __nv_bfloat16* raw_lo, int src_stride, void* lq_out, float* ls_out,
                       float* inject_out, int tokens, int lo_dim, int hc_count, bool merged_inject,
                       bool is_fp8, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(raw_lo != nullptr && lq_out != nullptr && ls_out != nullptr &&
                     lo_dim == hc_prefill_detail::k_hc_down_rows &&
                     hc_count == hc_prefill_detail::k_hc_streams &&
                     src_stride >= lo_dim + (merged_inject ? hc_count : 0),
                 "qwen4::hc_silu_div_quant: invalid arguments");
    const unsigned grid = static_cast<unsigned>((tokens + 7) / 8);
    auto* lq_u8 = static_cast<uint8_t*>(lq_out);
    if (is_fp8) {
        if (merged_inject) {
            hc_prefill_detail::hc_silu_div_quant_kernel<true, true>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, inject_out, tokens);
        } else {
            hc_prefill_detail::hc_silu_div_quant_kernel<true, false>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, nullptr, tokens);
        }
    } else {
        if (merged_inject) {
            hc_prefill_detail::hc_silu_div_quant_kernel<false, true>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, inject_out, tokens);
        } else {
            hc_prefill_detail::hc_silu_div_quant_kernel<false, false>
                <<<grid, 256, 0, stream>>>(raw_lo, src_stride, lq_u8, ls_out, nullptr, tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool supports_hc_up_pre_mix_prefill(const weights::Dense& w_up, int hidden, int hc_count,
                                    int hc_lowrank, const gpu::Facts& facts) noexcept {
    if (hidden != hc_prefill_detail::k_hc_hidden || hc_count != hc_prefill_detail::k_hc_streams ||
        hc_lowrank != hc_prefill_detail::k_hc_down_rows) {
        return false;
    }
    if (facts.cc_major < 8 || w_up.data == nullptr || w_up.rows != hc_prefill_detail::k_hc_width ||
        w_up.cols != hc_prefill_detail::k_hc_down_rows || w_up.row_map != nullptr ||
        w_up.zeros != nullptr || w_up.group_elems != 0 ||
        !hc_prefill_detail::aligned_16(w_up.data)) {
        return false;
    }
    if (w_up.format == weights::DenseFormat::fp8) {
        return facts.has_fp8 && w_up.scales != nullptr &&
               hc_prefill_detail::aligned_16(w_up.scales);
    }
    if (w_up.format == weights::DenseFormat::int8) {
        return w_up.scales != nullptr && hc_prefill_detail::aligned_16(w_up.scales);
    }
    return w_up.format == weights::DenseFormat::bf16;
}

void hc_up_pre_mix_prefill(const void* lo_q, const float* lo_s, const weights::Dense& w_up,
                           const __nv_bfloat16* hc_state, const float* rs, const float* norm_w,
                           __nv_bfloat16* mixed_out, int tokens, int hidden, int hc_count,
                           int hc_lowrank, cudaStream_t stream, uint16_t* taps, int num_taps,
                           int tap_slot, bool w_sign_mag) {
    if (tokens <= 0) return;
    const bool want_tap = (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps);
    SEPPIA_CHECK(lo_q != nullptr && hc_state != nullptr && rs != nullptr && norm_w != nullptr &&
                     mixed_out != nullptr && hidden == hc_prefill_detail::k_hc_hidden &&
                     hc_count == hc_prefill_detail::k_hc_streams &&
                     hc_lowrank == hc_prefill_detail::k_hc_down_rows && w_up.data != nullptr &&
                     w_up.rows == hc_prefill_detail::k_hc_width &&
                     w_up.cols == hc_prefill_detail::k_hc_down_rows &&
                     hc_prefill_detail::aligned_16(lo_q) &&
                     hc_prefill_detail::aligned_16(w_up.data) &&
                     hc_prefill_detail::aligned_16(hc_state) &&
                     hc_prefill_detail::aligned_16(rs) && hc_prefill_detail::aligned_16(norm_w) &&
                     hc_prefill_detail::aligned_8(mixed_out) &&
                     (!want_tap || hc_prefill_detail::aligned_8(taps)),
                 "qwen4::hc_up_pre_mix_prefill: invalid arguments");
    uint16_t* const tap_ptr = want_tap ? taps : nullptr;
    const dim3 grid(
        static_cast<unsigned>(hc_prefill_detail::k_hc_hidden / hc_prefill_detail::k_um_bd),
        static_cast<unsigned>((tokens + hc_prefill_detail::k_um_bm - 1) /
                              hc_prefill_detail::k_um_bm));

    if (w_up.format == weights::DenseFormat::fp8) {
        SEPPIA_CHECK(lo_s != nullptr && w_up.scales != nullptr &&
                         hc_prefill_detail::aligned_16(w_up.scales),
                     "qwen4::hc_up_pre_mix_prefill: fp8 requires scales");
        hc_prefill_detail::set_dynamic_smem_once<0>(
            hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::fp8>,
            hc_prefill_detail::k_um_smem_bytes);
        hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::fp8>
            <<<grid, 256, hc_prefill_detail::k_um_smem_bytes, stream>>>(
                static_cast<const uint8_t*>(lo_q), lo_s, static_cast<const uint8_t*>(w_up.data),
                static_cast<const float*>(w_up.scales), hc_state, rs, norm_w, mixed_out, tokens,
                tap_ptr, num_taps, tap_slot);
    } else if (w_up.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(lo_s != nullptr && w_up.scales != nullptr &&
                         hc_prefill_detail::aligned_16(w_up.scales),
                     "qwen4::hc_up_pre_mix_prefill: int8 requires scales");
        if (w_sign_mag) {
            hc_prefill_detail::set_dynamic_smem_once<1>(
                hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::int8_sm>,
                hc_prefill_detail::k_um_smem_bytes);
            hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::int8_sm>
                <<<grid, 256, hc_prefill_detail::k_um_smem_bytes, stream>>>(
                    static_cast<const uint8_t*>(lo_q), lo_s, static_cast<const uint8_t*>(w_up.data),
                    static_cast<const float*>(w_up.scales), hc_state, rs, norm_w, mixed_out, tokens,
                    tap_ptr, num_taps, tap_slot);
        } else {
            hc_prefill_detail::set_dynamic_smem_once<2>(
                hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::int8_plain>,
                hc_prefill_detail::k_um_smem_bytes);
            hc_prefill_detail::hc_up_pre_mix_q_kernel<hc_prefill_detail::HcUpMode::int8_plain>
                <<<grid, 256, hc_prefill_detail::k_um_smem_bytes, stream>>>(
                    static_cast<const uint8_t*>(lo_q), lo_s, static_cast<const uint8_t*>(w_up.data),
                    static_cast<const float*>(w_up.scales), hc_state, rs, norm_w, mixed_out, tokens,
                    tap_ptr, num_taps, tap_slot);
        }
    } else {
        SEPPIA_CHECK(w_up.format == weights::DenseFormat::bf16,
                     "qwen4::hc_up_pre_mix_prefill: unsupported weight format");
        hc_prefill_detail::set_dynamic_smem_once<3>(hc_prefill_detail::hc_up_pre_mix_bf16_kernel,
                                                    hc_prefill_detail::k_um_smem_bytes);
        hc_prefill_detail::hc_up_pre_mix_bf16_kernel
            <<<grid, 256, hc_prefill_detail::k_um_smem_bytes, stream>>>(
                static_cast<const __nv_bfloat16*>(lo_q),
                static_cast<const __nv_bfloat16*>(w_up.data), hc_state, rs, norm_w, mixed_out,
                tokens, tap_ptr, num_taps, tap_slot);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::qwen4::kernels_q4
