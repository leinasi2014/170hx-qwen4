#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

inline constexpr int k_h = 2304;
inline constexpr int k_i = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_topk = 8;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

template <int kH, int kI, int kExperts>
struct MoeDims {
    static constexpr int k_h = kH;
    static constexpr int k_i = kI;
    static constexpr int k_experts = kExperts;
    static constexpr int k_up_warps = kH / 128;
    static constexpr int k_down_groups = kI / 128;
    static constexpr int k_down_warps = k_down_groups * k_down_par;
    static constexpr int k_split_warps = k_down_groups;
    static constexpr int k_down_tiles = kH / k_tile;
};

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

// On sm_90+ PDL, memory-clobber loads keep dependent reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_ro_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int load_ro_i32(const int* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_ro_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_rw_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return *ptr;
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_stream_u2(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    if constexpr (l2::k_hinted<E>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                     : "=r"(r.x), "=r"(r.y)
                     : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint2*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint32_t ld_u32_hinted(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    if constexpr (l2::k_hinted<E>) {
        asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    }
    return v;
#else
    (void)pol;
    return __ldg(static_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t f32_to_i8_byte(float v, float inv_s) {
    const int q = min(127, max(-127, __float2int_rn(v * inv_s)));
    return static_cast<uint32_t>(q) & 0xFFu;
}

__device__ __forceinline__ uint32_t f32x4_to_i8x4(float a, float b, float c, float d,
                                                  float inv_s) {
    return f32_to_i8_byte(a, inv_s) | (f32_to_i8_byte(b, inv_s) << 8) |
           (f32_to_i8_byte(c, inv_s) << 16) | (f32_to_i8_byte(d, inv_s) << 24);
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
}
#endif

struct Nvfp4Lut {
    uint32_t l0;
    uint32_t l1;
    uint32_t h0;
    uint32_t h1;
};

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2_rn(0.0f, 0.5f * a);
    const uint32_t w1 = pack_bf16x2_rn(a, b);
    const uint32_t w2 = pack_bf16x2_rn(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2_rn(4.0f * a, 4.0f * b);
    return Nvfp4Lut{prmt(w0, w1, 0x6420), prmt(w2, w3, 0x6420),
                    prmt(w0, w1, 0x7531), prmt(w2, w3, 0x7531)};
}

// Masking to 0x77777777 prevents prmt sign-extension; sign nibbles XOR bit 15 of BF16 high bytes.
__device__ __forceinline__ void lut_word(uint32_t w, const Nvfp4Lut& t, uint32_t* o) {
    const uint32_t sel = w & 0x77777777u;
    const uint32_t lo03 = prmt(t.l0, t.l1, sel);
    const uint32_t lo47 = prmt(t.l0, t.l1, sel >> 16);
    uint32_t hi03 = prmt(t.h0, t.h1, sel);
    uint32_t hi47 = prmt(t.h0, t.h1, sel >> 16);
    const uint32_t x03 = prmt(w, 0u, 0x1100);
    const uint32_t x47 = prmt(w, 0u, 0x3322);
    hi03 ^= ((x03 << 4) & 0x00800080u) | (x03 & 0x80008000u);
    hi47 ^= ((x47 << 4) & 0x00800080u) | (x47 & 0x80008000u);
    o[0] = prmt(lo03, hi03, 0x5140);
    o[1] = prmt(lo03, hi03, 0x7362);
    o[2] = prmt(lo47, hi47, 0x5140);
    o[3] = prmt(lo47, hi47, 0x7362);
}

template <int k_fmt>
struct FastChunk;

template <>
struct FastChunk<0> {
    uint4 q;
    uint16_t s;
};

template <>
struct FastChunk<1> {
    uint4 q0;
    uint4 q1;
    uint8_t s;
};

template <int k_fmt>
struct FastLayout {
    __host__ __device__ static constexpr int code_bytes(int k) { return k_fmt == 0 ? k / 2 : k; }
    __host__ __device__ static constexpr int scale_bytes(int k) { return k_fmt == 0 ? k / 16 : k / 32; }
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ FastChunk<k_fmt> load_fast_chunk(const uint8_t* codes,
                                                            const uint8_t* scales, int c,
                                                            uint64_t pol) {
    FastChunk<k_fmt> ch;
    if constexpr (k_fmt == 0) {
        ch.q = l2::ld_stream_256b<E>(codes + 16 * c, pol);
        ch.s = l2::ld_u16_hinted<E>(scales + 2 * c, pol);
    } else {
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = l2::ld_u8_hinted<E>(scales + c, pol);
    }
    return ch;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(s ? (static_cast<uint32_t>(s) << 23) : 0x00400000u);
}

__device__ __forceinline__ __nv_bfloat162 mxfp8_scale_bf16x2(uint8_t s) {
    return __bfloat162bfloat162(__ushort_as_bfloat16(
        s ? static_cast<uint16_t>(static_cast<uint32_t>(s) << 7) : static_cast<uint16_t>(0x0040u)));
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<0>& ch, float factor,
                                                  uint32_t (&o)[16]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    const uint32_t s2 = fp8x::e4m3x2_to_f16x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
    const __half2 slo = __low2half2(sc);
    const __half2 shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            o[4 * w + b] = pack_bf16x2(v.x * factor, v.y * factor);
        }
    }
#else
    const float2 sf = fp8x::e4m3x2_to_f32x2(ch.s);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, factor);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, factor);
    lut_word(ch.q.x, tlo, o);
    lut_word(ch.q.y, tlo, o + 4);
    lut_word(ch.q.z, thi, o + 8);
    lut_word(ch.q.w, thi, o + 12);
#endif
}

__device__ __forceinline__ uint32_t mxfp8_pair_bf16x2(uint32_t u32, uint32_t sel,
                                                      __nv_bfloat162 sc2) {
    // E4M3 fields placed in BF16 read as code*2^-120; multiplying by 2^120 then 2^(s-127) is exact.
    const uint32_t t = prmt(u32, 0u, sel);
    const uint32_t b = ((t << 4) & 0x07F007F0u) | ((t << 8) & 0x80008000u);
    const __nv_bfloat162 up =
        __bfloat162bfloat162(__ushort_as_bfloat16(static_cast<uint16_t>(247u << 7)));
    const __nv_bfloat162 v =
        __hmul2(__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), up), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<1>& ch, float,
                                                  uint32_t (&o)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    const __nv_bfloat162 sc2 = mxfp8_scale_bf16x2(ch.s);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o[2 * w + 0] = mxfp8_pair_bf16x2(words[w], 0x4140u, sc2);
        o[2 * w + 1] = mxfp8_pair_bf16x2(words[w], 0x4342u, sc2);
    }
}

template <int k_fmt>
struct FastFrag {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    uint32_t x[16];
    float factor;
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ void load_fast_w(FastFrag<k_fmt>& f, const uint8_t* codes0,
                                            const uint8_t* scales0, const uint8_t* codes1,
                                            const uint8_t* scales1, int c, float factor,
                                            uint64_t pol) {
    f.r0 = load_fast_chunk<k_fmt, E>(codes0, scales0, c, pol);
    f.r1 = load_fast_chunk<k_fmt, E>(codes1, scales1, c, pol);
    f.factor = factor;
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk(const uint16_t* xptr, uint32_t (&x)[16]) {
    const auto* xp = reinterpret_cast<const uint8_t*>(xptr);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 q = k_dep ? pdl_load_dep_u4(xp + 16 * v) : load_ro_u4(xp + 16 * v);
        x[4 * v + 0] = q.x;
        x[4 * v + 1] = q.y;
        x[4 * v + 2] = q.z;
        x[4 * v + 3] = q.w;
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk_or_zero(const uint16_t* xrow, int c, uint32_t (&x)[16]) {
    if (xrow != nullptr) {
        load_x_chunk<k_dep>(xrow + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_fmt>
__device__ __forceinline__ void load_fast_x(FastFrag<k_fmt>& f, const uint16_t* xrow, int c) {
    load_x_chunk_or_zero(xrow, c, f.x);
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_chunks(const FastChunk<k_fmt>& r0,
                                                const FastChunk<k_fmt>& r1, float factor,
                                                const uint32_t (&x)[16], float (&d)[4]) {
    if constexpr (k_fmt == 0) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
        uint32_t a[16];
        uint32_t b[16];
        decode_fast_chunk(r0, factor, a);
        decode_fast_chunk(r1, factor, b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
        }
#else
        const float2 sf0 = fp8x::e4m3x2_to_f32x2(r0.s);
        const float2 sf1 = fp8x::e4m3x2_to_f32x2(r1.s);
        auto step_word = [&](uint32_t w0, uint32_t w1, const Nvfp4Lut& t0, const Nvfp4Lut& t1,
                             int xbase) {
            uint32_t a[4];
            uint32_t b[4];
            lut_word(w0, t0, a);
            lut_word(w1, t1, b);
            const uint32_t am0[4] = {a[0], b[0], a[1], b[1]};
            mma_m16n8k16_bf16(d, am0, x[xbase + 0], x[xbase + 1]);
            const uint32_t am1[4] = {a[2], b[2], a[3], b[3]};
            mma_m16n8k16_bf16(d, am1, x[xbase + 2], x[xbase + 3]);
        };
        const Nvfp4Lut t0_lo = make_nvfp4_lut(sf0.x, factor);
        const Nvfp4Lut t1_lo = make_nvfp4_lut(sf1.x, factor);
        step_word(r0.q.x, r1.q.x, t0_lo, t1_lo, 0);
        step_word(r0.q.y, r1.q.y, t0_lo, t1_lo, 4);
        const Nvfp4Lut t0_hi = make_nvfp4_lut(sf0.y, factor);
        const Nvfp4Lut t1_hi = make_nvfp4_lut(sf1.y, factor);
        step_word(r0.q.z, r1.q.z, t0_hi, t1_hi, 8);
        step_word(r0.q.w, r1.q.w, t0_hi, t1_hi, 12);
#endif
    } else {
        const uint32_t w0[8] = {r0.q0.x, r0.q0.y, r0.q0.z, r0.q0.w,
                                r0.q1.x, r0.q1.y, r0.q1.z, r0.q1.w};
        const uint32_t w1[8] = {r1.q0.x, r1.q0.y, r1.q0.z, r1.q0.w,
                                r1.q1.x, r1.q1.y, r1.q1.z, r1.q1.w};
        const __nv_bfloat162 sc0 = mxfp8_scale_bf16x2(r0.s);
        const __nv_bfloat162 sc1 = mxfp8_scale_bf16x2(r1.s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {
                mxfp8_pair_bf16x2(w0[i], 0x4140u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4140u, sc1),
                mxfp8_pair_bf16x2(w0[i], 0x4342u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4342u, sc1),
            };
            mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
        }
    }
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_frag(const FastFrag<k_fmt>& f, float (&d)[4]) {
    mma_fast_chunks<k_fmt>(f.r0, f.r1, f.factor, f.x, d);
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

template <bool k_softcap = true>
__device__ __forceinline__ float swiglu_act(float gate_f32, float up_f32) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    const float sig = 1.0f / (1.0f + expf(-gate));
    if constexpr (k_softcap) {
        return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
    } else {
        return __fmul_rn(__fmul_rn(gate, sig), up);
    }
}

__host__ __device__ constexpr int expert_block_qk(weights::ExpertFormat fmt) noexcept {
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  return 16;
        case weights::ExpertFormat::mxfp8:  return 32;
        case weights::ExpertFormat::bf16:   return 1;
        case weights::ExpertFormat::fp8:    return 1;
        case weights::ExpertFormat::int8:   return 1;
        case weights::ExpertFormat::q4_0:   return 32;
        case weights::ExpertFormat::q5_0:   return 32;
        case weights::ExpertFormat::q8_0:   return 32;
        case weights::ExpertFormat::q4_k:   return 256;
        case weights::ExpertFormat::q5_k:   return 256;
        case weights::ExpertFormat::q6_k:   return 256;
        case weights::ExpertFormat::iq4_nl: return 32;
        case weights::ExpertFormat::iq4_xs: return 256;
        case weights::ExpertFormat::mxfp4:  return 32;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(weights::ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  return c / 2;
        case weights::ExpertFormat::mxfp8:  return c;
        case weights::ExpertFormat::bf16:   return c * 2;
        case weights::ExpertFormat::fp8:    return c;
        case weights::ExpertFormat::int8:   return c;
        case weights::ExpertFormat::q4_0:   return (c / 32) * sizeof(BlockQ4_0);
        case weights::ExpertFormat::q5_0:   return (c / 32) * sizeof(BlockQ5_0);
        case weights::ExpertFormat::q8_0:   return (c / 32) * sizeof(BlockQ8_0);
        case weights::ExpertFormat::q4_k:   return (c / 256) * sizeof(BlockQ4_K);
        case weights::ExpertFormat::q5_k:   return (c / 256) * sizeof(BlockQ5_K);
        case weights::ExpertFormat::q6_k:   return (c / 256) * sizeof(BlockQ6_K);
        case weights::ExpertFormat::iq4_nl: return (c / 32) * sizeof(BlockIQ4_NL);
        case weights::ExpertFormat::iq4_xs: return (c / 256) * sizeof(BlockIQ4_XS);
        case weights::ExpertFormat::mxfp4:  return (c / 32) * sizeof(BlockMXFP4);
    }
    return 0;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(weights::ExpertFormat fmt, int cols,
                                                           const void* scales) noexcept {
    if (fmt == weights::ExpertFormat::q8_0 && scales != nullptr) {
        return static_cast<std::size_t>(cols);
    }
    return expert_row_bytes(fmt, cols);
}

inline bool is_q8_0_split_aligned(const void* qs, const void* ds,
                                  std::size_t ds_align = 4) noexcept {
    return qs != nullptr && ds != nullptr &&
           (reinterpret_cast<std::uintptr_t>(qs) & 15u) == 0u &&
           (reinterpret_cast<std::uintptr_t>(ds) & (ds_align - 1u)) == 0u;
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ void decode_row_chunk32(const uint8_t* row_data, const void* scales,
                                                   const float* factors, int expert_idx,
                                                   std::size_t global_row, int k_cols, int chunk32,
                                                   uint32_t (&out_bf16x2)[16]) {
    if constexpr (k_fmt == weights::ExpertFormat::nvfp4) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 16);
        FastChunk<0> ch;
        ch.q = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 16);
        ch.s = load_u16_unaligned(sc_row + static_cast<std::size_t>(chunk32) * 2);
        decode_fast_chunk(ch, factors[expert_idx], out_bf16x2);
    } else if constexpr (k_fmt == weights::ExpertFormat::mxfp8) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 32);
        FastChunk<1> ch;
        ch.q0 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        ch.q1 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32 + 16);
        ch.s = sc_row[chunk32];
        decode_fast_chunk(ch, 1.0f, out_bf16x2);
    } else if constexpr (k_fmt == weights::ExpertFormat::bf16) {
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 q = src[i];
            out_bf16x2[4 * i + 0] = q.x;
            out_bf16x2[4 * i + 1] = q.y;
            out_bf16x2[4 * i + 2] = q.z;
            out_bf16x2[4 * i + 3] = q.w;
        }
    } else if constexpr (k_fmt == weights::ExpertFormat::fp8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        const uint4 q0 = src[0];
        const uint4 q1 = src[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
            out_bf16x2[2 * w + 0] = pack_bf16x2(lo.x * sc, lo.y * sc);
            out_bf16x2[2 * w + 1] = pack_bf16x2(hi.x * sc, hi.y * sc);
        }
    } else if constexpr (k_fmt == weights::ExpertFormat::int8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const int8_t*>(row_data + static_cast<std::size_t>(chunk32) * 32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(static_cast<float>(src[2 * i]) * sc,
                                        static_cast<float>(src[2 * i + 1]) * sc);
        }
    } else {
        float vals[32];
        auto dq32 = [&](auto tag) {
            using B = decltype(tag);
            dequant_block(load_block_unaligned<B>(row_data, static_cast<std::size_t>(chunk32)), vals);
        };
        if constexpr (k_fmt == weights::ExpertFormat::q4_0) dq32(BlockQ4_0{});
        else if constexpr (k_fmt == weights::ExpertFormat::q5_0) dq32(BlockQ5_0{});
        else if constexpr (k_fmt == weights::ExpertFormat::q8_0) {
            if (scales != nullptr) {
                const float d = quant_f16_to_f32(
                    static_cast<const uint16_t*>(scales)[global_row * static_cast<std::size_t>(k_cols / 32) +
                                                         chunk32]);
                const auto* qs =
                    reinterpret_cast<const int8_t*>(row_data + static_cast<std::size_t>(chunk32) * 32);
#pragma unroll
                for (int l = 0; l < 32; ++l) vals[l] = d * static_cast<float>(qs[l]);
            } else {
                dq32(BlockQ8_0{});
            }
        }
        else if constexpr (k_fmt == weights::ExpertFormat::iq4_nl) dq32(BlockIQ4_NL{});
        else if constexpr (k_fmt == weights::ExpertFormat::mxfp4) dq32(BlockMXFP4{});
        else if constexpr (k_fmt == weights::ExpertFormat::q4_k ||
                           k_fmt == weights::ExpertFormat::q5_k) {
            constexpr bool k_q5 = (k_fmt == weights::ExpertFormat::q5_k);
            const int sb = chunk32 >> 3, sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) *
                                                (k_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
            uint8_t sc = 0, m = 0;
            decode_k4_scale_min(sub, blk + 4, sc, m);
            const float d_sub = quant_f16_to_f32(load_u16_unaligned(blk)) * static_cast<float>(sc);
            const float m_sub = quant_f16_to_f32(load_u16_unaligned(blk + 2)) * static_cast<float>(m);
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + (k_q5 ? 48 : 16) + (sub >> 1) * 32;
            const bool hi_nib = (sub & 1) != 0;
            const uint8_t u_mask = static_cast<uint8_t>(1u << sub);
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int lo = hi_nib ? static_cast<int>(ql[l] >> 4) : static_cast<int>(ql[l] & 0x0Fu);
                const int hi = (k_q5 && (qh[l] & u_mask)) ? 16 : 0;
                vals[l] = d_sub * static_cast<float>(lo + hi) - m_sub;
            }
        } else if constexpr (k_fmt == weights::ExpertFormat::q6_k) {
            const int sb = chunk32 >> 3;
            const int sub = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
            const int half = sub >> 2;
            const int q_idx = sub & 3;
            const uint8_t* ql = blk + half * 64 + ((q_idx & 1) ? 32 : 0);
            const uint8_t* qh = blk + 128 + half * 32;
            const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + half * 8 + q_idx * 2;
            const float d = quant_f16_to_f32(load_u16_unaligned(blk + 208));
            const bool hi_nib = q_idx >= 2;
            const int qh_shift = q_idx * 2;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const uint8_t lo4 = hi_nib ? static_cast<uint8_t>(ql[l] >> 4)
                                           : static_cast<uint8_t>(ql[l] & 0x0Fu);
                const uint8_t hi2 = static_cast<uint8_t>((qh[l] >> qh_shift) & 3u);
                const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                vals[l] = d * static_cast<float>(sc_base[is]) * static_cast<float>(q);
            }
        } else if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
            const int sb = chunk32 >> 3;
            const int ib = chunk32 & 7;
            const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
            const float d = quant_f16_to_f32(load_u16_unaligned(blk));
            const uint16_t scales_h = load_u16_unaligned(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = blk + 8 + ib * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                vals[j] = dl * static_cast<float>(iq4nl_value(q[j] & 0x0Fu));
                vals[j + 16] = dl * static_cast<float>(iq4nl_value(q[j] >> 4));
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(vals[2 * i], vals[2 * i + 1]);
        }
    }
}

__device__ __forceinline__ float conv4_residual(float4 cw, float v3, float v2, float v1, float v0) {
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
    float acc = __fmul_rn(cw.x, v3);
    acc = __fadd_rn(acc, __fmul_rn(cw.y, v2));
    acc = __fadd_rn(acc, __fmul_rn(cw.z, v1));
    acc = __fadd_rn(acc, __fmul_rn(cw.w, v0));
    return __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
}

template <bool k_split, int kI = k_i>
__device__ __forceinline__ void up_row_pair(int e, int tile, int g, std::size_t& row0,
                                            std::size_t& row1) {
    constexpr int k_r = 2 * kI;
    row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                   : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
    row1 = k_split ? (row0 + kI) : (row0 + 8);
}

template <bool k_loop, class Fn>
__device__ __forceinline__ void for_each_unique_slot(const int32_t* __restrict__ idx, int nslots,
                                                     int lo, int hi, Fn&& fn) {
    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        if (e < 0) return;
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            if (e < 0) continue;
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
        }
    }
}

template <int kI = k_i>
__device__ __forceinline__ const uint16_t* xrow_for_mask(
    const uint16_t* act, uint64_t mask, int g, int m) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    return kmask != 0u
               ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI)
               : nullptr;
}

template <bool k_dep = false, int kI = k_i>
__device__ __forceinline__ void load_act_chunk_or_zero(const uint16_t* act, uint64_t mask, int g,
                                                       int m, int c, uint32_t (&x)[16]) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    if (kmask != 0u) {
        load_x_chunk<k_dep>(
            act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_warps, bool k_split, int kI = k_i, bool k_softcap = true>
__device__ __forceinline__ void store_up_tile(int warp, int lane, int g, int t, int tile, int m,
                                              uint64_t mask, const float (&d)[4],
                                              float (&red)[k_warps][32][4],
                                              float (&tile_out)[k_tile][k_max_m + 1],
                                              uint16_t* __restrict__ out) {
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_warps; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
    tile_out[g][2 * t] = s[0];
    tile_out[g][2 * t + 1] = s[1];
    tile_out[g + 8][2 * t] = s[2];
    tile_out[g + 8][2 * t + 1] = s[3];
    __syncwarp();
    for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
        const int p = idx2 & 7;
        const int n = idx2 >> 3;
        uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
        if (kmask != 0u) {
            const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
            const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
            const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
            while (kmask != 0u) {
                const int k = __ffs(kmask) - 1;
                kmask &= kmask - 1u;
                out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
            }
        }
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_loop, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                   const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint64_t pol = l2::policy<E>();

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int, int e, uint64_t mask) {
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, 4 * warp + t, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, on ? x + static_cast<std::size_t>(g) * k_k : nullptr, 4 * warp + t);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out);
        if constexpr (k_loop) __syncthreads();
    });
}

template <int TileCols = k_tile, bool Tree = false, int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][TileCols],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist,
                                                    const uint8_t* __restrict__ tree_mask = nullptr) {
    const int col = static_cast<int>(threadIdx.x);
    if (col >= TileCols) return;
    const int ch = tile * TileCols + col;
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * kH + ch] = sbuf[mm][col];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    if constexpr (Tree) {
        auto load_e = [&](int idx) -> float {
            return idx < 3 ? pdl_load_dep_f32(conv_state + idx * kH + ch) : sbuf[idx - 3][col];
        };
#pragma unroll 1
        for (int mm = 0; mm < m; ++mm) {
            uint32_t anc = static_cast<uint32_t>(__ldg(tree_mask + mm)) & ((1u << mm) - 1u);
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            if (anc != 0u) {
                const int p1 = 31 - __clz(anc);
                i1 = 3 + p1;
                anc ^= (1u << p1);
                if (anc != 0u) {
                    const int p2 = 31 - __clz(anc);
                    i2 = 3 + p2;
                    anc ^= (1u << p2);
                    i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
                } else {
                    i2 = 2;
                    i3 = 1;
                }
            }
            const float v0 = sbuf[mm][col];
            out[static_cast<std::size_t>(mm) * kH + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * kH + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + kH + ch);
    ext[2] = pdl_load_dep_f32(conv_state + 2 * kH + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][col] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * kH + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * kH + ch] = ext[mm + 3];
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[j * kH + ch] = v;
    }
}

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

__device__ __forceinline__ void compact_unique_with_slot_map_warp0(
    const int32_t* __restrict__ idx, int nslots, int (&uexp)[k_topk * k_max_m],
    unsigned long long (&umask)[k_topk * k_max_m], uint8_t (&slot_u)[k_topk * k_max_m],
    int& nuniq) {
    const int lane = threadIdx.x & 31;
    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    slot_u[lane] = 0xFFu;
    slot_u[lane + 32] = 0xFFu;
    uint64_t remaining = static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, lo >= 0)) |
                         (static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, hi >= 0)) << 32);
    int u = 0;
    for (; remaining != 0ULL; ++u) {
        const int s = __ffsll(static_cast<long long>(remaining)) - 1;
        const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
        const uint64_t mask = slot_mask(e, lo, hi);
        remaining &= ~mask;
        if (lane == 0) {
            uexp[u] = e;
            umask[u] = mask;
        }
        if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
        if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
    }
    if (lane == 0) nuniq = u;
}

template <int k_groups = k_down_groups, int k_warps = k_down_warps>
__device__ __forceinline__ void reduce_down_par_tile(int warp, int lane, int g, int t, int base,
                                                     int u_count, const float (&d)[4],
                                                     float (&part)[k_warps][32][4],
                                                     float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
        const int pp = threadIdx.x >> 5;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_groups; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[pp * k_groups + j][lane][v];
        }
        float (&y)[k_tile][k_max_m] = ybuf[base + pp];
        y[g][2 * t] = round_bf16(s[0]);
        y[g][2 * t + 1] = round_bf16(s[1]);
        y[g + 8][2 * t] = round_bf16(s[2]);
        y[g + 8][2 * t + 1] = round_bf16(s[3]);
    }
    __syncthreads();
}

__device__ __forceinline__ void combine_ybuf_to_sbuf(
    int m, const float* __restrict__ wts, const uint8_t (&slot_u)[k_topk * k_max_m],
    const float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m], float (&sbuf)[k_max_m][k_tile]) {
    for (int i = static_cast<int>(threadIdx.x); i < k_tile * m; i += static_cast<int>(blockDim.x)) {
        const int r = i & (k_tile - 1);
        const int n = i / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint8_t u = slot_u[sl];
            if (u == 0xFFu) continue;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[u][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
}

template <int k_swarps = k_split_warps>
__device__ __forceinline__ void store_down_split_tile(int warp, int lane, int g, int t, int tile,
                                                      int slot, int m, const float (&d)[4],
                                                      float (&part)[k_swarps][32][4],
                                                      uint16_t* __restrict__ down_y) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_swarps; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
        }
        if (2 * t < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
        }
        if (2 * t + 1 < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
        }
    }
    __syncthreads();
}

template <bool Tree = false, int kH = k_h, int kExperts = k_experts>
__device__ __forceinline__ void finish_down_split(
    int tile, int m, int warp, int lane, int lo, int hi, const float* __restrict__ wts,
    const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
    float* __restrict__ conv_hist, const uint16_t* __restrict__ down_y,
    uint32_t* __restrict__ arrived, int (&first)[k_topk * k_max_m + kExperts],
    float (&sbuf)[k_max_m][k_tile], bool& last, const uint8_t* __restrict__ tree_mask = nullptr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < kExperts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        first[kExperts + lane] = (lo >= 0) ? first[lo] : -1;
        first[kExperts + lane + 32] = (hi >= 0) ? first[hi] : -1;
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const int fs = first[kExperts + sl];
            if (fs < 0) continue;
            const uint16_t y = __ldcg(&down_y[down_y_offset(tile, fs, r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E>
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32)
moe_down_fused_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float part[D::k_down_warps][32][4];
    __shared__ float ybuf[k_topk * k_max_m][k_tile][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ unsigned long long umask[k_topk * k_max_m];
    __shared__ uint8_t slot_u[k_topk * k_max_m];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_tile];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;

    if (warp == 0) compact_unique_with_slot_map_warp0(idx, nslots, uexp, umask, slot_u, nuniq);
    __syncthreads();

    const int u_count = nuniq;
    const int p = warp / D::k_down_groups;
    const int c = 4 * (warp % D::k_down_groups) + t;
    const uint64_t wpol = l2::policy<E>();
    auto load = [&](int u, FastFrag<k_fmt>& f) {
        const int e = uexp[u];
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, wpol);
    };

    FastFrag<k_fmt> nxt;
    if (p < u_count) load(p, nxt);
    pdl_wait();
    if (p < u_count) load_fast_x(nxt, xrow_for_mask<kI>(act, umask[p], g, m), c);

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const FastFrag<k_fmt> cur = nxt;
        const int u = base + p;
        if (u + k_down_par < u_count) {
            load(u + k_down_par, nxt);
            load_fast_x(nxt, xrow_for_mask<kI>(act, umask[u + k_down_par], g, m), c);
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) mma_fast_frag(cur, d);
        reduce_down_par_tile<D::k_down_groups, D::k_down_warps>(warp, lane, g, t, base, u_count, d,
                                                                part, ybuf);
    }
    pdl_trigger();
    combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf);
    apply_down_epilogue<k_tile, false, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_loop, l2::Evict E>
__global__ void __launch_bounds__((kI / 128) * 32)
moe_down_split_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                           uint32_t* __restrict__ arrived) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float part[D::k_split_warps][32][4];
    __shared__ int first[k_topk * k_max_m + kExperts];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const int c = 4 * warp + t;
    const uint64_t wpol = l2::policy<E>();

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, wpol);
        load_fast_x(f, xrow_for_mask<kI>(act, mask, g, m), c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        store_down_split_tile<D::k_split_warps>(warp, lane, g, t, tile, slot, m, d, part, down_y);
    });

    finish_down_split<false, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state,
                                           out, conv_hist, down_y, arrived, first, sbuf, last);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < kExperts / 4; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void load_wts_and_compact_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq, uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
    if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo);
}

template <int k_fmt>
struct FastWeights {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    float factor;
};

template <int k_fmt>
__device__ __forceinline__ void mma_fast_weights(const FastWeights<k_fmt>& fw,
                                                 const uint16_t* xrow, int c, float (&d)[4]) {
    uint32_t x[16];
    load_x_chunk_or_zero(xrow, c, x);
    mma_fast_chunks<k_fmt>(fw.r0, fw.r1, fw.factor, x, d);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (e >= 0) {
            std::size_t row0 = 0, row1 = 0;
            up_row_pair<k_split, kI>(e, tile, g, row0, row1);
            FastFrag<k_fmt> f;
            load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                                  ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
            load_fast_x(f, g == 0 ? x : nullptr, c);
            mma_fast_frag(f, d);
        }
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < D::k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            const float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            const float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            out[static_cast<std::size_t>(u) * kI + tile * 8 + lane] =
                f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        FastFrag<k_fmt> f;
        load_fast_w<k_fmt, E>(f, w + row0 * k_cb, ws + row0 * k_sb, w + row1 * k_cb,
                              ws + row1 * k_sb, c, k_fmt == 0 ? wfactor[e] : 1.0f, pol);
        load_fast_x(f, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_frag(f, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                         const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(k_k);
    constexpr int k_warps = kH / 256;
    constexpr int k_half_chunks = kH / 64;

    __shared__ float red[k_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c0 = 4 * warp + t;
    const int c1 = c0 + k_half_chunks;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const float fac = k_fmt == 0 ? load_ro_f32(wfactor + e) : 1.0f;
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const uint8_t* w0 = w + row0 * k_cb;
        const uint8_t* s0 = ws + row0 * k_sb;
        const uint8_t* w1 = w + row1 * k_cb;
        const uint8_t* s1 = ws + row1 * k_sb;

        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        const uint16_t* xrow = on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const FastWeights<k_fmt> fa{load_fast_chunk<k_fmt, E>(w0, s0, c0, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c0, pol), fac};
        const FastWeights<k_fmt> fb{load_fast_chunk<k_fmt, E>(w0, s0, c1, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c1, pol), fac};
        mma_fast_weights<k_fmt>(fa, xrow, c0, d);
        mma_fast_weights<k_fmt>(fb, xrow, c1, d);
        store_up_tile<k_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d, red,
                                                       tile_out, out);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

__device__ __forceinline__ void accum_weighted_mask2(
    uint64_t mask, int n, int m, float s0, float s2, const float* swts, float& acc0, float& acc2) {
    if (n >= m) return;
    uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
    if (km == 0u) return;
    const float b0 = round_bf16(s0);
    const float b2 = round_bf16(s2);
    while (km != 0u) {
        const int k = __ffs(km) - 1;
        km &= km - 1u;
        const float wt = swts[n * k_topk + k];
        acc0 = __fadd_rn(acc0, __fmul_rn(wt, b0));
        acc2 = __fadd_rn(acc2, __fmul_rn(wt, b2));
    }
}

template <int k_fmt, l2::Evict E, int kH = k_h, int kI = k_i>
__device__ __forceinline__ void load_down_weights_16(
    int e, int tile, int g, int c, uint64_t wpol, const uint8_t* w, const uint8_t* ws,
    const float* wfactor, FastWeights<k_fmt>& fw) {
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(kI);
    constexpr int k_sb = FastLayout<k_fmt>::scale_bytes(kI);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * k_tile + g;
    const std::size_t row1 = row0 + 8;
    fw.r0 = load_fast_chunk<k_fmt, E>(w + row0 * k_cb, ws + row0 * k_sb, c, wpol);
    fw.r1 = load_fast_chunk<k_fmt, E>(w + row1 * k_cb, ws + row1 * k_sb, c, wpol);
    fw.factor = (k_fmt == 0) ? wfactor[e] : 1.0f;
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused_compact_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ uint16_t yslot[k_max_m][k_topk][k_tile];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    for (int i = static_cast<int>(threadIdx.x); i < nslots * k_tile;
         i += static_cast<int>(blockDim.x)) {
        (&yslot[0][0][0])[i] = 0u;
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt;
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp < 2) {
            const int r = (warp << 5) | lane;
            const int hi = r >> 5;
            const int rr = r & 31;
            const int p = rr >> 2;
            const int t2 = rr & 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
                s0 += part[buf][j][rr][hi ? 2 : 0];
                s1 += part[buf][j][rr][hi ? 3 : 1];
            }
            const int row_out = p + (hi ? 8 : 0);
            auto scatter_slot = [&](int n, float val) {
                if (n >= m) return;
                uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
                if (km == 0u) return;
                const uint16_t vb = f32_to_bf16_bits(val);
                while (km != 0u) {
                    const int kk = __ffs(km) - 1;
                    km &= km - 1;
                    yslot[n][kk][row_out] = vb;
                }
            };
            scatter_slot(2 * t2, s0);
            scatter_slot(2 * t2 + 1, s1);
        }
    }
    __syncthreads();

    const int total_out = m * k_tile;
    if (threadIdx.x < total_out) {
        const int mm = threadIdx.x >> 4;
        const int col = threadIdx.x & 15;
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < k_topk; ++kk) {
            s = fmaf(swts[mm * k_topk + kk], bf16_bits_to_f32(yslot[mm][kk][col]), s);
        }
        sbuf[mm][col] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue_m1(int ch, float s0,
                                                       const float* __restrict__ conv_w,
                                                       float* __restrict__ conv_state,
                                                       float* __restrict__ out,
                                                       float* __restrict__ conv_hist) {
    if (conv_w == nullptr) {
        out[ch] = s0;
        return;
    }
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float e0 = load_rw_f32(conv_state + ch);
    const float e1 = load_rw_f32(conv_state + kH + ch);
    const float e2 = load_rw_f32(conv_state + 2 * kH + ch);
    out[ch] = conv4_residual(cw, e0, e1, e2, s0);
    if (conv_hist != nullptr) conv_hist[ch] = s0;
    conv_state[ch] = e1;
    conv_state[kH + ch] = e2;
    conv_state[2 * kH + ch] = s0;
}

__device__ __forceinline__ float dot_lut_word(uint32_t w, const Nvfp4Lut& lut,
                                              const uint32_t* x, float acc) {
    uint32_t o[4];
    lut_word(w, lut, o);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc = fmaf(__uint_as_float(o[k] << 16), __uint_as_float(x[k] << 16), acc);
        acc = fmaf(__uint_as_float(o[k] & 0xFFFF0000u), __uint_as_float(x[k] & 0xFFFF0000u), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_mxfp8_chunk(const FastChunk<1>& ch,
                                                 const uint32_t (&xv)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
        acc = fmaf(lo.x, __uint_as_float(xv[2 * w + 0] << 16), acc);
        acc = fmaf(lo.y, __uint_as_float(xv[2 * w + 0] & 0xFFFF0000u), acc);
        acc = fmaf(hi.x, __uint_as_float(xv[2 * w + 1] << 16), acc);
        acc = fmaf(hi.y, __uint_as_float(xv[2 * w + 1] & 0xFFFF0000u), acc);
    }
    return acc * e8m0_to_f32(ch.s);
}

__device__ __forceinline__ float dot_lut_word_u4(uint32_t w, const Nvfp4Lut& lut,
                                                 const uint16_t* xptr, float acc) {
    uint32_t o[4];
    lut_word(w, lut, o);
    const uint4 xv = load_ro_u4(xptr);
    acc = fmaf(__uint_as_float(o[0] << 16), __uint_as_float(xv.x << 16), acc);
    acc = fmaf(__uint_as_float(o[0] & 0xFFFF0000u), __uint_as_float(xv.x & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(o[1] << 16), __uint_as_float(xv.y << 16), acc);
    acc = fmaf(__uint_as_float(o[1] & 0xFFFF0000u), __uint_as_float(xv.y & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(o[2] << 16), __uint_as_float(xv.z << 16), acc);
    acc = fmaf(__uint_as_float(o[2] & 0xFFFF0000u), __uint_as_float(xv.z & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(o[3] << 16), __uint_as_float(xv.w << 16), acc);
    acc = fmaf(__uint_as_float(o[3] & 0xFFFF0000u), __uint_as_float(xv.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot_nvfp4_chunk_fast(uint4 q, uint16_t s16, float factor,
                                                      const uint16_t* xptr) {
    const float2 sf = fp8x::e4m3x2_to_f32x2(s16);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, factor);
    float acc0 = dot_lut_word_u4(q.x, tlo, xptr + 0, 0.0f);
    acc0 = dot_lut_word_u4(q.y, tlo, xptr + 8, acc0);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, factor);
    float acc1 = dot_lut_word_u4(q.z, thi, xptr + 16, 0.0f);
    acc1 = dot_lut_word_u4(q.w, thi, xptr + 24, acc1);
    return acc0 + acc1;
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_nvfp4_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          const float* __restrict__ wfactor,
                                          uint16_t* __restrict__ out) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<0>::code_bytes(kH);
    constexpr int k_sb = FastLayout<0>::scale_bytes(kH);
    constexpr int k_chunks = kH / 32;
    constexpr int k_sc_u4 = (2 * k_sb) / 16;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];

    const int exp_slot = static_cast<int>(threadIdx.x) >> 4;
    const int hl = static_cast<int>(threadIdx.x) & 15;
    const int col0 = static_cast<int>(blockIdx.x) * 2;
    const uint64_t wpol = l2::policy<E>();

    uint16_t ob0 = 0u;
    uint16_t ob1 = 0u;
    const int e = load_ro_i32(idx + exp_slot);
    if (e < 0) {
        pdl_wait();
        pdl_trigger();
    } else {
        const float factor = load_ro_f32(wfactor + e);
        const std::size_t row_base = static_cast<std::size_t>(e) * (2 * kI) + 2 * col0;
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint8_t* wbase = w + (row_base + 2 * p) * k_cb;
            const uint8_t* sbase = ws + (row_base + 2 * p) * k_sb;
            sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
            if (hl < 2) {
                sc_sh[exp_slot][16 + hl] = l2::ld_stream_256b<E>(sbase + 16 * (16 + hl), wpol);
            }
            __syncwarp(lane_group_mask<16>());
            float ag = 0.0f;
            float au = 0.0f;
#pragma unroll
            for (int base = 0; base < 9; base += 3) {
                uint4 qv[3];
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (base + b) + hl), wpol);
                }
                if (p == 0 && base == 0) pdl_wait();
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const int s = base + b;
                    const int ic = 16 * s + hl;
                    const bool is_up = (s > 4) || (s == 4 && hl >= 8);
                    const int c_idx = is_up ? (ic - k_chunks) : ic;
                    const float d = dot_nvfp4_chunk_fast(qv[b], sc16[ic], factor, x + 32 * c_idx);
                    if (!is_up) ag += d;
                    else au += d;
                }
            }
            const uint32_t hmask = lane_group_mask<16>();
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                ag += __shfl_xor_sync(hmask, ag, off);
                au += __shfl_xor_sync(hmask, au, off);
            }
            if (p == 1) pdl_trigger();
            if (hl == 0) {
                const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
                if (p == 0) ob0 = bits;
                else ob1 = bits;
            }
            if (p == 0) __syncwarp(hmask);
        }
    }
    if (hl == 0) {
        out[static_cast<std::size_t>(exp_slot) * kI + col0] = ob0;
        out[static_cast<std::size_t>(exp_slot) * kI + col0 + 1] = ob1;
    }
}

__device__ __forceinline__ float dot_nvfp4_chunk_u4(uint4 q, uint16_t s16, float factor,
                                                    const uint16_t* xptr) {
    return dot_nvfp4_chunk_fast(q, s16, factor, xptr);
}

template <int k_rows, int k_stride = k_rows, int kH = k_h>
__device__ __forceinline__ void finish_down_m1_ybuf(int tile, const float (&ybuf)[k_topk][k_stride],
                                                    const float* wts, const float* conv_w,
                                                    float* conv_state, float* out,
                                                    float* conv_hist) {
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows) {
        const int r = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < k_topk; ++u) {
            s = __fadd_rn(s, __fmul_rn(load_ro_f32(wts + u), ybuf[u][r]));
        }
        apply_down_epilogue_m1<kH>(tile * k_rows + r, round_bf16(s), conv_w, conv_state, out,
                                   conv_hist);
    }
}

template <int kH, int kI, l2::Evict E, bool Pipe>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream4_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<0>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<0>::scale_bytes(k_k);
    constexpr int k_chunks = k_k / 32;
    constexpr int k_rows = 4;
    constexpr int k_steps = (k_rows * k_chunks) / 16;
    constexpr int k_sc_u4 = (k_rows * k_sb) / 16;
    constexpr int k_batch = (k_steps % 3 == 0) ? 3 : 2;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = (static_cast<int>(threadIdx.x) & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    const int e = load_ro_i32(idx + exp_slot);
    if (e < 0) {
        pdl_wait();
        if (hl == 0) {
#pragma unroll
            for (int r = 0; r < k_rows; ++r) ybuf[exp_slot][r] = 0.0f;
        }
    } else {
        const float factor = load_ro_f32(wfactor + e);
        const std::size_t row_base =
            static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * k_rows;
        const uint8_t* wbase = w + row_base * k_cb;
        const uint8_t* sbase = ws + row_base * k_sb;
        const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;

        if (hl < k_sc_u4) {
            sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
        }
        if constexpr (k_sc_u4 > 16) {
            if (hl < k_sc_u4 - 16) {
                sc_sh[exp_slot][16 + hl] = l2::ld_stream_256b<E>(sbase + 16 * (16 + hl), wpol);
            }
        }

        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);
        if constexpr (k_chunks == 16) {
            __syncwarp(hmask);
            pdl_wait();
#pragma unroll 1
            for (int r = 0; r < k_rows; ++r) {
                const uint4 q = l2::ld_stream_256b<E>(wbase + 16 * (16 * r + hl), wpol);
                float a = dot_nvfp4_chunk_u4(q, sc16[16 * r + hl], factor, xrow + 32 * hl);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) a += __shfl_xor_sync(hmask, a, off);
                if (hl == 0) ybuf[exp_slot][r] = round_bf16(a);
            }
        } else {
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            auto accum_chunk = [&](int s, uint4 q) {
                const int ic = 16 * s + hl;
                const int r_lo = (16 * s) / k_chunks;
                const int split_lane = (r_lo + 1) * k_chunks - 16 * s;
                const int c_idx = (split_lane >= 16)
                                      ? (ic - r_lo * k_chunks)
                                      : (hl < split_lane ? (ic - r_lo * k_chunks) : (hl - split_lane));
                const float d = dot_nvfp4_chunk_u4(q, sc16[ic], factor, xrow + 32 * c_idx);
                const int r = (split_lane >= 16 || hl < split_lane) ? r_lo : (r_lo + 1);
                if (r == 0) a0 += d;
                else if (r == 1) a1 += d;
                else if (r == 2) a2 += d;
                else a3 += d;
            };

            if constexpr (Pipe) {
                uint4 ring[k_batch];
#pragma unroll
                for (int s = 0; s < k_batch; ++s) {
                    ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
                }
                __syncwarp(hmask);
                pdl_wait();
#pragma unroll
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = ring[s % k_batch];
                    if (s + k_batch < k_steps) {
                        ring[s % k_batch] =
                            l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + k_batch) + hl), wpol);
                    }
                    accum_chunk(s, q);
                }
            } else {
                __syncwarp(hmask);
#pragma unroll
                for (int base = 0; base < k_steps; base += k_batch) {
                    uint4 qv[k_batch];
#pragma unroll
                    for (int b = 0; b < k_batch; ++b) {
                        qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (base + b) + hl), wpol);
                    }
                    if (base == 0) pdl_wait();
#pragma unroll
                    for (int b = 0; b < k_batch; ++b) accum_chunk(base + b, qv[b]);
                }
            }

#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(hmask, a0, off);
                a1 += __shfl_xor_sync(hmask, a1, off);
                a2 += __shfl_xor_sync(hmask, a2, off);
                a3 += __shfl_xor_sync(hmask, a3, off);
            }
            if (hl == 0) {
                ybuf[exp_slot][0] = round_bf16(a0);
                ybuf[exp_slot][1] = round_bf16(a1);
                ybuf[exp_slot][2] = round_bf16(a2);
                ybuf[exp_slot][3] = round_bf16(a3);
            }
        }
    }
    finish_down_m1_ybuf<k_rows, k_rows, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(k_topk * 32, 4)
moe_down_m1_warp_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist) {
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_steps = kI / 128;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);

    __shared__ float ybuf[k_topk][9];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    if (e < 0) {
        pdl_wait();
        if (t == 0) ybuf[warp][g] = 0.0f;
    } else {
        const std::size_t row =
            static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * 8 + g;
        const uint8_t* wrow = w + row * k_cb;
        const uint8_t* srow = ws + row * k_sb;
        const uint16_t* xrow = act + static_cast<std::size_t>(warp) * k_k;

        FastChunk<1> nxt = load_fast_chunk<1, E>(wrow, srow, t, wpol);
        pdl_wait();

        float acc = 0.0f;
#pragma unroll 1
        for (int step = 0; step < k_steps; ++step) {
            const FastChunk<1> cur = nxt;
            const int c = 4 * step + t;
            if (step + 1 < k_steps) {
                nxt = load_fast_chunk<1, E>(wrow, srow, c + 4, wpol);
            }
            uint32_t xv[16];
            load_x_chunk(xrow + 32 * c, xv);
            acc += dot_mxfp8_chunk(cur, xv);
        }

        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (t == 0) ybuf[warp][g] = round_bf16(acc);
    }
    finish_down_m1_ybuf<8, 9, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

__device__ __forceinline__ float dot_mxfp8_u4_bf16(uint4 q, uint8_t s8, const uint16_t* xptr) {
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    const uint4 x0 = load_ro_u4(xptr);
    const uint4 x1 = load_ro_u4(xptr + 8);
    const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#if __CUDA_ARCH__ >= 890
        const float2 f0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 f1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
        acc = fmaf(f0.x, __uint_as_float(xv[2 * w + 0] << 16), acc);
        acc = fmaf(f0.y, __uint_as_float(xv[2 * w + 0] & 0xFFFF0000u), acc);
        acc = fmaf(f1.x, __uint_as_float(xv[2 * w + 1] << 16), acc);
        acc = fmaf(f1.y, __uint_as_float(xv[2 * w + 1] & 0xFFFF0000u), acc);
#else
        const uint32_t b0 = fp8x::e4m3x2_to_bf16x2(words[w] & 0xFFFFu);
        const uint32_t b1 = fp8x::e4m3x2_to_bf16x2(words[w] >> 16);
        acc = fmaf(__uint_as_float(b0 << 16), __uint_as_float(xv[2 * w + 0] << 16), acc);
        acc = fmaf(__uint_as_float(b0 & 0xFFFF0000u), __uint_as_float(xv[2 * w + 0] & 0xFFFF0000u),
                   acc);
        acc = fmaf(__uint_as_float(b1 << 16), __uint_as_float(xv[2 * w + 1] << 16), acc);
        acc = fmaf(__uint_as_float(b1 & 0xFFFF0000u), __uint_as_float(xv[2 * w + 1] & 0xFFFF0000u),
                   acc);
#endif
    }
    return acc * e8m0_to_f32(s8);
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream2_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_rows = 2;

    __shared__ alignas(4) uint8_t sc_sh[k_topk][k_rows * k_sb];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = (static_cast<int>(threadIdx.x) & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    const int e = load_ro_i32(idx + exp_slot);
    if (e < 0) {
        pdl_wait();
        if (hl == 0) {
            ybuf[exp_slot][0] = 0.0f;
            ybuf[exp_slot][1] = 0.0f;
        }
    } else {
        const std::size_t row_base =
            static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * k_rows;
        const uint8_t* wbase = w + row_base * k_cb;
        const uint8_t* sbase = ws + row_base * k_sb;
        const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;

        auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[exp_slot]);
        const auto* sb_u32 = reinterpret_cast<const uint32_t*>(sbase);
        sc_u32[hl] = __ldg(sb_u32 + hl);
        if (hl < 2) sc_u32[16 + hl] = __ldg(sb_u32 + 16 + hl);

        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);
        pdl_wait();

        float a0 = 0.0f;
        float a1 = 0.0f;

#pragma unroll
        for (int s = 0; s < 9; ++s) {
            const uint4 q = ring[s % 3];
            if (s + 3 < 9) {
                ring[s % 3] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
            }
            const int iu = 16 * s + hl;
            const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
            const int u_in_row = is_r1 ? (iu - k_u4_row) : iu;
            const float d = dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu >> 1], xrow + 16 * u_in_row);
            if (!is_r1) a0 += d;
            else a1 += d;
        }

#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(hmask, a0, off);
            a1 += __shfl_xor_sync(hmask, a1, off);
        }
        if (hl == 0) {
            ybuf[exp_slot][0] = round_bf16(a0);
            ybuf[exp_slot][1] = round_bf16(a1);
        }
    }
    finish_down_m1_ybuf<k_rows>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused16_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                               const float* __restrict__ wts, const uint8_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                               int m, const float* __restrict__ conv_w,
                               float* __restrict__ conv_state, float* __restrict__ out,
                               float* __restrict__ conv_hist,
                               const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt{};
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[buf][j][lane][v];
            }
            accum_weighted_mask2(mask, n0, m, s[0], s[2], swts, acc0, acc2);
            accum_weighted_mask2(mask, n1, m, s[1], s[3], swts, acc1, acc3);
        }
    }
    pdl_trigger();
    if (warp != 0) return;

    if (n0 < m) {
        sbuf[n0][g] = round_bf16(acc0);
        sbuf[n0][g + 8] = round_bf16(acc2);
    }
    if (n1 < m) {
        sbuf[n1][g] = round_bf16(acc1);
        sbuf[n1][g + 8] = round_bf16(acc3);
    }
    __syncwarp();
    apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_streamk, l2::Evict E,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_16_4wred_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w,
                         const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         float* __restrict__ scratch, uint32_t* __restrict__ arrived,
                         int max_sharers, const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][4][D::k_split_warps][32];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int sched[6];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    const int my_n = 2 * t + (warp & 1);
    const int my_r = g + ((warp & 2) ? 8 : 0);

    if constexpr (k_streamk) {
        if (u_count == 0) {
            pdl_wait();
            const int bid = static_cast<int>(blockIdx.x);
            if (bid < D::k_down_tiles) {
                if (warp < 4 && my_n < m) sbuf[my_n][my_r] = 0.0f;
                __syncthreads();
                if (warp == 0) {
                    apply_down_epilogue<16, Tree, kH>(bid, m, sbuf, conv_w, conv_state, out,
                                                      conv_hist, tree_mask);
                }
            }
            return;
        }
        if (threadIdx.x == 0) {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int bid = static_cast<int>(blockIdx.x);
            const int wb = (bid * total_work) / grid_n;
            const int we = ((bid + 1) * total_work) / grid_n;
            if (wb >= we) {
                sched[0] = 0;
            } else {
                const int t0 = wb / u_count;
                const int u0 = wb - t0 * u_count;
                const int t0_end = (t0 + 1) * u_count;
                if (we <= t0_end) {
                    sched[0] = 1;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u0 + (we - wb);
                } else {
                    sched[0] = 2;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u_count;
                    sched[4] = t0 + 1;
                    sched[5] = we - t0_end;
                }
            }
        }
        __syncthreads();
    } else {
        (void)scratch;
        (void)arrived;
        (void)max_sharers;
    }

    const int n_phases = k_streamk ? sched[0] : 1;
    pdl_wait();

    for (int ph = 0; ph < n_phases; ++ph) {
        const int tile =
            k_streamk ? (ph == 0 ? sched[1] : sched[4]) : static_cast<int>(blockIdx.x);
        const int u_start = k_streamk ? (ph == 0 ? sched[2] : 0) : 0;
        const int u_stop = k_streamk ? (ph == 0 ? sched[3] : sched[5]) : u_count;

        auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
            load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
        };

        FastWeights<k_fmt> nxt{};
        if (u_start < u_stop) load_w(u_start, nxt);

        float acc = 0.0f;
#pragma unroll 1
        for (int u = u_start; u < u_stop; ++u) {
            const FastWeights<k_fmt> cur = nxt;
            if (u + 1 < u_stop) load_w(u + 1, nxt);
            const uint64_t mask = umask[u];
            const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_fast_weights<k_fmt>(cur, xrow, c, d);
            const int buf = u & 1;
            part[buf][0][warp][lane] = d[0];
            part[buf][1][warp][lane] = d[1];
            part[buf][2][warp][lane] = d[2];
            part[buf][3][warp][lane] = d[3];
            __syncthreads();
            if (warp < 4 && my_n < m) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * my_n)) & 0xFFu);
                if (km != 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < D::k_split_warps; ++j) s += part[buf][warp][j][lane];
                    const float b = round_bf16(s);
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        acc = __fadd_rn(acc, __fmul_rn(swts[my_n * k_topk + k], b));
                    }
                }
            }
        }

        if constexpr (!k_streamk) {
            pdl_trigger();
            if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
            __syncthreads();
            if (warp == 0) apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
        } else {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int tw0 = tile * u_count;
            const int tw1 = tw0 + u_count - 1;
            const int b0 = (tw0 * grid_n + grid_n - 1) / total_work;
            const int b1 = (tw1 * grid_n + grid_n - 1) / total_work;
            const int n_sharers = b1 - b0 + 1;
            bool do_epi = false;
            if (n_sharers == 1) {
                if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
                __syncthreads();
                do_epi = (warp == 0);
            } else {
                const int slot = static_cast<int>(blockIdx.x) - b0;
                const int stride = m * k_tile;
                if (warp < 4 && my_n < m) {
                    scratch[static_cast<std::size_t>(tile * max_sharers + slot) * stride +
                            my_n * k_tile + my_r] = acc;
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    last = atomicAdd(&arrived[tile], 1u) == static_cast<uint32_t>(n_sharers - 1);
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    if (threadIdx.x == 0) arrived[tile] = 0u;
                    if (warp == 0) {
                        for (int i = lane; i < stride; i += 32) {
                            const int r = i & 15;
                            const int n = i >> 4;
                            float s = 0.0f;
                            for (int sh = 0; sh < n_sharers; ++sh) {
                                s = __fadd_rn(
                                    s, __ldcg(&scratch[static_cast<std::size_t>(tile * max_sharers +
                                                                                sh) *
                                                           stride +
                                                       i]));
                            }
                            sbuf[n][r] = round_bf16(s);
                        }
                        __syncwarp();
                        do_epi = true;
                    }
                }
            }
            if (do_epi) {
                apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                                  tree_mask);
            }
            if (ph + 1 < n_phases) __syncthreads();
        }
    }
}

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <class Fn>
inline void dispatch_evict(bool evict_first, Fn&& fn) {
    if (evict_first) fn(std::integral_constant<l2::Evict, l2::Evict::first>{});
    else fn(std::integral_constant<l2::Evict, l2::Evict::none>{});
}

template <class Fn>
inline void dispatch_expert_format(weights::ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case weights::ExpertFormat::nvfp4:  fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::nvfp4>{}); return;
        case weights::ExpertFormat::mxfp8:  fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::mxfp8>{}); return;
        case weights::ExpertFormat::bf16:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::bf16>{}); return;
        case weights::ExpertFormat::fp8:    fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::fp8>{}); return;
        case weights::ExpertFormat::int8:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::int8>{}); return;
        case weights::ExpertFormat::q4_0:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q4_0>{}); return;
        case weights::ExpertFormat::q5_0:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q5_0>{}); return;
        case weights::ExpertFormat::q8_0:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q8_0>{}); return;
        case weights::ExpertFormat::q4_k:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q4_k>{}); return;
        case weights::ExpertFormat::q5_k:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q5_k>{}); return;
        case weights::ExpertFormat::q6_k:   fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::q6_k>{}); return;
        case weights::ExpertFormat::iq4_nl: fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::iq4_nl>{}); return;
        case weights::ExpertFormat::iq4_xs: fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::iq4_xs>{}); return;
        case weights::ExpertFormat::mxfp4:  fn(std::integral_constant<weights::ExpertFormat, weights::ExpertFormat::mxfp4>{}); return;
    }
    SEPPIA_UNREACHABLE();
}

// 4 nibbles in low 4 bits of each byte -> 4 signed int8 kvalues_iq4nl via two prmt LUTs + blend.
__device__ __forceinline__ int32_t iq4nl_decode4_nibbles(uint32_t nibs) {
    constexpr uint32_t k_lut0 = 0xBFAD9881u;
    constexpr uint32_t k_lut1 = 0xF6EADDCFu;
    constexpr uint32_t k_lut2 = 0x26190D01u;
    constexpr uint32_t k_lut3 = 0x71594535u;
    const uint32_t sel = prmt(nibs | (nibs >> 4), 0u, 0x4420u);
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t lo8 = prmt(k_lut0, k_lut1, sel7);
    const uint32_t hi8 = prmt(k_lut2, k_lut3, sel7);
    const uint32_t hi_mask = prmt(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return static_cast<int32_t>((lo8 & ~hi_mask) | (hi8 & hi_mask));
}

template <bool kNeed, int kRows, int kBlocks>
struct Q8SumBuf {
    int16_t v[kRows][kBlocks];
};

template <int kRows, int kBlocks>
struct Q8SumBuf<false, kRows, kBlocks> {
    int16_t v[1][1];
};

template <int kThreads, int kMaxRows, int kCols, bool kNeedSum>
__device__ __forceinline__ void quantize_q8_1_coop(
    const uint16_t* __restrict__ src, int rows, int32_t (&q_qs)[kMaxRows][kCols / 32][8],
    float (&q_d)[kMaxRows][kCols / 32], Q8SumBuf<kNeedSum, kMaxRows, kCols / 32>& q_sum) {
    constexpr int k_blocks = kCols / 32;
    constexpr int k_groups = kThreads >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    const int total = rows * k_blocks;
    for (int bi = grp; bi < total; bi += k_groups) {
        const int r = bi / k_blocks;
        const int b = bi - r * k_blocks;
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        q_qs[r][b][2 * t + 0] = q0;
        q_qs[r][b][2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) q_sum.v[r][b] = static_cast<int16_t>(sq);
        }
        if (t == 0) q_d[r][b] = d;
    }
}

template <weights::ExpertFormat k_fmt>
struct Sb256Lane;

template <>
struct Sb256Lane<weights::ExpertFormat::iq4_xs> {
    int32_t w0[8];
    int32_t w1[8];
    float dl0;
    float dl1;
};

template <>
struct Sb256Lane<weights::ExpertFormat::q4_k> {
    uint4 ql0;
    uint4 ql1;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <weights::ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Lane<k_fmt> load_sb256_lane(const uint8_t* row_ptr, int sb, int g,
                                                            int sb_base_lane, uint64_t pol) {
    Sb256Lane<k_fmt> out{};
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        uint32_t hdr0 = 0u;
        uint32_t hdr1 = 0u;
        if (g == 0) {
            hdr0 = ld_u32_hinted<E>(blk, pol);
            hdr1 = ld_u32_hinted<E>(blk + 4, pol);
        }
        hdr0 = __shfl_sync(0xFFFFFFFFu, hdr0, sb_base_lane);
        hdr1 = __shfl_sync(0xFFFFFFFFu, hdr1, sb_base_lane);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr0 & 0xFFFFu));
        const uint32_t sh = hdr0 >> 16;
        const uint32_t sl_b = (hdr1 >> (8 * g)) & 0xFFu;
        const int ls0 = static_cast<int>((sl_b & 0x0Fu) | (((sh >> (4 * g)) & 3u) << 4));
        const int ls1 = static_cast<int>((sl_b >> 4) | (((sh >> (4 * g + 2)) & 3u) << 4));
        out.dl0 = d * static_cast<float>(ls0 - 32);
        out.dl1 = d * static_cast<float>(ls1 - 32);

        const uint8_t* qp = blk + 8 + 32 * g;
        const uint2 a0 = ld_stream_u2<E>(qp + 0, pol);
        const uint2 a1 = ld_stream_u2<E>(qp + 8, pol);
        const uint2 b0 = ld_stream_u2<E>(qp + 16, pol);
        const uint2 b1 = ld_stream_u2<E>(qp + 24, pol);
        const uint32_t qa[4] = {a0.x, a0.y, a1.x, a1.y};
        const uint32_t qb[4] = {b0.x, b0.y, b1.x, b1.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.w0[j] = iq4nl_decode4_nibbles(qa[j] & 0x0F0F0F0Fu);
            out.w0[j + 4] = iq4nl_decode4_nibbles((qa[j] >> 4) & 0x0F0F0F0Fu);
            out.w1[j] = iq4nl_decode4_nibbles(qb[j] & 0x0F0F0F0Fu);
            out.w1[j + 4] = iq4nl_decode4_nibbles((qb[j] >> 4) & 0x0F0F0F0Fu);
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        if (g == 0) hdr = l2::ld_stream_256b<E>(blk, pol);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base_lane);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base_lane);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base_lane);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base_lane);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
        if (g < 2) {
            const int sh = 16 * g;
            sc0 = (hdr.y >> sh) & 63u;
            sc1 = (hdr.y >> (sh + 8)) & 63u;
            m0 = (hdr.z >> sh) & 63u;
            m1 = (hdr.z >> (sh + 8)) & 63u;
        } else {
            const int sh = 16 * (g - 2);
            sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
            sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
            m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
            m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
        }
        out.d0 = dm.x * static_cast<float>(sc0);
        out.d1 = dm.x * static_cast<float>(sc1);
        out.mn0 = dm.y * static_cast<float>(m0);
        out.mn1 = dm.y * static_cast<float>(m1);
        out.ql0 = l2::ld_stream_256b<E>(blk + 16 + 32 * g, pol);
        out.ql1 = l2::ld_stream_256b<E>(blk + 32 + 32 * g, pol);
    }
    return out;
}

template <weights::ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_q8(const Sb256Lane<k_fmt>& w, int b0, int b1,
                                              const int32_t (&x_qs)[kBlocks][8],
                                              const float (&x_d)[kBlocks],
                                              const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    int s0 = 0;
    int s1 = 0;
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        (void)x_sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
        }
        return fmaf(w.dl0 * x_d[b0], static_cast<float>(s0),
                    (w.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else {
        const uint32_t qv[8] = {w.ql0.x, w.ql0.y, w.ql0.z, w.ql0.w,
                                w.ql1.x, w.ql1.y, w.ql1.z, w.ql1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][j], s1);
        }
        const float t0 =
            x_d[b0] * fmaf(w.d0, static_cast<float>(s0), -w.mn0 * static_cast<float>(x_sum[b0]));
        const float t1 =
            x_d[b1] * fmaf(w.d1, static_cast<float>(s1), -w.mn1 * static_cast<float>(x_sum[b1]));
        return t0 + t1;
    }
}

template <weights::ExpertFormat k_fmt>
struct Sb256Raw4L;

template <>
struct Sb256Raw4L<weights::ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<weights::ExpertFormat::q4_k> {
    uint4 hdr;
    uint2 q[4];
};

template <weights::ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw4L<k_fmt> load_sb256_raw_4l(const uint8_t* row_ptr, int sb,
                                                               int g, uint64_t pol) {
    Sb256Raw4L<k_fmt> raw{};
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (g == 0) raw.hdr = ld_stream_u2<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = ld_stream_u2<E>(blk + 8 + 32 * s + 8 * g, pol);
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        if (g == 0) raw.hdr = l2::ld_stream_256b<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = ld_stream_u2<E>(blk + 16 + 32 * s + 8 * g, pol);
        }
    }
    return raw;
}

template <weights::ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_4l_smem(
    const Sb256Raw4L<k_fmt>& raw, int sb, int g, int sb_base,
    const int32_t (&x_qs)[kBlocks][8], const float (&x_d)[kBlocks],
    const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        (void)x_sum;
        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, raw.hdr.x, sb_base);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, raw.hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hx & 0xFFFFu));
        const uint32_t sh = hx >> 16;
        const int h = (g & 1) * 2;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ib = 2 * s + (g >> 1);
            const int b = sb * 8 + ib;
            const int ls = static_cast<int>(((hy >> (4 * ib)) & 0x0Fu) |
                                            (((sh >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint2 qv = raw.q[s];
            int dp = __dp4a(iq4nl_decode4_nibbles(qv.x & 0x0F0F0F0Fu), x_qs[b][h + 0], 0);
            dp = __dp4a(iq4nl_decode4_nibbles(qv.y & 0x0F0F0F0Fu), x_qs[b][h + 1], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.x >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 4], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.y >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 5], dp);
            acc = fmaf(dl * x_d[b], static_cast<float>(dp), acc);
        }
        return acc;
    } else {
        uint4 hdr = raw.hdr;
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
            if (s < 2) {
                const int sh = 16 * s;
                sc0 = (hdr.y >> sh) & 63u;
                sc1 = (hdr.y >> (sh + 8)) & 63u;
                m0 = (hdr.z >> sh) & 63u;
                m1 = (hdr.z >> (sh + 8)) & 63u;
            } else {
                const int sh = 16 * (s - 2);
                sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
                sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
                m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
                m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
            }
            const int b0 = sb * 8 + 2 * s;
            const int b1 = b0 + 1;
            const uint2 qv = raw.q[s];
            int s0 = __dp4a(static_cast<int32_t>(qv.x & 0x0F0F0F0Fu), x_qs[b0][2 * g + 0], 0);
            s0 = __dp4a(static_cast<int32_t>(qv.y & 0x0F0F0F0Fu), x_qs[b0][2 * g + 1], s0);
            int s1 = __dp4a(static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu), x_qs[b1][2 * g + 0], 0);
            s1 = __dp4a(static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu), x_qs[b1][2 * g + 1], s1);
            const float d0 = dm.x * static_cast<float>(sc0);
            const float d1 = dm.x * static_cast<float>(sc1);
            const float mn0 = dm.y * static_cast<float>(m0);
            const float mn1 = dm.y * static_cast<float>(m1);
            const float t0 = x_d[b0] * (g == 0 ? fmaf(d0, static_cast<float>(s0),
                                                      -mn0 * static_cast<float>(x_sum[b0]))
                                               : (d0 * static_cast<float>(s0)));
            const float t1 = x_d[b1] * (g == 0 ? fmaf(d1, static_cast<float>(s1),
                                                      -mn1 * static_cast<float>(x_sum[b1]))
                                               : (d1 * static_cast<float>(s1)));
            acc += t0 + t1;
        }
        return acc;
    }
}

template <int kH, int kI, weights::ExpertFormat k_fmt, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_q8_m1_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = 8;
    constexpr int k_pairs_per_warp = 2;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = (k_fmt == weights::ExpertFormat::q4_k);
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[1][k_blocks][8];
    __shared__ float q_d[1][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, 1, k_blocks> q_sum;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const uint64_t pol = l2::policy<E>();

    const int slot = static_cast<int>(blockIdx.y);
    const int e = load_ro_i32(idx + slot);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * k_pairs_per_warp) +
                     warp * k_pairs_per_warp;
    if (e < 0) {
        pdl_wait();
        pdl_trigger();
        if (lane == 0) {
            out[static_cast<std::size_t>(slot) * kI + col0] = 0u;
            out[static_cast<std::size_t>(slot) * kI + col0 + 1] = 0u;
        }
        return;
    }
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t gr0 = k_split ? (ebase + col0) : (ebase + 2 * col0);
    const std::size_t ur0 = k_split ? (ebase + kI + col0) : (ebase + 2 * col0 + 1);
    const std::size_t gr1 = k_split ? (ebase + col0 + 1) : (ebase + 2 * (col0 + 1));
    const std::size_t ur1 = k_split ? (ebase + kI + col0 + 1) : (ebase + 2 * (col0 + 1) + 1);

    const Sb256Raw4L<k_fmt> r0 = load_sb256_raw_4l<k_fmt, E>(w + gr0 * k_rb, sb, g, pol);

    pdl_wait();
    quantize_q8_1_coop<256, 1, kH, k_need_sum>(x, 1, q_qs, q_d, q_sum);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    const float dg0 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r0, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    const float du0 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r1, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    if (lane == 0) {
        out[static_cast<std::size_t>(slot) * kI + col0] =
            f32_to_bf16_bits(swiglu_act<k_softcap>(dg0, du0));
    }
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    const float dg1 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r2, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    const float du1 = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
        r3, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
    pdl_trigger();
    if (lane == 0) {
        out[static_cast<std::size_t>(slot) * kI + col0 + 1] =
            f32_to_bf16_bits(swiglu_act<k_softcap>(dg1, du1));
    }
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_q8_multi_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                            const uint8_t* __restrict__ w, int m, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = 8;
    constexpr int k_pairs_per_warp = 2;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = (k_fmt == weights::ExpertFormat::q4_k);
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[k_max_m][k_blocks][8];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_m, k_blocks> q_sum;
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int tok_id[k_max_m];
    __shared__ uint8_t tok_km[k_max_m];
    __shared__ int ntok;
    __shared__ float s_gate[k_warps][k_max_m];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
        if (lane == 0) {
            const int u = static_cast<int>(blockIdx.y);
            int nt = 0;
            if (u < nuniq) {
                const uint64_t mask = umask[u];
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) {
                    const uint32_t km =
                        mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
                    if (km != 0u) {
                        tok_id[nt] = mi;
                        tok_km[nt] = static_cast<uint8_t>(km);
                        ++nt;
                    }
                }
            }
            ntok = nt;
        }
    }
    __syncthreads();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= nuniq) return;

    const int nt = ntok;
    const int e = uexp[u];
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * k_pairs_per_warp) +
                     warp * k_pairs_per_warp;
    const std::size_t gr0 = k_split ? (ebase + col0) : (ebase + 2 * col0);
    const std::size_t ur0 = k_split ? (ebase + kI + col0) : (ebase + 2 * col0 + 1);
    const std::size_t gr1 = k_split ? (ebase + col0 + 1) : (ebase + 2 * (col0 + 1));
    const std::size_t ur1 = k_split ? (ebase + kI + col0 + 1) : (ebase + 2 * (col0 + 1) + 1);

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = nt * k_blocks;
        for (int bi = grp; bi < total; bi += 64) {
            const int ti = bi / k_blocks;
            const int b = bi - ti * k_blocks;
            const int mi = tok_id[ti];
            const uint4 v = load_ro_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
            __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                        __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
            vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                     __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
            const float2 fm = __bfloat1622float2(vm);
            float amax = fmaxf(fm.x, fm.y);
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
            const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
            q_qs[ti][b][2 * t + 0] = q0;
            q_qs[ti][b][2 * t + 1] = q1;
            if constexpr (k_need_sum) {
                int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
                sq += __shfl_xor_sync(gmask, sq, 2);
                sq += __shfl_xor_sync(gmask, sq, 1);
                if (t == 0) q_sum.v[ti][b] = static_cast<int16_t>(sq);
            }
            if (t == 0) q_d[ti][b] = d;
        }
    }
    const Sb256Raw4L<k_fmt> r0 = load_sb256_raw_4l<k_fmt, E>(w + gr0 * k_rb, sb, g, pol);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    auto eval_gate = [&](const Sb256Raw4L<k_fmt>& wg) {
        for (int ti = 0; ti < nt; ++ti) {
            const float dg = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wg, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) s_gate[warp][ti] = dg;
        }
    };
    auto eval_up_store = [&](const Sb256Raw4L<k_fmt>& wu, int col) {
        for (int ti = 0; ti < nt; ++ti) {
            const float du = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wu, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) {
                const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][ti], du));
                const int mi = tok_id[ti];
                uint32_t km = static_cast<uint32_t>(tok_km[ti]);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    eval_gate(r0);
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    eval_up_store(r1, col0);
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    eval_gate(r2);
    pdl_trigger();
    eval_up_store(r3, col0 + 1);
}
struct alignas(16) Q8Block {
    int32_t qs[8];
    float d;
    int32_t sum;
    int32_t pad[2];
};
static_assert(sizeof(Q8Block) == 48 && alignof(Q8Block) == 16);

template <int kCols, bool kNeedSum>
__global__ void __launch_bounds__(64, 8)
quantize_q8_1_global_kernel(const uint16_t* __restrict__ src, int rows, Q8Block* __restrict__ dst) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    for (int b = grp; b < k_blocks; b += 16) {
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        Q8Block* blk = dst + static_cast<std::size_t>(r) * k_blocks + b;
        blk->qs[2 * t + 0] = q0;
        blk->qs[2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) blk->sum = sq;
        }
        if (t == 0) blk->d = d;
    }
    pdl_trigger();
}

template <weights::ExpertFormat k_fmt>
struct Sb256Raw8L;

template <>
struct Sb256Raw8L<weights::ExpertFormat::q4_k> {
    uint4 hdr;
    uint4 ql;
};

template <>
struct Sb256Raw8L<weights::ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q0;
    uint2 q1;
};

template <weights::ExpertFormat k_fmt>
struct Sb256Dec8L;

template <>
struct Sb256Dec8L<weights::ExpertFormat::q4_k> {
    uint4 ql;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<weights::ExpertFormat::iq4_xs> {
    int32_t w0[4];
    int32_t w1[4];
    float dl0;
    float dl1;
};

template <weights::ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw8L<k_fmt> load_sb256_raw_8l(const uint8_t* row_ptr, int sb,
                                                               int l8, uint64_t pol) {
    Sb256Raw8L<k_fmt> raw{};
    if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
        // 18 x uint4 = 288B contiguous row: 16 lanes load [0..255] (2 cache lines), 2 lanes load [256..287] (1 sector).
        const int l16 = (sb << 3) | l8;
        raw.ql = l2::ld_stream_256b<E>(row_ptr + 16 * l16, pol);
        if (l16 < 2) raw.hdr = l2::ld_stream_256b<E>(row_ptr + 256 + 16 * l16, pol);
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (l8 == 0) raw.hdr = ld_stream_u2<E>(blk, pol);
        raw.q0 = ld_stream_u2<E>(blk + 8 + 8 * l8, pol);
        raw.q1 = ld_stream_u2<E>(blk + 72 + 8 * l8, pol);
    }
    return raw;
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ Sb256Dec8L<k_fmt> decode_sb256_8l(const Sb256Raw8L<k_fmt>& raw, int l8,
                                                             int sb_base, uint32_t hmask) {
    Sb256Dec8L<k_fmt> dec{};
    if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
        const int hw_base = sb_base & ~15;
        const int sb = (sb_base >> 3) & 1;
        const int hdr_src = hw_base + (sb == 0 ? 0 : 9);
        uint4 hdr;
        hdr.x = __shfl_sync(hmask, raw.ql.x, hdr_src);
        hdr.y = __shfl_sync(hmask, raw.ql.y, hdr_src);
        hdr.z = __shfl_sync(hmask, raw.ql.z, hdr_src);
        hdr.w = __shfl_sync(hmask, raw.ql.w, hdr_src);
        const int ql_src = (sb == 0) ? (hw_base + 1 + l8)
                                     : (l8 < 6 ? (hw_base + 10 + l8) : (hw_base + l8 - 6));
        const uint4 q_a = make_uint4(__shfl_sync(hmask, raw.ql.x, ql_src),
                                     __shfl_sync(hmask, raw.ql.y, ql_src),
                                     __shfl_sync(hmask, raw.ql.z, ql_src),
                                     __shfl_sync(hmask, raw.ql.w, ql_src));
        const uint4 q_b = make_uint4(__shfl_sync(hmask, raw.hdr.x, ql_src),
                                     __shfl_sync(hmask, raw.hdr.y, ql_src),
                                     __shfl_sync(hmask, raw.hdr.z, ql_src),
                                     __shfl_sync(hmask, raw.hdr.w, ql_src));
        const bool from_tail = (sb == 1 && l8 >= 6);
        dec.ql = from_tail ? q_b : q_a;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        const int g = l8 >> 1;
        uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
        if (g < 2) {
            const int sh = 16 * g;
            sc0 = (hdr.y >> sh) & 63u;
            sc1 = (hdr.y >> (sh + 8)) & 63u;
            m0 = (hdr.z >> sh) & 63u;
            m1 = (hdr.z >> (sh + 8)) & 63u;
        } else {
            const int sh = 16 * (g - 2);
            sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
            sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
            m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
            m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
        }
        dec.d0 = dm.x * static_cast<float>(sc0);
        dec.d1 = dm.x * static_cast<float>(sc1);
        dec.mn0 = dm.y * static_cast<float>(m0);
        dec.mn1 = dm.y * static_cast<float>(m1);
    } else {
        uint2 hdr = raw.hdr;
        hdr.x = __shfl_sync(hmask, hdr.x, sb_base);
        hdr.y = __shfl_sync(hmask, hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t sh = hdr.x >> 16;
        const int ib0 = l8 >> 1;
        const int ib1 = ib0 + 4;
        const int ls0 = static_cast<int>(((hdr.y >> (4 * ib0)) & 0x0Fu) |
                                         (((sh >> (2 * ib0)) & 3u) << 4));
        const int ls1 = static_cast<int>(((hdr.y >> (4 * ib1)) & 0x0Fu) |
                                         (((sh >> (2 * ib1)) & 3u) << 4));
        dec.dl0 = d * static_cast<float>(ls0 - 32);
        dec.dl1 = d * static_cast<float>(ls1 - 32);
        dec.w0[0] = iq4nl_decode4_nibbles(raw.q0.x & 0x0F0F0F0Fu);
        dec.w0[1] = iq4nl_decode4_nibbles(raw.q0.y & 0x0F0F0F0Fu);
        dec.w0[2] = iq4nl_decode4_nibbles((raw.q0.x >> 4) & 0x0F0F0F0Fu);
        dec.w0[3] = iq4nl_decode4_nibbles((raw.q0.y >> 4) & 0x0F0F0F0Fu);
        dec.w1[0] = iq4nl_decode4_nibbles(raw.q1.x & 0x0F0F0F0Fu);
        dec.w1[1] = iq4nl_decode4_nibbles(raw.q1.y & 0x0F0F0F0Fu);
        dec.w1[2] = iq4nl_decode4_nibbles((raw.q1.x >> 4) & 0x0F0F0F0Fu);
        dec.w1[3] = iq4nl_decode4_nibbles((raw.q1.y >> 4) & 0x0F0F0F0Fu);
    }
    return dec;
}

template <weights::ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_8l_smem(
    const Sb256Dec8L<k_fmt>& dec, int sb, int l8, const int32_t (&x_qs)[kBlocks][8],
    const float (&x_d)[kBlocks], const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][woff + j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        (void)x_sum;
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        int s0 = __dp4a(dec.w0[0], x_qs[b0][h + 0], 0);
        s0 = __dp4a(dec.w0[1], x_qs[b0][h + 1], s0);
        s0 = __dp4a(dec.w0[2], x_qs[b0][h + 4], s0);
        s0 = __dp4a(dec.w0[3], x_qs[b0][h + 5], s0);
        int s1 = __dp4a(dec.w1[0], x_qs[b1][h + 0], 0);
        s1 = __dp4a(dec.w1[1], x_qs[b1][h + 1], s1);
        s1 = __dp4a(dec.w1[2], x_qs[b1][h + 4], s1);
        s1 = __dp4a(dec.w1[3], x_qs[b1][h + 5], s1);
        return fmaf(dec.dl0 * x_d[b0], static_cast<float>(s0),
                    (dec.dl1 * x_d[b1]) * static_cast<float>(s1));
    }
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ float dot_sb256_8l_global(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                     const Q8Block* __restrict__ qrow) {
    if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), static_cast<int32_t>(xv0[j]), s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu),
                        static_cast<int32_t>(xv1[j]), s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0a = load_ro_u4(qb0->qs + 0);
        const uint4 x0b = load_ro_u4(qb0->qs + 4);
        const uint4 x1a = load_ro_u4(qb1->qs + 0);
        const uint4 x1b = load_ro_u4(qb1->qs + 4);
        int s0 = __dp4a(dec.w0[0], static_cast<int32_t>(h == 0 ? x0a.x : x0a.z), 0);
        s0 = __dp4a(dec.w0[1], static_cast<int32_t>(h == 0 ? x0a.y : x0a.w), s0);
        s0 = __dp4a(dec.w0[2], static_cast<int32_t>(h == 0 ? x0b.x : x0b.z), s0);
        s0 = __dp4a(dec.w0[3], static_cast<int32_t>(h == 0 ? x0b.y : x0b.w), s0);
        int s1 = __dp4a(dec.w1[0], static_cast<int32_t>(h == 0 ? x1a.x : x1a.z), 0);
        s1 = __dp4a(dec.w1[1], static_cast<int32_t>(h == 0 ? x1a.y : x1a.w), s1);
        s1 = __dp4a(dec.w1[2], static_cast<int32_t>(h == 0 ? x1b.x : x1b.z), s1);
        s1 = __dp4a(dec.w1[3], static_cast<int32_t>(h == 0 ? x1b.y : x1b.w), s1);
        return fmaf(dec.dl0 * load_ro_f32(&qb0->d), static_cast<float>(s0),
                    (dec.dl1 * load_ro_f32(&qb1->d)) * static_cast<float>(s1));
    }
}

__device__ __forceinline__ float dot_q4k_8l_bf16(const Sb256Dec8L<weights::ExpertFormat::q4_k>& dec,
                                                 int sb, int l8, const uint16_t* __restrict__ act_row) {
    const int g = l8 >> 1;
    const int h = l8 & 1;
    const int col0 = sb * 256 + g * 64 + h * 16;
    const int col1 = col0 + 32;
    const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
    const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
    __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
    auto accum_pair = [&](uint32_t qword, uint32_t ax0, uint32_t ax1, uint32_t bx0, uint32_t bx1) {
        // BF16 0x4300 | nib == (128 + nib) exact; __hsub2(..., 128) yields exact integer BF16x2 weights.
        const uint32_t lo = qword & 0x0F0F0F0Fu;
        const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
        const uint32_t wl0_u = prmt(lo, 0x00000043u, 0x4140u);
        const uint32_t wl1_u = prmt(lo, 0x00000043u, 0x4342u);
        const uint32_t wh0_u = prmt(hi, 0x00000043u, 0x4140u);
        const uint32_t wh1_u = prmt(hi, 0x00000043u, 0x4342u);
        const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
        const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
        const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
        const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
        sx0 = __hadd2(sx0, __hadd2(a0, a1));
        s0 = __hfma2(wl0, a0, s0);
        s0 = __hfma2(wl1, a1, s0);
        sx1 = __hadd2(sx1, __hadd2(b0, b1));
        s1 = __hfma2(wh0, b0, s1);
        s1 = __hfma2(wh1, b1, s1);
    };
    {
        const uint4 x0a = load_ro_u4(act_row + col0);
        const uint4 x1a = load_ro_u4(act_row + col1);
        accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y);
        accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w);
    }
    {
        const uint4 x0b = load_ro_u4(act_row + col0 + 8);
        const uint4 x1b = load_ro_u4(act_row + col1 + 8);
        accum_pair(qv[2], x0b.x, x0b.y, x1b.x, x1b.y);
        accum_pair(qv[3], x0b.z, x0b.w, x1b.z, x1b.w);
    }
    const float2 fs0 = __bfloat1622float2(s0);
    const float2 fs1 = __bfloat1622float2(s1);
    const float2 fx0 = __bfloat1622float2(sx0);
    const float2 fx1 = __bfloat1622float2(sx1);
    return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
           fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_q4k_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr std::size_t k_rb = expert_row_bytes(weights::ExpertFormat::q4_k, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * k_rows + warp;
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot, int& out_e) -> Sb256Raw8L<weights::ExpertFormat::q4_k> {
        out_e = load_ro_i32(idx + slot);
        if (out_e < 0) return {};
        const std::size_t row = static_cast<std::size_t>(out_e) * kH + row_off;
        return load_sb256_raw_8l<weights::ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    pdl_wait();
    int nxt_e = -1;
    Sb256Raw8L<weights::ExpertFormat::q4_k> nxt = load_slot(hw, nxt_e);
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int cur_e = nxt_e;
        const Sb256Raw8L<weights::ExpertFormat::q4_k> cur = nxt;
        if (step + 1 < 4) nxt = load_slot(slot + 2, nxt_e);
        if (cur_e >= 0) {
            const auto dec = decode_sb256_8l<weights::ExpertFormat::q4_k>(cur, l8, sb_base, hmask);
            float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
            dot += __shfl_xor_sync(hmask, dot, 8);
            dot += __shfl_xor_sync(hmask, dot, 4);
            dot += __shfl_xor_sync(hmask, dot, 2);
            dot += __shfl_xor_sync(hmask, dot, 1);
            if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}
template <int kH, int kI, int kExperts, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_down_q4k_multi_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 int m, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist,
                                 const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(weights::ExpertFormat::q4_k, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<weights::ExpertFormat::q4_k, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    Sb256Raw8L<weights::ExpertFormat::q4_k> nxt{};
    if (hw < u_count) nxt = load_u(hw);

#pragma unroll 1
    for (int u = hw; u < u_count; u += 2) {
        const Sb256Raw8L<weights::ExpertFormat::q4_k> cur = nxt;
        if (u + 2 < u_count) nxt = load_u(u + 2);
        const auto dec = decode_sb256_8l<weights::ExpertFormat::q4_k>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_q4k_8l_bf16(dec, sb, l8, act + static_cast<std::size_t>(sl) * kI);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
            if (lane == 0 && mi < m) {
                out[static_cast<std::size_t>(mi) * kH + row_off] = round_bf16(acc[mi]);
            }
        }
        return;
    }
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0 && mi < m) sbuf[mi][warp] = round_bf16(acc[mi]);
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, weights::ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_q8_m1_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr bool k_need_sum = (k_fmt == weights::ExpertFormat::q4_k);
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_topk, k_blocks> q_sum;
    __shared__ float s_wts[k_topk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t pol = l2::policy<E>();

    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    Sb256Raw8L<k_fmt> pref[4];
    uint32_t valid_mask = 0u;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int e = load_ro_i32(idx + slot);
        if (e >= 0) {
            valid_mask |= (1u << step);
            const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
            pref[step] = load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
        }
    }

    pdl_wait();
    if (tid < k_topk) {
        s_wts[tid] = load_ro_f32(wts + tid);
    }
    quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        if (((valid_mask >> step) & 1u) == 0u) continue;
        const int slot = 2 * step + hw;
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(pref[step], l8, sb_base, hmask);
        float dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(
            dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]);
        dot += __shfl_xor_sync(hmask, dot, 8);
        dot += __shfl_xor_sync(hmask, dot, 4);
        dot += __shfl_xor_sync(hmask, dot, 2);
        dot += __shfl_xor_sync(hmask, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(s_wts[slot], round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_multi_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_in_blk = warp & 3;
    const int wgrp = warp >> 2;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + r_in_blk;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int u0 = wgrp * 2 + hw;
    Sb256Raw8L<k_fmt> nxt{};
    if (u0 < u_count) nxt = load_u(u0);

#pragma unroll 1
    for (int u = u0; u < u_count; u += 4) {
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (u + 4 < u_count) nxt = load_u(u + 4);
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_8l_global<k_fmt>(
                    dec, sb, l8, q_act + static_cast<std::size_t>(sl) * k_blocks);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0) wred[wgrp][mi][r_in_blk] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (threadIdx.x < k_rows * m) {
            const int r = static_cast<int>(threadIdx.x) & 3;
            const int mi = static_cast<int>(threadIdx.x) >> 2;
            out[static_cast<std::size_t>(mi) * kH + static_cast<std::size_t>(tile) * k_rows + r] =
                round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
        }
        return;
    }
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & 3;
        const int mi = static_cast<int>(threadIdx.x) >> 2;
        sbuf[mi][r] = round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 1)
moe_down_q8_multi_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr bool k_need_sum = (k_fmt == weights::ExpertFormat::q4_k);
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_max_slots][k_blocks][8];
    __shared__ float q_d[k_max_slots][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_slots, k_blocks> q_sum;
    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float pbuf[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_grp = warp & 1;
    const int p = warp >> 1;
    const int r_in_w = lane >> 3;
    const int sb = (lane >> 2) & 1;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int b0 = sb * 8 + 2 * g;
    const int b1 = b0 + 1;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, q_qs, q_d, q_sum);
    __syncthreads();

    const int u_count = nuniq;
    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

#pragma unroll 1
    for (int u = p; u < u_count; u += 2) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row = static_cast<std::size_t>(e) * kH +
                                static_cast<std::size_t>(tile) * k_rows + r_grp * 4 + r_in_w;
        const Sb256Lane<k_fmt> wl = load_sb256_lane<k_fmt, E>(w + row * k_rb, sb, g, sb_base, pol);
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(
                    wl, b0, b1, q_qs[sl], q_d[sl], q_sum.v[k_need_sum ? sl : 0]);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    if ((lane & 7) == 0) {
        const int r = r_grp * 4 + r_in_w;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) pbuf[p][mi][r] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & (k_rows - 1);
        const int mi = static_cast<int>(threadIdx.x) >> 3;
        sbuf[mi][r] = round_bf16(__fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

struct Q8SplitRow2048 {
    uint4 q0;
    uint4 q1;
    uint4 q2;
    uint4 q3;
    uint32_t d_pair;
};

template <l2::Evict E>
__device__ __forceinline__ Q8SplitRow2048 load_q8_split_row2048(
    const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_ds, std::size_t row, int lane,
    uint64_t pol) {
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w_qs + row * 2048);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w_ds + row * 64);
    Q8SplitRow2048 r;
    r.q0 = l2::ld_stream_256b<E>(qs_u4 + lane, pol);
    r.q1 = l2::ld_stream_256b<E>(qs_u4 + 32 + lane, pol);
    r.q2 = l2::ld_stream_256b<E>(qs_u4 + 64 + lane, pol);
    r.q3 = l2::ld_stream_256b<E>(qs_u4 + 96 + lane, pol);
    r.d_pair = ld_u32_hinted<E>(ds_u32 + lane, pol);
    return r;
}

__device__ __forceinline__ void decode_q8_split_2048_scales(uint32_t d_pair, int lane,
                                                            float (&wd)[4]) {
    const int src0 = lane >> 2;
    const bool hi = (lane & 2) != 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t dw = __shfl_sync(0xFFFFFFFFu, d_pair, s * 8 + src0);
        wd[s] = quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw >> 16) : (dw & 0xFFFFu)));
    }
}

__device__ __forceinline__ float dot_q8_split_2048_smem(const Q8SplitRow2048& w,
                                                        const float (&wd)[4], int lane,
                                                        const int32_t (&x_qs)[64][8],
                                                        const float (&x_d)[64]) {
    const int sb0 = lane >> 1;
    const int h = lane & 1;
    const uint4 qv[4] = {w.q0, w.q1, w.q2, w.q3};
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int b = s * 16 + sb0;
        const uint4 xq = *reinterpret_cast<const uint4*>(&x_qs[b][h * 4]);
        int dp = __dp4a(static_cast<int32_t>(qv[s].x), static_cast<int32_t>(xq.x), 0);
        dp = __dp4a(static_cast<int32_t>(qv[s].y), static_cast<int32_t>(xq.y), dp);
        dp = __dp4a(static_cast<int32_t>(qv[s].z), static_cast<int32_t>(xq.z), dp);
        dp = __dp4a(static_cast<int32_t>(qv[s].w), static_cast<int32_t>(xq.w), dp);
        acc = fmaf(wd[s] * x_d[b], static_cast<float>(dp), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_q8_split_2048_global(const Q8SplitRow2048& w,
                                                          const float (&wd)[4], int lane,
                                                          const int32_t* __restrict__ x_qs,
                                                          const float* __restrict__ x_ds) {
    const int sb0 = lane >> 1;
    const int h = lane & 1;
    const uint4 qv[4] = {w.q0, w.q1, w.q2, w.q3};
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int b = s * 16 + sb0;
        const uint4 xq = load_ro_u4(x_qs + b * 8 + h * 4);
        const float xd = load_ro_f32(x_ds + b * 2);
        int dp = __dp4a(static_cast<int32_t>(qv[s].x), static_cast<int32_t>(xq.x), 0);
        dp = __dp4a(static_cast<int32_t>(qv[s].y), static_cast<int32_t>(xq.y), dp);
        dp = __dp4a(static_cast<int32_t>(qv[s].z), static_cast<int32_t>(xq.z), dp);
        dp = __dp4a(static_cast<int32_t>(qv[s].w), static_cast<int32_t>(xq.w), dp);
        acc = fmaf(wd[s] * xd, static_cast<float>(dp), acc);
    }
    return acc;
}

__device__ __forceinline__ void quantize_q8_block_warp32(float vf, int lane, int32_t& q_word,
                                                         float& d_out) {
    float amax = fabsf(vf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    d_out = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(vf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    q_word = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

template <int kH, int kI, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_up_q8_split_m1_preq_kernel(const int32_t* __restrict__ x_qs, const float* __restrict__ x_ds,
                               const int32_t* __restrict__ idx, const uint8_t* __restrict__ w_qs,
                               const uint16_t* __restrict__ w_ds, uint16_t* __restrict__ out,
                               Q8Block* __restrict__ out_q8) {
    static_assert(kH == 2048 && (kI % 32) == 0);
    constexpr int k_pairs = 4;

    __shared__ float s_act[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int blk = static_cast<int>(blockIdx.x);
    const int slot = static_cast<int>(blockIdx.y);
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    const int e = load_ro_i32(idx + slot);
    if (e < 0) {
        if (warp == 0) {
            if (out_q8 != nullptr) {
                Q8Block* dst = out_q8 + static_cast<std::size_t>(slot) * (kI / 32) + blk;
                if (lane < 8) dst->qs[lane] = 0;
                if (lane == 0) {
                    dst->d = 0.0f;
                    dst->sum = 0;
                }
            } else {
                out[static_cast<std::size_t>(slot) * kI + blk * 32 + lane] = 0u;
            }
        }
        pdl_trigger();
        return;
    }
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = blk * 32 + warp * k_pairs;

    auto gate_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + col0 + p) : (ebase + 2 * (col0 + p));
    };
    auto up_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + kI + col0 + p) : (ebase + 2 * (col0 + p) + 1);
    };

    Q8SplitRow2048 wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(0), lane, pol);

    const int sb0 = lane >> 1;
    const int h = lane & 1;
    const int src0 = lane >> 2;
    const bool hi = (lane & 2) != 0;

    uint4 xq[4];
    float xd[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int b = s * 16 + sb0;
        xq[s] = load_ro_u4(x_qs + b * 8 + h * 4);
        xd[s] = load_ro_f32(x_ds + b * 2);
    }

    auto eval_half = [&](uint4 qa, uint4 qb, uint32_t d_pair, int s_base) -> float {
        const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, d_pair, s_base * 8 + src0);
        const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, d_pair, (s_base + 1) * 8 + src0);
        const float wd0 = quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
        const float wd1 = quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
        const uint4 x0 = (s_base == 0) ? xq[0] : xq[2];
        const float d0 = (s_base == 0) ? xd[0] : xd[2];
        int dp0 = __dp4a(static_cast<int32_t>(qa.x), static_cast<int32_t>(x0.x), 0);
        dp0 = __dp4a(static_cast<int32_t>(qa.y), static_cast<int32_t>(x0.y), dp0);
        dp0 = __dp4a(static_cast<int32_t>(qa.z), static_cast<int32_t>(x0.z), dp0);
        dp0 = __dp4a(static_cast<int32_t>(qa.w), static_cast<int32_t>(x0.w), dp0);
        const uint4 x1 = (s_base == 0) ? xq[1] : xq[3];
        const float d1 = (s_base == 0) ? xd[1] : xd[3];
        int dp1 = __dp4a(static_cast<int32_t>(qb.x), static_cast<int32_t>(x1.x), 0);
        dp1 = __dp4a(static_cast<int32_t>(qb.y), static_cast<int32_t>(x1.y), dp1);
        dp1 = __dp4a(static_cast<int32_t>(qb.z), static_cast<int32_t>(x1.z), dp1);
        dp1 = __dp4a(static_cast<int32_t>(qb.w), static_cast<int32_t>(x1.w), dp1);
        return fmaf(wd0 * d0, static_cast<float>(dp0), (wd1 * d1) * static_cast<float>(dp1));
    };

#pragma unroll
    for (int p = 0; p < k_pairs; ++p) {
        const std::size_t ur = up_row(p);
        const auto* u_qs = reinterpret_cast<const uint4*>(w_qs + ur * 2048);
        const auto* u_ds = reinterpret_cast<const uint32_t*>(w_ds + ur * 64);
        const float g_lo = eval_half(wg.q0, wg.q1, wg.d_pair, 0);
        const uint4 uq0 = l2::ld_stream_256b<E>(u_qs + lane, pol);
        const uint4 uq1 = l2::ld_stream_256b<E>(u_qs + 32 + lane, pol);
        const uint32_t ud = ld_u32_hinted<E>(u_ds + lane, pol);
        const float dg = warp_reduce_sum(g_lo + eval_half(wg.q2, wg.q3, wg.d_pair, 2));
        const uint4 uq2 = l2::ld_stream_256b<E>(u_qs + 64 + lane, pol);
        const uint4 uq3 = l2::ld_stream_256b<E>(u_qs + 96 + lane, pol);
        const float u_lo = eval_half(uq0, uq1, ud, 0);
        if (p + 1 < k_pairs) {
            const std::size_t grn = gate_row(p + 1);
            const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
            const auto* g_ds = reinterpret_cast<const uint32_t*>(w_ds + grn * 64);
            wg.q0 = l2::ld_stream_256b<E>(g_qs + lane, pol);
            wg.q1 = l2::ld_stream_256b<E>(g_qs + 32 + lane, pol);
            wg.d_pair = ld_u32_hinted<E>(g_ds + lane, pol);
        }
        const float du = warp_reduce_sum(u_lo + eval_half(uq2, uq3, ud, 2));
        if (p + 1 < k_pairs) {
            const std::size_t grn = gate_row(p + 1);
            const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
            wg.q2 = l2::ld_stream_256b<E>(g_qs + 64 + lane, pol);
            wg.q3 = l2::ld_stream_256b<E>(g_qs + 96 + lane, pol);
        }
        if (lane == 0) s_act[warp * k_pairs + p] = swiglu_act<k_softcap>(dg, du);
    }
    __syncthreads();

    if (warp == 0) {
        const uint16_t ob = f32_to_bf16_bits(s_act[lane]);
        if (out_q8 != nullptr) {
            int32_t q_word = 0;
            float d_val = 0.0f;
            quantize_q8_block_warp32(bf16_bits_to_f32(ob), lane, q_word, d_val);
            Q8Block* dst = out_q8 + static_cast<std::size_t>(slot) * (kI / 32) + blk;
            if ((lane & 3) == 0) dst->qs[lane >> 2] = q_word;
            if (lane == 0) dst->d = d_val;
        } else {
            out[static_cast<std::size_t>(slot) * kI + blk * 32 + lane] = ob;
        }
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, int kPairs, bool k_split, bool k_softcap, l2::Evict E,
          bool k_emit_q8 = false>
__global__ void __launch_bounds__(256, k_emit_q8 ? 3 : 4)
moe_up_q8_split_multi_preq_kernel(const int32_t* __restrict__ x_qs, const float* __restrict__ x_ds,
                                  const int32_t* __restrict__ idx, const uint8_t* __restrict__ w_qs,
                                  const uint16_t* __restrict__ w_ds, int m,
                                  uint16_t* __restrict__ out, Q8Block* __restrict__ out_q8) {
    static_assert(kH == 2048 && (kI % (8 * kPairs)) == 0);
    constexpr int k_warps = 8;
    constexpr int k_blocks = kH / 32;
    static_assert(!k_emit_q8 || (k_warps * kPairs == 32 && k_max_m <= k_warps));

    __shared__ alignas(16) int32_t q_qs[k_max_m][k_blocks][8];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int tok_id[k_max_m];
    __shared__ uint8_t tok_km[k_max_m];
    __shared__ int ntok;
    __shared__ float s_gate[k_warps][k_max_m];
    __shared__ uint16_t s_act[k_emit_q8 ? k_max_m : 1][k_emit_q8 ? 32 : 1];

    if constexpr (k_emit_q8) {
        (void)out;
    } else {
        (void)out_q8;
        (void)s_act;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
        if (lane == 0) {
            const int u = static_cast<int>(blockIdx.y);
            int nt = 0;
            if (u < nuniq) {
                const uint64_t mask = umask[u];
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) {
                    const uint32_t km =
                        mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
                    if (km != 0u) {
                        tok_id[nt] = mi;
                        tok_km[nt] = static_cast<uint8_t>(km);
                        ++nt;
                    }
                }
            }
            ntok = nt;
        }
    }
    __syncthreads();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= nuniq) return;

    const int nt = ntok;
    const int e = uexp[u];
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * kPairs) + warp * kPairs;

    auto gate_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + col0 + p) : (ebase + 2 * (col0 + p));
    };
    auto up_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + kI + col0 + p) : (ebase + 2 * (col0 + p) + 1);
    };

    Q8SplitRow2048 wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(0), lane, pol);

    {
        const int total_u4 = nt * (k_blocks * 2);
        for (int idx_u4 = tid; idx_u4 < total_u4; idx_u4 += 256) {
            const int ti = idx_u4 >> 7;
            const int rem = idx_u4 & 127;
            const int b = rem >> 1;
            const int h = rem & 1;
            const int mi = tok_id[ti];
            *reinterpret_cast<uint4*>(&q_qs[ti][b][h * 4]) =
                load_ro_u4(x_qs + static_cast<std::size_t>(mi) * 512 + b * 8 + h * 4);
            if (h == 0) q_d[ti][b] = load_ro_f32(x_ds + static_cast<std::size_t>(mi) * 128 + b * 2);
        }
    }
    __syncthreads();

    auto store_act = [&](int ti, int p, float dg, float du) {
        const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(dg, du));
        if constexpr (k_emit_q8) {
            s_act[ti][warp * kPairs + p] = bits;
        } else {
            const int col = col0 + p;
            const int mi = tok_id[ti];
            uint32_t km = static_cast<uint32_t>(tok_km[ti]);
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
            }
        }
    };

    if (nt == 1) {
        const auto* x_qs0 = q_qs[0];
        const auto* x_d0 = q_d[0];
        const int sb0 = lane >> 1;
        const int h = lane & 1;
        const int src0 = lane >> 2;
        const bool hi = (lane & 2) != 0;
        auto eval_half = [&](uint4 qa, uint4 qb, uint32_t d_pair, int s_base) -> float {
            const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, d_pair, s_base * 8 + src0);
            const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, d_pair, (s_base + 1) * 8 + src0);
            const float wd0 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
            const float wd1 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
            const int b0 = s_base * 16 + sb0;
            const int b1 = b0 + 16;
            const uint4 xq0 = *reinterpret_cast<const uint4*>(&x_qs0[b0][h * 4]);
            int dp0 = __dp4a(static_cast<int32_t>(qa.x), static_cast<int32_t>(xq0.x), 0);
            dp0 = __dp4a(static_cast<int32_t>(qa.y), static_cast<int32_t>(xq0.y), dp0);
            dp0 = __dp4a(static_cast<int32_t>(qa.z), static_cast<int32_t>(xq0.z), dp0);
            dp0 = __dp4a(static_cast<int32_t>(qa.w), static_cast<int32_t>(xq0.w), dp0);
            const uint4 xq1 = *reinterpret_cast<const uint4*>(&x_qs0[b1][h * 4]);
            int dp1 = __dp4a(static_cast<int32_t>(qb.x), static_cast<int32_t>(xq1.x), 0);
            dp1 = __dp4a(static_cast<int32_t>(qb.y), static_cast<int32_t>(xq1.y), dp1);
            dp1 = __dp4a(static_cast<int32_t>(qb.z), static_cast<int32_t>(xq1.z), dp1);
            dp1 = __dp4a(static_cast<int32_t>(qb.w), static_cast<int32_t>(xq1.w), dp1);
            return fmaf(wd0 * x_d0[b0], static_cast<float>(dp0),
                        (wd1 * x_d0[b1]) * static_cast<float>(dp1));
        };
        auto run_pair = [&](int p) {
            const std::size_t ur = up_row(p);
            const auto* u_qs = reinterpret_cast<const uint4*>(w_qs + ur * 2048);
            const auto* u_ds = reinterpret_cast<const uint32_t*>(w_ds + ur * 64);
            const float g_lo = eval_half(wg.q0, wg.q1, wg.d_pair, 0);
            const uint4 uq0 = l2::ld_stream_256b<E>(u_qs + lane, pol);
            const uint4 uq1 = l2::ld_stream_256b<E>(u_qs + 32 + lane, pol);
            const uint32_t ud = ld_u32_hinted<E>(u_ds + lane, pol);
            const float dg = warp_reduce_sum(g_lo + eval_half(wg.q2, wg.q3, wg.d_pair, 2));
            const uint4 uq2 = l2::ld_stream_256b<E>(u_qs + 64 + lane, pol);
            const uint4 uq3 = l2::ld_stream_256b<E>(u_qs + 96 + lane, pol);
            const float u_lo = eval_half(uq0, uq1, ud, 0);
            if (p + 1 < kPairs) {
                const std::size_t grn = gate_row(p + 1);
                const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
                const auto* g_ds = reinterpret_cast<const uint32_t*>(w_ds + grn * 64);
                wg.q0 = l2::ld_stream_256b<E>(g_qs + lane, pol);
                wg.q1 = l2::ld_stream_256b<E>(g_qs + 32 + lane, pol);
                wg.d_pair = ld_u32_hinted<E>(g_ds + lane, pol);
            }
            const float du = warp_reduce_sum(u_lo + eval_half(uq2, uq3, ud, 2));
            if (p + 1 < kPairs) {
                const std::size_t grn = gate_row(p + 1);
                const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
                wg.q2 = l2::ld_stream_256b<E>(g_qs + 64 + lane, pol);
                wg.q3 = l2::ld_stream_256b<E>(g_qs + 96 + lane, pol);
            }
            if (lane == 0) store_act(0, p, dg, du);
        };
        if constexpr (k_emit_q8) {
#pragma unroll 1
            for (int p = 0; p < kPairs; ++p) run_pair(p);
        } else {
#pragma unroll
            for (int p = 0; p < kPairs; ++p) run_pair(p);
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < kPairs; ++p) {
            float wd[4];
            decode_q8_split_2048_scales(wg.d_pair, lane, wd);
            for (int ti = 0; ti < nt; ++ti) {
                const float dg =
                    warp_reduce_sum(dot_q8_split_2048_smem(wg, wd, lane, q_qs[ti], q_d[ti]));
                if (lane == 0) s_gate[warp][ti] = dg;
            }
            wg = load_q8_split_row2048<E>(w_qs, w_ds, up_row(p), lane, pol);
            decode_q8_split_2048_scales(wg.d_pair, lane, wd);
            for (int ti = 0; ti < nt; ++ti) {
                const float du =
                    warp_reduce_sum(dot_q8_split_2048_smem(wg, wd, lane, q_qs[ti], q_d[ti]));
                if (lane == 0) store_act(ti, p, s_gate[warp][ti], du);
            }
            if (p + 1 < kPairs) {
                wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(p + 1), lane, pol);
            }
        }
    }
    if constexpr (k_emit_q8) {
        __syncthreads();
        if (warp < nt) {
            const float vf = bf16_bits_to_f32(s_act[warp][lane]);
            int32_t q_word = 0;
            float d_val = 0.0f;
            quantize_q8_block_warp32(vf, lane, q_word, d_val);
            const int mi = tok_id[warp];
            uint32_t km = static_cast<uint32_t>(tok_km[warp]);
            const int blk = static_cast<int>(blockIdx.x);
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                Q8Block* dst =
                    out_q8 + (static_cast<std::size_t>(mi) * k_topk + k) * (kI / 32) + blk;
                if ((lane & 3) == 0) dst->qs[lane >> 2] = q_word;
                if (lane == 0) dst->d = d_val;
            }
        }
    }
    pdl_trigger();
}

template <int kH, int kI, int kWarps, int kPairs, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(kWarps * 32, kWarps <= 4 ? 8 : 4)
moe_up_q8_split_m1_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                          const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_ds,
                          uint16_t* __restrict__ out) {
    static_assert(kH == 2048 && (kI % (kWarps * kPairs)) == 0);
    constexpr int k_threads = kWarps * 32;
    constexpr int k_blocks = kH / 32;

    __shared__ alignas(16) int32_t q_qs[1][k_blocks][8];
    __shared__ float q_d[1][k_blocks];
    __shared__ Q8SumBuf<false, 1, k_blocks> q_sum;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    const int slot = static_cast<int>(blockIdx.y);
    const int e = load_ro_i32(idx + slot);
    const int col0 = static_cast<int>(blockIdx.x) * (kWarps * kPairs) + warp * kPairs;
    if (e < 0) {
        for (int p = lane; p < kPairs; p += 32) {
            out[static_cast<std::size_t>(slot) * kI + col0 + p] = 0u;
        }
        pdl_trigger();
        return;
    }
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);

    auto gate_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + col0 + p) : (ebase + 2 * (col0 + p));
    };
    auto up_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + kI + col0 + p) : (ebase + 2 * (col0 + p) + 1);
    };

    Q8SplitRow2048 wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(0), lane, pol);
    quantize_q8_1_coop<k_threads, 1, kH, false>(x, 1, q_qs, q_d, q_sum);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const Q8SplitRow2048 wu = load_q8_split_row2048<E>(w_qs, w_ds, up_row(p), lane, pol);
        float wd[4];
        decode_q8_split_2048_scales(wg.d_pair, lane, wd);
        const float dg = warp_reduce_sum(dot_q8_split_2048_smem(wg, wd, lane, q_qs[0], q_d[0]));
        if constexpr (kPairs > 1) {
            if (p + 1 < kPairs) {
                wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(p + 1), lane, pol);
            }
        }
        decode_q8_split_2048_scales(wu.d_pair, lane, wd);
        const float du = warp_reduce_sum(dot_q8_split_2048_smem(wu, wd, lane, q_qs[0], q_d[0]));
        if (lane == 0) {
            out[static_cast<std::size_t>(slot) * kI + col0 + p] =
                f32_to_bf16_bits(swiglu_act<k_softcap>(dg, du));
        }
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, int kPairs, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_up_q8_split_multi_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                             const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_ds,
                             int m, uint16_t* __restrict__ out) {
    static_assert(kH == 2048 && (kI % (8 * kPairs)) == 0);
    constexpr int k_warps = 8;
    constexpr int k_blocks = kH / 32;

    __shared__ alignas(16) int32_t q_qs[k_max_m][k_blocks][8];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int tok_id[k_max_m];
    __shared__ uint8_t tok_km[k_max_m];
    __shared__ int ntok;
    __shared__ float s_gate[k_warps][k_max_m];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
        if (lane == 0) {
            const int u = static_cast<int>(blockIdx.y);
            int nt = 0;
            if (u < nuniq) {
                const uint64_t mask = umask[u];
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) {
                    const uint32_t km =
                        mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
                    if (km != 0u) {
                        tok_id[nt] = mi;
                        tok_km[nt] = static_cast<uint8_t>(km);
                        ++nt;
                    }
                }
            }
            ntok = nt;
        }
    }
    __syncthreads();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= nuniq) return;

    const int nt = ntok;
    const int e = uexp[u];
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * kPairs) + warp * kPairs;

    auto gate_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + col0 + p) : (ebase + 2 * (col0 + p));
    };
    auto up_row = [&](int p) -> std::size_t {
        return k_split ? (ebase + kI + col0 + p) : (ebase + 2 * (col0 + p) + 1);
    };

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = nt * k_blocks;
        for (int bi = grp; bi < total; bi += 64) {
            const int ti = bi / k_blocks;
            const int b = bi - ti * k_blocks;
            const int mi = tok_id[ti];
            const uint4 v = load_ro_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
            __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                        __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
            vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                     __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
            const float2 fm = __bfloat1622float2(vm);
            float amax = fmaxf(fm.x, fm.y);
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            q_qs[ti][b][2 * t + 0] =
                static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
            q_qs[ti][b][2 * t + 1] =
                static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
            if (t == 0) q_d[ti][b] = d;
        }
    }
    Q8SplitRow2048 wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(0), lane, pol);
    __syncthreads();

    auto store_act = [&](int ti, int col, float dg, float du) {
        const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(dg, du));
        const int mi = tok_id[ti];
        uint32_t km = static_cast<uint32_t>(tok_km[ti]);
        while (km != 0u) {
            const int k = __ffs(km) - 1;
            km &= km - 1u;
            out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
        }
    };

    if (nt == 1) {
        const auto* x_qs0 = q_qs[0];
        const auto* x_d0 = q_d[0];
        const int sb0 = lane >> 1;
        const int h = lane & 1;
        const int src0 = lane >> 2;
        const bool hi = (lane & 2) != 0;
        auto eval_half = [&](uint4 qa, uint4 qb, uint32_t d_pair, int s_base) -> float {
            const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, d_pair, s_base * 8 + src0);
            const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, d_pair, (s_base + 1) * 8 + src0);
            const float wd0 = quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
            const float wd1 = quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
            const int b0 = s_base * 16 + sb0;
            const int b1 = b0 + 16;
            const uint4 xq0 = *reinterpret_cast<const uint4*>(&x_qs0[b0][h * 4]);
            int dp0 = __dp4a(static_cast<int32_t>(qa.x), static_cast<int32_t>(xq0.x), 0);
            dp0 = __dp4a(static_cast<int32_t>(qa.y), static_cast<int32_t>(xq0.y), dp0);
            dp0 = __dp4a(static_cast<int32_t>(qa.z), static_cast<int32_t>(xq0.z), dp0);
            dp0 = __dp4a(static_cast<int32_t>(qa.w), static_cast<int32_t>(xq0.w), dp0);
            const uint4 xq1 = *reinterpret_cast<const uint4*>(&x_qs0[b1][h * 4]);
            int dp1 = __dp4a(static_cast<int32_t>(qb.x), static_cast<int32_t>(xq1.x), 0);
            dp1 = __dp4a(static_cast<int32_t>(qb.y), static_cast<int32_t>(xq1.y), dp1);
            dp1 = __dp4a(static_cast<int32_t>(qb.z), static_cast<int32_t>(xq1.z), dp1);
            dp1 = __dp4a(static_cast<int32_t>(qb.w), static_cast<int32_t>(xq1.w), dp1);
            return fmaf(wd0 * x_d0[b0], static_cast<float>(dp0),
                        (wd1 * x_d0[b1]) * static_cast<float>(dp1));
        };
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const std::size_t ur = up_row(p);
            const auto* u_qs = reinterpret_cast<const uint4*>(w_qs + ur * 2048);
            const auto* u_ds = reinterpret_cast<const uint32_t*>(w_ds + ur * 64);
            const float g_lo = eval_half(wg.q0, wg.q1, wg.d_pair, 0);
            const uint4 uq0 = l2::ld_stream_256b<E>(u_qs + lane, pol);
            const uint4 uq1 = l2::ld_stream_256b<E>(u_qs + 32 + lane, pol);
            const uint32_t ud = ld_u32_hinted<E>(u_ds + lane, pol);
            const float dg = warp_reduce_sum(g_lo + eval_half(wg.q2, wg.q3, wg.d_pair, 2));
            const uint4 uq2 = l2::ld_stream_256b<E>(u_qs + 64 + lane, pol);
            const uint4 uq3 = l2::ld_stream_256b<E>(u_qs + 96 + lane, pol);
            const float u_lo = eval_half(uq0, uq1, ud, 0);
            if (p + 1 < kPairs) {
                const std::size_t grn = gate_row(p + 1);
                const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
                const auto* g_ds = reinterpret_cast<const uint32_t*>(w_ds + grn * 64);
                wg.q0 = l2::ld_stream_256b<E>(g_qs + lane, pol);
                wg.q1 = l2::ld_stream_256b<E>(g_qs + 32 + lane, pol);
                wg.d_pair = ld_u32_hinted<E>(g_ds + lane, pol);
            }
            const float du = warp_reduce_sum(u_lo + eval_half(uq2, uq3, ud, 2));
            if (p + 1 < kPairs) {
                const std::size_t grn = gate_row(p + 1);
                const auto* g_qs = reinterpret_cast<const uint4*>(w_qs + grn * 2048);
                wg.q2 = l2::ld_stream_256b<E>(g_qs + 64 + lane, pol);
                wg.q3 = l2::ld_stream_256b<E>(g_qs + 96 + lane, pol);
            }
            if (lane == 0) store_act(0, col0 + p, dg, du);
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < kPairs; ++p) {
            float wd[4];
            decode_q8_split_2048_scales(wg.d_pair, lane, wd);
            for (int ti = 0; ti < nt; ++ti) {
                const float dg =
                    warp_reduce_sum(dot_q8_split_2048_smem(wg, wd, lane, q_qs[ti], q_d[ti]));
                if (lane == 0) s_gate[warp][ti] = dg;
            }
            wg = load_q8_split_row2048<E>(w_qs, w_ds, up_row(p), lane, pol);
            decode_q8_split_2048_scales(wg.d_pair, lane, wd);
            for (int ti = 0; ti < nt; ++ti) {
                const float du =
                    warp_reduce_sum(dot_q8_split_2048_smem(wg, wd, lane, q_qs[ti], q_d[ti]));
                if (lane == 0) store_act(ti, col0 + p, s_gate[warp][ti], du);
            }
            if (p + 1 < kPairs) {
                wg = load_q8_split_row2048<E>(w_qs, w_ds, gate_row(p + 1), lane, pol);
            }
        }
    }
    pdl_trigger();
}

template <int kI>
struct Q8Split4RowsDown;

template <>
struct Q8Split4RowsDown<512> {
    uint4 q0;
    uint4 q1;
    uint4 q2;
    uint4 q3;
    uint32_t d_pair;
};

template <>
struct Q8Split4RowsDown<256> {
    uint4 q0;
    uint4 q1;
    uint32_t d_pair;
};

template <>
struct Q8Split4RowsDown<128> {
    uint4 q0;
    uint32_t d_pair;
};

__device__ __forceinline__ float decode_q8_split_128_scale(uint32_t d_pair, int lane) {
    const uint32_t dw = __shfl_sync(0xFFFFFFFFu, d_pair, lane >> 2);
    const bool hi = (lane & 2) != 0;
    return quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw >> 16) : (dw & 0xFFFFu)));
}

__device__ __forceinline__ float reduce_q8_split_128_row(uint4 wq, uint4 xq, float wd, float xd) {
    int dp = __dp4a(static_cast<int32_t>(wq.x), static_cast<int32_t>(xq.x), 0);
    dp = __dp4a(static_cast<int32_t>(wq.y), static_cast<int32_t>(xq.y), dp);
    dp = __dp4a(static_cast<int32_t>(wq.z), static_cast<int32_t>(xq.z), dp);
    dp = __dp4a(static_cast<int32_t>(wq.w), static_cast<int32_t>(xq.w), dp);
    float v = (wd * xd) * static_cast<float>(dp);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <int kI, l2::Evict E>
__device__ __forceinline__ Q8Split4RowsDown<kI> load_q8_split_4rows_down(
    const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_ds, std::size_t row0,
    int lane, uint64_t pol) {
    static_assert(kI == 512 || kI == 256 || kI == 128);
    Q8Split4RowsDown<kI> r;
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w_qs + row0 * kI);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w_ds + row0 * (kI / 32));
    if constexpr (kI == 512) {
        r.q0 = l2::ld_stream_256b<E>(qs_u4 + lane, pol);
        r.q1 = l2::ld_stream_256b<E>(qs_u4 + 32 + lane, pol);
        r.q2 = l2::ld_stream_256b<E>(qs_u4 + 64 + lane, pol);
        r.q3 = l2::ld_stream_256b<E>(qs_u4 + 96 + lane, pol);
        r.d_pair = ld_u32_hinted<E>(ds_u32 + lane, pol);
    } else if constexpr (kI == 256) {
        r.q0 = l2::ld_stream_256b<E>(qs_u4 + lane, pol);
        r.q1 = l2::ld_stream_256b<E>(qs_u4 + 32 + lane, pol);
        r.d_pair = (lane < 16) ? ld_u32_hinted<E>(ds_u32 + lane, pol) : 0u;
    } else {
        r.q0 = l2::ld_stream_256b<E>(qs_u4 + lane, pol);
        r.d_pair = (lane < 8) ? ld_u32_hinted<E>(ds_u32 + lane, pol) : 0u;
    }
    return r;
}

template <int kH, int kI, int kRows, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_split_m1_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w_qs,
                                 const uint16_t* __restrict__ w_ds, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist) {
    static_assert((kI == 512 || kI == 256 || kI == 128) && (kRows % 4) == 0 && (kH % kRows) == 0);
    constexpr int k_iters = kRows / 4;
    constexpr int k_blocks = kI / 32;

    __shared__ float s_red[k_topk][kRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    const std::size_t row_base = static_cast<std::size_t>(tile) * kRows;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    const int e = load_ro_i32(idx + warp);
    if (e < 0) {
        for (int r = lane; r < kRows; r += 32) s_red[warp][r] = 0.0f;
    } else {
        const float wt = load_ro_f32(wts + warp);
        const std::size_t row0 = static_cast<std::size_t>(e) * kH + row_base;

        Q8Split4RowsDown<kI> cur = load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0, lane, pol);

        if constexpr (kI == 512) {
            const int b = lane >> 1;
            const int h = lane & 1;
            const Q8Block* qb = q_act + static_cast<std::size_t>(warp) * k_blocks + b;
            const uint4 xq = load_ro_u4(qb->qs + h * 4);
            const float xd = load_ro_f32(&qb->d);

#pragma unroll
            for (int b4 = 0; b4 < k_iters; ++b4) {
                Q8Split4RowsDown<kI> nxt{};
                if (b4 + 1 < k_iters) {
                    nxt = load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0 + (b4 + 1) * 4, lane, pol);
                }
                float wd[4];
                decode_q8_split_2048_scales(cur.d_pair, lane, wd);
                const uint4 qv[4] = {cur.q0, cur.q1, cur.q2, cur.q3};
                float v[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int dp = __dp4a(static_cast<int32_t>(qv[r].x), static_cast<int32_t>(xq.x), 0);
                    dp = __dp4a(static_cast<int32_t>(qv[r].y), static_cast<int32_t>(xq.y), dp);
                    dp = __dp4a(static_cast<int32_t>(qv[r].z), static_cast<int32_t>(xq.z), dp);
                    dp = __dp4a(static_cast<int32_t>(qv[r].w), static_cast<int32_t>(xq.w), dp);
                    v[r] = (wd[r] * xd) * static_cast<float>(dp);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
                }
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        s_red[warp][b4 * 4 + r] = __fmul_rn(wt, round_bf16(v[r]));
                    }
                }
                cur = nxt;
            }
        } else if constexpr (kI == 256) {
            const int hw = lane >> 4;
            const int l16 = lane & 15;
            const int b = l16 >> 1;
            const int h = l16 & 1;
            const bool hi = (l16 & 2) != 0;
            const Q8Block* qb = q_act + static_cast<std::size_t>(warp) * k_blocks + b;
            const uint4 xq = load_ro_u4(qb->qs + h * 4);
            const float xd = load_ro_f32(&qb->d);

#pragma unroll
            for (int b4 = 0; b4 < k_iters; ++b4) {
                Q8Split4RowsDown<kI> nxt{};
                if (b4 + 1 < k_iters) {
                    nxt = load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0 + (b4 + 1) * 4, lane, pol);
                }
                const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, cur.d_pair, hw * 4 + (l16 >> 2));
                const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, cur.d_pair, (2 + hw) * 4 + (l16 >> 2));
                const float wd0 =
                    quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
                const float wd1 =
                    quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
                int dp0 = __dp4a(static_cast<int32_t>(cur.q0.x), static_cast<int32_t>(xq.x), 0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.y), static_cast<int32_t>(xq.y), dp0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.z), static_cast<int32_t>(xq.z), dp0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.w), static_cast<int32_t>(xq.w), dp0);
                int dp1 = __dp4a(static_cast<int32_t>(cur.q1.x), static_cast<int32_t>(xq.x), 0);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.y), static_cast<int32_t>(xq.y), dp1);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.z), static_cast<int32_t>(xq.z), dp1);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.w), static_cast<int32_t>(xq.w), dp1);
                float v0 = (wd0 * xd) * static_cast<float>(dp0);
                float v1 = (wd1 * xd) * static_cast<float>(dp1);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                }
                if (l16 == 0) {
                    s_red[warp][b4 * 4 + hw] = __fmul_rn(wt, round_bf16(v0));
                    s_red[warp][b4 * 4 + 2 + hw] = __fmul_rn(wt, round_bf16(v1));
                }
                cur = nxt;
            }
        } else {
            const int r = lane >> 3;
            const int l8 = lane & 7;
            const int b = l8 >> 1;
            const int h = l8 & 1;
            const Q8Block* qb = q_act + static_cast<std::size_t>(warp) * k_blocks + b;
            const uint4 xq = load_ro_u4(qb->qs + h * 4);
            const float xd = load_ro_f32(&qb->d);

#pragma unroll
            for (int b4 = 0; b4 < k_iters; ++b4) {
                Q8Split4RowsDown<kI> nxt{};
                if (b4 + 1 < k_iters) {
                    nxt = load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0 + (b4 + 1) * 4, lane, pol);
                }
                const float wd = decode_q8_split_128_scale(cur.d_pair, lane);
                const float v = reduce_q8_split_128_row(cur.q0, xq, wd, xd);
                if (l8 == 0) s_red[warp][b4 * 4 + r] = __fmul_rn(wt, round_bf16(v));
                cur = nxt;
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < kRows) {
        float sum = s_red[0][tid];
#pragma unroll
        for (int s = 1; s < k_topk; ++s) sum = __fadd_rn(sum, s_red[s][tid]);
        apply_down_epilogue_m1<kH>(static_cast<int>(row_base + tid), round_bf16(sum), conv_w,
                                   conv_state, out, conv_hist);
    }
}

template <int kH, int kI, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_split_m1_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                            const float* __restrict__ wts, const uint8_t* __restrict__ w_qs,
                            const uint16_t* __restrict__ w_ds, const float* __restrict__ conv_w,
                            float* __restrict__ conv_state, float* __restrict__ out,
                            float* __restrict__ conv_hist) {
    static_assert(kI == 512 || kI == 256 || kI == 128);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;

    __shared__ alignas(16) int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<false, k_topk, k_blocks> q_sum;
    __shared__ float s_red[k_topk][k_rows];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    const std::size_t row_base = static_cast<std::size_t>(tile) * k_rows;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    const int e = load_ro_i32(idx + warp);
    const float wt = load_ro_f32(wts + warp);
    Q8Split4RowsDown<kI> w{};
    if (e >= 0) {
        const std::size_t row0 = static_cast<std::size_t>(e) * kH + row_base;
        w = load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0, lane, pol);
    }
    quantize_q8_1_coop<256, k_topk, kI, false>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    if (e < 0) {
        if (lane < k_rows) s_red[warp][lane] = 0.0f;
    } else {
        if constexpr (kI == 512) {
            const int b = lane >> 1;
            const int h = lane & 1;
            float wd[4];
            decode_q8_split_2048_scales(w.d_pair, lane, wd);
            const uint4 xq = *reinterpret_cast<const uint4*>(&q_qs[warp][b][h * 4]);
            const float xd = q_d[warp][b];
            const uint4 qv[4] = {w.q0, w.q1, w.q2, w.q3};
            float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int dp = __dp4a(static_cast<int32_t>(qv[r].x), static_cast<int32_t>(xq.x), 0);
                dp = __dp4a(static_cast<int32_t>(qv[r].y), static_cast<int32_t>(xq.y), dp);
                dp = __dp4a(static_cast<int32_t>(qv[r].z), static_cast<int32_t>(xq.z), dp);
                dp = __dp4a(static_cast<int32_t>(qv[r].w), static_cast<int32_t>(xq.w), dp);
                v[r] = (wd[r] * xd) * static_cast<float>(dp);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s_red[warp][r] = __fmul_rn(wt, round_bf16(v[r]));
            }
        } else if constexpr (kI == 256) {
            const int hw = lane >> 4;
            const int l16 = lane & 15;
            const int b = l16 >> 1;
            const int h = l16 & 1;
            const bool hi = (l16 & 2) != 0;
            const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, w.d_pair, hw * 4 + (l16 >> 2));
            const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, w.d_pair, (2 + hw) * 4 + (l16 >> 2));
            const float wd0 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
            const float wd1 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
            const uint4 xq = *reinterpret_cast<const uint4*>(&q_qs[warp][b][h * 4]);
            const float xd = q_d[warp][b];
            int dp0 = __dp4a(static_cast<int32_t>(w.q0.x), static_cast<int32_t>(xq.x), 0);
            dp0 = __dp4a(static_cast<int32_t>(w.q0.y), static_cast<int32_t>(xq.y), dp0);
            dp0 = __dp4a(static_cast<int32_t>(w.q0.z), static_cast<int32_t>(xq.z), dp0);
            dp0 = __dp4a(static_cast<int32_t>(w.q0.w), static_cast<int32_t>(xq.w), dp0);
            int dp1 = __dp4a(static_cast<int32_t>(w.q1.x), static_cast<int32_t>(xq.x), 0);
            dp1 = __dp4a(static_cast<int32_t>(w.q1.y), static_cast<int32_t>(xq.y), dp1);
            dp1 = __dp4a(static_cast<int32_t>(w.q1.z), static_cast<int32_t>(xq.z), dp1);
            dp1 = __dp4a(static_cast<int32_t>(w.q1.w), static_cast<int32_t>(xq.w), dp1);
            float v0 = (wd0 * xd) * static_cast<float>(dp0);
            float v1 = (wd1 * xd) * static_cast<float>(dp1);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            }
            if (l16 == 0) {
                s_red[warp][hw] = __fmul_rn(wt, round_bf16(v0));
                s_red[warp][2 + hw] = __fmul_rn(wt, round_bf16(v1));
            }
        } else {
            const int r = lane >> 3;
            const int l8 = lane & 7;
            const int b = l8 >> 1;
            const int h = l8 & 1;
            const float wd = decode_q8_split_128_scale(w.d_pair, lane);
            const uint4 xq = *reinterpret_cast<const uint4*>(&q_qs[warp][b][h * 4]);
            const float xd = q_d[warp][b];
            const float v = reduce_q8_split_128_row(w.q0, xq, wd, xd);
            if (l8 == 0) s_red[warp][r] = __fmul_rn(wt, round_bf16(v));
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < k_rows) {
        float sum = s_red[0][tid];
#pragma unroll
        for (int s = 1; s < k_topk; ++s) sum = __fadd_rn(sum, s_red[s][tid]);
        apply_down_epilogue_m1<kH>(static_cast<int>(row_base + tid), round_bf16(sum), conv_w,
                                   conv_state, out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, int kWarps, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(kWarps * 32, kWarps == 4 ? 6 : 4)
moe_down_q8_split_multi_preq_kernel(const Q8Block* __restrict__ q_act,
                                    const int32_t* __restrict__ idx, const float* __restrict__ wts,
                                    const uint8_t* __restrict__ w_qs,
                                    const uint16_t* __restrict__ w_ds, int m,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ conv_state, float* __restrict__ out,
                                    float* __restrict__ conv_hist,
                                    const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert((kI == 512 || kI == 256 || kI == 128) && (kWarps == 4 || kWarps == 8));
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float s_acc[kWarps][k_rows][k_max_m];
    __shared__ float sbuf[k_max_m][k_rows];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    for (int i = tid; i < kWarps * k_rows * k_max_m; i += kWarps * 32) {
        (&s_acc[0][0][0])[i] = 0.0f;
    }
    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_base = static_cast<std::size_t>(tile) * k_rows;
    auto load_u = [&](int u) {
        const std::size_t row0 = static_cast<std::size_t>(uexp[u]) * kH + row_base;
        return load_q8_split_4rows_down<kI, E>(w_qs, w_ds, row0, lane, pol);
    };

    Q8Split4RowsDown<kI> cur{};
    if (warp < u_count) cur = load_u(warp);

#pragma unroll 1
    for (int u = warp; u < u_count; u += kWarps) {
        Q8Split4RowsDown<kI> nxt{};
        if (u + kWarps < u_count) nxt = load_u(u + kWarps);

        uint64_t rem = umask[u];
        if constexpr (kI == 512) {
            const int b = lane >> 1;
            const int h = lane & 1;
            float wd[4];
            decode_q8_split_2048_scales(cur.d_pair, lane, wd);
            const uint4 qv[4] = {cur.q0, cur.q1, cur.q2, cur.q3};
            while (rem != 0ull) {
                const int sl = __ffsll(static_cast<long long>(rem)) - 1;
                rem &= rem - 1ull;
                const Q8Block* qb = q_act + static_cast<std::size_t>(sl) * k_blocks + b;
                const uint4 xq = load_ro_u4(qb->qs + h * 4);
                const float xd = load_ro_f32(&qb->d);
                float v[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int dp = __dp4a(static_cast<int32_t>(qv[r].x), static_cast<int32_t>(xq.x), 0);
                    dp = __dp4a(static_cast<int32_t>(qv[r].y), static_cast<int32_t>(xq.y), dp);
                    dp = __dp4a(static_cast<int32_t>(qv[r].z), static_cast<int32_t>(xq.z), dp);
                    dp = __dp4a(static_cast<int32_t>(qv[r].w), static_cast<int32_t>(xq.w), dp);
                    v[r] = (wd[r] * xd) * static_cast<float>(dp);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
                }
                if (lane == 0) {
                    const int mi = sl >> 3;
                    const float wt = swts[sl];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        s_acc[warp][r][mi] =
                            __fadd_rn(s_acc[warp][r][mi], __fmul_rn(wt, round_bf16(v[r])));
                    }
                }
            }
        } else if constexpr (kI == 256) {
            const int hw = lane >> 4;
            const int l16 = lane & 15;
            const int b = l16 >> 1;
            const int h = l16 & 1;
            const bool hi = (l16 & 2) != 0;
            const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, cur.d_pair, hw * 4 + (l16 >> 2));
            const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, cur.d_pair, (2 + hw) * 4 + (l16 >> 2));
            const float wd0 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
            const float wd1 =
                quant_f16_to_f32(static_cast<uint16_t>(hi ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
            while (rem != 0ull) {
                const int sl = __ffsll(static_cast<long long>(rem)) - 1;
                rem &= rem - 1ull;
                const Q8Block* qb = q_act + static_cast<std::size_t>(sl) * k_blocks + b;
                const uint4 xq = load_ro_u4(qb->qs + h * 4);
                const float xd = load_ro_f32(&qb->d);
                int dp0 = __dp4a(static_cast<int32_t>(cur.q0.x), static_cast<int32_t>(xq.x), 0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.y), static_cast<int32_t>(xq.y), dp0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.z), static_cast<int32_t>(xq.z), dp0);
                dp0 = __dp4a(static_cast<int32_t>(cur.q0.w), static_cast<int32_t>(xq.w), dp0);
                int dp1 = __dp4a(static_cast<int32_t>(cur.q1.x), static_cast<int32_t>(xq.x), 0);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.y), static_cast<int32_t>(xq.y), dp1);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.z), static_cast<int32_t>(xq.z), dp1);
                dp1 = __dp4a(static_cast<int32_t>(cur.q1.w), static_cast<int32_t>(xq.w), dp1);
                float v0 = (wd0 * xd) * static_cast<float>(dp0);
                float v1 = (wd1 * xd) * static_cast<float>(dp1);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
                    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
                }
                if (l16 == 0) {
                    const int mi = sl >> 3;
                    const float wt = swts[sl];
                    s_acc[warp][hw][mi] =
                        __fadd_rn(s_acc[warp][hw][mi], __fmul_rn(wt, round_bf16(v0)));
                    s_acc[warp][2 + hw][mi] =
                        __fadd_rn(s_acc[warp][2 + hw][mi], __fmul_rn(wt, round_bf16(v1)));
                }
            }
        } else {
            const int r = lane >> 3;
            const int l8 = lane & 7;
            const int b = l8 >> 1;
            const int h = l8 & 1;
            const float wd = decode_q8_split_128_scale(cur.d_pair, lane);
            while (rem != 0ull) {
                const int sl = __ffsll(static_cast<long long>(rem)) - 1;
                rem &= rem - 1ull;
                const Q8Block* qb = q_act + static_cast<std::size_t>(sl) * k_blocks + b;
                const uint4 xq = load_ro_u4(qb->qs + h * 4);
                const float xd = load_ro_f32(&qb->d);
                const float v = reduce_q8_split_128_row(cur.q0, xq, wd, xd);
                if (l8 == 0) {
                    const int mi = sl >> 3;
                    const float wt = swts[sl];
                    s_acc[warp][r][mi] =
                        __fadd_rn(s_acc[warp][r][mi], __fmul_rn(wt, round_bf16(v)));
                }
            }
        }
        cur = nxt;
    }

    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (tid < k_rows * m) {
            const int r = tid & 3;
            const int mi = tid >> 2;
            float s = s_acc[0][r][mi];
#pragma unroll
            for (int w = 1; w < kWarps; ++w) s = __fadd_rn(s, s_acc[w][r][mi]);
            out[static_cast<std::size_t>(mi) * kH + row_base + r] = round_bf16(s);
        }
        return;
    }
    if (tid < k_rows * m) {
        const int r = tid & 3;
        const int mi = tid >> 2;
        float s = s_acc[0][r][mi];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) s = __fadd_rn(s, s_acc[w][r][mi]);
        sbuf[mi][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
             uint16_t* out_bf16, dim3 grid, bool split, bool loop, bool evict_first,
             bool enable_pdl, const Shape& shape, Stream stream);

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const Workspace& ws, bool use_split,
               bool evict_first, bool enable_pdl, const Shape& shape, Stream stream);
#endif

}  // namespace seppia::kernels::moe::detail
