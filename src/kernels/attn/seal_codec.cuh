#pragma once

#include "kernels/attn/kv_codec.cuh"
#include "seppia/kv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_seal_sink = kv::k_seal_sink_tokens;
inline constexpr int k_seal_ring = kv::k_seal_ring_tokens;
inline constexpr int k_seal_eff_tail = kv::k_seal_eff_tail_tokens;
inline constexpr int k_seal_delta = kv::k_seal_distance_tokens;
inline constexpr int k_seal_blk = kv::k_seal_block_tokens;
inline constexpr int k_seal_aux_bytes = 144;
inline constexpr float k_seal_sigma_c = 2.0f;

inline constexpr uint64_t k_seal_sign_lo = 0x2638575833613CF3ULL;
inline constexpr uint64_t k_seal_sign_hi = 0x1D8EB24658C92DBFULL;

static __constant__ const uint16_t k_cptc10_tab64_f16_c[64] = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

__device__ __forceinline__ uint16_t cptc10_f16(uint32_t w) {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    if (h < 64u) return k_cptc10_tab64_f16_c[h];
    return static_cast<uint16_t>(k_cptc10_tab64_f16_c[126u - h] | 0x8000u);
}

__device__ __forceinline__ float seal_sign(int d) {
    const uint64_t mask = (d < 64) ? k_seal_sign_lo : k_seal_sign_hi;
    return ((mask >> (d & 63)) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void rotate_seal(float (&x)[4], int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= seal_sign(4 * lane + e) * k_rsqrt_d;
    fwht128(x, lane);
}

__device__ __forceinline__ void unrotate_seal(float (&x)[4], int lane) {
    fwht128(x, lane);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] *= seal_sign(4 * lane + e) * k_rsqrt_d;
}

__device__ __forceinline__ int seal_boundary_dev(int tokens) {
    if (tokens < k_seal_sink + k_seal_eff_tail) {
        return tokens < k_seal_sink ? (tokens > 0 ? tokens : 0) : k_seal_sink;
    }
    const int stage = ((tokens + k_seal_blk - 1) / k_seal_blk) * k_seal_blk;
    return stage - k_seal_eff_tail;
}

template <int B_K, int B_V>
struct SealTag {
    static constexpr int k_bk = B_K;
    static constexpr int k_bv = B_V;
    static constexpr std::size_t k_key_block_bytes = static_cast<std::size_t>(B_K * 256 + 32);
    static constexpr std::size_t k_val_block_bytes = static_cast<std::size_t>(B_V * 256 + 32);
    static constexpr std::size_t k_aux_block_bytes = static_cast<std::size_t>(k_seal_aux_bytes);
};

template <class Fn>
inline void dispatch_seal_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::seal4:  fn(SealTag<4, 4>{}); return;
        case kv::Format::seal42: fn(SealTag<4, 2>{}); return;
        case kv::Format::seal3:  fn(SealTag<3, 3>{}); return;
        case kv::Format::seal2:  fn(SealTag<2, 2>{}); return;
        default: SEPPIA_CHECK(false, "attn: not a sealed KV format");
    }
}

template <int LutMode>
__host__ __device__ __forceinline__ constexpr int seal_lut_bytes() {
    if constexpr (LutMode == 2) return 32 * 32 * 2 * 2;
    return LutMode == 1 ? (512 * 32 * 2 * 2) : (1024 * 2);
}

template <int LutMode>
__device__ __forceinline__ void fill_seal_lut(uint16_t* lut, int tid, int nt) {
    if constexpr (LutMode == 2) {
        auto* const lut32 = reinterpret_cast<uint32_t*>(lut);
        for (int i = tid; i < 32 * 32; i += nt) {
            const uint32_t p = static_cast<uint32_t>(i >> 5);
            const uint32_t pair = static_cast<uint32_t>(k_cptc10_tab64_f16_c[2u * p]) |
                                  (static_cast<uint32_t>(k_cptc10_tab64_f16_c[2u * p + 1u]) << 16);
            lut32[i] = pair;
        }
    } else if constexpr (LutMode == 1) {
        // 128-bit warp-broadcast fill: 8-lane STS.128 quarters hit 32 distinct SMEM banks (0 conflicts).
        constexpr int k_u4_per_p = 8;
        constexpr int k_p_per_step = 4;
        auto* const lut4 = reinterpret_cast<uint4*>(lut);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nw = nt >> 5;
        const int p_off = lane / k_u4_per_p;
        const int c4 = lane & (k_u4_per_p - 1);
        for (int p_base = warp * 32; p_base < 512; p_base += nw * 32) {
            const uint32_t p_my = static_cast<uint32_t>(p_base + lane);
            const uint32_t my_pair = static_cast<uint32_t>(cptc10_f16(2u * p_my)) |
                                     (static_cast<uint32_t>(cptc10_f16(2u * p_my + 1u)) << 16);
#pragma unroll
            for (int g = 0; g < 32; g += k_p_per_step) {
                const uint32_t pair = __shfl_sync(0xFFFFFFFFu, my_pair, g + p_off);
                lut4[(p_base + g + p_off) * k_u4_per_p + c4] = make_uint4(pair, pair, pair, pair);
            }
        }
    } else {
        for (int w = tid; w < 1024; w += nt) {
            lut[w] = cptc10_f16(static_cast<uint32_t>(w));
        }
    }
}

template <int LutMode>
__device__ __forceinline__ uint16_t read_seal_lut(const uint16_t* lut, uint32_t w, int lane) {
    if constexpr (LutMode == 2) {
        const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
        const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
        const uint32_t h = x0 + x1;
        const uint32_t idx = (h < 64u) ? h : (126u - h);
        const uint16_t mag = lut[((idx >> 1) << 6) | (static_cast<uint32_t>(lane) << 1) | (idx & 1u)];
        return (h < 64u) ? mag : static_cast<uint16_t>(mag | 0x8000u);
    } else if constexpr (LutMode == 1) {
        // Bank (addr/4)%32 == lane with pairs packed per 4B bank word -> 0% bank conflicts.
        return lut[((w >> 1) << 6) | (static_cast<uint32_t>(lane) << 1) | (w & 1u)];
    } else {
        return lut[w];
    }
}

template <int B, bool HiWord = false>
__device__ __forceinline__ uint32_t extract_w10(uint32_t s0, uint32_t s1, uint32_t s2, int rel) {
    if constexpr (B == 2) {
        (void)s2;
        return __funnelshift_r(s0, s1, rel) & 0x3FFu;
    } else if constexpr (B == 4) {
        if constexpr (HiWord) {
            (void)s0;
            return __funnelshift_r(s1, s2, rel) & 0x3FFu;
        } else {
            (void)s2;
            return __funnelshift_r(s0, s1, rel) & 0x3FFu;
        }
    } else {
        const uint32_t lo = (rel < 32) ? s0 : s1;
        const uint32_t hi = (rel < 32) ? s1 : s2;
        return __funnelshift_r(lo, hi, rel & 31) & 0x3FFu;
    }
}

template <int B, int LutMode, bool Masked>
__device__ __forceinline__ void decode_cptc_slice_impl(const uint32_t (&w0)[B],
                                                       const uint32_t (&w1)[B], int ks,
                                                       const uint16_t* lut, int lane,
                                                       uint32_t qmask, uint32_t (&a)[4]) {
    const int base_lane = lane & ~3;
    const int t4 = lane & 3;
    constexpr int k_nw_tok = 4 * B;
    const int word0 = (B * 16 * ks) >> 5;
    const int wi0 = word0;
    const int wi1 = (word0 + 1) % k_nw_tok;
    const int wi2 = (word0 + 2) % k_nw_tok;

    const int rel_base = (B * 16 * ks) - (32 * word0);
    const int r0 = rel_base + B * (2 * t4);
    const int r1 = rel_base + B * (2 * t4 + 1);
    const int r2 = (B == 4) ? r0 : (rel_base + B * (2 * t4 + 8));
    const int r3 = (B == 4) ? r1 : (rel_base + B * (2 * t4 + 9));

    const uint32_t hw = static_cast<uint32_t>(lane >> 4);
    const bool act0 = !Masked || (((qmask >> hw) & 1u) != 0u);
    const bool act1 = !Masked || (((qmask >> (2u + hw)) & 1u) != 0u);

    a[0] = 0u;
    a[1] = 0u;
    a[2] = 0u;
    a[3] = 0u;

    if (!Masked || (qmask & 0x3u) != 0u) {
        const uint32_t k0_s0 = __shfl_sync(0xFFFFFFFFu, w0[wi0 % B], base_lane | (wi0 / B));
        const uint32_t k0_s1 = __shfl_sync(0xFFFFFFFFu, w0[wi1 % B], base_lane | (wi1 / B));
        uint32_t k0_s2 = 0u;
        if constexpr (B >= 3) {
            k0_s2 = __shfl_sync(0xFFFFFFFFu, w0[wi2 % B], base_lane | (wi2 / B));
        }
        if (act0) {
            const uint16_t h0a =
                read_seal_lut<LutMode>(lut, extract_w10<B, false>(k0_s0, k0_s1, k0_s2, r0), lane);
            const uint16_t h0b =
                read_seal_lut<LutMode>(lut, extract_w10<B, false>(k0_s0, k0_s1, k0_s2, r1), lane);
            const uint16_t h2a =
                read_seal_lut<LutMode>(lut, extract_w10<B, true>(k0_s0, k0_s1, k0_s2, r2), lane);
            const uint16_t h2b =
                read_seal_lut<LutMode>(lut, extract_w10<B, true>(k0_s0, k0_s1, k0_s2, r3), lane);
            a[0] = static_cast<uint32_t>(h0a) | (static_cast<uint32_t>(h0b) << 16);
            a[2] = static_cast<uint32_t>(h2a) | (static_cast<uint32_t>(h2b) << 16);
        }
    }
    if (!Masked || (qmask & 0xCu) != 0u) {
        const uint32_t k1_s0 = __shfl_sync(0xFFFFFFFFu, w1[wi0 % B], base_lane | (wi0 / B));
        const uint32_t k1_s1 = __shfl_sync(0xFFFFFFFFu, w1[wi1 % B], base_lane | (wi1 / B));
        uint32_t k1_s2 = 0u;
        if constexpr (B >= 3) {
            k1_s2 = __shfl_sync(0xFFFFFFFFu, w1[wi2 % B], base_lane | (wi2 / B));
        }
        if (act1) {
            const uint16_t h1a =
                read_seal_lut<LutMode>(lut, extract_w10<B, false>(k1_s0, k1_s1, k1_s2, r0), lane);
            const uint16_t h1b =
                read_seal_lut<LutMode>(lut, extract_w10<B, false>(k1_s0, k1_s1, k1_s2, r1), lane);
            const uint16_t h3a =
                read_seal_lut<LutMode>(lut, extract_w10<B, true>(k1_s0, k1_s1, k1_s2, r2), lane);
            const uint16_t h3b =
                read_seal_lut<LutMode>(lut, extract_w10<B, true>(k1_s0, k1_s1, k1_s2, r3), lane);
            a[1] = static_cast<uint32_t>(h1a) | (static_cast<uint32_t>(h1b) << 16);
            a[3] = static_cast<uint32_t>(h3a) | (static_cast<uint32_t>(h3b) << 16);
        }
    }
}

template <int B, int LutMode>
__device__ __forceinline__ void decode_cptc_slice(const uint32_t (&w0)[B], const uint32_t (&w1)[B],
                                                  int ks, const uint16_t* lut, int lane,
                                                  uint32_t (&a)[4]) {
    decode_cptc_slice_impl<B, LutMode, false>(w0, w1, ks, lut, lane, 0xFu, a);
}

template <int B, int LutMode>
__device__ __forceinline__ void decode_cptc_slice_masked(const uint32_t (&w0)[B],
                                                         const uint32_t (&w1)[B], int ks,
                                                         const uint16_t* lut, int lane,
                                                         uint32_t qmask, uint32_t (&a)[4]) {
    decode_cptc_slice_impl<B, LutMode, true>(w0, w1, ks, lut, lane, qmask, a);
}

template <int B, l2::Evict E>
__device__ __forceinline__ void load_cptc_half_blk(const char* blk, uint32_t (&w0)[B],
                                                   uint32_t (&w1)[B], uint32_t& sc_pair, int lane,
                                                   uint64_t pol) {
    if constexpr (B == 4) {
        const uint4 u0 = ld_blk16<true, E>(blk + 16 * lane, pol);
        const uint4 u1 = ld_blk16<true, E>(blk + 512 + 16 * lane, pol);
        w0[0] = u0.x; w0[1] = u0.y; w0[2] = u0.z; w0[3] = u0.w;
        w1[0] = u1.x; w1[1] = u1.y; w1[2] = u1.z; w1[3] = u1.w;
    } else if constexpr (B == 3) {
        const int off0 = 12 * lane;
        const int off1 = 384 + 12 * lane;
        w0[0] = ld_blk4<true, E>(blk + off0 + 0, pol);
        w0[1] = ld_blk4<true, E>(blk + off0 + 4, pol);
        w0[2] = ld_blk4<true, E>(blk + off0 + 8, pol);
        w1[0] = ld_blk4<true, E>(blk + off1 + 0, pol);
        w1[1] = ld_blk4<true, E>(blk + off1 + 4, pol);
        w1[2] = ld_blk4<true, E>(blk + off1 + 8, pol);
    } else {
        const uint2 u0 = ld_blk8<true, E>(blk + 8 * lane, pol);
        const uint2 u1 = ld_blk8<true, E>(blk + 256 + 8 * lane, pol);
        w0[0] = u0.x; w0[1] = u0.y;
        w1[0] = u1.x; w1[1] = u1.y;
    }
    const int gid = lane >> 2;
    const auto* const sc = reinterpret_cast<const uint16_t*>(blk + B * 256);
    const uint16_t s0 = __ldg(sc + gid);
    const uint16_t s1 = __ldg(sc + gid + 8);
    sc_pair = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 16);
}

template <int B, l2::Evict E>
__device__ __forceinline__ void load_cptc_half_blk_masked(const char* blk, uint32_t (&w0)[B],
                                                          uint32_t (&w1)[B], uint32_t& sc_pair,
                                                          int lane, uint64_t pol, uint32_t qmask) {
    const uint32_t hw = static_cast<uint32_t>(lane >> 4);
    const bool act0 = ((qmask >> hw) & 1u) != 0u;
    const bool act1 = ((qmask >> (2u + hw)) & 1u) != 0u;
#pragma unroll
    for (int i = 0; i < B; ++i) {
        w0[i] = 0u;
        w1[i] = 0u;
    }
    if ((qmask & 0x3u) != 0u && act0) {
        if constexpr (B == 4) {
            const uint4 u0 = ld_blk16<true, E>(blk + 16 * lane, pol);
            w0[0] = u0.x; w0[1] = u0.y; w0[2] = u0.z; w0[3] = u0.w;
        } else if constexpr (B == 3) {
            const int off0 = 12 * lane;
            w0[0] = ld_blk4<true, E>(blk + off0 + 0, pol);
            w0[1] = ld_blk4<true, E>(blk + off0 + 4, pol);
            w0[2] = ld_blk4<true, E>(blk + off0 + 8, pol);
        } else {
            const uint2 u0 = ld_blk8<true, E>(blk + 8 * lane, pol);
            w0[0] = u0.x; w0[1] = u0.y;
        }
    }
    if ((qmask & 0xCu) != 0u && act1) {
        if constexpr (B == 4) {
            const uint4 u1 = ld_blk16<true, E>(blk + 512 + 16 * lane, pol);
            w1[0] = u1.x; w1[1] = u1.y; w1[2] = u1.z; w1[3] = u1.w;
        } else if constexpr (B == 3) {
            const int off1 = 384 + 12 * lane;
            w1[0] = ld_blk4<true, E>(blk + off1 + 0, pol);
            w1[1] = ld_blk4<true, E>(blk + off1 + 4, pol);
            w1[2] = ld_blk4<true, E>(blk + off1 + 8, pol);
        } else {
            const uint2 u1 = ld_blk8<true, E>(blk + 256 + 8 * lane, pol);
            w1[0] = u1.x; w1[1] = u1.y;
        }
    }
    const int gid = lane >> 2;
    const auto* const sc = reinterpret_cast<const uint16_t*>(blk + B * 256);
    const uint16_t s0 = act0 ? __ldg(sc + gid) : 0u;
    const uint16_t s1 = act1 ? __ldg(sc + gid + 8) : 0u;
    sc_pair = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 16);
}

template <int Ntn>
struct SealSoft {
    float acc[8][Ntn][4];
    float m[Ntn][2];
    float l[Ntn][2];

    __device__ __forceinline__ void init() {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                m[nn][h] = k_neg_init;
                l[nn][h] = 0.0f;
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[dt][nn][v] = 0.0f;
        }
    }

    __device__ __forceinline__ void update_max(const float (&s)[Ntn][4]) {
        bool grow = false;
        float fac[Ntn][2];
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = fmaxf(s[nn][h], s[nn][h + 2]);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
                const float mn = fmaxf(m[nn][h], mx);
                fac[nn][h] = ex2_approx_ftz(m[nn][h] - mn);
                grow |= (mn > m[nn][h]);
                m[nn][h] = mn;
                l[nn][h] *= fac[nn][h];
            }
        }
        if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < Ntn; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) acc[dt][nn][v] *= fac[nn][v & 1];
        }
    }

    __device__ __forceinline__ void exp_weights_scaled(const float (&s)[Ntn][4], float av0,
                                                       float av1, uint32_t (&pb)[Ntn][2],
                                                       float (&pj)[Ntn][2]) {
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            const float p0 = ex2_approx_ftz(s[nn][0] - m[nn][0]);
            const float p1 = ex2_approx_ftz(s[nn][1] - m[nn][1]);
            const float p2 = ex2_approx_ftz(s[nn][2] - m[nn][0]);
            const float p3 = ex2_approx_ftz(s[nn][3] - m[nn][1]);
            l[nn][0] += p0 + p2;
            l[nn][1] += p1 + p3;
            float b0 = p0 + p2;
            float b1 = p1 + p3;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                b0 += __shfl_xor_sync(0xFFFFFFFFu, b0, o);
                b1 += __shfl_xor_sync(0xFFFFFFFFu, b1, o);
            }
            pj[nn][0] = b0;
            pj[nn][1] = b1;
            pb[nn][0] = movmatrix_x1(pack_f16x2(p0 * av0, p1 * av0));
            pb[nn][1] = movmatrix_x1(pack_f16x2(p2 * av1, p3 * av1));
        }
    }
};

template <int B_K, int B_V, int Ntn, l2::Evict Evict, int LutMode, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_seal_block_direct(
    const char* kb, const char* vb, const char* ab, uint64_t pol, const __half* qh_base, int qhs,
    int n_qrows, float* s_dot_k, const uint16_t* lut, QFragFn&& qfrag, FixFn&& fix,
    SealSoft<Ntn>& st, int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    uint32_t k0[B_K], k1[B_K];
    uint32_t ks = 0u;
    load_cptc_half_blk<B_K, Evict>(kb, k0, k1, ks, lane, pol);
    const uint32_t uk = __ldg(reinterpret_cast<const uint16_t*>(ab + 2 * lane));
    const uint32_t mk_mv = __ldg(reinterpret_cast<const uint32_t*>(ab + 128));
    const float mk = bf16_bits_to_f32(static_cast<uint16_t>(mk_mv & 0xFFFFu));

    float muk[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int u = static_cast<int>((uk >> (4 * e)) & 0xFu);
        muk[e] = mk * static_cast<float>(u - 8);
    }
    for (int row = 0; row < n_qrows; ++row) {
        const uint2 qv = *reinterpret_cast<const uint2*>(qh_base + row * qhs + 4 * lane);
        const float2 q01 = unpack_f16x2(qv.x);
        const float2 q23 = unpack_f16x2(qv.y);
        float d = fmaf(q01.x, muk[0], fmaf(q01.y, muk[1], fmaf(q23.x, muk[2], q23.y * muk[3])));
        d = warp_reduce_sum(d);
        if (lane == 0) s_dot_k[row] = d;
    }
    __syncwarp();

    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int ksl = 0; ksl < 8; ++ksl) {
        uint32_t a[4];
        decode_cptc_slice<B_K, LutMode>(k0, k1, ksl, lut, lane, a);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a, qfrag(nn, ksl, 0), qfrag(nn, ksl, 1));
        }
    }

    const float ak0 = bf16_bits_to_f32(static_cast<uint16_t>(ks & 0xFFFFu));
    const float ak1 = bf16_bits_to_f32(static_cast<uint16_t>(ks >> 16));
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            const float ak = (v >> 1) ? ak1 : ak0;
            const float dot_k = (row < n_qrows) ? s_dot_k[row] : 0.0f;
            const float sc = fmaf(ak, s[nn][v], dot_k) * k_q_scale;
            s[nn][v] = fix(key, row, sc);
        }
    }

    st.update_max(s);

    uint32_t v0[B_V], v1[B_V];
    uint32_t vs = 0u;
    load_cptc_half_blk<B_V, Evict>(vb, v0, v1, vs, lane, pol);
    const uint32_t uv_lane = __ldg(reinterpret_cast<const uint16_t*>(ab + 64 + 2 * lane));

    const float av0 = bf16_bits_to_f32(static_cast<uint16_t>(vs & 0xFFFFu));
    const float av1 = bf16_bits_to_f32(static_cast<uint16_t>(vs >> 16));
    uint32_t pb[Ntn][2];
    float pj[Ntn][2];
    st.exp_weights_scaled(s, av0, av1, pb, pj);

    const float mv = bf16_bits_to_f32(static_cast<uint16_t>(mk_mv >> 16));
    const int uv_nib_sh = 4 * (gid & 3);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t raw[4];
        decode_cptc_slice<B_V, LutMode>(v0, v1, dt, lut, lane, raw);
        // Transpose [16 keys x 16 dims] -> [16 dims x 16 keys] in registers via 4x movmatrix_x1.
        uint32_t av[4];
        av[0] = movmatrix_x1(raw[0]);
        av[1] = movmatrix_x1(raw[2]);
        av[2] = movmatrix_x1(raw[1]);
        av[3] = movmatrix_x1(raw[3]);
        const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + (gid >> 2));
        const uint32_t uv1_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + 2 + (gid >> 2));
        const float muv0 = mv * static_cast<float>(static_cast<int>((uv0_w >> uv_nib_sh) & 0xFu) - 8);
        const float muv1 = mv * static_cast<float>(static_cast<int>((uv1_w >> uv_nib_sh) & 0xFu) - 8);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(st.acc[dt][nn], av, pb[nn][0], pb[nn][1]);
            st.acc[dt][nn][0] = fmaf(pj[nn][0], muv0, st.acc[dt][nn][0]);
            st.acc[dt][nn][1] = fmaf(pj[nn][1], muv0, st.acc[dt][nn][1]);
            st.acc[dt][nn][2] = fmaf(pj[nn][0], muv1, st.acc[dt][nn][2]);
            st.acc[dt][nn][3] = fmaf(pj[nn][1], muv1, st.acc[dt][nn][3]);
        }
    }
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) {
    return pack_f16x2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
}

template <int Ntn, class QFragFn, class FixFn>
__device__ __forceinline__ void attend_bf16_block(const uint16_t* k_blk, const uint16_t* v_blk,
                                                  int valid_keys, QFragFn&& qfrag, FixFn&& fix,
                                                  SealSoft<Ntn>& st, int lane) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const bool v0 = (gid < valid_keys);
    const bool v1 = (gid + 8 < valid_keys);

    float s[Ntn][4];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) s[nn][0] = s[nn][1] = s[nn][2] = s[nn][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int off_a = 16 * ks + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t a[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            a[0] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + gid * k_d + off_a));
            a[2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + gid * k_d + off_b));
        }
        if (v1) {
            a[1] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_d + off_a));
            a[3] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_d + off_b));
        }
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(s[nn], a, qfrag(nn, ks, 0), qfrag(nn, ks, 1));
        }
    }

#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int key = gid + (v >> 1) * 8;
            const int row = 8 * nn + 2 * t4 + (v & 1);
            s[nn][v] = fix(key, row, s[nn][v] * k_q_scale);
        }
    }

    st.update_max(s);

    uint32_t pb[Ntn][2];
#pragma unroll
    for (int nn = 0; nn < Ntn; ++nn) {
        const float p0 = ex2_approx_ftz(s[nn][0] - st.m[nn][0]);
        const float p1 = ex2_approx_ftz(s[nn][1] - st.m[nn][1]);
        const float p2 = ex2_approx_ftz(s[nn][2] - st.m[nn][0]);
        const float p3 = ex2_approx_ftz(s[nn][3] - st.m[nn][1]);
        st.l[nn][0] += p0 + p2;
        st.l[nn][1] += p1 + p3;
        pb[nn][0] = movmatrix_x1(pack_f16x2(p0, p1));
        pb[nn][1] = movmatrix_x1(pack_f16x2(p2, p3));
    }

#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int off_a = 16 * dt + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t raw[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            raw[0] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + gid * k_d + off_a));
            raw[2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + gid * k_d + off_b));
        }
        if (v1) {
            raw[1] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_d + off_a));
            raw[3] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_d + off_b));
        }
        uint32_t av[4];
        av[0] = movmatrix_x1(raw[0]);
        av[1] = movmatrix_x1(raw[2]);
        av[2] = movmatrix_x1(raw[1]);
        av[3] = movmatrix_x1(raw[3]);
#pragma unroll
        for (int nn = 0; nn < Ntn; ++nn) {
            mma_m16n8k16_f16(st.acc[dt][nn], av, pb[nn][0], pb[nn][1]);
        }
    }
}

template <class GateFn>
__device__ __forceinline__ void write_seal_row(float (&x)[4], __nv_bfloat16* out,
                                               GateFn&& gate_logit, int lane) {
    unrotate_seal(x, lane);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int dim = 4 * lane + e;
        y[e] = round_bf16(x[e]) * sigmoid_fast(gate_logit(dim));
    }
    reinterpret_cast<uint2*>(out)[lane] = make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]));
}

template <int B>
struct ViterbiWarpSmem {
    static constexpr int k_ns = 1 << (10 - B);
    static constexpr int k_cost_stride = (B == 4) ? (k_ns + 4) : k_ns;
    static constexpr int k_bp_row_bytes = (B == 4) ? 32 : 64;
    static constexpr int k_cost_off = 0;
    static constexpr int k_z_off = k_cost_off + 2 * k_cost_stride * 4;
    static constexpr int k_bp_off = k_z_off + ((B == 2) ? (128 * 4) : 0);
    static constexpr int k_bytes = k_bp_off + 128 * k_bp_row_bytes;
    static_assert(k_bp_off % 16 == 0);
    static_assert(k_bytes % 16 == 0);
};

template <int B>
__device__ __forceinline__ int viterbi_cost_idx(int s) {
    if constexpr (B == 4) {
        return s + ((s >> 5) << 2);
    } else {
        return s;
    }
}

__device__ __forceinline__ void seal_viterbi_warp_b2(const float (&z_lane)[4], uint32_t* dst_words,
                                                     char* smem_warp, int lane) {
    constexpr int k_ns = 256;
    constexpr int k_smask = k_ns - 1;
    constexpr int k_nb = 4;
    constexpr int k_spl = k_ns / 32;
    constexpr int k_pad = 12;
    using V = ViterbiWarpSmem<2>;

    auto* const cost_buf = reinterpret_cast<float*>(smem_warp + V::k_cost_off);
    auto* const s_z = reinterpret_cast<float*>(smem_warp + V::k_z_off);
    auto* const bp_raw = reinterpret_cast<uint8_t*>(smem_warp + V::k_bp_off);

#pragma unroll
    for (int e = 0; e < 4; ++e) s_z[4 * lane + e] = z_lane[e];

    uint32_t cb[16];
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        const int idx0 = 2 * q;
        const int idx1 = 2 * q + 1;
        const int sp0 = lane + 32 * (idx0 >> 2);
        const int p0 = idx0 & (k_nb - 1);
        const int sp1 = lane + 32 * (idx1 >> 2);
        const int p1 = idx1 & (k_nb - 1);
        const uint16_t h0 = cptc10_f16(static_cast<uint32_t>((sp0 << 2) | p0));
        const uint16_t h1 = cptc10_f16(static_cast<uint32_t>((sp1 << 2) | p1));
        cb[q] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }

    auto dp_step = [&](const float* cur_c, float* nxt_c, float zd, int bp_row) {
        uint32_t bp_pack = 0u;
#pragma unroll
        for (int k = 0; k < k_spl; ++k) {
            const int sp = lane + 32 * k;
            const int base = (sp << 2) & k_smask;
            float best_c = 1e30f;
            uint32_t best_p = 0u;
            const float4 cv = *reinterpret_cast<const float4*>(cur_c + base);
            const int q0 = k * 2;
            const float2 c01 = unpack_f16x2(cb[q0]);
            const float2 c23 = unpack_f16x2(cb[q0 + 1]);
            const float d0 = zd - c01.x;
            const float d1 = zd - c01.y;
            const float d2 = zd - c23.x;
            const float d3 = zd - c23.y;
            const float cand0 = fmaf(d0, d0, cv.x);
            const float cand1 = fmaf(d1, d1, cv.y);
            const float cand2 = fmaf(d2, d2, cv.z);
            const float cand3 = fmaf(d3, d3, cv.w);
            if (cand0 < best_c) {
                best_c = cand0;
                best_p = 0u;
            }
            if (cand1 < best_c) {
                best_c = cand1;
                best_p = 1u;
            }
            if (cand2 < best_c) {
                best_c = cand2;
                best_p = 2u;
            }
            if (cand3 < best_c) {
                best_c = cand3;
                best_p = 3u;
            }
            nxt_c[sp] = best_c;
            bp_pack |= (best_p << (2 * k));
        }
        if (bp_row >= 0) {
            reinterpret_cast<uint16_t*>(bp_raw)[bp_row * 32 + lane] = static_cast<uint16_t>(bp_pack);
        }
    };

    auto read_bp = [&](int row, int s) -> uint32_t {
        const int l = s & 31;
        const int k = s >> 5;
        return (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(bp_raw)[row * 32 + l]) >>
                (2 * k)) &
               0x3u;
    };

#pragma unroll
    for (int k = 0; k < k_spl; ++k) cost_buf[lane + 32 * k] = 0.0f;
    __syncwarp();

    int ping = 0;
#pragma unroll 1
    for (int step = 0; step < 2 * k_pad; ++step) {
        const int d = (128 - k_pad + step) & 127;
        dp_step(cost_buf + ping * V::k_cost_stride, cost_buf + (1 - ping) * V::k_cost_stride,
                s_z[d], step >= k_pad ? (step - k_pad) : -1);
        ping = 1 - ping;
        __syncwarp();
    }

    float best_end = 1e30f;
    int best_s = 0;
#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        const float c = cost_buf[ping * V::k_cost_stride + s];
        if (c < best_end) {
            best_end = c;
            best_s = s;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_end, o);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
        if (oc < best_end || (oc == best_end && os < best_s)) {
            best_end = oc;
            best_s = os;
        }
    }

    int s_init = best_s;
    if (lane == 0) {
        for (int step = k_pad - 1; step >= 0; --step) {
            const uint32_t p = read_bp(step, s_init);
            s_init = ((s_init << 2) | static_cast<int>(p)) & k_smask;
        }
    }
    s_init = __shfl_sync(0xFFFFFFFFu, s_init, 0);

#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        cost_buf[s] = (s == s_init) ? 0.0f : 1e30f;
    }
    __syncwarp();

    ping = 0;
#pragma unroll 1
    for (int d = 0; d < 128; ++d) {
        dp_step(cost_buf + ping * V::k_cost_stride, cost_buf + (1 - ping) * V::k_cost_stride,
                s_z[d], d);
        ping = 1 - ping;
        __syncwarp();
    }

    auto* const s_out = reinterpret_cast<uint32_t*>(cost_buf);
    if (lane < 8) s_out[lane] = 0u;
    __syncwarp();

    if (lane == 0) {
        int s = s_init;
        for (int d = 127; d >= 0; --d) {
            const uint32_t p = read_bp(d, s);
            const int bit = 2 * d;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            s_out[wi] |= (p << sh);
            s = ((s << 2) | static_cast<int>(p)) & k_smask;
        }
    }
    __syncwarp();

    if (lane < 8) dst_words[lane] = s_out[lane];
    __syncwarp();
}

template <int B>
__device__ __forceinline__ void predecode_viterbi_cb(int lane, float (&cb_f32)[32]) {
    constexpr int k_nb = 1 << B;
#pragma unroll
    for (int idx = 0; idx < 32; ++idx) {
        const int sp = lane + 32 * (idx >> B);
        const int p = idx & (k_nb - 1);
        const uint16_t h = cptc10_f16(static_cast<uint32_t>((sp << B) | p));
        cb_f32[idx] = __half2float(__ushort_as_half(h));
    }
}

template <int B>
__device__ __forceinline__ void seal_viterbi_warp(const float (&z_lane)[4],
                                                  const float (&cb_f32)[32], uint32_t* dst_words,
                                                  char* smem_warp, int lane) {
    static_assert(B == 3 || B == 4);
    constexpr int k_ns = 1 << (10 - B);
    constexpr int k_smask = k_ns - 1;
    constexpr int k_nb = 1 << B;
    constexpr int k_spl = k_ns / 32;
    constexpr int k_pad = 12;
    using V = ViterbiWarpSmem<B>;

    auto* const cost_buf = reinterpret_cast<float*>(smem_warp + V::k_cost_off);
    auto* const bp_raw = reinterpret_cast<uint8_t*>(smem_warp + V::k_bp_off);

    auto fetch_z = [&](int d) -> float {
        const int e = d & 3;
        const float z01 = (e & 1) ? z_lane[1] : z_lane[0];
        const float z23 = (e & 1) ? z_lane[3] : z_lane[2];
        const float zv = (e & 2) ? z23 : z01;
        return __shfl_sync(0xFFFFFFFFu, zv, d >> 2);
    };

    auto dp_step = [&](const float* cur_c, float* nxt_c, float zd, int bp_row) {
        uint32_t bp_pack = 0u;
#pragma unroll
        for (int k = 0; k < k_spl; ++k) {
            const int sp = lane + 32 * k;
            const int base = (sp << B) & k_smask;
            const int base_idx = viterbi_cost_idx<B>(base);
            float grp_c[k_nb / 4];
            uint32_t grp_p[k_nb / 4];
#pragma unroll
            for (int p4 = 0; p4 < k_nb / 4; ++p4) {
                const float4 cv = *reinterpret_cast<const float4*>(cur_c + base_idx + 4 * p4);
                const int cb0 = k * k_nb + 4 * p4;
                const float d0 = zd - cb_f32[cb0 + 0];
                const float d1 = zd - cb_f32[cb0 + 1];
                const float d2 = zd - cb_f32[cb0 + 2];
                const float d3 = zd - cb_f32[cb0 + 3];
                const float c0 = fmaf(d0, d0, cv.x);
                const float c1 = fmaf(d1, d1, cv.y);
                const float c2 = fmaf(d2, d2, cv.z);
                const float c3 = fmaf(d3, d3, cv.w);

                const bool lt01 = (c1 < c0);
                const float m01 = lt01 ? c1 : c0;
                const uint32_t p01 = static_cast<uint32_t>(4 * p4) + (lt01 ? 1u : 0u);

                const bool lt23 = (c3 < c2);
                const float m23 = lt23 ? c3 : c2;
                const uint32_t p23 = static_cast<uint32_t>(4 * p4 + 2) + (lt23 ? 1u : 0u);

                const bool lt0123 = (m23 < m01);
                grp_c[p4] = lt0123 ? m23 : m01;
                grp_p[p4] = lt0123 ? p23 : p01;
            }
            float tc = 0.0f;
            uint32_t tp = 0u;
            if constexpr (k_nb == 8) {
                const bool lt = (grp_c[1] < grp_c[0]);
                tc = lt ? grp_c[1] : grp_c[0];
                tp = lt ? grp_p[1] : grp_p[0];
            } else {
                static_assert(k_nb == 16);
                const bool lta = (grp_c[1] < grp_c[0]);
                const float ca = lta ? grp_c[1] : grp_c[0];
                const uint32_t pa = lta ? grp_p[1] : grp_p[0];
                const bool ltb = (grp_c[3] < grp_c[2]);
                const float cb = ltb ? grp_c[3] : grp_c[2];
                const uint32_t pb = ltb ? grp_p[3] : grp_p[2];
                const bool ltab = (cb < ca);
                tc = ltab ? cb : ca;
                tp = ltab ? pb : pa;
            }
            const bool valid = (tc < 1e30f);
            const float best_c = valid ? tc : 1e30f;
            const uint32_t best_p = valid ? tp : 0u;
            nxt_c[viterbi_cost_idx<B>(sp)] = best_c;
            bp_pack |= (best_p << (4 * k));
        }
        if (bp_row >= 0) {
            if constexpr (B == 4) {
                bp_raw[bp_row * 32 + lane] = static_cast<uint8_t>(bp_pack);
            } else {
                reinterpret_cast<uint16_t*>(bp_raw)[bp_row * 32 + lane] =
                    static_cast<uint16_t>(bp_pack);
            }
        }
    };

    auto read_bp = [&](int row, int s) -> uint32_t {
        const int l = s & 31;
        const int k = s >> 5;
        if constexpr (B == 4) {
            return (static_cast<uint32_t>(bp_raw[row * 32 + l]) >> (4 * k)) & 0xFu;
        } else {
            return (static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(bp_raw)[row * 32 + l]) >>
                    (4 * k)) &
                   0x7u;
        }
    };

#pragma unroll
    for (int k = 0; k < k_spl; ++k) cost_buf[viterbi_cost_idx<B>(lane + 32 * k)] = 0.0f;
    __syncwarp();

    int ping = 0;
#pragma unroll 1
    for (int step = 0; step < 2 * k_pad; ++step) {
        const int d = (128 - k_pad + step) & 127;
        dp_step(cost_buf + ping * V::k_cost_stride, cost_buf + (1 - ping) * V::k_cost_stride,
                fetch_z(d), step >= k_pad ? (step - k_pad) : -1);
        ping = 1 - ping;
        __syncwarp();
    }

    float best_end = 1e30f;
    int best_s = 0;
#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        const float c = cost_buf[ping * V::k_cost_stride + viterbi_cost_idx<B>(s)];
        if (c < best_end) {
            best_end = c;
            best_s = s;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_end, o);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_s, o);
        if (oc < best_end || (oc == best_end && os < best_s)) {
            best_end = oc;
            best_s = os;
        }
    }

    int s_init = best_s;
    if (lane == 0) {
        for (int step = k_pad - 1; step >= 0; --step) {
            const uint32_t p = read_bp(step, s_init);
            s_init = ((s_init << B) | static_cast<int>(p)) & k_smask;
        }
    }
    s_init = __shfl_sync(0xFFFFFFFFu, s_init, 0);

#pragma unroll
    for (int k = 0; k < k_spl; ++k) {
        const int s = lane + 32 * k;
        cost_buf[viterbi_cost_idx<B>(s)] = (s == s_init) ? 0.0f : 1e30f;
    }
    __syncwarp();

    ping = 0;
#pragma unroll 1
    for (int d = 0; d < 128; ++d) {
        dp_step(cost_buf + ping * V::k_cost_stride, cost_buf + (1 - ping) * V::k_cost_stride,
                fetch_z(d), d);
        ping = 1 - ping;
        __syncwarp();
    }

    auto* const s_out = reinterpret_cast<uint32_t*>(cost_buf);
    if (lane == 0) {
        int s = s_init;
        if constexpr (B == 4) {
            constexpr int k_per_word = 32 / B;
            for (int wi = 4 * B - 1; wi >= 0; --wi) {
                uint32_t w = 0u;
#pragma unroll
                for (int j = k_per_word - 1; j >= 0; --j) {
                    const uint32_t p = read_bp(wi * k_per_word + j, s);
                    w = (w << B) | p;
                    s = ((s << B) | static_cast<int>(p)) & k_smask;
                }
                s_out[wi] = w;
            }
        } else {
            static_assert(B == 3);
            int cur_wi = 4 * B - 1;
            uint32_t cur_w = 0u;
            for (int d = 127; d >= 0; --d) {
                const uint32_t p = read_bp(d, s);
                const int bit = 3 * d;
                const int wi = bit >> 5;
                const int sh = bit & 31;
                if (wi != cur_wi) {
                    if (sh + 3 > 32) cur_w |= (p >> (32 - sh));
                    s_out[cur_wi] = cur_w;
                    cur_wi = wi;
                    cur_w = (p << sh);
                } else {
                    cur_w |= (p << sh);
                }
                s = ((s << B) | static_cast<int>(p)) & k_smask;
            }
            s_out[cur_wi] = cur_w;
        }
    }
    __syncwarp();

    if (lane < 4 * B) dst_words[lane] = s_out[lane];
    __syncwarp();
}

template <int B>
__device__ __forceinline__ void seal_viterbi_warp(const float (&z_lane)[4], uint32_t* dst_words,
                                                  char* smem_warp, int lane) {
    if constexpr (B == 2) {
        seal_viterbi_warp_b2(z_lane, dst_words, smem_warp, lane);
    } else {
        float cb_f32[32];
        predecode_viterbi_cb<B>(lane, cb_f32);
        seal_viterbi_warp<B>(z_lane, cb_f32, dst_words, smem_warp, lane);
    }
}

__device__ __forceinline__ void quantize_bms_mean(const float (&mu)[4], uint16_t& m_bf16,
                                                  uint16_t& u_pack, float (&mu_hat)[4]) {
    const float amax = warp_reduce_max(amax4(mu));
    m_bf16 = f32_to_bf16_bits(amax * (1.0f / 7.0f));
    const float m_val = bf16_bits_to_f32(m_bf16);
    uint32_t pk = 0u;
    if (m_val == 0.0f) {
        pk = 0x8888u;
#pragma unroll
        for (int e = 0; e < 4; ++e) mu_hat[e] = 0.0f;
    } else {
        const float inv_m = 1.0f / m_val;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int u = kvf::clampi(__float2int_rn(mu[e] * inv_m) + 8, 0, 15);
            pk |= static_cast<uint32_t>(u) << (4 * e);
            mu_hat[e] = m_val * static_cast<float>(u - 8);
        }
    }
    u_pack = static_cast<uint16_t>(pk);
}

__device__ __forceinline__ void write_bms_aux(char* aux_blk, int kv, uint16_t u_pack,
                                              uint16_t m_bf16, int lane) {
    reinterpret_cast<uint16_t*>(aux_blk + kv * 64)[lane] = u_pack;
    if (lane == 0) {
        reinterpret_cast<uint16_t*>(aux_blk + 128)[kv] = m_bf16;
        if (kv == 1) {
            *reinterpret_cast<uint32_t*>(aux_blk + 132) = 0u;
            *reinterpret_cast<uint32_t*>(aux_blk + 136) = 0u;
            *reinterpret_cast<uint32_t*>(aux_blk + 140) = 0u;
        }
    }
}

__device__ __forceinline__ void prepare_residual(const float (&x)[4], const float (&mu_hat)[4],
                                                 float (&z_fp16)[4], uint16_t& a_bf16) {
    float r[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) r[e] = x[e] - mu_hat[e];
    const float e_bar = warp_reduce_sum(r[0] + r[1] + r[2] + r[3]) * (1.0f / 128.0f);
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float df = r[e] - e_bar;
        ss = fmaf(df, df, ss);
    }
    const float rho = fmaxf(sqrtf(warp_reduce_sum(ss) * (1.0f / 128.0f)), 1e-12f);
    a_bf16 = f32_to_bf16_bits(rho * (1.0f / k_seal_sigma_c));
    const float inv_scale = k_seal_sigma_c / rho;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        z_fp16[e] = __half2float(__float2half_rn(r[e] * inv_scale));
    }
}

}  // namespace seppia::kernels::attn::detail
