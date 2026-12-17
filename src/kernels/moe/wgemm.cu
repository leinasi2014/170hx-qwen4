#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define SEPPIA_INLINE_LAMBDA __attribute__((always_inline))
#else
#define SEPPIA_INLINE_LAMBDA
#endif

namespace seppia::kernels::moe {
namespace {

using namespace detail;

enum class WgemmMode { up, down };

constexpr int k_fmt_nvfp4 = 0;
constexpr int k_fmt_mxfp8 = 1;
constexpr int k_tn = 128;
constexpr int k_bk = 64;
constexpr int k_nt = 256;
constexpr int k_kch = k_bk / 8;

struct WgemmArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const uint16_t* a = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

template <class AType>
struct Wgemm8BitArgs {
    const uint8_t* codes = nullptr;
    const void* scales = nullptr;
    const float* factors = nullptr;
    const AType* a = nullptr;
    const float* a_scales = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
};

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

template <l2::Evict E>
__device__ __forceinline__ void cp_async8_hinted(void* smem_dst, const void* gmem_src,
                                                 uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_addr(smem_dst);
    if constexpr (l2::k_hinted<E>) {
        asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;"
                     :: "r"(dst), "l"(gmem_src), "l"(pol)
                     : "memory");
    } else {
        (void)pol;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                     :: "r"(dst), "l"(gmem_src)
                     : "memory");
    }
#else
    (void)pol;
    *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#endif
}

__device__ __forceinline__ uint32_t ring_step(uint32_t off, uint32_t size, uint32_t count) {
    return off + size == size * count ? 0u : off + size;
}

template <int k_mt>
__device__ __forceinline__ void zero_acc(float (&acc)[k_mt][2][4]) {
#pragma unroll
    for (int a = 0; a < k_mt; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;
        }
    }
}

__device__ __forceinline__ void accum_scaled_mma(float (&acc)[2][4], const float (&t0)[4],
                                                 const float (&t1)[4], float s0x, float s0y,
                                                 float s1x, float s1y) {
    acc[0][0] = fmaf(t0[0], s0x, acc[0][0]);
    acc[0][1] = fmaf(t0[1], s0y, acc[0][1]);
    acc[0][2] = fmaf(t0[2], s0x, acc[0][2]);
    acc[0][3] = fmaf(t0[3], s0y, acc[0][3]);
    acc[1][0] = fmaf(t1[0], s1x, acc[1][0]);
    acc[1][1] = fmaf(t1[1], s1y, acc[1][1]);
    acc[1][2] = fmaf(t1[2], s1x, acc[1][2]);
    acc[1][3] = fmaf(t1[3], s1y, acc[1][3]);
}

template <bool k_is_fp8>
__device__ __forceinline__ uint2 pack_8bit_x8(const float (&f)[8], float inv_s) {
    if constexpr (k_is_fp8) {
        return make_uint2(
            fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    } else {
        return make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                          f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
    }
}

template <WgemmMode k_mode, int k_k, int k_tm, class AType>
__device__ __forceinline__ void init_a_ptrs_8bit(const AType* a, const RouteWork& w, int pb, int n,
                                                 int tid, const AType* (&asrc)[k_tm / 32],
                                                 int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        const AType* arow = k_mode == WgemmMode::up
                                ? (a + static_cast<std::size_t>(w.pair_token[pb + rr]) * k_k)
                                : (a + static_cast<std::size_t>(pb + rr) * k_k);
        asrc[i] = arow + (tid & 7) * 16;
        asz[i] = r < n ? 16 : 0;
    }
}

template <int k_tm, int k_bk_bytes, class AType>
__device__ __forceinline__ void load_a_stage_8bit(uint32_t a_smem_addr, uint32_t stage,
                                                  uint32_t adst0, const AType* (&asrc)[k_tm / 32],
                                                  const int (&asz)[k_tm / 32]) {
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * 32 * k_bk_bytes),
                   asrc[i], asz[i]);
        asrc[i] += k_bk_bytes;
    }
}

template <bool k_load_nvfp4_scales, int k_code_row_bytes, int k_wcode_bytes, int k_wstride_bytes>
__device__ __forceinline__ void load_w_stage_8bit(unsigned char* w_smem, uint32_t slot,
                                                  uint32_t wdst0, int tid, const uint8_t*& wsrc,
                                                  const uint8_t*& ssrc) {
    unsigned char* ws = w_smem + slot;
    cp_async16(ws + wdst0, wsrc);
    cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * k_wstride_bytes),
               wsrc + static_cast<int64_t>(64) * k_code_row_bytes);
    wsrc += k_wcode_bytes;
    if constexpr (k_load_nvfp4_scales) {
        if (tid < k_tn) {
            cp_async8(ws + tid * k_wstride_bytes + k_wcode_bytes, ssrc);
            ssrc += 8;
        }
    }
}

template <int kH, int kI, weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_k,
          int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt) wgemm_generic_kernel(const WgemmArgs g) {
    constexpr int k_ks = k_k / k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    const std::size_t rb = expert_row_bytes(k_fmt, k_k, g.scales);

    __shared__ __align__(128) uint16_t a_smem[k_tm * k_bk];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int tile_idx = blockIdx.x / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n_tile = blockIdx.x % k_ntiles_n;
    const int n0 = n_tile * k_tn;
    const int mact = min((n + 15) / 16, k_tm / 16);

    std::size_t global_row[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int row = 0;
        if constexpr (k_mode == WgemmMode::up && k_split) {
            const int pair_row = n_tile * 64 + warp * 8 + (lane >> 2);
            row = nt == 0 ? pair_row : (kI + pair_row);
        } else {
            row = n0 + warp * 16 + nt * 8 + (lane >> 2);
        }
        global_row[nt] = static_cast<std::size_t>(e) * k_ne + row;
    }

    const uint16_t* arow[k_tm / 32];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (k_mode == WgemmMode::up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_k;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * k_k;
        }
    }

    uint32_t a_off[k_bk / 16];
#pragma unroll
    for (int kk = 0; kk < k_bk / 16; ++kk) {
        a_off[kk] = static_cast<uint32_t>(2 * swizzle_chunk<k_kch>(lane & 15, kk * 2 + (lane >> 4)));
    }
    const uint32_t a_smem_addr = smem_addr(a_smem);

    float acc[k_tm / 16][2][4];
    zero_acc(acc);

    for (int ks = 0; ks < k_ks; ++ks) {
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
            const int r = (tid >> 3) + 32 * i;
            const int ch = tid & 7;
            auto* dst = reinterpret_cast<uint4*>(a_smem + swizzle_chunk<k_kch>(r, ch));
            if (r < n) {
                *dst = *reinterpret_cast<const uint4*>(arow[i] + ks * k_bk + ch * 8);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int chunk32 = ks * 2 + sub;
            uint32_t w16[2][16];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                decode_row_chunk32<k_fmt>(g.codes + global_row[nt] * rb, g.scales, g.factors, e,
                                          global_row[nt], k_k, chunk32, w16[nt]);
            }
            auto sel4 = [c](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                return c == 0 ? v0 : (c == 1 ? v1 : (c == 2 ? v2 : v3));
            };
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                const int kk = sub * 2 + sk;
                const uint32_t b00 =
                    sel4(w16[0][sk * 8 + 0], w16[0][sk * 8 + 1], w16[0][sk * 8 + 2], w16[0][sk * 8 + 3]);
                const uint32_t b01 =
                    sel4(w16[0][sk * 8 + 4], w16[0][sk * 8 + 5], w16[0][sk * 8 + 6], w16[0][sk * 8 + 7]);
                const uint32_t b10 =
                    sel4(w16[1][sk * 8 + 0], w16[1][sk * 8 + 1], w16[1][sk * 8 + 2], w16[1][sk * 8 + 3]);
                const uint32_t b11 =
                    sel4(w16[1][sk * 8 + 4], w16[1][sk * 8 + 5], w16[1][sk * 8 + 6], w16[1][sk * 8 + 7]);
#pragma unroll
                for (int mt = 0; mt < k_tm / 16; ++mt) {
                    if (mt >= mact) break;
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, a_smem_addr + a_off[kk] +
                                            static_cast<uint32_t>(mt * 16 * k_bk * 2));
                    mma_m16n8k16_bf16(acc[mt][0], a_frag, b00, b01);
                    mma_m16n8k16_bf16(acc[mt][1], a_frag, b10, b11);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                const float g0 = acc[mt][0][2 * half];
                const float u0 = acc[mt][1][2 * half];
                const float g1 = acc[mt][0][2 * half + 1];
                const float u1 = acc[mt][1][2 * half + 1];
                uint16_t* dst = g.out + static_cast<std::size_t>(pb + row) * kI + pair_base;
                dst[0] = f32_to_bf16_bits(swiglu_act<k_softcap>(g0, u0));
                dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(g1, u1));
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half];
                    const float c1 = acc[mt][nt][2 * half + 1];
                    if constexpr (k_mode == WgemmMode::up) {
                        g.out[static_cast<std::size_t>(pb + row) * kI + (n0 + cl) / 2] =
                            f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                    } else {
                        const int dst = g.w.pair_dst[pb + row];
                        *reinterpret_cast<uint32_t*>(g.out + static_cast<std::size_t>(dst) * kH +
                                                     n0 + cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
}

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = __ldg(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        float f[8];
        unpack_bf16x8(buf[i], f);
        qr[i * k_lanes + lane] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
        qr[i] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <int k_tm, class Fn>
__device__ __forceinline__ void dispatch_mact(int mact, Fn&& fn) {
    switch (mact) {
        case 1: if constexpr (1 <= k_tm / 16) fn(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (2 <= k_tm / 16) fn(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (3 <= k_tm / 16) fn(std::integral_constant<int, 3>{}); break;
        case 4: if constexpr (4 <= k_tm / 16) fn(std::integral_constant<int, 4>{}); break;
        case 5: if constexpr (5 <= k_tm / 16) fn(std::integral_constant<int, 5>{}); break;
        case 6: if constexpr (6 <= k_tm / 16) fn(std::integral_constant<int, 6>{}); break;
        case 7: if constexpr (7 <= k_tm / 16) fn(std::integral_constant<int, 7>{}); break;
        default: fn(std::integral_constant<int, k_tm / 16>{}); break;
    }
}

template <int kH, int kI, WgemmMode k_mode, int k_tm, bool k_softcap>
__device__ __forceinline__ void store_wgemm_8bit_epilogue(
    const float (&acc)[k_tm / 16][2][4], int mact, int n, int pb, int n0, int warp, int lane, int c,
    float factor, const float* a_scales, const RouteWork& w, uint16_t* out) {
#pragma unroll
    for (int mt = 0; mt < k_tm / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
            const float xs = k_mode == WgemmMode::up ? __ldg(a_scales + w.pair_token[pb + row])
                                                     : __ldg(a_scales + (pb + row));
            const float row_scale = xs * factor;
            const int dst = k_mode == WgemmMode::down ? w.pair_dst[pb + row] : 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * row_scale;
                const float c1 = acc[mt][nt][2 * half + 1] * row_scale;
                if constexpr (k_mode == WgemmMode::up) {
                    out[static_cast<std::size_t>(pb + row) * kI + (n0 + cl) / 2] =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                } else {
                    *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(dst) * kH + n0 +
                                                 cl) = pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmFp8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = k_fmt == k_fmt_nvfp4 ? 3 : 4;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes = k_fmt == k_fmt_nvfp4 ? 0 : k_tn * k_scale_row_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 4 == 0 && k_smem_bytes <= 101376);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmFp8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_fp8_kernel(const Wgemm8BitArgs<uint8_t> g) {
    using C = WgemmFp8Cfg<k_fmt, k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr bool k_expert_loop = k_tm >= 128;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const TileDesc tile0 = g.w.tiles[tile_idx];
    const int e = tile0.expert;
    if constexpr (k_expert_loop) {
        if (tile_idx > 0 && g.w.tiles[tile_idx - 1].expert == e) return;
    }
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* const wsrc_base =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* const ssrc_base = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;

    if constexpr (k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < C::k_sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / C::k_scale_row_bytes;
            const int col = (id * 4) % C::k_scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * C::k_scale_row_bytes + col);
        }
    }

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / 64.0f)) : 1.0f;

    const int tile_end = [&]() {
        if constexpr (!k_expert_loop) {
            return tile_idx + 1;
        } else {
            int end = tile_idx + 1;
            while (end < tiles_n && g.w.tiles[end].expert == e) ++end;
            return end;
        }
    }();

    for (int ti = tile_idx; ti < tile_end; ++ti) {
        const TileDesc tile = ti == tile_idx ? tile0 : g.w.tiles[ti];
        const int pb = tile.pair_begin;
        const int n = tile.pairs;

        const uint8_t* asrc[k_tm / 32];
        int asz[k_tm / 32];
        init_a_ptrs_8bit<k_mode, k_k, k_tm>(g.a, g.w, pb, n, tid, asrc, asz);
        auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
            load_a_stage_8bit<k_tm, C::k_bk>(a_smem_addr, stage, adst0, asrc, asz);
        };

        const uint8_t* wsrc0 = wsrc_base;
        const uint8_t* ssrc = ssrc_base;
        auto load_w = [&](uint32_t slot) SEPPIA_INLINE_LAMBDA {
            load_w_stage_8bit<k_fmt == k_fmt_nvfp4, C::k_code_row_bytes, C::k_wcode_bytes,
                              C::k_wstride_bytes>(w_smem, slot, wdst0, tid, wsrc0, ssrc);
        };

        if constexpr (k_fmt == k_fmt_mxfp8) {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            cp_async_commit();
            load_w(static_cast<uint32_t>(2 * C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        } else {
            load_w(0u);
            load_a(0u);
            cp_async_commit();
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
            cp_async_commit();
        }

        const int mact = min((n + 15) / 16, k_tm / 16);
        float acc[k_tm / 16][2][4];
        zero_acc(acc);

        auto kloop = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
            constexpr int k_mt = std::decay_t<decltype(mt_c)>::value;
            uint32_t a_rd = 0u;
            uint32_t w_rd = 0u;
            uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
            uint32_t w_wr =
                static_cast<uint32_t>(k_fmt == k_fmt_nvfp4 ? (2 * C::k_w_bytes) : (3 * C::k_w_bytes));

#pragma unroll 1
            for (int ks = 0; ks < k_ks; ++ks) {
                if constexpr (k_fmt == k_fmt_nvfp4) {
                    cp_async_wait<1>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    const unsigned char* ws = w_smem + w_rd;
                    auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                         SEPPIA_INLINE_LAMBDA {
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int row = warp * 16 + nt * 8 + (lane >> 2);
                            const uint16_t sb = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const float2 sf = fp8x::e4m3x2_to_f32x2(sb);
                            const float smax = fmaxf(sf.x, sf.y);
                            const float inv = smax > 0.0f ? (64.0f * __frcp_rn(smax)) : 0.0f;
                            const float r = ((c & 2) ? sf.y : sf.x) * inv;
                            const uint32_t lut =
                                fp8x::f32x4_to_e4m3x4(lut_m0 * r, lut_m1 * r, lut_m2 * r, lut_m3 * r);
                            const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                            const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                            const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                            const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                                ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                            b0[nt] = e2m1x4_lut_e4m3x4(u0, l0_lo, l0_hi);
                            b1[nt] = e2m1x4_lut_e4m3x4(u1, l1_lo, l1_hi);
                        }
                    };
                    uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
                    decode_nv(0, b0_a, b1_a);
                    auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                                      uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                                      SEPPIA_INLINE_LAMBDA {
                        constexpr int kk = std::decay_t<decltype(kk_c)>::value;
                        float2 sm[2];
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int col0 = warp * 16 + nt * 8 + c * 2;
                            const uint32_t s0 = *reinterpret_cast<const uint16_t*>(
                                ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t s1 = *reinterpret_cast<const uint16_t*>(
                                ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes + kk * 2);
                            const uint32_t m0 = max(s0 & 0xFFu, s0 >> 8);
                            const uint32_t m1 = max(s1 & 0xFFu, s1 >> 8);
                            sm[nt] = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(m0 | (m1 << 8)));
                        }
                        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0, a_kk);
                        constexpr int k_mid = k_mt / 2;
#pragma unroll
                        for (int mt = 0; mt < k_mt; ++mt) {
                            uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                            uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                            if (mt + 1 < k_mt) {
                                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                            }
                            if constexpr (kk < 3) {
                                if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                            }
                            float t0[4], t1[4];
                            mma_m16n8k32_e4m3_z(t0, ac, bc0[0], bc1[0]);
                            mma_m16n8k32_e4m3_z(t1, ac, bc0[1], bc1[1]);
                            accum_scaled_mma(acc[mt], t0, t1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                        }
                    };
                    run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
                    run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
                    run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                } else {
                    const uint32_t a_stage = a_smem_addr + a_rd;
                    auto run_half = [&](int sub, const unsigned char* ws) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
                        for (int lkk = 0; lkk < 2; ++lkk) {
                            const int kk = sub * 2 + lkk;
                            uint32_t b0[2], b1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int row = warp * 16 + nt * 8 + (lane >> 2);
                                b0[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                                b1[nt] = *reinterpret_cast<const uint32_t*>(
                                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                            }
                            float s0[2], s1[2];
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int col0 = warp * 16 + nt * 8 + c * 2;
                                s0[nt] = e8m0_to_f32(sc_smem[col0 * C::k_scale_row_bytes + ks * 4 + kk]);
                                s1[nt] = e8m0_to_f32(sc_smem[(col0 + 1) * C::k_scale_row_bytes + ks * 4 + kk]);
                            }
                            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                            uint32_t a0[4], a1[4];
                            ldmatrix_x4(a0, a_kk);
#pragma unroll
                            for (int mt = 0; mt < k_mt; ++mt) {
                                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                                if (mt + 1 < k_mt) {
                                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                                }
                                float t0[4], t1[4];
                                mma_m16n8k32_e4m3_z(t0, ac, b0[0], b1[0]);
                                mma_m16n8k32_e4m3_z(t1, ac, b0[1], b1[1]);
                                accum_scaled_mma(acc[mt], t0, t1, s0[0], s1[0], s0[1], s1[1]);
                            }
                        }
                    };
                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 1 < k_ks) {
                        load_w(w_wr);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(0, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

                    cp_async_wait<2>();
                    __syncthreads();
                    if (ks + 2 < k_ks) {
                        load_a(a_wr);
                        load_w(w_wr);
                        a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                        w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    }
                    cp_async_commit();
                    run_half(1, w_smem + w_rd);
                    w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
                    a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                }
            }
            cp_async_wait<0>();
        };

        dispatch_mact<k_tm>(mact, kloop);
        store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
            acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out);
        if constexpr (k_expert_loop) {
            if (ti + 1 < tile_end) __syncthreads();
        }
    }
}

template <int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 3;
    static constexpr int k_ws = 3;
    static constexpr int k_min_blocks = k_tm <= 32 ? 2 : 1;
    static constexpr int k_code_row_bytes = k_k / 2;
    static constexpr int k_scale_row_bytes = k_k / 16;
    static constexpr int k_wcode_bytes = 64;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_k % k_bk == 0 && k_scale_row_bytes % 8 == 0 && k_smem_bytes <= 101376);
};

template <int kH, int kI, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_k, k_tm>::k_min_blocks)
wgemm_int8_nvfp4_kernel(const Wgemm8BitArgs<int8_t> g) {
    using C = WgemmInt8Cfg<k_k, k_tm>;
    constexpr int k_ks = k_k / C::k_bk;
    constexpr int k_ne = k_mode == WgemmMode::up ? 2 * kI : kH;
    constexpr int k_ntiles_n = k_ne / k_tn;
    constexpr float k_e2m1_int_scale = 20.0f;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / k_ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n0 = (blk % k_ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * k_ne + n0) * C::k_code_row_bytes;
    const uint8_t* scale_tile =
        static_cast<const uint8_t*>(g.scales) + (static_cast<int64_t>(e) * k_ne + n0) * C::k_scale_row_bytes;

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc0 =
        code_tile + static_cast<int64_t>(tid / k_cpr) * C::k_code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 = static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc = scale_tile + static_cast<int64_t>(tid) * C::k_scale_row_bytes;

    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;
    const float factor = __ldg(g.factors + e) * (1.0f / k_e2m1_int_scale);

    const int8_t* asrc[k_tm / 32];
    int asz[k_tm / 32];
    init_a_ptrs_8bit<k_mode, k_k, k_tm>(g.a, g.w, pb, n, tid, asrc, asz);
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
        load_a_stage_8bit<k_tm, C::k_bk>(a_smem_addr, stage, adst0, asrc, asz);
    };
    auto load_w = [&](uint32_t slot) SEPPIA_INLINE_LAMBDA {
        load_w_stage_8bit<true, C::k_code_row_bytes, C::k_wcode_bytes, C::k_wstride_bytes>(
            w_smem, slot, wdst0, tid, wsrc0, ssrc);
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    load_w(static_cast<uint32_t>(C::k_w_bytes));
    load_a(static_cast<uint32_t>(C::k_a_bytes));
    cp_async_commit();

    const int mact = min((n + 15) / 16, k_tm / 16);
    float acc[k_tm / 16][2][4];
    zero_acc(acc);

    auto kloop = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
        constexpr int k_mt = std::decay_t<decltype(mt_c)>::value;
        uint32_t a_rd = 0u;
        uint32_t w_rd = 0u;
        uint32_t a_wr = static_cast<uint32_t>(2 * C::k_a_bytes);
        uint32_t w_wr = static_cast<uint32_t>(2 * C::k_w_bytes);

#pragma unroll 1
        for (int ks = 0; ks < k_ks; ++ks) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < k_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;

            uint2 row_s8[2];
            float row_inv[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint2 s8 = *reinterpret_cast<const uint2*>(
                    ws + row * C::k_wstride_bytes + C::k_wcode_bytes);
                row_s8[nt] = s8;
                const uint32_t sm_byte = max(max_u8x4(s8.x), max_u8x4(s8.y));
                const float smax = e4m3_pos_to_f32(sm_byte);
                row_inv[nt] = smax > 0.0f ? (k_e2m1_int_scale * rcp_approx(smax)) : 0.0f;
            }

            auto decode_nv = [&](int kk, uint32_t (&b0)[2], uint32_t (&b1)[2])
                                 SEPPIA_INLINE_LAMBDA {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int row = warp * 16 + nt * 8 + (lane >> 2);
                    const uint32_t sw = (kk < 2) ? row_s8[nt].x : row_s8[nt].y;
                    const uint32_t shift = ((kk & 1) * 16) + ((c & 2) ? 8 : 0);
                    const uint32_t sb_cur = (sw >> shift) & 0xFFu;
                    const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                    const uint32_t lut = e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                    const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                    const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                    const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                    const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                    const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                    const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                        ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                    b0[nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                    b1[nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
                }
            };

            int32_t tacc[k_mt][2][4];
            uint32_t b0_a[2], b1_a[2], b0_b[2], b1_b[2];
            decode_nv(0, b0_a, b1_a);
            auto run_kk = [&](auto kk_c, const uint32_t (&bc0)[2], const uint32_t (&bc1)[2],
                              uint32_t (&bn0)[2], uint32_t (&bn1)[2])
                              SEPPIA_INLINE_LAMBDA {
                constexpr int kk = std::decay_t<decltype(kk_c)>::value;
                const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
                uint32_t a0[4], a1[4];
                ldmatrix_x4(a0, a_kk);
                constexpr int k_mid = k_mt / 2;
#pragma unroll
                for (int mt = 0; mt < k_mt; ++mt) {
                    uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                    uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                    if (mt + 1 < k_mt) {
                        ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                    }
                    if constexpr (kk < 3) {
                        if (mt == k_mid) decode_nv(kk + 1, bn0, bn1);
                    }
                    if constexpr (kk == 0) {
                        mma_m16n8k32_s8_z(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8_z(tacc[mt][1], ac, bc0[1], bc1[1]);
                    } else {
                        mma_m16n8k32_s8(tacc[mt][0], ac, bc0[0], bc1[0]);
                        mma_m16n8k32_s8(tacc[mt][1], ac, bc0[1], bc1[1]);
                    }
                }
            };
            run_kk(std::integral_constant<int, 0>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 1>{}, b0_b, b1_b, b0_a, b1_a);
            run_kk(std::integral_constant<int, 2>{}, b0_a, b1_a, b0_b, b1_b);
            run_kk(std::integral_constant<int, 3>{}, b0_b, b1_b, b0_a, b1_a);

            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = warp * 16 + nt * 8 + c * 2;
                const uint2 s0 = *reinterpret_cast<const uint2*>(
                    ws + col0 * C::k_wstride_bytes + C::k_wcode_bytes);
                const uint2 s1 = *reinterpret_cast<const uint2*>(
                    ws + (col0 + 1) * C::k_wstride_bytes + C::k_wcode_bytes);
                sm[nt] = make_float2(e4m3_pos_to_f32(max(max_u8x4(s0.x), max_u8x4(s0.y))),
                                     e4m3_pos_to_f32(max(max_u8x4(s1.x), max_u8x4(s1.y))));
            }
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
                const float t0[4] = {
                    s32_to_f32_fast(tacc[mt][0][0]), s32_to_f32_fast(tacc[mt][0][1]),
                    s32_to_f32_fast(tacc[mt][0][2]), s32_to_f32_fast(tacc[mt][0][3]),
                };
                const float t1[4] = {
                    s32_to_f32_fast(tacc[mt][1][0]), s32_to_f32_fast(tacc[mt][1][1]),
                    s32_to_f32_fast(tacc[mt][1][2]), s32_to_f32_fast(tacc[mt][1][3]),
                };
                accum_scaled_mma(acc[mt], t0, t1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
            }

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        }
        cp_async_wait<0>();
    };

    dispatch_mact<k_tm>(mact, kloop);
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out);
}

struct WgemmQ8Args {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    const int8_t* a = nullptr;
    const float2* a_ds = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <int k_tm>
struct WgemmQ8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr int k_wstride_bytes = 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_smem_bytes <= 101376);
    static_assert(k_tm > 64 || k_smem_bytes <= 49152);
};

// C = 0x4B400000 (1.5*2^23) lets __uint_as_float(d) - 12582912.0f convert |dot| < 2^22 in 1 FADD.
__device__ __forceinline__ void mma_m16n8k32_s8_bias(int32_t (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    constexpr int32_t k_bias = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(k_bias));
}

__device__ __forceinline__ uint32_t iq4_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_lut0 = 0xBFAD9881u;
    constexpr uint32_t k_lut1 = 0xF6EADDCFu;
    constexpr uint32_t k_lut2 = 0x26190D01u;
    constexpr uint32_t k_lut3 = 0x71594535u;
    const uint32_t lo = prmt(k_lut0, k_lut1, sel & 0x7777u);
    const uint32_t hi = prmt(k_lut2, k_lut3, sel & 0x7777u);
    const uint32_t mask = prmt(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (lo & ~mask) | (hi & mask);
}

__device__ __forceinline__ uint32_t iq4_lo_to_s8x4(uint32_t q32) {
    const uint32_t p = (q32 & 0x000F000Fu) | ((q32 >> 4) & 0x00F000F0u);
    return iq4_sel_to_s8x4(prmt(p, 0u, 0x4420u));
}

__device__ __forceinline__ uint32_t iq4_hi_to_s8x4(uint32_t q32) {
    const uint32_t p = ((q32 >> 4) & 0x000F000Fu) | ((q32 >> 8) & 0x00F000F0u);
    return iq4_sel_to_s8x4(prmt(p, 0u, 0x4420u));
}

__global__ void __launch_bounds__(256)
quantize_q8_kernel(const uint16_t* __restrict__ x, int64_t total_blocks, int8_t* __restrict__ out_i8,
                   float2* __restrict__ out_ds) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & 3;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const bool active = blk < total_blocks;

    float f[8] = {};
    float amax = 0.0f;
    if (active) {
        const auto* src = reinterpret_cast<const uint4*>(x + blk * 32 + gl * 8);
        unpack_bf16x8(__ldg(src), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(f[i] * inv_d)));
    }
    int sum_q = q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);

    if (active) {
        const uint32_t w0 = (static_cast<uint32_t>(q[0]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
        const uint32_t w1 = (static_cast<uint32_t>(q[4]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[5]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[6]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[7]) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(out_i8 + blk * 32 + gl * 8) = make_uint2(w0, w1);
        if (gl == 0) out_ds[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, const uint8_t* wbase1,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = 80;
    unsigned char* ws = w_smem + slot;
    const int sb = ks >> 1;
    const int half = ks & 1;
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        const int sb_off = sb * 136;
        const int qs_off = sb_off + 8 + half * 64;
        const int r0 = tid >> 3;
        const int c8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32;
            cp_async8(ws + r * k_wstride + 16 + c8, wbase0 + r * row_bytes + qs_off + c8);
            cp_async8(ws + (64 + r) * k_wstride + 16 + c8, wbase1 + r * row_bytes + qs_off + c8);
        }
        if (tid < 64) {
            cp_async8(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async8(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else {
        const int sb_off = sb * 144;
        const int qs_off = sb_off + 16 + half * 64;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        cp_async16(ws + r * k_wstride + 16 + c16, wbase0 + r * row_bytes + qs_off + c16);
        cp_async16(ws + (64 + r) * k_wstride + 16 + c16, wbase1 + r * row_bytes + qs_off + c16);
        if (tid < 64) {
            cp_async16(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async16(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    }
}

template <int k_tm>
__device__ __forceinline__ void load_a_half_q8(uint32_t a_smem_addr, int slot, uint32_t adst0,
                                               int tid, const int8_t* (&asrc)[k_tm / 32],
                                               uint32_t asz_mask, const float2*& dssrc, int dssz) {
    using C = WgemmQ8Cfg<k_tm>;
    const uint32_t a_base = a_smem_addr + static_cast<uint32_t>(slot * C::k_a_bytes);
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_base + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk), asrc[i],
                   (asz_mask & (1u << i)) ? 16 : 0);
        asrc[i] += C::k_bk;
    }
    if (tid < k_tm * 2) {
        const uint32_t ds_dst =
            a_smem_addr + static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + tid * 16);
        cp_async16(ds_dst, dssrc, dssz);
        dssrc += 4;
    }
}

template <weights::ExpertFormat k_fmt>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* row_blk, int ib, float& d_sub,
                                                float& m_sub) {
    if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(ls - 32);
        m_sub = 0.0f;
    } else {
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(row_blk);
        uint8_t sc = 0;
        uint8_t mv = 0;
        decode_k4_scale_min(ib, row_blk + 4, sc, mv);
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(dd))) * static_cast<float>(sc);
        m_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(dd >> 16))) *
                static_cast<float>(mv);
    }
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void run_q8_stage(const unsigned char* ws, uint32_t a_stage,
                                             const float2* ads_stage, uint32_t a_off0, int warp,
                                             int lane, int c, int half,
                                             float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm>;
    const int g = lane >> 2;

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        const int ib = half * 4 + kk;
        uint32_t b0[2];
        uint32_t b1[2];
        float dw[2][2];
        float mw[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                    : (warp * 16 + nt * 8);
            const unsigned char* rb = ws + (base_n + g) * C::k_wstride_bytes;
            if constexpr (k_fmt == weights::ExpertFormat::iq4_xs) {
                const uint32_t q32 = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                b0[nt] = iq4_lo_to_s8x4(q32);
                b1[nt] = iq4_hi_to_s8x4(q32);
            } else {
                const unsigned char* ql = rb + 16 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                if (kk & 1) {
                    b0[nt] = (u0 >> 4) & 0x0F0F0F0Fu;
                    b1[nt] = (u1 >> 4) & 0x0F0F0F0Fu;
                } else {
                    b0[nt] = u0 & 0x0F0F0F0Fu;
                    b1[nt] = u1 & 0x0F0F0F0Fu;
                }
            }
            const int col0 = base_n + c * 2;
            decode_q8_scale<k_fmt>(ws + col0 * C::k_wstride_bytes, ib, dw[nt][0], mw[nt][0]);
            decode_q8_scale<k_fmt>(ws + (col0 + 1) * C::k_wstride_bytes, ib, dw[nt][1], mw[nt][1]);
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        uint32_t a0[4];
        uint32_t a1[4];
        if constexpr (k_tm != 64) ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            uint32_t (&ac)[4] = (k_tm == 64) ? a0 : ((mt & 1) ? a1 : a0);
            if constexpr (k_tm == 64) {
                ldmatrix_x4(ac, a_kk + static_cast<uint32_t>(mt * 16 * C::k_bk));
            } else {
                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                if (mt + 1 < k_mt) {
                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
            }
            const float2 ar0 = ads_stage[(mt * 16 + g) * 4 + kk];
            const float2 ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int32_t t[4];
                mma_m16n8k32_s8_bias(t, ac, b0[nt], b1[nt]);
                if constexpr (k_fmt == weights::ExpertFormat::q4_k) {
                    acc[mt][nt][0] = fmaf(-ar0.y, mw[nt][0], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(-ar0.y, mw[nt][1], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(-ar8.y, mw[nt][0], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(-ar8.y, mw[nt][1], acc[mt][nt][3]);
                }
                acc[mt][nt][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                      dw[nt][0] * ar0.x, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                      dw[nt][1] * ar0.x, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                      dw[nt][0] * ar8.x, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                      dw[nt][1] * ar8.x, acc[mt][nt][3]);
            }
        }
    }
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void wgemm_q8_kloop(unsigned char* smem, uint32_t a_smem_addr,
                                               uint32_t adst0, uint32_t a_off0, int tid, int warp,
                                               int lane, int c, int n_ks, const uint8_t* wbase0,
                                               const uint8_t* wbase1, int row_bytes,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2* dssrc, int dssz,
                                               float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm>;
    unsigned char* w_smem = smem + C::k_off_w;
    const auto* ads_smem = reinterpret_cast<const float2*>(smem + C::k_off_ads);
    load_w_half_q8<k_fmt>(w_smem, 0u, tid, wbase0, wbase1, row_bytes, 0);
    load_a_half_q8<k_tm>(a_smem_addr, 0, adst0, tid, asrc, asz_mask, dssrc, dssz);
    cp_async_commit();

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < n_ks) {
            load_w_half_q8<k_fmt>(w_smem, static_cast<uint32_t>(nxt * C::k_w_bytes), tid, wbase0,
                                  wbase1, row_bytes, ks + 1);
            load_a_half_q8<k_tm>(a_smem_addr, nxt, adst0, tid, asrc, asz_mask, dssrc, dssz);
            cp_async_commit();
        }
        run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt>(
            w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
            a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
            a_off0, warp, lane, c, ks & 1, acc);
        cur = nxt;
    }
    cp_async_wait<0>();
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(
    k_nt,
    (k_tm <= 32 ||
     (k_tm == 64 && !(k_fmt == weights::ExpertFormat::q4_k && k_mode == WgemmMode::up && !k_split)))
        ? 2
        : 1)
wgemm_q8_kernel(const WgemmQ8Args g) {
    using C = WgemmQ8Cfg<k_tm>;
    constexpr bool k_expert_loop = k_tm >= 64;

    extern __shared__ __align__(128) unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const TileDesc tile0 = g.w.tiles[tile_idx];
    const int e = tile0.expert;
    if constexpr (k_expert_loop) {
        if (tile_idx > 0 && g.w.tiles[tile_idx - 1].expert == e) return;
    }

    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int n_ks = g.k / C::k_bk;
    const int row_bytes =
        (g.k / 256) * (k_fmt == weights::ExpertFormat::iq4_xs ? 136 : 144);
    const uint8_t* wbase0 = nullptr;
    const uint8_t* wbase1 = nullptr;
    if constexpr (k_mode == WgemmMode::up && k_split) {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n_tile * 64) * row_bytes;
        wbase1 = g.codes + (static_cast<int64_t>(e) * ne + g.inter + n_tile * 64) * row_bytes;
    } else {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + n0) * row_bytes;
        wbase1 = wbase0 + static_cast<int64_t>(64) * row_bytes;
    }

    const uint32_t a_smem_addr = smem_addr(smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2) since bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int ds_cols = g.k / 32;

    int tile_end = tile_idx + 1;
    if constexpr (k_expert_loop) {
        while (tile_end < tiles_n && g.w.tiles[tile_end].expert == e) ++tile_end;
    }

    bool first_pass = true;
    for (int ti = tile_idx; ti < tile_end; ++ti) {
        const TileDesc tile = ti == tile_idx ? tile0 : g.w.tiles[ti];
        for (int sub = 0; sub < tile.pairs; sub += k_tm) {
            if (!first_pass) __syncthreads();
            first_pass = false;
            const int pb = tile.pair_begin + sub;
            const int n = min(k_tm, tile.pairs - sub);
            const int mact = (n + 15) / 16;

            const int8_t* asrc[k_tm / 32];
            uint32_t asz_mask = 0u;
#pragma unroll
            for (int i = 0; i < k_tm / 32; ++i) {
                const int r = (tid >> 3) + 32 * i;
                const int rr = r < n ? r : 0;
                const int8_t* arow =
                    k_mode == WgemmMode::up
                        ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * g.k)
                        : (g.a + static_cast<std::size_t>(pb + rr) * g.k);
                asrc[i] = arow + (tid & 7) * 16;
                if (r < n) asz_mask |= (1u << i);
            }
            const int dsr = tid >> 1;
            const int dsrr = dsr < n ? dsr : 0;
            const float2* dssrc = nullptr;
            int dssz = 0;
            if (dsr < k_tm) {
                const float2* dsrow =
                    k_mode == WgemmMode::up
                        ? (g.a_ds + static_cast<std::size_t>(g.w.pair_token[pb + dsrr]) * ds_cols)
                        : (g.a_ds + static_cast<std::size_t>(pb + dsrr) * ds_cols);
                dssrc = dsrow + (tid & 1) * 2;
                dssz = dsr < n ? 16 : 0;
            }

            float acc[k_tm / 16][2][4];
            zero_acc(acc);

            switch (mact) {
                case 1:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 1>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
                case 2:
                    if constexpr (2 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 2>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 3:
                    if constexpr (3 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 3>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 4:
                    if constexpr (4 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 4>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 5:
                    if constexpr (5 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 5>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 6:
                    if constexpr (6 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 6>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 7:
                    if constexpr (7 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 7>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                default:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_tm / 16>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, wbase1, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
            }

#pragma unroll
            for (int mt = 0; mt < k_tm / 16; ++mt) {
                if (mt >= mact) continue;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = mt * 16 + (lane >> 2) + half * 8;
                    if (row >= n) continue;
                    if constexpr (k_mode == WgemmMode::up && k_split) {
                        const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                        uint16_t* dst =
                            g.out + static_cast<std::size_t>(pb + row) * g.inter + pair_base;
                        dst[0] = f32_to_bf16_bits(
                            swiglu_act<k_softcap>(acc[mt][0][2 * half], acc[mt][1][2 * half]));
                        dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(
                            acc[mt][0][2 * half + 1], acc[mt][1][2 * half + 1]));
                    } else {
                        const int dst_row = k_mode == WgemmMode::down ? g.w.pair_dst[pb + row] : 0;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int cl = warp * 16 + nt * 8 + c * 2;
                            const float c0 = acc[mt][nt][2 * half];
                            const float c1 = acc[mt][nt][2 * half + 1];
                            if constexpr (k_mode == WgemmMode::up) {
                                g.out[static_cast<std::size_t>(pb + row) * g.inter + (n0 + cl) / 2] =
                                    f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                            } else {
                                *reinterpret_cast<uint32_t*>(
                                    g.out + static_cast<std::size_t>(dst_row) * g.hidden + n0 +
                                    cl) = pack_bf16x2(c0, c1);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int k_tm>
struct WgemmQ8SplitCfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float));
    static constexpr int k_wqs_bytes = k_tn * k_bk;
    static constexpr int k_wds_bytes = k_tn * 4 * static_cast<int>(sizeof(uint16_t));
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_wqs = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_off_wds = k_off_wqs + k_ws * k_wqs_bytes;
    static constexpr int k_smem_bytes = k_off_wds + k_ws * k_wds_bytes;
    static_assert(k_smem_bytes <= 101376);
    static_assert(k_tm > 32 || k_smem_bytes <= 49152);
    static_assert((k_off_ads & 15) == 0 && (k_off_wqs & 127) == 0 && (k_off_wds & 15) == 0);
};

constexpr uint32_t k_q8_0_ds_valid_bit = 1u << 4;

template <int k_tm>
__device__ __forceinline__ void load_a_half_q8_0(uint32_t a_smem_addr, int slot, uint32_t adst0,
                                                 int tid, const int8_t* (&asrc)[k_tm / 32],
                                                 uint32_t asz_mask, const float2*& dssrc) {
    using C = WgemmQ8SplitCfg<k_tm>;
    const uint32_t a_base = a_smem_addr + static_cast<uint32_t>(slot * C::k_a_bytes);
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_base + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk), asrc[i],
                   (asz_mask & (1u << i)) ? 16 : 0);
        asrc[i] += C::k_bk;
    }
    const int dssz = (asz_mask & k_q8_0_ds_valid_bit) ? 4 : 0;
    if constexpr (k_tm == 32) {
        if (tid < 128) {
            const uint32_t ds_dst =
                a_smem_addr +
                static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + tid * 4);
            cp_async4(ds_dst, &dssrc->x, dssz);
            dssrc += 4;
        }
    } else if constexpr (k_tm == 64) {
        const uint32_t ds_dst =
            a_smem_addr + static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + tid * 4);
        cp_async4(ds_dst, &dssrc->x, dssz);
        dssrc += 4;
    } else {
        static_assert(k_tm == 128);
        const uint32_t ds_dst =
            a_smem_addr + static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + tid * 8);
        cp_async4(ds_dst, &dssrc[0].x, dssz);
        cp_async4(ds_dst + 4u, &dssrc[1].x, dssz);
        dssrc += 4;
    }
}

template <bool k_split_q8>
__device__ __forceinline__ void load_w_stage_q8_0(unsigned char* wqs_stage,
                                                  unsigned char* wds_stage, uint32_t wdst_lo,
                                                  int tid, const uint8_t* wsrc0,
                                                  const uint8_t* wsrc1, const uint16_t* wds_src,
                                                  int k, int ks) {
    if constexpr (k_split_q8) {
        const uint64_t pol = l2::policy<l2::Evict::first>();
        const uint32_t wdst_hi = wdst_lo + 32u * 128u;
        const int64_t row32 = static_cast<int64_t>(32) * k;
        const int64_t col_off = static_cast<int64_t>(ks) * 128;
        l2::cp_async16<l2::Evict::first>(wqs_stage + wdst_lo, wsrc0 + col_off, pol);
        l2::cp_async16<l2::Evict::first>(wqs_stage + wdst_hi, wsrc0 + row32 + col_off, pol);
        l2::cp_async16<l2::Evict::first>(wqs_stage + wdst_lo + 64u * 128u, wsrc1 + col_off, pol);
        l2::cp_async16<l2::Evict::first>(wqs_stage + wdst_hi + 64u * 128u,
                                         wsrc1 + row32 + col_off, pol);
        if (tid < 128) {
            cp_async8_hinted<l2::Evict::first>(wds_stage + tid * 8,
                                               wds_src + static_cast<int64_t>(ks) * 4, pol);
        }
    } else {
        (void)wdst_lo;
        (void)wds_src;
        (void)k;
        const int r = tid >> 2;
        const int bk = tid & 3;
        auto* wds_u16 = reinterpret_cast<uint16_t*>(wds_stage);
        const int64_t ks_off = static_cast<int64_t>(ks) * (4 * 34);
        auto unpack_blk = [&](const uint8_t* wsrc, int dst_row) {
            const auto* bp = reinterpret_cast<const uint16_t*>(wsrc + ks_off);
            wds_u16[dst_row * 4 + bk] = __ldg(bp);
            uint32_t q[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lo = __ldg(bp + 1 + 2 * j);
                const uint32_t hi = __ldg(bp + 2 + 2 * j);
                q[j] = lo | (hi << 16);
            }
            *reinterpret_cast<uint4*>(wqs_stage + 2 * swizzle_chunk<8>(dst_row, 2 * bk)) =
                make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(wqs_stage + 2 * swizzle_chunk<8>(dst_row, 2 * bk + 1)) =
                make_uint4(q[4], q[5], q[6], q[7]);
        };
        unpack_blk(wsrc0, r);
        unpack_blk(wsrc1, r + 64);
    }
}

// |t| <= 32*127*128 = 520,192 < 2^22: bias-FADD (FP32 pipe) and I2F (XU pipe) are bit-exact.
template <bool k_use_xu>
__device__ __forceinline__ void mma_accum_q8_0(float (&acc)[4], const uint32_t (&a)[4], uint32_t b0,
                                               uint32_t b1, float dw0, float dw1, float ar0,
                                               float ar8) {
    int32_t t[4];
    if constexpr (k_use_xu) {
        mma_m16n8k32_s8_z(t, a, b0, b1);
        acc[0] = fmaf(static_cast<float>(t[0]), dw0 * ar0, acc[0]);
        acc[1] = fmaf(static_cast<float>(t[1]), dw1 * ar0, acc[1]);
        acc[2] = fmaf(static_cast<float>(t[2]), dw0 * ar8, acc[2]);
        acc[3] = fmaf(static_cast<float>(t[3]), dw1 * ar8, acc[3]);
    } else {
        mma_m16n8k32_s8_bias(t, a, b0, b1);
        acc[0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f, dw0 * ar0, acc[0]);
        acc[1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f, dw1 * ar0, acc[1]);
        acc[2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f, dw0 * ar8, acc[2]);
        acc[3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f, dw1 * ar8, acc[3]);
    }
}

template <WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void run_q8_0_stage(uint32_t wqs_stage_addr, const uint16_t* wds_stage,
                                               uint32_t a_stage, const float* ads_stage,
                                               uint32_t a_off0, uint32_t b_off0, int warp, int lane,
                                               int c, float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8SplitCfg<k_tm>;
    const int g = lane >> 2;

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t b_frag[4];
        ldmatrix_x4(b_frag, wqs_stage_addr + (b_off0 ^ static_cast<uint32_t>(kk << 5)));
        float dw[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                    : (warp * 16 + nt * 8);
            const int col0 = base_n + c * 2;
            dw[nt][0] = quant_f16_to_f32(wds_stage[col0 * 4 + kk]);
            dw[nt][1] = quant_f16_to_f32(wds_stage[(col0 + 1) * 4 + kk]);
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        uint32_t a0[4];
        uint32_t a1[4];
        ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
            uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
            if (mt + 1 < k_mt) {
                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
            }
            const float ar0 = ads_stage[(mt * 16 + g) * 4 + kk];
            const float ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk];
            mma_accum_q8_0<false>(acc[mt][0], ac, b_frag[0], b_frag[1], dw[0][0], dw[0][1], ar0,
                                  ar8);
            mma_accum_q8_0<true>(acc[mt][1], ac, b_frag[2], b_frag[3], dw[1][0], dw[1][1], ar0,
                                 ar8);
        }
    }
}

template <bool k_split_q8, WgemmMode k_mode, bool k_split, int k_tm, int k_mt>
__device__ __forceinline__ void wgemm_q8_0_kloop(
    unsigned char* smem, uint32_t a_smem_addr, uint32_t adst0, uint32_t a_off0, uint32_t b_off0,
    int tid, int warp, int lane, int c, int n_ks, const uint8_t* wsrc0, const uint8_t* wsrc1,
    const uint16_t* wds_src, int k, const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
    const float2* dssrc, float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8SplitCfg<k_tm>;
    unsigned char* wqs_smem = smem + C::k_off_wqs;
    const uint32_t wqs_smem_addr = a_smem_addr + static_cast<uint32_t>(C::k_off_wqs);
    unsigned char* wds_smem = smem + C::k_off_wds;
    const auto* ads_smem = reinterpret_cast<const float*>(smem + C::k_off_ads);

    load_w_stage_q8_0<k_split_q8>(wqs_smem, wds_smem, adst0, tid, wsrc0, wsrc1, wds_src, k, 0);
    load_a_half_q8_0<k_tm>(a_smem_addr, 0, adst0, tid, asrc, asz_mask, dssrc);
    cp_async_commit();

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < n_ks) {
            load_w_stage_q8_0<k_split_q8>(
                wqs_smem + static_cast<uint32_t>(nxt * C::k_wqs_bytes),
                wds_smem + static_cast<uint32_t>(nxt * C::k_wds_bytes), adst0, tid, wsrc0, wsrc1,
                wds_src, k, ks + 1);
            load_a_half_q8_0<k_tm>(a_smem_addr, nxt, adst0, tid, asrc, asz_mask, dssrc);
            cp_async_commit();
        }
        run_q8_0_stage<k_mode, k_split, k_tm, k_mt>(
            wqs_smem_addr + static_cast<uint32_t>(cur * C::k_wqs_bytes),
            reinterpret_cast<const uint16_t*>(wds_smem +
                                              static_cast<uint32_t>(cur * C::k_wds_bytes)),
            a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
            a_off0, b_off0, warp, lane, c, acc);
        cur = nxt;
    }
    cp_async_wait<0>();
}

template <bool k_split_q8, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, k_tm <= 64 ? 2 : 1)
wgemm_q8_0_kernel(const WgemmQ8Args g) {
    using C = WgemmQ8SplitCfg<k_tm>;
    constexpr bool k_expert_loop = k_tm >= 64;

    extern __shared__ __align__(128) unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    const int tiles_n = *g.w.tiles_n;
    if (tile_idx >= tiles_n) return;
    const TileDesc tile0 = g.w.tiles[tile_idx];
    const int e = tile0.expert;
    if constexpr (k_expert_loop) {
        if (tile_idx > 0 && g.w.tiles[tile_idx - 1].expert == e) return;
    }

    const int n_tile = blk % ntiles_n;
    const int n0 = n_tile * k_tn;
    const int n_ks = g.k / C::k_bk;
    const int ds_cols = g.k / 32;
    const int row_bytes = k_split_q8 ? g.k : (ds_cols * 34);
    const uint8_t* wbase0 = nullptr;
    const uint8_t* wbase1 = nullptr;
    const uint16_t* wds_src = nullptr;
    if constexpr (k_mode == WgemmMode::up && k_split) {
        const int64_t r0 = static_cast<int64_t>(e) * ne + n_tile * 64;
        const int64_t r1 = static_cast<int64_t>(e) * ne + g.inter + n_tile * 64;
        wbase0 = g.codes + r0 * row_bytes;
        wbase1 = g.codes + r1 * row_bytes;
        if constexpr (k_split_q8) {
            if (tid < 64) {
                wds_src = g.scales + (r0 + tid) * ds_cols;
            } else if (tid < 128) {
                wds_src = g.scales + (r1 + (tid - 64)) * ds_cols;
            }
        }
    } else {
        const int64_t r0 = static_cast<int64_t>(e) * ne + n0;
        wbase0 = g.codes + r0 * row_bytes;
        wbase1 = wbase0 + static_cast<int64_t>(64) * row_bytes;
        if constexpr (k_split_q8) {
            if (tid < 128) {
                wds_src = g.scales + (r0 + tid) * ds_cols;
            }
        }
    }
    const int64_t w_off =
        k_split_q8
            ? (static_cast<int64_t>(tid >> 3) * g.k + static_cast<int64_t>(tid & 7) * 16)
            : (static_cast<int64_t>(tid >> 2) * row_bytes + static_cast<int64_t>(tid & 3) * 34);
    const uint8_t* const wsrc0 = wbase0 + w_off;
    const uint8_t* const wsrc1 = wbase1 + w_off;

    const uint32_t a_smem_addr = smem_addr(smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    // (kk*2 + bit0) ^ (row&7) == (bit0 ^ (row&7)) ^ (kk*2) because bit 0 and bits 2:1 are disjoint.
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int b_nt = lane >> 4;
    const int b_row = ((k_mode == WgemmMode::up && k_split) ? (b_nt * 64 + warp * 8)
                                                            : (warp * 16 + b_nt * 8)) +
                      (lane & 7);
    const uint32_t b_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(b_row, (lane >> 3) & 1));

    int tile_end = tile_idx + 1;
    if constexpr (k_expert_loop) {
        while (tile_end < tiles_n && g.w.tiles[tile_end].expert == e) ++tile_end;
    }

    bool first_pass = true;
    for (int ti = tile_idx; ti < tile_end; ++ti) {
        const TileDesc tile = ti == tile_idx ? tile0 : g.w.tiles[ti];
        for (int sub = 0; sub < tile.pairs; sub += k_tm) {
            if (!first_pass) __syncthreads();
            first_pass = false;
            const int pb = tile.pair_begin + sub;
            const int n = min(k_tm, tile.pairs - sub);
            const int mact = (n + 15) / 16;

            const int8_t* asrc[k_tm / 32];
            uint32_t asz_mask = 0u;
#pragma unroll
            for (int i = 0; i < k_tm / 32; ++i) {
                const int r = (tid >> 3) + 32 * i;
                const int rr = r < n ? r : 0;
                const int8_t* arow =
                    k_mode == WgemmMode::up
                        ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * g.k)
                        : (g.a + static_cast<std::size_t>(pb + rr) * g.k);
                asrc[i] = arow + (tid & 7) * 16;
                if (r < n) asz_mask |= (1u << i);
            }
            const float2* dssrc = nullptr;
            if constexpr (k_tm <= 64) {
                const int dsr = tid >> 2;
                if (dsr < k_tm) {
                    const int dsrr = dsr < n ? dsr : 0;
                    const float2* dsrow =
                        k_mode == WgemmMode::up
                            ? (g.a_ds + static_cast<std::size_t>(g.w.pair_token[pb + dsrr]) * ds_cols)
                            : (g.a_ds + static_cast<std::size_t>(pb + dsrr) * ds_cols);
                    dssrc = dsrow + (tid & 3);
                    if (dsr < n) asz_mask |= k_q8_0_ds_valid_bit;
                }
            } else {
                const int dsr = tid >> 1;
                const int dsrr = dsr < n ? dsr : 0;
                const float2* dsrow =
                    k_mode == WgemmMode::up
                        ? (g.a_ds + static_cast<std::size_t>(g.w.pair_token[pb + dsrr]) * ds_cols)
                        : (g.a_ds + static_cast<std::size_t>(pb + dsrr) * ds_cols);
                dssrc = dsrow + (tid & 1) * 2;
                if (dsr < n) asz_mask |= k_q8_0_ds_valid_bit;
            }

            float acc[k_tm / 16][2][4];
            zero_acc(acc);

            auto run_k = [&](auto mt_c) SEPPIA_INLINE_LAMBDA {
                wgemm_q8_0_kloop<k_split_q8, k_mode, k_split, k_tm,
                                 std::decay_t<decltype(mt_c)>::value>(
                    smem, a_smem_addr, adst0, a_off0, b_off0, tid, warp, lane, c, n_ks, wsrc0,
                    wsrc1, wds_src, g.k, asrc, asz_mask, dssrc, acc);
            };
            dispatch_mact<k_tm>(mact, run_k);

#pragma unroll
            for (int mt = 0; mt < k_tm / 16; ++mt) {
                if (mt >= mact) continue;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = mt * 16 + (lane >> 2) + half * 8;
                    if (row >= n) continue;
                    if constexpr (k_mode == WgemmMode::up && k_split) {
                        const int pair_base = n_tile * 64 + warp * 8 + c * 2;
                        uint16_t* dst =
                            g.out + static_cast<std::size_t>(pb + row) * g.inter + pair_base;
                        dst[0] = f32_to_bf16_bits(
                            swiglu_act<k_softcap>(acc[mt][0][2 * half], acc[mt][1][2 * half]));
                        dst[1] = f32_to_bf16_bits(swiglu_act<k_softcap>(
                            acc[mt][0][2 * half + 1], acc[mt][1][2 * half + 1]));
                    } else {
                        const int dst_row = k_mode == WgemmMode::down ? g.w.pair_dst[pb + row] : 0;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int cl = warp * 16 + nt * 8 + c * 2;
                            const float c0 = acc[mt][nt][2 * half];
                            const float c1 = acc[mt][nt][2 * half + 1];
                            if constexpr (k_mode == WgemmMode::up) {
                                g.out[static_cast<std::size_t>(pb + row) * g.inter + (n0 + cl) / 2] =
                                    f32_to_bf16_bits(swiglu_act<k_softcap>(c0, c1));
                            } else {
                                *reinterpret_cast<uint32_t*>(
                                    g.out + static_cast<std::size_t>(dst_row) * g.hidden + n0 +
                                    cl) = pack_bf16x2(c0, c1);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int kH, int kI>
constexpr int fp8_smem_bytes(bool nvfp4, bool is_up) noexcept {
    return nvfp4 ? (is_up ? WgemmFp8Cfg<k_fmt_nvfp4, kH, 128>::k_smem_bytes
                          : WgemmFp8Cfg<k_fmt_nvfp4, kI, 128>::k_smem_bytes)
                 : (is_up ? WgemmFp8Cfg<k_fmt_mxfp8, kH, 128>::k_smem_bytes
                          : WgemmFp8Cfg<k_fmt_mxfp8, kI, 128>::k_smem_bytes);
}

template <int kH, int kI>
constexpr int int8_smem_bytes(bool is_up) noexcept {
    return is_up ? WgemmInt8Cfg<kH, 128>::k_smem_bytes : WgemmInt8Cfg<kI, 128>::k_smem_bytes;
}

bool fast_smem_fits(const gpu::Facts& facts, int smem_bytes) noexcept {
    return facts.smem_block_optin_bytes == 0 || facts.smem_block_optin_bytes >= smem_bytes;
}

template <WgemmMode k_mode>
int plan_wgemm_grid(int tokens, const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.has_fast_tile(), tag);
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int ne = k_is_up ? 2 * s.inter : s.hidden;
    return (ne / k_tn) * row_tiles;
}

template <auto k_kernel, int k_smem, class Args>
void launch_dyn_smem(int grid, Stream stream, const Args& g) {
    static cuda::DeviceCache<cudaError_t> attr;
    CUDA_CHECK(attr.get([] {
        return cudaFuncSetAttribute(k_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
    }));
    k_kernel<<<static_cast<unsigned>(grid), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_bf16(const void* codes, const void* scales, const float* factors,
                    weights::ExpertFormat fmt, weights::GateUpLayout layout,
                    const uint16_t* a_bf16, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    Stream stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    constexpr int k_k = k_is_up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(codes != nullptr && a_bf16 != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factors != nullptr, tag);
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, tag);
    }
    SEPPIA_CHECK(k_k % expert_block_qk(fmt) == 0, tag);

    int tr = 0;
    const int grid = plan_wgemm_grid<k_mode>(tokens, work, tr, tag);
    const bool split = k_is_up && layout == weights::GateUpLayout::split;
    const WgemmArgs g{static_cast<const uint8_t*>(codes), scales, factors, a_bf16, work, out_bf16};

    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (k_k % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(tr == 32, [&](auto tr32_c) {
                    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
                    wgemm_generic_kernel<kH, kI, std::decay_t<decltype(fmt_tag)>::value, k_mode,
                                         std::decay_t<decltype(split_c)>::value, k_k, k_tm, k_softcap>
                        <<<static_cast<unsigned>(grid), k_nt, 0, stream>>>(g);
                    CUDA_CHECK(cudaGetLastError());
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

template <WgemmMode k_mode>
int validate_wgemm_8bit_grid(const void* codes, const void* scales, const void* a_8bit,
                             const float* a_scales, const uint16_t* out_bf16, int tokens,
                             const RouteWork& work, int& tr, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(codes != nullptr && scales != nullptr && a_8bit != nullptr &&
                     a_scales != nullptr && out_bf16 != nullptr && work.tiles_n != nullptr &&
                     work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    return plan_wgemm_grid<k_mode>(tokens, work, tr, tag);
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_fp8(const void* codes, const void* scales, const float* factors,
                   weights::ExpertFormat fmt, weights::GateUpLayout layout, const uint8_t* a_fp8,
                   const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                   const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_fp8_supported(fmt, layout, k_mode == WgemmMode::up, facts, work.shape), tag);
    if (fmt == weights::ExpertFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_fp8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<uint8_t> g{static_cast<const uint8_t*>(codes), scales, factors, a_fp8,
                                   a_scales, work, out_bf16};
    dispatch_bool(fmt == weights::ExpertFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            launch_dyn_smem<wgemm_fp8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_softcap>,
                            WgemmFp8Cfg<k_f, k_k, k_tm>::k_smem_bytes>(grid, stream, g);
        });
    });
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    weights::ExpertFormat fmt, weights::GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const gpu::Facts& facts, Stream stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_mode == WgemmMode::up, facts, work.shape),
                 tag);
    SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_i8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes), scales, factors, a_i8,
                                  a_scales, work, out_bf16};
    dispatch_bool(tr == 32, [&](auto tr32_c) {
        constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
        launch_dyn_smem<wgemm_int8_nvfp4_kernel<kH, kI, k_mode, k_k, k_tm, k_softcap>,
                        WgemmInt8Cfg<k_k, k_tm>::k_smem_bytes>(grid, stream, g);
    });
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, Stream stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == 2304) {
        quantize_8bit_row_kernel<k_is_fp8, 2304, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 2048) {
        quantize_8bit_row_kernel<k_is_fp8, 2048, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 1152) {
        quantize_8bit_row_kernel<k_is_fp8, 1152, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else if (cols == 512) {
        quantize_8bit_row_kernel<k_is_fp8, 512, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <WgemmMode k_mode, bool k_allow_sharded = true, class Fn>
void dispatch_wgemm_shape(const Shape& shape, const char* err_tag, Fn&& fn) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            if constexpr (k_mode == WgemmMode::up) {
                dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                    fn(std::integral_constant<int, 2304>{}, std::integral_constant<int, 1152>{},
                       soft_c);
                });
            } else {
                fn(std::integral_constant<int, 2304>{}, std::integral_constant<int, 1152>{},
                   std::true_type{});
            }
            return;
        case TileSpec::h2048_i512_e256:
            if constexpr (k_mode == WgemmMode::up) {
                dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                    fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{},
                       soft_c);
                });
            } else {
                fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{},
                   std::false_type{});
            }
            return;
        case TileSpec::h2048_i256_e256:
            if constexpr (k_allow_sharded) {
                if constexpr (k_mode == WgemmMode::up) {
                    dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                        fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 256>{},
                           soft_c);
                    });
                } else {
                    fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 256>{},
                       std::false_type{});
                }
            } else {
                SEPPIA_CHECK(false, err_tag);
            }
            return;
        case TileSpec::h2048_i128_e256:
            if constexpr (k_allow_sharded) {
                if constexpr (k_mode == WgemmMode::up) {
                    dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                        fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 128>{},
                           soft_c);
                    });
                } else {
                    fn(std::integral_constant<int, 2048>{}, std::integral_constant<int, 128>{},
                       std::false_type{});
                }
            } else {
                SEPPIA_CHECK(false, err_tag);
            }
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, err_tag);
            return;
    }
}

template <weights::ExpertFormat k_fmt, bool k_split, bool k_softcap>
void launch_wgemm_q8_up(int tile_m, int grid, Stream stream, const WgemmQ8Args& g) {
    if (tile_m == 32) {
        launch_dyn_smem<wgemm_q8_kernel<k_fmt, WgemmMode::up, k_split, 32, k_softcap>,
                        WgemmQ8Cfg<32>::k_smem_bytes>(grid, stream, g);
    } else if (tile_m == 64) {
        launch_dyn_smem<wgemm_q8_kernel<k_fmt, WgemmMode::up, k_split, 64, k_softcap>,
                        WgemmQ8Cfg<64>::k_smem_bytes>(grid, stream, g);
    } else {
        launch_dyn_smem<wgemm_q8_kernel<k_fmt, WgemmMode::up, k_split, 128, k_softcap>,
                        WgemmQ8Cfg<128>::k_smem_bytes>(grid, stream, g);
    }
}

template <weights::ExpertFormat k_fmt, WgemmMode k_mode>
void launch_wgemm_q8_fmt(bool split, bool softcap, int tile_m, int grid, Stream stream,
                         const WgemmQ8Args& g) {
    if constexpr (k_mode == WgemmMode::up) {
        if (split) {
            if (softcap) {
                launch_wgemm_q8_up<k_fmt, true, true>(tile_m, grid, stream, g);
            } else {
                launch_wgemm_q8_up<k_fmt, true, false>(tile_m, grid, stream, g);
            }
        } else {
            if (softcap) {
                launch_wgemm_q8_up<k_fmt, false, true>(tile_m, grid, stream, g);
            } else {
                launch_wgemm_q8_up<k_fmt, false, false>(tile_m, grid, stream, g);
            }
        }
    } else {
        if (tile_m == 32) {
            launch_dyn_smem<wgemm_q8_kernel<k_fmt, WgemmMode::down, false, 32, false>,
                            WgemmQ8Cfg<32>::k_smem_bytes>(grid, stream, g);
        } else {
            launch_dyn_smem<wgemm_q8_kernel<k_fmt, WgemmMode::down, false, 64, false>,
                            WgemmQ8Cfg<64>::k_smem_bytes>(grid, stream, g);
        }
    }
}

template <bool k_split_q8, bool k_split, bool k_softcap>
void launch_wgemm_q8_0_up(int tile_m, int grid, Stream stream, const WgemmQ8Args& g) {
    if (tile_m == 32) {
        launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::up, k_split, 32, k_softcap>,
                        WgemmQ8SplitCfg<32>::k_smem_bytes>(grid, stream, g);
    } else if (tile_m == 64) {
        launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::up, k_split, 64, k_softcap>,
                        WgemmQ8SplitCfg<64>::k_smem_bytes>(grid, stream, g);
    } else {
        launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::up, k_split, 128, k_softcap>,
                        WgemmQ8SplitCfg<128>::k_smem_bytes>(grid, stream, g);
    }
}

template <bool k_split_q8, WgemmMode k_mode>
void launch_wgemm_q8_0_mode(bool split, bool softcap, int tile_m, int grid, Stream stream,
                            const WgemmQ8Args& g) {
    if constexpr (k_mode == WgemmMode::up) {
        if (split) {
            if (softcap) {
                launch_wgemm_q8_0_up<k_split_q8, true, true>(tile_m, grid, stream, g);
            } else {
                launch_wgemm_q8_0_up<k_split_q8, true, false>(tile_m, grid, stream, g);
            }
        } else {
            if (softcap) {
                launch_wgemm_q8_0_up<k_split_q8, false, true>(tile_m, grid, stream, g);
            } else {
                launch_wgemm_q8_0_up<k_split_q8, false, false>(tile_m, grid, stream, g);
            }
        }
    } else {
        if (tile_m == 32) {
            launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::down, false, 32, false>,
                            WgemmQ8SplitCfg<32>::k_smem_bytes>(grid, stream, g);
        } else if (tile_m == 64) {
            launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::down, false, 64, false>,
                            WgemmQ8SplitCfg<64>::k_smem_bytes>(grid, stream, g);
        } else {
            launch_dyn_smem<wgemm_q8_0_kernel<k_split_q8, WgemmMode::down, false, 128, false>,
                            WgemmQ8SplitCfg<128>::k_smem_bytes>(grid, stream, g);
        }
    }
}

template <WgemmMode k_mode>
void run_wgemm_q8(const void* codes, const void* scales, weights::ExpertFormat fmt,
                  weights::GateUpLayout layout, const int8_t* a_i8, const float* a_ds, int tokens,
                  const RouteWork& work, uint16_t* out_bf16, const gpu::Facts& facts, Stream stream,
                  const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_q8_supported(fmt, layout, k_is_up, facts, work.shape), tag);
    SEPPIA_CHECK(codes != nullptr && a_i8 != nullptr && a_ds != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    const Shape& s = work.shape;
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int k = k_is_up ? s.hidden : s.inter;
    const int ne = k_is_up ? (2 * s.inter) : s.hidden;
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int grid = (ne / k_tn) * row_tiles;
    const bool split = k_is_up && layout == weights::GateUpLayout::split;
    const bool softcap = k_is_up && s.softcap_act;

    const int avg_pairs = (tokens * s.top_k + s.experts - 1) / s.experts;
    const bool q8_0_tile128 = (fmt == weights::ExpertFormat::q8_0) &&
                              fast_smem_fits(facts, 80 * 1024) && avg_pairs >= 48;
    const int tile_m = (tr == 32) ? 32 : ((q8_0_tile128 || avg_pairs > 64) ? 128 : 64);
    const WgemmQ8Args g{static_cast<const uint8_t*>(codes),
                        static_cast<const uint16_t*>(scales),
                        a_i8,
                        reinterpret_cast<const float2*>(a_ds),
                        work,
                        out_bf16,
                        s.hidden,
                        s.inter,
                        k};

    if (fmt == weights::ExpertFormat::q8_0) {
        if (scales != nullptr) {
            SEPPIA_CHECK(is_q8_0_split_aligned(codes, scales, 8), tag);
            launch_wgemm_q8_0_mode<true, k_mode>(split, softcap, tile_m, grid, stream, g);
        } else {
            launch_wgemm_q8_0_mode<false, k_mode>(split, softcap, tile_m, grid, stream, g);
        }
    } else if (fmt == weights::ExpertFormat::iq4_xs) {
        launch_wgemm_q8_fmt<weights::ExpertFormat::iq4_xs, k_mode>(split, softcap, tile_m, grid,
                                                                   stream, g);
    } else {
        launch_wgemm_q8_fmt<weights::ExpertFormat::q4_k, k_mode>(split, softcap, tile_m, grid,
                                                                 stream, g);
    }
}

}  // namespace

void wgemm_gate_up(const weights::Expert& expert, const uint16_t* x_bf16, int tokens,
                   const RouteWork& work, uint16_t* act_bf16, const gpu::Facts&, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, "moe::wgemm_gate_up: invalid args",
                                        [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_bf16, tokens, work, act_bf16, stream, "moe::wgemm_gate_up: invalid args");
    });
}

void wgemm_down(const weights::Expert& expert, const uint16_t* act_bf16, int tokens,
                const RouteWork& work, uint16_t* down_bf16, const gpu::Facts&, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, "moe::wgemm_down: invalid args",
                                          [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_bf16<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_bf16, tokens, work, down_bf16, stream,
            "moe::wgemm_down: invalid args");
    });
}

bool wgemm_fp8_supported(weights::ExpertFormat format, weights::GateUpLayout layout, bool is_up,
                         const gpu::Facts& facts, const Shape& shape) noexcept {
    if (!facts.has_fp8) return false;
    const TileSpec spec = shape.tile_spec();
    if (spec == TileSpec::unsupported || spec == TileSpec::h2048_i256_e256 ||
        spec == TileSpec::h2048_i128_e256) {
        return false;
    }
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4 && format != weights::ExpertFormat::mxfp8) {
        return false;
    }
    const bool nvfp4 = format == weights::ExpertFormat::nvfp4;
    int smem = 0;
    switch (spec) {
        case TileSpec::h2048_i512_e256:
            smem = fp8_smem_bytes<2048, 512>(nvfp4, is_up);
            break;
        case TileSpec::h2048_i256_e256:
        case TileSpec::h2048_i128_e256:
        case TileSpec::h2304_i1152_e128:
        case TileSpec::unsupported:
            smem = fp8_smem_bytes<2304, 1152>(nvfp4, is_up);
            break;
    }
    return fast_smem_fits(facts, smem);
}

void quantize_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                  float* out_scales, Stream stream) {
    launch_quantize_8bit<true>(x_bf16, rows, cols, out_fp8, out_scales, stream,
                               "moe::quantize_fp8: invalid shape",
                               "moe::quantize_fp8: null pointer");
}

void wgemm_gate_up_fp8(const weights::Expert& expert, const uint8_t* x_fp8, const float* x_scales,
                       int tokens, const RouteWork& work, uint16_t* act_bf16,
                       const gpu::Facts& facts, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::up, false>(work.shape, "moe::wgemm_gate_up_fp8: invalid arguments",
                                               [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_fp8, x_scales, tokens, work, act_bf16, facts, stream,
            "moe::wgemm_gate_up_fp8: invalid arguments");
    });
}

void wgemm_down_fp8(const weights::Expert& expert, const uint8_t* act_fp8, const float* act_scales,
                    int tokens, const RouteWork& work, uint16_t* down_bf16,
                    const gpu::Facts& facts, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::down, false>(work.shape, "moe::wgemm_down_fp8: invalid arguments",
                                                 [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_fp8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                      WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_fp8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_fp8: invalid arguments");
    });
}

bool wgemm_int8_supported(weights::ExpertFormat format, weights::GateUpLayout layout, bool is_up,
                          const gpu::Facts& facts, const Shape& shape) noexcept {
    if (facts.cc() < 80) return false;
    const TileSpec spec = shape.tile_spec();
    if (spec == TileSpec::unsupported || spec == TileSpec::h2048_i256_e256 ||
        spec == TileSpec::h2048_i128_e256) {
        return false;
    }
    if (is_up && layout != weights::GateUpLayout::interleaved) return false;
    if (format != weights::ExpertFormat::nvfp4) return false;
    int smem = 0;
    switch (spec) {
        case TileSpec::h2048_i512_e256:
            smem = int8_smem_bytes<2048, 512>(is_up);
            break;
        case TileSpec::h2048_i256_e256:
        case TileSpec::h2048_i128_e256:
        case TileSpec::h2304_i1152_e128:
        case TileSpec::unsupported:
            smem = int8_smem_bytes<2304, 1152>(is_up);
            break;
    }
    return fast_smem_fits(facts, smem);
}

void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, Stream stream) {
    launch_quantize_8bit<false>(x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8), out_scales,
                                stream, "moe::quantize_int8: invalid shape",
                                "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const weights::Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const gpu::Facts& facts, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::up, false>(work.shape, "moe::wgemm_gate_up_int8: invalid arguments",
                                               [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_scales, tokens, work, act_bf16, facts, stream,
            "moe::wgemm_gate_up_int8: invalid arguments");
    });
}

void wgemm_down_int8(const weights::Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const gpu::Facts& facts, Stream stream) {
    dispatch_wgemm_shape<WgemmMode::down, false>(work.shape, "moe::wgemm_down_int8: invalid arguments",
                                                 [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            weights::GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, facts,
            stream, "moe::wgemm_down_int8: invalid arguments");
    });
}

bool wgemm_q8_supported(weights::ExpertFormat format, weights::GateUpLayout, bool is_up,
                        const gpu::Facts& facts, const Shape& shape) noexcept {
    if (facts.cc() < 80) return false;
    const bool is_q8_0 = (format == weights::ExpertFormat::q8_0);
    if (!is_q8_0 && format != weights::ExpertFormat::iq4_xs &&
        format != weights::ExpertFormat::q4_k) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    const int k_align = is_q8_0 ? 128 : 256;
    if (k <= 0 || n <= 0 || (k % k_align) != 0 || (n % k_tn) != 0) return false;
    const int smem =
        is_q8_0 ? WgemmQ8SplitCfg<128>::k_smem_bytes : WgemmQ8Cfg<128>::k_smem_bytes;
    return fast_smem_fits(facts, smem);
}

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32 == 0), "moe::quantize_q8: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_ds != nullptr,
                 "moe::quantize_q8: null pointer");
    const int64_t total_blocks = static_cast<int64_t>(rows) * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_q8_kernel<<<grid, 256, 0, stream>>>(
        x_bf16, total_blocks, out_i8, reinterpret_cast<float2*>(out_ds));
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_q8(const weights::Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const gpu::Facts& facts, Stream stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_scale, expert.w13_format, expert.gate_up,
                                x_i8, x_ds, tokens, work, act_bf16, facts, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const weights::Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const gpu::Facts& facts, Stream stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_scale, expert.w2_format,
                                  weights::GateUpLayout::interleaved, act_i8, act_ds, tokens, work,
                                  down_bf16, facts, stream,
                                  "moe::wgemm_down_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
