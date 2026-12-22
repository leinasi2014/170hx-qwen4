#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/allreduce_device.cuh"
#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/head/head_device.cuh"
#include "models/qwen4/kernels/ple_dequant.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

struct alignas(16) Bf16x8 {
    __nv_bfloat162 p0;
    __nv_bfloat162 p1;
    __nv_bfloat162 p2;
    __nv_bfloat162 p3;
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16);

inline bool is_aligned_8(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int32_t pack_q8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return static_cast<int32_t>((static_cast<uint32_t>(q0) & 0xFFu) |
                                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
}

__device__ __forceinline__ void emit_q8_1_lane4(Bf16x8 v, int32_t* dst_qs, float2* dst_ds,
                                                int sub4) {
    const float f0 = __low2float(v.p0), f1 = __high2float(v.p0);
    const float f2 = __low2float(v.p1), f3 = __high2float(v.p1);
    const float f4 = __low2float(v.p2), f5 = __high2float(v.p2);
    const float f6 = __low2float(v.p3), f7 = __high2float(v.p3);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
    const int32_t q4 = qv(f4), q5 = qv(f5), q6 = qv(f6), q7 = qv(f7);
    reinterpret_cast<int2*>(dst_qs)[sub4] =
        make_int2(pack_q8x4(q0, q1, q2, q3), pack_q8x4(q4, q5, q6, q7));
    int32_t qsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    if (sub4 == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ void emit_q8_1_warp32(float xf, int32_t* dst_qs, float2* dst_ds,
                                                 int lane) {
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    int32_t qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_threads >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

template <seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ Bf16x8 load_bf16x8_evict(const Bf16x8* ptr, uint64_t pol) {
    if constexpr (Evict == seppia::kernels::l2::Evict::none) {
        (void)pol;
        return *ptr;
    } else {
        const uint4 u = seppia::kernels::l2::ld_kv<Evict>(ptr, pol);
        Bf16x8 v{};
        static_assert(sizeof(v) == sizeof(u));
        std::memcpy(&v, &u, sizeof(v));
        return v;
    }
}

template <seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void store_bf16x8_evict(Bf16x8* ptr, Bf16x8 v, uint64_t pol) {
    if constexpr (Evict == seppia::kernels::l2::Evict::none) {
        (void)pol;
        *ptr = v;
    } else {
        uint4 u{};
        static_assert(sizeof(v) == sizeof(u));
        std::memcpy(&u, &v, sizeof(u));
        seppia::kernels::l2::st16<Evict>(ptr, u, pol);
    }
}

template <bool HasShared, bool AccumSs>
__device__ __forceinline__ __nv_bfloat162 combine_pair(__nv_bfloat162 h_pair, float b0, float b1,
                                                       __nv_bfloat162 s_pair, float sh_g,
                                                       float inj, float& ss) {
    float a0 = b0;
    float a1 = b1;
    if constexpr (HasShared) {
        const __nv_bfloat162 sh_blk = __floats2bfloat162_rn(
            fmaf(sh_g, __low2float(s_pair), a0), fmaf(sh_g, __high2float(s_pair), a1));
        a0 = __low2float(sh_blk);
        a1 = __high2float(sh_blk);
    } else {
        (void)s_pair;
        (void)sh_g;
    }
    const __nv_bfloat162 h_new = __floats2bfloat162_rn(
        fmaf(inj, a0, __low2float(h_pair)), fmaf(inj, a1, __high2float(h_pair)));
    if constexpr (AccumSs) {
        const float v0 = __low2float(h_new);
        const float v1 = __high2float(h_new);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
    } else {
        (void)ss;
    }
    return h_new;
}

template <bool AccumSs>
__device__ __forceinline__ __nv_bfloat162 combine_hc_pair(__nv_bfloat162 h_pair, float a0, float a1,
                                                          float inj, float& ss) {
    const __nv_bfloat162 h_new = __floats2bfloat162_rn(
        fmaf(inj, a0, __low2float(h_pair)), fmaf(inj, a1, __high2float(h_pair)));
    if constexpr (AccumSs) {
        const float v0 = __low2float(h_new);
        const float v1 = __high2float(h_new);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
    }
    return h_new;
}

__device__ __forceinline__ Bf16x8 norm_bf16x8(Bf16x8 h, float inv_rms, float4 w0, float4 w1) {
    Bf16x8 normed{};
    normed.p0 = __floats2bfloat162_rn(__low2float(h.p0) * inv_rms * w0.x,
                                      __high2float(h.p0) * inv_rms * w0.y);
    normed.p1 = __floats2bfloat162_rn(__low2float(h.p1) * inv_rms * w0.z,
                                      __high2float(h.p1) * inv_rms * w0.w);
    normed.p2 = __floats2bfloat162_rn(__low2float(h.p2) * inv_rms * w1.x,
                                      __high2float(h.p2) * inv_rms * w1.y);
    normed.p3 = __floats2bfloat162_rn(__low2float(h.p3) * inv_rms * w1.z,
                                      __high2float(h.p3) * inv_rms * w1.w);
    return normed;
}

__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_vec8_kernel(const Bf16x8* __restrict__ embed, Bf16x8* __restrict__ hc_state,
                              int tokens, int n_vec, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(n_vec);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * n_vec);
    hc_state[idx] = embed[t * static_cast<std::size_t>(n_vec) + d];
}

__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_kernel(const __nv_bfloat16* __restrict__ embed,
                         __nv_bfloat16* __restrict__ hc_state, int tokens, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(hidden);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * hidden);
    hc_state[idx] = embed[t * static_cast<std::size_t>(hidden) + d];
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_vec8_kernel(const Bf16x8* x, const float4* __restrict__ w,
                                  Bf16x8* out, int groups, int group_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = group_dim >> 3;
    const std::size_t row_off = static_cast<std::size_t>(tg) * n_vec + tid;

    Bf16x8 xv{};
    float ss = 0.0f;
    if (tid < n_vec) {
        xv = x[row_off];
        const float v0 = __low2float(xv.p0);
        const float v1 = __high2float(xv.p0);
        const float v2 = __low2float(xv.p1);
        const float v3 = __high2float(xv.p1);
        const float v4 = __low2float(xv.p2);
        const float v5 = __high2float(xv.p2);
        const float v6 = __low2float(xv.p3);
        const float v7 = __high2float(xv.p3);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
        ss = fmaf(v2, v2, ss);
        ss = fmaf(v3, v3, ss);
        ss = fmaf(v4, v4, ss);
        ss = fmaf(v5, v5, ss);
        ss = fmaf(v6, v6, ss);
        ss = fmaf(v7, v7, ss);
    }

    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    if (tid < n_vec) {
        const std::size_t w4_off = (static_cast<std::size_t>(g) * n_vec + tid) * 2;
        const float4 w0 = w[w4_off];
        const float4 w1 = w[w4_off + 1];
        Bf16x8 yv{};
        yv.p0 = __floats2bfloat162_rn(__low2float(xv.p0) * inv_rms * w0.x,
                                      __high2float(xv.p0) * inv_rms * w0.y);
        yv.p1 = __floats2bfloat162_rn(__low2float(xv.p1) * inv_rms * w0.z,
                                      __high2float(xv.p1) * inv_rms * w0.w);
        yv.p2 = __floats2bfloat162_rn(__low2float(xv.p2) * inv_rms * w1.x,
                                      __high2float(xv.p2) * inv_rms * w1.y);
        yv.p3 = __floats2bfloat162_rn(__low2float(xv.p3) * inv_rms * w1.z,
                                      __high2float(xv.p3) * inv_rms * w1.w);
        out[row_off] = yv;
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_kernel(const __nv_bfloat16* x, const float* __restrict__ w,
                             __nv_bfloat16* out, int groups, int group_dim,
                             float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const std::size_t row_off = static_cast<std::size_t>(tg) * group_dim;
    const std::size_t w_off = static_cast<std::size_t>(g) * group_dim;

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        out[row_off + d] = __float2bfloat16_rn(v * inv_rms * w[w_off + d]);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_silu_div_and_inject_kernel(const __nv_bfloat16* __restrict__ src,
                              const __nv_bfloat16* __restrict__ raw_inject,
                              __nv_bfloat16* __restrict__ lo_out, float* __restrict__ inject_out,
                              int lo_dim, int hc_count, bool merged_inject,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_stride = merged_inject ? (lo_dim + hc_count) : lo_dim;
    const std::size_t src_row = static_cast<std::size_t>(t) * src_stride;
    const std::size_t lo_row = static_cast<std::size_t>(t) * lo_dim;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    if (q8_qs != nullptr && lo_dim == k_threads) {
        const float v = __bfloat162float(src[src_row + tid]) * inv_hc;
        const __nv_bfloat16 bf = __float2bfloat16_rn(silu_f32(v));
        lo_out[lo_row + tid] = bf;
        const std::size_t blk = static_cast<std::size_t>(t) * 8 + static_cast<std::size_t>(tid >> 5);
        emit_q8_1_warp32(__bfloat162float(bf), q8_qs + blk * 8, q8_ds + blk, tid & 31);
    } else {
        for (int c = tid; c < lo_dim; c += k_threads) {
            const float v = __bfloat162float(src[src_row + c]) * inv_hc;
            lo_out[lo_row + c] = __float2bfloat16_rn(silu_f32(v));
        }
    }
    if (inject_out != nullptr && (merged_inject || raw_inject != nullptr)) {
        const __nv_bfloat16* const inj_src =
            merged_inject ? (src + src_row + lo_dim)
                          : (raw_inject + static_cast<std::size_t>(t) * hc_count);
        for (int j = tid; j < hc_count; j += k_threads) {
            const float v = __bfloat162float(inj_src[j]) * inv_hc;
            inject_out[static_cast<std::size_t>(t) * hc_count + j] = 2.0f * sigmoid_f32(v);
        }
    }
}

__global__ void __launch_bounds__(64)
hc_pre_mix_wide_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                       __nv_bfloat16* __restrict__ mixed, int hidden, int hc_count,
                       __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                            static_cast<std::size_t>(d);
    const std::size_t base =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_count) *
            static_cast<std::size_t>(hidden) +
        static_cast<std::size_t>(d);
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * static_cast<std::size_t>(hidden);
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 5;
        emit_q8_1_warp32(__bfloat162float(out), q8_qs + blk * 8, q8_ds + blk,
                         static_cast<int>(threadIdx.x) & 31);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_vec8_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                       Bf16x8* __restrict__ mixed, int tokens, int n_vec, int hc_count,
                       Bf16x8* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
    if (idx >= total) return;
    const std::size_t t = idx / static_cast<std::size_t>(n_vec);
    const std::size_t vd = idx - t * static_cast<std::size_t>(n_vec);
    const std::size_t base = t * static_cast<std::size_t>(hc_count) * n_vec + vd;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * n_vec;
        const Bf16x8 xv = xn[off];
        const Bf16x8 gv = gate[off];
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }
    const float hc_f = static_cast<float>(hc_count);
    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 / hc_f, a1 / hc_f);
    out.p1 = __floats2bfloat162_rn(a2 / hc_f, a3 / hc_f);
    out.p2 = __floats2bfloat162_rn(a4 / hc_f, a5 / hc_f);
    out.p3 = __floats2bfloat162_rn(a6 / hc_f, a7 / hc_f);
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (t * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(n_vec) +
            vd;
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 2;
        emit_q8_1_lane4(out, q8_qs + blk * 8, q8_ds + blk, static_cast<int>(threadIdx.x) & 3);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                  __nv_bfloat16* __restrict__ mixed, int tokens, int hidden, int hc_count,
                  __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(t) * hidden);
    const std::size_t base = static_cast<std::size_t>(t) * hc_count * hidden + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden;
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_vec8_kernel(Bf16x8* __restrict__ hc_state, const float4* __restrict__ block_f32,
                            const Bf16x8* __restrict__ block_bf16,
                            const Bf16x8* __restrict__ shared_out,
                            const __nv_bfloat16* __restrict__ shared_gate_logit,
                            const float* __restrict__ inject_w,
                            const float4* __restrict__ next_norm_w,
                            Bf16x8* __restrict__ hc_norm_out, int hidden, int hc_count,
                            float eps, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    static_assert(HasShared || !BlockIsF32);
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = hidden >> 3;
    const std::size_t hc_vec_off = static_cast<std::size_t>(tc) * n_vec + tid;
    const std::size_t blk_vec_off = static_cast<std::size_t>(t) * n_vec + tid;

    const float inj = inject_w[tc];
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    } else {
        (void)shared_gate_logit;
    }

    Bf16x8 h_new{};
    float ss = 0.0f;
    if (tid < n_vec) {
        const Bf16x8 h_old = hc_state[hc_vec_off];
        Bf16x8 s_val{};
        if constexpr (HasShared) {
            s_val = shared_out[blk_vec_off];
        } else {
            (void)shared_out;
        }
        if constexpr (BlockIsF32) {
            (void)block_bf16;
            const std::size_t f4_off = blk_vec_off * 2;
            const float4 b0 = block_f32[f4_off];
            const float4 b1 = block_f32[f4_off + 1];
            h_new.p0 = combine_pair<HasShared, WithNorm>(h_old.p0, b0.x, b0.y, s_val.p0, sh_g, inj,
                                                         ss);
            h_new.p1 = combine_pair<HasShared, WithNorm>(h_old.p1, b0.z, b0.w, s_val.p1, sh_g, inj,
                                                         ss);
            h_new.p2 = combine_pair<HasShared, WithNorm>(h_old.p2, b1.x, b1.y, s_val.p2, sh_g, inj,
                                                         ss);
            h_new.p3 = combine_pair<HasShared, WithNorm>(h_old.p3, b1.z, b1.w, s_val.p3, sh_g, inj,
                                                         ss);
        } else {
            (void)block_f32;
            const Bf16x8 b = block_bf16[blk_vec_off];
            h_new.p0 = combine_pair<HasShared, WithNorm>(h_old.p0, __low2float(b.p0),
                                                         __high2float(b.p0), s_val.p0, sh_g, inj,
                                                         ss);
            h_new.p1 = combine_pair<HasShared, WithNorm>(h_old.p1, __low2float(b.p1),
                                                         __high2float(b.p1), s_val.p1, sh_g, inj,
                                                         ss);
            h_new.p2 = combine_pair<HasShared, WithNorm>(h_old.p2, __low2float(b.p2),
                                                         __high2float(b.p2), s_val.p2, sh_g, inj,
                                                         ss);
            h_new.p3 = combine_pair<HasShared, WithNorm>(h_old.p3, __low2float(b.p3),
                                                         __high2float(b.p3), s_val.p3, sh_g, inj,
                                                         ss);
        }
        hc_state[hc_vec_off] = h_new;
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        if (tid < n_vec) {
            const std::size_t w4_off = (static_cast<std::size_t>(c) * n_vec + tid) * 2;
            const float4 w0 = next_norm_w[w4_off];
            const float4 w1 = next_norm_w[w4_off + 1];
            const Bf16x8 normed = norm_bf16x8(h_new, inv_rms, w0, w1);
            hc_norm_out[hc_vec_off] = normed;
            if (q8_qs != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(tc) * static_cast<std::size_t>(n_vec >> 2) +
                    static_cast<std::size_t>(tid >> 2);
                emit_q8_1_lane4(normed, q8_qs + blk * 8, q8_ds + blk, tid & 3);
            }
        }
    } else {
        (void)c;
        (void)next_norm_w;
        (void)hc_norm_out;
        (void)eps;
        (void)q8_qs;
        (void)q8_ds;
    }
}

__device__ __forceinline__ uint4 bf16x8_to_u4(Bf16x8 v) {
    uint4 out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ Bf16x8 u4_to_bf16x8(uint4 v) {
    Bf16x8 out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

template <bool WithNorm, seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void hc_post_combine_hc4_vec8_finish(
    Bf16x8* __restrict__ hc_state, Bf16x8 blk, const float* __restrict__ inject_w,
    const float4* __restrict__ next_norm_w, Bf16x8* __restrict__ hc_norm_out, int t, int tid,
    int n_vec, int hidden, float eps, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    uint64_t pol) {
    const float a0 = __low2float(blk.p0);
    const float a1 = __high2float(blk.p0);
    const float a2 = __low2float(blk.p1);
    const float a3 = __high2float(blk.p1);
    const float a4 = __low2float(blk.p2);
    const float a5 = __high2float(blk.p2);
    const float a6 = __low2float(blk.p3);
    const float a7 = __high2float(blk.p3);

    const int tc0 = t * 4;
    Bf16x8 h[4];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tid < n_vec) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::size_t hc_vec_off = static_cast<std::size_t>(tc0 + c) * n_vec + tid;
            h[c] = load_bf16x8_evict<Evict>(hc_state + hc_vec_off, pol);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float inj = __ldg(inject_w + tc0 + c);
            h[c].p0 = combine_hc_pair<WithNorm>(h[c].p0, a0, a1, inj, ss[c]);
            h[c].p1 = combine_hc_pair<WithNorm>(h[c].p1, a2, a3, inj, ss[c]);
            h[c].p2 = combine_hc_pair<WithNorm>(h[c].p2, a4, a5, inj, ss[c]);
            h[c].p3 = combine_hc_pair<WithNorm>(h[c].p3, a6, a7, inj, ss[c]);
            const std::size_t hc_vec_off = static_cast<std::size_t>(tc0 + c) * n_vec + tid;
            store_bf16x8_evict<Evict>(hc_state + hc_vec_off, h[c], pol);
        }
    }

    if constexpr (WithNorm) {
        __shared__ float smem[4][k_threads >> 5];
        const int lane = tid & 31;
        const int warp = tid >> 5;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = ss[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem[c][warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
            const int c = lane >> 3;
            const int w = lane & 7;
            float acc = smem[c][w];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            if (w == 0) smem[c][0] = rsqrtf(acc / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
        if (tid < n_vec) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float inv_rms = smem[c][0];
                const std::size_t w4_off = (static_cast<std::size_t>(c) * n_vec + tid) * 2;
                const float4 w0 = __ldg(next_norm_w + w4_off);
                const float4 w1 = __ldg(next_norm_w + w4_off + 1);
                const Bf16x8 normed = norm_bf16x8(h[c], inv_rms, w0, w1);
                const std::size_t hc_vec_off = static_cast<std::size_t>(tc0 + c) * n_vec + tid;
                store_bf16x8_evict<Evict>(hc_norm_out + hc_vec_off, normed, pol);
                if (q8_qs != nullptr) {
                    const std::size_t blk_q8 =
                        static_cast<std::size_t>(tc0 + c) * static_cast<std::size_t>(n_vec >> 2) +
                        static_cast<std::size_t>(tid >> 2);
                    emit_q8_1_lane4(normed, q8_qs + blk_q8 * 8, q8_ds + blk_q8, tid & 3);
                }
            }
        }
    } else {
        (void)next_norm_w;
        (void)hc_norm_out;
        (void)eps;
        (void)q8_qs;
        (void)q8_ds;
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_hc4_vec8_kernel(Bf16x8* __restrict__ hc_state, const float4* __restrict__ block_f32,
                                const Bf16x8* __restrict__ block_bf16,
                                const Bf16x8* __restrict__ shared_out,
                                const __nv_bfloat16* __restrict__ shared_gate_logit,
                                const float* __restrict__ inject_w,
                                const float4* __restrict__ next_norm_w,
                                Bf16x8* __restrict__ hc_norm_out, int hidden, float eps,
                                int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    static_assert(HasShared || !BlockIsF32);
    static_assert(k_threads == 256);

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = hidden >> 3;
    const std::size_t blk_vec_off = static_cast<std::size_t>(t) * n_vec + tid;
    const uint64_t pol = seppia::kernels::l2::policy<Evict>();

    Bf16x8 blk{};
    if (tid < n_vec) {
        if constexpr (HasShared) {
            const float sh_g = sigmoid_f32(__bfloat162float(__ldg(shared_gate_logit + t)));
            const Bf16x8 s_val = shared_out[blk_vec_off];
            if constexpr (BlockIsF32) {
                (void)block_bf16;
                const std::size_t f4_off = blk_vec_off * 2;
                const float4 b0 = block_f32[f4_off];
                const float4 b1 = block_f32[f4_off + 1];
                blk.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p0), b0.x),
                                               fmaf(sh_g, __high2float(s_val.p0), b0.y));
                blk.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p1), b0.z),
                                               fmaf(sh_g, __high2float(s_val.p1), b0.w));
                blk.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p2), b1.x),
                                               fmaf(sh_g, __high2float(s_val.p2), b1.y));
                blk.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p3), b1.z),
                                               fmaf(sh_g, __high2float(s_val.p3), b1.w));
            } else {
                (void)block_f32;
                const Bf16x8 b = block_bf16[blk_vec_off];
                blk.p0 =
                    __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p0), __low2float(b.p0)),
                                          fmaf(sh_g, __high2float(s_val.p0), __high2float(b.p0)));
                blk.p1 =
                    __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p1), __low2float(b.p1)),
                                          fmaf(sh_g, __high2float(s_val.p1), __high2float(b.p1)));
                blk.p2 =
                    __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p2), __low2float(b.p2)),
                                          fmaf(sh_g, __high2float(s_val.p2), __high2float(b.p2)));
                blk.p3 =
                    __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p3), __low2float(b.p3)),
                                          fmaf(sh_g, __high2float(s_val.p3), __high2float(b.p3)));
            }
        } else {
            (void)block_f32;
            (void)shared_out;
            (void)shared_gate_logit;
            blk = block_bf16[blk_vec_off];
        }
    }

    hc_post_combine_hc4_vec8_finish<WithNorm, Evict>(
        hc_state, blk, inject_w, next_norm_w, hc_norm_out, t, tid, n_vec, hidden, eps, q8_qs, q8_ds,
        pol);
}

template <int Ranks, bool WithGatedShared, bool WithNorm>
__global__ void __launch_bounds__(k_threads)
allreduce_hc_post_combine_hc4_vec8_kernel(const cuda::AllReduceRankView ar_view,
                                          Bf16x8* __restrict__ hc_state,
                                          const float4* __restrict__ block_f32,
                                          const Bf16x8* __restrict__ block_bf16,
                                          const Bf16x8* __restrict__ shared_out,
                                          const __nv_bfloat16* __restrict__ shared_gate_logit,
                                          const float* __restrict__ inject_w,
                                          const float4* __restrict__ next_norm_w,
                                          Bf16x8* __restrict__ hc_norm_out, uint32_t rows,
                                          int hidden, float eps, int32_t* __restrict__ q8_qs,
                                          float2* __restrict__ q8_ds) {
    static_assert(k_threads == cuda::k_allreduce_threads);
    static_assert(Ranks == 2 || Ranks == 4);
    __shared__ uint32_t s_code;

    const uint32_t block = blockIdx.x;
    const int t = static_cast<int>(block);
    const int tid = static_cast<int>(threadIdx.x);
    auto* local = cuda::allreduce_local(ar_view);
    if (tid == 0) s_code = cuda::ar_ld_volatile_u32(&local->status);
    __syncthreads();
    if (s_code != 0u) return;

    const uint32_t seq = local->ctr[block][0] + 1u;
    const uint32_t slot = seq & 1u;
    const int n_vec = hidden >> 3;
    const std::size_t idx = static_cast<std::size_t>(block) * static_cast<std::size_t>(n_vec) +
                            static_cast<std::size_t>(tid);

    Bf16x8 me_bf16{};
    if constexpr (WithGatedShared) {
        (void)block_bf16;
        const float sh_g = sigmoid_f32(__bfloat162float(__ldg(shared_gate_logit + t)));
        const Bf16x8 s_val = shared_out[idx];
        const std::size_t f4_off = idx * 2;
        const float4 b0 = block_f32[f4_off];
        const float4 b1 = block_f32[f4_off + 1];
        me_bf16.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p0), b0.x),
                                           fmaf(sh_g, __high2float(s_val.p0), b0.y));
        me_bf16.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p1), b0.z),
                                           fmaf(sh_g, __high2float(s_val.p1), b0.w));
        me_bf16.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p2), b1.x),
                                           fmaf(sh_g, __high2float(s_val.p2), b1.y));
        me_bf16.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s_val.p3), b1.z),
                                           fmaf(sh_g, __high2float(s_val.p3), b1.w));
    } else {
        (void)block_f32;
        (void)shared_out;
        (void)shared_gate_logit;
        me_bf16 = block_bf16[idx];
    }

    const uint4 me = bf16x8_to_u4(me_bf16);
    cuda::allreduce_push_u4<Ranks>(ar_view, slot, idx, me);
    __syncthreads();
    if (tid == 0) s_code = cuda::allreduce_signal_and_wait<Ranks>(ar_view, block, slot, seq, rows);
    __syncthreads();
    if (s_code != 0u) return;

    const uint4 sum_u4 = cuda::allreduce_pull_and_sum_u4<Ranks, false>(ar_view, slot, idx, me);
    if (tid == 0) local->ctr[block][0] = seq;
    const Bf16x8 blk = u4_to_bf16x8(sum_u4);

    hc_post_combine_hc4_vec8_finish<WithNorm, seppia::kernels::l2::Evict::none>(
        hc_state, blk, inject_w, next_norm_w, hc_norm_out, t, tid, n_vec, hidden, eps, q8_qs, q8_ds,
        0ull);
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_scalar_kernel(__nv_bfloat16* __restrict__ hc_state,
                              const float* __restrict__ block_f32,
                              const __nv_bfloat16* __restrict__ block_bf16,
                              const __nv_bfloat16* __restrict__ shared_out,
                              const __nv_bfloat16* __restrict__ shared_gate_logit,
                              const float* __restrict__ inject_w,
                              const float* __restrict__ next_norm_w,
                              __nv_bfloat16* __restrict__ hc_norm_out, int hidden, int hc_count,
                              float eps) {
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const std::size_t hc_row = static_cast<std::size_t>(tc) * hidden;
    const std::size_t blk_row = static_cast<std::size_t>(t) * hidden;
    const float inj = inject_w[tc];
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    }

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float blk = BlockIsF32 ? block_f32[blk_row + d] : __bfloat162float(block_bf16[blk_row + d]);
        if constexpr (HasShared) {
            blk = __bfloat162float(
                __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[blk_row + d]), blk)));
        }
        const float res = __bfloat162float(hc_state[hc_row + d]);
        const __nv_bfloat16 h_new = __float2bfloat16_rn(fmaf(inj, blk, res));
        hc_state[hc_row + d] = h_new;
        if constexpr (WithNorm) {
            const float v = __bfloat162float(h_new);
            ss = fmaf(v, v, ss);
        }
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        const std::size_t w_off = static_cast<std::size_t>(c) * hidden;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
            const float v = __bfloat162float(hc_state[hc_row + d]);
            hc_norm_out[hc_row + d] = __float2bfloat16_rn(v * inv_rms * next_norm_w[w_off + d]);
        }
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
bool launch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                            const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                            const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                            const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                            int hidden, int hc_count, float eps, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    const bool aligned =
        is_aligned_16(hc_state) &&
        (!BlockIsF32 || is_aligned_16(block_f32)) &&
        (BlockIsF32 || is_aligned_16(block_bf16)) &&
        (!HasShared || is_aligned_16(shared_out)) &&
        (!WithNorm || (is_aligned_16(next_norm_w) && is_aligned_16(hc_norm_out)));
    if (hidden > 0 && hidden <= 8 * k_threads && (hidden & 7) == 0 && aligned) {
        const bool emit_q8 = WithNorm && (q8_qs != nullptr) && (q8_ds != nullptr) &&
                             ((hidden & 255) == 0);
        auto* hc_v = reinterpret_cast<Bf16x8*>(hc_state);
        auto* bf32_v = reinterpret_cast<const float4*>(block_f32);
        auto* b16_v = reinterpret_cast<const Bf16x8*>(block_bf16);
        auto* sh_v = reinterpret_cast<const Bf16x8*>(shared_out);
        auto* nw_v = reinterpret_cast<const float4*>(next_norm_w);
        auto* hn_v = reinterpret_cast<Bf16x8*>(hc_norm_out);
        int32_t* qs_p = emit_q8 ? q8_qs : nullptr;
        auto* ds_p = emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr;
        if (tokens > k_hc_int8_max_m && hc_count == 4) {
            const unsigned grid = static_cast<unsigned>(tokens);
            hc_post_combine_hc4_vec8_kernel<HasShared, BlockIsF32, WithNorm,
                                            seppia::kernels::l2::Evict::first>
                <<<grid, k_threads, 0, stream>>>(hc_v, bf32_v, b16_v, sh_v, shared_gate_logit,
                                                 inject_w, nw_v, hn_v, hidden, eps, qs_p, ds_p);
        } else {
            const unsigned grid = static_cast<unsigned>(tokens * hc_count);
            hc_post_combine_vec8_kernel<HasShared, BlockIsF32, WithNorm>
                <<<grid, k_threads, 0, stream>>>(hc_v, bf32_v, b16_v, sh_v, shared_gate_logit,
                                                 inject_w, nw_v, hn_v, hidden, hc_count, eps, qs_p,
                                                 ds_p);
        }
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    const unsigned scalar_grid = static_cast<unsigned>(tokens * hc_count);
    hc_post_combine_scalar_kernel<HasShared, BlockIsF32, WithNorm>
        <<<scalar_grid, k_threads, 0, stream>>>(hc_state, block_f32, block_bf16, shared_out,
                                                shared_gate_logit, inject_w, next_norm_w,
                                                hc_norm_out, hidden, hc_count, eps);
    CUDA_CHECK(cudaGetLastError());
    return false;
}

template <class Fn>
void dispatch_bool(bool a, bool b, Fn&& fn) {
    if (a) {
        if (b) fn(std::true_type{}, std::true_type{});
        else fn(std::true_type{}, std::false_type{});
    } else {
        if (b) fn(std::false_type{}, std::true_type{});
        else fn(std::false_type{}, std::false_type{});
    }
}

template <int Ranks>
void launch_allreduce_hc_post_combine(const cuda::AllReduceRankView& ar_view, Bf16x8* hc_v,
                                      const float4* bf32_v, const Bf16x8* b16_v,
                                      const Bf16x8* sh_v, const __nv_bfloat16* shared_gate_logit,
                                      const float* inject_w, const float4* nw_v, Bf16x8* hn_v,
                                      uint32_t rows_u32, int hidden, float eps, int32_t* qs_p,
                                      float2* ds_p, bool has_shared, bool with_norm,
                                      cudaStream_t stream) {
    dispatch_bool(has_shared, with_norm, [&](auto shared_c, auto norm_c) {
        allreduce_hc_post_combine_hc4_vec8_kernel<Ranks, decltype(shared_c)::value,
                                                  decltype(norm_c)::value>
            <<<rows_u32, k_threads, 0, stream>>>(ar_view, hc_v, bf32_v, b16_v, sh_v,
                                                 shared_gate_logit, inject_w, nw_v, hn_v, rows_u32,
                                                 hidden, eps, qs_p, ds_p);
    });
}

template <bool MoeIsF32>
__global__ void __launch_bounds__(k_threads)
add_gated_shared_vec8_kernel(const float4* __restrict__ moe_f32, const Bf16x8* moe_bf16,
                             const Bf16x8* __restrict__ shared_out,
                             const __nv_bfloat16* __restrict__ shared_gate_logit,
                             Bf16x8* out_bf16, int tokens, int n_vec) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(n_vec);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(n_vec));
    const float sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    const Bf16x8 s = shared_out[idx];
    Bf16x8 y{};
    if constexpr (MoeIsF32) {
        const float4 b0 = moe_f32[idx * 2];
        const float4 b1 = moe_f32[idx * 2 + 1];
        y.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p0), b0.x),
                                     fmaf(sh_g, __high2float(s.p0), b0.y));
        y.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p1), b0.z),
                                     fmaf(sh_g, __high2float(s.p1), b0.w));
        y.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p2), b1.x),
                                     fmaf(sh_g, __high2float(s.p2), b1.y));
        y.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p3), b1.z),
                                     fmaf(sh_g, __high2float(s.p3), b1.w));
    } else {
        const Bf16x8 b = moe_bf16[idx];
        y.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p0), __low2float(b.p0)),
                                     fmaf(sh_g, __high2float(s.p0), __high2float(b.p0)));
        y.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p1), __low2float(b.p1)),
                                     fmaf(sh_g, __high2float(s.p1), __high2float(b.p1)));
        y.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p2), __low2float(b.p2)),
                                     fmaf(sh_g, __high2float(s.p2), __high2float(b.p2)));
        y.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p3), __low2float(b.p3)),
                                     fmaf(sh_g, __high2float(s.p3), __high2float(b.p3)));
    }
    out_bf16[idx] = y;
}

template <bool MoeIsF32>
__global__ void __launch_bounds__(k_threads)
add_gated_shared_scalar_kernel(const float* __restrict__ moe_f32, const __nv_bfloat16* moe_bf16,
                               const __nv_bfloat16* __restrict__ shared_out,
                               const __nv_bfloat16* __restrict__ shared_gate_logit,
                               __nv_bfloat16* out_bf16, int tokens, int hidden) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const float sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    const float b = MoeIsF32 ? moe_f32[idx] : __bfloat162float(moe_bf16[idx]);
    out_bf16[idx] = __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[idx]), b));
}

__global__ void __launch_bounds__(k_threads)
swiglu_split_vec8_kernel(const Bf16x8* gate, const Bf16x8* __restrict__ up,
                         Bf16x8* out, std::size_t n_vec) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= n_vec) return;
    const Bf16x8 gv = gate[idx];
    const Bf16x8 uv = up[idx];
    Bf16x8 yv{};
    yv.p0 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p0)) * __low2float(uv.p0),
                                  silu_f32(__high2float(gv.p0)) * __high2float(uv.p0));
    yv.p1 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p1)) * __low2float(uv.p1),
                                  silu_f32(__high2float(gv.p1)) * __high2float(uv.p1));
    yv.p2 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p2)) * __low2float(uv.p2),
                                  silu_f32(__high2float(gv.p2)) * __high2float(uv.p2));
    yv.p3 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p3)) * __low2float(uv.p3),
                                  silu_f32(__high2float(gv.p3)) * __high2float(uv.p3));
    out[idx] = yv;
}

__global__ void __launch_bounds__(k_threads)
swiglu_split_scalar_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* __restrict__ up,
                           __nv_bfloat16* out, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= count) return;
    const float g = __bfloat162float(gate[idx]);
    out[idx] = __float2bfloat16_rn(silu_f32(g) * __bfloat162float(up[idx]));
}

__global__ void __launch_bounds__(k_threads)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int head_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int th = static_cast<int>(blockIdx.x);
    const std::size_t src_off = static_cast<std::size_t>(th) * (2 * head_dim);
    const std::size_t dst_off = static_cast<std::size_t>(th) * head_dim;
    const int tid = static_cast<int>(threadIdx.x);

    if (head_dim <= k_threads) {
        const float v = (tid < head_dim) ? __bfloat162float(qg[src_off + tid]) : 0.0f;
        const float inv_rms =
            rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
        if (tid < head_dim) {
            q_out[dst_off + tid] = __float2bfloat16_rn(v * inv_rms * q_norm_w[tid]);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(head_dim) + eps);
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        q_out[dst_off + d] = __float2bfloat16_rn(v * inv_rms * q_norm_w[d]);
    }
}

__global__ void __launch_bounds__(k_threads)
split_cols_vec8_kernel(const Bf16x8* __restrict__ src, Bf16x8* __restrict__ dst_a,
                       Bf16x8* __restrict__ dst_b, int tokens, int vec_a, int vec_b) {
    const int stride = vec_a + vec_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < vec_a) {
        dst_a[static_cast<std::size_t>(t) * vec_a + c] = src[idx];
    } else {
        dst_b[static_cast<std::size_t>(t) * vec_b + (c - vec_a)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_cols_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_a,
                       __nv_bfloat16* __restrict__ dst_b, int tokens, int cols_a, int cols_b) {
    const int stride = cols_a + cols_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_a) {
        dst_a[static_cast<std::size_t>(t) * cols_a + c] = src[idx];
    } else {
        dst_b[static_cast<std::size_t>(t) * cols_b + (c - cols_a)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_qkv_vec8_kernel(const Bf16x8* __restrict__ src, Bf16x8* __restrict__ dst_q,
                      Bf16x8* __restrict__ dst_k, Bf16x8* __restrict__ dst_v, int tokens,
                      int vec_q, int vec_k, int vec_v) {
    const int stride = vec_q + vec_k + vec_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < vec_q) {
        dst_q[static_cast<std::size_t>(t) * vec_q + c] = src[idx];
    } else if (c < vec_q + vec_k) {
        dst_k[static_cast<std::size_t>(t) * vec_k + (c - vec_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * vec_v + (c - vec_q - vec_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_qkv_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_q,
                      __nv_bfloat16* __restrict__ dst_k, __nv_bfloat16* __restrict__ dst_v,
                      int tokens, int cols_q, int cols_k, int cols_v) {
    const int stride = cols_q + cols_k + cols_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_q) {
        dst_q[static_cast<std::size_t>(t) * cols_q + c] = src[idx];
    } else if (c < cols_q + cols_k) {
        dst_k[static_cast<std::size_t>(t) * cols_k + (c - cols_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * cols_v + (c - cols_q - cols_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
ple_gate_value_kernel(const __nv_bfloat16* __restrict__ key_normed,
                      const __nv_bfloat16* __restrict__ query_normed,
                      const __nv_bfloat16* __restrict__ value,
                      __nv_bfloat16* __restrict__ gated_out, int hc_count, int hidden,
                      float inv_sqrt_hidden) {
    __shared__ float smem[k_threads >> 5];
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const std::size_t hc_off = static_cast<std::size_t>(tc) * hidden;
    const std::size_t v_off = static_cast<std::size_t>(t) * hidden;

    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        dot = fmaf(__bfloat162float(key_normed[hc_off + d]),
                   __bfloat162float(query_normed[hc_off + d]), dot);
    }
    const float s = block_reduce_sum(dot, smem) * inv_sqrt_hidden;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sigmoid_f32(sg * mag);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        gated_out[hc_off + d] = __float2bfloat16_rn(__bfloat162float(value[v_off + d]) * g);
    }
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_kernel(const __nv_bfloat16* __restrict__ x_norm,
                             const __nv_bfloat16* __restrict__ gated_val,
                             const float* __restrict__ conv_w, const float* state_in,
                             float* state_out, __nv_bfloat16* __restrict__ hc_state,
                             int tokens, int channels, float* __restrict__ state_snapshots,
                             int commit_tokens) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    const int commit_at = (commit_tokens >= 0 && commit_tokens <= tokens) ? commit_tokens : tokens;
    if (commit_at == 0 && state_out != nullptr && state_out != state_in) {
        state_out[0 * C + c] = s0;
        state_out[1 * C + c] = s1;
        state_out[2 * C + c] = s2;
        state_out[3 * C + c] = s3;
        state_out[4 * C + c] = s4;
        state_out[5 * C + c] = s5;
        state_out[6 * C + c] = s6;
        state_out[7 * C + c] = s7;
        state_out[8 * C + c] = s8;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (state_snapshots != nullptr) {
            float* snap = state_snapshots + static_cast<std::size_t>(t) * 9 * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
        if (state_out != nullptr && (t + 1) == commit_at) {
            state_out[0 * C + c] = s0;
            state_out[1 * C + c] = s1;
            state_out[2 * C + c] = s2;
            state_out[3 * C + c] = s3;
            state_out[4 * C + c] = s4;
            state_out[5 * C + c] = s5;
            state_out[6 * C + c] = s6;
            state_out[7 * C + c] = s7;
            state_out[8 * C + c] = s8;
        }
    }
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float sub = static_cast<float>(man) * (1.0f / 512.0f);
        return sign ? -sub : sub;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    const uint32_t f_exp = (exp + 120u) << 23;
    const uint32_t f_man = man << 20;
    return __uint_as_float(sign | f_exp | f_man);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_fp8_kernel(const uint8_t* __restrict__ src, float scale, int elems,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(e4m3_to_f32_dev(src[idx]) * scale);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f16_kernel(const __half* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f32_kernel(const float* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ void __launch_bounds__(k_threads)
select_row_bf16_kernel(const __nv_bfloat16* __restrict__ src, int row_idx, int cols,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
copy_f32_device_vec4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                            std::size_t elems4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= elems4) return;
    const uint64_t pol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    const uint4 v = seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(src + idx, pol);
    seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(dst + idx, v, pol);
}

__global__ void __launch_bounds__(k_threads)
copy_f32_device_kernel(const float* __restrict__ src, float* __restrict__ dst, std::size_t elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= elems) return;
    dst[idx] = src[idx];
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_batched_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                     const __nv_bfloat16* __restrict__ gated_val,
                                     const float* __restrict__ conv_w,
                                     float* const* __restrict__ slot_states,
                                     float* const* __restrict__ slot_snaps,
                                     __nv_bfloat16* __restrict__ hc_state,
                                     const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                     int channels, bool record_snapshots,
                                     std::size_t state_offset_elems,
                                     std::size_t snap_offset_elems) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int b = static_cast<int>(blockIdx.z);
    const std::size_t C = static_cast<std::size_t>(channels);
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) {
        for (int t = 0; t < m_stride; ++t) {
            hc_state[(lane_row0 + static_cast<std::size_t>(t)) * C + c] =
                __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const int eff_valid =
        lane.m_valid <= 0 ? 0 : (lane.m_valid < m_stride ? lane.m_valid : m_stride);
    float* const state = slot_states[lane.phys_slot] + state_offset_elems;
    float* const snap_base =
        (record_snapshots && slot_snaps != nullptr && slot_snaps[lane.phys_slot] != nullptr)
            ? (slot_snaps[lane.phys_slot] + snap_offset_elems)
            : nullptr;

    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state[0 * C + c];
    float s1 = state[1 * C + c];
    float s2 = state[2 * C + c];
    float s3 = state[3 * C + c];
    float s4 = state[4 * C + c];
    float s5 = state[5 * C + c];
    float s6 = state[6 * C + c];
    float s7 = state[7 * C + c];
    float s8 = state[8 * C + c];

    for (int t = 0; t < eff_valid; ++t) {
        const std::size_t off = (lane_row0 + static_cast<std::size_t>(t)) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (snap_base != nullptr) {
            float* const snap = snap_base + static_cast<std::size_t>(t) * 9u * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
    }

    if (eff_valid > 0) {
        state[0 * C + c] = s0;
        state[1 * C + c] = s1;
        state[2 * C + c] = s2;
        state[3 * C + c] = s3;
        state[4 * C + c] = s4;
        state[5 * C + c] = s5;
        state[6 * C + c] = s6;
        state[7 * C + c] = s7;
        state[8 * C + c] = s8;
    }

    for (int t = eff_valid; t < m_stride; ++t) {
        hc_state[(lane_row0 + static_cast<std::size_t>(t)) * C + c] = __float2bfloat16_rn(0.0f);
    }
}

__global__ void __launch_bounds__(k_threads)
commit_snap_states_batched_kernel(const SnapCopyDesc* __restrict__ descs, int accepted_idx,
                                  const int32_t* __restrict__ accepted_idx_dev) {
    const int idx = accepted_idx_dev ? *accepted_idx_dev : accepted_idx;
    if (idx < 0) return;

    const SnapCopyDesc desc = descs[blockIdx.y];
    const uint32_t elems = desc.elems;
    if (elems == 0u) return;

    const float* const src = desc.snap_base + static_cast<std::size_t>(idx) * elems;
    float* const dst = desc.dst;
    const uint32_t tid = blockIdx.x * static_cast<uint32_t>(k_threads) + threadIdx.x;
    const uint32_t stride = gridDim.x * static_cast<uint32_t>(k_threads);

    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (aligned) {
        const uint32_t elems4 = elems >> 2;
        const auto* const src4 = reinterpret_cast<const float4*>(src);
        auto* const dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < elems4; i += stride) {
            dst4[i] = src4[i];
        }
        const uint32_t tail_rem = elems & 3u;
        if (tid < tail_rem) {
            const uint32_t tail_start = elems4 << 2;
            dst[tail_start + tid] = src[tail_start + tid];
        }
    } else {
        for (uint32_t i = tid; i < elems; i += stride) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(k_threads)
commit_snap_states_multi_slot_kernel(const SnapCopyDesc* __restrict__ slot_descs,
                                     int descs_per_slot,
                                     const Qwen4BatchLaneDesc* __restrict__ lanes,
                                     const int32_t* __restrict__ accepted_idx_dev) {
    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int idx = accepted_idx_dev != nullptr ? accepted_idx_dev[b] : lane.accepted_idx;
    if (idx < 0) return;
    if (lane.m_valid > 0 && idx >= lane.m_valid) return;

    const SnapCopyDesc desc =
        slot_descs[static_cast<std::size_t>(lane.phys_slot) *
                       static_cast<std::size_t>(descs_per_slot) +
                   blockIdx.y];
    const uint32_t elems = desc.elems;
    if (elems == 0u || desc.snap_base == nullptr || desc.dst == nullptr) return;

    const float* const src = desc.snap_base + static_cast<std::size_t>(idx) * elems;
    float* const dst = desc.dst;
    const uint32_t tid = blockIdx.x * static_cast<uint32_t>(k_threads) + threadIdx.x;
    const uint32_t stride = gridDim.x * static_cast<uint32_t>(k_threads);

    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (aligned) {
        const uint32_t elems4 = elems >> 2;
        const auto* const src4 = reinterpret_cast<const float4*>(src);
        auto* const dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < elems4; i += stride) {
            dst4[i] = src4[i];
        }
        const uint32_t tail_rem = elems & 3u;
        if (tid < tail_rem) {
            const uint32_t tail_start = elems4 << 2;
            dst[tail_start + tid] = src[tail_start + tid];
        }
    } else {
        for (uint32_t i = tid; i < elems; i += stride) {
            dst[i] = src[i];
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(512, 2)
hc_down_inject_silu_int8_m1_kernel(const uint4* __restrict__ w_u4,
                                   const float* __restrict__ scales,
                                   const uint4* __restrict__ x_u4, __nv_bfloat16* __restrict__ lo_out,
                                   float* __restrict__ inject_out, int rows, bool merged_inject) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 4;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    uint4 wv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        wv[r] = (row < rows)
                    ? seppia::kernels::l2::ld_stream_256b<Evict>(
                          w_u4 + static_cast<std::size_t>(row) * 512 + tid, wpol)
                    : make_uint4(0u, 0u, 0u, 0u);
    }

    float xf_lo[8], xf_hi[8];
    seppia::kernels::unpack_bf16x8(__ldg(x_u4 + tid * 2), xf_lo);
    seppia::kernels::unpack_bf16x8(__ldg(x_u4 + tid * 2 + 1), xf_hi);

    __shared__ float sm[16][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float wf[16];
        seppia::kernels::unpack_i8_sm_x16(wv[r], wf);
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0 = fmaf(wf[j], xf_lo[j], a0);
            a1 = fmaf(wf[8 + j], xf_hi[j], a1);
        }
        const float part = seppia::kernels::warp_reduce_sum(a0 + a1);
        if (lane == 0) sm[warp][r] = part;
    }
    __syncthreads();

    if (tid < 4) {
        const int row = row0 + tid;
        if (row < rows) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) s += sm[w][tid];
            const float raw =
                seppia::kernels::round_bf16(s * __ldg(scales + row) * seppia::kernels::k_int8_sm_unit);
            const float v = raw * 0.25f;
            if (row < 256) {
                lo_out[row] = __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[row - 256] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <int M, bool MultiTile, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
hc_down_inject_silu_int8_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                                    const __nv_bfloat16* __restrict__ x,
                                    __nv_bfloat16* __restrict__ lo_out,
                                    float* __restrict__ inject_out, int rows, int total_tokens,
                                    bool merged_inject, float* __restrict__ split_partial,
                                    uint32_t* __restrict__ split_done) {
    constexpr int k_wsk = 8;
    constexpr int k_gsk = 4;
    constexpr int k_ks = 8192 / (k_wsk * k_gsk);
    constexpr int k_nj = k_ks / 64;
    __shared__ float cs[k_wsk][8][17];
    __shared__ uint32_t sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int gsk = static_cast<int>(blockIdx.y);
    const int r0 = bx * 16;
    if (r0 >= rows) return;

    int m_off = 0;
    int tile_m = M;
    std::size_t tile_bx = static_cast<std::size_t>(bx);
    if constexpr (MultiTile) {
        const int m_tile = static_cast<int>(blockIdx.z);
        m_off = m_tile * 8;
        const int rem = total_tokens - m_off;
        tile_m = rem < 8 ? rem : 8;
        tile_bx = static_cast<std::size_t>(m_tile) * gridDim.x + static_cast<std::size_t>(bx);
    } else {
        (void)total_tokens;
    }

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool la = ra < rows;
    const bool lb = rb < rows;
    const bool lx = g < tile_m;
    const std::size_t c0 = static_cast<std::size_t>((gsk * k_wsk + warp) * k_ks + t * 16);
    const uint8_t* wa = w + static_cast<std::size_t>(la ? ra : 0) * 8192u + c0;
    const uint8_t* wb = w + static_cast<std::size_t>(lb ? rb : 0) * 8192u + c0;
    const __nv_bfloat16* xp =
        x + static_cast<std::size_t>(m_off + (lx ? g : 0)) * 8192u + c0;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int jb = 0; jb < k_nj; jb += 2) {
        uint4 a_vec[2], b_vec[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * 64u;
            a_vec[u] = la ? seppia::kernels::l2::ld_stream_256b<Evict>(wa + off, wpol)
                          : make_uint4(0u, 0u, 0u, 0u);
            b_vec[u] = lb ? seppia::kernels::l2::ld_stream_256b<Evict>(wb + off, wpol)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * 64u;
            const uint4 x0 = lx ? __ldg(reinterpret_cast<const uint4*>(xp + xoff))
                                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = lx ? __ldg(reinterpret_cast<const uint4*>(xp + xoff + 8))
                                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t aw[4] = {a_vec[u].x, a_vec[u].y, a_vec[u].z, a_vec[u].w};
            const uint32_t bw[4] = {b_vec[u].x, b_vec[u].y, b_vec[u].z, b_vec[u].w};
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af[4] = {seppia::kernels::i8_sm_lo_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_lo_to_bf16x2(bw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(bw[s])};
                seppia::kernels::mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
            }
        }
    }

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    constexpr std::size_t k_slot_elems = static_cast<std::size_t>(16 * M);
    if (tid < 16 * tile_m) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_wsk; ++k) s += cs[k][pm][pr];
        __stcg(split_partial +
                   (tile_bx * k_gsk + static_cast<std::size_t>(gsk)) * k_slot_elems +
                   static_cast<std::size_t>(pm) * 16 + pr,
               s);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t ticket;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(split_done + tile_bx)
                     : "memory");
        sm_is_last = ((ticket & (k_gsk - 1u)) == (k_gsk - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm_is_last == 0u) return;

    if (tid < 16 * tile_m) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        const int row = r0 + pr;
        if (row < rows) {
            float total = 0.0f;
            const std::size_t base_off = tile_bx * k_gsk * k_slot_elems +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < k_gsk; ++k) {
                total += __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * k_slot_elems);
            }
            const float raw = seppia::kernels::round_bf16(total * __ldg(scales + row) *
                                                          seppia::kernels::k_int8_sm_unit);
            const float v = raw * 0.25f;
            const std::size_t out_m = static_cast<std::size_t>(m_off + pm);
            if (row < 256) {
                lo_out[out_m * 256 + row] = __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[out_m * 4 + (row - 256)] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(512, 2)
hc_up_pre_mix_int8_m1_kernel(const uint4* __restrict__ w_u4, const float* __restrict__ scales,
                             const __nv_bfloat16* __restrict__ lo,
                             const __nv_bfloat16* __restrict__ xn,
                             __nv_bfloat16* __restrict__ mixed, int hidden,
                             __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                             int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    (void)num_taps;
    __shared__ float s_lo[256];
    __shared__ float s_sc[4][32];
    __shared__ float s_xn[4][32];
    __shared__ uint16_t s_out[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int g = tid >> 4;
    const int l16 = tid & 15;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int d = blk * 32 + g;
    uint4 wv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t row = static_cast<std::size_t>(c) * hidden + d;
        wv[c] = seppia::kernels::l2::ld_stream_256b<Evict>(w_u4 + row * 16 + l16, wpol);
    }

    if (tid < 256) {
        s_lo[tid] = __bfloat162float(__ldg(lo + tid));
    } else if (tid < 384) {
        const int idx = tid - 256;
        const int c = idx >> 5;
        const int dl = idx & 31;
        const std::size_t row = static_cast<std::size_t>(c) * hidden + blk * 32 + dl;
        s_sc[c][dl] = __ldg(scales + row) * seppia::kernels::k_int8_sm_unit;
        s_xn[c][dl] = __bfloat162float(__ldg(xn + row));
    }
    __syncthreads();

    float xl[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) xl[j] = s_lo[l16 * 16 + j];

    float acc_mix = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float wf[16];
        seppia::kernels::unpack_i8_sm_x16(wv[c], wf);
        float d0 = 0.0f;
        float d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 = fmaf(wf[j], xl[j], d0);
            d1 = fmaf(wf[8 + j], xl[8 + j], d1);
        }
        const float dot = seppia::kernels::half_warp_reduce_sum(d0 + d1);
        if (l16 == 0) {
            const float gv = seppia::kernels::round_bf16(dot * s_sc[c][g]);
            acc_mix = fmaf(s_xn[c][g], sigmoid_f32(gv), acc_mix);
        }
    }
    if (l16 == 0) {
        s_out[g] = seppia::kernels::f32_to_bf16_bits(acc_mix * 0.25f);
    }
    __syncthreads();

    if (tid < 32) {
        const int out_d = blk * 32 + tid;
        const uint16_t ob = s_out[tid];
        const __nv_bfloat16 out_bf = __ushort_as_bfloat16(ob);
        mixed[out_d] = out_bf;
        if (taps != nullptr) {
            taps[static_cast<std::size_t>(tap_slot) * hidden + out_d] = out_bf;
        }
        if (q8_qs != nullptr) {
            emit_q8_1_warp32(seppia::kernels::bf16_bits_to_f32(ob),
                             q8_qs + static_cast<std::size_t>(blk) * 8, q8_ds + blk, tid);
        }
    }
}

template <int M, bool MultiTile, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
hc_up_pre_mix_int8_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                              const __nv_bfloat16* __restrict__ lo,
                              const __nv_bfloat16* __restrict__ xn,
                              __nv_bfloat16* __restrict__ mixed, int hidden, int total_tokens,
                              __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    __shared__ uint4 s_lo[M][32];
    __shared__ float s_mix[4][M][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int blk = static_cast<int>(blockIdx.x);
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    if constexpr (MultiTile) {
        const int m_off_init = static_cast<int>(blockIdx.y) * 8;
        const int rem_init = total_tokens - m_off_init;
        const int tile_m_init = rem_init < 8 ? rem_init : 8;
        const auto* lo_u4 =
            reinterpret_cast<const uint4*>(lo + static_cast<std::size_t>(m_off_init) * 256u);
        s_lo[warp][lane] =
            (warp < tile_m_init) ? __ldg(lo_u4 + tid) : make_uint4(0u, 0u, 0u, 0u);
    } else {
        (void)total_tokens;
        const auto* lo_u4 = reinterpret_cast<const uint4*>(lo);
        if (tid < M * 32) {
            s_lo[warp][lane] = __ldg(lo_u4 + tid);
        }
    }
    __syncthreads();

    const int c_grp = warp >> 1;
    const int half = warp & 1;
    const int d0 = blk * 32 + half * 16;
    const std::size_t row_a = static_cast<std::size_t>(c_grp) * hidden + (d0 + rg);
    const std::size_t row_b = row_a + 8u;
    const std::size_t c0 = static_cast<std::size_t>(t * 16);
    const uint8_t* wa = w + row_a * 256u + c0;
    const uint8_t* wb = w + row_b * 256u + c0;
    const bool lx = rg < M;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int jb = 0; jb < 4; jb += 2) {
        uint4 a_vec[2], b_vec[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * 64u;
            a_vec[u] = seppia::kernels::l2::ld_stream_256b<Evict>(wa + off, wpol);
            b_vec[u] = seppia::kernels::l2::ld_stream_256b<Evict>(wb + off, wpol);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int xoff = (jb + u) * 8 + t * 2;
            const uint4 x0 = lx ? s_lo[rg][xoff] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = lx ? s_lo[rg][xoff + 1] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t aw[4] = {a_vec[u].x, a_vec[u].y, a_vec[u].z, a_vec[u].w};
            const uint32_t bw[4] = {b_vec[u].x, b_vec[u].y, b_vec[u].z, b_vec[u].w};
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af[4] = {seppia::kernels::i8_sm_lo_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_lo_to_bf16x2(bw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(bw[s])};
                seppia::kernels::mma_m16n8k16_bf16(acc, af, xw[2 * s], xw[2 * s + 1]);
            }
        }
    }

    int m_off = 0;
    int tile_m = M;
    if constexpr (MultiTile) {
        m_off = static_cast<int>(blockIdx.y) * 8;
        const int rem = total_tokens - m_off;
        tile_m = rem < 8 ? rem : 8;
    }

    const float sa = __ldg(scales + row_a) * seppia::kernels::k_int8_sm_unit;
    const float sb = __ldg(scales + row_b) * seppia::kernels::k_int8_sm_unit;
    const std::size_t hc_dim = static_cast<std::size_t>(hidden) * 4u;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < tile_m) {
        const float ga0 = seppia::kernels::round_bf16(acc[0] * sa);
        const float gb0 = seppia::kernels::round_bf16(acc[2] * sb);
        const std::size_t xn_base0 = static_cast<std::size_t>(m_off + m0) * hc_dim;
        const float xa0 = __bfloat162float(__ldg(xn + xn_base0 + row_a));
        const float xb0 = __bfloat162float(__ldg(xn + xn_base0 + row_b));
        s_mix[c_grp][m0][half * 16 + rg] = xa0 * sigmoid_f32(ga0);
        s_mix[c_grp][m0][half * 16 + rg + 8] = xb0 * sigmoid_f32(gb0);
    }
    if (m1 < tile_m) {
        const float ga1 = seppia::kernels::round_bf16(acc[1] * sa);
        const float gb1 = seppia::kernels::round_bf16(acc[3] * sb);
        const std::size_t xn_base1 = static_cast<std::size_t>(m_off + m1) * hc_dim;
        const float xa1 = __bfloat162float(__ldg(xn + xn_base1 + row_a));
        const float xb1 = __bfloat162float(__ldg(xn + xn_base1 + row_b));
        s_mix[c_grp][m1][half * 16 + rg] = xa1 * sigmoid_f32(ga1);
        s_mix[c_grp][m1][half * 16 + rg + 8] = xb1 * sigmoid_f32(gb1);
    }
    __syncthreads();

    if (warp < tile_m) {
        const int d = blk * 32 + lane;
        const std::size_t out_m = static_cast<std::size_t>(m_off + warp);
        const float sum = (((s_mix[0][warp][lane] + s_mix[1][warp][lane]) + s_mix[2][warp][lane]) +
                           s_mix[3][warp][lane]) *
                          0.25f;
        const __nv_bfloat16 out_bf = __float2bfloat16_rn(sum);
        mixed[out_m * hidden + d] = out_bf;
        if (taps != nullptr) {
            const std::size_t tap_off = (out_m * num_taps + tap_slot) * hidden + d;
            taps[tap_off] = out_bf;
        }
        if (q8_qs != nullptr) {
            const std::size_t blk_idx =
                out_m * static_cast<std::size_t>(hidden >> 5) + blk;
            emit_q8_1_warp32(__bfloat162float(out_bf), q8_qs + blk_idx * 8, q8_ds + blk_idx, lane);
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
void launch_hc_down_inject_silu_int8_evict(const weights::Dense& w, const __nv_bfloat16* xn,
                                           __nv_bfloat16* lo_out, float* inject_out, int tokens,
                                           bool merged_inject, float* split_partial,
                                           uint32_t* split_done, cudaStream_t stream) {
    const auto* w_u8 = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    if (tokens == 1) {
        const unsigned grid = static_cast<unsigned>((w.rows + 3) / 4);
        hc_down_inject_silu_int8_m1_kernel<Evict><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(w_u8), sc, reinterpret_cast<const uint4*>(xn), lo_out,
            inject_out, w.rows, merged_inject);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tokens <= 8) {
        const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), 4u, 1u);
        switch (tokens) {
            case 2:
                hc_down_inject_silu_int8_mma_kernel<2, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 3:
                hc_down_inject_silu_int8_mma_kernel<3, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 4:
                hc_down_inject_silu_int8_mma_kernel<4, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 5:
                hc_down_inject_silu_int8_mma_kernel<5, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 6:
                hc_down_inject_silu_int8_mma_kernel<6, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 7:
                hc_down_inject_silu_int8_mma_kernel<7, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
            case 8:
                hc_down_inject_silu_int8_mma_kernel<8, false, Evict><<<grid, 256, 0, stream>>>(
                    w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
                    split_done);
                break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(tokens <= k_hc_int8_max_m,
                 "qwen4::hc_down_inject_silu_int8: tokens out of range");
    const unsigned m_tiles = static_cast<unsigned>((tokens + 7) / 8);
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), 4u, m_tiles);
    hc_down_inject_silu_int8_mma_kernel<8, true, Evict><<<grid, 256, 0, stream>>>(
        w_u8, sc, xn, lo_out, inject_out, w.rows, tokens, merged_inject, split_partial,
        split_done);
    CUDA_CHECK(cudaGetLastError());
}

template <seppia::kernels::l2::Evict Evict>
void launch_hc_up_pre_mix_int8_evict(const weights::Dense& w_up, const __nv_bfloat16* lo,
                                     const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens,
                                     int hidden, __nv_bfloat16* taps, int num_taps, int tap_slot,
                                     int32_t* q8_qs, float2* q8_ds, cudaStream_t stream) {
    const auto* w_u8 = static_cast<const uint8_t*>(w_up.data);
    const auto* sc = static_cast<const float*>(w_up.scales);
    const unsigned grid_x = static_cast<unsigned>(hidden >> 5);
    if (tokens == 1) {
        hc_up_pre_mix_int8_m1_kernel<Evict><<<grid_x, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(w_u8), sc, lo, xn, mixed, hidden, taps, num_taps,
            tap_slot, q8_qs, q8_ds);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tokens <= 8) {
        switch (tokens) {
            case 2:
                hc_up_pre_mix_int8_mma_kernel<2, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 3:
                hc_up_pre_mix_int8_mma_kernel<3, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 4:
                hc_up_pre_mix_int8_mma_kernel<4, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 5:
                hc_up_pre_mix_int8_mma_kernel<5, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 6:
                hc_up_pre_mix_int8_mma_kernel<6, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 7:
                hc_up_pre_mix_int8_mma_kernel<7, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
            case 8:
                hc_up_pre_mix_int8_mma_kernel<8, false, Evict><<<grid_x, 256, 0, stream>>>(
                    w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs,
                    q8_ds);
                break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(tokens <= k_hc_int8_max_m,
                 "qwen4::hc_up_pre_mix_int8: tokens out of range");
    const dim3 grid(grid_x, static_cast<unsigned>((tokens + 7) / 8));
    hc_up_pre_mix_int8_mma_kernel<8, true, Evict><<<grid, 256, 0, stream>>>(
        w_u8, sc, lo, xn, mixed, hidden, tokens, taps, num_taps, tap_slot, q8_qs, q8_ds);
    CUDA_CHECK(cudaGetLastError());
}

template <int k_n_threads>
__device__ __forceinline__ float block_reduce_sum_n(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_n_threads >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(seppia::kernels::bf16_lo_to_f32(u.x), seppia::kernels::bf16_hi_to_f32(u.x),
                       seppia::kernels::bf16_lo_to_f32(u.y), seppia::kernels::bf16_hi_to_f32(u.y));
}

__device__ __forceinline__ void store_bf16x4_f32(__nv_bfloat16* p, float4 v) {
    const uint2 u =
        make_uint2(seppia::kernels::pack_bf16x2(v.x, v.y), seppia::kernels::pack_bf16x2(v.z, v.w));
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float dot4_f32(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void rope_sincos_cody_waite(int pair, int64_t pos,
                                                       float neg_2_log_theta_over_d, float& s,
                                                       float& c) {
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    const float angle = static_cast<float>(pos) * inv_freq;
    const float turns = rintf(angle * k_inv_two_pi);
    const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
    __sincosf(rem, &s, &c);
}

template <int k_n_threads>
__device__ __forceinline__ void rmsnorm_neox_rope_head(
    const __nv_bfloat16* src, const float* __restrict__ norm_w, __nv_bfloat16* dst, int head_dim,
    int rotary_dim, float eps, float neg_2_log_theta_over_d, int64_t pos, bool apply_rope,
    float* smem, float* s_rot) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = (tid < head_dim) ? __bfloat162float(src[tid]) : 0.0f;
    const float inv_rms =
        rsqrtf(block_reduce_sum_n<k_n_threads>(v * v, smem) / static_cast<float>(head_dim) + eps);
    const float w = (tid < head_dim && norm_w != nullptr) ? norm_w[tid] : 1.0f;
    const __nv_bfloat16 normed =
        (tid < head_dim) ? __float2bfloat16_rn(v * inv_rms * w) : __nv_bfloat16{};

    if (!apply_rope || rotary_dim <= 0) {
        if (tid < head_dim) dst[tid] = normed;
        return;
    }

    if (tid < rotary_dim) s_rot[tid] = __bfloat162float(normed);
    __syncthreads();

    const int half_dim = rotary_dim >> 1;
    if (tid < half_dim) {
        float s = 0.0f;
        float c = 0.0f;
        rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
        const float x0 = s_rot[tid];
        const float x1 = s_rot[tid + half_dim];
        dst[tid] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
        dst[tid + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
    } else if (tid >= rotary_dim && tid < head_dim) {
        dst[tid] = normed;
    }
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_bf16_kernel(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                         int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                         const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                         __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                         int q_heads, int kv_heads, int total_slots, int head_dim, int rotary_dim,
                         float eps, float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev, bool apply_rope,
                         const int32_t* __restrict__ tree_depths) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * v_row_stride +
                                        static_cast<std::size_t>(vh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = v_src[src_off];
        }
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    const float* norm_w = nullptr;
    if (slot < q_heads) {
        src = qg + static_cast<std::size_t>(token) * qg_row_stride +
              static_cast<std::size_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<std::size_t>(token) * k_row_stride +
              static_cast<std::size_t>(kh) * head_dim;
        dst = k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * head_dim;
        norm_w = k_norm_w;
    }

    const int64_t base_pos = pos_dev != nullptr ? pos_dev[0] : pos0;
    const int64_t pos_off = tree_depths != nullptr ? static_cast<int64_t>(tree_depths[token])
                                                   : static_cast<int64_t>(token);
    rmsnorm_neox_rope_head<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, base_pos + pos_off, apply_rope, smem,
                                      s_rot);
}

constexpr int k_idx_threads = 128;

__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_bf16_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                         const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                         __nv_bfloat16* k_out, int idx_q_heads, int idx_kv_heads, int q_slots,
                         int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev,
                         const int32_t* __restrict__ tree_depths) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * src_row_stride +
                                        static_cast<std::size_t>(idx_q_heads + kh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                               static_cast<std::size_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * head_dim;

    const int64_t base_pos = pos_dev != nullptr ? pos_dev[0] : pos0;
    const int64_t pos_off = tree_depths != nullptr ? static_cast<int64_t>(tree_depths[token])
                                                   : static_cast<int64_t>(token);
    rmsnorm_neox_rope_head<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, base_pos + pos_off, true, smem,
                                          s_rot);
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_bf16_batched_kernel(const __nv_bfloat16* qg, int qg_row_stride,
                                 const __nv_bfloat16* k_src, int k_row_stride,
                                 const __nv_bfloat16* v_src, int v_row_stride,
                                 const float* __restrict__ q_norm_w,
                                 const float* __restrict__ k_norm_w, __nv_bfloat16* q_out,
                                 __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                 const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                 int q_heads, int kv_heads, int total_slots, int head_dim,
                                 int rotary_dim, float eps, float neg_2_log_theta_over_d,
                                 bool apply_rope, const int32_t* __restrict__ lane_tree_depths,
                                 int tree_stride) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];

    const int b = static_cast<int>(blockIdx.z);
    const int blk = static_cast<int>(blockIdx.x);
    const int m = blk / total_slots;
    const int slot = blk - m * total_slots;
    const int token = b * m_stride + m;
    const int tid = static_cast<int>(threadIdx.x);
    const Qwen4BatchLaneDesc lane = lanes[b];
    const bool valid = (lane.active != 0) && (m < lane.m_valid);

    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        if (tid < head_dim) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * kv_heads + vh) * head_dim + tid;
            if (valid) {
                const std::size_t src_off = static_cast<std::size_t>(token) * v_row_stride +
                                            static_cast<std::size_t>(vh) * head_dim + tid;
                v_out[dst_off] = v_src[src_off];
            } else {
                v_out[dst_off] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    const float* norm_w = nullptr;
    if (slot < q_heads) {
        src = qg + static_cast<std::size_t>(token) * qg_row_stride +
              static_cast<std::size_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<std::size_t>(token) * k_row_stride +
              static_cast<std::size_t>(kh) * head_dim;
        dst = k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * head_dim;
        norm_w = k_norm_w;
    }

    if (!valid) {
        if (tid < head_dim) dst[tid] = __float2bfloat16_rn(0.0f);
        return;
    }

    const int64_t pos_off =
        lane_tree_depths != nullptr
            ? static_cast<int64_t>(
                  lane_tree_depths[static_cast<std::size_t>(b) *
                                       static_cast<std::size_t>(tree_stride) +
                                   static_cast<std::size_t>(m)])
            : static_cast<int64_t>(m);
    const int64_t pos = lane.rope_pos + pos_off;
    rmsnorm_neox_rope_head<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, pos, apply_rope, smem, s_rot);
}

__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_bf16_batched_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                                 const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                                 __nv_bfloat16* k_out,
                                 const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                 int idx_q_heads, int idx_kv_heads, int q_slots, int total_slots,
                                 int head_dim, int rotary_dim, float eps,
                                 float neg_2_log_theta_over_d,
                                 const int32_t* __restrict__ lane_tree_depths, int tree_stride) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];

    const int b = static_cast<int>(blockIdx.z);
    const int blk = static_cast<int>(blockIdx.x);
    const int m = blk / total_slots;
    const int slot = blk - m * total_slots;
    const int token = b * m_stride + m;
    const int tid = static_cast<int>(threadIdx.x);
    const Qwen4BatchLaneDesc lane = lanes[b];
    const bool valid = (lane.active != 0) && (m < lane.m_valid);

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * idx_kv_heads + kh) * head_dim + tid;
            if (valid) {
                const std::size_t src_off = static_cast<std::size_t>(token) * src_row_stride +
                                            static_cast<std::size_t>(idx_q_heads + kh) * head_dim +
                                            tid;
                k_out[dst_off] = qk_src[src_off];
            } else {
                k_out[dst_off] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                               static_cast<std::size_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * head_dim;
    if (!valid) {
        if (tid < head_dim) dst[tid] = __float2bfloat16_rn(0.0f);
        return;
    }

    const int64_t pos_off =
        lane_tree_depths != nullptr
            ? static_cast<int64_t>(
                  lane_tree_depths[static_cast<std::size_t>(b) *
                                       static_cast<std::size_t>(tree_stride) +
                                   static_cast<std::size_t>(m)])
            : static_cast<int64_t>(m);
    const int64_t pos = lane.pos0 + pos_off;
    rmsnorm_neox_rope_head<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, pos, true, smem, s_rot);
}

template <int k_head_dim>
__device__ __forceinline__ void copy_head_warp(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                               int lane) {
    static_assert(k_head_dim == 128 || k_head_dim == 256);
    constexpr int k_chunks = k_head_dim / 64;
#pragma unroll
    for (int c = 0; c < k_chunks; ++c) {
        *reinterpret_cast<uint32_t*>(dst + c * 64 + 2 * lane) =
            *reinterpret_cast<const uint32_t*>(src + c * 64 + 2 * lane);
    }
}

template <int k_head_dim>
__device__ __forceinline__ void zero_head_warp(__nv_bfloat16* dst, int lane) {
    static_assert(k_head_dim == 128 || k_head_dim == 256);
    constexpr int k_chunks = k_head_dim / 64;
#pragma unroll
    for (int c = 0; c < k_chunks; ++c) {
        *reinterpret_cast<uint32_t*>(dst + c * 64 + 2 * lane) = 0u;
    }
}

template <int k_head_dim, int k_rotary_mode>
__device__ __forceinline__ void rmsnorm_neox_rope_warp(
    const __nv_bfloat16* src, const float* __restrict__ norm_w, __nv_bfloat16* dst, float eps,
    float neg_2_log_theta_over_d, int64_t pos, int lane) {
    static_assert((k_head_dim == 128 &&
                   (k_rotary_mode == 0 || k_rotary_mode == 64 || k_rotary_mode == 128)) ||
                  (k_head_dim == 256 && (k_rotary_mode == 0 || k_rotary_mode == 64)));
    constexpr int k_chunks = k_head_dim / 64;
    float f[2 * k_chunks];
    float ss_loc = 0.0f;
#pragma unroll
    for (int c = 0; c < k_chunks; ++c) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(src + c * 64 + 2 * lane);
        const float f0 = seppia::kernels::bf16_lo_to_f32(raw);
        const float f1 = seppia::kernels::bf16_hi_to_f32(raw);
        f[2 * c + 0] = f0;
        f[2 * c + 1] = f1;
        ss_loc = fmaf(f0, f0, fmaf(f1, f1, ss_loc));
    }
    const float ss = seppia::kernels::warp_reduce_sum(ss_loc);
    const float inv_rms = rsqrtf(ss * (1.0f / static_cast<float>(k_head_dim)) + eps);

    uint32_t out[k_chunks];
#pragma unroll
    for (int c = 0; c < k_chunks; ++c) {
        const float2 w = (norm_w != nullptr)
                             ? *reinterpret_cast<const float2*>(norm_w + c * 64 + 2 * lane)
                             : make_float2(1.0f, 1.0f);
        out[c] = seppia::kernels::pack_bf16x2(f[2 * c + 0] * inv_rms * w.x,
                                              f[2 * c + 1] * inv_rms * w.y);
    }

    if constexpr (k_rotary_mode == 128) {
        float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
        rope_sincos_cody_waite(2 * lane, pos, neg_2_log_theta_over_d, s0, c0);
        rope_sincos_cody_waite(2 * lane + 1, pos, neg_2_log_theta_over_d, s1, c1);
        const float xa0 = seppia::kernels::bf16_lo_to_f32(out[0]);
        const float xa1 = seppia::kernels::bf16_hi_to_f32(out[0]);
        const float xb0 = seppia::kernels::bf16_lo_to_f32(out[1]);
        const float xb1 = seppia::kernels::bf16_hi_to_f32(out[1]);
        out[0] = seppia::kernels::pack_bf16x2(fmaf(xa0, c0, -xb0 * s0), fmaf(xa1, c1, -xb1 * s1));
        out[1] = seppia::kernels::pack_bf16x2(fmaf(xa0, s0, xb0 * c0), fmaf(xa1, s1, xb1 * c1));
    } else if constexpr (k_rotary_mode == 64) {
        const uint32_t my_bits = out[0];
        const uint32_t peer_bits = __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
        const bool is_hi = (lane >= 16);
        const int p0 = 2 * (lane & 15);
        float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
        rope_sincos_cody_waite(p0, pos, neg_2_log_theta_over_d, s0, c0);
        rope_sincos_cody_waite(p0 + 1, pos, neg_2_log_theta_over_d, s1, c1);
        const uint32_t lo_bits = is_hi ? peer_bits : my_bits;
        const uint32_t hi_bits = is_hi ? my_bits : peer_bits;
        const float xa0 = seppia::kernels::bf16_lo_to_f32(lo_bits);
        const float xa1 = seppia::kernels::bf16_hi_to_f32(lo_bits);
        const float xb0 = seppia::kernels::bf16_lo_to_f32(hi_bits);
        const float xb1 = seppia::kernels::bf16_hi_to_f32(hi_bits);
        const float r0 = is_hi ? fmaf(xa0, s0, xb0 * c0) : fmaf(xa0, c0, -xb0 * s0);
        const float r1 = is_hi ? fmaf(xa1, s1, xb1 * c1) : fmaf(xa1, c1, -xb1 * s1);
        out[0] = seppia::kernels::pack_bf16x2(r0, r1);
    } else {
        (void)neg_2_log_theta_over_d;
        (void)pos;
    }

#pragma unroll
    for (int c = 0; c < k_chunks; ++c) {
        *reinterpret_cast<uint32_t*>(dst + c * 64 + 2 * lane) = out[c];
    }
}

template <int k_head_dim, int k_rotary_mode>
__global__ void __launch_bounds__(128)
qsa_qkv_prep_bf16_warp_kernel(const __nv_bfloat16* __restrict__ qg, int qg_row_stride,
                              const __nv_bfloat16* k_src, int k_row_stride,
                              const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
                              const float* __restrict__ q_norm_w,
                              const float* __restrict__ k_norm_w,
                              __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out,
                              __nv_bfloat16* __restrict__ v_out, int q_heads, int kv_heads,
                              int total_slots, int total_head_slots, float eps,
                              float neg_2_log_theta_over_d, int64_t pos0,
                              const int64_t* __restrict__ pos_dev) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int head_slot = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
    if (head_slot >= total_head_slots) return;

    const int token = head_slot / total_slots;
    const int slot = head_slot - token * total_slots;
    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        const __nv_bfloat16* const src = v_src + static_cast<std::size_t>(token) * v_row_stride +
                                         static_cast<std::size_t>(vh) * k_head_dim;
        __nv_bfloat16* const dst =
            v_out + (static_cast<std::size_t>(token) * kv_heads + vh) * k_head_dim;
        copy_head_warp<k_head_dim>(src, dst, lane);
        return;
    }

    const bool is_q = (slot < q_heads);
    const int kh = slot - q_heads;
    const __nv_bfloat16* const src =
        is_q ? (qg + static_cast<std::size_t>(token) * qg_row_stride +
                static_cast<std::size_t>(slot) * (2 * k_head_dim))
             : (k_src + static_cast<std::size_t>(token) * k_row_stride +
                static_cast<std::size_t>(kh) * k_head_dim);
    __nv_bfloat16* const dst =
        is_q ? (q_out + (static_cast<std::size_t>(token) * q_heads + slot) * k_head_dim)
             : (k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * k_head_dim);
    const float* const norm_w = is_q ? q_norm_w : k_norm_w;
    int64_t pos = 0;
    if constexpr (k_rotary_mode != 0) {
        pos = pos_dev != nullptr ? (pos_dev[0] + token) : (pos0 + token);
    } else {
        (void)pos0;
        (void)pos_dev;
    }
    rmsnorm_neox_rope_warp<k_head_dim, k_rotary_mode>(src, norm_w, dst, eps,
                                                      neg_2_log_theta_over_d, pos, lane);
}

template <int k_head_dim, int k_rotary_mode>
__global__ void __launch_bounds__(128)
qsa_qkv_prep_bf16_batched_warp_kernel(const __nv_bfloat16* __restrict__ qg, int qg_row_stride,
                                      const __nv_bfloat16* k_src, int k_row_stride,
                                      const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
                                      const float* __restrict__ q_norm_w,
                                      const float* __restrict__ k_norm_w,
                                      __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out,
                                      __nv_bfloat16* __restrict__ v_out,
                                      const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                      int q_heads, int kv_heads, int total_slots,
                                      int total_head_slots, float eps,
                                      float neg_2_log_theta_over_d) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int head_slot = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
    if (head_slot >= total_head_slots) return;

    const int b = static_cast<int>(blockIdx.z);
    const int m = head_slot / total_slots;
    const int slot = head_slot - m * total_slots;
    const int token = b * m_stride + m;
    const Qwen4BatchLaneDesc desc = lanes[b];
    const bool valid = (desc.active != 0) && (m < desc.m_valid);

    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        __nv_bfloat16* const dst =
            v_out + (static_cast<std::size_t>(token) * kv_heads + vh) * k_head_dim;
        if (!valid) {
            zero_head_warp<k_head_dim>(dst, lane);
            return;
        }
        const __nv_bfloat16* const src = v_src + static_cast<std::size_t>(token) * v_row_stride +
                                         static_cast<std::size_t>(vh) * k_head_dim;
        copy_head_warp<k_head_dim>(src, dst, lane);
        return;
    }

    const bool is_q = (slot < q_heads);
    const int kh = slot - q_heads;
    __nv_bfloat16* const dst =
        is_q ? (q_out + (static_cast<std::size_t>(token) * q_heads + slot) * k_head_dim)
             : (k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * k_head_dim);
    if (!valid) {
        zero_head_warp<k_head_dim>(dst, lane);
        return;
    }

    const __nv_bfloat16* const src =
        is_q ? (qg + static_cast<std::size_t>(token) * qg_row_stride +
                static_cast<std::size_t>(slot) * (2 * k_head_dim))
             : (k_src + static_cast<std::size_t>(token) * k_row_stride +
                static_cast<std::size_t>(kh) * k_head_dim);
    const float* const norm_w = is_q ? q_norm_w : k_norm_w;
    const int64_t pos = (k_rotary_mode != 0) ? (desc.rope_pos + m) : 0;
    rmsnorm_neox_rope_warp<k_head_dim, k_rotary_mode>(src, norm_w, dst, eps,
                                                      neg_2_log_theta_over_d, pos, lane);
}

template <int k_rotary_mode>
__global__ void __launch_bounds__(128)
qsa_idx_prep_bf16_hd128_warp_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                                    const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                                    __nv_bfloat16* __restrict__ k_out, int idx_q_heads,
                                    int idx_kv_heads, int q_slots, int total_slots,
                                    int total_head_slots, float eps, float neg_2_log_theta_over_d,
                                    int64_t pos0, const int64_t* __restrict__ pos_dev) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int head_slot = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
    if (head_slot >= total_head_slots) return;

    const int token = head_slot / total_slots;
    const int slot = head_slot - token * total_slots;
    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        const __nv_bfloat16* const src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                                         static_cast<std::size_t>(idx_q_heads + kh) * 128u;
        __nv_bfloat16* const dst =
            k_out + (static_cast<std::size_t>(token) * idx_kv_heads + kh) * 128u;
        copy_head_warp<128>(src, dst, lane);
        return;
    }

    const __nv_bfloat16* const src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                                     static_cast<std::size_t>(slot) * 128u;
    __nv_bfloat16* const dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * 128u;
    int64_t pos = 0;
    if constexpr (k_rotary_mode != 0) {
        pos = pos_dev != nullptr ? (pos_dev[0] + token) : (pos0 + token);
    } else {
        (void)pos0;
        (void)pos_dev;
    }
    rmsnorm_neox_rope_warp<128, k_rotary_mode>(src, q_norm_w, dst, eps, neg_2_log_theta_over_d, pos,
                                               lane);
}

template <int k_rotary_mode>
__global__ void __launch_bounds__(128)
qsa_idx_prep_bf16_hd128_batched_warp_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                                            const float* __restrict__ q_norm_w,
                                            __nv_bfloat16* q_out,
                                            __nv_bfloat16* __restrict__ k_out,
                                            const Qwen4BatchLaneDesc* __restrict__ lanes,
                                            int m_stride, int idx_q_heads, int idx_kv_heads,
                                            int q_slots, int total_slots, int total_head_slots,
                                            float eps, float neg_2_log_theta_over_d) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int head_slot = static_cast<int>(blockIdx.x) * 4 + (tid >> 5);
    if (head_slot >= total_head_slots) return;

    const int b = static_cast<int>(blockIdx.z);
    const int m = head_slot / total_slots;
    const int slot = head_slot - m * total_slots;
    const int token = b * m_stride + m;
    const Qwen4BatchLaneDesc desc = lanes[b];
    const bool valid = (desc.active != 0) && (m < desc.m_valid);

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        __nv_bfloat16* const dst =
            k_out + (static_cast<std::size_t>(token) * idx_kv_heads + kh) * 128u;
        if (!valid) {
            zero_head_warp<128>(dst, lane);
            return;
        }
        const __nv_bfloat16* const src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                                         static_cast<std::size_t>(idx_q_heads + kh) * 128u;
        copy_head_warp<128>(src, dst, lane);
        return;
    }

    __nv_bfloat16* const dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * 128u;
    if (!valid) {
        zero_head_warp<128>(dst, lane);
        return;
    }
    const __nv_bfloat16* const src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                                     static_cast<std::size_t>(slot) * 128u;
    const int64_t pos = (k_rotary_mode != 0) ? (desc.pos0 + m) : 0;
    rmsnorm_neox_rope_warp<128, k_rotary_mode>(src, q_norm_w, dst, eps, neg_2_log_theta_over_d, pos,
                                               lane);
}

inline bool qsa_qkv_warp_supported(const __nv_bfloat16* qg, int qg_row_stride,
                                   const __nv_bfloat16* k_src, int k_row_stride,
                                   const __nv_bfloat16* v_src, int v_row_stride,
                                   const float* q_norm_w, const float* k_norm_w,
                                   const __nv_bfloat16* q_out, const __nv_bfloat16* k_out,
                                   const __nv_bfloat16* v_out, bool copy_v, int head_dim,
                                   int rot_mode) noexcept {
    const bool shape_ok =
        (head_dim == 128 && (rot_mode == 0 || rot_mode == 64 || rot_mode == 128)) ||
        (head_dim == 256 && (rot_mode == 0 || rot_mode == 64));
    return shape_ok && is_aligned_8(qg) && (qg_row_stride & 3) == 0 && is_aligned_8(k_src) &&
           (k_row_stride & 3) == 0 && is_aligned_8(q_out) && is_aligned_8(k_out) &&
           (q_norm_w == nullptr || is_aligned_8(q_norm_w)) &&
           (k_norm_w == nullptr || is_aligned_8(k_norm_w)) &&
           (!copy_v || (is_aligned_8(v_src) && (v_row_stride & 3) == 0 && is_aligned_8(v_out)));
}

inline bool qsa_idx_warp_supported(const __nv_bfloat16* qk_src, int src_row_stride,
                                   const float* q_norm_w, const __nv_bfloat16* q_out,
                                   const __nv_bfloat16* k_out, bool prepare_q, bool copy_k,
                                   int head_dim, int rot_mode) noexcept {
    return head_dim == 128 && (rot_mode == 0 || rot_mode == 64 || rot_mode == 128) &&
           is_aligned_8(qk_src) && (src_row_stride & 3) == 0 &&
           (q_norm_w == nullptr || is_aligned_8(q_norm_w)) &&
           (!prepare_q || is_aligned_8(q_out)) && (!copy_k || is_aligned_8(k_out));
}

bool try_launch_qsa_qkv_prep_warp(const __nv_bfloat16* qg, int qg_row_stride,
                                  const __nv_bfloat16* k_src, int k_row_stride,
                                  const __nv_bfloat16* v_src, int v_row_stride,
                                  const float* q_norm_w, const float* k_norm_w,
                                  __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                                  bool copy_v, int tokens, int q_heads, int kv_heads,
                                  int total_slots, int head_dim, int rot_mode, float eps,
                                  float neg_2_log_theta_over_d, int64_t pos0,
                                  const int64_t* pos_dev, cudaStream_t stream) {
    if (!qsa_qkv_warp_supported(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride,
                                q_norm_w, k_norm_w, q_out, k_out, v_out, copy_v, head_dim,
                                rot_mode)) {
        return false;
    }
    const int total_head_slots = tokens * total_slots;
    const unsigned warp_grid = static_cast<unsigned>(math::ceil_div(total_head_slots, 4));
    if (head_dim == 128) {
        if (rot_mode == 128) {
            qsa_qkv_prep_bf16_warp_kernel<128, 128><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
                neg_2_log_theta_over_d, pos0, pos_dev);
        } else if (rot_mode == 64) {
            qsa_qkv_prep_bf16_warp_kernel<128, 64><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
                neg_2_log_theta_over_d, pos0, pos_dev);
        } else {
            qsa_qkv_prep_bf16_warp_kernel<128, 0><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
                neg_2_log_theta_over_d, pos0, pos_dev);
        }
    } else if (rot_mode == 64) {
        qsa_qkv_prep_bf16_warp_kernel<256, 64><<<warp_grid, 128, 0, stream>>>(
            qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
            k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
            neg_2_log_theta_over_d, pos0, pos_dev);
    } else {
        qsa_qkv_prep_bf16_warp_kernel<256, 0><<<warp_grid, 128, 0, stream>>>(
            qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
            k_out, v_out, q_heads, kv_heads, total_slots, total_head_slots, eps,
            neg_2_log_theta_over_d, pos0, pos_dev);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_launch_qsa_qkv_prep_batched_warp(const __nv_bfloat16* qg, int qg_row_stride,
                                          const __nv_bfloat16* k_src, int k_row_stride,
                                          const __nv_bfloat16* v_src, int v_row_stride,
                                          const float* q_norm_w, const float* k_norm_w,
                                          __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                                          __nv_bfloat16* v_out, bool copy_v,
                                          const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                          int m_stride, int q_heads, int kv_heads, int total_slots,
                                          int head_dim, int rot_mode, float eps,
                                          float neg_2_log_theta_over_d, cudaStream_t stream) {
    if (!qsa_qkv_warp_supported(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride,
                                q_norm_w, k_norm_w, q_out, k_out, v_out, copy_v, head_dim,
                                rot_mode)) {
        return false;
    }
    const int total_head_slots = m_stride * total_slots;
    const dim3 warp_grid(static_cast<unsigned>(math::ceil_div(total_head_slots, 4)), 1u,
                         static_cast<unsigned>(b_bucket));
    if (head_dim == 128) {
        if (rot_mode == 128) {
            qsa_qkv_prep_bf16_batched_warp_kernel<128, 128><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots,
                total_head_slots, eps, neg_2_log_theta_over_d);
        } else if (rot_mode == 64) {
            qsa_qkv_prep_bf16_batched_warp_kernel<128, 64><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots,
                total_head_slots, eps, neg_2_log_theta_over_d);
        } else {
            qsa_qkv_prep_bf16_batched_warp_kernel<128, 0><<<warp_grid, 128, 0, stream>>>(
                qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w,
                q_out, k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots,
                total_head_slots, eps, neg_2_log_theta_over_d);
        }
    } else if (rot_mode == 64) {
        qsa_qkv_prep_bf16_batched_warp_kernel<256, 64><<<warp_grid, 128, 0, stream>>>(
            qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
            k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots, total_head_slots,
            eps, neg_2_log_theta_over_d);
    } else {
        qsa_qkv_prep_bf16_batched_warp_kernel<256, 0><<<warp_grid, 128, 0, stream>>>(
            qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
            k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots, total_head_slots,
            eps, neg_2_log_theta_over_d);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_launch_qsa_idx_prep_warp(const __nv_bfloat16* qk_src, int src_row_stride,
                                  const float* q_norm_w, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                                  bool prepare_q, bool copy_k, int tokens, int idx_q_heads,
                                  int idx_kv_heads, int q_slots, int total_slots, int head_dim,
                                  int rot_mode, float eps, float neg_2_log_theta_over_d,
                                  int64_t pos0, const int64_t* pos_dev, cudaStream_t stream) {
    if (!qsa_idx_warp_supported(qk_src, src_row_stride, q_norm_w, q_out, k_out, prepare_q, copy_k,
                                head_dim, rot_mode)) {
        return false;
    }
    const int total_head_slots = tokens * total_slots;
    const unsigned warp_grid = static_cast<unsigned>(math::ceil_div(total_head_slots, 4));
    if (rot_mode == 128) {
        qsa_idx_prep_bf16_hd128_warp_kernel<128><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots,
            total_slots, total_head_slots, eps, neg_2_log_theta_over_d, pos0, pos_dev);
    } else if (rot_mode == 64) {
        qsa_idx_prep_bf16_hd128_warp_kernel<64><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots,
            total_slots, total_head_slots, eps, neg_2_log_theta_over_d, pos0, pos_dev);
    } else {
        qsa_idx_prep_bf16_hd128_warp_kernel<0><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots,
            total_slots, total_head_slots, eps, neg_2_log_theta_over_d, pos0, pos_dev);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_launch_qsa_idx_prep_batched_warp(const __nv_bfloat16* qk_src, int src_row_stride,
                                          const float* q_norm_w, __nv_bfloat16* q_out,
                                          __nv_bfloat16* k_out, bool prepare_q, bool copy_k,
                                          const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                          int m_stride, int idx_q_heads, int idx_kv_heads,
                                          int q_slots, int total_slots, int head_dim, int rot_mode,
                                          float eps, float neg_2_log_theta_over_d,
                                          cudaStream_t stream) {
    if (!qsa_idx_warp_supported(qk_src, src_row_stride, q_norm_w, q_out, k_out, prepare_q, copy_k,
                                head_dim, rot_mode)) {
        return false;
    }
    const int total_head_slots = m_stride * total_slots;
    const dim3 warp_grid(static_cast<unsigned>(math::ceil_div(total_head_slots, 4)), 1u,
                         static_cast<unsigned>(b_bucket));
    if (rot_mode == 128) {
        qsa_idx_prep_bf16_hd128_batched_warp_kernel<128><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, lanes_dev, m_stride, idx_q_heads,
            idx_kv_heads, q_slots, total_slots, total_head_slots, eps, neg_2_log_theta_over_d);
    } else if (rot_mode == 64) {
        qsa_idx_prep_bf16_hd128_batched_warp_kernel<64><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, lanes_dev, m_stride, idx_q_heads,
            idx_kv_heads, q_slots, total_slots, total_head_slots, eps, neg_2_log_theta_over_d);
    } else {
        qsa_idx_prep_bf16_hd128_batched_warp_kernel<0><<<warp_grid, 128, 0, stream>>>(
            qk_src, src_row_stride, q_norm_w, q_out, k_out, lanes_dev, m_stride, idx_q_heads,
            idx_kv_heads, q_slots, total_slots, total_head_slots, eps, neg_2_log_theta_over_d);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

constexpr int k_gdn_prefill_tile_t = 32;
constexpr int k_gdn_decode_max_tokens = 16;

template <int k_conv>
__device__ __forceinline__ void load_conv_w(const float* __restrict__ weight, int c,
                                            float (&w)[k_conv]) {
    if constexpr (k_conv == 4) {
        const float4 v = *reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else {
        const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) w[j] = weight[base + j];
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_decode_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                 const float* __restrict__ weight, const float* state_in,
                                 float* state_out, __nv_bfloat16* __restrict__ out,
                                 float* __restrict__ state_snapshots, int tokens, int channels,
                                 int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_conv_w<k_conv>(weight, c, w);

    float hist[k_conv - 1];
    float commit_hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const float v = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
        hist[j] = v;
        commit_hist[j] = v;
    }

    for (int t = 0; t < tokens; ++t) {
        const float xt = __bfloat162float(x[static_cast<std::size_t>(t) * x_row_stride + c]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[static_cast<std::size_t>(t) * channels + c] = __float2bfloat16_rn(silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
        hist[k_conv - 2] = xt;

        if (state_snapshots) {
            const std::size_t snap_base =
                static_cast<std::size_t>(t) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                state_snapshots[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
        if (t + 1 == eff_commit) {
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) commit_hist[j] = hist[j];
        }
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state_out[static_cast<std::size_t>(j) * channels + c] = commit_hist[j];
        }
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads, 4)
gdn_conv1d_prefill_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                  const float* __restrict__ weight,
                                  const float* __restrict__ state_in,
                                  __nv_bfloat16* __restrict__ out, int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_gdn_prefill_tile_t;
    const int t_end = t_base + k_gdn_prefill_tile_t < tokens ? t_base + k_gdn_prefill_tile_t : tokens;

    float w[k_conv];
    load_conv_w<k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const float xt = __bfloat162float(x[static_cast<std::size_t>(t) * x_row_stride + c]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        out[static_cast<std::size_t>(t) * channels + c] = __float2bfloat16_rn(silu_f32(acc));

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_epilogue_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                   const float* state_in, float* state_out, int channels,
                                   int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = eff_commit - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            next_s[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            next_s[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

template <int k_conv>
void launch_gdn_conv1d_strided_k(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                 const float* state_in, float* state_out, __nv_bfloat16* out,
                                 int tokens, int channels, cudaStream_t stream,
                                 float* state_snapshots, int eff_commit) {
    const int grid_c = math::ceil_div(channels, k_threads);
    if (tokens <= k_gdn_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {
        gdn_conv1d_decode_strided_kernel<k_conv><<<grid_c, k_threads, 0, stream>>>(
            x, x_row_stride, weight, state_in, state_out, out, state_snapshots, tokens, channels,
            eff_commit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_gdn_prefill_tile_t)));
    gdn_conv1d_prefill_strided_kernel<k_conv>
        <<<grid, k_threads, 0, stream>>>(x, x_row_stride, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());

    if (state_out) {
        gdn_conv1d_epilogue_strided_kernel<k_conv>
            <<<grid_c, k_threads, 0, stream>>>(x, x_row_stride, state_in, state_out, channels,
                                               eff_commit);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_decode_strided_batched_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                         const float* __restrict__ weight,
                                         float* const* __restrict__ slot_states,
                                         float* const* __restrict__ slot_snaps,
                                         __nv_bfloat16* __restrict__ out,
                                         const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                         int channels, bool record_snapshots,
                                         std::size_t state_offset_elems,
                                         std::size_t snap_offset_elems) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int b = static_cast<int>(blockIdx.z);
    const std::size_t C = static_cast<std::size_t>(channels);
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) {
        if (out != nullptr) {
            for (int t = 0; t < m_stride; ++t) {
                out[(lane_row0 + static_cast<std::size_t>(t)) * C + c] =
                    __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const int eff_valid =
        lane.m_valid <= 0 ? 0 : (lane.m_valid < m_stride ? lane.m_valid : m_stride);
    float* const state = slot_states[lane.phys_slot] + state_offset_elems;
    float* const snap_base =
        (record_snapshots && slot_snaps != nullptr && slot_snaps[lane.phys_slot] != nullptr)
            ? (slot_snaps[lane.phys_slot] + snap_offset_elems)
            : nullptr;

    float w[k_conv];
    load_conv_w<k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        hist[j] = state[static_cast<std::size_t>(j) * C + c];
    }

    for (int t = 0; t < eff_valid; ++t) {
        const std::size_t row = lane_row0 + static_cast<std::size_t>(t);
        const float xt = __bfloat162float(x[row * static_cast<std::size_t>(x_row_stride) + c]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out != nullptr) {
            out[row * C + c] = __float2bfloat16_rn(silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
        hist[k_conv - 2] = xt;

        if (snap_base != nullptr) {
            const std::size_t s_off = static_cast<std::size_t>(t) * (k_conv - 1) * C + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                snap_base[s_off + static_cast<std::size_t>(j) * C] = hist[j];
            }
        }
    }

    if (eff_valid > 0) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state[static_cast<std::size_t>(j) * C + c] = hist[j];
        }
    }

    if (out != nullptr) {
        for (int t = eff_valid; t < m_stride; ++t) {
            out[(lane_row0 + static_cast<std::size_t>(t)) * C + c] = __float2bfloat16_rn(0.0f);
        }
    }
}

template <int k_conv>
void launch_gdn_conv1d_strided_batched_k(const __nv_bfloat16* x, int x_row_stride,
                                         const float* weight, float* const* slot_states_dev,
                                         float* const* slot_snaps_dev, __nv_bfloat16* out,
                                         const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                         int m_stride, int channels, bool record_snapshots,
                                         cudaStream_t stream, std::size_t state_offset_elems,
                                         std::size_t snap_offset_elems) {
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)), 1u,
                    static_cast<unsigned>(b_bucket));
    gdn_conv1d_decode_strided_batched_kernel<k_conv><<<grid, k_threads, 0, stream>>>(
        x, x_row_stride, weight, slot_states_dev, slot_snaps_dev, out, lanes_dev, m_stride,
        channels, record_snapshots, state_offset_elems, snap_offset_elems);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
gdn_compute_gates_strided_kernel(const __nv_bfloat16* __restrict__ ba, int ba_row_stride,
                                 const float* __restrict__ a_log,
                                 const float* __restrict__ dt_bias, int total, int v_heads,
                                 bool a_is_neg_exp, float* __restrict__ g_out,
                                 float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int t = idx / v_heads;
    const int h = idx - t * v_heads;
    const std::size_t row = static_cast<std::size_t>(t) * ba_row_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(ba[row + v_heads + h]) + dt_bias[h];
    g_out[idx] = neg_a * softplus_f32(a_val);
    beta_out[idx] = sigmoid_f32(__bfloat162float(ba[row + h]));
}

constexpr int k_gdn_norm_warps = 8;

template <bool EmitQ8>
__global__ void __launch_bounds__(k_threads)
gdn_rms_norm_gated_sigmoid_128_strided_kernel(const __nv_bfloat16* x,
                                              const __nv_bfloat16* __restrict__ z, int z_row_stride,
                                              const float* __restrict__ weight, int rows,
                                              int v_heads, float eps, __nv_bfloat16* out,
                                              int32_t* __restrict__ q8_qs,
                                              float2* __restrict__ q8_ds) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_gdn_norm_warps + wid;
    if (row >= rows) return;

    const int t = row / v_heads;
    const int h = row - t * v_heads;
    const std::size_t x_off = static_cast<std::size_t>(row) * 128 + static_cast<std::size_t>(lane) * 4;
    const std::size_t z_off = static_cast<std::size_t>(t) * z_row_stride +
                              static_cast<std::size_t>(h) * 128 + static_cast<std::size_t>(lane) * 4;

    const float4 xv = load_bf16x4_f32(x + x_off);
    const float ss = seppia::kernels::warp_reduce_sum(dot4_f32(xv, xv));
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 zv = load_bf16x4_f32(z + z_off);
    const float4 wv = *reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(lane) * 4);

    const float4 yv = make_float4(xv.x * inv * wv.x * sigmoid_f32(zv.x),
                                  xv.y * inv * wv.y * sigmoid_f32(zv.y),
                                  xv.z * inv * wv.z * sigmoid_f32(zv.z),
                                  xv.w * inv * wv.w * sigmoid_f32(zv.w));
    if constexpr (!EmitQ8) {
        (void)q8_qs;
        (void)q8_ds;
        store_bf16x4_f32(out + x_off, yv);
    } else {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv.x, yv.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv.z, yv.w);
        auto* dst2 = reinterpret_cast<__nv_bfloat162*>(out + x_off);
        dst2[0] = p0;
        dst2[1] = p1;
        const float f0 = __low2float(p0), f1 = __high2float(p0);
        const float f2 = __low2float(p1), f3 = __high2float(p1);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
        const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
        const int32_t packed = pack_q8x4(q0, q1, q2, q3);
        const std::size_t blk =
            static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(lane >> 3);
        const int sub8 = lane & 7;
        q8_qs[blk * 8 + sub8] = packed;
        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        if (sub8 == 0) q8_ds[blk] = make_float2(d, d * static_cast<float>(qsum));
    }
}

__global__ void __launch_bounds__(k_threads)
gdn_rms_norm_gated_sigmoid_generic_strided_kernel(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* __restrict__ z,
                                                  int z_row_stride,
                                                  const float* __restrict__ weight, int rows,
                                                  int v_heads, int head_dim, float eps,
                                                  __nv_bfloat16* out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_gdn_norm_warps + wid;
    if (row >= rows) return;

    const int t = row / v_heads;
    const int h = row - t * v_heads;
    const std::size_t x_base = static_cast<std::size_t>(row) * head_dim;
    const std::size_t z_base =
        static_cast<std::size_t>(t) * z_row_stride + static_cast<std::size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(x[x_base + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(seppia::kernels::warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(x[x_base + d]) * inv * weight[d] *
                        sigmoid_f32(__bfloat162float(z[z_base + d]));
        out[x_base + d] = __float2bfloat16_rn(v);
    }
}

template <class SrcT>
__global__ void __launch_bounds__(k_threads)
scale_unpad_vec4_kernel(const SrcT* __restrict__ src, int src_ld, __nv_bfloat16* __restrict__ dst,
                        int dst_ld, const float* __restrict__ row_scales,
                        const float* __restrict__ col_scales, int rows, int cols4) {
    const int r = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (r >= rows || c4 >= cols4) return;
    const int c = c4 << 2;
    const float rs = row_scales[r];
    const float4 cs = *reinterpret_cast<const float4*>(col_scales + c);
    float4 v{};
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        v = load_bf16x4_f32(src + static_cast<std::size_t>(r) * src_ld + c);
    } else {
        const int4 iv =
            *reinterpret_cast<const int4*>(src + static_cast<std::size_t>(r) * src_ld + c);
        v = make_float4(static_cast<float>(iv.x), static_cast<float>(iv.y),
                        static_cast<float>(iv.z), static_cast<float>(iv.w));
    }
    store_bf16x4_f32(dst + static_cast<std::size_t>(r) * dst_ld + c,
                     make_float4(v.x * rs * cs.x, v.y * rs * cs.y, v.z * rs * cs.z,
                                 v.w * rs * cs.w));
}

template <class SrcT>
__global__ void __launch_bounds__(k_threads)
scale_unpad_kernel(const SrcT* __restrict__ src, int src_ld, __nv_bfloat16* __restrict__ dst,
                   int dst_ld, const float* __restrict__ row_scales,
                   const float* __restrict__ col_scales, int rows, int cols) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (r >= rows || c >= cols) return;
    const SrcT raw = src[static_cast<std::size_t>(r) * src_ld + c];
    const float v =
        std::is_same_v<SrcT, __nv_bfloat16> ? __bfloat162float(raw) : static_cast<float>(raw);
    dst[static_cast<std::size_t>(r) * dst_ld + c] =
        __float2bfloat16_rn(v * row_scales[r] * col_scales[c]);
}

template <class SrcT>
void launch_scale_unpad(const SrcT* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                        const float* row_scales, const float* col_scales, int rows, int cols,
                        const char* err, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && row_scales != nullptr &&
                     col_scales != nullptr && src_ld >= cols && dst_ld >= cols,
                 err);
    constexpr std::uintptr_t k_src_mask = std::is_same_v<SrcT, int32_t> ? 15u : 7u;
    if ((cols & 3) == 0 && (src_ld & 3) == 0 && (dst_ld & 3) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(src) & k_src_mask) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u) && is_aligned_16(col_scales)) {
        const int cols4 = cols >> 2;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(cols4, k_threads)),
                        static_cast<unsigned>(rows));
        scale_unpad_vec4_kernel<SrcT><<<grid, k_threads, 0, stream>>>(
            src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols4);
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(cols, k_threads)),
                        static_cast<unsigned>(rows));
        scale_unpad_kernel<SrcT><<<grid, k_threads, 0, stream>>>(src, src_ld, dst, dst_ld,
                                                                 row_scales, col_scales, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

constexpr uint32_t k_pen_count_mask = 0x7fffffffu;

__device__ __forceinline__ float apply_token_penalty(float logit, uint32_t st, PenaltyParams p) {
    if (st == 0u) return logit;
    if (p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f) {
        logit = (logit > 0.0f) ? (logit / p.repeat_penalty) : (logit * p.repeat_penalty);
    }
    const uint32_t count = st & k_pen_count_mask;
    if (count > 0u) {
        logit -= static_cast<float>(count) * p.frequency_penalty + p.presence_penalty;
    }
    return logit;
}

template <bool HasStepTokens>
__global__ void __launch_bounds__(k_threads)
apply_penalties_batched_vec4_kernel(float* __restrict__ logits,
                                    const uint32_t* __restrict__ penalty_state,
                                    const PenaltyParams* __restrict__ params,
                                    const Qwen4BatchLaneDesc* __restrict__ lanes,
                                    const int32_t* __restrict__ step_tokens, int m_stride,
                                    int vocab_size, int vocab4, int step_token_start) {
    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0 || lane.m_valid <= 0) return;

    const PenaltyParams p = params[b];
    const bool has_rep = (p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f);
    const bool has_freq = (p.frequency_penalty != 0.0f);
    const bool has_pres = (p.presence_penalty != 0.0f);
    if (!has_rep && !has_freq && !has_pres) return;

    const int valid_m = lane.m_valid < m_stride ? lane.m_valid : m_stride;
    __shared__ int32_t s_step_tok[64];
    const int step_n = valid_m < 64 ? valid_m : 64;
    if constexpr (HasStepTokens) {
        if (static_cast<int>(threadIdx.x) < step_n) {
            s_step_tok[threadIdx.x] =
                step_tokens[static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride) +
                            threadIdx.x];
        }
        __syncthreads();
    } else {
        (void)s_step_tok;
        (void)step_n;
        (void)step_tokens;
        (void)step_token_start;
    }

    const int idx4 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx4 >= vocab4) return;

    const uint32_t* const slot_pen =
        penalty_state +
        static_cast<std::size_t>(lane.phys_slot) * static_cast<std::size_t>(vocab_size);
    const uint4 base4 = reinterpret_cast<const uint4*>(slot_pen)[idx4];
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);

    if constexpr (!HasStepTokens) {
        if ((base4.x | base4.y | base4.z | base4.w) == 0u) return;
        for (int m = 0; m < valid_m; ++m) {
            auto* const row4 = reinterpret_cast<float4*>(
                logits +
                (lane_row0 + static_cast<std::size_t>(m)) * static_cast<std::size_t>(vocab_size));
            float4 lv = row4[idx4];
            lv.x = apply_token_penalty(lv.x, base4.x, p);
            lv.y = apply_token_penalty(lv.y, base4.y, p);
            lv.z = apply_token_penalty(lv.z, base4.z, p);
            lv.w = apply_token_penalty(lv.w, base4.w, p);
            row4[idx4] = lv;
        }
    } else {
        const int v0 = idx4 << 2;
        const int eff_start = step_token_start > 0 ? step_token_start : 0;
        uint32_t hit = (base4.x | base4.y | base4.z | base4.w);
        if (hit == 0u) {
            for (int j = eff_start; j < step_n; ++j) {
                const uint32_t d = static_cast<uint32_t>(s_step_tok[j] - v0);
                if (d < 4u) {
                    hit = 1u;
                    break;
                }
            }
            if (hit == 0u) return;
        }

        uint32_t c0 = base4.x;
        uint32_t c1 = base4.y;
        uint32_t c2 = base4.z;
        uint32_t c3 = base4.w;
        for (int m = 0; m < valid_m; ++m) {
            if (m == 0) {
                for (int j = eff_start; j <= 0 && j < step_n; ++j) {
                    const int32_t st = s_step_tok[j];
                    if (st == v0) ++c0;
                    else if (st == v0 + 1) ++c1;
                    else if (st == v0 + 2) ++c2;
                    else if (st == v0 + 3) ++c3;
                }
            } else if (m >= eff_start && m < step_n) {
                const int32_t st = s_step_tok[m];
                if (st == v0) ++c0;
                else if (st == v0 + 1) ++c1;
                else if (st == v0 + 2) ++c2;
                else if (st == v0 + 3) ++c3;
            }
            if ((c0 | c1 | c2 | c3) != 0u) {
                auto* const row4 = reinterpret_cast<float4*>(
                    logits + (lane_row0 + static_cast<std::size_t>(m)) *
                                 static_cast<std::size_t>(vocab_size));
                float4 lv = row4[idx4];
                lv.x = apply_token_penalty(lv.x, c0, p);
                lv.y = apply_token_penalty(lv.y, c1, p);
                lv.z = apply_token_penalty(lv.z, c2, p);
                lv.w = apply_token_penalty(lv.w, c3, p);
                row4[idx4] = lv;
            }
        }
    }
}

template <bool HasStepTokens>
__global__ void __launch_bounds__(k_threads)
apply_penalties_batched_scalar_kernel(float* __restrict__ logits,
                                      const uint32_t* __restrict__ penalty_state,
                                      const PenaltyParams* __restrict__ params,
                                      const Qwen4BatchLaneDesc* __restrict__ lanes,
                                      const int32_t* __restrict__ step_tokens, int m_stride,
                                      int vocab_size, int step_token_start) {
    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0 || lane.m_valid <= 0) return;

    const PenaltyParams p = params[b];
    const bool has_rep = (p.repeat_penalty > 0.0f && p.repeat_penalty != 1.0f);
    const bool has_freq = (p.frequency_penalty != 0.0f);
    const bool has_pres = (p.presence_penalty != 0.0f);
    if (!has_rep && !has_freq && !has_pres) return;

    const int valid_m = lane.m_valid < m_stride ? lane.m_valid : m_stride;
    __shared__ int32_t s_step_tok[64];
    const int step_n = valid_m < 64 ? valid_m : 64;
    if constexpr (HasStepTokens) {
        if (static_cast<int>(threadIdx.x) < step_n) {
            s_step_tok[threadIdx.x] =
                step_tokens[static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride) +
                            threadIdx.x];
        }
        __syncthreads();
    } else {
        (void)s_step_tok;
        (void)step_n;
        (void)step_tokens;
        (void)step_token_start;
    }

    const int v = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (v >= vocab_size) return;

    const uint32_t base_c =
        penalty_state[static_cast<std::size_t>(lane.phys_slot) *
                          static_cast<std::size_t>(vocab_size) +
                      v];
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);

    if constexpr (!HasStepTokens) {
        if (base_c == 0u) return;
        for (int m = 0; m < valid_m; ++m) {
            const std::size_t off =
                (lane_row0 + static_cast<std::size_t>(m)) * static_cast<std::size_t>(vocab_size) +
                v;
            logits[off] = apply_token_penalty(logits[off], base_c, p);
        }
    } else {
        const int eff_start = step_token_start > 0 ? step_token_start : 0;
        uint32_t c = base_c;
        for (int m = 0; m < valid_m; ++m) {
            if (m == 0) {
                for (int j = eff_start; j <= 0 && j < step_n; ++j) {
                    if (s_step_tok[j] == v) ++c;
                }
            } else if (m >= eff_start && m < step_n) {
                if (s_step_tok[m] == v) ++c;
            }
            if (c != 0u) {
                const std::size_t off = (lane_row0 + static_cast<std::size_t>(m)) *
                                            static_cast<std::size_t>(vocab_size) +
                                        v;
                logits[off] = apply_token_penalty(logits[off], c, p);
            }
        }
    }
}

__global__ void __launch_bounds__(k_threads)
record_penalty_tokens_batched_kernel(uint32_t* __restrict__ penalty_state,
                                     const int32_t* __restrict__ tokens,
                                     const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                                     int vocab_size, bool clamp_to_accepted) {
    const int b = static_cast<int>(blockIdx.x);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    int limit = lane.m_valid;
    if (clamp_to_accepted) {
        if (lane.accepted_idx < 0) return;
        const int acc_n = lane.accepted_idx + 1;
        if (acc_n < limit) limit = acc_n;
    }
    if (limit > m_stride) limit = m_stride;
    if (limit <= 0) return;

    uint32_t* const slot_pen =
        penalty_state +
        static_cast<std::size_t>(lane.phys_slot) * static_cast<std::size_t>(vocab_size);
    const std::size_t tok_base =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    for (int m = static_cast<int>(threadIdx.x); m < limit; m += k_threads) {
        const int32_t tok = tokens[tok_base + m];
        if (tok >= 0 && tok < vocab_size) {
            atomicAdd(slot_pen + tok, 1u);
        }
    }
}

}

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((hidden & 7) == 0 && is_aligned_16(embed) && is_aligned_16(hc_state)) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        broadcast_hc_init_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(embed), reinterpret_cast<Bf16x8*>(hc_state), tokens,
            n_vec, hc_count);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        broadcast_hc_init_kernel<<<grid, k_threads, 0, stream>>>(embed, hc_state, tokens, hidden,
                                                                 hc_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    if (group_dim > 0 && group_dim <= 8 * k_threads && (group_dim & 7) == 0 &&
        is_aligned_16(x) && is_aligned_16(w) && is_aligned_16(out)) {
        grouped_rms_norm_bf16_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<Bf16x8*>(out), groups, group_dim, eps);
    } else {
        grouped_rms_norm_bf16_kernel<<<grid, k_threads, 0, stream>>>(x, w, out, groups, group_dim,
                                                                     eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && (lo_dim == k_threads);
    hc_silu_div_and_inject_kernel<<<static_cast<unsigned>(tokens), k_threads, 0, stream>>>(
        src, raw_inject, lo_out, inject_out, lo_dim, hc_count, merged_inject,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    return emit_q8;
}

bool hc_down_inject_silu_int8(const weights::Dense& w, const __nv_bfloat16* xn,
                              __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                              int hc_count, bool merged_inject, bool evict_first,
                              float* split_partial, uint32_t* split_done, cudaStream_t stream) {
    if (tokens <= 0 || tokens > k_hc_int8_max_m || lo_dim != 256 || hc_count != 4) return false;
    if (w.format != weights::DenseFormat::int8 || w.row_map != nullptr || w.data == nullptr ||
        w.scales == nullptr || w.cols != 8192) {
        return false;
    }
    const int expected_rows = merged_inject ? 260 : 256;
    if (w.rows != expected_rows) return false;
    if (!is_aligned_16(w.data) || !is_aligned_16(xn)) return false;
    if (tokens > 1 && (split_partial == nullptr || split_done == nullptr)) return false;
    if (evict_first) {
        launch_hc_down_inject_silu_int8_evict<seppia::kernels::l2::Evict::first>(
            w, xn, lo_out, inject_out, tokens, merged_inject, split_partial, split_done, stream);
    } else {
        launch_hc_down_inject_silu_int8_evict<seppia::kernels::l2::Evict::none>(
            w, xn, lo_out, inject_out, tokens, merged_inject, split_partial, split_done, stream);
    }
    return true;
}

bool hc_up_pre_mix_int8(const weights::Dense& w_up, const __nv_bfloat16* lo,
                        const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                        int hc_count, bool evict_first, cudaStream_t stream, uint16_t* taps,
                        int num_taps, int tap_slot, int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0 || tokens > k_hc_int8_max_m || hc_count != 4 || hidden <= 0 ||
        (hidden & 31) != 0) {
        return false;
    }
    if (w_up.format != weights::DenseFormat::int8 || w_up.row_map != nullptr ||
        w_up.data == nullptr || w_up.scales == nullptr || w_up.cols != 256 ||
        w_up.rows != hc_count * hidden) {
        return false;
    }
    if (!is_aligned_16(w_up.data) || !is_aligned_16(lo) || !is_aligned_16(xn)) return false;
    const bool write_tap =
        (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) && (tap_slot < num_taps);
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
    auto* tap_ptr = write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr;
    auto* q8_ds2 = emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr;
    if (evict_first) {
        launch_hc_up_pre_mix_int8_evict<seppia::kernels::l2::Evict::first>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    } else {
        launch_hc_up_pre_mix_int8_evict<seppia::kernels::l2::Evict::none>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    }
    return true;
}

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps, int num_taps, int tap_slot,
                int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0 || hidden <= 0) return false;
    const bool write_tap = (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) &&
                           (tap_slot < num_taps);
    const bool tap_aligned = !write_tap || is_aligned_16(taps);
    if (tokens <= 16 && (hidden & 63) == 0) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        const dim3 grid(static_cast<unsigned>(hidden >> 6), static_cast<unsigned>(tokens));
        hc_pre_mix_wide_kernel<<<grid, 64, 0, stream>>>(
            xn, gate, mixed, hidden, hc_count,
            write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    if ((hidden & 7) == 0 && is_aligned_16(xn) && is_aligned_16(gate) && is_aligned_16(mixed) &&
        tap_aligned) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        hc_pre_mix_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
            reinterpret_cast<Bf16x8*>(mixed), tokens, n_vec, hc_count,
            write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_pre_mix_kernel<<<grid, k_threads, 0, stream>>>(
        xn, gate, mixed, tokens, hidden, hc_count,
        write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot);
    CUDA_CHECK(cudaGetLastError());
    return false;
}

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool block_is_f32 = (block_f32 != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(block_is_f32 || block_bf16 != nullptr,
                 "qwen4::hc_post_combine: missing block output");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "qwen4::hc_post_combine: missing shared_gate_logit");

    if (has_shared) {
        if (block_is_f32) {
            if (with_norm) {
                return launch_hc_post_combine<true, true, true>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
            }
            return launch_hc_post_combine<true, true, false>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
        }
        if (with_norm) {
            return launch_hc_post_combine<true, false, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
        }
        return launch_hc_post_combine<true, false, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
            next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
    }
    SEPPIA_CHECK(!block_is_f32, "qwen4::hc_post_combine: unexpected f32 block without shared");
    if (with_norm) {
        return launch_hc_post_combine<false, false, true>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
            next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
    }
    return launch_hc_post_combine<false, false, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
        next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
}

bool allreduce_hc_post_combine(const cuda::AllReduceRankView& ar_view, __nv_bfloat16* hc_state,
                               const float* block_f32, const __nv_bfloat16* block_bf16,
                               const __nv_bfloat16* shared_out,
                               const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                               const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                               int hidden, int hc_count, float eps, cudaStream_t stream,
                               int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool block_is_f32 = (block_f32 != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(ar_view.is_p2p,
                 "qwen4::allreduce_hc_post_combine: requires direct_p2p AllReduce");
    SEPPIA_CHECK(ar_view.num_ranks == 2u || ar_view.num_ranks == 4u,
                 "qwen4::allreduce_hc_post_combine: unsupported rank count");
    SEPPIA_CHECK(ar_view.local != nullptr,
                 "qwen4::allreduce_hc_post_combine: invalid AllReduceRankView");
    for (uint32_t p = 0; p + 1u < ar_view.num_ranks; ++p) {
        SEPPIA_CHECK(ar_view.data_me[p] != nullptr && ar_view.data_peer[p] != nullptr,
                     "qwen4::allreduce_hc_post_combine: missing peer data in AllReduceRankView");
    }
    SEPPIA_CHECK(tokens <= 8 && tokens <= cuda::k_allreduce_max_blocks,
                 "qwen4::allreduce_hc_post_combine: tokens out of range");
    SEPPIA_CHECK(hidden == 8 * k_threads && hc_count == 4,
                 "qwen4::allreduce_hc_post_combine: requires hidden=2048 hc_count=4");
    SEPPIA_CHECK(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k_threads) <=
                     ar_view.slot_u4,
                 "qwen4::allreduce_hc_post_combine: tokens exceed allreduce slot capacity");
    SEPPIA_CHECK(has_shared ? (block_is_f32 && shared_gate_logit != nullptr)
                            : (!block_is_f32 && block_bf16 != nullptr),
                 "qwen4::allreduce_hc_post_combine: invalid block/shared inputs");
    SEPPIA_CHECK(is_aligned_16(hc_state) &&
                     (has_shared ? (is_aligned_16(block_f32) && is_aligned_16(shared_out))
                                 : is_aligned_16(block_bf16)) &&
                     (!with_norm || (is_aligned_16(next_norm_w) && is_aligned_16(hc_norm_out))),
                 "qwen4::allreduce_hc_post_combine: unaligned pointer");

    const bool emit_q8 = with_norm && (q8_qs != nullptr) && (q8_ds != nullptr);
    auto* hc_v = reinterpret_cast<Bf16x8*>(hc_state);
    auto* bf32_v = reinterpret_cast<const float4*>(block_f32);
    auto* b16_v = reinterpret_cast<const Bf16x8*>(block_bf16);
    auto* sh_v = reinterpret_cast<const Bf16x8*>(shared_out);
    auto* nw_v = reinterpret_cast<const float4*>(next_norm_w);
    auto* hn_v = reinterpret_cast<Bf16x8*>(hc_norm_out);
    int32_t* qs_p = emit_q8 ? q8_qs : nullptr;
    auto* ds_p = emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr;
    const uint32_t rows_u32 = static_cast<uint32_t>(tokens);

    if (ar_view.num_ranks == 4u) {
        launch_allreduce_hc_post_combine<4>(ar_view, hc_v, bf32_v, b16_v, sh_v, shared_gate_logit,
                                            inject_w, nw_v, hn_v, rows_u32, hidden, eps, qs_p, ds_p,
                                            has_shared, with_norm, stream);
    } else {
        launch_allreduce_hc_post_combine<2>(ar_view, hc_v, bf32_v, b16_v, sh_v, shared_gate_logit,
                                            inject_w, nw_v, hn_v, rows_u32, hidden, eps, qs_p, ds_p,
                                            has_shared, with_norm, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return emit_q8;
}

void add_gated_shared_bf16(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                           const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                           __nv_bfloat16* out_bf16, int tokens, int hidden, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) return;
    const bool is_f32 = (moe_f32 != nullptr);
    SEPPIA_CHECK((is_f32 || moe_bf16 != nullptr) && shared_out != nullptr &&
                     shared_gate_logit != nullptr && out_bf16 != nullptr,
                 "qwen4::add_gated_shared_bf16: null pointer");
    const bool aligned = (hidden & 7) == 0 && is_aligned_16(shared_out) && is_aligned_16(out_bf16) &&
                         (is_f32 ? is_aligned_16(moe_f32) : is_aligned_16(moe_bf16));
    if (aligned) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        if (is_f32) {
            add_gated_shared_vec8_kernel<true><<<grid, k_threads, 0, stream>>>(
                reinterpret_cast<const float4*>(moe_f32), nullptr,
                reinterpret_cast<const Bf16x8*>(shared_out), shared_gate_logit,
                reinterpret_cast<Bf16x8*>(out_bf16), tokens, n_vec);
        } else {
            add_gated_shared_vec8_kernel<false><<<grid, k_threads, 0, stream>>>(
                nullptr, reinterpret_cast<const Bf16x8*>(moe_bf16),
                reinterpret_cast<const Bf16x8*>(shared_out), shared_gate_logit,
                reinterpret_cast<Bf16x8*>(out_bf16), tokens, n_vec);
        }
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        if (is_f32) {
            add_gated_shared_scalar_kernel<true><<<grid, k_threads, 0, stream>>>(
                moe_f32, nullptr, shared_out, shared_gate_logit, out_bf16, tokens, hidden);
        } else {
            add_gated_shared_scalar_kernel<false><<<grid, k_threads, 0, stream>>>(
                nullptr, moe_bf16, shared_out, shared_gate_logit, out_bf16, tokens, hidden);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    if ((count & 7u) == 0u && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const std::size_t n_vec = count >> 3;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(n_vec, std::size_t{k_threads}));
        swiglu_split_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(gate), reinterpret_cast<const Bf16x8*>(up),
            reinterpret_cast<Bf16x8*>(out), n_vec);
    } else {
        const unsigned grid = static_cast<unsigned>(math::ceil_div(count, std::size_t{k_threads}));
        swiglu_split_scalar_kernel<<<grid, k_threads, 0, stream>>>(gate, up, out, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    q_extract_rmsnorm_kernel<<<grid, k_threads, 0, stream>>>(qg, q_norm_w, q_out, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_a & 7) == 0 && (cols_b & 7) == 0 && is_aligned_16(src) && is_aligned_16(dst_a) &&
        is_aligned_16(dst_b)) {
        const int vec_a = cols_a >> 3;
        const int vec_b = cols_b >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_a + vec_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_a),
            reinterpret_cast<Bf16x8*>(dst_b), tokens, vec_a, vec_b);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_a + cols_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_a, dst_b, tokens, cols_a,
                                                               cols_b);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_q & 7) == 0 && (cols_k & 7) == 0 && (cols_v & 7) == 0 && is_aligned_16(src) &&
        is_aligned_16(dst_q) && is_aligned_16(dst_k) && is_aligned_16(dst_v)) {
        const int vec_q = cols_q >> 3;
        const int vec_k = cols_k >> 3;
        const int vec_v = cols_v >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_q + vec_k + vec_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_q),
            reinterpret_cast<Bf16x8*>(dst_k), reinterpret_cast<Bf16x8*>(dst_v), tokens, vec_q,
            vec_k, vec_v);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_q + cols_k + cols_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_q, dst_k, dst_v, tokens,
                                                              cols_q, cols_k, cols_v);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    ple_gate_value_kernel<<<grid, k_threads, 0, stream>>>(
        key_normed, query_normed, value, gated_out, hc_count, hidden, inv_sqrt_h);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream, float* state_snapshots,
                                 int commit_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add requires conv_k=4, dilation=3");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, state_in, state_out, hc_state, tokens, channels, state_snapshots,
        commit_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream) {
    if (elems <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, k_threads));
    if (storage == weights::Storage::fp8_e4m3) {
        dequant_ple_fp8_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), scale, elems, dst);
    } else if (storage == weights::Storage::f16) {
        dequant_ple_f16_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const __half*>(src), elems, dst);
    } else if (storage == weights::Storage::f32) {
        dequant_ple_f32_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const float*>(src), elems, dst);
    } else {
        SEPPIA_CHECK(false, "qwen4: unsupported scalar PLE storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream) {
    if (cols <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, row_idx, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream) {
    if (elems == 0) return;
    if ((elems & 3u) == 0u && is_aligned_16(src) && is_aligned_16(dst)) {
        const std::size_t elems4 = elems >> 2;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(elems4, std::size_t{k_threads}));
        copy_f32_device_vec4_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), elems4);
    } else {
        const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, std::size_t{k_threads}));
        copy_f32_device_kernel<<<grid, k_threads, 0, stream>>>(src, dst, elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void commit_snap_states_batched(const SnapCopyDesc* descs_dev, int count, int accepted_idx,
                                const int32_t* accepted_idx_dev, cudaStream_t stream) {
    if (count <= 0) return;
    if (accepted_idx_dev == nullptr && accepted_idx < 0) return;
    SEPPIA_CHECK(descs_dev != nullptr, "qwen4::commit_snap_states_batched: null descs_dev");
    const dim3 grid(16u, static_cast<unsigned>(count));
    commit_snap_states_batched_kernel<<<grid, k_threads, 0, stream>>>(
        descs_dev, accepted_idx, accepted_idx_dev);
    CUDA_CHECK(cudaGetLastError());
}

void commit_snap_states_batched(const SnapCopyDesc* slot_descs_dev, int descs_per_slot,
                                const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                cudaStream_t stream, const int32_t* accepted_idx_dev) {
    if (descs_per_slot <= 0 || b_bucket <= 0) return;
    SEPPIA_CHECK(slot_descs_dev != nullptr && lanes_dev != nullptr,
                 "qwen4::commit_snap_states_batched: null device pointer");
    const dim3 grid(16u, static_cast<unsigned>(descs_per_slot), static_cast<unsigned>(b_bucket));
    commit_snap_states_multi_slot_kernel<<<grid, k_threads, 0, stream>>>(
        slot_descs_dev, descs_per_slot, lanes_dev, accepted_idx_dev);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_batched(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                const float* conv_w, float* const* slot_states_dev,
                                float* const* slot_snaps_dev, __nv_bfloat16* hc_state,
                                const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                                int channels, int conv_k, int dilation, bool record_snapshots,
                                cudaStream_t stream, std::size_t state_offset_elems,
                                std::size_t snap_offset_elems) {
    if (b_bucket <= 0 || m_stride <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_batched requires conv_k=4, dilation=3");
    SEPPIA_CHECK(x_norm != nullptr && gated_val != nullptr && conv_w != nullptr &&
                     slot_states_dev != nullptr && hc_state != nullptr && lanes_dev != nullptr,
                 "qwen4::ple_dilated_conv1d_batched: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)), 1u,
                    static_cast<unsigned>(b_bucket));
    ple_dilated_conv_k4d3_batched_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, slot_states_dev, slot_snaps_dev, hc_state, lanes_dev, m_stride,
        channels, record_snapshots, state_offset_elems, snap_offset_elems);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
imrope_neox_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                        const int32_t* __restrict__ mrope_thw, int q_heads, int total_heads,
                        int head_dim, int half_dim, float neg_2_log_theta_over_d) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total_heads * half_dim) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const int32_t pos = mrope_thw[static_cast<std::size_t>(token) * 3 + (pair % 3)];

    float s = 0.0f;
    float c = 0.0f;
    rope_sincos_cody_waite(pair, pos, neg_2_log_theta_over_d, s, c);

    __nv_bfloat16* vec =
        (head < q_heads)
            ? (q + (static_cast<std::size_t>(token) * q_heads + head) * head_dim)
            : (k + (static_cast<std::size_t>(token) * (total_heads - q_heads) + (head - q_heads)) *
                       head_dim);
    const float x0 = __bfloat162float(vec[pair]);
    const float x1 = __bfloat162float(vec[pair + half_dim]);
    vec[pair] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(q != nullptr && mrope_thw != nullptr && q_heads > 0 && head_dim > 0 &&
                     rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
                     rope_theta > 1.0f,
                 "qwen4::apply_imrope_neox_bf16: invalid arguments");
    const int active_kv = k != nullptr ? kv_heads : 0;
    const int half_dim = rotary_dim / 2;
    const int total_heads = q_heads + active_kv;
    const float neg_2_log_theta_over_d = static_cast<float>(
        -2.0 * std::log(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim));
    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * half_dim, std::size_t{k_threads}));
    const dim3 grid(static_cast<unsigned>(tokens), blocks_y);
    imrope_neox_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        q, k, mrope_thw, q_heads, total_heads, head_dim, half_dim, neg_2_log_theta_over_d);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_vec8_kernel(const Bf16x8* __restrict__ e_norm, const Bf16x8* __restrict__ h_norm,
                          Bf16x8* __restrict__ out, int total_rows, int n_vec, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(n_vec));
    const int v = static_cast<int>(idx % static_cast<std::size_t>(n_vec));
    const int t = row / hc_count;
    const std::size_t out_row = static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * n_vec);
    out[out_row + static_cast<std::size_t>(v)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_vec) +
               static_cast<std::size_t>(v)];
    out[out_row + static_cast<std::size_t>(n_vec + v)] = h_norm[idx];
}

__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_kernel(const __nv_bfloat16* __restrict__ e_norm,
                     const __nv_bfloat16* __restrict__ h_norm, __nv_bfloat16* __restrict__ out,
                     int total_rows, int hidden, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    const std::size_t out_row =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * hidden);
    out[out_row + static_cast<std::size_t>(d)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
               static_cast<std::size_t>(d)];
    out[out_row + static_cast<std::size_t>(hidden + d)] = h_norm[idx];
}

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(e_norm != nullptr && h_norm != nullptr && out != nullptr,
                 "qwen4::mtp_concat_eh_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    if ((hidden & 7) == 0 && is_aligned_16(e_norm) && is_aligned_16(h_norm) &&
        is_aligned_16(out)) {
        const int n_vec = hidden >> 3;
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        mtp_concat_eh_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(e_norm), reinterpret_cast<const Bf16x8*>(h_norm),
            reinterpret_cast<Bf16x8*>(out), total_rows, n_vec, hc_count);
    } else {
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        mtp_concat_eh_kernel<<<grid, k_threads, 0, stream>>>(e_norm, h_norm, out, total_rows,
                                                             hidden, hc_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
mtp_add_broadcast_kernel(const __nv_bfloat16* __restrict__ h_proj,
                         const __nv_bfloat16* __restrict__ e_proj,
                         __nv_bfloat16* __restrict__ out, int total_rows, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    const float sum = __bfloat162float(h_proj[idx]) +
                      __bfloat162float(e_proj[static_cast<std::size_t>(t) *
                                                  static_cast<std::size_t>(hidden) +
                                              static_cast<std::size_t>(d)]);
    out[idx] = __float2bfloat16_rn(sum);
}

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(h_proj != nullptr && e_proj != nullptr && out != nullptr,
                 "qwen4::mtp_add_broadcast_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    mtp_add_broadcast_kernel<<<grid, k_threads, 0, stream>>>(h_proj, e_proj, out, total_rows,
                                                             hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream, const int32_t* tree_depths_dev) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qg != nullptr && k_src != nullptr && q_out != nullptr && k_out != nullptr,
                 "qwen4::qsa_qkv_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_qkv_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_qkv_prep_bf16: invalid rope_theta");
    const bool copy_v = (v_out != nullptr && v_src != nullptr && v_out != v_src);
    const int total_slots = q_heads + kv_heads + (copy_v ? kv_heads : 0);
    if (total_slots <= 0) return;
    const bool do_rope = apply_rope && (rotary_dim > 0);
    const float neg_2_log_theta_over_d =
        do_rope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                     static_cast<double>(rotary_dim))
                : 0.0f;
    const int rot_mode = do_rope ? rotary_dim : 0;
    if (tree_depths_dev == nullptr &&
        try_launch_qsa_qkv_prep_warp(qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride,
                                     q_norm_w, k_norm_w, q_out, k_out, v_out, copy_v, tokens,
                                     q_heads, kv_heads, total_slots, head_dim, rot_mode, eps,
                                     neg_2_log_theta_over_d, pos0, pos_dev, stream)) {
        return;
    }
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    qsa_qkv_prep_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
        k_out, v_out, q_heads, kv_heads, total_slots, head_dim, rotary_dim, eps,
        neg_2_log_theta_over_d, pos0, pos_dev, apply_rope, tree_depths_dev);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream, const int32_t* tree_depths_dev) {
    if (tokens <= 0) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int k_slots = copy_k ? idx_kv_heads : 0;
    const int total_slots = q_slots + k_slots;
    if (total_slots <= 0) return;
    SEPPIA_CHECK(qk_src != nullptr && (!prepare_q || q_out != nullptr) &&
                     (!copy_k || k_out != nullptr),
                 "qwen4::qsa_idx_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_idx_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_idx_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!prepare_q || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_idx_prep_bf16: invalid rope_theta");
    const bool do_rope = prepare_q && (rotary_dim > 0);
    const float neg_2_log_theta_over_d =
        do_rope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                     static_cast<double>(rotary_dim))
                : 0.0f;
    const int rot_mode = do_rope ? rotary_dim : 0;
    if (tree_depths_dev == nullptr &&
        try_launch_qsa_idx_prep_warp(qk_src, src_row_stride, q_norm_w, q_out, k_out, prepare_q,
                                     copy_k, tokens, idx_q_heads, idx_kv_heads, q_slots,
                                     total_slots, head_dim, rot_mode, eps, neg_2_log_theta_over_d,
                                     pos0, pos_dev, stream)) {
        return;
    }
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    qsa_idx_prep_bf16_kernel<<<grid, k_idx_threads, 0, stream>>>(
        qk_src, src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots,
        total_slots, head_dim, rotary_dim, eps, neg_2_log_theta_over_d, pos0, pos_dev,
        tree_depths_dev);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                             const float* state_in, float* state_out, __nv_bfloat16* out,
                             int tokens, int channels, int conv_k, cudaStream_t stream,
                             float* state_snapshots, int commit_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && weight != nullptr && channels > 0 && x_row_stride >= channels &&
                     conv_k >= 2 && conv_k <= 4 && commit_tokens <= tokens,
                 "qwen4::gdn_conv1d_silu_strided: invalid arguments");
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    switch (conv_k) {
        case 2:
            launch_gdn_conv1d_strided_k<2>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
        case 3:
            launch_gdn_conv1d_strided_k<3>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
        case 4:
            launch_gdn_conv1d_strided_k<4>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
    }
}

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(ba != nullptr && a_log != nullptr && dt_bias != nullptr && g_out != nullptr &&
                     beta_out != nullptr && v_heads > 0 && ba_row_stride >= 2 * v_heads,
                 "qwen4::gdn_compute_gates_strided: invalid arguments");
    const int total = tokens * v_heads;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    gdn_compute_gates_strided_kernel<<<grid, k_threads, 0, stream>>>(
        ba, ba_row_stride, a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                        int z_row_stride, const float* weight, int tokens,
                                        int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                        cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && z != nullptr && weight != nullptr && out != nullptr &&
                     v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "qwen4::gdn_rms_norm_gated_sigmoid_strided: invalid arguments");
    const int rows = tokens * v_heads;
    const int blocks = math::ceil_div(rows, k_gdn_norm_warps);
    const bool aligned_8 = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((z_row_stride & 3) == 0) && is_aligned_16(weight);
    if (head_dim == 128 && aligned_8) {
        gdn_rms_norm_gated_sigmoid_128_strided_kernel<false><<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, eps, out, nullptr, nullptr);
    } else {
        gdn_rms_norm_gated_sigmoid_generic_strided_kernel<<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, head_dim, eps, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool gdn_rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                           int z_row_stride, const float* weight, int tokens,
                                           int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                           int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    if (tokens <= 0) return false;
    SEPPIA_CHECK(x != nullptr && z != nullptr && weight != nullptr && out != nullptr &&
                     v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "qwen4::gdn_rms_norm_gated_sigmoid_strided_q8: invalid arguments");
    const int rows = tokens * v_heads;
    const bool aligned_8 = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((z_row_stride & 3) == 0) && is_aligned_16(weight);
    if (head_dim == 128 && aligned_8 && q8_qs != nullptr && q8_ds != nullptr) {
        const int blocks = math::ceil_div(rows, k_gdn_norm_warps);
        gdn_rms_norm_gated_sigmoid_128_strided_kernel<true><<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, eps, out, q8_qs,
            reinterpret_cast<float2*>(q8_ds));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    gdn_rms_norm_gated_sigmoid_strided(x, z, z_row_stride, weight, tokens, v_heads, head_dim, eps,
                                       out, stream);
    return false;
}

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream) {
    launch_scale_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols,
                       "qwen4::scale_bf16_unpad: invalid arguments", stream);
}

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream) {
    launch_scale_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols,
                       "qwen4::scale_i32_to_bf16_unpad: invalid arguments", stream);
}

void qsa_qkv_prep_bf16_batched(const __nv_bfloat16* qg, int qg_row_stride,
                               const __nv_bfloat16* k_src, int k_row_stride,
                               const __nv_bfloat16* v_src, int v_row_stride,
                               const float* q_norm_w, const float* k_norm_w,
                               __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                               __nv_bfloat16* v_out, const Qwen4BatchLaneDesc* lanes_dev,
                               int b_bucket, int m_stride, int q_heads, int kv_heads,
                               int head_dim, int rotary_dim, float eps, float rope_theta,
                               bool apply_rope, cudaStream_t stream,
                               const int32_t* lane_tree_depths_dev, int tree_stride_elems) {
    if (b_bucket <= 0 || m_stride <= 0) return;
    SEPPIA_CHECK(qg != nullptr && k_src != nullptr && q_out != nullptr && k_out != nullptr &&
                     lanes_dev != nullptr,
                 "qwen4::qsa_qkv_prep_bf16_batched: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_qkv_prep_bf16_batched: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_qkv_prep_bf16_batched: invalid rope_theta");
    const int eff_tree_stride = (tree_stride_elems > 0) ? tree_stride_elems : m_stride;
    SEPPIA_CHECK(lane_tree_depths_dev == nullptr || eff_tree_stride >= m_stride,
                 "qwen4::qsa_qkv_prep_bf16_batched: tree_stride_elems too small");
    const bool copy_v = (v_out != nullptr && v_src != nullptr && v_out != v_src);
    const int total_slots = q_heads + kv_heads + (copy_v ? kv_heads : 0);
    if (total_slots <= 0) return;
    const bool do_rope = apply_rope && (rotary_dim > 0);
    const float neg_2_log_theta_over_d =
        do_rope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                     static_cast<double>(rotary_dim))
                : 0.0f;
    const int rot_mode = do_rope ? rotary_dim : 0;
    if (lane_tree_depths_dev == nullptr &&
        try_launch_qsa_qkv_prep_batched_warp(qg, qg_row_stride, k_src, k_row_stride, v_src,
                                             v_row_stride, q_norm_w, k_norm_w, q_out, k_out, v_out,
                                             copy_v, lanes_dev, b_bucket, m_stride, q_heads,
                                             kv_heads, total_slots, head_dim, rot_mode, eps,
                                             neg_2_log_theta_over_d, stream)) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(m_stride * total_slots), 1u,
                    static_cast<unsigned>(b_bucket));
    qsa_qkv_prep_bf16_batched_kernel<<<grid, k_threads, 0, stream>>>(
        qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
        k_out, v_out, lanes_dev, m_stride, q_heads, kv_heads, total_slots, head_dim, rotary_dim,
        eps, neg_2_log_theta_over_d, apply_rope, lane_tree_depths_dev, eff_tree_stride);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_idx_prep_bf16_batched(const __nv_bfloat16* qk_src, int src_row_stride,
                               const float* q_norm_w, __nv_bfloat16* q_out,
                               __nv_bfloat16* k_out, const Qwen4BatchLaneDesc* lanes_dev,
                               int b_bucket, int m_stride, int idx_q_heads, int idx_kv_heads,
                               int head_dim, int rotary_dim, float eps, float rope_theta,
                               bool prepare_q, bool copy_k, cudaStream_t stream,
                               const int32_t* lane_tree_depths_dev, int tree_stride_elems) {
    if (b_bucket <= 0 || m_stride <= 0) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int k_slots = copy_k ? idx_kv_heads : 0;
    const int total_slots = q_slots + k_slots;
    if (total_slots <= 0) return;
    SEPPIA_CHECK(qk_src != nullptr && lanes_dev != nullptr && (!prepare_q || q_out != nullptr) &&
                     (!copy_k || k_out != nullptr),
                 "qwen4::qsa_idx_prep_bf16_batched: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_idx_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_idx_prep_bf16_batched: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!prepare_q || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_idx_prep_bf16_batched: invalid rope_theta");
    const int eff_tree_stride = (tree_stride_elems > 0) ? tree_stride_elems : m_stride;
    SEPPIA_CHECK(lane_tree_depths_dev == nullptr || eff_tree_stride >= m_stride,
                 "qwen4::qsa_idx_prep_bf16_batched: tree_stride_elems too small");
    const bool do_rope = prepare_q && (rotary_dim > 0);
    const float neg_2_log_theta_over_d =
        do_rope ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                     static_cast<double>(rotary_dim))
                : 0.0f;
    const int rot_mode = do_rope ? rotary_dim : 0;
    if (lane_tree_depths_dev == nullptr &&
        try_launch_qsa_idx_prep_batched_warp(qk_src, src_row_stride, q_norm_w, q_out, k_out,
                                             prepare_q, copy_k, lanes_dev, b_bucket, m_stride,
                                             idx_q_heads, idx_kv_heads, q_slots, total_slots,
                                             head_dim, rot_mode, eps, neg_2_log_theta_over_d,
                                             stream)) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(m_stride * total_slots), 1u,
                    static_cast<unsigned>(b_bucket));
    qsa_idx_prep_bf16_batched_kernel<<<grid, k_idx_threads, 0, stream>>>(
        qk_src, src_row_stride, q_norm_w, q_out, k_out, lanes_dev, m_stride, idx_q_heads,
        idx_kv_heads, q_slots, total_slots, head_dim, rotary_dim, eps, neg_2_log_theta_over_d,
        lane_tree_depths_dev, eff_tree_stride);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_silu_strided_batched(const __nv_bfloat16* x, int x_row_stride,
                                     const float* weight, float* const* slot_states_dev,
                                     float* const* slot_snaps_dev, __nv_bfloat16* out,
                                     const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                     int m_stride, int channels, int conv_k,
                                     bool record_snapshots, cudaStream_t stream,
                                     std::size_t state_offset_elems,
                                     std::size_t snap_offset_elems) {
    if (b_bucket <= 0 || m_stride <= 0 || channels <= 0) return;
    SEPPIA_CHECK(x != nullptr && weight != nullptr && slot_states_dev != nullptr &&
                     lanes_dev != nullptr && x_row_stride >= channels && conv_k >= 2 &&
                     conv_k <= 4,
                 "qwen4::gdn_conv1d_silu_strided_batched: invalid arguments");
    switch (conv_k) {
        case 2:
            launch_gdn_conv1d_strided_batched_k<2>(
                x, x_row_stride, weight, slot_states_dev, slot_snaps_dev, out, lanes_dev, b_bucket,
                m_stride, channels, record_snapshots, stream, state_offset_elems,
                snap_offset_elems);
            break;
        case 3:
            launch_gdn_conv1d_strided_batched_k<3>(
                x, x_row_stride, weight, slot_states_dev, slot_snaps_dev, out, lanes_dev, b_bucket,
                m_stride, channels, record_snapshots, stream, state_offset_elems,
                snap_offset_elems);
            break;
        case 4:
            launch_gdn_conv1d_strided_batched_k<4>(
                x, x_row_stride, weight, slot_states_dev, slot_snaps_dev, out, lanes_dev, b_bucket,
                m_stride, channels, record_snapshots, stream, state_offset_elems,
                snap_offset_elems);
            break;
    }
}

void apply_penalties_batched(float* logits, const uint32_t* penalty_state,
                             const PenaltyParams* params_dev,
                             const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                             int vocab_size, cudaStream_t stream,
                             const int32_t* step_tokens_dev, int step_token_start) {
    if (b_bucket <= 0 || m_stride <= 0 || vocab_size <= 0) return;
    SEPPIA_CHECK(logits != nullptr && penalty_state != nullptr && params_dev != nullptr &&
                     lanes_dev != nullptr,
                 "qwen4::apply_penalties_batched: null pointer");
    const bool use_vec4 =
        ((vocab_size & 3) == 0) && is_aligned_16(logits) && is_aligned_16(penalty_state);
    if (use_vec4) {
        const int vocab4 = vocab_size >> 2;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(vocab4, k_threads)), 1u,
                        static_cast<unsigned>(b_bucket));
        if (step_tokens_dev != nullptr) {
            apply_penalties_batched_vec4_kernel<true><<<grid, k_threads, 0, stream>>>(
                logits, penalty_state, params_dev, lanes_dev, step_tokens_dev, m_stride,
                vocab_size, vocab4, step_token_start);
        } else {
            apply_penalties_batched_vec4_kernel<false><<<grid, k_threads, 0, stream>>>(
                logits, penalty_state, params_dev, lanes_dev, nullptr, m_stride, vocab_size,
                vocab4, 0);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(vocab_size, k_threads)), 1u,
                        static_cast<unsigned>(b_bucket));
        if (step_tokens_dev != nullptr) {
            apply_penalties_batched_scalar_kernel<true><<<grid, k_threads, 0, stream>>>(
                logits, penalty_state, params_dev, lanes_dev, step_tokens_dev, m_stride,
                vocab_size, step_token_start);
        } else {
            apply_penalties_batched_scalar_kernel<false><<<grid, k_threads, 0, stream>>>(
                logits, penalty_state, params_dev, lanes_dev, nullptr, m_stride, vocab_size, 0);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void record_penalty_tokens_batched(uint32_t* penalty_state, const int32_t* tokens_dev,
                                   const Qwen4BatchLaneDesc* lanes_dev, int b_bucket,
                                   int m_stride, int vocab_size, cudaStream_t stream,
                                   bool clamp_to_accepted) {
    if (b_bucket <= 0 || m_stride <= 0 || vocab_size <= 0) return;
    SEPPIA_CHECK(penalty_state != nullptr && tokens_dev != nullptr && lanes_dev != nullptr,
                 "qwen4::record_penalty_tokens_batched: null pointer");
    record_penalty_tokens_batched_kernel<<<static_cast<unsigned>(b_bucket), k_threads, 0, stream>>>(
        penalty_state, tokens_dev, lanes_dev, m_stride, vocab_size, clamp_to_accepted);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ void sharded_block_argmax(float bv, int32_t bi, float* sm_v,
                                                     int32_t* sm_i, float& out_v, int32_t& out_i) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (seppia::kernels::common::topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        float wv = (lane < nwarps) ? sm_v[lane] : -INFINITY;
        int32_t wi = (lane < nwarps) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (seppia::kernels::common::topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        out_v = wv;
        out_i = wi;
    }
}

__device__ __forceinline__ void reduce_topk1_row(const float* __restrict__ stage_vals,
                                                 const int32_t* __restrict__ stage_ids,
                                                 int n_blocks, float* sm_v, int32_t* sm_i,
                                                 float& out_v, int32_t& out_i) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < n_blocks; i += k_threads) {
        const float v = stage_vals[base + static_cast<std::size_t>(i)];
        const int32_t id = stage_ids[base + static_cast<std::size_t>(i)];
        if (seppia::kernels::common::topk_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    sharded_block_argmax(bv, bi, sm_v, sm_i, out_v, out_i);
}

__global__ void __launch_bounds__(k_threads)
reduce_topk1_shard_kernel(const float* __restrict__ stage_vals,
                          const int32_t* __restrict__ stage_ids, int n_blocks,
                          ValId* __restrict__ out_best) {
    __shared__ float sm_v[k_threads >> 5];
    __shared__ int32_t sm_i[k_threads >> 5];
    float fv = -INFINITY;
    int32_t fi = 0x7FFFFFFF;
    reduce_topk1_row(stage_vals, stage_ids, n_blocks, sm_v, sm_i, fv, fi);
    if (threadIdx.x == 0) out_best[blockIdx.x] = ValId{fv, fi};
}

__global__ void __launch_bounds__(k_threads)
reduce_topk1_argmax_kernel(const float* __restrict__ stage_vals,
                           const int32_t* __restrict__ stage_ids, int n_blocks,
                           int32_t* __restrict__ out_argmax) {
    __shared__ float sm_v[k_threads >> 5];
    __shared__ int32_t sm_i[k_threads >> 5];
    float fv = -INFINITY;
    int32_t fi = 0x7FFFFFFF;
    reduce_topk1_row(stage_vals, stage_ids, n_blocks, sm_v, sm_i, fv, fi);
    if (threadIdx.x == 0) out_argmax[blockIdx.x] = (fi == 0x7FFFFFFF) ? 0 : fi;
}

__device__ __forceinline__ float sharded_penalize_val(float x, int local_v, int32_t gv, int row,
                                                      const uint32_t* __restrict__ pen_state,
                                                      const int32_t* __restrict__ s_draft,
                                                      float rep, float inv_rep, float freq,
                                                      float pres) {
    constexpr uint32_t k_prompt_bit = 0x80000000u;
    constexpr uint32_t k_count_mask = 0x7FFFFFFFu;
    const uint32_t st = __ldg(pen_state + local_v);
    const bool in_prompt = (st & k_prompt_bit) != 0u;
    uint32_t gen_cnt = st & k_count_mask;
    for (int j = 0; j < row; ++j) {
        if (s_draft[j] == gv && gen_cnt < k_count_mask) ++gen_cnt;
    }
    if (!in_prompt && gen_cnt == 0u) return x;
    if (rep != 1.0f) x = (x > 0.0f) ? (x * inv_rep) : (x * rep);
    if (gen_cnt > 0u) x -= pres + freq * static_cast<float>(gen_cnt);
    return x;
}

template <bool WithPenalty>
__global__ void __launch_bounds__(k_threads)
argmax_shard_with_val_kernel(const float* __restrict__ logits_shard, int rows, int vocab_loc,
                             int32_t row_offset, const uint32_t* __restrict__ pen_state,
                             const int32_t* __restrict__ draft_tokens,
                             const float* __restrict__ pen_cfg_dev, ValId* __restrict__ out_best) {
    __shared__ float sm_v[k_threads >> 5];
    __shared__ int32_t sm_i[k_threads >> 5];
    __shared__ int32_t s_draft[k_max_lane_m];
    __shared__ float s_pen[4];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (WithPenalty) {
        if (tid < k_max_lane_m) {
            s_draft[tid] = (draft_tokens != nullptr && tid < rows - 1) ? draft_tokens[tid] : -1;
        }
        if (tid < 4) s_pen[tid] = pen_cfg_dev[tid];
        __syncthreads();
    } else {
        (void)rows;
        (void)pen_state;
        (void)draft_tokens;
        (void)pen_cfg_dev;
        (void)s_draft;
        (void)s_pen;
    }

    const float* rptr =
        logits_shard + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab_loc);
    const int v4 = vocab_loc >> 2;
    const auto* r4 = reinterpret_cast<const float4*>(rptr);
    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (int q = tid; q < v4; q += k_threads) {
        const float4 f = r4[q];
        const int base = q << 2;
        const float xs[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lv = base + j;
            const int32_t gv = row_offset + lv;
            float v = xs[j];
            if constexpr (WithPenalty) {
                v = sharded_penalize_val(v, lv, gv, row, pen_state, s_draft, s_pen[0], s_pen[1],
                                         s_pen[2], s_pen[3]);
            }
            if (seppia::kernels::common::topk_better(v, gv, bv, bi)) {
                bv = v;
                bi = gv;
            }
        }
    }
    const int tail = (v4 << 2) + tid;
    if (tail < vocab_loc) {
        const int32_t gv = row_offset + tail;
        float v = rptr[tail];
        if constexpr (WithPenalty) {
            v = sharded_penalize_val(v, tail, gv, row, pen_state, s_draft, s_pen[0], s_pen[1],
                                     s_pen[2], s_pen[3]);
        }
        if (seppia::kernels::common::topk_better(v, gv, bv, bi)) {
            bv = v;
            bi = gv;
        }
    }
    float fv = -INFINITY;
    int32_t fi = 0x7FFFFFFF;
    sharded_block_argmax(bv, bi, sm_v, sm_i, fv, fi);
    if (tid == 0) out_best[row] = ValId{fv, fi};
}

__global__ void __launch_bounds__(32)
reduce_sharded_argmax_kernel(const ValId* __restrict__ best0,
                             const ValId* __restrict__ peer_bests, int num_peers, int rows,
                             int32_t* __restrict__ out_argmax) {
    const int r = static_cast<int>(threadIdx.x);
    if (r >= rows) return;
    ValId cur = best0[r];
    for (int p = 0; p < num_peers; ++p) {
        const ValId cand = peer_bests[p * rows + r];
        if (seppia::kernels::common::topk_better(cand.val, cand.id, cur.val, cur.id)) {
            cur = cand;
        }
    }
    out_argmax[r] = (cur.id == 0x7FFFFFFF) ? 0 : cur.id;
}

__global__ void __launch_bounds__(k_threads)
sharded_mark_prompt_tokens_kernel(uint32_t* __restrict__ state, int vocab_loc, int32_t row_offset,
                                  const int32_t* __restrict__ tokens, int count) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int32_t tok = tokens[i];
    if (tok < row_offset || tok >= row_offset + vocab_loc) return;
    atomicOr(&state[tok - row_offset], 0x80000000u);
}

__global__ void __launch_bounds__(k_threads)
sharded_add_generated_tokens_kernel(uint32_t* __restrict__ state, int vocab_loc,
                                    int32_t row_offset, const int32_t* __restrict__ tokens,
                                    int count) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int32_t tok = tokens[i];
    if (tok < row_offset || tok >= row_offset + vocab_loc) return;
    const int local = tok - row_offset;
    uint32_t prev = state[local];
    for (;;) {
        const uint32_t c = prev & 0x7FFFFFFFu;
        if (c == 0x7FFFFFFFu) break;
        const uint32_t next = (prev & 0x80000000u) | (c + 1u);
        const uint32_t old = atomicCAS(&state[local], prev, next);
        if (old == prev) break;
        prev = old;
    }
}

__global__ void __launch_bounds__(k_threads)
sharded_apply_penalties_kernel(float* __restrict__ logits_shard, int rows, int vocab_loc,
                               int32_t row_offset, const uint32_t* __restrict__ state,
                               const int32_t* __restrict__ draft_tokens,
                               const float* __restrict__ pen_cfg_dev) {
    __shared__ int32_t s_draft[k_max_lane_m];
    __shared__ float s_pen[4];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < k_max_lane_m) {
        s_draft[tid] = (draft_tokens != nullptr && tid < rows - 1) ? draft_tokens[tid] : -1;
    }
    if (tid < 4) s_pen[tid] = pen_cfg_dev[tid];
    __syncthreads();

    const int lv = static_cast<int>(blockIdx.x) * k_threads + tid;
    if (lv >= vocab_loc) return;
    const int32_t gv = row_offset + lv;

    const uint32_t st = state[lv];
    const bool in_prompt = (st & 0x80000000u) != 0u;
    uint32_t gen_cnt = st & 0x7FFFFFFFu;

    bool in_draft = false;
    if (draft_tokens != nullptr) {
        for (int r = 1; r < rows; ++r) {
            if (s_draft[r - 1] == gv) in_draft = true;
        }
    }
    if (!in_prompt && gen_cnt == 0u && !in_draft) return;

    const float rep = s_pen[0];
    const float inv_rep = s_pen[1];
    const float freq = s_pen[2];
    const float pres = s_pen[3];
    const bool has_rep = (rep != 1.0f);
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && draft_tokens != nullptr && s_draft[r - 1] == gv && gen_cnt < 0x7FFFFFFFu) {
            ++gen_cnt;
        }
        if (!in_prompt && gen_cnt == 0u) continue;
        float* ptr =
            logits_shard + static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab_loc) + lv;
        float x = *ptr;
        if (has_rep) x = (x > 0.0f) ? (x * inv_rep) : (x * rep);
        if (gen_cnt > 0u) x -= pres + freq * static_cast<float>(gen_cnt);
        *ptr = x;
    }
}

__device__ __forceinline__ void online_softmax_merge(float& m, double& s, float om, double os) {
    if (os <= 0.0) return;
    if (s <= 0.0) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        if (isfinite(om)) {
            s = s * exp(static_cast<double>(m - om)) + os;
        } else {
            s = os;
        }
        m = om;
    } else if (om == m) {
        s += os;
    } else if (isfinite(m)) {
        s += os * exp(static_cast<double>(om - m));
    }
}

__device__ __forceinline__ void online_softmax_push(float raw, float inv_t, float& tm, double& ts) {
    const float zt = __fmul_rn(raw, inv_t);
    if (isnan(zt)) return;
    const float z = zt + 0.0f;
    if (z > tm) {
        if (isfinite(z)) {
            ts = (ts > 0.0 && isfinite(tm)) ? (ts * exp(static_cast<double>(tm - z)) + 1.0) : 1.0;
        } else {
            ts = 1.0;
        }
        tm = z;
    } else if (z == tm) {
        if (isfinite(z) || z > 0.0f) ts += 1.0;
    } else if (isfinite(tm)) {
        ts += exp(static_cast<double>(z - tm));
    }
}

__global__ void __launch_bounds__(k_threads)
sharded_verify_stats_kernel(const float* __restrict__ logits_shard, int vocab_loc,
                            int32_t row_offset, const int32_t* __restrict__ drafts_dev,
                            int n_drafts, float inv_t, ShardedVerifyStats* __restrict__ out_stats) {
    __shared__ float sm_m[k_threads >> 5];
    __shared__ double sm_s[k_threads >> 5];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* rptr =
        logits_shard + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab_loc);
    const int v4 = vocab_loc >> 2;
    const auto* r4 = reinterpret_cast<const float4*>(rptr);

    float tm = -INFINITY;
    double ts = 0.0;
    for (int q = tid; q < v4; q += k_threads) {
        const float4 f = r4[q];
        online_softmax_push(f.x, inv_t, tm, ts);
        online_softmax_push(f.y, inv_t, tm, ts);
        online_softmax_push(f.z, inv_t, tm, ts);
        online_softmax_push(f.w, inv_t, tm, ts);
    }
    const int tail = (v4 << 2) + tid;
    if (tail < vocab_loc) online_softmax_push(rptr[tail], inv_t, tm, ts);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, tm, off);
        const double os = __shfl_xor_sync(0xFFFFFFFFu, ts, off);
        online_softmax_merge(tm, ts, om, os);
    }
    if (lane == 0) {
        sm_m[warp] = tm;
        sm_s[warp] = ts;
    }
    __syncthreads();
    if (tid == 0) {
        float fm = -INFINITY;
        double fs = 0.0;
        constexpr int nwarps = k_threads >> 5;
        for (int w = 0; w < nwarps; ++w) online_softmax_merge(fm, fs, sm_m[w], sm_s[w]);
        out_stats->row_max[row] = fm;
        out_stats->row_sum[row] = static_cast<float>(fs);
        if (row < n_drafts && drafts_dev != nullptr) {
            const int32_t d = drafts_dev[row];
            if (d >= row_offset && d < row_offset + vocab_loc) {
                const float zt = __fmul_rn(rptr[d - row_offset], inv_t);
                out_stats->draft_z[row] = isnan(zt) ? -INFINITY : (zt + 0.0f);
                out_stats->has_draft[row] = 1;
            } else {
                out_stats->draft_z[row] = -INFINITY;
                out_stats->has_draft[row] = 0;
            }
        } else {
            out_stats->draft_z[row] = -INFINITY;
            out_stats->has_draft[row] = 0;
        }
    }
}

__global__ void __launch_bounds__(1)
sharded_verify_decide_kernel(const ShardedVerifyStats* __restrict__ s0,
                             const ShardedVerifyStats* __restrict__ peer_stats, int num_peers,
                             const int32_t* __restrict__ drafts_dev,
                             const int32_t* __restrict__ count_dev, int n_cap, int vocab,
                             unsigned long long seed, unsigned long long u_counter,
                             ShardedRejectInfo* __restrict__ out_info,
                             int32_t* __restrict__ out_accepted_dev) {
    const int n = (count_dev != nullptr) ? min(max(*count_dev, 0), n_cap) : n_cap;
    int acc = 0;
    bool bad_draft = false;
    for (; acc < n; ++acc) {
        const int32_t d = drafts_dev[acc];
        if (d < 0 || d >= vocab) {
            bad_draft = true;
            break;
        }
        const float u =
            static_cast<float>(seppia::kernels::head::detail::random_bits(
                seed, u_counter, 0xFFFFFFFFu, static_cast<uint32_t>(acc))) *
            (1.0f / 16777216.0f);
        bool has_d = (s0->has_draft[acc] != 0);
        float dz = has_d ? s0->draft_z[acc] : -INFINITY;
        float big_m = s0->row_max[acc];
        for (int p = 0; p < num_peers; ++p) {
            const ShardedVerifyStats& sp = peer_stats[p];
            if (sp.has_draft[acc] != 0) {
                has_d = true;
                dz = sp.draft_z[acc];
            }
            big_m = fmaxf(big_m, sp.row_max[acc]);
        }
        float pd = 0.0f;
        if (has_d) {
            if (isfinite(big_m)) {
                double tot = 0.0;
                if (s0->row_sum[acc] > 0.0f) {
                    tot += static_cast<double>(s0->row_sum[acc]) *
                           exp(static_cast<double>(s0->row_max[acc] - big_m));
                }
                for (int p = 0; p < num_peers; ++p) {
                    const float ps = peer_stats[p].row_sum[acc];
                    if (ps > 0.0f) {
                        tot += static_cast<double>(ps) *
                               exp(static_cast<double>(peer_stats[p].row_max[acc] - big_m));
                    }
                }
                if (tot > 0.0 && isfinite(dz)) {
                    pd = static_cast<float>(exp(static_cast<double>(dz - big_m)) / tot);
                }
            } else if (big_m > 0.0f) {
                double tot =
                    (s0->row_max[acc] == big_m) ? static_cast<double>(s0->row_sum[acc]) : 0.0;
                for (int p = 0; p < num_peers; ++p) {
                    if (peer_stats[p].row_max[acc] == big_m) {
                        tot += static_cast<double>(peer_stats[p].row_sum[acc]);
                    }
                }
                if (tot > 0.0 && dz == big_m) pd = static_cast<float>(1.0 / tot);
            }
        }
        if (!(u < pd)) break;
    }
    const int32_t reject_tok = (acc < n && !bad_draft) ? drafts_dev[acc] : -1;
    out_info->accepted = acc;
    out_info->reject_tok = reject_tok;
    out_info->pad[0] = 0;
    out_info->pad[1] = 0;
    if (out_accepted_dev != nullptr) *out_accepted_dev = acc;
}

__device__ __forceinline__ void gumbel_max_eval(float raw, int32_t gv, int32_t mask_tok,
                                                float inv_t, unsigned long long seed,
                                                unsigned long long counter, float& bv,
                                                int32_t& bi) {
    if (gv == mask_tok) return;
    const float zt = __fmul_rn(raw, inv_t);
    const float z = isnan(zt) ? -INFINITY : (zt + 0.0f);
    if (isinf(z) && z < 0.0f) return;
    const float s = __fadd_rn(
        z, seppia::kernels::head::detail::gumbel(seed, counter, 0u, static_cast<uint32_t>(gv)));
    if (seppia::kernels::common::topk_better(s, gv, bv, bi)) {
        bv = s;
        bi = gv;
    }
}

__global__ void __launch_bounds__(1024)
sharded_gumbel_max_kernel(const float* __restrict__ logits_shard, int vocab_loc, int32_t row_offset,
                          const ShardedRejectInfo* __restrict__ reject_info_dev, int fixed_row,
                          float inv_t, unsigned long long seed, unsigned long long counter,
                          ValId* __restrict__ out_best) {
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    const int tid = static_cast<int>(threadIdx.x);
    const int row = (reject_info_dev != nullptr) ? reject_info_dev->accepted : fixed_row;
    const int32_t mask_tok = (reject_info_dev != nullptr) ? reject_info_dev->reject_tok : -1;
    const float* rptr =
        logits_shard + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab_loc);
    const int v4 = vocab_loc >> 2;
    const auto* r4 = reinterpret_cast<const float4*>(rptr);

    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (int q = tid; q < v4; q += 1024) {
        const float4 f = r4[q];
        const int32_t g0 = row_offset + (q << 2);
        gumbel_max_eval(f.x, g0 + 0, mask_tok, inv_t, seed, counter, bv, bi);
        gumbel_max_eval(f.y, g0 + 1, mask_tok, inv_t, seed, counter, bv, bi);
        gumbel_max_eval(f.z, g0 + 2, mask_tok, inv_t, seed, counter, bv, bi);
        gumbel_max_eval(f.w, g0 + 3, mask_tok, inv_t, seed, counter, bv, bi);
    }
    const int tail = (v4 << 2) + tid;
    if (tail < vocab_loc) {
        gumbel_max_eval(rptr[tail], row_offset + tail, mask_tok, inv_t, seed, counter, bv, bi);
    }

    float fv = -INFINITY;
    int32_t fi = 0x7FFFFFFF;
    sharded_block_argmax(bv, bi, sm_v, sm_i, fv, fi);
    if (tid == 0) out_best[0] = ValId{fv, fi};
}

__global__ void __launch_bounds__(1)
sharded_verify_finalize_next_kernel(const ValId* __restrict__ best0,
                                    const ValId* __restrict__ peer_bests, int num_peers,
                                    const ShardedRejectInfo* __restrict__ reject_info_dev,
                                    int32_t* __restrict__ out_next_dev) {
    ValId cur = best0[0];
    for (int p = 0; p < num_peers; ++p) {
        const ValId cand = peer_bests[p];
        if (seppia::kernels::common::topk_better(cand.val, cand.id, cur.val, cur.id)) {
            cur = cand;
        }
    }
    int32_t pick = cur.id;
    if (pick == 0x7FFFFFFF || (isinf(cur.val) && cur.val < 0.0f)) {
        pick = (reject_info_dev != nullptr && reject_info_dev->reject_tok >= 0)
                   ? reject_info_dev->reject_tok
                   : 0;
    }
    *out_next_dev = pick;
}

__device__ __forceinline__ void warp_argmax_idx(float& val, int32_t& id, int& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
        const int oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        if (seppia::kernels::common::topk_better(ov, oi, val, id)) {
            val = ov;
            id = oi;
            idx = oidx;
        }
    }
}

__device__ __forceinline__ void warp_push_topk(float v, int32_t id, float* wv, int32_t* wi,
                                               int top_k, int lane, float& thr_v, int32_t& thr_i) {
    const bool beat =
        (id != 0x7FFFFFFF) && seppia::kernels::common::topk_better(v, id, thr_v, thr_i);
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, beat);
    if (mask != 0u) {
        while (mask != 0u) {
            const int src = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(0xFFFFFFFFu, v, src);
            const int32_t ci = __shfl_sync(0xFFFFFFFFu, id, src);
            if (lane == 0) {
                seppia::kernels::common::insert_topk_smem(wv, wi, top_k, cv, ci);
            }
        }
        __syncwarp();
        thr_v = wv[top_k - 1];
        thr_i = wi[top_k - 1];
    }
}

__global__ void __launch_bounds__(k_threads)
sharded_topk_from_logits_kernel(const float* __restrict__ logits_shard, int vocab_loc,
                                int32_t row_offset, int top_k, ValId* __restrict__ out_topk) {
    static_assert(k_threads == 256);
    __shared__ float sm_v[8 * k_sharded_topk_max];
    __shared__ int32_t sm_i[8 * k_sharded_topk_max];

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    sm_v[tid] = -INFINITY;
    sm_i[tid] = 0x7FFFFFFF;
    __syncwarp();

    float* const wv = sm_v + warp * k_sharded_topk_max;
    int32_t* const wi = sm_i + warp * k_sharded_topk_max;
    float thr_v = -INFINITY;
    int32_t thr_i = 0x7FFFFFFF;

    const float* rptr =
        logits_shard + static_cast<std::size_t>(row) * static_cast<std::size_t>(vocab_loc);
    const int v4 = vocab_loc >> 2;
    const auto* r4 = reinterpret_cast<const float4*>(rptr);

    for (int base = 0; base < v4; base += k_threads) {
        const int q = base + tid;
        float fx = -INFINITY;
        float fy = -INFINITY;
        float fz = -INFINITY;
        float fw = -INFINITY;
        int32_t g0 = 0x7FFFFFFF;
        if (q < v4) {
            const float4 f = r4[q];
            fx = seppia::kernels::common::sanitize_topk_logit(f.x);
            fy = seppia::kernels::common::sanitize_topk_logit(f.y);
            fz = seppia::kernels::common::sanitize_topk_logit(f.z);
            fw = seppia::kernels::common::sanitize_topk_logit(f.w);
            g0 = row_offset + (q << 2);
        }
        warp_push_topk(fx, g0, wv, wi, top_k, lane, thr_v, thr_i);
        warp_push_topk(fy, (g0 != 0x7FFFFFFF) ? (g0 + 1) : 0x7FFFFFFF, wv, wi, top_k, lane, thr_v,
                       thr_i);
        warp_push_topk(fz, (g0 != 0x7FFFFFFF) ? (g0 + 2) : 0x7FFFFFFF, wv, wi, top_k, lane, thr_v,
                       thr_i);
        warp_push_topk(fw, (g0 != 0x7FFFFFFF) ? (g0 + 3) : 0x7FFFFFFF, wv, wi, top_k, lane, thr_v,
                       thr_i);
    }
    __syncthreads();

    if (warp == 0) {
        ValId* const dst =
            out_topk + static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k);
        for (int r = 0; r < top_k; ++r) {
            float bv = -INFINITY;
            int32_t bi = 0x7FFFFFFF;
            int bidx = -1;
            if (lane < top_k) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int idx = w * k_sharded_topk_max + lane;
                    const int32_t ci = sm_i[idx];
                    if (ci != 0x7FFFFFFF) {
                        const float cv = sm_v[idx];
                        if (seppia::kernels::common::topk_better(cv, ci, bv, bi)) {
                            bv = cv;
                            bi = ci;
                            bidx = idx;
                        }
                    }
                }
            }
            warp_argmax_idx(bv, bi, bidx);
            if (lane == 0) {
                dst[r] = ValId{bv, bi};
                if (bidx >= 0) {
                    sm_v[bidx] = -INFINITY;
                    sm_i[bidx] = 0x7FFFFFFF;
                }
            }
            __syncwarp();
        }
    }
}

struct ShardedTopkSmem {
    ValId in[cuda::k_max_tp_ranks][k_sharded_topk_max];
    ValId top[k_sharded_topk_max];
    float z[k_sharded_topk_max];
    float p[k_sharded_topk_max];
    double w[k_sharded_topk_max];
    int kept;
    int valid_sum;
    int done;
    int accepted;
    int32_t reject_tok;
};

__device__ __forceinline__ void merge_and_truncate_topk_row(
    const ValId* __restrict__ local0, const ValId* __restrict__ peers, int num_ranks, int rows,
    int row, int top_k, float inv_t, float top_p, float log_min_p, int lane, ShardedTopkSmem& sm) {
    const std::size_t stride_rank =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k);
    const std::size_t row_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k);
    if (lane < top_k) {
        sm.in[0][lane] = local0[row_base + static_cast<std::size_t>(lane)];
        for (int r = 1; r < num_ranks; ++r) {
            sm.in[r][lane] =
                peers[static_cast<std::size_t>(r - 1) * stride_rank + row_base +
                      static_cast<std::size_t>(lane)];
        }
    }
    __syncwarp();

    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        int bidx = -1;
        if (lane < top_k) {
            for (int r = 0; r < num_ranks; ++r) {
                const ValId cand = sm.in[r][lane];
                if (cand.id != 0x7FFFFFFF &&
                    seppia::kernels::common::topk_better(cand.val, cand.id, bv, bi)) {
                    bv = cand.val;
                    bi = cand.id;
                    bidx = (r << 5) | lane;
                }
            }
        }
        warp_argmax_idx(bv, bi, bidx);
        if (lane == 0) {
            sm.top[k] = ValId{bv, bi};
            if (bidx >= 0) {
                sm.in[bidx >> 5][bidx & 31] = ValId{-INFINITY, 0x7FFFFFFF};
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        int n_valid = 0;
        for (int k = 0; k < top_k; ++k) {
            if (sm.top[k].id == 0x7FFFFFFF) break;
            const float zt = __fmul_rn(sm.top[k].val, inv_t);
            sm.z[k] = isnan(zt) ? -INFINITY : (zt + 0.0f);
            ++n_valid;
        }
        if (n_valid == 0) {
            sm.kept = 0;
            sm.valid_sum = 0;
        } else {
            const float zmax = sm.z[0];
            const uint32_t mp_key = (log_min_p > -INFINITY)
                                        ? seppia::kernels::float_order_key((zmax + log_min_p) + 0.0f)
                                        : 0u;
            int n_mp = 1;
            for (int k = 1; k < n_valid; ++k) {
                if (log_min_p > -INFINITY && seppia::kernels::float_order_key(sm.z[k]) < mp_key) {
                    break;
                }
                n_mp = k + 1;
            }
            double sum = 0.0;
            for (int k = 0; k < n_mp; ++k) {
                double wk = 0.0;
                if (isfinite(zmax)) {
                    wk = exp(static_cast<double>(sm.z[k]) - static_cast<double>(zmax));
                } else if (zmax > 0.0f) {
                    wk = (sm.z[k] == zmax) ? 1.0 : 0.0;
                }
                sm.w[k] = wk;
                sum += wk;
            }
            const bool valid_sum = (sum > 0.0) && isfinite(sum);
            sm.valid_sum = valid_sum ? 1 : 0;
            if (!valid_sum) {
                sm.kept = 1;
                sm.p[0] = 0.0f;
            } else {
                const double inv_sum = 1.0 / sum;
                int kept = n_mp;
                if (top_p < 1.0f) {
                    double cum = 0.0;
                    float last_z = sm.z[0];
                    kept = 0;
                    for (int k = 0; k < n_mp; ++k) {
                        if (k > 0 && cum > static_cast<double>(top_p) && sm.z[k] != last_z) {
                            break;
                        }
                        cum += sm.w[k] * inv_sum;
                        last_z = sm.z[k];
                        kept = k + 1;
                    }
                    if (kept < 1) kept = 1;
                }
                double kept_sum = 0.0;
                for (int k = 0; k < kept; ++k) kept_sum += sm.w[k];
                const double inv_kept =
                    (kept_sum > 0.0 && isfinite(kept_sum)) ? (1.0 / kept_sum) : 0.0;
                for (int k = 0; k < kept; ++k) {
                    sm.p[k] = static_cast<float>(sm.w[k] * inv_kept);
                }
                sm.kept = kept;
            }
        }
    }
    __syncwarp();
}

__global__ void __launch_bounds__(32)
sharded_topk_sample_step1_kernel(const ValId* __restrict__ local0, const ValId* __restrict__ peers,
                                 int num_ranks, int top_k, float inv_t, float top_p,
                                 float log_min_p, unsigned long long seed,
                                 unsigned long long counter, int32_t* __restrict__ out_token) {
    __shared__ ShardedTopkSmem sm;
    const int lane = static_cast<int>(threadIdx.x);
    merge_and_truncate_topk_row(local0, peers, num_ranks, 1, 0, top_k, inv_t, top_p, log_min_p,
                                lane, sm);

    const int kept = sm.kept;
    const int valid_sum = sm.valid_sum;
    const bool finite_zmax = (kept > 0) && isfinite(sm.z[0]);
    float score = -INFINITY;
    int32_t cand_id = 0x7FFFFFFF;
    if (valid_sum != 0 && lane < kept) {
        const int32_t id = sm.top[lane].id;
        const float z = sm.z[lane];
        const float p = sm.p[lane];
        if (finite_zmax) {
            if (z > -INFINITY) {
                score = __fadd_rn(
                    z, seppia::kernels::head::detail::gumbel(seed, counter, 0u,
                                                             static_cast<uint32_t>(id)));
                cand_id = id;
            }
        } else if (p > 0.0f) {
            score = __fadd_rn(
                logf(p), seppia::kernels::head::detail::gumbel(seed, counter, 0u,
                                                               static_cast<uint32_t>(id)));
            cand_id = id;
        }
    }
    seppia::kernels::common::warp_argmax_id(score, cand_id);
    if (lane == 0) {
        const int32_t fallback = (kept > 0 && sm.top[0].id != 0x7FFFFFFF) ? sm.top[0].id : 0;
        *out_token = (cand_id != 0x7FFFFFFF) ? cand_id : fallback;
    }
}

__global__ void __launch_bounds__(32)
sharded_topk_verify_decide_kernel(const ValId* __restrict__ local0, const ValId* __restrict__ peers,
                                  int num_ranks, int rows, int top_k,
                                  const int32_t* __restrict__ drafts_dev,
                                  const int32_t* __restrict__ count_dev, int k_draft, int vocab,
                                  float inv_t, float top_p, float log_min_p,
                                  unsigned long long seed, unsigned long long u_counter,
                                  unsigned long long g_counter,
                                  kernels::head::AcceptResult* __restrict__ out_accept) {
    __shared__ ShardedTopkSmem sm;
    const int lane = static_cast<int>(threadIdx.x);
    const int n_raw = (count_dev != nullptr) ? *count_dev : k_draft;
    const int n_drafts = min(max(n_raw, 0), k_draft);

    if (lane == 0) {
        sm.done = 0;
        sm.accepted = n_drafts;
        sm.reject_tok = -1;
    }
    __syncwarp();

    for (int r = 0; r <= n_drafts; ++r) {
        merge_and_truncate_topk_row(local0, peers, num_ranks, rows, r, top_k, inv_t, top_p,
                                    log_min_p, lane, sm);
        if (r == n_drafts) break;
        if (lane == 0) {
            const int32_t d = drafts_dev[r];
            if (d < 0 || d >= vocab) {
                sm.accepted = r;
                sm.reject_tok = -1;
                sm.done = 1;
            } else {
                const float u =
                    static_cast<float>(seppia::kernels::head::detail::random_bits(
                        seed, u_counter, 0xFFFFFFFFu, static_cast<uint32_t>(r))) *
                    (1.0f / 16777216.0f);
                float pd = 0.0f;
                if (sm.valid_sum != 0) {
                    for (int k = 0; k < sm.kept; ++k) {
                        if (sm.top[k].id == d) {
                            pd = sm.p[k];
                            break;
                        }
                    }
                }
                if (!(u < pd)) {
                    sm.accepted = r;
                    sm.reject_tok = d;
                    sm.done = 1;
                }
            }
        }
        __syncwarp();
        if (sm.done != 0) break;
    }

    const int kept = sm.kept;
    const int valid_sum = sm.valid_sum;
    const int32_t reject_tok = sm.reject_tok;
    float w = 0.0f;
    int32_t id = 0x7FFFFFFF;
    if (valid_sum != 0 && lane < kept) {
        id = sm.top[lane].id;
        const float p = sm.p[lane];
        w = (reject_tok >= 0 && id == reject_tok) ? 0.0f : p;
    }
    const bool has_resid = __any_sync(0xFFFFFFFFu, w > 0.0f);
    if (!has_resid && valid_sum != 0 && lane < kept) {
        w = sm.p[lane];
    }

    float score = -INFINITY;
    int32_t cand_id = 0x7FFFFFFF;
    if (lane < kept && w > 0.0f) {
        score = __fadd_rn(
            logf(w), seppia::kernels::head::detail::gumbel(seed, g_counter, 0u,
                                                           static_cast<uint32_t>(id)));
        cand_id = id;
    }
    seppia::kernels::common::warp_argmax_id(score, cand_id);
    if (lane == 0) {
        const int32_t fallback = (kept > 0 && sm.top[0].id != 0x7FFFFFFF) ? sm.top[0].id : 0;
        out_accept->accepted = sm.accepted;
        out_accept->next = (cand_id != 0x7FFFFFFF) ? cand_id : fallback;
    }
}

__global__ void __launch_bounds__(k_threads)
interleave_logit_shards_vec4_kernel(const float4* __restrict__ shard0,
                                    const float4* __restrict__ peer_shards, int num_ranks,
                                    float4* __restrict__ dst, int rows, int vocab_loc4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t shard_elems =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab_loc4);
    if (idx >= shard_elems) return;
    const std::size_t r = idx / static_cast<std::size_t>(vocab_loc4);
    const std::size_t c = idx - r * static_cast<std::size_t>(vocab_loc4);
    const std::size_t dst_row =
        r * (static_cast<std::size_t>(vocab_loc4) * static_cast<std::size_t>(num_ranks));
    dst[dst_row + c] = shard0[idx];
    for (int p = 1; p < num_ranks; ++p) {
        dst[dst_row + static_cast<std::size_t>(p) * static_cast<std::size_t>(vocab_loc4) + c] =
            peer_shards[static_cast<std::size_t>(p - 1) * shard_elems + idx];
    }
}

__global__ void __launch_bounds__(k_threads)
pack_val_id_kernel(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                   ValId* __restrict__ out, int count, int32_t id_offset) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i < count) {
        const int32_t id = ids[i];
        out[i] = ValId{vals[i], (id == 0x7FFFFFFF) ? id : (id + id_offset)};
    }
}

__global__ void __launch_bounds__(k_threads)
fill_empty_val_id_kernel(ValId* __restrict__ out, int count) {
    const int i = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (i < count) out[i] = ValId{-INFINITY, 0x7FFFFFFF};
}

__global__ void __launch_bounds__(k_threads)
pack_topk_chunks_kernel(const float* __restrict__ vals0, const int32_t* __restrict__ ids0,
                        const ValId* __restrict__ peer_chunks, int num_ranks,
                        float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int rows,
                        int top_k) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    const int total = rows * top_k;
    if (idx >= total) return;
    const int r = idx / top_k;
    const int k = idx - r * top_k;
    const int row_base = r * num_ranks * top_k;
    out_vals[row_base + k] = vals0[idx];
    out_ids[row_base + k] = ids0[idx];
    for (int p = 1; p < num_ranks; ++p) {
        const ValId pv = peer_chunks[(p - 1) * total + idx];
        out_vals[row_base + p * top_k + k] = pv.val;
        out_ids[row_base + p * top_k + k] = pv.id;
    }
}

}  // namespace

void reduce_topk1_shard(const float* stage_vals, const int32_t* stage_ids, int rows, int n_blocks,
                        ValId* out_best, cudaStream_t stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && out_best != nullptr,
                 "qwen4::reduce_topk1_shard: null pointer");
    reduce_topk1_shard_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        stage_vals, stage_ids, n_blocks, out_best);
    CUDA_CHECK(cudaGetLastError());
}

void reduce_topk1_argmax(const float* stage_vals, const int32_t* stage_ids, int rows, int n_blocks,
                         int32_t* out_argmax, cudaStream_t stream) {
    if (rows <= 0 || n_blocks <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && out_argmax != nullptr,
                 "qwen4::reduce_topk1_argmax: null pointer");
    reduce_topk1_argmax_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        stage_vals, stage_ids, n_blocks, out_argmax);
    CUDA_CHECK(cudaGetLastError());
}

void argmax_shard_with_val(const float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                           const uint32_t* pen_state, const int32_t* draft_tokens,
                           const float* pen_cfg_dev, ValId* out_best, cudaStream_t stream) {
    if (rows <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(logits_shard != nullptr && out_best != nullptr && rows <= k_max_lane_m &&
                     is_aligned_16(logits_shard) && (vocab_loc & 3) == 0,
                 "qwen4::argmax_shard_with_val: invalid arguments");
    if (pen_state != nullptr) {
        SEPPIA_CHECK(pen_cfg_dev != nullptr, "qwen4::argmax_shard_with_val: null pen_cfg_dev");
        argmax_shard_with_val_kernel<true><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
            logits_shard, rows, vocab_loc, row_offset, pen_state, draft_tokens, pen_cfg_dev,
            out_best);
    } else {
        argmax_shard_with_val_kernel<false><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
            logits_shard, rows, vocab_loc, row_offset, nullptr, nullptr, nullptr, out_best);
    }
    CUDA_CHECK(cudaGetLastError());
}

void reduce_sharded_argmax(const ValId* best0, const ValId* peer_bests, int num_ranks, int rows,
                           int32_t* out_argmax, cudaStream_t stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(best0 != nullptr && peer_bests != nullptr && out_argmax != nullptr &&
                     num_ranks >= 2 && num_ranks <= cuda::k_max_tp_ranks && rows <= 32,
                 "qwen4::reduce_sharded_argmax: invalid arguments");
    reduce_sharded_argmax_kernel<<<1, 32, 0, stream>>>(best0, peer_bests, num_ranks - 1, rows,
                                                       out_argmax);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_mark_prompt_tokens(uint32_t* pen_state, int vocab_loc, int32_t row_offset,
                                const int32_t* tokens_dev, int count, cudaStream_t stream) {
    if (count <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(pen_state != nullptr && tokens_dev != nullptr,
                 "qwen4::sharded_mark_prompt_tokens: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    sharded_mark_prompt_tokens_kernel<<<grid, k_threads, 0, stream>>>(pen_state, vocab_loc,
                                                                      row_offset, tokens_dev,
                                                                      count);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_add_generated_tokens(uint32_t* pen_state, int vocab_loc, int32_t row_offset,
                                  const int32_t* tokens_dev, int count, cudaStream_t stream) {
    if (count <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(pen_state != nullptr && tokens_dev != nullptr,
                 "qwen4::sharded_add_generated_tokens: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    sharded_add_generated_tokens_kernel<<<grid, k_threads, 0, stream>>>(pen_state, vocab_loc,
                                                                        row_offset, tokens_dev,
                                                                        count);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_apply_penalties(float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                             const uint32_t* pen_state, const int32_t* draft_tokens,
                             const float* pen_cfg_dev, cudaStream_t stream) {
    if (rows <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(logits_shard != nullptr && pen_state != nullptr && pen_cfg_dev != nullptr &&
                     rows <= k_max_lane_m,
                 "qwen4::sharded_apply_penalties: invalid arguments");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(vocab_loc, k_threads));
    sharded_apply_penalties_kernel<<<grid, k_threads, 0, stream>>>(
        logits_shard, rows, vocab_loc, row_offset, pen_state, draft_tokens, pen_cfg_dev);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_verify_stats(const float* logits_shard, int rows, int vocab_loc, int32_t row_offset,
                          const int32_t* drafts_dev, int n_drafts, float inv_t,
                          ShardedVerifyStats* out_stats, cudaStream_t stream) {
    if (rows <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(logits_shard != nullptr && out_stats != nullptr && rows <= k_max_lane_m &&
                     is_aligned_16(logits_shard) && (vocab_loc & 3) == 0,
                 "qwen4::sharded_verify_stats: invalid arguments");
    sharded_verify_stats_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        logits_shard, vocab_loc, row_offset, drafts_dev, n_drafts, inv_t, out_stats);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_verify_decide(const ShardedVerifyStats* stats0, const ShardedVerifyStats* peer_stats,
                           int num_ranks, const int32_t* drafts_dev, const int32_t* count_dev,
                           int n_cap, int vocab, uint64_t seed, uint64_t u_counter,
                           ShardedRejectInfo* out_info, int32_t* out_accepted_dev,
                           cudaStream_t stream) {
    SEPPIA_CHECK(stats0 != nullptr && peer_stats != nullptr && out_info != nullptr &&
                     num_ranks >= 2 && num_ranks <= cuda::k_max_tp_ranks &&
                     (n_cap <= 0 || drafts_dev != nullptr),
                 "qwen4::sharded_verify_decide: invalid arguments");
    sharded_verify_decide_kernel<<<1, 1, 0, stream>>>(
        stats0, peer_stats, num_ranks - 1, drafts_dev, count_dev, n_cap, vocab,
        static_cast<unsigned long long>(seed), static_cast<unsigned long long>(u_counter), out_info,
        out_accepted_dev);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_gumbel_max(const float* logits_shard, int vocab_loc, int32_t row_offset,
                        const ShardedRejectInfo* reject_info_dev, int fixed_row, float inv_t,
                        uint64_t seed, uint64_t counter, ValId* out_best, cudaStream_t stream) {
    SEPPIA_CHECK(logits_shard != nullptr && out_best != nullptr && vocab_loc > 0 &&
                     is_aligned_16(logits_shard) && (vocab_loc & 3) == 0,
                 "qwen4::sharded_gumbel_max: invalid arguments");
    sharded_gumbel_max_kernel<<<1, 1024, 0, stream>>>(
        logits_shard, vocab_loc, row_offset, reject_info_dev, fixed_row, inv_t,
        static_cast<unsigned long long>(seed), static_cast<unsigned long long>(counter), out_best);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_verify_finalize_next(const ValId* best0, const ValId* peer_bests, int num_ranks,
                                  const ShardedRejectInfo* reject_info_dev, int32_t* out_next_dev,
                                  cudaStream_t stream) {
    SEPPIA_CHECK(best0 != nullptr && peer_bests != nullptr && out_next_dev != nullptr &&
                     num_ranks >= 2 && num_ranks <= cuda::k_max_tp_ranks,
                 "qwen4::sharded_verify_finalize_next: invalid arguments");
    sharded_verify_finalize_next_kernel<<<1, 1, 0, stream>>>(best0, peer_bests, num_ranks - 1,
                                                             reject_info_dev, out_next_dev);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_topk_from_logits(const float* logits_shard, int rows, int vocab_loc,
                              int32_t row_offset, int top_k, ValId* out_topk, cudaStream_t stream) {
    if (rows <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(logits_shard != nullptr && out_topk != nullptr && rows <= k_max_lane_m &&
                     top_k >= 1 && top_k <= k_sharded_topk_max && is_aligned_16(logits_shard) &&
                     (vocab_loc & 3) == 0,
                 "qwen4::sharded_topk_from_logits: invalid arguments");
    sharded_topk_from_logits_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        logits_shard, vocab_loc, row_offset, top_k, out_topk);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_topk_sample_step1(const ValId* local0, const ValId* peers, int num_ranks, int top_k,
                               float inv_t, float top_p, float log_min_p, uint64_t seed,
                               uint64_t counter, int32_t* out_token, cudaStream_t stream) {
    SEPPIA_CHECK(local0 != nullptr && peers != nullptr && out_token != nullptr && num_ranks >= 2 &&
                     num_ranks <= cuda::k_max_tp_ranks && top_k >= 1 &&
                     top_k <= k_sharded_topk_max && inv_t > 0.0f,
                 "qwen4::sharded_topk_sample_step1: invalid arguments");
    sharded_topk_sample_step1_kernel<<<1, 32, 0, stream>>>(
        local0, peers, num_ranks, top_k, inv_t, top_p, log_min_p,
        static_cast<unsigned long long>(seed), static_cast<unsigned long long>(counter), out_token);
    CUDA_CHECK(cudaGetLastError());
}

void sharded_topk_verify_decide(const ValId* local0, const ValId* peers, int num_ranks, int m,
                                int top_k, const int32_t* drafts_dev, const int32_t* count_dev,
                                int k_draft, int vocab, float inv_t, float top_p, float log_min_p,
                                uint64_t seed, uint64_t u_counter, uint64_t g_counter,
                                kernels::head::AcceptResult* out_accept, cudaStream_t stream) {
    SEPPIA_CHECK(local0 != nullptr && peers != nullptr && out_accept != nullptr && num_ranks >= 2 &&
                     num_ranks <= cuda::k_max_tp_ranks && m >= 1 && m <= k_max_lane_m &&
                     top_k >= 1 && top_k <= k_sharded_topk_max && k_draft >= 0 && k_draft < m &&
                     (k_draft == 0 || drafts_dev != nullptr) && vocab > 0 && inv_t > 0.0f,
                 "qwen4::sharded_topk_verify_decide: invalid arguments");
    sharded_topk_verify_decide_kernel<<<1, 32, 0, stream>>>(
        local0, peers, num_ranks, m, top_k, drafts_dev, count_dev, k_draft, vocab, inv_t, top_p,
        log_min_p, static_cast<unsigned long long>(seed), static_cast<unsigned long long>(u_counter),
        static_cast<unsigned long long>(g_counter), out_accept);
    CUDA_CHECK(cudaGetLastError());
}

void interleave_logit_shards(const float* shard0, const float* peer_shards, int num_ranks,
                             float* dst, int rows, int vocab_loc, cudaStream_t stream) {
    if (rows <= 0 || vocab_loc <= 0) return;
    SEPPIA_CHECK(shard0 != nullptr && peer_shards != nullptr && dst != nullptr && num_ranks >= 2 &&
                     num_ranks <= cuda::k_max_tp_ranks && (vocab_loc & 3) == 0 &&
                     is_aligned_16(shard0) && is_aligned_16(peer_shards) && is_aligned_16(dst),
                 "qwen4::interleave_logit_shards: requires 16B-aligned shards and vocab_loc % 4 == 0");
    const int vocab_loc4 = vocab_loc >> 2;
    const std::size_t total =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(vocab_loc4);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    interleave_logit_shards_vec4_kernel<<<grid, k_threads, 0, stream>>>(
        reinterpret_cast<const float4*>(shard0), reinterpret_cast<const float4*>(peer_shards),
        num_ranks, reinterpret_cast<float4*>(dst), rows, vocab_loc4);
    CUDA_CHECK(cudaGetLastError());
}

void pack_val_id(const float* vals, const int32_t* ids, ValId* out, int count, cudaStream_t stream,
                 int32_t id_offset) {
    if (count <= 0) return;
    SEPPIA_CHECK(vals != nullptr && ids != nullptr && out != nullptr,
                 "qwen4::pack_val_id: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    pack_val_id_kernel<<<grid, k_threads, 0, stream>>>(vals, ids, out, count, id_offset);
    CUDA_CHECK(cudaGetLastError());
}

void fill_empty_val_id(ValId* out, int count, cudaStream_t stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(out != nullptr, "qwen4::fill_empty_val_id: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(count, k_threads));
    fill_empty_val_id_kernel<<<grid, k_threads, 0, stream>>>(out, count);
    CUDA_CHECK(cudaGetLastError());
}

void pack_topk_chunks(const float* vals0, const int32_t* ids0, const ValId* peer_chunks,
                      int num_ranks, float* out_vals, int32_t* out_ids, int rows, int top_k,
                      cudaStream_t stream) {
    if (rows <= 0 || top_k <= 0) return;
    SEPPIA_CHECK(vals0 != nullptr && ids0 != nullptr && peer_chunks != nullptr &&
                     out_vals != nullptr && out_ids != nullptr && num_ranks >= 2 &&
                     num_ranks <= cuda::k_max_tp_ranks,
                 "qwen4::pack_topk_chunks: invalid arguments");
    const int total = rows * top_k;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    pack_topk_chunks_kernel<<<grid, k_threads, 0, stream>>>(vals0, ids0, peer_chunks, num_ranks,
                                                            out_vals, out_ids, rows, top_k);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int k_ple_uva_warps = 4;
constexpr int k_ple_uva_threads = k_ple_uva_warps * 32;

__device__ __forceinline__ uint64_t ple_hash_row_id(
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint32_t head_vocab,
    uint32_t head_offset, int ngram_size, int heads_per_ngram, int32_t eos, int32_t fallback_tok,
    const int32_t* __restrict__ tokens, const int32_t* __restrict__ prev_tokens,
    const int8_t* __restrict__ tree_parent, int tok_idx, int head) {
    const int n_prev = ngram_size - 1;
    const int target_n = (head / heads_per_ngram) + 2;
    const int32_t cur = tokens[tok_idx];
    const uint64_t c0 = static_cast<uint64_t>(
        cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok));
    uint64_t mixed = c0 * m0;
    bool cut = false;
    int node = tok_idx;
    int prev_back = 0;

    auto step = [&](int s, uint64_t mult) {
        if (s >= target_n) return;
        int32_t t = -1;
        if (!cut) {
            if (node >= 0) {
                if (tree_parent != nullptr) {
                    const int parent = static_cast<int>(tree_parent[node]);
                    node = (parent >= 0 && parent < node) ? parent : -1;
                } else {
                    --node;
                }
            }
            if (node >= 0) {
                t = tokens[node];
            } else {
                ++prev_back;
                const int pi = n_prev - prev_back;
                if (pi >= 0 && prev_tokens != nullptr) {
                    t = prev_tokens[pi];
                }
            }
        }
        int64_t cs = eos;
        if (cut || t < 0 || t == eos) {
            cut = true;
            cs = eos;
        } else {
            cs = static_cast<int64_t>(t);
        }
        mixed ^= static_cast<uint64_t>(cs) * mult;
    };

    static_assert(k_max_ple_ngram == 4);
    step(1, m1);
    step(2, m2);
    step(3, m3);
    return (mixed % static_cast<uint64_t>(head_vocab)) + static_cast<uint64_t>(head_offset);
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_hd128_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                    const int32_t* __restrict__ tokens_dev,
                                    const int32_t* __restrict__ prev_tokens_dev,
                                    const int8_t* __restrict__ tree_parent_dev, int tokens,
                                    __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();
    constexpr int k_row_bytes = 4 * k_block_bytes;
    constexpr int k_row_u32 = k_row_bytes / 4;
    static_assert(k_row_bytes % 4 == 0);

    __shared__ uint32_t s_vocab[k_max_ple_heads];
    __shared__ uint32_t s_offset[k_max_ple_heads];
    __shared__ uint32_t smem_rows[k_ple_uva_warps][k_row_u32];

    // Constant-indexed .param hoist into SMEM avoids ptxas spilling PleDeviceParams arrays to local memory (STL/LDL).
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < k_max_ple_heads; ++i) {
            s_vocab[i] = params.head_vocab_sizes[i];
            s_offset[i] = params.head_offsets[i];
        }
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params.multipliers[0], params.multipliers[1],
                                 params.multipliers[2], params.multipliers[3], s_vocab[head],
                                 s_offset[head], params.ngram_size, params.heads_per_ngram,
                                 params.eos_token_id, params.fallback_token_id, tokens_dev,
                                 prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);

    __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(row_linear) * std::size_t{128};
    if (row_id >= params.total_rows) {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    const auto* src_u32 = reinterpret_cast<const uint32_t*>(
        table_dev + row_id * static_cast<std::size_t>(k_row_bytes));
#pragma unroll
    for (int i = lane; i < k_row_u32; i += 32) {
        smem_rows[warp][i] = src_u32[i];
    }
    __syncwarp();

    const auto* raw = reinterpret_cast<const uint8_t*>(smem_rows[warp]);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        dst[blk * 32 + lane] =
            ple_dequant_elem<k_fmt>(raw + blk * k_block_bytes, lane, params.fp8_scale);
    }
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_generic_kernel(const uint8_t* __restrict__ table_dev, PleDeviceParams params,
                                      const int32_t* __restrict__ tokens_dev,
                                      const int32_t* __restrict__ prev_tokens_dev,
                                      const int8_t* __restrict__ tree_parent_dev, int tokens,
                                      __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();

    __shared__ uint32_t s_vocab[k_max_ple_heads];
    __shared__ uint32_t s_offset[k_max_ple_heads];
    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];

    // Constant-indexed .param hoist into SMEM avoids ptxas spilling PleDeviceParams arrays to local memory (STL/LDL).
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < k_max_ple_heads; ++i) {
            s_vocab[i] = params.head_vocab_sizes[i];
            s_offset[i] = params.head_offsets[i];
        }
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = tokens * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int tok_idx = row_linear / params.n_heads;
    const int head = row_linear - tok_idx * params.n_heads;

    uint64_t row_id = 0;
    if (lane == 0) {
        row_id = ple_hash_row_id(params.multipliers[0], params.multipliers[1],
                                 params.multipliers[2], params.multipliers[3], s_vocab[head],
                                 s_offset[head], params.ngram_size, params.heads_per_ngram,
                                 params.eos_token_id, params.fallback_token_id, tokens_dev,
                                 prev_tokens_dev, tree_parent_dev, tok_idx, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);

    const int n_blocks = params.head_dim >> 5;
    __nv_bfloat16* dst =
        out_bf16 + static_cast<std::size_t>(row_linear) * static_cast<std::size_t>(params.head_dim);
    if (row_id >= params.total_rows) {
        for (int blk = 0; blk < n_blocks; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    const std::size_t row_bytes =
        static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(k_block_bytes);
    const uint8_t* src_row = table_dev + row_id * row_bytes;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* src_blk = src_row + static_cast<std::size_t>(blk) * k_block_bytes;
#pragma unroll
        for (int i = lane; i < k_block_bytes; i += 32) smem_blk[warp][i] = src_blk[i];
        __syncwarp();
        dst[blk * 32 + lane] = ple_dequant_elem<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_slots_hd128_kernel(
    const uint8_t* __restrict__ table_dev, PleDeviceParams params,
    const int32_t* __restrict__ tokens_dev, const int32_t* __restrict__ prev_tokens_dev,
    int prev_stride_elems, const Qwen4BatchLaneDesc* __restrict__ lanes_dev, int b_bucket,
    int m_stride, __nv_bfloat16* __restrict__ out_bf16, bool index_prev_by_phys_slot,
    const int8_t* __restrict__ lane_tree_parents_dev, int tree_stride_elems) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();
    constexpr int k_row_bytes = 4 * k_block_bytes;
    constexpr int k_row_u32 = k_row_bytes / 4;
    static_assert(k_row_bytes % 4 == 0);

    __shared__ uint32_t s_vocab[k_max_ple_heads];
    __shared__ uint32_t s_offset[k_max_ple_heads];
    __shared__ uint32_t smem_rows[k_ple_uva_warps][k_row_u32];

    // Constant-indexed .param hoist into SMEM avoids ptxas spilling PleDeviceParams arrays to local memory (STL/LDL).
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < k_max_ple_heads; ++i) {
            s_vocab[i] = params.head_vocab_sizes[i];
            s_offset[i] = params.head_offsets[i];
        }
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = b_bucket * m_stride * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int row_idx = row_linear / params.n_heads;
    const int head = row_linear - row_idx * params.n_heads;
    const int b = row_idx / m_stride;
    const int m = row_idx - b * m_stride;
    const Qwen4BatchLaneDesc ldesc = lanes_dev[b];
    __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(row_linear) * std::size_t{128};
    if (ldesc.active == 0 || m >= ldesc.m_valid) {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    uint64_t row_id = 0;
    if (lane == 0) {
        const int prev_idx = index_prev_by_phys_slot ? ldesc.phys_slot : b;
        const int32_t* const prev =
            (prev_tokens_dev != nullptr && prev_idx >= 0)
                ? (prev_tokens_dev +
                   static_cast<std::size_t>(prev_idx) * static_cast<std::size_t>(prev_stride_elems))
                : nullptr;
        const int8_t* const tree_parent =
            lane_tree_parents_dev != nullptr
                ? (lane_tree_parents_dev +
                   static_cast<std::size_t>(b) * static_cast<std::size_t>(tree_stride_elems))
                : nullptr;
        const int32_t* const lane_tokens =
            tokens_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
        row_id = ple_hash_row_id(params.multipliers[0], params.multipliers[1],
                                 params.multipliers[2], params.multipliers[3], s_vocab[head],
                                 s_offset[head], params.ngram_size, params.heads_per_ngram,
                                 params.eos_token_id, params.fallback_token_id, lane_tokens, prev,
                                 tree_parent, m, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) {
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    const auto* src_u32 = reinterpret_cast<const uint32_t*>(
        table_dev + row_id * static_cast<std::size_t>(k_row_bytes));
#pragma unroll
    for (int i = lane; i < k_row_u32; i += 32) {
        smem_rows[warp][i] = src_u32[i];
    }
    __syncwarp();

    const auto* raw = reinterpret_cast<const uint8_t*>(smem_rows[warp]);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        dst[blk * 32 + lane] =
            ple_dequant_elem<k_fmt>(raw + blk * k_block_bytes, lane, params.fp8_scale);
    }
}

template <weights::Storage k_fmt>
__global__ void __launch_bounds__(k_ple_uva_threads)
ple_uva_gather_dequant_slots_generic_kernel(
    const uint8_t* __restrict__ table_dev, PleDeviceParams params,
    const int32_t* __restrict__ tokens_dev, const int32_t* __restrict__ prev_tokens_dev,
    int prev_stride_elems, const Qwen4BatchLaneDesc* __restrict__ lanes_dev, int b_bucket,
    int m_stride, __nv_bfloat16* __restrict__ out_bf16, bool index_prev_by_phys_slot,
    const int8_t* __restrict__ lane_tree_parents_dev, int tree_stride_elems) {
    constexpr int k_block_bytes = ple_block_bytes<k_fmt>();

    __shared__ uint32_t s_vocab[k_max_ple_heads];
    __shared__ uint32_t s_offset[k_max_ple_heads];
    __shared__ uint8_t smem_blk[k_ple_uva_warps][k_block_bytes];

    // Constant-indexed .param hoist into SMEM avoids ptxas spilling PleDeviceParams arrays to local memory (STL/LDL).
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < k_max_ple_heads; ++i) {
            s_vocab[i] = params.head_vocab_sizes[i];
            s_offset[i] = params.head_offsets[i];
        }
    }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_linear = static_cast<int>(blockIdx.x) * k_ple_uva_warps + warp;
    const int total_out_rows = b_bucket * m_stride * params.n_heads;
    if (row_linear >= total_out_rows) return;

    const int row_idx = row_linear / params.n_heads;
    const int head = row_linear - row_idx * params.n_heads;
    const int b = row_idx / m_stride;
    const int m = row_idx - b * m_stride;
    const Qwen4BatchLaneDesc ldesc = lanes_dev[b];
    const int n_blocks = params.head_dim >> 5;
    __nv_bfloat16* dst =
        out_bf16 + static_cast<std::size_t>(row_linear) * static_cast<std::size_t>(params.head_dim);
    if (ldesc.active == 0 || m >= ldesc.m_valid) {
        for (int blk = 0; blk < n_blocks; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    uint64_t row_id = 0;
    if (lane == 0) {
        const int prev_idx = index_prev_by_phys_slot ? ldesc.phys_slot : b;
        const int32_t* const prev =
            (prev_tokens_dev != nullptr && prev_idx >= 0)
                ? (prev_tokens_dev +
                   static_cast<std::size_t>(prev_idx) * static_cast<std::size_t>(prev_stride_elems))
                : nullptr;
        const int8_t* const tree_parent =
            lane_tree_parents_dev != nullptr
                ? (lane_tree_parents_dev +
                   static_cast<std::size_t>(b) * static_cast<std::size_t>(tree_stride_elems))
                : nullptr;
        const int32_t* const lane_tokens =
            tokens_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
        row_id = ple_hash_row_id(params.multipliers[0], params.multipliers[1],
                                 params.multipliers[2], params.multipliers[3], s_vocab[head],
                                 s_offset[head], params.ngram_size, params.heads_per_ngram,
                                 params.eos_token_id, params.fallback_token_id, lane_tokens, prev,
                                 tree_parent, m, head);
    }
    const uint32_t row_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id), 0);
    const uint32_t row_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(row_id >> 32), 0);
    row_id = (static_cast<uint64_t>(row_hi) << 32) | static_cast<uint64_t>(row_lo);
    if (row_id >= params.total_rows) {
        for (int blk = 0; blk < n_blocks; ++blk) dst[blk * 32 + lane] = __float2bfloat16_rn(0.0f);
        return;
    }

    const std::size_t row_bytes =
        static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(k_block_bytes);
    const uint8_t* src_row = table_dev + row_id * row_bytes;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* src_blk = src_row + static_cast<std::size_t>(blk) * k_block_bytes;
#pragma unroll
        for (int i = lane; i < k_block_bytes; i += 32) smem_blk[warp][i] = src_blk[i];
        __syncwarp();
        dst[blk * 32 + lane] = ple_dequant_elem<k_fmt>(smem_blk[warp], lane, params.fp8_scale);
        __syncwarp();
    }
}

void validate_ple_device_params(weights::Storage storage, const PleDeviceParams& params,
                                const char* op) {
    SEPPIA_CHECK(params.ngram_size >= 2 && params.ngram_size <= k_max_ple_ngram &&
                     params.heads_per_ngram > 0 && params.n_heads > 0 &&
                     params.n_heads <= k_max_ple_heads &&
                     params.n_heads == (params.ngram_size - 1) * params.heads_per_ngram &&
                     params.head_dim > 0 && (params.head_dim % 32) == 0 && params.total_rows > 0,
                 std::string(op) + ": invalid PleDeviceParams");
    for (int h = 0; h < params.n_heads; ++h) {
        SEPPIA_CHECK(params.head_vocab_sizes[h] > 0, std::string(op) + ": zero head_vocab_size");
    }
    if (storage == weights::Storage::fp8_e4m3) {
        SEPPIA_CHECK(std::isfinite(params.fp8_scale) && params.fp8_scale > 0.0f,
                     std::string(op) + ": invalid fp8_scale");
    }
}

struct PleUvaLauncher {
    const uint8_t* table_u8;
    const PleDeviceParams& params;
    const int32_t* tokens_dev;
    const int32_t* prev_tokens_dev;
    const int8_t* tree_parent_dev;
    int tokens;
    __nv_bfloat16* out_bf16;
    cudaStream_t stream;

    template <weights::Storage k_fmt>
    void operator()() const {
        const int total_out_rows = tokens * params.n_heads;
        const unsigned grid =
            static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps));
        if (params.head_dim == 128 && (reinterpret_cast<std::uintptr_t>(table_u8) & 3u) == 0u) {
            ple_uva_gather_dequant_hd128_kernel<k_fmt><<<grid, k_ple_uva_threads, 0, stream>>>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16);
        } else {
            ple_uva_gather_dequant_generic_kernel<k_fmt><<<grid, k_ple_uva_threads, 0, stream>>>(
                table_u8, params, tokens_dev, prev_tokens_dev, tree_parent_dev, tokens, out_bf16);
        }
        CUDA_CHECK(cudaGetLastError());
    }
};

struct PleUvaSlotsLauncher {
    const uint8_t* table_u8;
    const PleDeviceParams& params;
    const int32_t* tokens_dev;
    const int32_t* prev_tokens_dev;
    int prev_stride_elems;
    const Qwen4BatchLaneDesc* lanes_dev;
    int b_bucket;
    int m_stride;
    __nv_bfloat16* out_bf16;
    bool index_prev_by_phys_slot;
    const int8_t* lane_tree_parents_dev;
    int tree_stride_elems;
    cudaStream_t stream;

    template <weights::Storage k_fmt>
    void operator()() const {
        const int total_out_rows = b_bucket * m_stride * params.n_heads;
        const unsigned grid =
            static_cast<unsigned>(math::ceil_div(total_out_rows, k_ple_uva_warps));
        if (params.head_dim == 128 && (reinterpret_cast<std::uintptr_t>(table_u8) & 3u) == 0u) {
            ple_uva_gather_dequant_slots_hd128_kernel<k_fmt>
                <<<grid, k_ple_uva_threads, 0, stream>>>(
                    table_u8, params, tokens_dev, prev_tokens_dev, prev_stride_elems, lanes_dev,
                    b_bucket, m_stride, out_bf16, index_prev_by_phys_slot, lane_tree_parents_dev,
                    tree_stride_elems);
        } else {
            ple_uva_gather_dequant_slots_generic_kernel<k_fmt>
                <<<grid, k_ple_uva_threads, 0, stream>>>(
                    table_u8, params, tokens_dev, prev_tokens_dev, prev_stride_elems, lanes_dev,
                    b_bucket, m_stride, out_bf16, index_prev_by_phys_slot, lane_tree_parents_dev,
                    tree_stride_elems);
        }
        CUDA_CHECK(cudaGetLastError());
    }
};

void assign_reason(std::string* out_reason, const char* msg) noexcept {
    if (out_reason == nullptr || msg == nullptr) return;
    try {
        *out_reason = msg;
    } catch (...) {
    }
}

void assign_cuda_reason(std::string* out_reason, const char* prefix, cudaError_t err) noexcept {
    if (out_reason == nullptr) return;
    try {
        *out_reason = std::string(prefix) + ": " + cudaGetErrorName(err);
    } catch (...) {
    }
}

bool cuda_register_ple_uva_readonly(void* aligned_base, std::size_t aligned_bytes,
                                    std::size_t headroom_bytes, void** out_dev_base,
                                    std::string* out_reason) noexcept {
    if (aligned_base == nullptr || aligned_bytes == 0 || out_dev_base == nullptr) {
        assign_reason(out_reason, "invalid aligned UVA region");
        return false;
    }

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        assign_cuda_reason(out_reason, "cudaGetDevice failed", err);
        return false;
    }

    int can_map = 0;
    err = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
    if (err != cudaSuccess || can_map == 0) {
        (void)cudaGetLastError();
        assign_reason(out_reason, "device does not support mapped host memory");
        return false;
    }

    int ro_supported = 0;
    err = cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported, dev);
    if (err != cudaSuccess || ro_supported == 0) {
        (void)cudaGetLastError();
        assign_reason(out_reason, "device/driver does not support cudaHostRegisterReadOnly");
        return false;
    }

    const std::size_t total_ram = os::ram_total_bytes();
    const std::size_t avail_ram = os::ram_available_bytes();
    const std::size_t eff_headroom =
        headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes();
    const std::size_t pin_budget = os::host_pin_limit_bytes();
    if (aligned_bytes > pin_budget) {
        assign_reason(out_reason, "exceeds host pin budget");
        return false;
    }
    if (total_ram > 0 && (aligned_bytes > avail_ram || eff_headroom > avail_ram - aligned_bytes)) {
        assign_reason(out_reason, "insufficient available host RAM headroom");
        return false;
    }

    const unsigned int ro_mapped_portable =
        cudaHostRegisterReadOnly | cudaHostRegisterMapped | cudaHostRegisterPortable;
    err = cudaHostRegister(aligned_base, aligned_bytes, ro_mapped_portable);
    if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        err = cudaHostRegister(aligned_base, aligned_bytes,
                               cudaHostRegisterReadOnly | cudaHostRegisterMapped);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        assign_cuda_reason(out_reason, "cudaHostRegister(ReadOnly|Mapped) failed", err);
        return false;
    }

    void* dev_base = nullptr;
    err = cudaHostGetDevicePointer(&dev_base, aligned_base, 0);
    if (err != cudaSuccess || dev_base == nullptr) {
        (void)cudaGetLastError();
        (void)cudaHostUnregister(aligned_base);
        if (err != cudaSuccess) {
            assign_cuda_reason(out_reason, "cudaHostGetDevicePointer failed", err);
        } else {
            assign_reason(out_reason, "cudaHostGetDevicePointer returned null");
        }
        return false;
    }

    *out_dev_base = dev_base;
    return true;
}

bool cuda_register_ple_uva_shared_rw(void* aligned_base, std::size_t aligned_bytes,
                                     std::size_t headroom_bytes, bool already_resident,
                                     void** out_dev_base, std::string* out_reason) noexcept {
    if (aligned_base == nullptr || aligned_bytes == 0 || out_dev_base == nullptr) {
        assign_reason(out_reason, "invalid aligned shared UVA region");
        return false;
    }

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        assign_cuda_reason(out_reason, "cudaGetDevice failed", err);
        return false;
    }

    int can_map = 0;
    err = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev);
    if (err != cudaSuccess || can_map == 0) {
        (void)cudaGetLastError();
        assign_reason(out_reason, "device does not support mapped host memory");
        return false;
    }

    (void)already_resident;
    const std::size_t total_ram = os::ram_total_bytes();
    const std::size_t avail_ram = os::ram_available_bytes();
    const std::size_t eff_headroom =
        headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes();
    const std::size_t pin_budget = os::host_pin_limit_bytes();
    if (aligned_bytes > pin_budget) {
        assign_reason(out_reason, "exceeds host pin budget");
        return false;
    }
    if (total_ram > 0 && avail_ram < eff_headroom) {
        assign_reason(out_reason, "insufficient available host RAM headroom");
        return false;
    }

    err = cudaHostRegister(aligned_base, aligned_bytes,
                           cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        err = cudaHostRegister(aligned_base, aligned_bytes, cudaHostRegisterMapped);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        assign_cuda_reason(out_reason, "cudaHostRegister(Mapped) failed", err);
        return false;
    }

    void* dev_base = nullptr;
    err = cudaHostGetDevicePointer(&dev_base, aligned_base, 0);
    if (err != cudaSuccess || dev_base == nullptr) {
        (void)cudaGetLastError();
        (void)cudaHostUnregister(aligned_base);
        if (err != cudaSuccess) {
            assign_cuda_reason(out_reason, "cudaHostGetDevicePointer failed", err);
        } else {
            assign_reason(out_reason, "cudaHostGetDevicePointer returned null");
        }
        return false;
    }

    *out_dev_base = dev_base;
    return true;
}

void cuda_unregister_ple_uva(void* aligned_base) noexcept {
    if (aligned_base != nullptr) {
        (void)cudaHostUnregister(aligned_base);
        (void)cudaGetLastError();
    }
}

const PleUvaBackend k_ple_uva_cuda_backend{
    &cuda_register_ple_uva_readonly,
    &cuda_register_ple_uva_shared_rw,
    &cuda_unregister_ple_uva,
};

const bool k_ple_uva_backend_registered =
    register_default_ple_uva_backend(k_ple_uva_cuda_backend);

}  // namespace

const PleUvaBackend& ple_uva_cuda_backend() noexcept {
    (void)k_ple_uva_backend_registered;
    return k_ple_uva_cuda_backend;
}

bool enable_ple_uva(PleHostTable& table, bool allow, std::size_t headroom_bytes) noexcept {
    return table.enable_uva(allow, headroom_bytes, &ple_uva_cuda_backend());
}

void ple_uva_gather_dequant(weights::Storage storage, const void* table_dev,
                            const PleDeviceParams& params, const int32_t* tokens_dev,
                            const int32_t* prev_tokens_dev, const int8_t* tree_parent_dev,
                            int tokens, __nv_bfloat16* out_bf16, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(table_dev != nullptr && tokens_dev != nullptr && out_bf16 != nullptr,
                 "qwen4::ple_uva_gather_dequant: null pointer");
    validate_ple_device_params(storage, params, "qwen4::ple_uva_gather_dequant");
    const bool dispatched = dispatch_ple_uva_storage(
        storage, PleUvaLauncher{static_cast<const uint8_t*>(table_dev), params, tokens_dev,
                                prev_tokens_dev, tree_parent_dev, tokens, out_bf16, stream});
    SEPPIA_CHECK(dispatched, "qwen4::ple_uva_gather_dequant: unsupported PLE storage");
}

void ple_uva_gather_dequant_slots(weights::Storage storage, const void* table_dev,
                                  const PleDeviceParams& params, const int32_t* tokens_dev,
                                  const int32_t* prev_tokens_dev, int prev_stride_elems,
                                  const Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                                  __nv_bfloat16* out_bf16, cudaStream_t stream,
                                  bool index_prev_by_phys_slot,
                                  const int8_t* lane_tree_parents_dev, int tree_stride_elems) {
    if (b_bucket <= 0 || m_stride <= 0) return;
    SEPPIA_CHECK(table_dev != nullptr && tokens_dev != nullptr && lanes_dev != nullptr &&
                     out_bf16 != nullptr,
                 "qwen4::ple_uva_gather_dequant_slots: null pointer");
    validate_ple_device_params(storage, params, "qwen4::ple_uva_gather_dequant_slots");
    SEPPIA_CHECK(prev_tokens_dev == nullptr || prev_stride_elems >= params.ngram_size - 1,
                 "qwen4::ple_uva_gather_dequant_slots: prev_stride_elems too small");
    SEPPIA_CHECK(lane_tree_parents_dev == nullptr || tree_stride_elems >= m_stride,
                 "qwen4::ple_uva_gather_dequant_slots: tree_stride_elems too small");
    const bool dispatched = dispatch_ple_uva_storage(
        storage,
        PleUvaSlotsLauncher{static_cast<const uint8_t*>(table_dev), params, tokens_dev,
                            prev_tokens_dev, prev_stride_elems, lanes_dev, b_bucket, m_stride,
                            out_bf16, index_prev_by_phys_slot, lane_tree_parents_dev,
                            tree_stride_elems, stream});
    SEPPIA_CHECK(dispatched, "qwen4::ple_uva_gather_dequant_slots: unsupported PLE storage");
}

namespace {

__global__ void __launch_bounds__(k_threads)
copy_strided_bf16_vec8_kernel(const uint4* __restrict__ src, int src_stride8,
                              uint4* __restrict__ dst, int dst_stride8, int rows, int cols8) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols8);
    if (idx >= total) return;
    const std::size_t r = idx / static_cast<std::size_t>(cols8);
    const std::size_t c = idx - r * static_cast<std::size_t>(cols8);
    dst[r * static_cast<std::size_t>(dst_stride8) + c] =
        src[r * static_cast<std::size_t>(src_stride8) + c];
}

__global__ void __launch_bounds__(k_threads)
copy_strided_bf16_scalar_kernel(const __nv_bfloat16* __restrict__ src, int src_row_stride,
                                __nv_bfloat16* __restrict__ dst, int dst_row_stride, int rows,
                                int cols) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (idx >= total) return;
    const std::size_t r = idx / static_cast<std::size_t>(cols);
    const std::size_t c = idx - r * static_cast<std::size_t>(cols);
    dst[r * static_cast<std::size_t>(dst_row_stride) + c] =
        src[r * static_cast<std::size_t>(src_row_stride) + c];
}

__global__ void __launch_bounds__(k_threads)
zero_inactive_rows_bf16_kernel(__nv_bfloat16* __restrict__ rows_bf16,
                               const Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                               int cols, bool vec8) {
    const int row = static_cast<int>(blockIdx.x);
    const int b = row / m_stride;
    const int m = row - b * m_stride;
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (lane.active != 0 && lane.phys_slot >= 0 && m < lane.m_valid) return;

    __nv_bfloat16* dst = rows_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
    const int tid = static_cast<int>(threadIdx.x);
    if (vec8) {
        auto* dst4 = reinterpret_cast<uint4*>(dst);
        const int n4 = cols >> 3;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < n4; i += k_threads) dst4[i] = z;
    } else {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int i = tid; i < cols; i += k_threads) dst[i] = z;
    }
}

__global__ void __launch_bounds__(32)
apply_solo_step_args_kernel(const SoloStepArgs* __restrict__ args, int64_t* __restrict__ dev_pos,
                            int32_t* __restrict__ dev_ple_prev, int ple_prev_cap) {
    if (threadIdx.x != 0) return;
    if (dev_pos != nullptr) {
        dev_pos[0] = args->verify_pos[0];
        dev_pos[1] = args->verify_pos[1];
    }
    if (dev_ple_prev != nullptr && ple_prev_cap > 0) {
        const int n = min(max(args->ple_prev_count, 0), min(ple_prev_cap, k_max_ple_ngram));
        for (int i = 0; i < n; ++i) {
            dev_ple_prev[i] = args->ple_prev[i];
        }
    }
}

__device__ __forceinline__ int ple_tree_step_parent(const int8_t* __restrict__ tree_parents,
                                                    int node) {
    if (node < 0) return node - 1;
    if (tree_parents == nullptr) return node - 1;
    const int p = static_cast<int>(tree_parents[node]);
    return (p >= 0 && p < node) ? p : -1;
}

__device__ __forceinline__ void fill_ple_tree_ancestors(const int8_t* __restrict__ tree_parents,
                                                        int nt,
                                                        int8_t (&s_anc)[k_qwen4_max_tree_nodes][3]) {
    for (int t = 0; t < nt; ++t) {
        int cur = t;
        for (int s = 0; s < 3; ++s) cur = ple_tree_step_parent(tree_parents, cur);
        s_anc[t][2] = static_cast<int8_t>(max(-9, min(t - 1, cur)));
        for (int s = 0; s < 3; ++s) cur = ple_tree_step_parent(tree_parents, cur);
        s_anc[t][1] = static_cast<int8_t>(max(-9, min(t - 1, cur)));
        for (int s = 0; s < 3; ++s) cur = ple_tree_step_parent(tree_parents, cur);
        s_anc[t][0] = static_cast<int8_t>(max(-9, min(t - 1, cur)));
    }
}

__device__ __forceinline__ float select_slot9(int idx, float o0, float o1, float o2, float o3,
                                              float o4, float o5, float o6, float o7, float o8) {
    switch (idx) {
        case 0: return o0;
        case 1: return o1;
        case 2: return o2;
        case 3: return o3;
        case 4: return o4;
        case 5: return o5;
        case 6: return o6;
        case 7: return o7;
        default: return o8;
    }
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_tree_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                  const __nv_bfloat16* __restrict__ gated_val,
                                  const float* __restrict__ conv_w,
                                  const float* __restrict__ state_in,
                                  __nv_bfloat16* __restrict__ hc_state,
                                  __nv_bfloat16* __restrict__ conv_in_stash,
                                  const int8_t* __restrict__ tree_parents, int tokens,
                                  int channels) {
    __shared__ float s_hist[9 + k_qwen4_max_tree_nodes][k_threads];
    __shared__ int8_t s_anc[k_qwen4_max_tree_nodes][3];

    const int tx = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * k_threads + tx;
    const int nt = min(tokens, k_qwen4_max_tree_nodes);
    if (tx == 0) fill_ple_tree_ancestors(tree_parents, nt, s_anc);
    __syncthreads();
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

#pragma unroll
    for (int i = 0; i < 9; ++i) {
        s_hist[i][tx] = state_in != nullptr ? state_in[static_cast<std::size_t>(i) * C + c] : 0.0f;
    }

    for (int t = 0; t < nt; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        s_hist[9 + t][tx] = xt;
        const float a0 = s_hist[static_cast<int>(s_anc[t][0]) + 9][tx];
        const float a1 = s_hist[static_cast<int>(s_anc[t][1]) + 9][tx];
        const float a2 = s_hist[static_cast<int>(s_anc[t][2]) + 9][tx];
        const float acc = fmaf(w3, xt, fmaf(w2, a2, fmaf(w1, a1, w0 * a0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));
    }
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_commit_tree_kernel(const __nv_bfloat16* __restrict__ conv_in_stash,
                                         float* __restrict__ state, int channels,
                                         const int32_t* __restrict__ path_nodes, int path_len,
                                         const int32_t* __restrict__ path_len_dev, int max_nodes) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int raw_len = path_len_dev != nullptr ? *path_len_dev : path_len;
    const int acc = min(max(raw_len, 0), min(max_nodes, k_qwen4_max_tree_nodes));
    if (acc <= 0) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float o0 = state[0 * C + c];
    const float o1 = state[1 * C + c];
    const float o2 = state[2 * C + c];
    const float o3 = state[3 * C + c];
    const float o4 = state[4 * C + c];
    const float o5 = state[5 * C + c];
    const float o6 = state[6 * C + c];
    const float o7 = state[7 * C + c];
    const float o8 = state[8 * C + c];

    auto resolve = [&](int j) -> float {
        const int src_i = acc - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int src_dt = path_nodes != nullptr ? path_nodes[src_i] : src_i;
        if (src_dt < 0 || src_dt >= max_nodes) return 0.0f;
        return __bfloat162float(conv_in_stash[static_cast<std::size_t>(src_dt) * C + c]);
    };

#pragma unroll
    for (int j = 0; j < 9; ++j) {
        state[static_cast<std::size_t>(j) * C + c] = resolve(j);
    }
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_tree_batched_kernel(const __nv_bfloat16* __restrict__ x_norm,
                                          const __nv_bfloat16* __restrict__ gated_val,
                                          const float* __restrict__ conv_w,
                                          float* const* __restrict__ slot_states,
                                          __nv_bfloat16* __restrict__ hc_state,
                                          __nv_bfloat16* __restrict__ conv_in_stash,
                                          const Qwen4BatchLaneDesc* __restrict__ lanes,
                                          const int8_t* __restrict__ lane_tree_parents,
                                          int tree_stride, int m_stride, int channels,
                                          std::size_t state_offset_elems) {
    __shared__ float s_hist[9 + k_qwen4_max_tree_nodes][k_threads];
    __shared__ int8_t s_anc[k_qwen4_max_tree_nodes][3];

    const int tx = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * k_threads + tx;
    const int b = static_cast<int>(blockIdx.z);
    const std::size_t C = static_cast<std::size_t>(channels);
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) {
        if (c < channels) {
            for (int t = 0; t < m_stride; ++t) {
                hc_state[(lane_row0 + static_cast<std::size_t>(t)) * C + c] =
                    __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const int eff_valid =
        min(lane.m_valid <= 0 ? 0 : (lane.m_valid < m_stride ? lane.m_valid : m_stride),
            k_qwen4_max_tree_nodes);
    const int8_t* const tree_parents =
        lane_tree_parents != nullptr
            ? (lane_tree_parents +
               static_cast<std::size_t>(b) * static_cast<std::size_t>(tree_stride))
            : nullptr;
    if (tx == 0) fill_ple_tree_ancestors(tree_parents, eff_valid, s_anc);
    __syncthreads();
    if (c >= channels) return;

    const float* const state = slot_states[lane.phys_slot] + state_offset_elems;
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

#pragma unroll
    for (int i = 0; i < 9; ++i) s_hist[i][tx] = state[static_cast<std::size_t>(i) * C + c];

    for (int t = 0; t < eff_valid; ++t) {
        const std::size_t off = (lane_row0 + static_cast<std::size_t>(t)) * C + c;
        const __nv_bfloat16 x_raw = x_norm[off];
        if (conv_in_stash != nullptr) conv_in_stash[off] = x_raw;
        const float xt = __bfloat162float(x_raw);
        s_hist[9 + t][tx] = xt;
        const float a0 = s_hist[static_cast<int>(s_anc[t][0]) + 9][tx];
        const float a1 = s_hist[static_cast<int>(s_anc[t][1]) + 9][tx];
        const float a2 = s_hist[static_cast<int>(s_anc[t][2]) + 9][tx];
        const float acc = fmaf(w3, xt, fmaf(w2, a2, fmaf(w1, a1, w0 * a0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));
    }

    for (int t = eff_valid; t < m_stride; ++t) {
        hc_state[(lane_row0 + static_cast<std::size_t>(t)) * C + c] = __float2bfloat16_rn(0.0f);
    }
}

__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_commit_tree_batched_kernel(
    const __nv_bfloat16* __restrict__ conv_in_stash, float* const* __restrict__ slot_states,
    const Qwen4BatchLaneDesc* __restrict__ lanes, const int32_t* __restrict__ lane_path_nodes,
    int path_stride, const int32_t* __restrict__ lane_path_len, int m_stride, int channels,
    std::size_t state_offset_elems) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int raw_len =
        lane_path_len != nullptr ? lane_path_len[b] : (lane.accepted_idx >= 0 ? lane.accepted_idx + 1 : 0);
    const int cap = min(min(m_stride, path_stride), k_qwen4_max_tree_nodes);
    const int acc = min(max(raw_len, 0), cap);
    if (acc <= 0) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const std::size_t lane_row0 =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    float* const state = slot_states[lane.phys_slot] + state_offset_elems;
    const int32_t* const path_nodes =
        lane_path_nodes != nullptr
            ? (lane_path_nodes +
               static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride))
            : nullptr;

    const float o0 = state[0 * C + c];
    const float o1 = state[1 * C + c];
    const float o2 = state[2 * C + c];
    const float o3 = state[3 * C + c];
    const float o4 = state[4 * C + c];
    const float o5 = state[5 * C + c];
    const float o6 = state[6 * C + c];
    const float o7 = state[7 * C + c];
    const float o8 = state[8 * C + c];

    auto resolve = [&](int j) -> float {
        const int src_i = acc - 9 + j;
        if (src_i < 0) return select_slot9(src_i + 9, o0, o1, o2, o3, o4, o5, o6, o7, o8);
        const int src_dt = path_nodes != nullptr ? path_nodes[src_i] : src_i;
        if (src_dt < 0 || src_dt >= m_stride) return 0.0f;
        return __bfloat162float(
            conv_in_stash[(lane_row0 + static_cast<std::size_t>(src_dt)) * C + c]);
    };

#pragma unroll
    for (int j = 0; j < 9; ++j) {
        state[static_cast<std::size_t>(j) * C + c] = resolve(j);
    }
}

template <class ElemT>
__global__ void __launch_bounds__(k_threads)
gather_tree_taps_kernel(const ElemT* __restrict__ src_taps, ElemT* __restrict__ dst_taps,
                        const int32_t* __restrict__ path_nodes, int max_path_len,
                        const int32_t* __restrict__ path_len_dev, int row_elems) {
    const int step = static_cast<int>(blockIdx.y);
    const int len = path_len_dev != nullptr ? min(max(*path_len_dev, 0), max_path_len) : max_path_len;
    if (step >= len) return;
    const int node = path_nodes != nullptr ? path_nodes[step] : step;
    if (node < 0) return;

    const int e = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (e >= row_elems) return;
    dst_taps[static_cast<std::size_t>(step) * static_cast<std::size_t>(row_elems) + e] =
        src_taps[static_cast<std::size_t>(node) * static_cast<std::size_t>(row_elems) + e];
}

template <class ElemT>
__global__ void __launch_bounds__(k_threads)
gather_tree_taps_batched_kernel(const ElemT* __restrict__ src_taps, ElemT* __restrict__ dst_taps,
                                const Qwen4BatchLaneDesc* __restrict__ lanes,
                                const int32_t* __restrict__ lane_path_nodes, int path_stride,
                                const int32_t* __restrict__ lane_path_len, int m_stride,
                                int max_path_len, int row_elems) {
    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int step = static_cast<int>(blockIdx.y);
    const int raw_len =
        lane_path_len != nullptr ? lane_path_len[b] : (lane.accepted_idx >= 0 ? lane.accepted_idx + 1 : 0);
    const int len = min(max(raw_len, 0), min(max_path_len, path_stride));
    if (step >= len) return;

    const int node =
        lane_path_nodes != nullptr
            ? lane_path_nodes[static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride) +
                              static_cast<std::size_t>(step)]
            : step;
    if (node < 0 || node >= m_stride) return;

    const int e = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (e >= row_elems) return;
    const std::size_t src_row =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride) +
        static_cast<std::size_t>(node);
    const std::size_t dst_row =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(max_path_len) +
        static_cast<std::size_t>(step);
    dst_taps[dst_row * static_cast<std::size_t>(row_elems) + e] =
        src_taps[src_row * static_cast<std::size_t>(row_elems) + e];
}

__global__ void __launch_bounds__(k_threads)
commit_snap_states_tree_kernel(const SnapCopyDesc* __restrict__ descs,
                               const int32_t* __restrict__ path_nodes,
                               const int32_t* __restrict__ path_len_dev, int max_nodes) {
    const int len = min(max(*path_len_dev, 0), max_nodes);
    if (len <= 0) return;
    const int idx = path_nodes != nullptr ? path_nodes[len - 1] : (len - 1);
    if (idx < 0 || idx >= max_nodes) return;

    const SnapCopyDesc desc = descs[blockIdx.y];
    const uint32_t elems = desc.elems;
    if (elems == 0u || desc.snap_base == nullptr || desc.dst == nullptr) return;

    const float* const src = desc.snap_base + static_cast<std::size_t>(idx) * elems;
    float* const dst = desc.dst;
    const uint32_t tid = blockIdx.x * static_cast<uint32_t>(k_threads) + threadIdx.x;
    const uint32_t stride = gridDim.x * static_cast<uint32_t>(k_threads);

    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (aligned) {
        const uint32_t elems4 = elems >> 2;
        const auto* const src4 = reinterpret_cast<const float4*>(src);
        auto* const dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < elems4; i += stride) dst4[i] = src4[i];
        const uint32_t tail_rem = elems & 3u;
        if (tid < tail_rem) {
            const uint32_t tail_start = elems4 << 2;
            dst[tail_start + tid] = src[tail_start + tid];
        }
    } else {
        for (uint32_t i = tid; i < elems; i += stride) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(k_threads)
commit_snap_states_tree_batched_kernel(const SnapCopyDesc* __restrict__ slot_descs,
                                       int descs_per_slot,
                                       const Qwen4BatchLaneDesc* __restrict__ lanes,
                                       const int32_t* __restrict__ lane_path_nodes,
                                       int path_stride, const int32_t* __restrict__ lane_path_len,
                                       int max_nodes) {
    const int b = static_cast<int>(blockIdx.z);
    const Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int raw_len =
        lane_path_len != nullptr ? lane_path_len[b] : (lane.accepted_idx >= 0 ? lane.accepted_idx + 1 : 0);
    const int len = min(max(raw_len, 0), min(max_nodes, path_stride));
    if (len <= 0) return;

    const int idx =
        lane_path_nodes != nullptr
            ? lane_path_nodes[static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride) +
                              static_cast<std::size_t>(len - 1)]
            : (len - 1);
    if (idx < 0 || idx >= max_nodes) return;
    if (lane.m_valid > 0 && idx >= lane.m_valid) return;

    const SnapCopyDesc desc =
        slot_descs[static_cast<std::size_t>(lane.phys_slot) *
                       static_cast<std::size_t>(descs_per_slot) +
                   blockIdx.y];
    const uint32_t elems = desc.elems;
    if (elems == 0u || desc.snap_base == nullptr || desc.dst == nullptr) return;

    const float* const src = desc.snap_base + static_cast<std::size_t>(idx) * elems;
    float* const dst = desc.dst;
    const uint32_t tid = blockIdx.x * static_cast<uint32_t>(k_threads) + threadIdx.x;
    const uint32_t stride = gridDim.x * static_cast<uint32_t>(k_threads);

    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (aligned) {
        const uint32_t elems4 = elems >> 2;
        const auto* const src4 = reinterpret_cast<const float4*>(src);
        auto* const dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = tid; i < elems4; i += stride) dst4[i] = src4[i];
        const uint32_t tail_rem = elems & 3u;
        if (tid < tail_rem) {
            const uint32_t tail_start = elems4 << 2;
            dst[tail_start + tid] = src[tail_start + tid];
        }
    } else {
        for (uint32_t i = tid; i < elems; i += stride) dst[i] = src[i];
    }
}

__device__ __forceinline__ void shift_ple_prev_tokens(int32_t* ple_prev, int n_prev,
                                                      const int32_t* verify_tokens,
                                                      const int32_t* path_nodes, int len,
                                                      int max_nodes) {
    if (ple_prev == nullptr || n_prev <= 0 || len <= 0) return;
    const int n = min(n_prev, k_max_ple_ngram);
    const int32_t o0 = n > 0 ? ple_prev[0] : -1;
    const int32_t o1 = n > 1 ? ple_prev[1] : -1;
    const int32_t o2 = n > 2 ? ple_prev[2] : -1;
    const int32_t o3 = n > 3 ? ple_prev[3] : -1;
    auto old_at = [&](int i) -> int32_t {
        if (i == 0) return o0;
        if (i == 1) return o1;
        if (i == 2) return o2;
        return o3;
    };
    for (int j = 0; j < n; ++j) {
        const int src = j + len - n;
        if (src < 0) {
            ple_prev[j] = old_at(j + len);
        } else if (verify_tokens != nullptr) {
            const int node = path_nodes != nullptr ? path_nodes[src] : src;
            ple_prev[j] = (node >= 0 && node < max_nodes) ? verify_tokens[node] : -1;
        }
    }
}

__global__ void __launch_bounds__(32)
prepare_next_solo_step_desc_kernel(int64_t* __restrict__ dev_pos,
                                   int32_t* __restrict__ dev_ple_prev, int ple_prev_count,
                                   int32_t* dev_tokens, const int32_t* verify_tokens,
                                   const int32_t* __restrict__ path_nodes,
                                   const int32_t* __restrict__ path_len_dev,
                                   const int32_t* __restrict__ bonus_token_dev, int max_nodes) {
    if (threadIdx.x != 0) return;
    const int len = min(max(*path_len_dev, 0), max_nodes);
    if (len > 0) {
        if (dev_pos != nullptr) {
            dev_pos[0] += static_cast<int64_t>(len);
            dev_pos[1] += static_cast<int64_t>(len);
        }
        shift_ple_prev_tokens(dev_ple_prev, ple_prev_count, verify_tokens, path_nodes, len,
                              max_nodes);
    }
    if (dev_tokens != nullptr && bonus_token_dev != nullptr) {
        dev_tokens[0] = *bonus_token_dev;
    }
}

__global__ void __launch_bounds__(32)
prepare_next_batch_lanes_desc_kernel(Qwen4BatchLaneDesc* __restrict__ lanes,
                                     int32_t* __restrict__ ple_prev_dev, int prev_stride_elems,
                                     int ple_prev_count, int32_t* tokens_dev,
                                     const int32_t* verify_tokens_dev,
                                     const int32_t* __restrict__ lane_path_nodes, int path_stride,
                                     const int32_t* __restrict__ lane_path_len,
                                     const int32_t* __restrict__ bonus_tokens_dev, int m_stride,
                                     int max_nodes, bool index_prev_by_phys_slot) {
    if (threadIdx.x != 0) return;
    const int b = static_cast<int>(blockIdx.x);
    Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int cap = min(min(max_nodes, m_stride), path_stride);
    const int len = min(max(lane_path_len[b], 0), cap);
    const int32_t* const path_nodes =
        lane_path_nodes != nullptr
            ? (lane_path_nodes +
               static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride))
            : nullptr;

    if (len > 0) {
        const int leaf = path_nodes != nullptr ? path_nodes[len - 1] : (len - 1);
        lane.pos0 += static_cast<int64_t>(len);
        lane.rope_pos += static_cast<int64_t>(len);
        lane.accepted_idx = (leaf >= 0 && leaf < m_stride) ? leaf : -1;
        if (ple_prev_dev != nullptr && ple_prev_count > 0) {
            const int prev_idx = index_prev_by_phys_slot ? lane.phys_slot : b;
            int32_t* const lane_prev =
                ple_prev_dev +
                static_cast<std::size_t>(prev_idx) * static_cast<std::size_t>(prev_stride_elems);
            const int32_t* const lane_vtok =
                verify_tokens_dev != nullptr
                    ? (verify_tokens_dev +
                       static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride))
                    : nullptr;
            shift_ple_prev_tokens(lane_prev, ple_prev_count, lane_vtok, path_nodes, len, m_stride);
        }
    } else {
        lane.accepted_idx = -1;
    }
    lanes[b] = lane;

    if (tokens_dev != nullptr && bonus_tokens_dev != nullptr) {
        tokens_dev[static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride)] =
            bonus_tokens_dev[b];
    }
}

__global__ void __launch_bounds__(32)
patch_batch_tree_tokens_kernel(int32_t* batch_tokens, int8_t* batch_tree_parents,
                               int32_t* batch_tree_depths, int tree_stride,
                               Qwen4BatchLaneDesc* __restrict__ lanes, int m_stride,
                               const int32_t* src_tokens, const int8_t* src_parents,
                               const int32_t* src_depths, const int32_t* __restrict__ src_counts,
                               int src_stride) {
    if (threadIdx.x != 0) return;
    const int b = static_cast<int>(blockIdx.x);
    Qwen4BatchLaneDesc lane = lanes[b];
    if (!lane.active || lane.phys_slot < 0) return;

    const int cap = min(min(m_stride, tree_stride), min(src_stride, k_qwen4_max_tree_nodes));
    const int raw_n = src_counts != nullptr ? src_counts[b] : lane.m_valid;
    const int n_nodes = max(1, min(raw_n, cap));
    lane.m_valid = n_nodes;
    lanes[b] = lane;

    const std::size_t dst_t0 = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const std::size_t dst_tr0 = static_cast<std::size_t>(b) * static_cast<std::size_t>(tree_stride);
    const std::size_t src_0 = static_cast<std::size_t>(b) * static_cast<std::size_t>(src_stride);

    if (src_tokens != nullptr) {
        for (int j = 1; j < n_nodes; ++j) {
            batch_tokens[dst_t0 + static_cast<std::size_t>(j)] =
                src_tokens[src_0 + static_cast<std::size_t>(j)];
        }
    }
    if (batch_tree_parents != nullptr) {
        batch_tree_parents[dst_tr0] = static_cast<int8_t>(-1);
        for (int j = 1; j < n_nodes; ++j) {
            batch_tree_parents[dst_tr0 + static_cast<std::size_t>(j)] =
                src_parents != nullptr ? src_parents[src_0 + static_cast<std::size_t>(j)]
                                       : static_cast<int8_t>(j - 1);
        }
    }
    if (batch_tree_depths != nullptr) {
        batch_tree_depths[dst_tr0] = 0;
        for (int j = 1; j < n_nodes; ++j) {
            batch_tree_depths[dst_tr0 + static_cast<std::size_t>(j)] =
                src_depths != nullptr ? src_depths[src_0 + static_cast<std::size_t>(j)] : j;
        }
    }
}

}  // namespace

void copy_strided_bf16(const __nv_bfloat16* src, int src_row_stride, __nv_bfloat16* dst,
                       int dst_row_stride, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && src_row_stride >= cols &&
                     dst_row_stride >= cols,
                 "qwen4::copy_strided_bf16: invalid arguments");
    if ((cols & 7) == 0 && (src_row_stride & 7) == 0 && (dst_row_stride & 7) == 0 &&
        is_aligned_16(src) && is_aligned_16(dst)) {
        const int cols8 = cols >> 3;
        const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols8);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        copy_strided_bf16_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), src_row_stride >> 3, reinterpret_cast<uint4*>(dst),
            dst_row_stride >> 3, rows, cols8);
    } else {
        const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        copy_strided_bf16_scalar_kernel<<<grid, k_threads, 0, stream>>>(
            src, src_row_stride, dst, dst_row_stride, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

void zero_inactive_rows_bf16(__nv_bfloat16* rows_bf16, const Qwen4BatchLaneDesc* lanes_dev,
                             int b_bucket, int m_stride, int cols, cudaStream_t stream) {
    if (b_bucket <= 0 || m_stride <= 0 || cols <= 0) return;
    SEPPIA_CHECK(rows_bf16 != nullptr && lanes_dev != nullptr,
                 "qwen4::zero_inactive_rows_bf16: null pointer");
    const bool vec8 = ((cols & 7) == 0) && is_aligned_16(rows_bf16);
    zero_inactive_rows_bf16_kernel<<<static_cast<unsigned>(b_bucket * m_stride), k_threads, 0,
                                     stream>>>(rows_bf16, lanes_dev, m_stride, cols, vec8);
    CUDA_CHECK(cudaGetLastError());
}

void apply_solo_step_args(const SoloStepArgs* args_dev, int64_t* dev_pos, int32_t* dev_ple_prev,
                          int ple_prev_cap, cudaStream_t stream) {
    SEPPIA_CHECK(args_dev != nullptr, "qwen4::apply_solo_step_args: null args");
    apply_solo_step_args_kernel<<<1, 32, 0, stream>>>(args_dev, dev_pos, dev_ple_prev,
                                                      ple_prev_cap);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_tree(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                             const float* conv_w, const float* state_in, __nv_bfloat16* hc_state,
                             __nv_bfloat16* conv_in_stash, const int8_t* tree_parents_dev,
                             int tokens, int channels, int conv_k, int dilation,
                             cudaStream_t stream) {
    if (tokens <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_tree: requires conv_k=4, dilation=3");
    SEPPIA_CHECK(tokens <= k_qwen4_max_tree_nodes && x_norm != nullptr && gated_val != nullptr &&
                     conv_w != nullptr && hc_state != nullptr,
                 "qwen4::ple_dilated_conv1d_tree: invalid arguments");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_tree_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, state_in, hc_state, conv_in_stash, tree_parents_dev, tokens,
        channels);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_commit_tree(const __nv_bfloat16* conv_in_stash, float* state, int channels,
                                    const int32_t* path_nodes_dev, int path_len,
                                    const int32_t* path_len_dev, cudaStream_t stream,
                                    int max_nodes) {
    if (channels <= 0 || max_nodes <= 0) return;
    if (path_len_dev == nullptr && path_len <= 0) return;
    SEPPIA_CHECK(conv_in_stash != nullptr && state != nullptr,
                 "qwen4::ple_dilated_conv1d_commit_tree: null pointer");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_commit_tree_kernel<<<grid, k_threads, 0, stream>>>(
        conv_in_stash, state, channels, path_nodes_dev, path_len, path_len_dev, max_nodes);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_tree_batched(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                     const float* conv_w, float* const* slot_states_dev,
                                     __nv_bfloat16* hc_state, __nv_bfloat16* conv_in_stash,
                                     const Qwen4BatchLaneDesc* lanes_dev,
                                     const int8_t* lane_tree_parents_dev, int tree_stride_elems,
                                     int b_bucket, int m_stride, int channels, int conv_k,
                                     int dilation, cudaStream_t stream,
                                     std::size_t state_offset_elems) {
    if (b_bucket <= 0 || m_stride <= 0 || channels <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4::ple_dilated_conv1d_tree_batched: requires conv_k=4, dilation=3");
    const int eff_tree_stride = (tree_stride_elems > 0) ? tree_stride_elems : m_stride;
    SEPPIA_CHECK(m_stride <= k_qwen4_max_tree_nodes && x_norm != nullptr && gated_val != nullptr &&
                     conv_w != nullptr && slot_states_dev != nullptr && hc_state != nullptr &&
                     lanes_dev != nullptr &&
                     (lane_tree_parents_dev == nullptr || eff_tree_stride >= m_stride),
                 "qwen4::ple_dilated_conv1d_tree_batched: invalid arguments");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)), 1u,
                    static_cast<unsigned>(b_bucket));
    ple_dilated_conv_k4d3_tree_batched_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, slot_states_dev, hc_state, conv_in_stash, lanes_dev,
        lane_tree_parents_dev, eff_tree_stride, m_stride, channels, state_offset_elems);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_commit_tree_batched(
    const __nv_bfloat16* conv_in_stash, float* const* slot_states_dev,
    const Qwen4BatchLaneDesc* lanes_dev, const int32_t* lane_path_nodes_dev, int path_stride_elems,
    const int32_t* lane_path_len_dev, int b_bucket, int m_stride, int channels,
    cudaStream_t stream, std::size_t state_offset_elems) {
    if (b_bucket <= 0 || m_stride <= 0 || channels <= 0) return;
    const int eff_path_stride = (path_stride_elems > 0) ? path_stride_elems : m_stride;
    SEPPIA_CHECK(conv_in_stash != nullptr && slot_states_dev != nullptr && lanes_dev != nullptr &&
                     eff_path_stride >= 1,
                 "qwen4::ple_dilated_conv1d_commit_tree_batched: invalid arguments");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(channels, k_threads)), 1u,
                    static_cast<unsigned>(b_bucket));
    ple_dilated_conv_k4d3_commit_tree_batched_kernel<<<grid, k_threads, 0, stream>>>(
        conv_in_stash, slot_states_dev, lanes_dev, lane_path_nodes_dev, eff_path_stride,
        lane_path_len_dev, m_stride, channels, state_offset_elems);
    CUDA_CHECK(cudaGetLastError());
}

void gather_tree_taps_bf16(const uint16_t* src_taps, uint16_t* dst_taps,
                           const int32_t* path_nodes_dev, int max_path_len,
                           const int32_t* path_len_dev, int row_elems, cudaStream_t stream) {
    if (max_path_len <= 0 || row_elems <= 0) return;
    SEPPIA_CHECK(src_taps != nullptr && dst_taps != nullptr && src_taps != dst_taps,
                 "qwen4::gather_tree_taps_bf16: invalid pointers");
    if ((row_elems & 7) == 0 && is_aligned_16(src_taps) && is_aligned_16(dst_taps)) {
        const int elems8 = row_elems >> 3;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(elems8, k_threads)),
                        static_cast<unsigned>(max_path_len));
        gather_tree_taps_kernel<uint4><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src_taps), reinterpret_cast<uint4*>(dst_taps),
            path_nodes_dev, max_path_len, path_len_dev, elems8);
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(row_elems, k_threads)),
                        static_cast<unsigned>(max_path_len));
        gather_tree_taps_kernel<uint16_t><<<grid, k_threads, 0, stream>>>(
            src_taps, dst_taps, path_nodes_dev, max_path_len, path_len_dev, row_elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gather_tree_taps_batched_bf16(const uint16_t* src_taps, uint16_t* dst_taps,
                                   const Qwen4BatchLaneDesc* lanes_dev,
                                   const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                   const int32_t* lane_path_len_dev, int b_bucket, int m_stride,
                                   int max_path_len, int row_elems, cudaStream_t stream) {
    if (b_bucket <= 0 || m_stride <= 0 || max_path_len <= 0 || row_elems <= 0) return;
    const int eff_path_stride = (path_stride_elems > 0) ? path_stride_elems : max_path_len;
    SEPPIA_CHECK(src_taps != nullptr && dst_taps != nullptr && src_taps != dst_taps &&
                     lanes_dev != nullptr && eff_path_stride >= 1,
                 "qwen4::gather_tree_taps_batched_bf16: invalid arguments");
    if ((row_elems & 7) == 0 && is_aligned_16(src_taps) && is_aligned_16(dst_taps)) {
        const int elems8 = row_elems >> 3;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(elems8, k_threads)),
                        static_cast<unsigned>(max_path_len), static_cast<unsigned>(b_bucket));
        gather_tree_taps_batched_kernel<uint4><<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src_taps), reinterpret_cast<uint4*>(dst_taps), lanes_dev,
            lane_path_nodes_dev, eff_path_stride, lane_path_len_dev, m_stride, max_path_len,
            elems8);
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(row_elems, k_threads)),
                        static_cast<unsigned>(max_path_len), static_cast<unsigned>(b_bucket));
        gather_tree_taps_batched_kernel<uint16_t><<<grid, k_threads, 0, stream>>>(
            src_taps, dst_taps, lanes_dev, lane_path_nodes_dev, eff_path_stride, lane_path_len_dev,
            m_stride, max_path_len, row_elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

void commit_snap_states_tree(const SnapCopyDesc* descs_dev, int count,
                             const int32_t* path_nodes_dev, const int32_t* path_len_dev,
                             int max_nodes, cudaStream_t stream) {
    if (count <= 0 || max_nodes <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && path_len_dev != nullptr,
                 "qwen4::commit_snap_states_tree: null pointer");
    const dim3 grid(16u, static_cast<unsigned>(count));
    commit_snap_states_tree_kernel<<<grid, k_threads, 0, stream>>>(
        descs_dev, path_nodes_dev, path_len_dev, max_nodes);
    CUDA_CHECK(cudaGetLastError());
}

void commit_snap_states_tree_batched(const SnapCopyDesc* slot_descs_dev, int descs_per_slot,
                                     const Qwen4BatchLaneDesc* lanes_dev,
                                     const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                     const int32_t* lane_path_len_dev, int b_bucket, int max_nodes,
                                     cudaStream_t stream) {
    if (descs_per_slot <= 0 || b_bucket <= 0 || max_nodes <= 0) return;
    const int eff_path_stride = (path_stride_elems > 0) ? path_stride_elems : max_nodes;
    SEPPIA_CHECK(slot_descs_dev != nullptr && lanes_dev != nullptr && eff_path_stride >= 1,
                 "qwen4::commit_snap_states_tree_batched: invalid arguments");
    const dim3 grid(16u, static_cast<unsigned>(descs_per_slot), static_cast<unsigned>(b_bucket));
    commit_snap_states_tree_batched_kernel<<<grid, k_threads, 0, stream>>>(
        slot_descs_dev, descs_per_slot, lanes_dev, lane_path_nodes_dev, eff_path_stride,
        lane_path_len_dev, max_nodes);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_next_solo_step_desc(int64_t* dev_pos, int32_t* dev_ple_prev, int ple_prev_count,
                                 int32_t* dev_tokens, const int32_t* verify_tokens_dev,
                                 const int32_t* path_nodes_dev, const int32_t* path_len_dev,
                                 const int32_t* bonus_token_dev, int max_nodes,
                                 cudaStream_t stream) {
    if (max_nodes <= 0) return;
    SEPPIA_CHECK(path_len_dev != nullptr, "qwen4::prepare_next_solo_step_desc: null path_len_dev");
    prepare_next_solo_step_desc_kernel<<<1, 32, 0, stream>>>(
        dev_pos, dev_ple_prev, ple_prev_count, dev_tokens, verify_tokens_dev, path_nodes_dev,
        path_len_dev, bonus_token_dev, max_nodes);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_next_batch_lanes_desc(Qwen4BatchLaneDesc* lanes_dev, int32_t* ple_prev_dev,
                                   int prev_stride_elems, int ple_prev_count, int32_t* tokens_dev,
                                   const int32_t* verify_tokens_dev,
                                   const int32_t* lane_path_nodes_dev, int path_stride_elems,
                                   const int32_t* lane_path_len_dev,
                                   const int32_t* bonus_tokens_dev, int b_bucket, int m_stride,
                                   int max_nodes, cudaStream_t stream,
                                   bool index_prev_by_phys_slot) {
    if (b_bucket <= 0 || m_stride <= 0 || max_nodes <= 0) return;
    const int eff_path_stride = (path_stride_elems > 0) ? path_stride_elems : max_nodes;
    SEPPIA_CHECK(lanes_dev != nullptr && lane_path_len_dev != nullptr &&
                     (ple_prev_dev == nullptr || prev_stride_elems >= ple_prev_count),
                 "qwen4::prepare_next_batch_lanes_desc: invalid arguments");
    prepare_next_batch_lanes_desc_kernel<<<static_cast<unsigned>(b_bucket), 32, 0, stream>>>(
        lanes_dev, ple_prev_dev, prev_stride_elems, ple_prev_count, tokens_dev, verify_tokens_dev,
        lane_path_nodes_dev, eff_path_stride, lane_path_len_dev, bonus_tokens_dev, m_stride,
        max_nodes, index_prev_by_phys_slot);
    CUDA_CHECK(cudaGetLastError());
}

void patch_batch_tree_tokens(int32_t* batch_tokens_dev, int8_t* batch_tree_parents_dev,
                             int32_t* batch_tree_depths_dev, int tree_stride_elems,
                             Qwen4BatchLaneDesc* lanes_dev, int b_bucket, int m_stride,
                             const int32_t* src_tokens_dev, const int8_t* src_parents_dev,
                             const int32_t* src_depths_dev, const int32_t* src_counts_dev,
                             int src_stride_elems, cudaStream_t stream) {
    if (b_bucket <= 0 || m_stride <= 0) return;
    const int eff_tree_stride = (tree_stride_elems > 0) ? tree_stride_elems : m_stride;
    const int eff_src_stride = (src_stride_elems > 0) ? src_stride_elems : m_stride;
    SEPPIA_CHECK(batch_tokens_dev != nullptr && lanes_dev != nullptr && eff_tree_stride >= 1 &&
                     eff_src_stride >= 1,
                 "qwen4::patch_batch_tree_tokens: invalid arguments");
    patch_batch_tree_tokens_kernel<<<static_cast<unsigned>(b_bucket), 32, 0, stream>>>(
        batch_tokens_dev, batch_tree_parents_dev, batch_tree_depths_dev, eff_tree_stride, lanes_dev,
        m_stride, src_tokens_dev, src_parents_dev, src_depths_dev, src_counts_dev, eff_src_stride);
    CUDA_CHECK(cudaGetLastError());
}

}

#include "models/qwen4/kernels/hc_prefill.cuh"
