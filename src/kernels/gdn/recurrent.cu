#include "kernels/common/l2.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/host/math.h"

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_gate_threads = 256;
constexpr int k_warps = 4;
constexpr int k_rows_per_warp = 2;
constexpr int k_cta_rows = k_warps * k_rows_per_warp;
constexpr int k_threads = k_warps * 32;
constexpr int k_c16_rec_warps = 8;
constexpr int k_c16_rows_per_warp = 2;
constexpr int k_c16_cta_rows = k_c16_rec_warps * k_c16_rows_per_warp;
constexpr int k_c16_threads = (k_c16_rec_warps + 1) * 32;
constexpr int k_c16_chunk = 8;
constexpr int k_v128_warps = 16;
constexpr int k_v128_rows_per_warp = 2;
constexpr int k_v128_tile_rows = k_v128_warps * k_v128_rows_per_warp;
constexpr int k_v128_tiles = 128 / k_v128_tile_rows;
constexpr int k_v128_threads = k_v128_warps * 32;
constexpr int k_v128_chunk = 8;
constexpr int k_commit_chunk = 8;
constexpr int k_snap_threads = 256;

__device__ __forceinline__ float gdn_2row_sums(float a0, float a1, int lane) {
    const bool upper16 = (lane & 16) != 0;
    float sum = (upper16 ? a1 : a0) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? a0 : a1, 16);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
    return sum;
}

template <int k_head_dim>
struct VecTraits;

template <>
struct VecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

    template <bool k_evict = true>
    __device__ __forceinline__ static Vec load_state(const float* p) {
        if constexpr (k_evict) return detail::load_f32x4_cs(p);
        const uint64_t pol = l2::policy<l2::Evict::last>();
        const uint4 u = l2::ld_kv<l2::Evict::last>(p, pol);
        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z),
                           __uint_as_float(u.w));
    }

    template <bool k_evict = true>
    __device__ __forceinline__ static Vec load_state_256b(const float* p) {
        return detail::load_state_f32x4_256b<k_evict>(p);
    }

    template <bool k_evict = true>
    __device__ __forceinline__ static void store_state(float* p, Vec v) {
        if constexpr (k_evict) {
            detail::store_f32x4_cs(p, v);
        } else {
            const uint64_t pol = l2::policy<l2::Evict::last>();
            const uint4 u = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y),
                                       __float_as_uint(v.z), __float_as_uint(v.w));
            l2::st16<l2::Evict::last>(p, u, pol);
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        return detail::load_bf16x4(p);
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) { return detail::dot4(a, b); }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z),
                           fmaf(a.w, b, c.w));
    }
};

template <>
struct VecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }

    template <bool k_evict = true>
    __device__ __forceinline__ static Vec load_state(const float* p) {
        if constexpr (k_evict) return detail::load_f32x2_cs(p);
        return *reinterpret_cast<const float2*>(p);
    }

    template <bool k_evict = true>
    __device__ __forceinline__ static void store_state(float* p, Vec v) {
        if constexpr (k_evict) {
            detail::store_f32x2_cs(p, v);
        } else {
            *reinterpret_cast<float2*>(p) = v;
        }
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
        return make_float2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, a.y * b.y);
    }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float2(v.x * s, v.y * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float2(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y));
    }
};

template <class V>
__device__ __forceinline__ void gdn_update_2rows(typename V::Vec& s0, typename V::Vec& s1,
                                                 typename V::Vec kv, float decay, float beta_t,
                                                 float v_owned, int lane) {
    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem = gdn_2row_sums(V::dot(s0, kv), V::dot(s1, kv), lane);
    const float delta_owned = (v_owned - kv_mem) * beta_t;
    const float d0 = __shfl_sync(0xFFFFFFFFu, delta_owned, 0);
    const float d1 = __shfl_sync(0xFFFFFFFFu, delta_owned, 16);
    s0 = V::fma(kv, d0, s0);
    s1 = V::fma(kv, d1, s1);
}

template <class V>
__device__ __forceinline__ void gdn_step_2rows_out(typename V::Vec& s0, typename V::Vec& s1,
                                                   typename V::Vec qv, typename V::Vec kv,
                                                   float decay, float beta_t, float v_owned,
                                                   int lane, __nv_bfloat16* __restrict__ out_ptr) {
    gdn_update_2rows<V>(s0, s1, kv, decay, beta_t, v_owned, lane);
    const float o_owned = gdn_2row_sums(V::dot(s0, qv), V::dot(s1, qv), lane);
    const float o0 = __shfl_sync(0xFFFFFFFFu, o_owned, 0);
    const float o1 = __shfl_sync(0xFFFFFFFFu, o_owned, 16);
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(out_ptr, o0, o1);
    }
}

__global__ void __launch_bounds__(k_gate_threads)
compute_gates_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                     const float* __restrict__ a_log, const float* __restrict__ dt_bias, int total,
                     int v_heads, bool a_is_neg_exp, float* __restrict__ g_out,
                     float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_gate_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int h = idx % v_heads;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    const float a_val = __bfloat162float(a[idx]) + dt_b;
    g_out[idx] = neg_a * detail::softplus_f32(a_val);
    beta_out[idx] = detail::sigmoid_f32(__bfloat162float(b[idx]));
    pdl_trigger();
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_m1_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                         const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                         const float* __restrict__ beta, const __nv_bfloat16* __restrict__ a,
                         const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
                         const float* __restrict__ dt_bias, bool a_is_neg_exp,
                         const float* state_in, float* state_out, OutT* __restrict__ out,
                         int k_heads, int v_per_k, float eps) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
    } else {
        (void)a;
        (void)b;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    pdl_wait();
    Vec s0 = V::template load_state<k_evict_state>(state_in + off0);
    Vec s1 = V::template load_state<k_evict_state>(state_in + off1);
    Vec qv = V::load_bf16(q + static_cast<std::size_t>(hk) * k_head_dim + i0);
    Vec kv = V::load_bf16(k + static_cast<std::size_t>(hk) * k_head_dim + i0);
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    float decay;
    float beta_t;
    if constexpr (k_fused_gates) {
        const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[h]) + dt_b);
        decay = expf(g_val);
        beta_t = detail::sigmoid_f32(__bfloat162float(b[h]));
    } else {
        decay = expf(g[h]);
        beta_t = beta[h];
    }

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
    const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
    const std::size_t v_base = static_cast<std::size_t>(h) * k_head_dim + j0;
    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
    const float delta0 = (vf.x - kv_mem0) * beta_t;
    const float delta1 = (vf.y - kv_mem1) * beta_t;
    s0 = V::fma(kv, delta0, s0);
    s1 = V::fma(kv, delta1, s1);

    const float o0 = warp_reduce_sum(V::dot(s0, qv));
    const float o1 = warp_reduce_sum(V::dot(s1, qv));
    if (lane == 0) {
        detail::store_out_pair<OutT>(out + static_cast<std::size_t>(h) * k_head_dim + j0, o0, o1);
    }

    V::template store_state<k_evict_state>(state_out + off0, s0);
    V::template store_state<k_evict_state>(state_out + off1, s1);
    pdl_trigger();
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                      const float* __restrict__ g, const float* __restrict__ beta,
                      const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                      bool a_is_neg_exp, int gate_stride, const float* state_in, float* state_out,
                      float* __restrict__ state_snapshots, OutT* __restrict__ out, int k_heads,
                      int v_heads, int v_per_k, int tokens, float eps, int eff_commit) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
    } else {
        (void)a;
        (void)b;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    pdl_wait();
    Vec s0 = state_in ? V::template load_state<k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<k_evict_state>(state_in + off1) : V::zero();
    if (eff_commit == 0 && state_out) {
        V::template store_state<k_evict_state>(state_out + off0, s0);
        V::template store_state<k_evict_state>(state_out + off1, s1);
    }
    for (int t = 0; t < tokens; ++t) {
        Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        float decay;
        float beta_t;
        if constexpr (k_fused_gates) {
            const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b);
            decay = expf(g_val);
            beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
        } else {
            decay = expf(g[gh]);
            beta_t = beta[gh];
        }

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
        const float delta0 = (vf.x - kv_mem0) * beta_t;
        const float delta1 = (vf.y - kv_mem1) * beta_t;
        s0 = V::fma(kv, delta0, s0);
        s1 = V::fma(kv, delta1, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        if (lane == 0) {
            const std::size_t out_base =
                (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j0;
            detail::store_out_pair<OutT>(out + out_base, o0, o1);
        }

        if (state_snapshots) {
            const std::size_t snap_base = static_cast<std::size_t>(t) * state_layer_stride;
            V::template store_state<true>(state_snapshots + snap_base + off0, s0);
            V::template store_state<true>(state_snapshots + snap_base + off1, s1);
        }
        if (t + 1 == eff_commit && state_out) {
            V::template store_state<k_evict_state>(state_out + off0, s0);
            V::template store_state<k_evict_state>(state_out + off1, s1);
        }
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_norm_gated_128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* state_in, float* state_out, float* __restrict__ state_snapshots,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, int k_heads, int v_heads, int v_per_k, int tokens,
    float eps, int eff_commit, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    Vec s0 = state_in ? V::template load_state<k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<k_evict_state>(state_in + off1) : V::zero();
    if (eff_commit == 0 && state_out) {
        V::template store_state<k_evict_state>(state_out + off0, s0);
        V::template store_state<k_evict_state>(state_out + off1, s1);
    }
    for (int t = 0; t < tokens; ++t) {
        Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
        const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b);
        const float decay = expf(g_val);
        const float beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_base));
        const float delta0 = (vf.x - kv_mem0) * beta_t;
        const float delta1 = (vf.y - kv_mem1) * beta_t;
        s0 = V::fma(kv, delta0, s0);
        s1 = V::fma(kv, delta1, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        const int row = t * v_heads + h;
        const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
        if (lane == 0) {
            detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
        }

        if (state_snapshots) {
            const std::size_t snap_base = static_cast<std::size_t>(t) * state_layer_stride;
            V::template store_state<true>(state_snapshots + snap_base + off0, s0);
            V::template store_state<true>(state_snapshots + snap_base + off1, s1);
        }
        if (t + 1 == eff_commit && eff_commit < tokens && state_out) {
            V::template store_state<k_evict_state>(state_out + off0, s0);
            V::template store_state<k_evict_state>(state_out + off1, s1);
        }
    }

    // __threadfence flushes CTA out stores to L2 before last-CTA ld.global.cg norm reads them.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (threadIdx.x == 0) head_counters[h] = 0;
        for (int t = wid; t < tokens; t += k_warps) {
            const int row = t * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                      static_cast<std::size_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
                gate_silu);
        }
    }
    if (eff_commit == tokens && state_out) {
        V::template store_state<k_evict_state>(state_out + off0, s0);
        V::template store_state<k_evict_state>(state_out + off1, s1);
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_conv_norm_gated_128_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, bool a_is_neg_exp, const float* state_in, float* state_out,
    const __nv_bfloat16* __restrict__ z, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, int k_heads, int v_heads, int v_per_k, float eps,
    bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ __align__(16) float s_q[k_head_dim];
    __shared__ __align__(16) float s_k[k_head_dim];
    __shared__ float s_v[k_cta_rows];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int j0 = j_base + wid * k_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int channels = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t ch = static_cast<std::size_t>(channels);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    Vec s0 = state_in ? V::template load_state<k_evict_state>(state_in + off0) : V::zero();
    Vec s1 = state_in ? V::template load_state<k_evict_state>(state_in + off1) : V::zero();
    auto eval_conv = [&](int c, bool shift) -> float {
        const float4 wv = detail::load_conv_w4(conv_w, c);
        const float h0 = conv_state[0u * ch + c];
        const float h1 = conv_state[1u * ch + c];
        const float h2 = conv_state[2u * ch + c];
        const float xt = __bfloat162float(qkv_raw[c]);
        if (shift) {
            conv_state[0u * ch + c] = h1;
            conv_state[1u * ch + c] = h2;
            conv_state[2u * ch + c] = xt;
        }
        return round_bf16(
            detail::silu_f32(fmaf(wv.w, xt, fmaf(wv.z, h2, fmaf(wv.y, h1, wv.x * h0)))));
    };

    const int cq = hk * k_head_dim + tid;
    const int ck = key_dim + cq;
    s_q[tid] = eval_conv(cq, false);
    s_k[tid] = eval_conv(ck, false);
    if (tid < k_cta_rows) {
        s_v[tid] = eval_conv(2 * key_dim + h * k_head_dim + j_base + tid, true);
    }
    __syncthreads();

    Vec qv = reinterpret_cast<const float4*>(s_q)[lane];
    Vec kv = reinterpret_cast<const float4*>(s_k)[lane];
    const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
    const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
    qv = V::scale(qv, qinv);
    kv = V::scale(kv, kinv);

    const float vf0 = s_v[wid * k_rows_per_warp + 0];
    const float vf1 = s_v[wid * k_rows_per_warp + 1];

    const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[h]) + dt_b);
    const float decay = expf(g_val);
    const float beta_t = detail::sigmoid_f32(__bfloat162float(b[h]));

    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
    const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
    const float delta0 = (vf0 - kv_mem0) * beta_t;
    const float delta1 = (vf1 - kv_mem1) * beta_t;
    s0 = V::fma(kv, delta0, s0);
    s1 = V::fma(kv, delta1, s1);

    const float o0 = warp_reduce_sum(V::dot(s0, qv));
    const float o1 = warp_reduce_sum(V::dot(s1, qv));
    const std::size_t row_base = static_cast<std::size_t>(h) * k_head_dim;
    if (lane == 0) {
        detail::store_out_pair<__nv_bfloat16>(out + row_base + j0, o0, o1);
    }
    if (state_out) {
        V::template store_state<k_evict_state>(state_out + off0, s0);
        V::template store_state<k_evict_state>(state_out + off1, s1);
    }

    // Release+acquire __threadfence around atomicAdd on head_counters[hk] orders all out stores
    // and Q/K conv_state reads across every v_head sharing hk before last-CTA norm and Q/K shift.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + hk, 1);
        const int is_last = (prev == v_per_k * static_cast<int>(gridDim.y) - 1) ? 1 : 0;
        s_is_last = is_last;
        if (is_last) {
            __threadfence();
            head_counters[hk] = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        pdl_trigger();
        return;
    }

    for (int vi = wid; vi < v_per_k; vi += k_warps) {
        const int hv = k_tiled_heads ? (vi * k_heads + hk) : (hk * v_per_k + vi);
        const std::size_t hv_base = static_cast<std::size_t>(hv) * k_head_dim;
        detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
            out + hv_base, z + hv_base, norm_w, hv, eps, out + hv_base, q8_qs, q8_ds, lane,
            gate_silu);
    }
    auto shift_conv = [&](int c) {
        const float h1 = conv_state[1u * ch + c];
        const float h2 = conv_state[2u * ch + c];
        const float xt = __bfloat162float(qkv_raw[c]);
        conv_state[0u * ch + c] = h1;
        conv_state[1u * ch + c] = h2;
        conv_state[2u * ch + c] = xt;
    };
    shift_conv(cq);
    shift_conv(ck);
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_c16_threads, 2)
#else
__global__ void __launch_bounds__(k_c16_threads, 3)
#endif
conv1d_recurrent_verify_norm_gated_128_g16_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in, float* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ qkv_conv_stash, __nv_bfloat16* __restrict__ conv_in_stash,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* __restrict__ rec_state_in, const __nv_bfloat16* __restrict__ z,
    int z_stride, const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int32_t* __restrict__ head_counters,
    int k_heads, int v_heads, int v_per_k, int tokens, float eps, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_conv_threads_cta = 2 * k_head_dim + k_c16_cta_rows;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ int s_is_last;
    __shared__ __align__(16) float s_q[k_c16_chunk][k_head_dim];
    __shared__ __align__(16) float s_k[k_c16_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_c16_chunk][k_c16_cta_rows];
    __shared__ float s_decay[k_c16_chunk];
    __shared__ float s_beta[k_c16_chunk];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk =
        (blockIdx.y == 0) && detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int j_base = static_cast<int>(blockIdx.y) * k_c16_cta_rows;
    const int j0 = j_base + wid * k_c16_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);

    const int role = tid >> 7;
    const int ch_d = tid & 127;
    int conv_ch = 0;
    bool write_ch = false;
    if (role == 0) {
        conv_ch = hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 1) {
        conv_ch = key_dim + hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (tid < k_conv_threads_cta) {
        conv_ch = 2 * key_dim + h * k_head_dim + j_base + ch_d;
        write_ch = true;
    }
    float4 cw{};
    if (tid < k_conv_threads_cta) {
        cw = detail::load_conv_w4(conv_w, conv_ch);
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    Vec s0 = V::zero();
    Vec s1 = V::zero();
    if (wid < k_c16_rec_warps && rec_state_in != nullptr) {
        s0 = V::template load_state_256b<k_evict_state>(rec_state_in + off0);
        s1 = V::template load_state_256b<k_evict_state>(rec_state_in + off0 + k_head_dim);
    }
    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    if (tid < k_conv_threads_cta && conv_state_in != nullptr) {
        h0 = conv_state_in[0u * qkv_dim_sz + conv_ch];
        h1 = conv_state_in[1u * qkv_dim_sz + conv_ch];
        h2 = conv_state_in[2u * qkv_dim_sz + conv_ch];
    }

    const bool write_cin = (conv_in_stash != nullptr) && write_ch;
    const bool write_qkv = (qkv_conv_stash != nullptr) && write_ch;
    const bool write_snap = (conv_snapshots != nullptr) && write_ch;

    for (int base = 0; base < tokens; base += k_c16_chunk) {
        const int chunk = min(k_c16_chunk, tokens - base);
        if (tid < k_conv_threads_cta) {
            for (int c = 0; c < chunk; ++c) {
                const std::size_t t_sz = static_cast<std::size_t>(base + c);
                const __nv_bfloat16 x_raw = qkv_raw[t_sz * qkv_stride + conv_ch];
                if (write_cin) conv_in_stash[t_sz * qkv_dim_sz + conv_ch] = x_raw;
                const float xt = __bfloat162float(x_raw);
                const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                if (write_snap) {
                    const std::size_t snap_base = t_sz * 3u * qkv_dim_sz + conv_ch;
                    conv_snapshots[snap_base + 0u * qkv_dim_sz] = h0;
                    conv_snapshots[snap_base + 1u * qkv_dim_sz] = h1;
                    conv_snapshots[snap_base + 2u * qkv_dim_sz] = h2;
                }
                const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(detail::silu_f32(acc));
                if (write_qkv) qkv_conv_stash[t_sz * qkv_dim_sz + conv_ch] = y_bf16;
                if (role == 0) {
                    s_q[c][ch_d] = __bfloat162float(y_bf16);
                } else if (role == 1) {
                    s_k[c][ch_d] = __bfloat162float(y_bf16);
                } else {
                    s_v[c][ch_d] = y_bf16;
                }
            }
        } else if (tid < k_conv_threads_cta + chunk) {
            const int c = tid - k_conv_threads_cta;
            const std::size_t gh = static_cast<std::size_t>(base + c) * gate_stride + h;
            const float g_val = neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b);
            s_decay[c] = expf(g_val);
            s_beta[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
        }
        __syncthreads();

        if (wid < chunk) {
            Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
            Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
            reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
        }
        __syncthreads();

        if (wid < k_c16_rec_warps) {
            for (int c = 0; c < chunk; ++c) {
                const int row = (base + c) * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                gdn_step_2rows_out<V>(s0, s1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                      reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                      s_beta[c], __bfloat162float(s_v[c][wid * 2 + owned_r]), lane,
                                      out + row_base + j0);
            }
        }
        if (base + k_c16_chunk < tokens) __syncthreads();
    }

    // __threadfence flushes CTA out stores to L2 before last-CTA ld.global.cg norm reads them.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) head_counters[h] = 0;
        if (wid < k_c16_rec_warps) {
            for (int t = wid; t < tokens; t += k_c16_rec_warps) {
                const int row = t * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                          static_cast<std::size_t>(h) * k_head_dim;
                detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                    out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds,
                    lane, gate_silu);
            }
        }
    }
    pdl_trigger();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_replay_ssm_kernel(float* const* __restrict__ states_dev,
                         const __nv_bfloat16* const* __restrict__ conv_out_dev,
                         const __nv_bfloat16* const* __restrict__ a_dev,
                         const __nv_bfloat16* const* __restrict__ b_dev,
                         const float* const* __restrict__ a_log_dev,
                         const float* const* __restrict__ dt_bias_dev,
                         const int32_t* __restrict__ ba_stride_dev, int k_heads, int v_per_k,
                         int key_dim, int qkv_dim, int ba_stride, float eps, bool a_is_neg_exp,
                         int commit_len, const int32_t* __restrict__ commit_len_dev) {
    pdl_wait();
    const int clen = commit_len_dev ? *commit_len_dev : commit_len;
    if (clen <= 0) {
        pdl_trigger();
        return;
    }

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;
    const int layer = static_cast<int>(blockIdx.z);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    float* const rec_state = states_dev[layer];
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    __shared__ __align__(16) float4 s_k_c[k_head_dim == 128 ? k_commit_chunk : 1]
                                         [k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_commit_chunk : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_commit_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_commit_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int t0 = 0; t0 < clen; t0 += k_commit_chunk) {
            const int chunk = min(k_commit_chunk, clen - t0);
            for (int c = wid; c < chunk; c += k_warps) {
                const int t = t0 + c;
                Vec kv_p = V::load_bf16(k + static_cast<std::size_t>(t) * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v[static_cast<std::size_t>(t) * qkv_dim +
                          static_cast<std::size_t>(h) * k_head_dim + j_base + lane]);
                }
                if (lane == 0) {
                    const std::size_t gh = static_cast<std::size_t>(t) * layer_ba_stride + h;
                    s_decay_c[c] =
                        expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                    s_beta_c[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
                }
            }
            __syncthreads();

            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                const float decay = s_decay_c[c];
                const float beta_t = s_beta_c[c];
                s0 = V::scale(s0, decay);
                s1 = V::scale(s1, decay);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * beta_t;
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (t0 + k_commit_chunk < clen) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        (void)s_k_c;
        (void)s_v_c;
        (void)s_decay_c;
        (void)s_beta_c;
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int t = 0; t < clen; ++t) {
            Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * qkv_dim +
                                  static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const std::size_t gh = static_cast<std::size_t>(t) * layer_ba_stride + h;
            const float decay =
                expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            const float beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off = static_cast<std::size_t>(t) * qkv_dim +
                                      static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_off));
            s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
            s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_trigger();
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
recurrent_step_batched_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const float* __restrict__ g, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int ba_stride,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev, OutT* __restrict__ out, int k_heads,
    int v_heads, int v_per_k, int m_stride, float eps, bool update_state) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
    } else {
        (void)a;
        (void)b;
        (void)ba_stride;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j0 = static_cast<int>(blockIdx.y) * k_cta_rows + wid * k_rows_per_warp;
    const int batch_idx = static_cast<int>(blockIdx.z);

    pdl_wait();
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    OutT* const out_lane =
        out + row_base * static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(k_head_dim);

    const int valid =
        !lane_ctrl.active
            ? 0
            : (lane_ctrl.m_valid < 0 ? 0
                                     : (lane_ctrl.m_valid > m_stride ? m_stride
                                                                     : lane_ctrl.m_valid));
    if (valid == 0) {
        if (lane == 0) {
            for (int r = 0; r < m_stride; ++r) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(r) * v_heads + h) * k_head_dim + j0;
                detail::store_out_pair<OutT>(out_lane + out_off, 0.0f, 0.0f);
            }
        }
        pdl_trigger();
        return;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int i0 = lane * k_elems;

    const __nv_bfloat16* const q_lane = q + row_base * static_cast<std::size_t>(q_stride);
    const __nv_bfloat16* const k_lane = k + row_base * static_cast<std::size_t>(k_stride);
    const __nv_bfloat16* const v_lane = v + row_base * static_cast<std::size_t>(v_stride);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);
    const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);

    float* const rec_state = slots_dev[lane_ctrl.phys_slot].rec_state;
    Vec s0 = rec_state ? V::template load_state<k_evict_state>(rec_state + off0) : V::zero();
    Vec s1 = rec_state ? V::template load_state<k_evict_state>(rec_state + off1) : V::zero();

    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    for (int t = 0; t < valid; ++t) {
        Vec qv = V::load_bf16(q_lane + static_cast<std::size_t>(t) * q_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        Vec kv = V::load_bf16(k_lane + static_cast<std::size_t>(t) * k_stride +
                              static_cast<std::size_t>(hk) * k_head_dim + i0);
        const float qinv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
        const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
        qv = V::scale(qv, qinv);
        kv = V::scale(kv, kinv);

        float decay;
        float beta_t;
        if constexpr (k_fused_gates) {
            const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * ba_stride + h;
            decay = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
        } else {
            const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * v_heads + h;
            decay = expf(g[gh]);
            beta_t = beta[gh];
        }

        s0 = V::scale(s0, decay);
        s1 = V::scale(s1, decay);
        const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
        const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
        const std::size_t v_base =
            static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
        const float2 vf =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_lane + v_base));
        s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
        s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);

        const float o0 = warp_reduce_sum(V::dot(s0, qv));
        const float o1 = warp_reduce_sum(V::dot(s1, qv));
        if (lane == 0) {
            const std::size_t out_off =
                (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j0;
            detail::store_out_pair<OutT>(out_lane + out_off, o0, o1);
        }
    }

    if (lane == 0) {
        for (int r = valid; r < m_stride; ++r) {
            const std::size_t out_off =
                (static_cast<std::size_t>(r) * v_heads + h) * k_head_dim + j0;
            detail::store_out_pair<OutT>(out_lane + out_off, 0.0f, 0.0f);
        }
    }
    pdl_trigger();

    if (update_state && rec_state) {
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_v128_threads, 1)
#else
__global__ void __launch_bounds__(k_v128_threads, 2)
#endif
recurrent_step_norm_gated_batched_v128_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev, const __nv_bfloat16* __restrict__ z,
    int z_stride, const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int k_heads, int v_heads, int v_per_k,
    int m_stride, float eps, bool update_state, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ __align__(16) float4 s_q[k_v128_chunk][32];
    __shared__ __align__(16) float4 s_k[k_v128_chunk][32];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_v128_chunk][k_head_dim];
    __shared__ float s_decay[k_v128_chunk];
    __shared__ float s_beta[k_v128_chunk];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const int valid =
        !lane_ctrl.active
            ? 0
            : (lane_ctrl.m_valid < 0 ? 0
                                     : (lane_ctrl.m_valid > m_stride ? m_stride
                                                                     : lane_ctrl.m_valid));
    if (valid == 0) {
        for (int r = wid; r < m_stride; r += k_v128_warps) {
            const int row = static_cast<int>(row_base + static_cast<std::size_t>(r)) * v_heads + h;
            const std::size_t out_off = static_cast<std::size_t>(row) * k_head_dim;
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + out_off, q8_qs, q8_ds, lane);
        }
        pdl_trigger();
        return;
    }

    const bool use_smem_out = (valid <= k_v128_chunk);
    float* const rec_state = slots_dev[lane_ctrl.phys_slot].rec_state;
    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t head_base =
        static_cast<std::size_t>(h) * state_head_stride +
        static_cast<std::size_t>(wid * k_v128_rows_per_warp) * k_head_dim +
        static_cast<std::size_t>(i0);
    constexpr std::size_t k_tile_stride = static_cast<std::size_t>(k_v128_tile_rows) * k_head_dim;

    Vec cur0 = rec_state ? V::template load_state_256b<k_evict_state>(rec_state + head_base)
                         : V::zero();
    Vec cur1 =
        rec_state ? V::template load_state_256b<k_evict_state>(rec_state + head_base + k_head_dim)
                  : V::zero();

#pragma unroll 1
    for (int tile = 0; tile < k_v128_tiles; ++tile) {
        const std::size_t off0 = head_base + static_cast<std::size_t>(tile) * k_tile_stride;
        const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
        const bool has_nxt = (tile + 1 < k_v128_tiles);
        Vec nxt0{};
        Vec nxt1{};
        if (has_nxt && use_smem_out && tile > 0 && rec_state) {
            nxt0 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride);
            nxt1 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride +
                                                              k_head_dim);
        }

        const bool need_load = (tile == 0) || !use_smem_out;
        for (int base = 0; base < valid; base += k_v128_chunk) {
            const int chunk = min(k_v128_chunk, valid - base);
            if (need_load) {
                if (wid < chunk) {
                    const std::size_t t_row = row_base + static_cast<std::size_t>(base + wid);
                    Vec qv_p = V::load_bf16(q + t_row * q_stride +
                                            static_cast<std::size_t>(hk) * k_head_dim + i0);
                    Vec kv_p = V::load_bf16(k + t_row * k_stride +
                                            static_cast<std::size_t>(hk) * k_head_dim + i0);
                    reinterpret_cast<uint2*>(s_v[wid])[lane] = *reinterpret_cast<const uint2*>(
                        v + t_row * v_stride + static_cast<std::size_t>(h) * k_head_dim + i0);
                    const float qinv_p =
                        rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    s_q[wid][lane] = V::scale(qv_p, qinv_p);
                    s_k[wid][lane] = V::scale(kv_p, kinv_p);
                    if (lane == 0) {
                        const std::size_t gh = t_row * gate_stride + h;
                        s_decay[wid] =
                            expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                        s_beta[wid] = detail::sigmoid_f32(__bfloat162float(b_gate[gh]));
                    }
                }
                __syncthreads();
            }
            if (has_nxt && tile == 0 && use_smem_out && rec_state) {
                nxt0 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride);
                nxt1 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride +
                                                                  k_head_dim);
            }

            for (int c = 0; c < chunk; ++c) {
                const std::size_t t_row = row_base + static_cast<std::size_t>(base + c);
                __nv_bfloat16* const dst =
                    use_smem_out
                        ? &s_out[c][j0]
                        : (out + (t_row * static_cast<std::size_t>(v_heads) + h) * k_head_dim + j0);
                gdn_step_2rows_out<V>(cur0, cur1, s_q[c][lane], s_k[c][lane], s_decay[c], s_beta[c],
                                      __bfloat162float(s_v[c][j0 + owned_r]), lane, dst);
            }
            if (!use_smem_out) __syncthreads();
        }

        if (update_state && rec_state) {
            V::template store_state<k_evict_state>(rec_state + off0, cur0);
            V::template store_state<k_evict_state>(rec_state + off0 + k_head_dim, cur1);
        }
        if (has_nxt) {
            if (use_smem_out) {
                cur0 = nxt0;
                cur1 = nxt1;
            } else if (rec_state) {
                cur0 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride);
                cur1 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride +
                                                                  k_head_dim);
            } else {
                cur0 = V::zero();
                cur1 = V::zero();
            }
        }
    }

    __syncthreads();
    for (int r = wid; r < m_stride; r += k_v128_warps) {
        const std::size_t t_row = row_base + static_cast<std::size_t>(r);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const std::size_t row_base_off = static_cast<std::size_t>(row) * k_head_dim;
        if (r < valid) {
            const std::size_t z_off = t_row * z_stride + static_cast<std::size_t>(h) * k_head_dim;
            const __nv_bfloat16* const src = use_smem_out ? s_out[r] : (out + row_base_off);
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
                src, z + z_off, norm_w, row, eps, out + row_base_off, q8_qs, q8_ds, lane,
                gate_silu);
        } else {
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + row_base_off, q8_qs, q8_ds, lane);
        }
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_v128_threads, 1)
#else
__global__ void __launch_bounds__(k_v128_threads, 2)
#endif
conv1d_recurrent_verify_norm_gated_batched_v128_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ qkv_conv_stash, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b_gate, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, bool a_is_neg_exp, int gate_stride,
    const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev, const __nv_bfloat16* __restrict__ z,
    int z_stride, const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int k_heads, int v_heads, int v_per_k,
    int m_stride, float eps, bool save_conv_snapshots, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_conv_threads_cta = 3 * k_head_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ __align__(16) float s_q[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) float s_k[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_v128_chunk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_v128_chunk][k_head_dim];
    __shared__ float s_decay[k_v128_chunk];
    __shared__ float s_beta[k_v128_chunk];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk = detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const int role = tid >> 7;
    const int ch_d = tid & 127;
    int conv_ch = 0;
    bool write_ch = false;
    if (role == 0) {
        conv_ch = hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 1) {
        conv_ch = key_dim + hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 2) {
        conv_ch = 2 * key_dim + h * k_head_dim + ch_d;
        write_ch = true;
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const int valid =
        !lane_ctrl.active
            ? 0
            : (lane_ctrl.m_valid < 0 ? 0
                                     : (lane_ctrl.m_valid > m_stride ? m_stride
                                                                     : lane_ctrl.m_valid));
    const bool write_qkv_all = (qkv_conv_stash != nullptr) && (tid < k_conv_threads_cta) && write_ch;
    if (valid == 0) {
        if (write_qkv_all) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            for (int r = 0; r < m_stride; ++r) {
                qkv_conv_stash[(row_base + static_cast<std::size_t>(r)) * qkv_dim_sz + conv_ch] =
                    zero_bf16;
            }
        }
        for (int r = wid; r < m_stride; r += k_v128_warps) {
            const int row = static_cast<int>(row_base + static_cast<std::size_t>(r)) * v_heads + h;
            const std::size_t out_off = static_cast<std::size_t>(row) * k_head_dim;
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + out_off, q8_qs, q8_ds, lane);
        }
        pdl_trigger();
        return;
    }

    const BatchSlotPointers slot = slots_dev[lane_ctrl.phys_slot];
    const float* const conv_state = slot.conv_state;
    float* const conv_snap = save_conv_snapshots ? slot.conv_snap : nullptr;
    const float* const rec_state = slot.rec_state;
    const bool use_smem_out = (valid <= k_v128_chunk);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t head_base =
        static_cast<std::size_t>(h) * state_head_stride +
        static_cast<std::size_t>(wid * k_v128_rows_per_warp) * k_head_dim +
        static_cast<std::size_t>(i0);
    constexpr std::size_t k_tile_stride = static_cast<std::size_t>(k_v128_tile_rows) * k_head_dim;

    if (use_smem_out) {
        Vec cur0 = rec_state ? V::template load_state_256b<k_evict_state>(rec_state + head_base)
                             : V::zero();
        Vec cur1 = rec_state ? V::template load_state_256b<k_evict_state>(rec_state + head_base +
                                                                          k_head_dim)
                             : V::zero();

        if (tid < k_conv_threads_cta) {
            float h0 = conv_state ? conv_state[0u * qkv_dim_sz + conv_ch] : 0.0f;
            float h1 = conv_state ? conv_state[1u * qkv_dim_sz + conv_ch] : 0.0f;
            float h2 = conv_state ? conv_state[2u * qkv_dim_sz + conv_ch] : 0.0f;
            const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
            const bool write_snap = (conv_snap != nullptr) && write_ch;
            for (int c = 0; c < valid; ++c) {
                const std::size_t t_row = row_base + static_cast<std::size_t>(c);
                const float xt = __bfloat162float(qkv_raw[t_row * qkv_stride + conv_ch]);
                const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                h0 = h1;
                h1 = h2;
                h2 = xt;
                if (write_snap) {
                    const std::size_t snap_base =
                        static_cast<std::size_t>(c) * 3u * qkv_dim_sz + conv_ch;
                    conv_snap[snap_base + 0u * qkv_dim_sz] = h0;
                    conv_snap[snap_base + 1u * qkv_dim_sz] = h1;
                    conv_snap[snap_base + 2u * qkv_dim_sz] = h2;
                }
                const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(detail::silu_f32(acc));
                if (write_qkv_all) qkv_conv_stash[t_row * qkv_dim_sz + conv_ch] = y_bf16;
                if (role == 0) {
                    s_q[c][ch_d] = __bfloat162float(y_bf16);
                } else if (role == 1) {
                    s_k[c][ch_d] = __bfloat162float(y_bf16);
                } else {
                    s_v[c][ch_d] = y_bf16;
                }
            }
            if (write_qkv_all) {
                const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
                for (int c = valid; c < m_stride; ++c) {
                    qkv_conv_stash[(row_base + static_cast<std::size_t>(c)) * qkv_dim_sz +
                                   conv_ch] = zero_bf16;
                }
            }
        } else if (tid < k_conv_threads_cta + valid) {
            const int c = tid - k_conv_threads_cta;
            const std::size_t gh = (row_base + static_cast<std::size_t>(c)) * gate_stride + h;
            s_decay[c] = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            s_beta[c] = detail::sigmoid_f32(__bfloat162float(b_gate[gh]));
        }
        __syncthreads();

        if (wid < valid) {
            Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
            Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
            reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
        }
        __syncthreads();

#pragma unroll 1
        for (int tile = 0; tile < k_v128_tiles; ++tile) {
            const std::size_t off0 = head_base + static_cast<std::size_t>(tile) * k_tile_stride;
            const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
            const bool has_nxt = (tile + 1 < k_v128_tiles);
            Vec nxt0{};
            Vec nxt1{};
            if (has_nxt && rec_state) {
                nxt0 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride);
                nxt1 = V::template load_state_256b<k_evict_state>(rec_state + off0 + k_tile_stride +
                                                                  k_head_dim);
            }
#pragma unroll 1
            for (int c = 0; c < valid; ++c) {
                gdn_step_2rows_out<V>(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                      reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                      s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                      &s_out[c][j0]);
            }
            if (has_nxt) {
                cur0 = nxt0;
                cur1 = nxt1;
            }
        }
    } else {
#pragma unroll 1
        for (int tile = 0; tile < k_v128_tiles; ++tile) {
            const std::size_t off0 = head_base + static_cast<std::size_t>(tile) * k_tile_stride;
            const int j0 = tile * k_v128_tile_rows + wid * k_v128_rows_per_warp;
            const bool has_nxt = (tile + 1 < k_v128_tiles);
            Vec cur0 = rec_state ? V::template load_state_256b<k_evict_state>(rec_state + off0)
                                 : V::zero();
            Vec cur1 = rec_state ? V::template load_state_256b<k_evict_state>(rec_state + off0 +
                                                                              k_head_dim)
                                 : V::zero();
            float h0 = 0.0f;
            float h1 = 0.0f;
            float h2 = 0.0f;
            if (tid < k_conv_threads_cta && conv_state != nullptr) {
                h0 = conv_state[0u * qkv_dim_sz + conv_ch];
                h1 = conv_state[1u * qkv_dim_sz + conv_ch];
                h2 = conv_state[2u * qkv_dim_sz + conv_ch];
            }

            const bool write_qkv_tile = (tile == 0) && write_qkv_all;
            const bool write_snap_tile = (tile == 0) && (conv_snap != nullptr) && write_ch;
            for (int base = 0; base < valid; base += k_v128_chunk) {
                const int chunk = min(k_v128_chunk, valid - base);
                if (tid < k_conv_threads_cta) {
                    const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
                    for (int c = 0; c < chunk; ++c) {
                        const std::size_t t_row = row_base + static_cast<std::size_t>(base + c);
                        const float xt = __bfloat162float(qkv_raw[t_row * qkv_stride + conv_ch]);
                        const float acc = fmaf(cw.w, xt, fmaf(cw.z, h2, fmaf(cw.y, h1, cw.x * h0)));
                        h0 = h1;
                        h1 = h2;
                        h2 = xt;
                        if (write_snap_tile) {
                            const std::size_t snap_base =
                                static_cast<std::size_t>(base + c) * 3u * qkv_dim_sz + conv_ch;
                            conv_snap[snap_base + 0u * qkv_dim_sz] = h0;
                            conv_snap[snap_base + 1u * qkv_dim_sz] = h1;
                            conv_snap[snap_base + 2u * qkv_dim_sz] = h2;
                        }
                        const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(detail::silu_f32(acc));
                        if (write_qkv_tile) qkv_conv_stash[t_row * qkv_dim_sz + conv_ch] = y_bf16;
                        if (role == 0) {
                            s_q[c][ch_d] = __bfloat162float(y_bf16);
                        } else if (role == 1) {
                            s_k[c][ch_d] = __bfloat162float(y_bf16);
                        } else {
                            s_v[c][ch_d] = y_bf16;
                        }
                    }
                } else if (tid < k_conv_threads_cta + chunk) {
                    const int c = tid - k_conv_threads_cta;
                    const std::size_t gh =
                        (row_base + static_cast<std::size_t>(base + c)) * gate_stride + h;
                    s_decay[c] =
                        expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                    s_beta[c] = detail::sigmoid_f32(__bfloat162float(b_gate[gh]));
                }
                __syncthreads();

                if (wid < chunk) {
                    Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
                    Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
                    const float qinv_p =
                        rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
                    reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
                }
                __syncthreads();

                for (int c = 0; c < chunk; ++c) {
                    const std::size_t t_row = row_base + static_cast<std::size_t>(base + c);
                    __nv_bfloat16* const dst =
                        out + (t_row * static_cast<std::size_t>(v_heads) + h) * k_head_dim + j0;
                    gdn_step_2rows_out<V>(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                          reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                          s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                          dst);
                }
                if (base + k_v128_chunk < valid || has_nxt) __syncthreads();
            }
            if (write_qkv_tile) {
                const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
                for (int c = valid; c < m_stride; ++c) {
                    qkv_conv_stash[(row_base + static_cast<std::size_t>(c)) * qkv_dim_sz +
                                   conv_ch] = zero_bf16;
                }
            }
        }
    }

    __syncthreads();
    for (int r = wid; r < m_stride; r += k_v128_warps) {
        const std::size_t t_row = row_base + static_cast<std::size_t>(r);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const std::size_t row_base_off = static_cast<std::size_t>(row) * k_head_dim;
        if (r < valid) {
            const std::size_t z_off = t_row * z_stride + static_cast<std::size_t>(h) * k_head_dim;
            const __nv_bfloat16* const src = use_smem_out ? s_out[r] : (out + row_base_off);
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
                src, z + z_off, norm_w, row, eps, out + row_base_off, q8_qs, q8_ds, lane,
                gate_silu);
        } else {
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + row_base_off, q8_qs, q8_ds, lane);
        }
    }
    pdl_trigger();
}

template <int k_head_dim, bool k_tiled_heads, bool k_fused_gates, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_replay_batched_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, int k_stride,
    int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int ba_stride,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev,
    const int32_t* __restrict__ accepted_idx_dev, int k_heads, int v_heads, int v_per_k,
    int m_stride, float eps) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
        (void)v_heads;
    } else {
        (void)a;
        (void)b;
        (void)ba_stride;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }

    pdl_wait();
    const int batch_idx = static_cast<int>(blockIdx.z);
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    if (!lane_ctrl.active) {
        pdl_trigger();
        return;
    }
    const int acc = accepted_idx_dev ? accepted_idx_dev[batch_idx] : lane_ctrl.accepted_idx;
    if (acc < 0) {
        pdl_trigger();
        return;
    }
    float* const rec_state = slots_dev[lane_ctrl.phys_slot].rec_state;
    if (!rec_state) {
        pdl_trigger();
        return;
    }

    const int clen = (acc < (m_stride - 1) ? acc : (m_stride - 1)) + 1;
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

    __shared__ __align__(16) float4 s_k_c[k_head_dim == 128 ? k_commit_chunk : 1]
                                         [k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_commit_chunk : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_commit_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_commit_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int t0 = 0; t0 < clen; t0 += k_commit_chunk) {
            const int chunk = min(k_commit_chunk, clen - t0);
            for (int c = wid; c < chunk; c += k_warps) {
                const std::size_t row = row_base + static_cast<std::size_t>(t0 + c);
                Vec kv_p = V::load_bf16(k + row * k_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v[row * v_stride + static_cast<std::size_t>(h) * k_head_dim + j_base +
                          lane]);
                }
                if (lane == 0) {
                    if constexpr (k_fused_gates) {
                        const std::size_t gh = row * ba_stride + h;
                        s_decay_c[c] =
                            expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                        s_beta_c[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
                    } else {
                        const std::size_t gh = row * v_heads + h;
                        s_decay_c[c] = expf(g[gh]);
                        s_beta_c[c] = beta[gh];
                    }
                }
            }
            __syncthreads();
            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                s0 = V::scale(s0, s_decay_c[c]);
                s1 = V::scale(s1, s_decay_c[c]);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * s_beta_c[c];
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (t0 + k_commit_chunk < clen) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        (void)s_k_c;
        (void)s_v_c;
        (void)s_decay_c;
        (void)s_beta_c;
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int t = 0; t < clen; ++t) {
            const std::size_t row = row_base + static_cast<std::size_t>(t);
            Vec kv = V::load_bf16(k + row * k_stride + static_cast<std::size_t>(hk) * k_head_dim +
                                  i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            float decay;
            float beta_t;
            if constexpr (k_fused_gates) {
                const std::size_t gh = row * ba_stride + h;
                decay = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
            } else {
                const std::size_t gh = row * v_heads + h;
                decay = expf(g[gh]);
                beta_t = beta[gh];
            }
            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off = row * v_stride + static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_off));
            s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
            s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_trigger();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_replay_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                   const BatchLaneControl* __restrict__ lanes_dev,
                                   const int32_t* __restrict__ accepted_idx_dev,
                                   const __nv_bfloat16* const* __restrict__ conv_out_dev,
                                   const __nv_bfloat16* const* __restrict__ a_dev,
                                   const __nv_bfloat16* const* __restrict__ b_dev,
                                   const float* const* __restrict__ a_log_dev,
                                   const float* const* __restrict__ dt_bias_dev,
                                   const int32_t* __restrict__ ba_stride_dev, int b_bucket,
                                   int m_stride, int k_heads, int v_per_k, int key_dim,
                                   int qkv_dim, int ba_stride, float eps, bool a_is_neg_exp) {
    pdl_wait();
    const int zb = static_cast<int>(blockIdx.z);
    const int layer = zb / b_bucket;
    const int batch_idx = zb - layer * b_bucket;

    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    if (!lane_ctrl.active) {
        pdl_trigger();
        return;
    }
    const int acc = accepted_idx_dev ? accepted_idx_dev[batch_idx] : lane_ctrl.accepted_idx;
    if (acc < 0) {
        pdl_trigger();
        return;
    }
    const BatchSlotPointers* const layer_slots = slots_dev[layer];
    if (!layer_slots) {
        pdl_trigger();
        return;
    }
    float* const rec_state = layer_slots[lane_ctrl.phys_slot].rec_state;
    if (!rec_state) {
        pdl_trigger();
        return;
    }

    const int clen = (acc < (m_stride - 1) ? acc : (m_stride - 1)) + 1;
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    __shared__ __align__(16) float4 s_k_c[k_head_dim == 128 ? k_commit_chunk : 1]
                                         [k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_commit_chunk : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_commit_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_commit_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int t0 = 0; t0 < clen; t0 += k_commit_chunk) {
            const int chunk = min(k_commit_chunk, clen - t0);
            for (int c = wid; c < chunk; c += k_warps) {
                const std::size_t row = row_base + static_cast<std::size_t>(t0 + c);
                Vec kv_p = V::load_bf16(k + row * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v[row * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j_base +
                          lane]);
                }
                if (lane == 0) {
                    const std::size_t gh = row * layer_ba_stride + h;
                    s_decay_c[c] =
                        expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                    s_beta_c[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
                }
            }
            __syncthreads();
            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                s0 = V::scale(s0, s_decay_c[c]);
                s1 = V::scale(s1, s_decay_c[c]);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * s_beta_c[c];
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (t0 + k_commit_chunk < clen) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        (void)s_k_c;
        (void)s_v_c;
        (void)s_decay_c;
        (void)s_beta_c;
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int t = 0; t < clen; ++t) {
            const std::size_t row = row_base + static_cast<std::size_t>(t);
            Vec kv = V::load_bf16(k + row * qkv_dim + static_cast<std::size_t>(hk) * k_head_dim +
                                  i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const std::size_t gh = row * layer_ba_stride + h;
            const float decay =
                expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            const float beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off = row * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_off));
            s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
            s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(k_snap_threads)
commit_conv_snap_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                      const BatchLaneControl* __restrict__ lanes_dev,
                                      const int32_t* __restrict__ accepted_idx_dev, int m_stride,
                                      std::size_t state_elems) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_snap_threads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= state_elems) return;

    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    if (!lane.active) return;

    const int acc = accepted_idx_dev ? accepted_idx_dev[b] : lane.accepted_idx;
    if (acc < 0) return;

    const BatchSlotPointers* const layer_slots = slots_dev[blockIdx.z];
    if (!layer_slots) return;
    const BatchSlotPointers slot = layer_slots[lane.phys_slot];
    if (!slot.conv_state || !slot.conv_snap) return;

    const int last_idx = acc < (m_stride - 1) ? acc : (m_stride - 1);
    slot.conv_state[idx] =
        slot.conv_snap[static_cast<std::size_t>(last_idx) * state_elems + idx];
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, bool k_evict_state>
void dispatch_recurrent_kernel(dim3 grid, const Shape& shape, const __nv_bfloat16* q,
                               const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                               int k_stride, int v_stride, const float* g, const float* beta,
                               const __nv_bfloat16* a, const __nv_bfloat16* b, int gate_stride,
                               const float* a_log, const float* dt_bias, bool a_is_neg_exp,
                               const float* state_in, float* state_out, float* state_snapshots,
                               OutT* out, int tokens, int eff_commit, cudaStream_t stream) {
    const bool use_pdl = detail::pdl_device_enabled();
    if (tokens == 1 && state_snapshots == nullptr && eff_commit == 1 && state_in != nullptr &&
        state_out != nullptr) {
        detail::launch_maybe_pdl(
            recurrent_step_m1_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates, k_evict_state>,
            grid, dim3(k_threads), 0, stream, use_pdl, q, k, v, g, beta, a, b, a_log, dt_bias,
            a_is_neg_exp, state_in, state_out, out, shape.k_heads, shape.v_per_k(), shape.rms_eps);
        return;
    }
    detail::launch_maybe_pdl(
        recurrent_step_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates, k_evict_state>, grid,
        dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
        a_log, dt_bias, a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, out,
        shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps, eff_commit);
}

template <int k_head_dim, class OutT, bool k_fused_gates>
void dispatch_recurrent_flags(bool tiled, bool evict, dim3 grid, const Shape& shape,
                              const __nv_bfloat16* q, const __nv_bfloat16* k,
                              const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                              const float* g, const float* beta, const __nv_bfloat16* a,
                              const __nv_bfloat16* b, int gate_stride, const float* a_log,
                              const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                              float* state_out, float* state_snapshots, OutT* out, int tokens,
                              int eff_commit, cudaStream_t stream) {
    if (tiled) {
        if (evict) {
            dispatch_recurrent_kernel<k_head_dim, OutT, true, k_fused_gates, true>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, gate_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        } else {
            dispatch_recurrent_kernel<k_head_dim, OutT, true, k_fused_gates, false>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, gate_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        }
    } else if (evict) {
        dispatch_recurrent_kernel<k_head_dim, OutT, false, k_fused_gates, true>(
            grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, gate_stride, a_log,
            dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens, eff_commit,
            stream);
    } else {
        dispatch_recurrent_kernel<k_head_dim, OutT, false, k_fused_gates, false>(
            grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, gate_stride, a_log,
            dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens, eff_commit,
            stream);
    }
}

template <class OutT, bool k_fused_gates>
void launch_recurrent(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                      const float* g, const float* beta, const __nv_bfloat16* a,
                      const __nv_bfloat16* b, int ba_stride, const float* a_log,
                      const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                      float* state_out, OutT* out, int tokens, cudaStream_t stream,
                      float* state_snapshots, int commit_tokens) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (commit_tokens > tokens) {
        throw std::invalid_argument("gdn::recurrent_step: commit_tokens exceeds tokens");
    }
    if (tokens == 0) return;
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::recurrent_step_fused: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::recurrent_step: null g or beta pointer");
        }
    }

    const int eff_ba_stride = (k_fused_gates && ba_stride > 0) ? ba_stride : shape.v_heads;
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;

    if (shape.head_dim == 128) {
        dispatch_recurrent_flags<128, OutT, k_fused_gates>(
            tiled, evict, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
            eff_ba_stride, a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out,
            tokens, eff_commit, stream);
    } else {
        dispatch_recurrent_flags<64, OutT, k_fused_gates>(
            tiled, evict, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
            eff_ba_stride, a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out,
            tokens, eff_commit, stream);
    }
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_conv_norm_m1(const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w,
                         float* conv_state, const __nv_bfloat16* a, const __nv_bfloat16* b,
                         const float* a_log, const float* dt_bias, bool a_is_neg_exp,
                         const float* state_in, float* state_out, const __nv_bfloat16* z,
                         const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
                         int32_t* head_counters, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    detail::launch_maybe_pdl(
        recurrent_step_conv_norm_gated_128_kernel<k_tiled_heads, k_emit_q8, k_evict_state>, grid,
        dim3(k_threads), 0, stream, detail::pdl_device_enabled(), qkv_raw, conv_w, conv_state, a, b,
        a_log, dt_bias, a_is_neg_exp, state_in, state_out, z, norm_w, out, q8_qs,
        reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
        shape.v_per_k(), shape.rms_eps, shape.gate_act == GateAct::silu);
}

template <bool k_emit_q8>
bool launch_recurrent_step_conv_norm_gated_impl(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    cudaStream_t stream) {
    if (shape.k_heads <= 0 || shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument("gdn::recurrent_step_conv_norm_gated: invalid head counts");
    }
    if (!qkv_raw || !conv_w || !conv_state || !a || !b || !a_log || !dt_bias || !z || !norm_w ||
        !out) {
        throw std::invalid_argument("gdn::recurrent_step_conv_norm_gated: null pointer");
    }
    const bool aligned =
        ((reinterpret_cast<std::uintptr_t>(qkv_raw) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(conv_state) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u) &&
        (state_in == nullptr || (reinterpret_cast<std::uintptr_t>(state_in) & 15u) == 0u) &&
        (state_out == nullptr || (reinterpret_cast<std::uintptr_t>(state_out) & 15u) == 0u);
    if (shape.head_dim != 128 || shape.conv_k != 4 || !aligned || head_counters == nullptr) {
        return false;
    }
    if constexpr (k_emit_q8) {
        if (q8_qs == nullptr || q8_ds == nullptr) return false;
    }
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;
    if (tiled) {
        if (evict) {
            launch_conv_norm_m1<true, k_emit_q8, true>(
                shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in,
                state_out, z, norm_w, out, q8_qs, q8_ds, head_counters, stream);
        } else {
            launch_conv_norm_m1<true, k_emit_q8, false>(
                shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in,
                state_out, z, norm_w, out, q8_qs, q8_ds, head_counters, stream);
        }
    } else if (evict) {
        launch_conv_norm_m1<false, k_emit_q8, true>(
            shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in,
            state_out, z, norm_w, out, q8_qs, q8_ds, head_counters, stream);
    } else {
        launch_conv_norm_m1<false, k_emit_q8, false>(
            shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in,
            state_out, z, norm_w, out, q8_qs, q8_ds, head_counters, stream);
    }
    return true;
}

template <int k_head_dim, bool k_tiled_heads>
void launch_commit_replay_evict(bool evict, dim3 grid, const ReplayCommitParams& params,
                                int eff_ba_stride, int commit_len, const int32_t* commit_len_dev,
                                cudaStream_t stream) {
    const bool use_pdl = detail::pdl_device_enabled();
    if (evict) {
        detail::launch_maybe_pdl(
            commit_replay_ssm_kernel<k_head_dim, k_tiled_heads, true>, grid, dim3(k_threads), 0,
            stream, use_pdl, params.states_dev, params.conv_out_dev, params.a_dev, params.b_dev,
            params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev, params.shape.k_heads,
            params.shape.v_per_k(), params.shape.key_dim(), params.shape.qkv_dim(), eff_ba_stride,
            params.shape.rms_eps, params.a_is_neg_exp, commit_len, commit_len_dev);
    } else {
        detail::launch_maybe_pdl(
            commit_replay_ssm_kernel<k_head_dim, k_tiled_heads, false>, grid, dim3(k_threads), 0,
            stream, use_pdl, params.states_dev, params.conv_out_dev, params.a_dev, params.b_dev,
            params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev, params.shape.k_heads,
            params.shape.v_per_k(), params.shape.key_dim(), params.shape.qkv_dim(), eff_ba_stride,
            params.shape.rms_eps, params.a_is_neg_exp, commit_len, commit_len_dev);
    }
}

template <int k_head_dim, class OutT, bool k_fused_gates>
void dispatch_recurrent_batched_flags(
    bool tiled, bool evict, dim3 grid, const Shape& shape, const __nv_bfloat16* q,
    const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
    const float* g, const float* beta, const __nv_bfloat16* a, const __nv_bfloat16* b,
    int ba_stride, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, OutT* out, int m_stride,
    bool update_state, cudaStream_t stream) {
    const bool use_pdl = detail::pdl_device_enabled();
    if (tiled) {
        if (evict) {
            detail::launch_maybe_pdl(
                recurrent_step_batched_kernel<k_head_dim, OutT, true, k_fused_gates, true>, grid,
                dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta,
                a, b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps,
                update_state);
        } else {
            detail::launch_maybe_pdl(
                recurrent_step_batched_kernel<k_head_dim, OutT, true, k_fused_gates, false>, grid,
                dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta,
                a, b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps,
                update_state);
        }
    } else if (evict) {
        detail::launch_maybe_pdl(
            recurrent_step_batched_kernel<k_head_dim, OutT, false, k_fused_gates, true>, grid,
            dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta, a,
            b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps, update_state);
    } else {
        detail::launch_maybe_pdl(
            recurrent_step_batched_kernel<k_head_dim, OutT, false, k_fused_gates, false>, grid,
            dim3(k_threads), 0, stream, use_pdl, q, k, v, q_stride, k_stride, v_stride, g, beta, a,
            b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps, update_state);
    }
}

template <class OutT, bool k_fused_gates>
void launch_recurrent_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                              const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                              const float* g, const float* beta, const __nv_bfloat16* a,
                              const __nv_bfloat16* b, int ba_stride, const float* a_log,
                              const float* dt_bias, bool a_is_neg_exp,
                              const BatchSlotPointers* slots_dev,
                              const BatchLaneControl* lanes_dev, OutT* out, int b_bucket,
                              int m_stride, cudaStream_t stream, bool update_state) {
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument("gdn::recurrent_step_batched: invalid batch or stride");
    }
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out,
                                 b_bucket * m_stride);
    if (b_bucket == 0) return;
    if (!slots_dev || !lanes_dev) {
        throw std::invalid_argument("gdn::recurrent_step_batched: null slots or lanes pointer");
    }
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::recurrent_step_batched: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::recurrent_step_batched: null g or beta pointer");
        }
    }

    const int eff_ba_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if constexpr (k_fused_gates) {
        if (eff_ba_stride < shape.v_heads) {
            throw std::invalid_argument(
                "gdn::recurrent_step_batched: ba_stride smaller than v_heads");
        }
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(b_bucket));
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;

    if (shape.head_dim == 128) {
        dispatch_recurrent_batched_flags<128, OutT, k_fused_gates>(
            tiled, evict, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
            eff_ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride,
            update_state, stream);
    } else {
        dispatch_recurrent_batched_flags<64, OutT, k_fused_gates>(
            tiled, evict, grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
            eff_ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride,
            update_state, stream);
    }
}

template <int k_head_dim, bool k_fused_gates>
void dispatch_commit_replay_single_flags(
    bool tiled, bool evict, dim3 grid, const Shape& shape, const __nv_bfloat16* k,
    const __nv_bfloat16* v, int k_stride, int v_stride, const float* g, const float* beta,
    const __nv_bfloat16* a, const __nv_bfloat16* b, int ba_stride, const float* a_log,
    const float* dt_bias, bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
    const BatchLaneControl* lanes_dev, const int32_t* accepted_idx_dev, int m_stride,
    cudaStream_t stream) {
    const bool use_pdl = detail::pdl_device_enabled();
    if (tiled) {
        if (evict) {
            detail::launch_maybe_pdl(
                commit_replay_batched_kernel<k_head_dim, true, k_fused_gates, true>, grid,
                dim3(k_threads), 0, stream, use_pdl, k, v, k_stride, v_stride, g, beta, a, b,
                ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev,
                shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps);
        } else {
            detail::launch_maybe_pdl(
                commit_replay_batched_kernel<k_head_dim, true, k_fused_gates, false>, grid,
                dim3(k_threads), 0, stream, use_pdl, k, v, k_stride, v_stride, g, beta, a, b,
                ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev,
                shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps);
        }
    } else if (evict) {
        detail::launch_maybe_pdl(
            commit_replay_batched_kernel<k_head_dim, false, k_fused_gates, true>, grid,
            dim3(k_threads), 0, stream, use_pdl, k, v, k_stride, v_stride, g, beta, a, b, ba_stride,
            a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads,
            shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps);
    } else {
        detail::launch_maybe_pdl(
            commit_replay_batched_kernel<k_head_dim, false, k_fused_gates, false>, grid,
            dim3(k_threads), 0, stream, use_pdl, k, v, k_stride, v_stride, g, beta, a, b, ba_stride,
            a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads,
            shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps);
    }
}

template <bool k_fused_gates>
void launch_commit_replay_single_batched(
    const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v, int k_stride, int v_stride,
    const float* g, const float* beta, const __nv_bfloat16* a, const __nv_bfloat16* b,
    int ba_stride, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, int b_bucket,
    int m_stride, cudaStream_t stream, const int32_t* accepted_idx_dev) {
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument("gdn::commit_replay_batched: invalid batch or stride");
    }
    detail::validate_delta_shape(shape, k, k, v, k_stride, k_stride, v_stride, slots_dev,
                                 b_bucket * m_stride);
    if (b_bucket == 0) return;
    if (!lanes_dev) {
        throw std::invalid_argument("gdn::commit_replay_batched: null lanes_dev pointer");
    }
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::commit_replay_batched: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::commit_replay_batched: null g or beta pointer");
        }
    }

    const int eff_ba_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if constexpr (k_fused_gates) {
        if (eff_ba_stride < shape.v_heads) {
            throw std::invalid_argument(
                "gdn::commit_replay_batched: ba_stride smaller than v_heads");
        }
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows),
                    static_cast<unsigned>(b_bucket));
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;

    if (shape.head_dim == 128) {
        dispatch_commit_replay_single_flags<128, k_fused_gates>(
            tiled, evict, grid, shape, k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
            a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, m_stride, stream);
    } else {
        dispatch_commit_replay_single_flags<64, k_fused_gates>(
            tiled, evict, grid, shape, k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
            a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, m_stride, stream);
    }
}

template <int k_head_dim>
void dispatch_commit_replay_multi_flags(bool tiled, bool evict, dim3 grid,
                                        const BatchReplayCommitParams& params, int eff_ba_stride,
                                        cudaStream_t stream) {
    const Shape& s = params.shape;
    const bool use_pdl = detail::pdl_device_enabled();
    if (tiled) {
        if (evict) {
            detail::launch_maybe_pdl(
                commit_replay_multi_batched_kernel<k_head_dim, true, true>, grid, dim3(k_threads),
                0, stream, use_pdl, params.slots_dev, params.lanes_dev, params.accepted_idx_dev,
                params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev,
                params.dt_bias_dev, params.ba_stride_dev, params.b_bucket, params.m_stride,
                s.k_heads, s.v_per_k(), s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps,
                params.a_is_neg_exp);
        } else {
            detail::launch_maybe_pdl(
                commit_replay_multi_batched_kernel<k_head_dim, true, false>, grid, dim3(k_threads),
                0, stream, use_pdl, params.slots_dev, params.lanes_dev, params.accepted_idx_dev,
                params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev,
                params.dt_bias_dev, params.ba_stride_dev, params.b_bucket, params.m_stride,
                s.k_heads, s.v_per_k(), s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps,
                params.a_is_neg_exp);
        }
    } else if (evict) {
        detail::launch_maybe_pdl(
            commit_replay_multi_batched_kernel<k_head_dim, false, true>, grid, dim3(k_threads), 0,
            stream, use_pdl, params.slots_dev, params.lanes_dev, params.accepted_idx_dev,
            params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
            params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
            s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
    } else {
        detail::launch_maybe_pdl(
            commit_replay_multi_batched_kernel<k_head_dim, false, false>, grid, dim3(k_threads), 0,
            stream, use_pdl, params.slots_dev, params.lanes_dev, params.accepted_idx_dev,
            params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
            params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
            s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
    }
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_fused_norm_gated_128(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const float* state_in, float* state_out, float* state_snapshots, const __nv_bfloat16* z,
    int eff_z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
    int32_t* head_counters, int tokens, int eff_commit, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_cta_rows));
    detail::launch_maybe_pdl(
        recurrent_step_norm_gated_128_kernel<k_tiled_heads, k_emit_q8, k_evict_state>, grid,
        dim3(k_threads), 0, stream, detail::pdl_device_enabled(), q, k, v, q_stride, k_stride,
        v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, state_in, state_out,
        state_snapshots, z, eff_z_stride, norm_w, out, q8_qs, reinterpret_cast<float2*>(q8_ds),
        head_counters, shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps,
        eff_commit, shape.gate_act == GateAct::silu);
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_verify_norm_gated_g16(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const float* rec_state_in, const __nv_bfloat16* z, int eff_z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_c16_cta_rows));
    detail::launch_maybe_pdl(
        conv1d_recurrent_verify_norm_gated_128_g16_kernel<k_tiled_heads, k_emit_q8, k_evict_state>,
        grid, dim3(k_c16_threads), 0, stream, detail::pdl_device_enabled(), qkv_raw, qkv_stride,
        conv_w, conv_state_in, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias,
        a_is_neg_exp, gate_stride, rec_state_in, z, eff_z_stride, norm_w, out, q8_qs,
        reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
        shape.v_per_k(), tokens, shape.rms_eps, shape.gate_act == GateAct::silu);
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_rec_norm_batched_v128(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, const __nv_bfloat16* z,
    int eff_z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
    int b_bucket, int m_stride, bool update_state, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u, static_cast<unsigned>(b_bucket));
    detail::launch_maybe_pdl(
        recurrent_step_norm_gated_batched_v128_kernel<k_tiled_heads, k_emit_q8, k_evict_state>,
        grid, dim3(k_v128_threads), 0, stream, detail::pdl_device_enabled(), q, k, v, q_stride,
        k_stride, v_stride, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev,
        z, eff_z_stride, norm_w, out, q8_qs, reinterpret_cast<float2*>(q8_ds), shape.k_heads,
        shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps, update_state,
        shape.gate_act == GateAct::silu);
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_verify_norm_batched_v128(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, const __nv_bfloat16* z,
    int eff_z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
    int b_bucket, int m_stride, bool save_conv_snapshots, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u, static_cast<unsigned>(b_bucket));
    detail::launch_maybe_pdl(
        conv1d_recurrent_verify_norm_gated_batched_v128_kernel<k_tiled_heads, k_emit_q8,
                                                               k_evict_state>,
        grid, dim3(k_v128_threads), 0, stream, detail::pdl_device_enabled(), qkv_raw, qkv_stride,
        conv_w, qkv_conv_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, slots_dev,
        lanes_dev, z, eff_z_stride, norm_w, out, q8_qs, reinterpret_cast<float2*>(q8_ds),
        shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride, shape.rms_eps,
        save_conv_snapshots, shape.gate_act == GateAct::silu);
}

constexpr int k_tree_batch_warps = 8;
constexpr int k_tree_batch_rows_per_warp = 2;
constexpr int k_tree_batch_tile_rows = k_tree_batch_warps * k_tree_batch_rows_per_warp;
constexpr int k_tree_batch_tiles = 128 / k_tree_batch_tile_rows;
constexpr int k_tree_batch_threads = k_tree_batch_warps * 32;

// All planner tables live in __shared__ to avoid local memory spills.
template <int k_max_n>
__device__ __forceinline__ void build_tree_plan_thread0(
    const int32_t* __restrict__ tree_parents, int n, int8_t (&s_parent)[k_max_n],
    int8_t (&s_load_slot)[k_max_n], int8_t (&s_save_slot)[k_max_n], int8_t& s_save_root,
    int8_t (&s_anc)[k_max_n][3], int8_t (&s_last_child)[k_max_n + 1],
    int8_t (&s_node_slot)[k_max_n + 1]) {
    constexpr int k_max_slots = (k_max_n + 1) / 2;
    for (int i = 0; i <= n; ++i) {
        s_last_child[i] = -1;
        s_node_slot[i] = -1;
    }
    for (int i = 0; i < n; ++i) {
        int p = tree_parents ? static_cast<int>(tree_parents[i]) : (i - 1);
        if (p < 0 || p >= i) p = -1;
        s_parent[i] = static_cast<int8_t>(p);
        s_last_child[p + 1] = static_cast<int8_t>(i);
        if (p < 0) {
            s_anc[i][0] = -3;
            s_anc[i][1] = -2;
            s_anc[i][2] = -1;
        } else {
            s_anc[i][0] = s_anc[p][1];
            s_anc[i][1] = s_anc[p][2];
            s_anc[i][2] = static_cast<int8_t>(p);
        }
    }
    uint32_t free_mask = (1u << k_max_slots) - 1u;
    auto alloc_slot = [&]() -> int8_t {
        const int sl = __ffs(static_cast<int>(free_mask)) - 1;
        if (sl >= 0 && sl < k_max_slots) {
            free_mask &= ~(1u << sl);
            return static_cast<int8_t>(sl);
        }
        return -1;
    };
    s_save_root = -1;
    if (static_cast<int>(s_last_child[0]) > 0) {
        const int8_t sl = alloc_slot();
        s_save_root = sl;
        s_node_slot[0] = sl;
    }
    int cur_owner = -1;
    for (int i = 0; i < n; ++i) {
        const int p = static_cast<int>(s_parent[i]);
        s_load_slot[i] = (cur_owner == p) ? static_cast<int8_t>(-1) : s_node_slot[p + 1];
        if (s_node_slot[p + 1] >= 0 && static_cast<int>(s_last_child[p + 1]) == i) {
            free_mask |= (1u << static_cast<int>(s_node_slot[p + 1]));
            s_node_slot[p + 1] = -1;
        }
        cur_owner = i;
        s_save_slot[i] = -1;
        if (static_cast<int>(s_last_child[i + 1]) > i + 1) {
            const int8_t sl = alloc_slot();
            s_save_slot[i] = sl;
            s_node_slot[i + 1] = sl;
        }
    }
}

constexpr int k_tree_c16_threads = k_c16_threads;

inline void configure_tree_smem_carveout(const void* kernel, std::size_t smem_bytes) {
    cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    const cudaError_t e1 = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    const cudaError_t e2 = cudaFuncSetAttribute(
        kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
        static_cast<int>(cudaSharedmemCarveoutMaxShared));
    if (swapped) {
        cudaStreamCaptureMode cur = prev;
        (void)cudaThreadExchangeStreamCaptureMode(&cur);
    }
    CUDA_CHECK(e1);
    CUDA_CHECK(e2);
}

template <int k_max_n, bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_has_fold>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_tree_c16_threads, k_max_n <= 5 ? 4 : 2)
#else
__global__ void __launch_bounds__(k_tree_c16_threads, k_max_n <= 8 ? 4 : 2)
#endif
conv1d_recurrent_verify_tree_norm_gated_128_g16_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in, float* __restrict__ conv_state_out,
    const __nv_bfloat16* __restrict__ prev_conv_in,
    const __nv_bfloat16* __restrict__ prev_conv_out, const __nv_bfloat16* __restrict__ prev_a,
    const __nv_bfloat16* __restrict__ prev_b, int prev_ba_stride,
    const int32_t* __restrict__ prev_path_nodes, const int32_t* __restrict__ prev_path_len_dev,
    int prev_path_len, int prev_max_nodes, float* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ qkv_conv_stash, __nv_bfloat16* __restrict__ conv_in_stash,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const float* __restrict__ rec_state_in, float* __restrict__ rec_state_io,
    const __nv_bfloat16* __restrict__ z, int z_stride, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds,
    int32_t* __restrict__ head_counters, int k_heads, int v_heads, int v_per_k, int tokens,
    const int32_t* __restrict__ tree_parents, float eps, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_max_slots = (k_max_n + 1) / 2;
    constexpr int k_alias_qk = (k_max_n >= 8) ? (k_max_slots - 1) : 0;
    constexpr int k_static_qk = k_max_n - k_alias_qk;
    constexpr int k_conv_threads_cta = 2 * k_head_dim + k_c16_cta_rows;
    constexpr std::size_t k_slot_bytes =
        static_cast<std::size_t>(k_c16_cta_rows) * k_head_dim * sizeof(float);
    constexpr std::size_t k_conv_hist_bytes =
        static_cast<std::size_t>(k_max_n + 3) * k_conv_threads_cta * sizeof(float);
    static_assert(k_conv_hist_bytes <= static_cast<std::size_t>(k_max_slots) * k_slot_bytes);
    static_assert(k_alias_qk == 0 ||
                  k_conv_hist_bytes <= static_cast<std::size_t>(k_max_slots - 1) * k_slot_bytes);
    static_assert(static_cast<std::size_t>(k_alias_qk) * 2u * k_head_dim * sizeof(float) <=
                  k_slot_bytes);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    extern __shared__ float4 s_dyn[];
    __shared__ int s_is_last;
    __shared__ __align__(16) float s_q[k_static_qk][k_head_dim];
    __shared__ __align__(16) float s_k[k_static_qk][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_max_n][k_c16_cta_rows];
    __shared__ float s_decay[k_max_n];
    __shared__ float s_beta[k_max_n];
    __shared__ int8_t s_parent[k_max_n];
    __shared__ int8_t s_load_slot[k_max_n];
    __shared__ int8_t s_save_slot[k_max_n];
    __shared__ int8_t s_save_root;
    __shared__ int8_t s_anc[k_max_n][3];
    __shared__ int8_t s_last_child[k_max_n + 1];
    __shared__ int8_t s_node_slot[k_max_n + 1];

    // Last state slot holds s_q/s_k[0..k_alias_qk-1] until step k_alias_qk-1 completes (disjoint liveness).
    float* const s_qk_alias = reinterpret_cast<float*>(
        s_dyn + static_cast<std::size_t>(k_max_slots - 1) * k_c16_rec_warps * 64u);
    auto q_row = [&](int c) -> float* {
        if constexpr (k_alias_qk > 0) {
            if (c < k_alias_qk) return s_qk_alias + static_cast<std::size_t>(c) * k_head_dim;
            return s_q[c - k_alias_qk];
        } else {
            return s_q[c];
        }
    };
    auto k_row = [&](int c) -> float* {
        if constexpr (k_alias_qk > 0) {
            if (c < k_alias_qk) {
                return s_qk_alias + static_cast<std::size_t>(k_alias_qk + c) * k_head_dim;
            }
            return s_k[c - k_alias_qk];
        } else {
            return s_k[c];
        }
    };

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk =
        (blockIdx.y == 0) && detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int j_base = static_cast<int>(blockIdx.y) * k_c16_cta_rows;
    const int j0 = j_base + wid * k_c16_rows_per_warp;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                             static_cast<std::size_t>(j0) * k_head_dim +
                             static_cast<std::size_t>(i0);

    const int role = tid >> 7;
    const int ch_d = tid & 127;
    int conv_ch = 0;
    bool write_ch = false;
    if (role == 0) {
        conv_ch = hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (role == 1) {
        conv_ch = key_dim + hk * k_head_dim + ch_d;
        write_ch = owns_qk;
    } else if (tid < k_conv_threads_cta) {
        conv_ch = 2 * key_dim + h * k_head_dim + j_base + ch_d;
        write_ch = true;
    }
    float4 cw{};
    if (tid < k_conv_threads_cta) {
        cw = detail::load_conv_w4(conv_w, conv_ch);
    }

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    const float* const state_src = k_has_fold ? rec_state_io : rec_state_in;
    Vec s0 = V::zero();
    Vec s1 = V::zero();
    if (wid < k_c16_rec_warps && state_src != nullptr) {
        s0 = V::template load_state_256b<k_evict_state>(state_src + off0);
        s1 = V::template load_state_256b<k_evict_state>(state_src + off0 + k_head_dim);
    }
    if (tid == 0) {
        build_tree_plan_thread0<k_max_n>(tree_parents, tokens, s_parent, s_load_slot, s_save_slot,
                                         s_save_root, s_anc, s_last_child, s_node_slot);
    }

    float h0 = 0.0f;
    float h1 = 0.0f;
    float h2 = 0.0f;
    if (tid < k_conv_threads_cta && conv_state_in != nullptr) {
        h0 = conv_state_in[0u * qkv_dim_sz + conv_ch];
        h1 = conv_state_in[1u * qkv_dim_sz + conv_ch];
        h2 = conv_state_in[2u * qkv_dim_sz + conv_ch];
    }

    int fold_plen = 0;
    if constexpr (k_has_fold) {
        fold_plen = prev_path_len_dev ? *prev_path_len_dev : prev_path_len;
        if (fold_plen < 0) fold_plen = 0;
        if (fold_plen > prev_max_nodes) fold_plen = prev_max_nodes;
        if (tid < k_conv_threads_cta) {
            if (fold_plen > 0 && prev_conv_in != nullptr && prev_path_nodes != nullptr) {
                for (int p = 0; p < fold_plen; ++p) {
                    int node = prev_path_nodes[p];
                    if (node < 0) node = 0;
                    if (node >= prev_max_nodes) node = prev_max_nodes - 1;
                    const float xt = __bfloat162float(
                        prev_conv_in[static_cast<std::size_t>(node) * qkv_dim_sz + conv_ch]);
                    h0 = h1;
                    h1 = h2;
                    h2 = xt;
                }
            }
            if (write_ch && conv_state_out != nullptr) {
                conv_state_out[0u * qkv_dim_sz + conv_ch] = h0;
                conv_state_out[1u * qkv_dim_sz + conv_ch] = h1;
                conv_state_out[2u * qkv_dim_sz + conv_ch] = h2;
            }
        }
        if (fold_plen > 0 && prev_conv_out != nullptr && prev_a != nullptr && prev_b != nullptr &&
            prev_path_nodes != nullptr) {
            // s_dyn[0..4415B] holds fold staging [s_k_fold(4096B), s_v_fold(256B), s_d(32B), s_b(32B)].
            float* const s_k_fold = reinterpret_cast<float*>(s_dyn);
            auto* const s_v_fold = reinterpret_cast<__nv_bfloat16*>(s_k_fold + k_c16_rec_warps * 128);
            float* const s_decay_fold =
                reinterpret_cast<float*>(s_v_fold + k_c16_rec_warps * k_c16_cta_rows);
            float* const s_beta_fold = s_decay_fold + k_c16_rec_warps;
            for (int p_base = 0; p_base < fold_plen; p_base += k_c16_rec_warps) {
                const int p_chunk = min(k_c16_rec_warps, fold_plen - p_base);
                if (wid < p_chunk) {
                    int node = prev_path_nodes[p_base + wid];
                    if (node < 0) node = 0;
                    if (node >= prev_max_nodes) node = prev_max_nodes - 1;
                    const std::size_t node_sz = static_cast<std::size_t>(node);
                    Vec kv_p = V::load_bf16(prev_conv_out + node_sz * qkv_dim_sz + key_dim +
                                            static_cast<std::size_t>(hk) * k_head_dim + i0);
                    const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                    reinterpret_cast<Vec*>(s_k_fold + wid * k_head_dim)[lane] =
                        V::scale(kv_p, kinv_p);
                    if (lane < k_c16_cta_rows) {
                        s_v_fold[wid * k_c16_cta_rows + lane] =
                            prev_conv_out[node_sz * qkv_dim_sz + 2 * key_dim +
                                          static_cast<std::size_t>(h) * k_head_dim + j_base + lane];
                    }
                    if (lane == 0) {
                        const std::size_t gh = node_sz * prev_ba_stride + h;
                        s_decay_fold[wid] =
                            expf(neg_a * detail::softplus_f32(__bfloat162float(prev_a[gh]) + dt_b));
                        s_beta_fold[wid] = detail::sigmoid_f32(__bfloat162float(prev_b[gh]));
                    }
                }
                __syncthreads();
                if (wid < k_c16_rec_warps) {
                    for (int c = 0; c < p_chunk; ++c) {
                        gdn_update_2rows<V>(
                            s0, s1, reinterpret_cast<const Vec*>(s_k_fold + c * k_head_dim)[lane],
                            s_decay_fold[c], s_beta_fold[c],
                            __bfloat162float(s_v_fold[c * k_c16_cta_rows + wid * 2 + owned_r]),
                            lane);
                    }
                }
                __syncthreads();
            }
            if (wid < k_c16_rec_warps && rec_state_io != nullptr) {
                V::template store_state<k_evict_state>(rec_state_io + off0, s0);
                V::template store_state<k_evict_state>(rec_state_io + off0 + k_head_dim, s1);
            }
        }
    } else {
        (void)conv_state_out;
        (void)prev_conv_in;
        (void)prev_conv_out;
        (void)prev_a;
        (void)prev_b;
        (void)prev_ba_stride;
        (void)prev_path_nodes;
        (void)prev_path_len_dev;
        (void)prev_path_len;
        (void)prev_max_nodes;
        (void)rec_state_io;
    }

    __syncthreads();

    float* const s_conv_hist = reinterpret_cast<float*>(s_dyn);
    if (tid < k_conv_threads_cta) {
        const bool write_cin = (conv_in_stash != nullptr) && write_ch;
        const bool write_qkv = (qkv_conv_stash != nullptr) && write_ch;
        const bool write_snap = (conv_snapshots != nullptr) && write_ch;
        s_conv_hist[0 * k_conv_threads_cta + tid] = h0;
        s_conv_hist[1 * k_conv_threads_cta + tid] = h1;
        s_conv_hist[2 * k_conv_threads_cta + tid] = h2;
        for (int c = 0; c < tokens; ++c) {
            const std::size_t t_sz = static_cast<std::size_t>(c);
            const __nv_bfloat16 x_raw = qkv_raw[t_sz * qkv_stride + conv_ch];
            if (write_cin) conv_in_stash[t_sz * qkv_dim_sz + conv_ch] = x_raw;
            const float xt = __bfloat162float(x_raw);
            s_conv_hist[(c + 3) * k_conv_threads_cta + tid] = xt;
            const float a0 =
                s_conv_hist[(static_cast<int>(s_anc[c][0]) + 3) * k_conv_threads_cta + tid];
            const float a1 =
                s_conv_hist[(static_cast<int>(s_anc[c][1]) + 3) * k_conv_threads_cta + tid];
            const float a2 =
                s_conv_hist[(static_cast<int>(s_anc[c][2]) + 3) * k_conv_threads_cta + tid];
            const float acc = fmaf(cw.w, xt, fmaf(cw.z, a2, fmaf(cw.y, a1, cw.x * a0)));
            if (write_snap) {
                const std::size_t snap_base = t_sz * 3u * qkv_dim_sz + conv_ch;
                conv_snapshots[snap_base + 0u * qkv_dim_sz] = a1;
                conv_snapshots[snap_base + 1u * qkv_dim_sz] = a2;
                conv_snapshots[snap_base + 2u * qkv_dim_sz] = xt;
            }
            const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(detail::silu_f32(acc));
            if (write_qkv) qkv_conv_stash[t_sz * qkv_dim_sz + conv_ch] = y_bf16;
            if (role == 0) {
                q_row(c)[ch_d] = __bfloat162float(y_bf16);
            } else if (role == 1) {
                k_row(c)[ch_d] = __bfloat162float(y_bf16);
            } else {
                s_v[c][ch_d] = y_bf16;
            }
        }
    } else if (tid < k_conv_threads_cta + tokens) {
        const int c = tid - k_conv_threads_cta;
        const std::size_t gh = static_cast<std::size_t>(c) * gate_stride + h;
        s_decay[c] = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
        s_beta[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
    }
    __syncthreads();

    if (wid < k_c16_rec_warps) {
        for (int c = wid; c < tokens; c += k_c16_rec_warps) {
            Vec qv_p = reinterpret_cast<const Vec*>(q_row(c))[lane];
            Vec kv_p = reinterpret_cast<const Vec*>(k_row(c))[lane];
            const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
            const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
            reinterpret_cast<Vec*>(q_row(c))[lane] = V::scale(qv_p, qinv_p);
            reinterpret_cast<Vec*>(k_row(c))[lane] = V::scale(kv_p, kinv_p);
        }
    }
    __syncthreads();

    // Reuse s_dyn as conflict-free state slot bank [k_max_slots][k_c16_rec_warps][2][32] float4.
    float4* const s_slots = s_dyn;
    if (wid < k_c16_rec_warps && s_save_root >= 0) {
        const int sb = (static_cast<int>(s_save_root) * k_c16_rec_warps + wid) * 64 + lane;
        s_slots[sb] = s0;
        s_slots[sb + 32] = s1;
    }
#pragma unroll 1
    for (int c = 0; c < tokens; ++c) {
        if (wid < k_c16_rec_warps) {
            const int lslot = static_cast<int>(s_load_slot[c]);
            if (lslot >= 0) {
                const int sb = (lslot * k_c16_rec_warps + wid) * 64 + lane;
                s0 = s_slots[sb];
                s1 = s_slots[sb + 32];
            }
            const int row = c * v_heads + h;
            const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
            gdn_step_2rows_out<V>(s0, s1, reinterpret_cast<const Vec*>(q_row(c))[lane],
                                  reinterpret_cast<const Vec*>(k_row(c))[lane], s_decay[c],
                                  s_beta[c], __bfloat162float(s_v[c][wid * 2 + owned_r]), lane,
                                  out + row_base + j0);
        }
        if constexpr (k_alias_qk > 0) {
            if (c == k_alias_qk - 1) __syncthreads();
        }
        if (wid < k_c16_rec_warps) {
            const int sslot = static_cast<int>(s_save_slot[c]);
            if (sslot >= 0) {
                const int sb = (sslot * k_c16_rec_warps + wid) * 64 + lane;
                s_slots[sb] = s0;
                s_slots[sb + 32] = s1;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const int prev = atomicAdd(head_counters + h, 1);
        s_is_last = (prev == static_cast<int>(gridDim.y) - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) head_counters[h] = 0;
        if (wid < k_c16_rec_warps) {
            for (int t = wid; t < tokens; t += k_c16_rec_warps) {
                const int row = t * v_heads + h;
                const std::size_t row_base = static_cast<std::size_t>(row) * k_head_dim;
                const std::size_t z_off = static_cast<std::size_t>(t) * z_stride +
                                          static_cast<std::size_t>(h) * k_head_dim;
                detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, true>(
                    out + row_base, z + z_off, norm_w, row, eps, out + row_base, q8_qs, q8_ds, lane,
                    gate_silu);
            }
        }
    }
    pdl_trigger();
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
__global__ void __launch_bounds__(k_tree_batch_threads, 2)
conv1d_recurrent_verify_tree_norm_gated_batched_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, int qkv_stride, const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ qkv_conv_stash, __nv_bfloat16* __restrict__ conv_in_stash,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b_gate,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    int gate_stride, const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev, const __nv_bfloat16* __restrict__ z,
    int z_stride, const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int k_heads, int v_heads, int v_per_k,
    int m_stride, const int32_t* __restrict__ tree_parents, int tree_stride, float eps,
    bool save_conv_snapshots, bool gate_silu) {
    using V = VecTraits<128>;
    using Vec = typename V::Vec;
    constexpr int k_head_dim = 128;
    constexpr int k_elems = V::k_elems;
    constexpr int k_max_n = k_max_batched_tree_tokens;
    constexpr int k_max_slots = (k_max_n + 1) / 2;
    constexpr int k_conv_ch_cta = 3 * k_head_dim;
    static_assert((k_max_n + 3) * k_conv_ch_cta * sizeof(float) <=
                  static_cast<std::size_t>(k_max_slots) * k_tree_batch_tile_rows * k_head_dim *
                      sizeof(float));
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    extern __shared__ float4 s_dyn[];
    __shared__ __align__(16) float s_q[k_max_n][k_head_dim];
    __shared__ __align__(16) float s_k[k_max_n][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_v[k_max_n][k_head_dim];
    __shared__ __align__(16) __nv_bfloat16 s_out[k_max_n][k_head_dim];
    __shared__ float s_decay[k_max_n];
    __shared__ float s_beta[k_max_n];
    __shared__ int8_t s_parent[k_max_n];
    __shared__ int8_t s_load_slot[k_max_n];
    __shared__ int8_t s_save_slot[k_max_n];
    __shared__ int8_t s_save_root;
    __shared__ int8_t s_anc[k_max_n][3];
    __shared__ int8_t s_last_child[k_max_n + 1];
    __shared__ int8_t s_node_slot[k_max_n + 1];

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const bool owns_qk = detail::owns_key_head<k_tiled_heads>(h, k_heads, v_per_k);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int owned_r = (lane >> 4) & 1;
    const int i0 = lane * k_elems;
    const int key_dim = k_heads * k_head_dim;
    const int qkv_dim = 2 * key_dim + v_heads * k_head_dim;
    const std::size_t qkv_dim_sz = static_cast<std::size_t>(qkv_dim);

    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    pdl_wait();
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const int valid =
        !lane_ctrl.active
            ? 0
            : (lane_ctrl.m_valid < 0 ? 0
                                     : (lane_ctrl.m_valid > m_stride ? m_stride
                                                                     : lane_ctrl.m_valid));
    if (valid == 0) {
        if (qkv_conv_stash != nullptr || conv_in_stash != nullptr) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            for (int c = tid; c < k_conv_ch_cta; c += k_tree_batch_threads) {
                const int role = c >> 7;
                const int ch_d = c & 127;
                const bool write_ch = (role == 2) ? true : owns_qk;
                if (!write_ch) continue;
                const int conv_ch = (role == 0)
                                        ? (hk * k_head_dim + ch_d)
                                        : ((role == 1) ? (key_dim + hk * k_head_dim + ch_d)
                                                       : (2 * key_dim + h * k_head_dim + ch_d));
                for (int r = 0; r < m_stride; ++r) {
                    const std::size_t off =
                        (row_base + static_cast<std::size_t>(r)) * qkv_dim_sz + conv_ch;
                    if (qkv_conv_stash != nullptr) qkv_conv_stash[off] = zero_bf16;
                    if (conv_in_stash != nullptr) conv_in_stash[off] = zero_bf16;
                }
            }
        }
        for (int r = wid; r < m_stride; r += k_tree_batch_warps) {
            const int row = static_cast<int>(row_base + static_cast<std::size_t>(r)) * v_heads + h;
            const std::size_t out_off = static_cast<std::size_t>(row) * k_head_dim;
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + out_off, q8_qs, q8_ds, lane);
        }
        pdl_trigger();
        return;
    }

    if (tid == 0) {
        const int32_t* const lane_parents =
            tree_parents
                ? (tree_parents + static_cast<std::size_t>(batch_idx) * tree_stride)
                : nullptr;
        build_tree_plan_thread0<k_max_n>(lane_parents, valid, s_parent, s_load_slot, s_save_slot,
                                         s_save_root, s_anc, s_last_child, s_node_slot);
    }
    __syncthreads();

    const BatchSlotPointers slot = slots_dev[lane_ctrl.phys_slot];
    const float* const conv_state = slot.conv_state;
    float* const conv_snap = save_conv_snapshots ? slot.conv_snap : nullptr;
    const float* const rec_state = slot.rec_state;

    float* const s_conv_hist = reinterpret_cast<float*>(s_dyn);
    for (int ch_idx = tid; ch_idx < k_conv_ch_cta; ch_idx += k_tree_batch_threads) {
        const int role = ch_idx >> 7;
        const int ch_d = ch_idx & 127;
        const bool write_ch = (role == 2) ? true : owns_qk;
        const int conv_ch = (role == 0)
                                ? (hk * k_head_dim + ch_d)
                                : ((role == 1) ? (key_dim + hk * k_head_dim + ch_d)
                                               : (2 * key_dim + h * k_head_dim + ch_d));
        const float4 cw = detail::load_conv_w4(conv_w, conv_ch);
        s_conv_hist[0 * k_conv_ch_cta + ch_idx] =
            conv_state ? conv_state[0u * qkv_dim_sz + conv_ch] : 0.0f;
        s_conv_hist[1 * k_conv_ch_cta + ch_idx] =
            conv_state ? conv_state[1u * qkv_dim_sz + conv_ch] : 0.0f;
        s_conv_hist[2 * k_conv_ch_cta + ch_idx] =
            conv_state ? conv_state[2u * qkv_dim_sz + conv_ch] : 0.0f;
        const bool write_qkv = (qkv_conv_stash != nullptr) && write_ch;
        const bool write_cin = (conv_in_stash != nullptr) && write_ch;
        const bool write_snap = (conv_snap != nullptr) && write_ch;
        for (int c = 0; c < valid; ++c) {
            const std::size_t t_row = row_base + static_cast<std::size_t>(c);
            const __nv_bfloat16 x_raw = qkv_raw[t_row * qkv_stride + conv_ch];
            if (write_cin) conv_in_stash[t_row * qkv_dim_sz + conv_ch] = x_raw;
            const float xt = __bfloat162float(x_raw);
            s_conv_hist[(c + 3) * k_conv_ch_cta + ch_idx] = xt;
            const float a0 =
                s_conv_hist[(static_cast<int>(s_anc[c][0]) + 3) * k_conv_ch_cta + ch_idx];
            const float a1 =
                s_conv_hist[(static_cast<int>(s_anc[c][1]) + 3) * k_conv_ch_cta + ch_idx];
            const float a2 =
                s_conv_hist[(static_cast<int>(s_anc[c][2]) + 3) * k_conv_ch_cta + ch_idx];
            const float acc = fmaf(cw.w, xt, fmaf(cw.z, a2, fmaf(cw.y, a1, cw.x * a0)));
            if (write_snap) {
                const std::size_t snap_base =
                    static_cast<std::size_t>(c) * 3u * qkv_dim_sz + conv_ch;
                conv_snap[snap_base + 0u * qkv_dim_sz] = a1;
                conv_snap[snap_base + 1u * qkv_dim_sz] = a2;
                conv_snap[snap_base + 2u * qkv_dim_sz] = xt;
            }
            const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(detail::silu_f32(acc));
            if (write_qkv) qkv_conv_stash[t_row * qkv_dim_sz + conv_ch] = y_bf16;
            if (role == 0) {
                s_q[c][ch_d] = __bfloat162float(y_bf16);
            } else if (role == 1) {
                s_k[c][ch_d] = __bfloat162float(y_bf16);
            } else {
                s_v[c][ch_d] = y_bf16;
            }
        }
        if (write_qkv || write_cin) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
            for (int c = valid; c < m_stride; ++c) {
                const std::size_t off =
                    (row_base + static_cast<std::size_t>(c)) * qkv_dim_sz + conv_ch;
                if (write_qkv) qkv_conv_stash[off] = zero_bf16;
                if (write_cin) conv_in_stash[off] = zero_bf16;
            }
        }
    }
    if (tid >= 128 && tid < 128 + valid) {
        const int c = tid - 128;
        const std::size_t gh = (row_base + static_cast<std::size_t>(c)) * gate_stride + h;
        s_decay[c] = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
        s_beta[c] = detail::sigmoid_f32(__bfloat162float(b_gate[gh]));
    }
    __syncthreads();

    if (wid < valid) {
        Vec qv_p = reinterpret_cast<const Vec*>(s_q[wid])[lane];
        Vec kv_p = reinterpret_cast<const Vec*>(s_k[wid])[lane];
        const float qinv_p = rsqrtf(warp_reduce_sum(V::dot(qv_p, qv_p)) + eps) * inv_sqrt_d;
        const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
        reinterpret_cast<Vec*>(s_q[wid])[lane] = V::scale(qv_p, qinv_p);
        reinterpret_cast<Vec*>(s_k[wid])[lane] = V::scale(kv_p, kinv_p);
    }
    __syncthreads();

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t head_base =
        static_cast<std::size_t>(h) * state_head_stride +
        static_cast<std::size_t>(wid * k_tree_batch_rows_per_warp) * k_head_dim +
        static_cast<std::size_t>(i0);
    constexpr std::size_t k_tile_stride =
        static_cast<std::size_t>(k_tree_batch_tile_rows) * k_head_dim;

    float4* const s_slots = s_dyn;
#pragma unroll 1
    for (int tile = 0; tile < k_tree_batch_tiles; ++tile) {
        const std::size_t off0 = head_base + static_cast<std::size_t>(tile) * k_tile_stride;
        const int j0 = tile * k_tree_batch_tile_rows + wid * k_tree_batch_rows_per_warp;
        Vec cur0 =
            rec_state ? V::template load_state_256b<k_evict_state>(rec_state + off0) : V::zero();
        Vec cur1 = rec_state
                       ? V::template load_state_256b<k_evict_state>(rec_state + off0 + k_head_dim)
                       : V::zero();
        if (s_save_root >= 0) {
            const int sb = (static_cast<int>(s_save_root) * k_tree_batch_warps + wid) * 64 + lane;
            s_slots[sb] = cur0;
            s_slots[sb + 32] = cur1;
        }
#pragma unroll 1
        for (int c = 0; c < valid; ++c) {
            const int lslot = static_cast<int>(s_load_slot[c]);
            if (lslot >= 0) {
                const int sb = (lslot * k_tree_batch_warps + wid) * 64 + lane;
                cur0 = s_slots[sb];
                cur1 = s_slots[sb + 32];
            }
            gdn_step_2rows_out<V>(cur0, cur1, reinterpret_cast<const Vec*>(s_q[c])[lane],
                                  reinterpret_cast<const Vec*>(s_k[c])[lane], s_decay[c],
                                  s_beta[c], __bfloat162float(s_v[c][j0 + owned_r]), lane,
                                  &s_out[c][j0]);
            const int sslot = static_cast<int>(s_save_slot[c]);
            if (sslot >= 0) {
                const int sb = (sslot * k_tree_batch_warps + wid) * 64 + lane;
                s_slots[sb] = cur0;
                s_slots[sb + 32] = cur1;
            }
        }
    }

    __syncthreads();
    for (int r = wid; r < m_stride; r += k_tree_batch_warps) {
        const std::size_t t_row = row_base + static_cast<std::size_t>(r);
        const int row = static_cast<int>(t_row) * v_heads + h;
        const std::size_t row_base_off = static_cast<std::size_t>(row) * k_head_dim;
        if (r < valid) {
            const std::size_t z_off = t_row * z_stride + static_cast<std::size_t>(h) * k_head_dim;
            detail::rms_norm_gated_128_warp<__nv_bfloat16, float, k_emit_q8, false>(
                s_out[r], z + z_off, norm_w, row, eps, out + row_base_off, q8_qs, q8_ds, lane,
                gate_silu);
        } else {
            detail::zero_norm_row_128_warp<k_emit_q8>(row, out + row_base_off, q8_qs, q8_ds, lane);
        }
    }
    pdl_trigger();
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_replay_tree_ssm_kernel(float* const* __restrict__ states_dev,
                              const __nv_bfloat16* const* __restrict__ conv_out_dev,
                              const __nv_bfloat16* const* __restrict__ a_dev,
                              const __nv_bfloat16* const* __restrict__ b_dev,
                              const float* const* __restrict__ a_log_dev,
                              const float* const* __restrict__ dt_bias_dev,
                              const int32_t* __restrict__ ba_stride_dev,
                              const int32_t* __restrict__ path_nodes_dev,
                              const int32_t* __restrict__ path_len_dev, int path_len, int max_nodes,
                              int k_heads, int v_per_k, int key_dim, int qkv_dim, int ba_stride,
                              float eps, bool a_is_neg_exp) {
    pdl_wait();
    int plen = path_len_dev ? *path_len_dev : path_len;
    if (plen <= 0) {
        pdl_trigger();
        return;
    }
    if (plen > max_nodes) plen = max_nodes;

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;
    const int layer = static_cast<int>(blockIdx.z);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    float* const rec_state = states_dev[layer];
    if (!rec_state) {
        pdl_trigger();
        return;
    }
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    __shared__ __align__(16) float4 s_k_c[k_head_dim == 128 ? k_commit_chunk : 1]
                                         [k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_commit_chunk : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_commit_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_commit_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int t0 = 0; t0 < plen; t0 += k_commit_chunk) {
            const int chunk = min(k_commit_chunk, plen - t0);
            for (int c = wid; c < chunk; c += k_warps) {
                int node = path_nodes_dev[t0 + c];
                if (node < 0) node = 0;
                if (node >= max_nodes) node = max_nodes - 1;
                const std::size_t node_sz = static_cast<std::size_t>(node);
                Vec kv_p = V::load_bf16(k + node_sz * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v[node_sz * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j_base +
                          lane]);
                }
                if (lane == 0) {
                    const std::size_t gh = node_sz * layer_ba_stride + h;
                    s_decay_c[c] =
                        expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                    s_beta_c[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
                }
            }
            __syncthreads();
            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                s0 = V::scale(s0, s_decay_c[c]);
                s1 = V::scale(s1, s_decay_c[c]);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * s_beta_c[c];
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (t0 + k_commit_chunk < plen) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        (void)s_k_c;
        (void)s_v_c;
        (void)s_decay_c;
        (void)s_beta_c;
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int t = 0; t < plen; ++t) {
            int node = path_nodes_dev[t];
            if (node < 0) node = 0;
            if (node >= max_nodes) node = max_nodes - 1;
            const std::size_t node_sz = static_cast<std::size_t>(node);
            Vec kv = V::load_bf16(k + node_sz * qkv_dim +
                                  static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const std::size_t gh = node_sz * layer_ba_stride + h;
            const float decay = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            const float beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off =
                node_sz * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_off));
            s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
            s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(k_snap_threads)
commit_conv_tree_snap_multi_kernel(float* const* __restrict__ conv_states_dev,
                                   const float* const* __restrict__ conv_snapshots_dev,
                                   const int32_t* __restrict__ path_nodes_dev,
                                   const int32_t* __restrict__ path_len_dev, int path_len,
                                   int max_nodes, std::size_t state_elems) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_snap_threads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= state_elems) return;
    int plen = path_len_dev ? *path_len_dev : path_len;
    if (plen <= 0) return;
    if (plen > max_nodes) plen = max_nodes;
    int last_node = path_nodes_dev[plen - 1];
    if (last_node < 0) last_node = 0;
    if (last_node >= max_nodes) last_node = max_nodes - 1;
    const int layer = static_cast<int>(blockIdx.y);
    float* const dst = conv_states_dev[layer];
    const float* const snap = conv_snapshots_dev[layer];
    if (!dst || !snap) return;
    dst[idx] = snap[static_cast<std::size_t>(last_node) * state_elems + idx];
}

__global__ void __launch_bounds__(k_snap_threads)
commit_conv_tree_replay_multi_kernel(float* const* __restrict__ conv_states_dev,
                                     const __nv_bfloat16* const* __restrict__ conv_in_dev,
                                     const int32_t* __restrict__ path_nodes_dev,
                                     const int32_t* __restrict__ path_len_dev, int path_len,
                                     int max_nodes, int qkv_dim, int conv_rows) {
    const int ch = static_cast<int>(blockIdx.x) * k_snap_threads + static_cast<int>(threadIdx.x);
    if (ch >= qkv_dim) return;
    int plen = path_len_dev ? *path_len_dev : path_len;
    if (plen <= 0) return;
    if (plen > max_nodes) plen = max_nodes;
    const int layer = static_cast<int>(blockIdx.y);
    float* const st = conv_states_dev[layer];
    const __nv_bfloat16* const cin = conv_in_dev[layer];
    if (!st || !cin) return;
    const std::size_t stride = static_cast<std::size_t>(qkv_dim);
    float h0 = (conv_rows >= 1) ? st[0u * stride + ch] : 0.0f;
    float h1 = (conv_rows >= 2) ? st[1u * stride + ch] : 0.0f;
    float h2 = (conv_rows >= 3) ? st[2u * stride + ch] : 0.0f;
    for (int t = 0; t < plen; ++t) {
        int node = path_nodes_dev[t];
        if (node < 0) node = 0;
        if (node >= max_nodes) node = max_nodes - 1;
        const float xt = __bfloat162float(cin[static_cast<std::size_t>(node) * stride + ch]);
        if (conv_rows == 3) {
            h0 = h1;
            h1 = h2;
            h2 = xt;
        } else if (conv_rows == 2) {
            h0 = h1;
            h1 = xt;
        } else {
            h0 = xt;
        }
    }
    if (conv_rows >= 1) st[0u * stride + ch] = h0;
    if (conv_rows >= 2) st[1u * stride + ch] = h1;
    if (conv_rows >= 3) st[2u * stride + ch] = h2;
}

template <int k_head_dim, bool k_tiled_heads, bool k_evict_state>
__global__ void __launch_bounds__(k_threads, 6)
commit_replay_tree_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                        const BatchLaneControl* __restrict__ lanes_dev,
                                        const int32_t* __restrict__ path_nodes_dev,
                                        const int32_t* __restrict__ path_lens_dev,
                                        const __nv_bfloat16* const* __restrict__ conv_out_dev,
                                        const __nv_bfloat16* const* __restrict__ a_dev,
                                        const __nv_bfloat16* const* __restrict__ b_dev,
                                        const float* const* __restrict__ a_log_dev,
                                        const float* const* __restrict__ dt_bias_dev,
                                        const int32_t* __restrict__ ba_stride_dev, int b_bucket,
                                        int m_stride, int path_stride, int k_heads, int v_per_k,
                                        int key_dim, int qkv_dim, int ba_stride, float eps,
                                        bool a_is_neg_exp) {
    pdl_wait();
    const int zb = static_cast<int>(blockIdx.z);
    const int layer = zb / b_bucket;
    const int batch_idx = zb - layer * b_bucket;

    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    if (!lane_ctrl.active) {
        pdl_trigger();
        return;
    }
    int plen = path_lens_dev ? path_lens_dev[batch_idx] : (lane_ctrl.accepted_idx + 1);
    if (plen <= 0) {
        pdl_trigger();
        return;
    }
    if (plen > path_stride) plen = path_stride;
    if (plen > m_stride) plen = m_stride;

    const BatchSlotPointers* const layer_slots = slots_dev[layer];
    if (!layer_slots) {
        pdl_trigger();
        return;
    }
    float* const rec_state = layer_slots[lane_ctrl.phys_slot].rec_state;
    if (!rec_state) {
        pdl_trigger();
        return;
    }

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int j_base = static_cast<int>(blockIdx.y) * k_cta_rows;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const int32_t* const lane_path =
        path_nodes_dev + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(path_stride);
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float dt_b = dt_bias[h];

    __shared__ __align__(16) float4 s_k_c[k_head_dim == 128 ? k_commit_chunk : 1]
                                         [k_head_dim == 128 ? 32 : 1];
    __shared__ float s_v_c[k_head_dim == 128 ? k_commit_chunk : 1]
                          [k_head_dim == 128 ? k_cta_rows : 1];
    __shared__ float s_decay_c[k_head_dim == 128 ? k_commit_chunk : 1];
    __shared__ float s_beta_c[k_head_dim == 128 ? k_commit_chunk : 1];

    if constexpr (k_head_dim == 128) {
        const int hw = tid >> 4;
        const int hl = tid & 15;
        const int j = j_base + hw;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j) * k_head_dim +
                                 static_cast<std::size_t>(hl * 4);
        const std::size_t off1 = off0 + 64u;
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);

        for (int t0 = 0; t0 < plen; t0 += k_commit_chunk) {
            const int chunk = min(k_commit_chunk, plen - t0);
            for (int c = wid; c < chunk; c += k_warps) {
                int node = lane_path[t0 + c];
                if (node < 0) node = 0;
                if (node >= m_stride) node = m_stride - 1;
                const std::size_t row = row_base + static_cast<std::size_t>(node);
                Vec kv_p = V::load_bf16(k + row * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float kinv_p = rsqrtf(warp_reduce_sum(V::dot(kv_p, kv_p)) + eps);
                s_k_c[c][lane] = V::scale(kv_p, kinv_p);
                if (lane < k_cta_rows) {
                    s_v_c[c][lane] = __bfloat162float(
                        v[row * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j_base +
                          lane]);
                }
                if (lane == 0) {
                    const std::size_t gh = row * layer_ba_stride + h;
                    s_decay_c[c] =
                        expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
                    s_beta_c[c] = detail::sigmoid_f32(__bfloat162float(b[gh]));
                }
            }
            __syncthreads();
            for (int c = 0; c < chunk; ++c) {
                const Vec kv0 = s_k_c[c][hl];
                const Vec kv1 = s_k_c[c][hl + 16];
                s0 = V::scale(s0, s_decay_c[c]);
                s1 = V::scale(s1, s_decay_c[c]);
                float kv_mem = V::dot(s0, kv0) + V::dot(s1, kv1);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
                kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);
                const float delta = (s_v_c[c][hw] - kv_mem) * s_beta_c[c];
                s0 = V::fma(kv0, delta, s0);
                s1 = V::fma(kv1, delta, s1);
            }
            if (t0 + k_commit_chunk < plen) __syncthreads();
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    } else {
        (void)s_k_c;
        (void)s_v_c;
        (void)s_decay_c;
        (void)s_beta_c;
        const int j0 = j_base + wid * k_rows_per_warp;
        const std::size_t off0 = static_cast<std::size_t>(h) * state_head_stride +
                                 static_cast<std::size_t>(j0) * k_head_dim +
                                 static_cast<std::size_t>(i0);
        const std::size_t off1 = off0 + static_cast<std::size_t>(k_head_dim);
        Vec s0 = V::template load_state<k_evict_state>(rec_state + off0);
        Vec s1 = V::template load_state<k_evict_state>(rec_state + off1);
        for (int t = 0; t < plen; ++t) {
            int node = lane_path[t];
            if (node < 0) node = 0;
            if (node >= m_stride) node = m_stride - 1;
            const std::size_t row = row_base + static_cast<std::size_t>(node);
            Vec kv = V::load_bf16(k + row * qkv_dim + static_cast<std::size_t>(hk) * k_head_dim +
                                  i0);
            const float kinv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            kv = V::scale(kv, kinv);
            const std::size_t gh = row * layer_ba_stride + h;
            const float decay = expf(neg_a * detail::softplus_f32(__bfloat162float(a[gh]) + dt_b));
            const float beta_t = detail::sigmoid_f32(__bfloat162float(b[gh]));
            s0 = V::scale(s0, decay);
            s1 = V::scale(s1, decay);
            const float kv_mem0 = warp_reduce_sum(V::dot(s0, kv));
            const float kv_mem1 = warp_reduce_sum(V::dot(s1, kv));
            const std::size_t v_off = row * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j0;
            const float2 vf =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v + v_off));
            s0 = V::fma(kv, (vf.x - kv_mem0) * beta_t, s0);
            s1 = V::fma(kv, (vf.y - kv_mem1) * beta_t, s1);
        }
        V::template store_state<k_evict_state>(rec_state + off0, s0);
        V::template store_state<k_evict_state>(rec_state + off1, s1);
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(k_snap_threads)
commit_conv_tree_snap_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                           const BatchLaneControl* __restrict__ lanes_dev,
                                           const int32_t* __restrict__ path_nodes_dev,
                                           const int32_t* __restrict__ path_lens_dev, int m_stride,
                                           int path_stride, std::size_t state_elems) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_snap_threads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= state_elems) return;
    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    if (!lane.active) return;
    int plen = path_lens_dev ? path_lens_dev[b] : (lane.accepted_idx + 1);
    if (plen <= 0) return;
    if (plen > path_stride) plen = path_stride;
    if (plen > m_stride) plen = m_stride;
    const BatchSlotPointers* const layer_slots = slots_dev[blockIdx.z];
    if (!layer_slots) return;
    const BatchSlotPointers slot = layer_slots[lane.phys_slot];
    if (!slot.conv_state || !slot.conv_snap) return;
    int last_node =
        path_nodes_dev[static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride) +
                       static_cast<std::size_t>(plen - 1)];
    if (last_node < 0) last_node = 0;
    if (last_node >= m_stride) last_node = m_stride - 1;
    slot.conv_state[idx] =
        slot.conv_snap[static_cast<std::size_t>(last_node) * state_elems + idx];
}

__global__ void __launch_bounds__(k_snap_threads)
commit_conv_tree_replay_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                             const BatchLaneControl* __restrict__ lanes_dev,
                                             const int32_t* __restrict__ path_nodes_dev,
                                             const int32_t* __restrict__ path_lens_dev,
                                             const __nv_bfloat16* const* __restrict__ conv_in_dev,
                                             int m_stride, int path_stride, int qkv_dim,
                                             int conv_rows) {
    const int ch = static_cast<int>(blockIdx.x) * k_snap_threads + static_cast<int>(threadIdx.x);
    if (ch >= qkv_dim) return;
    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    if (!lane.active) return;
    int plen = path_lens_dev ? path_lens_dev[b] : (lane.accepted_idx + 1);
    if (plen <= 0) return;
    if (plen > path_stride) plen = path_stride;
    if (plen > m_stride) plen = m_stride;
    const int layer = static_cast<int>(blockIdx.z);
    const BatchSlotPointers* const layer_slots = slots_dev[layer];
    if (!layer_slots) return;
    float* const st = layer_slots[lane.phys_slot].conv_state;
    const __nv_bfloat16* const cin = conv_in_dev[layer];
    if (!st || !cin) return;
    const std::size_t stride = static_cast<std::size_t>(qkv_dim);
    const std::size_t row_base = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const int32_t* const lane_path =
        path_nodes_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride);
    float h0 = (conv_rows >= 1) ? st[0u * stride + ch] : 0.0f;
    float h1 = (conv_rows >= 2) ? st[1u * stride + ch] : 0.0f;
    float h2 = (conv_rows >= 3) ? st[2u * stride + ch] : 0.0f;
    for (int t = 0; t < plen; ++t) {
        int node = lane_path[t];
        if (node < 0) node = 0;
        if (node >= m_stride) node = m_stride - 1;
        const float xt =
            __bfloat162float(cin[(row_base + static_cast<std::size_t>(node)) * stride + ch]);
        if (conv_rows == 3) {
            h0 = h1;
            h1 = h2;
            h2 = xt;
        } else if (conv_rows == 2) {
            h0 = h1;
            h1 = xt;
        } else {
            h0 = xt;
        }
    }
    if (conv_rows >= 1) st[0u * stride + ch] = h0;
    if (conv_rows >= 2) st[1u * stride + ch] = h1;
    if (conv_rows >= 3) st[2u * stride + ch] = h2;
}

template <int k_max_n, bool k_tiled_heads, bool k_emit_q8, bool k_evict_state, bool k_has_fold>
void launch_verify_tree_norm_gated_g16(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_state_out, const __nv_bfloat16* prev_conv_in,
    const __nv_bfloat16* prev_conv_out, const __nv_bfloat16* prev_a, const __nv_bfloat16* prev_b,
    int prev_ba_stride, const int32_t* prev_path_nodes, const int32_t* prev_path_len_dev,
    int prev_path_len, int prev_max_nodes, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const float* rec_state_in, float* rec_state_io, const __nv_bfloat16* z, int eff_z_stride,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    int tokens, const int32_t* tree_parents_dev, cudaStream_t stream) {
    constexpr std::size_t k_smem_bytes =
        static_cast<std::size_t>((k_max_n + 1) / 2) * k_c16_cta_rows * 128u * sizeof(float);
    auto* const kernel = conv1d_recurrent_verify_tree_norm_gated_128_g16_kernel<
        k_max_n, k_tiled_heads, k_emit_q8, k_evict_state, k_has_fold>;
    static cuda::DeviceCache<bool> smem_configured;
    (void)smem_configured.get([&] {
        configure_tree_smem_carveout(reinterpret_cast<const void*>(kernel), k_smem_bytes);
        return true;
    });
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_c16_cta_rows));
    detail::launch_maybe_pdl(
        kernel, grid, dim3(k_tree_c16_threads), k_smem_bytes, stream, detail::pdl_device_enabled(),
        qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in, prev_conv_out,
        prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev, prev_path_len,
        prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias,
        a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z, eff_z_stride, norm_w, out, q8_qs,
        reinterpret_cast<float2*>(q8_ds), head_counters, shape.k_heads, shape.v_heads,
        shape.v_per_k(), tokens, tree_parents_dev, shape.rms_eps, shape.gate_act == GateAct::silu);
}

template <int k_max_n, bool k_has_fold>
void dispatch_verify_tree_flags(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_state_out, const __nv_bfloat16* prev_conv_in,
    const __nv_bfloat16* prev_conv_out, const __nv_bfloat16* prev_a, const __nv_bfloat16* prev_b,
    int prev_ba_stride, const int32_t* prev_path_nodes, const int32_t* prev_path_len_dev,
    int prev_path_len, int prev_max_nodes, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, int gate_stride,
    const float* rec_state_in, float* rec_state_io, const __nv_bfloat16* z, int eff_z_stride,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    int tokens, const int32_t* tree_parents_dev, bool emit_q8, cudaStream_t stream) {
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;
    const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
    switch (mask) {
        case 0:
            launch_verify_tree_norm_gated_g16<k_max_n, false, false, false, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens,
                tree_parents_dev, stream);
            break;
        case 1:
            launch_verify_tree_norm_gated_g16<k_max_n, false, false, true, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens,
                tree_parents_dev, stream);
            break;
        case 2:
            launch_verify_tree_norm_gated_g16<k_max_n, false, true, false, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev,
                stream);
            break;
        case 3:
            launch_verify_tree_norm_gated_g16<k_max_n, false, true, true, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev,
                stream);
            break;
        case 4:
            launch_verify_tree_norm_gated_g16<k_max_n, true, false, false, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens,
                tree_parents_dev, stream);
            break;
        case 5:
            launch_verify_tree_norm_gated_g16<k_max_n, true, false, true, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens,
                tree_parents_dev, stream);
            break;
        case 6:
            launch_verify_tree_norm_gated_g16<k_max_n, true, true, false, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev,
                stream);
            break;
        case 7:
            launch_verify_tree_norm_gated_g16<k_max_n, true, true, true, k_has_fold>(
                shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_state_out, prev_conv_in,
                prev_conv_out, prev_a, prev_b, prev_ba_stride, prev_path_nodes, prev_path_len_dev,
                prev_path_len, prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
                a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, rec_state_io, z,
                eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev,
                stream);
            break;
    }
}

template <bool k_tiled_heads, bool k_emit_q8, bool k_evict_state>
void launch_verify_tree_batched(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a,
    const __nv_bfloat16* b, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    int gate_stride, const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
    const __nv_bfloat16* z, int eff_z_stride, const float* norm_w, __nv_bfloat16* out,
    int32_t* q8_qs, float* q8_ds, int b_bucket, int m_stride, const int32_t* tree_parents_dev,
    int eff_tree_stride, bool save_conv_snapshots, cudaStream_t stream) {
    constexpr std::size_t k_smem_bytes =
        static_cast<std::size_t>(k_max_batched_tree_tokens / 2) * k_tree_batch_tile_rows * 128u *
        sizeof(float);
    auto* const kernel = conv1d_recurrent_verify_tree_norm_gated_batched_kernel<
        k_tiled_heads, k_emit_q8, k_evict_state>;
    static cuda::DeviceCache<bool> smem_configured;
    (void)smem_configured.get([&] {
        configure_tree_smem_carveout(reinterpret_cast<const void*>(kernel), k_smem_bytes);
        return true;
    });
    const dim3 grid(static_cast<unsigned>(shape.v_heads), 1u, static_cast<unsigned>(b_bucket));
    detail::launch_maybe_pdl(
        kernel, grid, dim3(k_tree_batch_threads), k_smem_bytes, stream,
        detail::pdl_device_enabled(),
        qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias,
        a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out, q8_qs,
        reinterpret_cast<float2*>(q8_ds), shape.k_heads, shape.v_heads, shape.v_per_k(), m_stride,
        tree_parents_dev, eff_tree_stride, shape.rms_eps, save_conv_snapshots,
        shape.gate_act == GateAct::silu);
}

template <int k_head_dim, bool k_tiled_heads>
void launch_commit_replay_tree_evict(bool evict, dim3 grid, const TreeReplayCommitParams& params,
                                     int eff_ba_stride, cudaStream_t stream) {
    const bool use_pdl = detail::pdl_device_enabled();
    if (evict) {
        detail::launch_maybe_pdl(
            commit_replay_tree_ssm_kernel<k_head_dim, k_tiled_heads, true>, grid, dim3(k_threads),
            0, stream, use_pdl, params.rec_states_dev, params.conv_out_dev, params.a_dev,
            params.b_dev, params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev,
            params.path_nodes_dev, params.path_len_dev, params.path_len, params.max_nodes,
            params.shape.k_heads, params.shape.v_per_k(), params.shape.key_dim(),
            params.shape.qkv_dim(), eff_ba_stride, params.shape.rms_eps, params.a_is_neg_exp);
    } else {
        detail::launch_maybe_pdl(
            commit_replay_tree_ssm_kernel<k_head_dim, k_tiled_heads, false>, grid, dim3(k_threads),
            0, stream, use_pdl, params.rec_states_dev, params.conv_out_dev, params.a_dev,
            params.b_dev, params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev,
            params.path_nodes_dev, params.path_len_dev, params.path_len, params.max_nodes,
            params.shape.k_heads, params.shape.v_per_k(), params.shape.key_dim(),
            params.shape.qkv_dim(), eff_ba_stride, params.shape.rms_eps, params.a_is_neg_exp);
    }
}

template <int k_head_dim>
void dispatch_commit_replay_tree_batched_flags(bool tiled, bool evict, dim3 grid,
                                               const BatchTreeReplayCommitParams& params,
                                               int eff_path_stride, int eff_ba_stride,
                                               cudaStream_t stream) {
    const Shape& s = params.shape;
    const bool use_pdl = detail::pdl_device_enabled();
    if (tiled) {
        if (evict) {
            detail::launch_maybe_pdl(
                commit_replay_tree_multi_batched_kernel<k_head_dim, true, true>, grid,
                dim3(k_threads), 0, stream, use_pdl, params.slots_dev, params.lanes_dev,
                params.path_nodes_dev, params.path_lens_dev, params.conv_out_dev, params.a_dev,
                params.b_dev, params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev,
                params.b_bucket, params.m_stride, eff_path_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        } else {
            detail::launch_maybe_pdl(
                commit_replay_tree_multi_batched_kernel<k_head_dim, true, false>, grid,
                dim3(k_threads), 0, stream, use_pdl, params.slots_dev, params.lanes_dev,
                params.path_nodes_dev, params.path_lens_dev, params.conv_out_dev, params.a_dev,
                params.b_dev, params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev,
                params.b_bucket, params.m_stride, eff_path_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        }
    } else if (evict) {
        detail::launch_maybe_pdl(
            commit_replay_tree_multi_batched_kernel<k_head_dim, false, true>, grid, dim3(k_threads),
            0, stream, use_pdl, params.slots_dev, params.lanes_dev, params.path_nodes_dev,
            params.path_lens_dev, params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev,
            params.dt_bias_dev, params.ba_stride_dev, params.b_bucket, params.m_stride,
            eff_path_stride, s.k_heads, s.v_per_k(), s.key_dim(), s.qkv_dim(), eff_ba_stride,
            s.rms_eps, params.a_is_neg_exp);
    } else {
        detail::launch_maybe_pdl(
            commit_replay_tree_multi_batched_kernel<k_head_dim, false, false>, grid,
            dim3(k_threads), 0, stream, use_pdl, params.slots_dev, params.lanes_dev,
            params.path_nodes_dev, params.path_lens_dev, params.conv_out_dev, params.a_dev,
            params.b_dev, params.a_log_dev, params.dt_bias_dev, params.ba_stride_dev,
            params.b_bucket, params.m_stride, eff_path_stride, s.k_heads, s.v_per_k(), s.key_dim(),
            s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
    }
}

void validate_verify_tree_solo_args(const Shape& shape, const __nv_bfloat16* qkv_raw,
                                    int qkv_stride, const float* conv_w, const __nv_bfloat16* a,
                                    const __nv_bfloat16* b, const float* a_log,
                                    const float* dt_bias, const float* rec_state,
                                    const __nv_bfloat16* z, int eff_z_stride, const float* norm_w,
                                    const __nv_bfloat16* out, const int32_t* head_counters,
                                    int tokens, int gate_stride) {
    if (shape.k_heads <= 0 || shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: invalid head counts");
    }
    if (shape.head_dim != 128 || shape.conv_k != 4) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: requires head_dim=128, conv_k=4");
    }
    if (tokens < 0 || tokens > k_max_tree_verify_tokens) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: tokens out of range [0, 16]");
    }
    if (tokens == 0) return;
    if (!qkv_raw || !conv_w || !a || !b || !a_log || !dt_bias || !z || !norm_w || !out ||
        !head_counters) {
        throw std::invalid_argument("gdn::conv1d_recurrent_verify_tree_norm_gated: null pointer");
    }
    if (qkv_stride < shape.qkv_dim()) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: qkv_stride smaller than qkv_dim");
    }
    if (eff_z_stride < shape.value_dim() || (eff_z_stride & 3) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: invalid z_stride");
    }
    if (gate_stride < shape.v_heads) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: ba_stride smaller than v_heads");
    }
    if (((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) != 0u) ||
        (rec_state != nullptr && (reinterpret_cast<std::uintptr_t>(rec_state) & 15u) != 0u)) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: unaligned pointer");
    }
}

}  // namespace

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens < 0 || v_heads <= 0) {
        throw std::invalid_argument("gdn::compute_gates: invalid tokens or v_heads");
    }
    if (tokens == 0) return;
    if (!a || !b || !a_log || !dt_bias || !g_out || !beta_out) {
        throw std::invalid_argument("gdn::compute_gates: null pointer");
    }
    const int total = tokens * v_heads;
    const int blocks = math::ceil_div(total, k_gate_threads);
    detail::launch_maybe_pdl(compute_gates_kernel, dim3(static_cast<unsigned>(blocks)),
                             dim3(k_gate_threads), 0, stream, detail::pdl_device_enabled(), a, b,
                             a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens) {
    launch_recurrent<float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr,
                                   nullptr, 0, nullptr, nullptr, false, state_in, state_out, out,
                                   tokens, stream, state_snapshots, commit_tokens);
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens) {
    launch_recurrent<__nv_bfloat16, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                           nullptr, nullptr, 0, nullptr, nullptr, false, state_in,
                                           state_out, out, tokens, stream, state_snapshots,
                                           commit_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int ba_stride) {
    launch_recurrent<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a,
                                  b, ba_stride, a_log, dt_bias, a_is_neg_exp, state_in, state_out,
                                  out, tokens, stream, state_snapshots, commit_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int ba_stride) {
    launch_recurrent<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          state_in, state_out, out, tokens, stream, state_snapshots,
                                          commit_tokens);
}

bool recurrent_step_fused_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
    float* state_out, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters, int tokens,
    cudaStream_t stream, float* state_snapshots, int commit_tokens, int ba_stride) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (commit_tokens > tokens) {
        throw std::invalid_argument(
            "gdn::recurrent_step_fused_norm_gated_q8: commit_tokens exceeds tokens");
    }
    if (tokens == 0) return false;
    if (!a || !b || !a_log || !dt_bias || !z || !norm_w) {
        throw std::invalid_argument("gdn::recurrent_step_fused_norm_gated_q8: null pointer");
    }
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    if (eff_z_stride < shape.value_dim()) {
        throw std::invalid_argument(
            "gdn::recurrent_step_fused_norm_gated_q8: z_stride smaller than value_dim");
    }

    const bool aligned_z = ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((eff_z_stride & 3) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    if (shape.head_dim == 128 && aligned_z && head_counters != nullptr) {
        const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
        const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
        const bool tiled = (shape.head_map == HeadMap::tiled);
        const bool evict = !shape.persist_state_l2;
        const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
        switch (mask) {
            case 0:
                launch_fused_norm_gated_128<false, false, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 1:
                launch_fused_norm_gated_128<false, false, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 2:
                launch_fused_norm_gated_128<false, true, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 3:
                launch_fused_norm_gated_128<false, true, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 4:
                launch_fused_norm_gated_128<true, false, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 5:
                launch_fused_norm_gated_128<true, false, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, nullptr, nullptr, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 6:
                launch_fused_norm_gated_128<true, true, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, eff_commit,
                    stream);
                break;
            case 7:
                launch_fused_norm_gated_128<true, true, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, state_in, state_out, state_snapshots, z,
                    eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens, eff_commit,
                    stream);
                break;
        }
        return emit_q8;
    }

    recurrent_step_fused(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                         a_is_neg_exp, state_in, state_out, out, tokens, stream, state_snapshots,
                         commit_tokens, ba_stride);
    if (emit_q8) {
        return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, tokens,
                                                 shape.v_heads, shape.head_dim, shape.rms_eps, out,
                                                 q8_qs, q8_ds, stream, shape.gate_act);
    }
    rms_norm_gated_sigmoid_strided(out, z, eff_z_stride, norm_w, tokens, shape.v_heads,
                                   shape.head_dim, shape.rms_eps, out, stream, shape.gate_act);
    return false;
}

bool recurrent_step_conv_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* head_counters, cudaStream_t stream) {
    return launch_recurrent_step_conv_norm_gated_impl<false>(
        shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in, state_out,
        z, norm_w, out, nullptr, nullptr, head_counters, stream);
}

bool recurrent_step_conv_norm_gated_q8(
    const Shape& shape, const __nv_bfloat16* qkv_raw, const float* conv_w, float* conv_state,
    const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
    bool a_is_neg_exp, const float* state_in, float* state_out, const __nv_bfloat16* z,
    const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int32_t* head_counters,
    cudaStream_t stream) {
    return launch_recurrent_step_conv_norm_gated_impl<true>(
        shape, qkv_raw, conv_w, conv_state, a, b, a_log, dt_bias, a_is_neg_exp, state_in, state_out,
        z, norm_w, out, q8_qs, q8_ds, head_counters, stream);
}

bool conv1d_recurrent_verify_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, cudaStream_t stream, int ba_stride) {
    if (shape.k_heads <= 0 || shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument("gdn::conv1d_recurrent_verify_norm_gated: invalid head counts");
    }
    if (shape.head_dim != 128 && shape.head_dim != 64) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated: head_dim must be 64 or 128");
    }
    if (shape.conv_k < 2 || shape.conv_k > 4) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated: conv_k must be in [2, 4]");
    }
    if (tokens < 0) {
        throw std::invalid_argument("gdn::conv1d_recurrent_verify_norm_gated: negative tokens");
    }
    if (tokens == 0) return false;
    if (!qkv_raw || !conv_w || !a || !b || !a_log || !dt_bias || !z || !norm_w || !out) {
        throw std::invalid_argument("gdn::conv1d_recurrent_verify_norm_gated: null pointer");
    }
    const int qkv_dim = shape.qkv_dim();
    if (qkv_stride < qkv_dim) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated: qkv_stride smaller than qkv_dim");
    }
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    if (eff_z_stride < shape.value_dim()) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated: z_stride smaller than value_dim");
    }

    const bool aligned =
        ((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) && ((eff_z_stride & 3) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u) &&
        (rec_state_in == nullptr || (reinterpret_cast<std::uintptr_t>(rec_state_in) & 15u) == 0u);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;

    if (shape.head_dim == 128 && shape.conv_k == 4 && aligned && head_counters != nullptr) {
        const bool tiled = (shape.head_map == HeadMap::tiled);
        const bool evict = !shape.persist_state_l2;
        const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
        switch (mask) {
            case 0:
                launch_verify_norm_gated_g16<false, false, false>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, nullptr, nullptr, head_counters,
                    tokens, stream);
                break;
            case 1:
                launch_verify_norm_gated_g16<false, false, true>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, nullptr, nullptr, head_counters,
                    tokens, stream);
                break;
            case 2:
                launch_verify_norm_gated_g16<false, true, false>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                    stream);
                break;
            case 3:
                launch_verify_norm_gated_g16<false, true, true>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                    stream);
                break;
            case 4:
                launch_verify_norm_gated_g16<true, false, false>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, nullptr, nullptr, head_counters,
                    tokens, stream);
                break;
            case 5:
                launch_verify_norm_gated_g16<true, false, true>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, nullptr, nullptr, head_counters,
                    tokens, stream);
                break;
            case 6:
                launch_verify_norm_gated_g16<true, true, false>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                    stream);
                break;
            case 7:
                launch_verify_norm_gated_g16<true, true, true>(
                    shape, qkv_raw, qkv_stride, conv_w, conv_state_in, conv_snapshots,
                    qkv_conv_stash, conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride,
                    rec_state_in, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                    stream);
                break;
        }
        return emit_q8;
    }

    if (!qkv_conv_stash) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated: fallback requires qkv_conv_stash");
    }
    if (conv_in_stash != nullptr) {
        const std::size_t width_bytes = static_cast<std::size_t>(qkv_dim) * sizeof(__nv_bfloat16);
        const std::size_t src_pitch = static_cast<std::size_t>(qkv_stride) * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpy2DAsync(conv_in_stash, width_bytes, qkv_raw, src_pitch, width_bytes,
                                     static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                                     stream));
    }
    conv1d_silu_strided(qkv_raw, qkv_stride, conv_w, conv_state_in, nullptr, qkv_conv_stash, tokens,
                        qkv_dim, shape.conv_k, stream, conv_snapshots, 0);
    return recurrent_step_fused_norm_gated_q8(
        shape, qkv_conv_stash, qkv_conv_stash + shape.key_dim(),
        qkv_conv_stash + 2 * shape.key_dim(), qkv_dim, qkv_dim, qkv_dim, a, b, a_log, dt_bias,
        a_is_neg_exp, rec_state_in, nullptr, z, eff_z_stride, norm_w, out, q8_qs, q8_ds,
        head_counters, tokens, stream, nullptr, 0, ba_stride);
}

void commit_replay_ssm(const ReplayCommitParams& params, int commit_len,
                       const int32_t* commit_len_dev, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_ssm: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: negative num_layers");
    }
    if (!commit_len_dev && commit_len < 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: negative commit_len");
    }
    if (params.num_layers == 0 || (!commit_len_dev && commit_len == 0)) return;
    if (!params.states_dev || !params.conv_out_dev || !params.a_dev || !params.b_dev ||
        !params.a_log_dev || !params.dt_bias_dev) {
        throw std::invalid_argument("gdn::commit_replay_ssm: null pointer array");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument("gdn::commit_replay_ssm: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads),
                    static_cast<unsigned>(s.head_dim / k_cta_rows),
                    static_cast<unsigned>(params.num_layers));
    const bool tiled = (s.head_map == HeadMap::tiled);
    const bool evict = !s.persist_state_l2;
    if (s.head_dim == 128) {
        if (tiled) {
            launch_commit_replay_evict<128, true>(evict, grid, params, eff_ba_stride, commit_len,
                                                  commit_len_dev, stream);
        } else {
            launch_commit_replay_evict<128, false>(evict, grid, params, eff_ba_stride, commit_len,
                                                   commit_len_dev, stream);
        }
    } else {
        if (tiled) {
            launch_commit_replay_evict<64, true>(evict, grid, params, eff_ba_stride, commit_len,
                                                 commit_len_dev, stream);
        } else {
            launch_commit_replay_evict<64, false>(evict, grid, params, eff_ba_stride, commit_len,
                                                  commit_len_dev, stream);
        }
    }
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state) {
    launch_recurrent_batched<float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                           nullptr, nullptr, 0, nullptr, nullptr, false, slots_dev,
                                           lanes_dev, out, b_bucket, m_stride, stream,
                                           update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, __nv_bfloat16* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state) {
    launch_recurrent_batched<__nv_bfloat16, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                   beta, nullptr, nullptr, 0, nullptr, nullptr,
                                                   false, slots_dev, lanes_dev, out, b_bucket,
                                                   m_stride, stream, update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            float* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state, int ba_stride) {
    launch_recurrent_batched<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          slots_dev, lanes_dev, out, b_bucket, m_stride, stream,
                                          update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            __nv_bfloat16* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state, int ba_stride) {
    launch_recurrent_batched<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride,
                                                  nullptr, nullptr, a, b, ba_stride, a_log,
                                                  dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                                                  b_bucket, m_stride, stream, update_state);
}

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                                  int m_stride, cudaStream_t stream, bool update_state,
                                  int ba_stride) {
    launch_recurrent_batched<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          slots_dev, lanes_dev, out, b_bucket, m_stride, stream,
                                          update_state);
}

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, __nv_bfloat16* out,
                                  int b_bucket, int m_stride, cudaStream_t stream,
                                  bool update_state, int ba_stride) {
    launch_recurrent_batched<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride,
                                                  nullptr, nullptr, a, b, ba_stride, a_log,
                                                  dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                                                  b_bucket, m_stride, stream, update_state);
}

bool recurrent_step_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
    const BatchLaneControl* lanes_dev, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int b_bucket, int m_stride,
    cudaStream_t stream, bool update_state, int ba_stride) {
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument(
            "gdn::recurrent_step_norm_gated_batched: invalid batch or stride");
    }
    const int total_rows = b_bucket * m_stride;
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, total_rows);
    if (b_bucket == 0) return false;
    if (!a || !b || !a_log || !dt_bias || !slots_dev || !lanes_dev || !z || !norm_w) {
        throw std::invalid_argument("gdn::recurrent_step_norm_gated_batched: null pointer");
    }
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    if (eff_z_stride < shape.value_dim()) {
        throw std::invalid_argument(
            "gdn::recurrent_step_norm_gated_batched: z_stride smaller than value_dim");
    }
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if (gate_stride < shape.v_heads) {
        throw std::invalid_argument(
            "gdn::recurrent_step_norm_gated_batched: ba_stride smaller than v_heads");
    }
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(q) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(k) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(v) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                         ((eff_z_stride & 3) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) == 0u);
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    if (shape.head_dim == 128 && aligned) {
        const bool tiled = (shape.head_map == HeadMap::tiled);
        const bool evict = !shape.persist_state_l2;
        const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
        switch (mask) {
            case 0:
                launch_rec_norm_batched_v128<false, false, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    nullptr, nullptr, b_bucket, m_stride, update_state, stream);
                break;
            case 1:
                launch_rec_norm_batched_v128<false, false, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    nullptr, nullptr, b_bucket, m_stride, update_state, stream);
                break;
            case 2:
                launch_rec_norm_batched_v128<false, true, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    q8_qs, q8_ds, b_bucket, m_stride, update_state, stream);
                break;
            case 3:
                launch_rec_norm_batched_v128<false, true, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    q8_qs, q8_ds, b_bucket, m_stride, update_state, stream);
                break;
            case 4:
                launch_rec_norm_batched_v128<true, false, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    nullptr, nullptr, b_bucket, m_stride, update_state, stream);
                break;
            case 5:
                launch_rec_norm_batched_v128<true, false, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    nullptr, nullptr, b_bucket, m_stride, update_state, stream);
                break;
            case 6:
                launch_rec_norm_batched_v128<true, true, false>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    q8_qs, q8_ds, b_bucket, m_stride, update_state, stream);
                break;
            case 7:
                launch_rec_norm_batched_v128<true, true, true>(
                    shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                    a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                    q8_qs, q8_ds, b_bucket, m_stride, update_state, stream);
                break;
        }
        return emit_q8;
    }

    recurrent_step_fused_batched(shape, q, k, v, q_stride, k_stride, v_stride, a, b, a_log, dt_bias,
                                 a_is_neg_exp, slots_dev, lanes_dev, out, b_bucket, m_stride,
                                 stream, update_state, ba_stride);
    if (emit_q8) {
        return rms_norm_gated_sigmoid_strided_q8(out, z, eff_z_stride, norm_w, total_rows,
                                                 shape.v_heads, shape.head_dim, shape.rms_eps, out,
                                                 q8_qs, q8_ds, stream, shape.gate_act);
    }
    rms_norm_gated_sigmoid_strided(out, z, eff_z_stride, norm_w, total_rows, shape.v_heads,
                                   shape.head_dim, shape.rms_eps, out, stream, shape.gate_act);
    return false;
}

bool conv1d_recurrent_verify_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
    const BatchLaneControl* lanes_dev, const __nv_bfloat16* z, int z_stride, const float* norm_w,
    __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds, int b_bucket, int m_stride,
    cudaStream_t stream, bool save_conv_snapshots, int ba_stride) {
    if (shape.k_heads <= 0 || shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: invalid head counts");
    }
    if (shape.head_dim != 128 || shape.conv_k != 4) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: requires head_dim=128, conv_k=4");
    }
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: invalid batch or stride");
    }
    if (b_bucket == 0) return false;
    if (!qkv_raw || !conv_w || !a || !b || !a_log || !dt_bias || !slots_dev || !lanes_dev || !z ||
        !norm_w || !out) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: null pointer");
    }
    const int qkv_dim = shape.qkv_dim();
    if (qkv_stride < qkv_dim) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: qkv_stride smaller than qkv_dim");
    }
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    if (eff_z_stride < shape.value_dim() || (eff_z_stride & 3) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: invalid z_stride");
    }
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if (gate_stride < shape.v_heads) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: ba_stride smaller than v_heads");
    }
    if (((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) != 0u)) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_norm_gated_batched: unaligned pointer");
    }

    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;
    const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
    switch (mask) {
        case 0:
            launch_verify_norm_batched_v128<false, false, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                nullptr, nullptr, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 1:
            launch_verify_norm_batched_v128<false, false, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                nullptr, nullptr, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 2:
            launch_verify_norm_batched_v128<false, true, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out, q8_qs,
                q8_ds, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 3:
            launch_verify_norm_batched_v128<false, true, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out, q8_qs,
                q8_ds, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 4:
            launch_verify_norm_batched_v128<true, false, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                nullptr, nullptr, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 5:
            launch_verify_norm_batched_v128<true, false, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out,
                nullptr, nullptr, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 6:
            launch_verify_norm_batched_v128<true, true, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out, q8_qs,
                q8_ds, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
        case 7:
            launch_verify_norm_batched_v128<true, true, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, a, b, a_log, dt_bias,
                a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w, out, q8_qs,
                q8_ds, b_bucket, m_stride, save_conv_snapshots, stream);
            break;
    }
    return emit_q8;
}

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const float* g, const float* beta,
                           const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           int b_bucket, int m_stride, cudaStream_t stream,
                           const int32_t* accepted_idx_dev) {
    launch_commit_replay_single_batched<false>(shape, k, v, k_stride, v_stride, g, beta, nullptr,
                                               nullptr, 0, nullptr, nullptr, false, slots_dev,
                                               lanes_dev, b_bucket, m_stride, stream,
                                               accepted_idx_dev);
}

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const __nv_bfloat16* a,
                           const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                           bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                           const BatchLaneControl* lanes_dev, int b_bucket, int m_stride,
                           cudaStream_t stream, const int32_t* accepted_idx_dev, int ba_stride) {
    launch_commit_replay_single_batched<true>(shape, k, v, k_stride, v_stride, nullptr, nullptr, a,
                                              b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev,
                                              lanes_dev, b_bucket, m_stride, stream,
                                              accepted_idx_dev);
}

void commit_replay_batched(const BatchReplayCommitParams& params, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_batched: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_batched: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0 || params.b_bucket < 0 || params.m_stride <= 0) {
        throw std::invalid_argument(
            "gdn::commit_replay_batched: invalid num_layers, b_bucket, or m_stride");
    }
    if (params.num_layers == 0 || params.b_bucket == 0) return;
    if (!params.slots_dev || !params.lanes_dev || !params.conv_out_dev || !params.a_dev ||
        !params.b_dev || !params.a_log_dev || !params.dt_bias_dev) {
        throw std::invalid_argument("gdn::commit_replay_batched: null pointer array");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument("gdn::commit_replay_batched: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads),
                    static_cast<unsigned>(s.head_dim / k_cta_rows),
                    static_cast<unsigned>(params.num_layers * params.b_bucket));
    const bool tiled = (s.head_map == HeadMap::tiled);
    const bool evict = !s.persist_state_l2;
    if (s.head_dim == 128) {
        dispatch_commit_replay_multi_flags<128>(tiled, evict, grid, params, eff_ba_stride, stream);
    } else {
        dispatch_commit_replay_multi_flags<64>(tiled, evict, grid, params, eff_ba_stride, stream);
    }

    if (params.commit_conv_snap && s.conv_k >= 2) {
        const std::size_t state_elems = s.conv_state_elems();
        const unsigned grid_x =
            static_cast<unsigned>((state_elems + static_cast<std::size_t>(k_snap_threads) - 1) /
                                  static_cast<std::size_t>(k_snap_threads));
        const dim3 conv_grid(grid_x, static_cast<unsigned>(params.b_bucket),
                             static_cast<unsigned>(params.num_layers));
        commit_conv_snap_multi_batched_kernel<<<conv_grid, k_snap_threads, 0, stream>>>(
            params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.m_stride,
            state_elems);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool conv1d_recurrent_verify_tree_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const float* conv_state_in, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* rec_state_in,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const int32_t* tree_parents_dev,
    cudaStream_t stream, int ba_stride) {
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    validate_verify_tree_solo_args(shape, qkv_raw, qkv_stride, conv_w, a, b, a_log, dt_bias,
                                   rec_state_in, z, eff_z_stride, norm_w, out, head_counters,
                                   tokens, gate_stride);
    if (tokens == 0) return false;
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    if (tokens <= 5) {
        dispatch_verify_tree_flags<5, false>(
            shape, qkv_raw, qkv_stride, conv_w, conv_state_in, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
            a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, nullptr, z, eff_z_stride,
            norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    } else if (tokens <= 8) {
        dispatch_verify_tree_flags<8, false>(
            shape, qkv_raw, qkv_stride, conv_w, conv_state_in, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
            a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, nullptr, z, eff_z_stride,
            norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    } else {
        dispatch_verify_tree_flags<16, false>(
            shape, qkv_raw, qkv_stride, conv_w, conv_state_in, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b,
            a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_in, nullptr, z, eff_z_stride,
            norm_w, out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    }
    return emit_q8;
}

bool conv1d_recurrent_verify_tree_norm_gated(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    const TreeDeferredFold& fold, float* conv_snapshots, __nv_bfloat16* qkv_conv_stash,
    __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp, float* rec_state_io,
    const __nv_bfloat16* z, int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs,
    float* q8_ds, int32_t* head_counters, int tokens, const int32_t* tree_parents_dev,
    cudaStream_t stream, int ba_stride) {
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    validate_verify_tree_solo_args(shape, qkv_raw, qkv_stride, conv_w, a, b, a_log, dt_bias,
                                   rec_state_io, z, eff_z_stride, norm_w, out, head_counters,
                                   tokens, gate_stride);
    if (tokens == 0) return false;
    if (fold.conv_state_out != nullptr && fold.conv_state_out == fold.conv_state_prev) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated: fold.conv_state_out must not alias "
            "conv_state_prev");
    }
    const bool has_fold = (fold.prev_path_len_dev != nullptr) || (fold.prev_path_len > 0) ||
                          (fold.conv_state_out != nullptr);
    const int prev_gate_stride = fold.prev_ba_stride > 0 ? fold.prev_ba_stride : shape.v_heads;
    if (fold.prev_path_len_dev != nullptr || fold.prev_path_len > 0) {
        if (!fold.prev_conv_in || !fold.prev_conv_out || !fold.prev_a || !fold.prev_b ||
            !fold.prev_path_nodes_dev || fold.prev_max_nodes <= 0) {
            throw std::invalid_argument(
                "gdn::conv1d_recurrent_verify_tree_norm_gated: incomplete deferred fold buffers");
        }
        if (prev_gate_stride < shape.v_heads) {
            throw std::invalid_argument(
                "gdn::conv1d_recurrent_verify_tree_norm_gated: prev_ba_stride smaller than "
                "v_heads");
        }
        if ((conv_in_stash != nullptr && fold.prev_conv_in == conv_in_stash) ||
            (qkv_conv_stash != nullptr && fold.prev_conv_out == qkv_conv_stash)) {
            throw std::invalid_argument(
                "gdn::conv1d_recurrent_verify_tree_norm_gated: fold prev stash must not alias "
                "current stash");
        }
    }
    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    if (!has_fold) {
        if (tokens <= 5) {
            dispatch_verify_tree_flags<5, false>(
                shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash,
                conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_io,
                nullptr, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                tree_parents_dev, emit_q8, stream);
        } else if (tokens <= 8) {
            dispatch_verify_tree_flags<8, false>(
                shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash,
                conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_io,
                nullptr, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                tree_parents_dev, emit_q8, stream);
        } else {
            dispatch_verify_tree_flags<16, false>(
                shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, nullptr, nullptr, 0, 0, conv_snapshots, qkv_conv_stash,
                conv_in_stash, a, b, a_log, dt_bias, a_is_neg_exp, gate_stride, rec_state_io,
                nullptr, z, eff_z_stride, norm_w, out, q8_qs, q8_ds, head_counters, tokens,
                tree_parents_dev, emit_q8, stream);
        }
        return emit_q8;
    }
    if (tokens <= 5) {
        dispatch_verify_tree_flags<5, true>(
            shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, fold.conv_state_out,
            fold.prev_conv_in, fold.prev_conv_out, fold.prev_a, fold.prev_b, prev_gate_stride,
            fold.prev_path_nodes_dev, fold.prev_path_len_dev, fold.prev_path_len,
            fold.prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b, a_log,
            dt_bias, a_is_neg_exp, gate_stride, nullptr, rec_state_io, z, eff_z_stride, norm_w,
            out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    } else if (tokens <= 8) {
        dispatch_verify_tree_flags<8, true>(
            shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, fold.conv_state_out,
            fold.prev_conv_in, fold.prev_conv_out, fold.prev_a, fold.prev_b, prev_gate_stride,
            fold.prev_path_nodes_dev, fold.prev_path_len_dev, fold.prev_path_len,
            fold.prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b, a_log,
            dt_bias, a_is_neg_exp, gate_stride, nullptr, rec_state_io, z, eff_z_stride, norm_w,
            out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    } else {
        dispatch_verify_tree_flags<16, true>(
            shape, qkv_raw, qkv_stride, conv_w, fold.conv_state_prev, fold.conv_state_out,
            fold.prev_conv_in, fold.prev_conv_out, fold.prev_a, fold.prev_b, prev_gate_stride,
            fold.prev_path_nodes_dev, fold.prev_path_len_dev, fold.prev_path_len,
            fold.prev_max_nodes, conv_snapshots, qkv_conv_stash, conv_in_stash, a, b, a_log,
            dt_bias, a_is_neg_exp, gate_stride, nullptr, rec_state_io, z, eff_z_stride, norm_w,
            out, q8_qs, q8_ds, head_counters, tokens, tree_parents_dev, emit_q8, stream);
    }
    return emit_q8;
}

void commit_replay_tree(const TreeReplayCommitParams& params, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_tree: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_tree: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0 || params.max_nodes < 0) {
        throw std::invalid_argument("gdn::commit_replay_tree: negative num_layers or max_nodes");
    }
    if (!params.path_len_dev && params.path_len < 0) {
        throw std::invalid_argument("gdn::commit_replay_tree: negative path_len");
    }
    if (params.num_layers == 0 || params.max_nodes == 0 ||
        (!params.path_len_dev && params.path_len == 0)) {
        return;
    }
    if (!params.rec_states_dev || !params.conv_out_dev || !params.a_dev || !params.b_dev ||
        !params.a_log_dev || !params.dt_bias_dev || !params.path_nodes_dev) {
        throw std::invalid_argument("gdn::commit_replay_tree: null pointer array");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument("gdn::commit_replay_tree: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads),
                    static_cast<unsigned>(s.head_dim / k_cta_rows),
                    static_cast<unsigned>(params.num_layers));
    const bool tiled = (s.head_map == HeadMap::tiled);
    const bool evict = !s.persist_state_l2;
    if (s.head_dim == 128) {
        if (tiled) {
            launch_commit_replay_tree_evict<128, true>(evict, grid, params, eff_ba_stride, stream);
        } else {
            launch_commit_replay_tree_evict<128, false>(evict, grid, params, eff_ba_stride, stream);
        }
    } else {
        if (tiled) {
            launch_commit_replay_tree_evict<64, true>(evict, grid, params, eff_ba_stride, stream);
        } else {
            launch_commit_replay_tree_evict<64, false>(evict, grid, params, eff_ba_stride, stream);
        }
    }

    if (params.commit_conv && s.conv_k >= 2) {
        if (!params.conv_states_dev) {
            throw std::invalid_argument(
                "gdn::commit_replay_tree: commit_conv requires conv_states_dev");
        }
        if (params.conv_snapshots_dev != nullptr) {
            const std::size_t state_elems = s.conv_state_elems();
            const unsigned grid_x = static_cast<unsigned>(
                (state_elems + static_cast<std::size_t>(k_snap_threads) - 1) /
                static_cast<std::size_t>(k_snap_threads));
            const dim3 conv_grid(grid_x, static_cast<unsigned>(params.num_layers));
            commit_conv_tree_snap_multi_kernel<<<conv_grid, k_snap_threads, 0, stream>>>(
                params.conv_states_dev, params.conv_snapshots_dev, params.path_nodes_dev,
                params.path_len_dev, params.path_len, params.max_nodes, state_elems);
            CUDA_CHECK(cudaGetLastError());
        } else if (params.conv_in_dev != nullptr) {
            if (s.conv_k > 4) {
                throw std::invalid_argument(
                    "gdn::commit_replay_tree: conv replay supports conv_k in [2, 4]");
            }
            const int qkv_dim = s.qkv_dim();
            const unsigned grid_x =
                static_cast<unsigned>(math::ceil_div(qkv_dim, k_snap_threads));
            const dim3 conv_grid(grid_x, static_cast<unsigned>(params.num_layers));
            commit_conv_tree_replay_multi_kernel<<<conv_grid, k_snap_threads, 0, stream>>>(
                params.conv_states_dev, params.conv_in_dev, params.path_nodes_dev,
                params.path_len_dev, params.path_len, params.max_nodes, qkv_dim,
                s.conv_state_rows());
            CUDA_CHECK(cudaGetLastError());
        } else {
            throw std::invalid_argument(
                "gdn::commit_replay_tree: commit_conv requires conv_snapshots_dev or conv_in_dev");
        }
    }
}

bool conv1d_recurrent_verify_tree_norm_gated_batched(
    const Shape& shape, const __nv_bfloat16* qkv_raw, int qkv_stride, const float* conv_w,
    __nv_bfloat16* qkv_conv_stash, __nv_bfloat16* conv_in_stash, const __nv_bfloat16* a,
    const __nv_bfloat16* b, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, const __nv_bfloat16* z,
    int z_stride, const float* norm_w, __nv_bfloat16* out, int32_t* q8_qs, float* q8_ds,
    int b_bucket, int m_stride, const int32_t* tree_parents_dev, cudaStream_t stream,
    bool save_conv_snapshots, int ba_stride, int tree_stride) {
    if (shape.k_heads <= 0 || shape.v_heads <= 0 || (shape.v_heads % shape.k_heads) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: invalid head counts");
    }
    if (shape.head_dim != 128 || shape.conv_k != 4) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: requires head_dim=128, "
            "conv_k=4");
    }
    if (b_bucket < 0 || m_stride <= 0 || m_stride > k_max_batched_tree_tokens) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: invalid batch or m_stride");
    }
    if (b_bucket == 0) return false;
    if (!qkv_raw || !conv_w || !a || !b || !a_log || !dt_bias || !slots_dev || !lanes_dev || !z ||
        !norm_w || !out) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: null pointer");
    }
    if (qkv_stride < shape.qkv_dim()) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: qkv_stride smaller than "
            "qkv_dim");
    }
    const int eff_z_stride = z_stride > 0 ? z_stride : shape.value_dim();
    if (eff_z_stride < shape.value_dim() || (eff_z_stride & 3) != 0) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: invalid z_stride");
    }
    const int gate_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if (gate_stride < shape.v_heads) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: ba_stride smaller than "
            "v_heads");
    }
    const int eff_tree_stride = tree_stride > 0 ? tree_stride : m_stride;
    if (tree_parents_dev != nullptr && eff_tree_stride < m_stride) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: tree_stride smaller than "
            "m_stride");
    }
    if (((reinterpret_cast<std::uintptr_t>(conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(z) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(out) & 7u) != 0u) ||
        ((reinterpret_cast<std::uintptr_t>(norm_w) & 15u) != 0u)) {
        throw std::invalid_argument(
            "gdn::conv1d_recurrent_verify_tree_norm_gated_batched: unaligned pointer");
    }

    const bool emit_q8 = (q8_qs != nullptr && q8_ds != nullptr);
    const bool tiled = (shape.head_map == HeadMap::tiled);
    const bool evict = !shape.persist_state_l2;
    const int mask = (tiled ? 4 : 0) | (emit_q8 ? 2 : 0) | (evict ? 1 : 0);
    switch (mask) {
        case 0:
            launch_verify_tree_batched<false, false, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, nullptr, nullptr, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 1:
            launch_verify_tree_batched<false, false, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, nullptr, nullptr, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 2:
            launch_verify_tree_batched<false, true, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, q8_qs, q8_ds, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 3:
            launch_verify_tree_batched<false, true, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, q8_qs, q8_ds, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 4:
            launch_verify_tree_batched<true, false, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, nullptr, nullptr, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 5:
            launch_verify_tree_batched<true, false, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, nullptr, nullptr, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 6:
            launch_verify_tree_batched<true, true, false>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, q8_qs, q8_ds, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
        case 7:
            launch_verify_tree_batched<true, true, true>(
                shape, qkv_raw, qkv_stride, conv_w, qkv_conv_stash, conv_in_stash, a, b, a_log,
                dt_bias, a_is_neg_exp, gate_stride, slots_dev, lanes_dev, z, eff_z_stride, norm_w,
                out, q8_qs, q8_ds, b_bucket, m_stride, tree_parents_dev, eff_tree_stride,
                save_conv_snapshots, stream);
            break;
    }
    return emit_q8;
}

void commit_replay_tree_batched(const BatchTreeReplayCommitParams& params, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_tree_batched: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_tree_batched: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0 || params.b_bucket < 0 || params.m_stride <= 0) {
        throw std::invalid_argument(
            "gdn::commit_replay_tree_batched: invalid num_layers, b_bucket, or m_stride");
    }
    if (params.num_layers == 0 || params.b_bucket == 0) return;
    if (!params.slots_dev || !params.lanes_dev || !params.path_nodes_dev || !params.conv_out_dev ||
        !params.a_dev || !params.b_dev || !params.a_log_dev || !params.dt_bias_dev) {
        throw std::invalid_argument("gdn::commit_replay_tree_batched: null pointer array");
    }
    const int eff_path_stride = params.path_stride > 0 ? params.path_stride : params.m_stride;
    if (eff_path_stride <= 0) {
        throw std::invalid_argument("gdn::commit_replay_tree_batched: invalid path_stride");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument(
            "gdn::commit_replay_tree_batched: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads),
                    static_cast<unsigned>(s.head_dim / k_cta_rows),
                    static_cast<unsigned>(params.num_layers * params.b_bucket));
    const bool tiled = (s.head_map == HeadMap::tiled);
    const bool evict = !s.persist_state_l2;
    if (s.head_dim == 128) {
        dispatch_commit_replay_tree_batched_flags<128>(tiled, evict, grid, params, eff_path_stride,
                                                       eff_ba_stride, stream);
    } else {
        dispatch_commit_replay_tree_batched_flags<64>(tiled, evict, grid, params, eff_path_stride,
                                                      eff_ba_stride, stream);
    }

    if (params.commit_conv && s.conv_k >= 2) {
        if (params.conv_in_dev != nullptr) {
            if (s.conv_k > 4) {
                throw std::invalid_argument(
                    "gdn::commit_replay_tree_batched: conv replay supports conv_k in [2, 4]");
            }
            const int qkv_dim = s.qkv_dim();
            const unsigned grid_x =
                static_cast<unsigned>(math::ceil_div(qkv_dim, k_snap_threads));
            const dim3 conv_grid(grid_x, static_cast<unsigned>(params.b_bucket),
                                 static_cast<unsigned>(params.num_layers));
            commit_conv_tree_replay_multi_batched_kernel<<<conv_grid, k_snap_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.path_nodes_dev, params.path_lens_dev,
                params.conv_in_dev, params.m_stride, eff_path_stride, qkv_dim, s.conv_state_rows());
            CUDA_CHECK(cudaGetLastError());
        } else {
            const std::size_t state_elems = s.conv_state_elems();
            const unsigned grid_x = static_cast<unsigned>(
                (state_elems + static_cast<std::size_t>(k_snap_threads) - 1) /
                static_cast<std::size_t>(k_snap_threads));
            const dim3 conv_grid(grid_x, static_cast<unsigned>(params.b_bucket),
                                 static_cast<unsigned>(params.num_layers));
            commit_conv_tree_snap_multi_batched_kernel<<<conv_grid, k_snap_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.path_nodes_dev, params.path_lens_dev,
                params.m_stride, eff_path_stride, state_elems);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

}  // namespace seppia::kernels::gdn
