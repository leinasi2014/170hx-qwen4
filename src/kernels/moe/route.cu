#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/moe/moe.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

constexpr int k_experts = 128;
constexpr int k_topk = 8;
constexpr int k_max_smem_experts = 1024;

__device__ __forceinline__ int32_t load_gpu_relaxed_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__global__ void __launch_bounds__(256)
topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
            int32_t* __restrict__ idx, float* __restrict__ wts, int32_t* __restrict__ counts,
            const int32_t* __restrict__ active_rows_dev) {
    __shared__ int sh_counts[k_experts];
    const int tid = static_cast<int>(threadIdx.x);
    if (counts != nullptr && tid < k_experts) sh_counts[tid] = 0;
    if (counts != nullptr) __syncthreads();

    const int live_rows =
        active_rows_dev != nullptr ? load_gpu_relaxed_i32(active_rows_dev) : tokens;
    const int t = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (t < tokens) {
        if (t >= live_rows) {
            if (lane < k_topk) {
                const std::size_t off = static_cast<std::size_t>(t) * k_topk + lane;
                idx[off] = -1;
                wts[off] = 0.0f;
            }
        } else {
            const float* lrow = logits + static_cast<std::size_t>(t) * k_experts;
            float sc[4];
            uint32_t ord[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = lane + 32 * i;
                const float l = __ldg(lrow + e);
                const float raw_s = 1.0f / (1.0f + expf(-l));
                const bool valid_s = !isnan(l) && isfinite(raw_s);
                sc[i] = valid_s ? raw_s : 0.0f;
                const float score = sc[i] + __ldg(bias + e) + 0.0f;
                ord[i] = (valid_s && !isnan(score)) ? float_order_key(score) : 1u;
            }

            int sel_e = 0;
            float sel_s = 0.0f;
#pragma unroll
            for (int k = 0; k < k_topk; ++k) {
                const uint32_t m01 = ord[0] > ord[1] ? ord[0] : ord[1];
                const uint32_t m23 = ord[2] > ord[3] ? ord[2] : ord[3];
                const uint32_t best_ord = common::warp_reduce_max_u32(m01 > m23 ? m01 : m23);
                int my_e = k_experts;
                if (ord[3] == best_ord) my_e = 96 + lane;
                if (ord[2] == best_ord) my_e = 64 + lane;
                if (ord[1] == best_ord) my_e = 32 + lane;
                if (ord[0] == best_ord) my_e = lane;
                const int win_e = common::warp_reduce_min_i32(my_e);
                const int win_lane = win_e & 31;
                const int win_slot = win_e >> 5;
                float my_s = sc[0];
                if (win_slot == 1) my_s = sc[1];
                else if (win_slot == 2) my_s = sc[2];
                else if (win_slot == 3) my_s = sc[3];
                if (lane == win_lane) {
                    if (win_slot == 0) ord[0] = 0u;
                    else if (win_slot == 1) ord[1] = 0u;
                    else if (win_slot == 2) ord[2] = 0u;
                    else ord[3] = 0u;
                }
                const float win_s = __shfl_sync(0xFFFFFFFFu, my_s, win_lane);
                if (lane == k) {
                    sel_e = win_e;
                    sel_s = win_s;
                }
            }

            if (lane < k_topk) {
                float sum = sel_s;
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFu, sum, o);
                const std::size_t off = static_cast<std::size_t>(t) * k_topk + lane;
                idx[off] = sel_e;
                wts[off] = sel_s / (sum + 1e-20f) * 8.0f;
                if (counts != nullptr) atomicAdd(&sh_counts[sel_e], 1);
            }
        }
    }

    if (counts != nullptr) {
        __syncthreads();
        if (tid < k_experts && sh_counts[tid] > 0) atomicAdd(counts + tid, sh_counts[tid]);
    }
}


template <int k_max_warps>
__device__ __forceinline__ void block_prefix_sum2(int tid, int experts, int c, int tc, int* offs,
                                                  int* tile0, int* warp_c, int* warp_t) {
    const int nwarps = (experts + 31) >> 5;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (warp < nwarps) {
        int sc = c;
        int st = tc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int oc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            const int ot = __shfl_up_sync(0xFFFFFFFFu, st, off);
            if (lane >= off) {
                sc += oc;
                st += ot;
            }
        }
        if (lane == 31) {
            warp_c[warp] = sc;
            warp_t[warp] = st;
        }
        if (tid < experts) {
            offs[tid] = sc - c;
            tile0[tid] = st - tc;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int orig_c = lane < nwarps ? warp_c[lane] : 0;
        const int orig_t = lane < nwarps ? warp_t[lane] : 0;
        int sc = orig_c;
        int st = orig_t;
#pragma unroll
        for (int off = 1; off < k_max_warps; off <<= 1) {
            const int oc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
            const int ot = __shfl_up_sync(0xFFFFFFFFu, st, off);
            if (lane >= off) {
                sc += oc;
                st += ot;
            }
        }
        if (lane < nwarps) {
            warp_c[lane] = sc - orig_c;
            warp_t[lane] = st - orig_t;
        }
    }
    __syncthreads();
}

namespace cg = cooperative_groups;

__global__ void __launch_bounds__(256)
route_coop_kernel(const int32_t* __restrict__ idx, int tokens, int experts, int tr, RouteWork w) {
    extern __shared__ int smem[];
    int* sh_counts = smem;
    int* offs = sh_counts + experts;
    int* tile0 = offs + experts;
    __shared__ int warp_c[8];
    __shared__ int warp_t[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int g_n = static_cast<int>(gridDim.x);
    if (tid < experts) sh_counts[tid] = 0;
    __syncthreads();

    const int total_pairs4 = (tokens * k_topk) >> 2;
    const int p4_beg = (b * total_pairs4) / g_n;
    const int p4_end = ((b + 1) * total_pairs4) / g_n;
    const auto* idx4 = reinterpret_cast<const int4*>(idx);
    for (int p4 = p4_beg + tid; p4 < p4_end; p4 += 256) {
        const int4 v = __ldg(idx4 + p4);
        if (v.x >= 0 && v.x < experts) atomicAdd(&sh_counts[v.x], 1);
        if (v.y >= 0 && v.y < experts) atomicAdd(&sh_counts[v.y], 1);
        if (v.z >= 0 && v.z < experts) atomicAdd(&sh_counts[v.z], 1);
        if (v.w >= 0 && v.w < experts) atomicAdd(&sh_counts[v.w], 1);
    }
    __syncthreads();
    if (tid < experts) w.pair_dst[b * experts + tid] = sh_counts[tid];

    cg::this_grid().sync();

    if (b == 0) {
        const int warp = tid >> 5;
        int running = 0;
        if (tid < experts) {
            for (int g = 0; g < g_n; ++g) {
                const int c = w.pair_dst[g * experts + tid];
                w.pair_dst[g * experts + tid] = running;
                running += c;
            }
            sh_counts[tid] = running;
            if (w.counts != nullptr) w.counts[tid] = running;
        }
        const int c = tid < experts ? running : 0;
        block_prefix_sum2<8>(tid, experts, c, (c + tr - 1) / tr, offs, tile0, warp_c, warp_t);
        if (tid < experts) {
            const int o = offs[tid] + warp_c[warp];
            const int t0 = tile0[tid] + warp_t[warp];
            if (tid == experts - 1) *w.tiles_n = t0 + (running + tr - 1) / tr;
            for (int i = 0; i * tr < running; ++i) {
                w.tiles[t0 + i] = TileDesc{tid, o + i * tr, min(tr, running - i * tr), 0};
            }
            for (int g = 0; g < g_n; ++g) w.pair_dst[g * experts + tid] += o;
        }
    }

    cg::this_grid().sync();

    if (tid < experts) sh_counts[tid] = w.pair_dst[b * experts + tid];

    cg::this_grid().sync();

    for (int p4 = p4_beg + tid; p4 < p4_end; p4 += 256) {
        const int4 v = __ldg(idx4 + p4);
        const int p0 = p4 << 2;
        const int tok = p0 >> 3;
        const int es[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = es[j];
            if (e < 0 || e >= experts) continue;
            const int pos = atomicAdd(&sh_counts[e], 1);
            w.pair_token[pos] = tok;
            w.pair_dst[pos] = p0 + j;
        }
    }
}

int max_coop_route_ctas() {
    static cuda::DeviceCache<int> max_ctas;
    return max_ctas.get([]() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        int coop = 0;
        int sms = 0;
        if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess ||
            coop == 0 ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            return 0;
        }
        int bpsm = 0;
        const std::size_t smem = static_cast<std::size_t>(256) * 3u * sizeof(int);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, route_coop_kernel, 256, smem) !=
            cudaSuccess) {
            return 0;
        }
        return bpsm * sms;
    });
}

template <bool kTopK8>
__global__ void __launch_bounds__(1024, 1)
route_smem_kernel(const int32_t* __restrict__ idx, int tokens, int experts, int top_k, int tr,
                  RouteWork w) {
    extern __shared__ int smem[];
    int* sh_counts = smem;
    int* offs = sh_counts + experts;
    int* tile0 = offs + experts;
    int* cursor = tile0 + experts;
    __shared__ int warp_c[32];
    __shared__ int warp_t[32];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < experts) {
        sh_counts[tid] = 0;
        cursor[tid] = 0;
    }
    __syncthreads();

    const int total_pairs = tokens * (kTopK8 ? k_topk : top_k);
    if constexpr (kTopK8) {
        const int total_pairs4 = total_pairs >> 2;
        const auto* idx4 = reinterpret_cast<const int4*>(idx);
        for (int p4 = tid; p4 < total_pairs4; p4 += 1024) {
            const int4 v = __ldg(idx4 + p4);
            if (v.x >= 0 && v.x < experts) atomicAdd(&sh_counts[v.x], 1);
            if (v.y >= 0 && v.y < experts) atomicAdd(&sh_counts[v.y], 1);
            if (v.z >= 0 && v.z < experts) atomicAdd(&sh_counts[v.z], 1);
            if (v.w >= 0 && v.w < experts) atomicAdd(&sh_counts[v.w], 1);
        }
    } else {
        for (int p = tid; p < total_pairs; p += 1024) {
            const int e = __ldg(idx + p);
            if (e >= 0 && e < experts) atomicAdd(&sh_counts[e], 1);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int c_exp = tid < experts ? sh_counts[tid] : 0;
    if (tid < experts && w.counts != nullptr) w.counts[tid] = c_exp;
    block_prefix_sum2<32>(tid, experts, c_exp, (c_exp + tr - 1) / tr, offs, tile0, warp_c,
                          warp_t);

    if (tid < experts) {
        const int o = offs[tid] + warp_c[warp];
        const int t0 = tile0[tid] + warp_t[warp];
        offs[tid] = o;
        const int c = sh_counts[tid];
        if (tid == experts - 1) *w.tiles_n = t0 + (c + tr - 1) / tr;
        for (int i = 0; i * tr < c; ++i) {
            w.tiles[t0 + i] = TileDesc{tid, o + i * tr, min(tr, c - i * tr), 0};
        }
    }
    __syncthreads();

    if constexpr (kTopK8) {
        const int total_pairs4 = total_pairs >> 2;
        const auto* idx4 = reinterpret_cast<const int4*>(idx);
        for (int p4 = tid; p4 < total_pairs4; p4 += 1024) {
            const int4 v = __ldg(idx4 + p4);
            const int p0 = p4 << 2;
            const int tok = p0 >> 3;
            const int es[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = es[j];
                if (e < 0 || e >= experts) continue;
                const int pos = offs[e] + atomicAdd(&cursor[e], 1);
                w.pair_token[pos] = tok;
                w.pair_dst[pos] = p0 + j;
            }
        }
    } else {
        for (int p = tid; p < total_pairs; p += 1024) {
            const int e = __ldg(idx + p);
            if (e < 0 || e >= experts) continue;
            const int pos = offs[e] + atomicAdd(&cursor[e], 1);
            w.pair_token[pos] = p / top_k;
            w.pair_dst[pos] = p;
        }
    }
}

__global__ void __launch_bounds__(256)
route_generic_kernel(const int32_t* __restrict__ idx, int tokens, int experts, int top_k, int tr,
                     RouteWork w) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total_pairs = tokens * top_k;
    for (int e = tid; e < experts; e += 256) w.counts[e] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        const int e = idx[p];
        if (e >= 0 && e < experts) atomicAdd(&w.counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int pair_off = 0;
        int tile_off = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = w.counts[e];
            const int nt = c > 0 ? (c + tr - 1) / tr : 0;
            for (int i = 0; i < nt; ++i) {
                w.tiles[tile_off + i] = TileDesc{e, pair_off + i * tr, min(tr, c - i * tr), 0};
            }
            w.counts[e] = pair_off;
            pair_off += c;
            tile_off += nt;
        }
        *w.tiles_n = tile_off;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        const int e = idx[p];
        if (e < 0 || e >= experts) continue;
        const int pos = atomicAdd(&w.counts[e], 1);
        w.pair_token[pos] = p / top_k;
        w.pair_dst[pos] = p;
    }
}

__global__ void __launch_bounds__(512)
combine_vec_top8_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
                        int row_u4, uint4* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_last = l2::policy<l2::Evict::last>();

    const auto* w4 = reinterpret_cast<const float4*>(wts + static_cast<std::size_t>(t) * k_topk);
    const float4 w0 = __ldg(w4);
    const float4 w1 = __ldg(w4 + 1);
    const float ws[k_topk] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    const std::size_t stride = static_cast<std::size_t>(row_u4);
    const uint4* t_base = down + static_cast<std::size_t>(t) * k_topk * stride;
    uint4* dst_row = out + static_cast<std::size_t>(t) * stride;

    if (ws[0] == 0.0f && ws[1] == 0.0f && ws[2] == 0.0f && ws[3] == 0.0f && ws[4] == 0.0f &&
        ws[5] == 0.0f && ws[6] == 0.0f && ws[7] == 0.0f) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        for (int c = static_cast<int>(threadIdx.x); c < row_u4; c += static_cast<int>(blockDim.x)) {
            l2::st16<l2::Evict::last>(dst_row + c, zero, pol_last);
        }
        return;
    }

    for (int c = static_cast<int>(threadIdx.x); c < row_u4; c += static_cast<int>(blockDim.x)) {
        const uint4* base = t_base + c;
        uint4 d_cur = l2::ld_stream_256b<l2::Evict::first>(base, pol_first);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool any = false;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            uint4 d_next{};
            if (k + 1 < k_topk) {
                d_next = l2::ld_stream_256b<l2::Evict::first>(base + (k + 1) * stride, pol_first);
            }
            const float wk = ws[k];
            if (wk != 0.0f) {
                // Explicit __fmul_rn/__fadd_rn preserves exact 0-ULP parity with reference FP32 reduction.
                const float p[8] = {
                    __fmul_rn(bf16_lo_to_f32(d_cur.x), wk), __fmul_rn(bf16_hi_to_f32(d_cur.x), wk),
                    __fmul_rn(bf16_lo_to_f32(d_cur.y), wk), __fmul_rn(bf16_hi_to_f32(d_cur.y), wk),
                    __fmul_rn(bf16_lo_to_f32(d_cur.z), wk), __fmul_rn(bf16_hi_to_f32(d_cur.z), wk),
                    __fmul_rn(bf16_lo_to_f32(d_cur.w), wk), __fmul_rn(bf16_hi_to_f32(d_cur.w), wk),
                };
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = !any ? p[i] : __fadd_rn(acc[i], p[i]);
                any = true;
            }
            d_cur = d_next;
        }
        const uint4 packed = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                                        pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
        l2::st16<l2::Evict::last>(dst_row + c, packed, pol_last);
    }
}

__global__ void __launch_bounds__(256)
combine_vec_generic_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
                           int row_u4, int top_k, uint4* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_last = l2::policy<l2::Evict::last>();
    const float* tw = wts + static_cast<std::size_t>(t) * top_k;
    const std::size_t stride = static_cast<std::size_t>(row_u4);
    const uint4* t_base = down + static_cast<std::size_t>(t) * top_k * stride;
    uint4* dst_row = out + static_cast<std::size_t>(t) * stride;

    for (int c = static_cast<int>(threadIdx.x); c < row_u4; c += 256) {
        const uint4* base = t_base + c;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool any = false;
        for (int k = 0; k < top_k; ++k) {
            const float wk = __ldg(tw + k);
            if (wk == 0.0f) continue;
            const uint4 d = l2::ld_stream_256b<l2::Evict::first>(base + k * stride, pol_first);
            const float p[8] = {
                __fmul_rn(bf16_lo_to_f32(d.x), wk), __fmul_rn(bf16_hi_to_f32(d.x), wk),
                __fmul_rn(bf16_lo_to_f32(d.y), wk), __fmul_rn(bf16_hi_to_f32(d.y), wk),
                __fmul_rn(bf16_lo_to_f32(d.z), wk), __fmul_rn(bf16_hi_to_f32(d.z), wk),
                __fmul_rn(bf16_lo_to_f32(d.w), wk), __fmul_rn(bf16_hi_to_f32(d.w), wk),
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = !any ? p[i] : __fadd_rn(acc[i], p[i]);
            any = true;
        }
        const uint4 packed = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                                        pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
        l2::st16<l2::Evict::last>(dst_row + c, packed, pol_last);
    }
}

template <bool UseSoftmax>
__global__ void __launch_bounds__(256)
topk_generic_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int tokens,
                    int experts, int top_k, int32_t* __restrict__ idx, float* __restrict__ wts,
                    int32_t* __restrict__ counts, const int32_t* __restrict__ active_rows_dev) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) return;
    const int live_rows =
        active_rows_dev != nullptr ? load_gpu_relaxed_i32(active_rows_dev) : tokens;
    if (t >= live_rows) {
        const int tid = static_cast<int>(threadIdx.x);
        const std::size_t base = static_cast<std::size_t>(t) * top_k;
        for (int k = tid; k < top_k; k += 256) {
            idx[base + k] = -1;
            wts[base + k] = 0.0f;
        }
        return;
    }
    common::block_topk_256<UseSoftmax, true>(
        logits + static_cast<std::size_t>(t) * experts, UseSoftmax ? nullptr : bias, experts, top_k,
        idx + static_cast<std::size_t>(t) * top_k, wts + static_cast<std::size_t>(t) * top_k,
        counts);
}

__global__ void __launch_bounds__(256)
combine_generic_kernel(const uint16_t* __restrict__ down, const float* __restrict__ wts, int hidden,
                       int top_k, uint16_t* __restrict__ out) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* tw = wts + static_cast<std::size_t>(t) * top_k;
    const uint16_t* base = down + static_cast<std::size_t>(t) * top_k * hidden;
    uint16_t* dst = out + static_cast<std::size_t>(t) * hidden;
    for (int c = tid; c < hidden; c += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float wk = tw[k];
            if (wk == 0.0f) continue;
            acc = __fadd_rn(
                acc, __fmul_rn(bf16_lo_to_f32(base[static_cast<std::size_t>(k) * hidden + c]), wk));
        }
        dst[c] = static_cast<uint16_t>(pack_bf16x2(acc, 0.0f) & 0xFFFFu);
    }
}

}  // namespace

void topk(const float* logits_f32, const float* bias_f32, int tokens, int32_t* idx, float* wts,
          int32_t* counts, Stream stream, const Shape& shape, bool use_softmax,
          const int32_t* active_rows_dev) {
    SEPPIA_CHECK(tokens >= 0, "moe::topk: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(shape.experts > 0 && shape.experts <= common::k_max_generic_topk_experts &&
                     shape.top_k > 0 && shape.top_k <= common::k_max_generic_topk &&
                     shape.top_k <= shape.experts,
                 "moe::topk: invalid shape");
    SEPPIA_CHECK(logits_f32 != nullptr && idx != nullptr && wts != nullptr,
                 "moe::topk: null pointer");
    SEPPIA_CHECK(!use_softmax || bias_f32 == nullptr,
                 "moe::topk: softmax routing does not support bias");
    if (counts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(
            counts, 0, static_cast<std::size_t>(shape.experts) * sizeof(int32_t), stream));
    }
    if (!use_softmax && shape.experts == k_experts && shape.top_k == k_topk && bias_f32 != nullptr) {
        topk_kernel<<<static_cast<unsigned>((tokens + 7) / 8), 256, 0, stream>>>(
            logits_f32, bias_f32, tokens, idx, wts, counts, active_rows_dev);
    } else if (use_softmax) {
        topk_generic_kernel<true><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            logits_f32, nullptr, tokens, shape.experts, shape.top_k, idx, wts, counts,
            active_rows_dev);
    } else {
        topk_generic_kernel<false><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            logits_f32, bias_f32, tokens, shape.experts, shape.top_k, idx, wts, counts,
            active_rows_dev);
    }
    CUDA_CHECK(cudaGetLastError());
}

void route(const int32_t* idx, int tokens, const RouteWork& work, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "moe::route: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(idx != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     work.pair_token != nullptr && work.pair_dst != nullptr,
                 "moe::route: null pointer");
    const Shape& s = work.shape;
    SEPPIA_CHECK(s.experts > 0 && s.top_k > 0, "moe::route: invalid shape");
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, "moe::route: tile_rows must be 32 or 128");
    const int need_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    SEPPIA_CHECK(work.max_tiles == 0 || work.max_tiles >= need_tiles,
                 "moe::route: work.tiles capacity too small");
    if (s.experts <= k_max_smem_experts) {
        const bool aligned_u4 = (reinterpret_cast<std::uintptr_t>(idx) & 15u) == 0u;
        const int total_pairs = tokens * s.top_k;
        if (s.top_k == k_topk && aligned_u4 && s.experts <= 256 && total_pairs >= 16 * s.experts) {
            const int max_c = max_coop_route_ctas();
            int g_n = 0;
            if (total_pairs >= 32 * s.experts && max_c >= 32) g_n = 32;
            else if (max_c >= 16) g_n = 16;
            if (g_n > 0) {
                const std::size_t smem_bytes = static_cast<std::size_t>(s.experts) * 3u * sizeof(int);
                RouteWork rw = work;
                int exp_n = s.experts;
                int tr_n = tr;
                int tok_n = tokens;
                const int32_t* idx_p = idx;
                void* kargs[] = {&idx_p, &tok_n, &exp_n, &tr_n, &rw};
                CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(route_coop_kernel),
                                                       dim3(static_cast<unsigned>(g_n)), dim3(256),
                                                       kargs, smem_bytes, stream));
                return;
            }
        }
        const std::size_t smem_bytes = static_cast<std::size_t>(s.experts) * 4u * sizeof(int);
        if (s.top_k == k_topk && aligned_u4) {
            route_smem_kernel<true><<<1, 1024, smem_bytes, stream>>>(idx, tokens, s.experts,
                                                                     s.top_k, tr, work);
        } else {
            route_smem_kernel<false><<<1, 1024, smem_bytes, stream>>>(idx, tokens, s.experts,
                                                                      s.top_k, tr, work);
        }
    } else {
        SEPPIA_CHECK(work.counts != nullptr, "moe::route: generic route requires counts");
        route_generic_kernel<<<1, 256, 0, stream>>>(idx, tokens, s.experts, s.top_k, tr, work);
    }
    CUDA_CHECK(cudaGetLastError());
}

void combine(const uint16_t* down_bf16, const float* wts, int tokens, uint16_t* out_bf16,
             Stream stream, const Shape& shape) {
    SEPPIA_CHECK(tokens >= 0, "moe::combine: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(shape.hidden > 0 && shape.top_k > 0, "moe::combine: invalid shape");
    SEPPIA_CHECK(down_bf16 != nullptr && wts != nullptr && out_bf16 != nullptr,
                 "moe::combine: null pointer");
    const bool vec_ok = ((shape.hidden & 7) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(down_bf16) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec_ok) {
        const int row_u4 = shape.hidden >> 3;
        if (shape.top_k == k_topk && ((reinterpret_cast<std::uintptr_t>(wts) & 15u) == 0u)) {
            const unsigned blk =
                (row_u4 <= 512 && (row_u4 & 31) == 0) ? static_cast<unsigned>(row_u4) : 256u;
            combine_vec_top8_kernel<<<static_cast<unsigned>(tokens), blk, 0, stream>>>(
                reinterpret_cast<const uint4*>(down_bf16), wts, row_u4,
                reinterpret_cast<uint4*>(out_bf16));
        } else {
            combine_vec_generic_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(down_bf16), wts, row_u4, shape.top_k,
                reinterpret_cast<uint4*>(out_bf16));
        }
    } else {
        combine_generic_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            down_bf16, wts, shape.hidden, shape.top_k, out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
