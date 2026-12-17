#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * k_down_par * 32)
moe_down_fused_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    const std::size_t rb = expert_row_bytes(k_fmt, k_k, ws);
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

    pdl_wait();
    const int u_count = nuniq;
    const int p = warp / D::k_down_groups;
    const int c = 4 * (warp % D::k_down_groups) + t;

#pragma unroll 1
    for (int base = 0; base < u_count; base += k_down_par) {
        const int u = base + p;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (u < u_count) {
            const int e = uexp[u];
            const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
            const std::size_t row1 = row0 + 8;
            uint32_t a0[16];
            uint32_t a1[16];
            decode_row_chunk32<k_fmt>(w + row0 * rb, ws, wfactor, e, row0, k_k, c, a0);
            decode_row_chunk32<k_fmt>(w + row1 * rb, ws, wfactor, e, row1, k_k, c, a1);

            uint32_t xv[16];
            load_act_chunk_or_zero<true, kI>(act, umask[u], g, m, c, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
                mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
            }
        }
        reduce_down_par_tile<D::k_down_groups, D::k_down_warps>(warp, lane, g, t, base, u_count,
                                                                 d, part, ybuf);
    }
    pdl_trigger();
    combine_ybuf_to_sbuf(m, wts, slot_u, ybuf, sbuf);
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool k_loop,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 1)
moe_down_split_generic_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const void* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist, uint16_t* __restrict__ down_y,
                              uint32_t* __restrict__ arrived,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    const std::size_t rb = expert_row_bytes(k_fmt, k_k, ws);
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

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int slot, int e, uint64_t mask) {
        const std::size_t row0 = static_cast<std::size_t>(e) * k_r + tile * k_tile + g;
        const std::size_t row1 = row0 + 8;
        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * rb, ws, wfactor, e, row0, k_k, c, a0);
        decode_row_chunk32<k_fmt>(w + row1 * rb, ws, wfactor, e, row1, k_k, c, a1);

        uint32_t xv[16];
        load_act_chunk_or_zero<true, kI>(act, mask, g, m, c, xv);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_down_split_tile<D::k_split_warps>(warp, lane, g, t, tile, slot, m, d, part, down_y);
    });

    finish_down_split<Tree, kH, kExperts>(tile, m, warp, lane, lo, hi, wts, conv_w, conv_state,
                                          out, conv_hist, down_y, arrived, first, sbuf, last,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
void launch_down_fast(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                      const weights::Expert& expert, const float* conv_w, float* conv_state,
                      float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                      const gpu::Facts& facts, bool evict_first, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = nullptr;
    if constexpr (k_fmt == 0) wf = expert.w2_factor;

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool small_sm_grid = facts.sms > 0 && facts.sms < 100;
                dispatch_bool(small_sm_grid, [&](auto pipe_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_stream4_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value,
                                                   std::decay_t<decltype(pipe_c)>::value>,
                        dim3(kH / 4), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, wf,
                        conv_w, conv_state, out, conv_hist));
                });
            } else if constexpr (kI == 1152) {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
            const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
            CUDA_CHECK(pdl_launch(
                moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                         std::decay_t<decltype(streamk_c)>::value,
                                         std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc,
                wf, m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
        };

        if (facts.sms > 0) {
            const bool want_streamk = (facts.sms >= 100) || (m >= 5);
            if (want_streamk) {
                const int grid_n = std::max(D::k_down_tiles + 1, 2 * facts.sms);
                const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                const std::size_t need_scratch_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) *
                    static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                    static_cast<std::size_t>(k_tile) * sizeof(float);
                const std::size_t need_counter_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                if (ws.scratch != nullptr && ws.counters != nullptr &&
                    ws.scratch_bytes >= need_scratch_bytes &&
                    ws.counter_bytes >= need_counter_bytes) {
                    launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                              ws.counters, max_sharers);
                    return;
                }
            }
            if constexpr (k_fmt == 0) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0, std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            } else {
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
            }
            return;
        }
        CUDA_CHECK(pdl_launch(
            moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt, std::decay_t<decltype(evict_c)>::value, Tree>,
            dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
            wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
    });
}

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool Tree>
void launch_down_generic(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out, float* conv_hist, const uint8_t* tree_mask, const Workspace& ws,
                         bool use_split, bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if constexpr ((kI / 128) * 32 < k_tile * k_max_m) {
        (void)ws;
        (void)use_split;
        CUDA_CHECK(pdl_launch(
            moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>, dim3(D::k_down_tiles),
            dim3(D::k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w, expert.w2_scale,
            expert.w2_factor, m, conv_w, conv_state, out, conv_hist, tree_mask));
        return;
    } else {
        if (!use_split) {
            CUDA_CHECK(pdl_launch(
                moe_down_fused_generic_kernel<kH, kI, kExperts, k_fmt, Tree>, dim3(D::k_down_tiles),
                dim3(D::k_down_warps * 32), 0, stream, enable_pdl, act, idx, wts, w,
                expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out, conv_hist,
                tree_mask));
            return;
        }
        const int gy = m == 1 ? k_topk : std::max(k_topk, m * k_topk / k_split_slot_div);
        dispatch_bool(gy < m * k_topk, [&](auto loop_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_split_generic_kernel<kH, kI, kExperts, k_fmt,
                                              std::decay_t<decltype(loop_c)>::value, Tree>,
                dim3(D::k_down_tiles, gy), dim3(D::k_split_warps * 32), 0, stream, false, act, idx,
                wts, w, expert.w2_scale, expert.w2_factor, m, conv_w, conv_state, out, conv_hist,
                static_cast<uint16_t*>(ws.scratch), ws.counters, tree_mask));
        });
    }
}


__device__ __forceinline__ void mma_m16n8k32_s8_zero(int32_t (&d)[4], const uint32_t (&a)[4],
                                                     const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0),
          "r"(0));
}

template <int kCols>
__global__ void __launch_bounds__(64, 8)
quantize_q8_mma_kernel(const uint16_t* __restrict__ src, int rows, uint2* __restrict__ out_qs,
                       float2* __restrict__ out_ds) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const int grp_base = (tid & 31) & ~3;
    const uint32_t gmask = 0xFu << grp_base;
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
        const uint32_t q0 = f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d);
        const uint32_t q1 = f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d);
        const uint32_t p0 = __shfl_sync(gmask, q0, grp_base + (t >> 1));
        const uint32_t p1 = __shfl_sync(gmask, q1, grp_base + (t >> 1));
        const uint32_t b0 = (t & 1) ? p1 : p0;
        const uint32_t p2 = __shfl_sync(gmask, q0, grp_base + 2 + (t >> 1));
        const uint32_t p3 = __shfl_sync(gmask, q1, grp_base + 2 + (t >> 1));
        const uint32_t b1 = (t & 1) ? p3 : p2;
        const std::size_t blk_idx = static_cast<std::size_t>(r) * k_blocks + b;
        out_qs[blk_idx * 4 + t] = make_uint2(b0, b1);
        int sq = __dp4a(static_cast<int32_t>(q0), 0x01010101,
                        __dp4a(static_cast<int32_t>(q1), 0x01010101, 0));
        sq += __shfl_xor_sync(gmask, sq, 2);
        sq += __shfl_xor_sync(gmask, sq, 1);
        if (t == 0) out_ds[blk_idx] = make_float2(d, -d * static_cast<float>(sq));
    }
    pdl_trigger();
}

__device__ __forceinline__ void decode_q4k_subblock(const uint4& h, int sidx, float2 dm,
                                                    float& d_out, float& mn_out) {
    uint32_t sc = 0u;
    uint32_t mn = 0u;
    if (sidx < 4) {
        const int sh = 8 * sidx;
        sc = (h.y >> sh) & 63u;
        mn = (h.z >> sh) & 63u;
    } else {
        const int sh = 8 * (sidx - 4);
        sc = ((h.w >> sh) & 0x0Fu) | (((h.y >> (sh + 6)) & 3u) << 4);
        mn = ((h.w >> (sh + 4)) & 0x0Fu) | (((h.z >> (sh + 6)) & 3u) << 4);
    }
    d_out = dm.x * static_cast<float>(sc);
    mn_out = dm.y * static_cast<float>(mn);
}

template <int kH, int kI, int kExperts, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128)
moe_down_q4k_mma_s8_kernel(const uint2* __restrict__ q_qs, const float2* __restrict__ q_ds,
                           const int32_t* __restrict__ idx, const float* __restrict__ wts,
                           const uint8_t* __restrict__ w, int m, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ out,
                           float* __restrict__ conv_hist,
                           const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_warps = 4;
    constexpr int k_rows = 16;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(weights::ExpertFormat::q4_k, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[k_warps][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];
    __shared__ uint4 s_w[k_warps][288];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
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
    const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

    float out_r0[2] = {0.0f, 0.0f};
    float out_r1[2] = {0.0f, 0.0f};

    auto load_u = [&](int u, uint4 (&buf)[9]) {
        const auto* base = reinterpret_cast<const uint4*>(
            w + (static_cast<std::size_t>(uexp[u]) * kH + tile_row) * k_rb);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            buf[i] = l2::ld_stream_256b<E>(base + i * 32 + lane, pol);
        }
    };

    uint4 nxt[9];
    if (warp < u_count) load_u(warp, nxt);

#pragma unroll 1
    for (int u = warp; u < u_count; u += k_warps) {
#pragma unroll
        for (int i = 0; i < 9; ++i) s_w[warp][i * 32 + lane] = nxt[i];
        __syncwarp();
        if (u + k_warps < u_count) load_u(u + k_warps, nxt);

        const uint64_t mask = umask[u];
        const int col0 = 2 * t;
        const int col1 = 2 * t + 1;
        const uint32_t m_g = static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu);
        const int sl_g = (g < m && m_g != 0u) ? (g * k_topk + (__ffs(m_g) - 1)) : -1;
        const uint32_t m_c0 = static_cast<uint32_t>((mask >> (8 * col0)) & 0xFFu);
        const int sl_c0 = (col0 < m && m_c0 != 0u) ? (col0 * k_topk + (__ffs(m_c0) - 1)) : -1;
        const uint32_t m_c1 = static_cast<uint32_t>((mask >> (8 * col1)) & 0xFFu);
        const int sl_c1 = (col1 < m && m_c1 != 0u) ? (col1 * k_topk + (__ffs(m_c1) - 1)) : -1;

        const uint4* r0_u4 = &s_w[warp][g * 18];
        const uint4* r1_u4 = &s_w[warp][(g + 8) * 18];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const uint4* b0 = r0_u4 + sb * 9;
            const uint4* b1 = r1_u4 + sb * 9;
            const uint4 h0 = b0[0];
            const uint4 h1 = b1[0];
            const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
            const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
            const uint32_t* q0_u32 = reinterpret_cast<const uint32_t*>(b0 + 1);
            const uint32_t* q1_u32 = reinterpret_cast<const uint32_t*>(b1 + 1);

#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint32_t w0_lo = q0_u32[grp * 8 + t];
                const uint32_t w0_hi = q0_u32[grp * 8 + 4 + t];
                const uint32_t w1_lo = q1_u32[grp * 8 + t];
                const uint32_t w1_hi = q1_u32[grp * 8 + 4 + t];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int sh = half * 4;
                    const int sb_idx = sb * 8 + 2 * grp + half;
                    const uint32_t a[4] = {
                        (w0_lo >> sh) & 0x0F0F0F0Fu, (w1_lo >> sh) & 0x0F0F0F0Fu,
                        (w0_hi >> sh) & 0x0F0F0F0Fu, (w1_hi >> sh) & 0x0F0F0F0Fu,
                    };
                    const uint2 bv =
                        sl_g >= 0
                            ? __ldg(q_qs + (static_cast<std::size_t>(sl_g) * k_blocks + sb_idx) * 4 + t)
                            : make_uint2(0u, 0u);
                    const uint32_t b[2] = {bv.x, bv.y};
                    int32_t d[4];
                    mma_m16n8k32_s8_zero(d, a, b);
                    float d0, mn0, d1, mn1;
                    decode_q4k_subblock(h0, 2 * grp + half, dm0, d0, mn0);
                    decode_q4k_subblock(h1, 2 * grp + half, dm1, d1, mn1);
                    if (sl_c0 >= 0) {
                        const float2 ds =
                            __ldg(q_ds + static_cast<std::size_t>(sl_c0) * k_blocks + sb_idx);
                        acc[0] = fmaf(d0 * ds.x, static_cast<float>(d[0]), fmaf(mn0, ds.y, acc[0]));
                        acc[2] = fmaf(d1 * ds.x, static_cast<float>(d[2]), fmaf(mn1, ds.y, acc[2]));
                    }
                    if (sl_c1 >= 0) {
                        const float2 ds =
                            __ldg(q_ds + static_cast<std::size_t>(sl_c1) * k_blocks + sb_idx);
                        acc[1] = fmaf(d0 * ds.x, static_cast<float>(d[1]), fmaf(mn0, ds.y, acc[1]));
                        acc[3] = fmaf(d1 * ds.x, static_cast<float>(d[3]), fmaf(mn1, ds.y, acc[3]));
                    }
                }
            }
        }
        if (sl_c0 >= 0) {
            const float w0 = swts[sl_c0];
            out_r0[0] = __fadd_rn(out_r0[0], __fmul_rn(w0, round_bf16(acc[0])));
            out_r1[0] = __fadd_rn(out_r1[0], __fmul_rn(w0, round_bf16(acc[2])));
        }
        if (sl_c1 >= 0) {
            const float w1 = swts[sl_c1];
            out_r0[1] = __fadd_rn(out_r0[1], __fmul_rn(w1, round_bf16(acc[1])));
            out_r1[1] = __fadd_rn(out_r1[1], __fmul_rn(w1, round_bf16(acc[3])));
        }
    }

    wred[warp][2 * t][g] = out_r0[0];
    wred[warp][2 * t + 1][g] = out_r0[1];
    wred[warp][2 * t][g + 8] = out_r1[0];
    wred[warp][2 * t + 1][g + 8] = out_r1[1];
    __syncthreads();
    pdl_trigger();

    if (tid < m * k_rows) {
        const int r = tid & 15;
        const int mi = tid >> 4;
        float s = 0.0f;
#pragma unroll
        for (int wp = 0; wp < k_warps; ++wp) s = __fadd_rn(s, wred[wp][mi][r]);
        const float rounded = round_bf16(s);
        if constexpr (!Tree) {
            if (conv_w == nullptr) {
                out[static_cast<std::size_t>(mi) * kH + tile_row + r] = rounded;
            } else {
                sbuf[mi][r] = rounded;
            }
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if constexpr (!Tree) {
        if (conv_w == nullptr) return;
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, weights::ExpertFormat kF, l2::Evict kE>
void launch_down_q4_fast(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                         const weights::Expert& expert, const float* conv_w, float* conv_state,
                         float* out_f32, float* conv_hist_f32, const uint8_t* active_tree_mask,
                         const Workspace& ws, const gpu::Facts& facts, bool use_tree,
                         bool enable_pdl, Stream stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    (void)facts;
    if (m == 1) {
        if constexpr (kF == weights::ExpertFormat::q4_k) {
            CUDA_CHECK(pdl_launch(moe_down_q4k_m1_direct_kernel<kH, kI, kE>, dim3(kH / 4),
                                  dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        } else {
            CUDA_CHECK(pdl_launch(moe_down_q8_m1_fast_kernel<kH, kI, kF, kE>, dim3(kH / 8),
                                  dim3(256), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        }
        return;
    }
    if constexpr (kF == weights::ExpertFormat::q4_k) {
        if (facts.cc() >= 89) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q4k_multi_direct_kernel<kH, kI, kExperts,
                                                     std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 4), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
            return;
        }
        if (m >= 4 && ws.scratch != nullptr &&
            ws.scratch_bytes >=
                math::align_up(static_cast<std::size_t>(m * k_topk) * (kI / 32) * 4 * sizeof(uint2), 256) +
                    static_cast<std::size_t>(m * k_topk) * (kI / 32) * sizeof(float2)) {
            const int nslots = m * k_topk;
            const std::size_t qs_bytes = math::align_up(
                static_cast<std::size_t>(nslots) * (kI / 32) * 4 * sizeof(uint2), 256);
            auto* q_qs = static_cast<uint2*>(ws.scratch);
            auto* q_ds = reinterpret_cast<float2*>(static_cast<uint8_t*>(ws.scratch) + qs_bytes);
            CUDA_CHECK(pdl_launch(quantize_q8_mma_kernel<kI>, dim3(nslots), dim3(64), 0, stream,
                                  enable_pdl, act_bf16, nslots, q_qs, q_ds));
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q4k_mma_s8_kernel<kH, kI, kExperts,
                                               std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 16), dim3(128), 0, stream, enable_pdl, q_qs, q_ds, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
            return;
        }
    }
    const int nslots = m * k_topk;
    const std::size_t q8_bytes =
        static_cast<std::size_t>(nslots) * (kI / 32) * sizeof(Q8Block);
    if (ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes) {
        auto* q_act = static_cast<Q8Block*>(ws.scratch);
        CUDA_CHECK(pdl_launch(
            quantize_q8_1_global_kernel<kI, kF == weights::ExpertFormat::q4_k>, dim3(nslots),
            dim3(64), 0, stream, enable_pdl, act_bf16, nslots, q_act));
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_q8_multi_preq_kernel<kH, kI, kExperts, kF,
                                              std::decay_t<decltype(tree_c)>::value, kE>,
                dim3(kH / 4), dim3(256), 0, stream, enable_pdl, q_act, idx, wts, w, m, conv_w,
                conv_state, out_f32, conv_hist_f32, active_tree_mask));
        });
    } else {
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                         std::decay_t<decltype(tree_c)>::value, kE>,
                dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
        });
    }
}

template <int kH, int kI, int kExperts, l2::Evict kE>
bool launch_down_q8_split_fast(const uint16_t* act_bf16, int m, const int32_t* idx,
                               const float* wts, const weights::Expert& expert, const float* conv_w,
                               float* conv_state, float* out_f32, float* conv_hist_f32,
                               const uint8_t* active_tree_mask, const Workspace& ws, bool use_tree,
                               bool enable_pdl, bool act_q8_ready, Stream stream) {
    const auto* w_qs = static_cast<const uint8_t*>(expert.w2);
    const auto* w_ds = static_cast<const uint16_t*>(expert.w2_scale);
    const int nslots = m * k_topk;
    const std::size_t q8_bytes = static_cast<std::size_t>(nslots) * (kI / 32) * sizeof(Q8Block);
    if (m == 1) {
        if (act_q8_ready) {
            SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes,
                         "moe::down: act_q8_ready requires q8 scratch");
            const auto* q_act = static_cast<const Q8Block*>(ws.scratch);
            CUDA_CHECK(pdl_launch(moe_down_q8_split_m1_preq_kernel<kH, kI, 8, kE>, dim3(kH / 8),
                                  dim3(256), 0, stream, enable_pdl, q_act, idx, wts, w_qs, w_ds,
                                  conv_w, conv_state, out_f32, conv_hist_f32));
            return true;
        }
        CUDA_CHECK(pdl_launch(moe_down_q8_split_m1_kernel<kH, kI, kE>, dim3(kH / 4), dim3(256), 0,
                              stream, enable_pdl, act_bf16, idx, wts, w_qs, w_ds, conv_w,
                              conv_state, out_f32, conv_hist_f32));
        return true;
    }
    if (act_q8_ready) {
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes,
                     "moe::down: act_q8_ready requires q8 scratch");
    } else if (ws.scratch == nullptr || ws.scratch_bytes < q8_bytes) {
        return false;
    }
    auto* q_act = static_cast<Q8Block*>(ws.scratch);
    if (!act_q8_ready) {
        CUDA_CHECK(pdl_launch(quantize_q8_1_global_kernel<kI, false>, dim3(nslots), dim3(64), 0,
                              stream, enable_pdl, act_bf16, nslots, q_act));
    }
    dispatch_bool(use_tree, [&](auto tree_c) {
        CUDA_CHECK(pdl_launch(
            moe_down_q8_split_multi_preq_kernel<kH, kI, kExperts, 4,
                                                std::decay_t<decltype(tree_c)>::value, kE>,
            dim3(kH / 4), dim3(128), 0, stream, enable_pdl, q_act, idx, wts, w_qs, w_ds, m, conv_w,
            conv_state, out_f32, conv_hist_f32, active_tree_mask));
    });
    return true;
}

template <int kH, int kI, int kExperts>
void down_impl(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
               bool act_q8_ready) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::down: m must be in 1..8");
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr &&
                     expert.w2 != nullptr && out_f32 != nullptr,
                 "moe::down: null argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::down: conv_hist_f32 requires conv_w");

    const weights::ExpertFormat fmt = expert.w2_format;
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w2_scale != nullptr && expert.w2_factor != nullptr,
                     "moe::down: nvfp4 requires w2_scale and w2_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w2_scale != nullptr, "moe::down: mxfp8 requires w2_scale");
    }
    SEPPIA_CHECK(kI % expert_block_qk(fmt) == 0,
                 "moe::down: inter dim is not divisible by expert w2 block size");
    if (act_q8_ready) {
        SEPPIA_CHECK(m >= 1 && m <= k_max_m && kH == 2048 &&
                         (kI == 512 || kI == 256 || kI == 128) && kExperts == 256 &&
                         fmt == weights::ExpertFormat::q8_0 &&
                         is_q8_0_split_aligned(expert.w2, expert.w2_scale, 4) &&
                         ws.scratch != nullptr &&
                         (reinterpret_cast<std::uintptr_t>(ws.scratch) & 15u) == 0u,
                     "moe::down: act_q8_ready requires aligned split q8_0 fast path and scratch");
    }

    constexpr bool k_narrow = (kI / 128) * 32 < k_tile * k_max_m;
    SEPPIA_CHECK(!k_narrow || (fmt != weights::ExpertFormat::nvfp4 && fmt != weights::ExpertFormat::mxfp8),
                 "moe::down: nvfp4/mxfp8 unsupported when inter < 512");

    bool use_split = false;
    if constexpr (k_narrow) {
        use_split = false;
    } else if (fmt == weights::ExpertFormat::nvfp4) {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k;
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        use_split = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k;
    } else if (kH == 2048 && kI == 512 && kExperts == 256 &&
               (fmt == weights::ExpertFormat::iq4_xs || fmt == weights::ExpertFormat::q4_k)) {
        use_split = false;
    } else if (kH == 2048 && (kI == 512 || kI == 256 || kI == 128) && kExperts == 256 &&
               fmt == weights::ExpertFormat::q8_0 &&
               is_q8_0_split_aligned(expert.w2, expert.w2_scale, 4)) {
        use_split = false;
    } else {
        use_split = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k && ws.scratch != nullptr &&
                    ws.counters != nullptr;
    }
    if (use_split) {
        const Shape s{.hidden = kH, .inter = kI, .experts = kExperts, .top_k = k_topk};
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= decode_scratch_bytes(m, s),
                     "moe::down: split_k requires workspace scratch");
        SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= decode_counter_bytes(m, s),
                     "moe::down: split_k requires workspace counters");
    }

    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first =
        paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree_mask = use_tree ? tree_mask : nullptr;

#ifdef SEPPIA_HAS_SM120A
    if (kI >= 512 && !use_tree && paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a &&
        facts.has_block_scaled_mma &&
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp8)) {
        detail::down_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                          conv_hist_f32, ws, use_split, evict_first, enable_pdl,
                          Shape{kH, kI, kExperts, k_topk, false}, stream);
        return;
    }
#endif
    (void)evict_first;
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (std::decay_t<decltype(fmt_tag)>::value == weights::ExpertFormat::nvfp4) {
            if constexpr ((kI / 128) * 32 >= k_tile * k_max_m) {
                dispatch_bool(use_tree, [&](auto tree_c) {
                    launch_down_fast<kH, kI, kExperts, 0, std::decay_t<decltype(tree_c)>::value>(
                        act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                        active_tree_mask, ws, facts, evict_first, enable_pdl, stream);
                });
            } else {
                SEPPIA_UNREACHABLE();
            }
        } else if constexpr (std::decay_t<decltype(fmt_tag)>::value ==
                             weights::ExpertFormat::mxfp8) {
            if constexpr ((kI / 128) * 32 >= k_tile * k_max_m) {
                dispatch_bool(use_tree, [&](auto tree_c) {
                    launch_down_fast<kH, kI, kExperts, 1, std::decay_t<decltype(tree_c)>::value>(
                        act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                        active_tree_mask, ws, facts, evict_first, enable_pdl, stream);
                });
            } else {
                SEPPIA_UNREACHABLE();
            }
        } else if constexpr (kH == 2048 && kI == 512 && kExperts == 256 &&
                             (std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::iq4_xs ||
                              std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::q4_k)) {
            dispatch_evict(evict_first, [&](auto evict_c) {
                launch_down_q4_fast<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(evict_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, facts, use_tree, enable_pdl, stream);
            });
        } else if constexpr (kH == 2048 && (kI == 512 || kI == 256 || kI == 128) &&
                             kExperts == 256 &&
                             std::decay_t<decltype(fmt_tag)>::value ==
                                 weights::ExpertFormat::q8_0) {
            if (is_q8_0_split_aligned(expert.w2, expert.w2_scale, 4)) {
                bool handled = false;
                dispatch_evict(evict_first, [&](auto evict_c) {
                    handled = launch_down_q8_split_fast<kH, kI, kExperts,
                                                        std::decay_t<decltype(evict_c)>::value>(
                        act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                        active_tree_mask, ws, use_tree, enable_pdl, act_q8_ready, stream);
                });
                if (handled) return;
            }
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_generic<kH, kI, kExperts, weights::ExpertFormat::q8_0,
                                    std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, use_split, enable_pdl, stream);
            });
        } else if constexpr (kI % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            dispatch_bool(use_tree, [&](auto tree_c) {
                launch_down_generic<kH, kI, kExperts, std::decay_t<decltype(fmt_tag)>::value,
                                    std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    active_tree_mask, ws, use_split, enable_pdl, stream);
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

}  // namespace

void down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
          const weights::Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
          float* conv_hist_f32, const Workspace& ws, const gpu::Facts& facts,
          const gpu::Paths& paths, Stream stream, const Shape& shape, bool act_q8_ready) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            down_impl<2304, 1152, 128>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                       conv_hist_f32, nullptr, ws, facts, paths, stream,
                                       act_q8_ready);
            return;
        case TileSpec::h2048_i512_e256:
            down_impl<2048, 512, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, nullptr, ws, facts, paths, stream,
                                      act_q8_ready);
            return;
        case TileSpec::h2048_i256_e256:
            down_impl<2048, 256, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, nullptr, ws, facts, paths, stream,
                                      act_q8_ready);
            return;
        case TileSpec::h2048_i128_e256:
            down_impl<2048, 128, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, nullptr, ws, facts, paths, stream,
                                      act_q8_ready);
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::down: unsupported MoE shape");
            return;
    }
}

void down_tree(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const weights::Expert& expert, const float* conv_w, float* conv_state,
               float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
               const Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
               Stream stream, const Shape& shape) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            down_impl<2304, 1152, 128>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                       conv_hist_f32, tree_mask, ws, facts, paths, stream, false);
            return;
        case TileSpec::h2048_i512_e256:
            down_impl<2048, 512, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, tree_mask, ws, facts, paths, stream, false);
            return;
        case TileSpec::h2048_i256_e256:
            down_impl<2048, 256, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, tree_mask, ws, facts, paths, stream, false);
            return;
        case TileSpec::h2048_i128_e256:
            down_impl<2048, 128, 256>(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                      conv_hist_f32, tree_mask, ws, facts, paths, stream, false);
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::down_tree: unsupported MoE shape");
            return;
    }
}

}  // namespace seppia::kernels::moe
