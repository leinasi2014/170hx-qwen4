#pragma once

#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "kernels/attn/gqa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail::i8tc {

inline constexpr int k_i8_nw = 8;
inline constexpr int k_i8_nt = k_i8_nw * 32;
inline constexpr int k_i8_kv_tile = 32;
inline constexpr int k_i8_subs = k_i8_kv_tile / 16;
inline constexpr int k_i8_groups = k_gqa_d / 32;
inline constexpr int k_i8_dch = k_gqa_d / 8;
inline constexpr int k_i8_max_bm_blocks = 32768;
inline constexpr int k_i8_max_unique = 4096;
inline constexpr float k_i8_skip_log2_thresh = -24.0f;

struct GqaSparseU8I8Smem {
    static constexpr int k_k_bytes = k_i8_kv_tile * k_gqa_d;
    static constexpr int k_v_bytes = k_i8_kv_tile * k_gqa_d * 2;
    static constexpr int k_k_off = 0;
    static constexpr int k_v_off = k_k_off + k_k_bytes;
    static constexpr int k_ksc_off = k_v_off + k_v_bytes;
    static constexpr int k_ksc_bytes = k_i8_kv_tile * k_i8_groups * 2;
    static constexpr int k_vsc_off = k_ksc_off + k_ksc_bytes;
    static constexpr int k_vsc_bytes = k_i8_kv_tile * k_i8_groups * 2;
    static constexpr int k_qsc_off = k_vsc_off + k_vsc_bytes;
    static constexpr int k_qsc_bytes = k_i8_nw * 8 * k_i8_groups * 2;
    static constexpr int k_ptok_off = k_qsc_off + k_qsc_bytes;
    static constexpr int k_qmask_off = k_ptok_off + k_i8_kv_tile * 4;
    static constexpr int k_meta_off = k_qmask_off + k_i8_kv_tile;
    static constexpr int k_meta_bytes = 32;
    static constexpr int k_sc_off = k_meta_off + k_meta_bytes;
    static constexpr int k_sc_bytes = k_i8_nt * 4 * 4;
    static constexpr int k_qb_tail_off = k_sc_off + k_sc_bytes;
    static constexpr int k_qb_tail_bytes = k_i8_nt * 8;
    static constexpr int k_active_bytes = k_qb_tail_off + k_qb_tail_bytes;
    static constexpr int k_bkt_off = k_i8_max_bm_blocks;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_init_bytes = k_bkt_off + k_bkt_bytes;
    static constexpr int k_buf_bytes =
        (k_active_bytes > k_init_bytes) ? k_active_bytes : k_init_bytes;
    static constexpr int k_ulist_off = k_buf_bytes;
    static constexpr int k_ulist_bytes = k_i8_max_unique * 4;
    static constexpr int k_bytes = k_ulist_off + k_ulist_bytes;
};

// Keeps 2 CTAs/SM resident within 100 KB SMEM carveout (3 CTAs/SM on sm_80 164 KB SMEM).
static_assert(k_i8_max_bm_blocks <= GqaSparseU8I8Smem::k_buf_bytes);
static_assert(GqaSparseU8I8Smem::k_bytes <= 50176);
static_assert(GqaSparseU8I8Smem::k_k_bytes + GqaSparseU8I8Smem::k_v_bytes >=
              k_i8_nw * 8 * k_gqa_d);
static_assert(GqaSparseU8I8Smem::k_k_bytes + GqaSparseU8I8Smem::k_v_bytes >=
              k_i8_nw * 2 * k_gqa_d * sizeof(float));

// 16B-chunk XOR swizzle spreads 8 consecutive 256B rows across all 32 banks for ldmatrix_x4.
__device__ __forceinline__ int swz_u8_256(int row, int chunk) {
    return row * 256 + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ void mma_m16n8k32_s8_zero_i8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4(float a, float b, float c, float d,
                                                       float inv_s) {
    const int q0 = min(127, max(-127, __float2int_rn(a * inv_s)));
    const int q1 = min(127, max(-127, __float2int_rn(b * inv_s)));
    const int q2 = min(127, max(-127, __float2int_rn(c * inv_s)));
    const int q3 = min(127, max(-127, __float2int_rn(d * inv_s)));
    return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t pack_f16x2_bits(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Zero-I2F signed int8x2 -> scaled f16x2 via IEEE f16 1024.0f (0x6400) bias trick (0 XU pipe).
__device__ __forceinline__ uint32_t i8x2_to_f16x2_scaled(uint32_t wu, uint32_t sel,
                                                         uint32_t sc_h2_bits) {
    const uint32_t biased = __byte_perm(wu, 0x0064u, sel);
    uint32_t x_bits;
    uint32_t r_bits;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(x_bits) : "r"(biased), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r_bits) : "r"(x_bits), "r"(sc_h2_bits));
    return r_bits;
}

__device__ __forceinline__ void store_swizzled_i8x16_as_f16(uint16_t* dst, int row, int c,
                                                            const uint4& raw, uint16_t scale_bits) {
    const uint32_t sc_h2 =
        static_cast<uint32_t>(scale_bits) | (static_cast<uint32_t>(scale_bits) << 16);
    {
        const uint32_t wx = raw.x ^ 0x80808080u;
        const uint32_t wy = raw.y ^ 0x80808080u;
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_i8_dch>(row, 2 * c)) =
            make_uint4(i8x2_to_f16x2_scaled(wx, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wx, 0x4342u, sc_h2),
                       i8x2_to_f16x2_scaled(wy, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wy, 0x4342u, sc_h2));
    }
    {
        const uint32_t wz = raw.z ^ 0x80808080u;
        const uint32_t ww = raw.w ^ 0x80808080u;
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_i8_dch>(row, 2 * c + 1)) =
            make_uint4(i8x2_to_f16x2_scaled(wz, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wz, 0x4342u, sc_h2),
                       i8x2_to_f16x2_scaled(ww, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(ww, 0x4342u, sc_h2));
    }
}

__device__ __forceinline__ int build_i8_union_list(uint32_t* bitmap, uint32_t* u_list,
                                                   uint32_t* s_bkt,
                                                   const int32_t* __restrict__ selected_blocks,
                                                   int pos0, int qi_base, int n_q, int kv_len,
                                                   int top_blocks, int cr_shift, int tid, int warp,
                                                   int lane) {
    const int max_bm_blks = min(k_i8_max_bm_blocks, kv_len >> cr_shift);
    const int n_words = (max_bm_blks + 3) >> 2;
    for (int i = tid; i < n_words; i += k_i8_nt) bitmap[i] = 0u;
    if (tid == 0) s_bkt[16] = 0u;
    __syncthreads();

    if (warp < n_q) {
        const int kv_w = min(pos0 + qi_base + warp + 1, kv_len);
        const int n_pool_w = min(kv_w >> cr_shift, max_bm_blks);
        const int32_t* const row =
            selected_blocks + static_cast<std::size_t>(qi_base + warp) * top_blocks;
        const uint32_t bit = 1u << warp;
        for (int b_ord = lane; b_ord < top_blocks; b_ord += 32) {
            const int blk = __ldg(&row[b_ord]);
            if (blk >= 0 && blk < n_pool_w) {
                atomicOr(&bitmap[blk >> 2], bit << ((blk & 3) << 3));
            }
        }
    }
    __syncthreads();

    for (int base = 0; base < n_words; base += k_i8_nt) {
        const int wi = base + tid;
        const uint32_t w = (wi < n_words) ? bitmap[wi] : 0u;
        if (!__syncthreads_or(w != 0u)) continue;
        const uint32_t m0 = w & 0xFFu;
        const uint32_t m1 = (w >> 8) & 0xFFu;
        const uint32_t m2 = (w >> 16) & 0xFFu;
        const uint32_t m3 = (w >> 24) & 0xFFu;
        const uint32_t cnt = (m0 != 0u) + (m1 != 0u) + (m2 != 0u) + (m3 != 0u);
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += prev;
        }
        if (lane == 31) s_bkt[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            const uint32_t wc = (lane < k_i8_nw) ? s_bkt[lane] : 0u;
            uint32_t wscan = wc;
#pragma unroll
            for (int off = 1; off < k_i8_nw; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
                if (lane >= off && lane < k_i8_nw) wscan += prev;
            }
            if (lane < k_i8_nw) s_bkt[8 + lane] = wscan - wc;
            if (lane == k_i8_nw - 1) {
                s_bkt[17] = s_bkt[16];
                s_bkt[16] += wscan;
            }
        }
        __syncthreads();
        if (w != 0u) {
            uint32_t pos = s_bkt[17] + s_bkt[8 + warp] + (scan - cnt);
            const uint32_t blk0 = static_cast<uint32_t>(wi) << 2;
            if (m0 != 0u && pos < static_cast<uint32_t>(k_i8_max_unique)) {
                u_list[pos++] = (blk0 << 8) | m0;
            }
            if (m1 != 0u && pos < static_cast<uint32_t>(k_i8_max_unique)) {
                u_list[pos++] = ((blk0 + 1u) << 8) | m1;
            }
            if (m2 != 0u && pos < static_cast<uint32_t>(k_i8_max_unique)) {
                u_list[pos++] = ((blk0 + 2u) << 8) | m2;
            }
            if (m3 != 0u && pos < static_cast<uint32_t>(k_i8_max_unique)) {
                u_list[pos++] = ((blk0 + 3u) << 8) | m3;
            }
        }
        __syncthreads();
    }
    const int n_unique = static_cast<int>(min(s_bkt[16], static_cast<uint32_t>(k_i8_max_unique)));
    const int b_per_sub = 16 >> cr_shift;
    if (n_unique < 2 * b_per_sub) return n_unique;

    const auto bucket_of = [](uint32_t entry) {
        return ((entry & 0xF0u) == 0u) ? 1 : (((entry & 0x0Fu) == 0u) ? 2 : 0);
    };
    if (tid < 3) s_bkt[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n_unique; i += k_i8_nt) atomicAdd(&s_bkt[bucket_of(u_list[i])], 1u);
    __syncthreads();
    const int n_both = static_cast<int>(s_bkt[0]);
    const int n_lo = static_cast<int>(s_bkt[1]);
    const int n_hi = static_cast<int>(s_bkt[2]);
    if (n_lo + n_hi < 2 * b_per_sub) return n_unique;

    uint32_t* const tmp = bitmap;
    if (warp == 0) {
        uint32_t pos[3] = {0u, static_cast<uint32_t>(n_both),
                           static_cast<uint32_t>(n_both + n_lo)};
        const uint32_t lower_lanes = (1u << lane) - 1u;
        for (int base = 0; base < n_unique; base += 32) {
            const bool is_listed = base + lane < n_unique;
            const uint32_t entry = is_listed ? u_list[base + lane] : 0u;
            const int bucket = is_listed ? bucket_of(entry) : -1;
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const uint32_t bal = __ballot_sync(0xFFFFFFFFu, bucket == b);
                if (bucket == b) tmp[pos[b] + __popc(bal & lower_lanes)] = entry;
                pos[b] += __popc(bal);
            }
        }
    }
    __syncthreads();

    const int sub_mask = b_per_sub - 1;
    const int pad = (b_per_sub - (n_both & sub_mask)) & sub_mask;
    const int pad_lo = (n_lo >= n_hi) ? min(pad, n_lo) : 0;
    const int pad_hi = (n_lo >= n_hi) ? min(pad - pad_lo, n_hi) : min(pad, n_hi);
    const int rem_lo = n_lo - pad_lo;
    const int rem_hi = n_hi - pad_hi;
    const int pairs = min(rem_lo / b_per_sub, rem_hi / b_per_sub);
    const int pair_blks = pairs * b_per_sub;
    const int base_both = 0;
    const int base_pad_lo = n_both;
    const int base_pad_hi = base_pad_lo + pad_lo;
    const int base_inter = base_pad_hi + pad_hi;
    const int base_tail_lo = base_inter + 2 * pair_blks;
    const int base_tail_hi = base_tail_lo + (rem_lo - pair_blks);
    for (int i = tid; i < n_unique; i += k_i8_nt) {
        uint32_t e;
        if (i < n_both) {
            e = tmp[base_both + i];
        } else if (i < base_pad_hi) {
            e = tmp[n_both + (i - base_pad_lo)];
        } else if (i < base_inter) {
            e = tmp[n_both + n_lo + (i - base_pad_hi)];
        } else if (i < base_tail_lo) {
            const int d = i - base_inter;
            const int sub_i = d >> (4 - cr_shift);
            const int in_sub = d & sub_mask;
            const int k = sub_i >> 1;
            if ((sub_i & 1) == 0) {
                e = tmp[n_both + pad_lo + k * b_per_sub + in_sub];
            } else {
                e = tmp[n_both + n_lo + pad_hi + k * b_per_sub + in_sub];
            }
        } else if (i < base_tail_hi) {
            e = tmp[n_both + pad_lo + pair_blks + (i - base_tail_lo)];
        } else {
            e = tmp[n_both + n_lo + pad_hi + pair_blks + (i - base_tail_hi)];
        }
        u_list[i] = e;
    }
    __syncthreads();
    return n_unique;
}

__device__ __forceinline__ int resolve_i8_tok(int tile, int row, int n_u_tiles, int n_unique,
                                              int blocks_per_tile, int cr_shift, int cr_mask,
                                              int min_tail, int max_kv_end, int pos0, int qi_base,
                                              int n_q, int kv_len,
                                              const uint32_t* __restrict__ u_list,
                                              uint32_t& qmask_out) {
    if (tile < n_u_tiles) {
        const int u_idx = tile * blocks_per_tile + (row >> cr_shift);
        if (u_idx < n_unique) {
            const uint32_t entry = u_list[u_idx];
            qmask_out = entry & 0xFFu;
            return (static_cast<int>(entry >> 8) << cr_shift) | (row & cr_mask);
        }
        qmask_out = 0u;
        return -1;
    }
    const int tok = min_tail + (tile - n_u_tiles) * k_i8_kv_tile + row;
    uint32_t qm = 0u;
    if (tok < max_kv_end) {
#pragma unroll
        for (int w = 0; w < k_i8_nw; ++w) {
            if (w < n_q) {
                const int kv_w = min(pos0 + qi_base + w + 1, kv_len);
                const int ts_w = kv_w & ~cr_mask;
                if (tok >= ts_w && tok < kv_w) qm |= (1u << w);
            }
        }
    }
    qmask_out = qm;
    return (qm != 0u) ? tok : -1;
}

template <bool RotateQOut>
__global__ void __launch_bounds__(k_i8_nt, 2)
gqa_prefill_sparse_grouped_u8_i8tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ aux_cache, int q_heads, int kv_heads, int qi_offset, int pos0,
    int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, float scale_log2e, uint16_t* __restrict__ out) {
    using S = GqaSparseU8I8Smem;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_i8_nw;
    const int n_q = min(k_i8_nw, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y);

    auto* const s_k = reinterpret_cast<uint8_t*>(smc + S::k_k_off);
    auto* const s_v_f16 = reinterpret_cast<uint16_t*>(smc + S::k_v_off);
    auto* const s_v_raw = reinterpret_cast<uint8_t*>(smc + S::k_v_off + k_i8_kv_tile * k_gqa_d);
    auto* const s_ksc = reinterpret_cast<uint16_t*>(smc + S::k_ksc_off);
    auto* const s_vsc = reinterpret_cast<uint16_t*>(smc + S::k_vsc_off);
    auto* const s_qsc = reinterpret_cast<__nv_bfloat16*>(smc + S::k_qsc_off);
    auto* const s_ptok = reinterpret_cast<int32_t*>(smc + S::k_ptok_off);
    auto* const s_qmask = reinterpret_cast<uint8_t*>(smc + S::k_qmask_off);
    auto* const s_meta = reinterpret_cast<int32_t*>(smc + S::k_meta_off);
    auto* const s_sc = reinterpret_cast<float4*>(smc + S::k_sc_off);
    auto* const s_qb_tail = reinterpret_cast<uint2*>(smc + S::k_qb_tail_off);
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int n_unique = build_i8_union_list(reinterpret_cast<uint32_t*>(smc), u_list, s_bkt,
                                             selected_blocks, pos0, qi_base, n_q, kv_len,
                                             top_blocks, cr_shift, tid, warp, lane);
    __syncthreads();

    {
        const int qg = static_cast<int>(blockIdx.z);
        const int gqa = q_heads / kv_heads;
        if constexpr (RotateQOut) {
            const int grp_h = lane >> 3;
            const int sub_c = (lane >> 2) & 1;
            const int sub4 = lane & 3;
            for (int r = 0; r < 8; ++r) {
                const int q_local = qg * 8 + r;
                const int row = warp * 8 + r;
                if (warp < n_q && q_local < gqa) {
                    const int qi = qi_base + warp;
                    const int hq = g * gqa + q_local;
                    const std::size_t q_off =
                        (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                    float q0[4], q1[4];
                    load_bf16x4(q + q_off + 4 * lane, q0);
                    load_bf16x4(q + q_off + 128 + 4 * lane, q1);
                    rotate_seal(q0, lane);
                    rotate_seal(q1, lane);
                    float a0 = fmaxf(fmaxf(fabsf(q0[0]), fabsf(q0[1])),
                                     fmaxf(fabsf(q0[2]), fabsf(q0[3])));
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 4));
                    const float sc0 =
                        (a0 > 1e-30f && isfinite(a0)) ? (a0 * (1.0f / 127.0f)) : 0.0f;
                    const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp_h * 2 + sub_c) +
                                                 sub4 * 4) =
                        pack_f32x4_to_i8x4(q0[0], q0[1], q0[2], q0[3], inv0);
                    if ((lane & 7) == 0) {
                        s_qsc[row * k_i8_groups + grp_h] = __float2bfloat16_rn(sc0 * scale_log2e);
                    }
                    float a1 = fmaxf(fmaxf(fabsf(q1[0]), fabsf(q1[1])),
                                     fmaxf(fabsf(q1[2]), fabsf(q1[3])));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 4));
                    const float sc1 =
                        (a1 > 1e-30f && isfinite(a1)) ? (a1 * (1.0f / 127.0f)) : 0.0f;
                    const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, (4 + grp_h) * 2 + sub_c) +
                                                 sub4 * 4) =
                        pack_f32x4_to_i8x4(q1[0], q1[1], q1[2], q1[3], inv1);
                    if ((lane & 7) == 0) {
                        s_qsc[row * k_i8_groups + 4 + grp_h] =
                            __float2bfloat16_rn(sc1 * scale_log2e);
                    }
                } else {
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp_h * 2 + sub_c) +
                                                 sub4 * 4) = 0u;
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, (4 + grp_h) * 2 + sub_c) +
                                                 sub4 * 4) = 0u;
                    if ((lane & 7) == 0) {
                        s_qsc[row * k_i8_groups + grp_h] = __float2bfloat16_rn(0.0f);
                        s_qsc[row * k_i8_groups + 4 + grp_h] = __float2bfloat16_rn(0.0f);
                    }
                }
            }
        } else {
            const int grp = lane >> 2;
            const int sub4 = lane & 3;
            for (int r = 0; r < 8; ++r) {
                const int q_local = qg * 8 + r;
                const int row = warp * 8 + r;
                if (warp < n_q && q_local < gqa) {
                    const int qi = qi_base + warp;
                    const int hq = g * gqa + q_local;
                    const std::size_t q_off =
                        (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                    float q0[4], q1[4];
                    load_bf16x4(q + q_off + grp * 32 + sub4 * 4, q0);
                    load_bf16x4(q + q_off + grp * 32 + 16 + sub4 * 4, q1);
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(q0[0]), fabsf(q0[1])), fmaxf(fabsf(q0[2]), fabsf(q0[3]))),
                        fmaxf(fmaxf(fabsf(q1[0]), fabsf(q1[1])),
                              fmaxf(fabsf(q1[2]), fabsf(q1[3]))));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    const float qsc =
                        (amax > 1e-30f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv_q = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2) + sub4 * 4) =
                        pack_f32x4_to_i8x4(q0[0], q0[1], q0[2], q0[3], inv_q);
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2 + 1) + sub4 * 4) =
                        pack_f32x4_to_i8x4(q1[0], q1[1], q1[2], q1[3], inv_q);
                    if (sub4 == 0) {
                        s_qsc[row * k_i8_groups + grp] = __float2bfloat16_rn(qsc * scale_log2e);
                    }
                } else {
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2) + sub4 * 4) = 0u;
                    *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2 + 1) + sub4 * 4) = 0u;
                    if (sub4 == 0) s_qsc[row * k_i8_groups + grp] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncwarp();
    }

    uint32_t qb[7][2];
    {
        const uint8_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < 7; ++kk) {
            const uint8_t* const q_ptr =
                s_q_w + swz_u8_256(lane & 7, kk * 2 + ((lane >> 3) & 1));
            ldmatrix_x2(qb[kk], q_ptr);
        }
        uint32_t qb7[2];
        ldmatrix_x2(qb7, s_q_w + swz_u8_256(lane & 7, 14 + ((lane >> 3) & 1)));
        s_qb_tail[tid] = make_uint2(qb7[0], qb7[1]);
    }
    __syncthreads();

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_i8_kv_tile >> cr_shift;
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int n_tail_tiles =
        (max_kv_end > min_tail) ? ((max_kv_end - min_tail + k_i8_kv_tile - 1) / k_i8_kv_tile) : 0;
    const int total_tiles = n_u_tiles + n_tail_tiles;
    if (tid == 0) {
        s_meta[0] = n_u_tiles;
        s_meta[1] = n_unique;
        s_meta[2] = blocks_per_tile;
        s_meta[3] = min_tail;
        s_meta[4] = max_kv_end;
    }
    __syncthreads();

    auto stage_k_tile = [&](int tile) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
        const int leader = lane & 16;
        const int nu_tiles_s = s_meta[0];
        const int n_uniq_s = s_meta[1];
        const int bpt_s = s_meta[2];
        const int mt_s = s_meta[3];
        const int mke_s = s_meta[4];
#pragma unroll
        for (int p = 0; p < k_i8_subs; ++p) {
            const int row = r0 + p * 16;
            int ptok = -1;
            if (c == 0) {
                uint32_t qm_row = 0u;
                ptok = resolve_i8_tok(tile, row, nu_tiles_s, n_uniq_s, bpt_s, cr_shift, cr_mask,
                                      mt_s, mke_s, pos0, qi_base, n_q, kv_len, u_list, qm_row);
                s_ptok[row] = ptok;
                s_qmask[row] = static_cast<uint8_t>(qm_row);
            }
            ptok = __shfl_sync(0xFFFFFFFFu, ptok, leader);
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_k + swz_u8_256(row, c), k_cache + tok_h * k_gqa_d + c * 16, bytes);
            if (c == 0) {
                cp_async16(s_ksc + row * k_i8_groups, aux_cache + tok_h * (2 * k_i8_groups), bytes);
            }
        }
        cp_async_commit();
    };

    auto stage_v_raw = [&]() {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < k_i8_subs; ++p) {
            const int row = r0 + p * 16;
            const int ptok = s_ptok[row];
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_v_raw + (2 * r0 + p) * k_gqa_d + c * 16, v_cache + tok_h * k_gqa_d + c * 16,
                       bytes);
            if (c == 0) {
                cp_async16(s_vsc + row * k_i8_groups,
                           aux_cache + tok_h * (2 * k_i8_groups) + k_i8_groups, bytes);
            }
        }
        cp_async_commit();
    };

    auto unpack_v_to_f16 = [&]() {
        const int r0 = tid >> 4;
        const int c = tid & 15;
        {
            const uint4 raw0 =
                *reinterpret_cast<const uint4*>(s_v_raw + (2 * r0) * k_gqa_d + c * 16);
            const uint16_t sc0 = s_vsc[r0 * k_i8_groups + (c >> 1)];
            store_swizzled_i8x16_as_f16(s_v_f16, r0, c, raw0, sc0);
        }
        const uint4 raw1 =
            *reinterpret_cast<const uint4*>(s_v_raw + (2 * r0 + 1) * k_gqa_d + c * 16);
        const uint16_t sc1 = s_vsc[(r0 + 16) * k_i8_groups + (c >> 1)];
        // Half-warp r0 exclusively owns s_v_raw slots {2*r0, 2*r0+1} == s_v_f16 row (r0+16).
        __syncwarp();
        store_swizzled_i8x16_as_f16(s_v_f16, r0 + 16, c, raw1, sc1);
    };

    auto compute_pv_sub = [&](const uint16_t* v_sub, uint32_t pb0, uint32_t pb1) {
        const int va_row = ((lane & 7) | ((lane & 16) >> 1));
        const int va_c_lo = (lane >> 3) & 1;
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va[4];
            ldmatrix_x4_trans(va, v_sub + swizzle_chunk<k_i8_dch>(va_row, dt * 2 + va_c_lo));
            mma_m16n8k16_f16(o[dt], va, pb0, pb1);
        }
    };

    if (total_tiles > 0) stage_k_tile(0);

#pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
        const bool has_next = (tile + 1 < total_tiles);
        cp_async_wait<0>();
        __syncthreads();
        stage_v_raw();

        const uint32_t qm0 = (lane < 16) ? s_qmask[lane] : 0u;
        const uint32_t qm1 = (lane < 16) ? s_qmask[16 + lane] : 0u;
        const uint32_t rmask_packed =
            __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm0 >> warp) & 1u) != 0u)) |
            (__ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm1 >> warp) & 1u) != 0u)) << 16);
        const bool active = (warp < n_q) && (rmask_packed != 0u);

        bool warp_skip_pv = !active;
        if (active) {
            float trm0 = -INFINITY;
            float trm1 = -INFINITY;
            const int qsc_off0 = (warp * 8 + 2 * t4) * k_i8_groups;
            const __nv_bfloat16* const qsc_p0 = s_qsc + qsc_off0;
            const __nv_bfloat16* const qsc_p1 = qsc_p0 + k_i8_groups;
            auto compute_qk_sub = [&](int sub) -> float4 {
                const uint32_t rm = (rmask_packed >> (sub * 16)) & 0xFFFFu;
                if (rm == 0u) return make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
                const int ka_row = lane & 15;
                const int ka_c_lo = lane >> 4;
                const uint8_t* const k_sub = s_k + sub * 16 * k_gqa_d;
                const uint16_t* const ksc_lo_p = s_ksc + (sub * 16 + gid) * k_i8_groups;
                const uint16_t* const ksc_hi_p = s_ksc + (sub * 16 + gid + 8) * k_i8_groups;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    uint32_t ka[4];
                    ldmatrix_x4(ka, k_sub + swz_u8_256(ka_row, kk * 2 + ka_c_lo));
                    int32_t ti[4];
                    if (kk < 7) {
                        mma_m16n8k32_s8_zero_i8(ti, ka, qb[kk][0], qb[kk][1]);
                    } else {
                        const uint2 qb7 = s_qb_tail[tid];
                        mma_m16n8k32_s8_zero_i8(ti, ka, qb7.x, qb7.y);
                    }
                    const float sq0 = __bfloat162float(qsc_p0[kk]);
                    const float sq1 = __bfloat162float(qsc_p1[kk]);
                    const float sk0 = __half2float(*reinterpret_cast<const __half*>(ksc_lo_p + kk));
                    const float sk1 = __half2float(*reinterpret_cast<const __half*>(ksc_hi_p + kk));
                    s0 = fmaf(static_cast<float>(ti[0]), sq0 * sk0, s0);
                    s1 = fmaf(static_cast<float>(ti[1]), sq1 * sk0, s1);
                    s2 = fmaf(static_cast<float>(ti[2]), sq0 * sk1, s2);
                    s3 = fmaf(static_cast<float>(ti[3]), sq1 * sk1, s3);
                }
                const bool v0 = ((rm >> gid) & 1u) != 0u;
                const bool v1 = ((rm >> (gid + 8)) & 1u) != 0u;
                s0 = v0 ? s0 : -INFINITY;
                s1 = v0 ? s1 : -INFINITY;
                s2 = v1 ? s2 : -INFINITY;
                s3 = v1 ? s3 : -INFINITY;
                trm0 = fmaxf(trm0, fmaxf(s0, s2));
                trm1 = fmaxf(trm1, fmaxf(s1, s3));
                return make_float4(s0, s1, s2, s3);
            };
            s_sc[tid] = compute_qk_sub(0);
            const float4 sc1_v = compute_qk_sub(1);
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 4));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 8));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 16));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 4));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 8));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 16));

            // Lossless softmax tile-skip: 2^-24 = 5.96e-8 (1 FP32 ULP << BF16 eps).
            const bool lane_dead = (tile > 0) && (m0 > -1e29f) && (m1 > -1e29f) &&
                                   ((trm0 - m0) < k_i8_skip_log2_thresh) &&
                                   ((trm1 - m1) < k_i8_skip_log2_thresh);
            warp_skip_pv = (__all_sync(0xFFFFFFFFu, lane_dead) != 0);
            if (!warp_skip_pv) {
                const float rm0 = fmaxf(m0, trm0);
                const float rm1 = fmaxf(m1, trm1);
                const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
                const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
                const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
                const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
                m0 = rm0;
                m1 = rm1;
                l0 *= a0;
                l1 *= a1;
                if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                        o[dt][0] *= a0;
                        o[dt][2] *= a0;
                        o[dt][1] *= a1;
                        o[dt][3] *= a1;
                    }
                }

                auto* const s_pb = reinterpret_cast<uint2*>(s_sc) + tid * 2;
                if ((rmask_packed & 0xFFFFu) != 0u) {
                    const float4 sv = s_sc[tid];
                    const float p0 = ex2_approx_ftz(sv.x - mref0);
                    const float p1 = ex2_approx_ftz(sv.y - mref1);
                    const float p2 = ex2_approx_ftz(sv.z - mref0);
                    const float p3 = ex2_approx_ftz(sv.w - mref1);
                    l0 += p0 + p2;
                    l1 += p1 + p3;
                    s_pb[0] = make_uint2(movmatrix_x1(pack_f16x2_bits(p0, p1)),
                                         movmatrix_x1(pack_f16x2_bits(p2, p3)));
                }
                if ((rmask_packed >> 16) != 0u) {
                    const float p0 = ex2_approx_ftz(sc1_v.x - mref0);
                    const float p1 = ex2_approx_ftz(sc1_v.y - mref1);
                    const float p2 = ex2_approx_ftz(sc1_v.z - mref0);
                    const float p3 = ex2_approx_ftz(sc1_v.w - mref1);
                    l0 += p0 + p2;
                    l1 += p1 + p3;
                    s_pb[1] = make_uint2(movmatrix_x1(pack_f16x2_bits(p0, p1)),
                                         movmatrix_x1(pack_f16x2_bits(p2, p3)));
                }
            }
        }

        const bool all_skip_pv = (__syncthreads_and(warp_skip_pv) != 0);
        cp_async_wait<0>();
        if (has_next) stage_k_tile(tile + 1);
        if (!all_skip_pv) {
            __syncwarp();
            unpack_v_to_f16();
            __syncthreads();
            if (!warp_skip_pv) {
                const auto* const s_pb = reinterpret_cast<const uint2*>(s_sc) + tid * 2;
                if ((rmask_packed & 0xFFFFu) != 0u) {
                    const uint2 pb = s_pb[0];
                    compute_pv_sub(s_v_f16, pb.x, pb.y);
                }
                if ((rmask_packed >> 16) != 0u) {
                    const uint2 pb = s_pb[1];
                    compute_pv_sub(s_v_f16 + 16 * k_gqa_d, pb.x, pb.y);
                }
            }
        }
    }

    __syncthreads();
    if (warp >= n_q) return;

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    const int qi = qi_base + warp;
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;
    float* const s_out_w = reinterpret_cast<float*>(s_k) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                s_out_w[dt * 16 + gid] = o[dt][0];
                s_out_w[dt * 16 + gid + 8] = o[dt][2];
                s_out_w[k_gqa_d + dt * 16 + gid] = o[dt][1];
                s_out_w[k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
            }
        }
        __syncwarp();
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
            const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
            const float* const pw = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int hq = g * gqa + q_local;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <bool RotateQOut>
inline void launch_i8tc_sparse(const GqaPrefill& args, const uint8_t* k_i8, const uint8_t* v_i8,
                               const uint16_t* aux_i8, int dense_tokens, int sparse_tokens,
                               int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                               cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseU8I8Smem::k_bytes);
    auto* const kernel = gqa_prefill_sparse_grouped_u8_i8tc_kernel<RotateQOut>;
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([kernel] {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        const cudaError_t err = cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(k_smem));
        if (swapped) {
            cudaStreamCaptureMode cur = prev;
            (void)cudaThreadExchangeStreamCaptureMode(&cur);
        }
        CUDA_CHECK(err);
        return true;
    });
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_i8_nw - 1) / k_i8_nw),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(q_groups));
    kernel<<<grid, k_i8_nt, k_smem, stream>>>(
        static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, k_i8, v_i8, aux_i8, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
        args.pos0, args.tokens, kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio,
        scale_log2e, static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail::i8tc
