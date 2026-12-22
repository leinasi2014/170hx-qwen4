#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_prefill_sparse_i8tc.cuh"

#include "core/cuda/check.h"
#include "core/cuda/memory.h"
#include "core/host/math.h"
#include "core/host/perf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pf_nw = 4;
constexpr int k_pf_nt = k_pf_nw * 32;
constexpr int k_pf_br = k_pf_nw * 16;
constexpr int k_pf_bc = 32;
constexpr int k_pf_dch = k_gqa_d / 8;

template <bool IsSeal>
struct GqaDenseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_pf_br * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_bc * k_gqa_d * 2;
    static constexpr int k_lut_off = k_kv_off + k_kv_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaDenseSmem<false>::k_bytes == 49152);
static_assert(GqaDenseSmem<false>::k_q_bytes == k_pf_nw * 8 * k_gqa_d * 4);

template <bool IsSeal>
struct GqaSparseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = 8 * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_nw * 16 * k_gqa_d * 2;
    static constexpr int k_tok_off = k_kv_off + k_kv_bytes;
    static constexpr int k_tok_bytes = k_pf_nw * 16 * 4;
    static constexpr int k_lut_off = k_tok_off + k_tok_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaSparseSmem<true>::k_bytes <= 49152);
static_assert(GqaSparseSmem<false>::k_kv_bytes == k_pf_nw * 8 * k_gqa_d * 4);

struct GqaSparse1wSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = 8 * k_gqa_d * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = 16 * k_gqa_d * 2;
    static constexpr int k_v_off = k_k_off + k_k_bytes;
    static constexpr int k_v_bytes = 16 * k_gqa_d * 2;
    static constexpr int k_bytes = k_v_off + k_v_bytes;
};

static_assert(GqaSparse1wSmem::k_bytes == 20480);
static_assert(GqaSparse1wSmem::k_k_bytes == 8 * k_gqa_d * 4);

constexpr int k_pf_u8_nw = 8;
constexpr int k_pf_u8_nt = k_pf_u8_nw * 32;
constexpr int k_pf_u8_kv_tile = 64;
constexpr int k_pf_u8_max_bm_blocks = 65536;
constexpr int k_pf_u8_max_unique = 4096;

template <bool IsSeal>
struct GqaSparseGroupedSmem {
    static constexpr int k_tile_bytes = 16 * k_gqa_d * 2;
    static constexpr int k_buf_count = IsSeal ? 2 : 3;
    static constexpr int k_buf_off = 0;
    static constexpr int k_buf_bytes = k_buf_count * k_tile_bytes;
    static constexpr int k_ulist_off = k_buf_off + k_buf_bytes;
    static constexpr int k_ulist_bytes = 2048 * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 16 * 4;
    static constexpr int k_lut_off = k_bkt_off + k_bkt_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaSparseGroupedSmem<false>::k_bytes <= 33792);
static_assert(GqaSparseGroupedSmem<true>::k_bytes <= 28672);
static_assert(GqaSparseGroupedSmem<true>::k_buf_bytes == 4096 * static_cast<int>(sizeof(uint32_t)));
static_assert(GqaSparseGroupedSmem<false>::k_tile_bytes ==
              k_pf_nw * 2 * k_gqa_d * static_cast<int>(sizeof(float)));
static_assert(GqaSparseGroupedSmem<false>::k_ulist_bytes ==
              k_pf_nw * k_qsa_max_top_blocks * static_cast<int>(sizeof(uint32_t)));

template <bool IsSeal>
struct GqaSparseGroupedU8Smem {
    static constexpr int k_tile_bytes = k_pf_u8_kv_tile * k_gqa_d * 2;
    static constexpr int k_buf_off = 0;
    static constexpr int k_buf_bytes = 2 * k_tile_bytes;
    static constexpr int k_ulist_off = k_buf_off + k_buf_bytes;
    static constexpr int k_ulist_bytes = k_pf_u8_max_unique * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_lut_off = k_bkt_off + k_bkt_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaSparseGroupedU8Smem<false>::k_bytes <= 86016);
static_assert(GqaSparseGroupedU8Smem<true>::k_bytes <= 90112);
static_assert(GqaSparseGroupedU8Smem<false>::k_buf_bytes >= k_pf_u8_max_bm_blocks);
static_assert(GqaSparseGroupedU8Smem<false>::k_tile_bytes >= k_pf_u8_nw * 8 * k_gqa_d * 2);
static_assert(GqaSparseGroupedU8Smem<false>::k_tile_bytes >=
              k_pf_u8_nw * 2 * k_gqa_d * static_cast<int>(sizeof(float)));

__device__ __forceinline__ void store_swizzled_f32x8_as_bf16(uint16_t* dst, int row,
                                                             const float (&v0)[4],
                                                             const float (&v1)[4], int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
        make_uint2(pack_bf16x2(v0[0], v0[1]), pack_bf16x2(v0[2], v0[3]));
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
        make_uint2(pack_bf16x2(v1[0], v1[1]), pack_bf16x2(v1[2], v1[3]));
}

__device__ __forceinline__ void store_swizzled_zero_row(uint16_t* dst, int row, int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
        make_uint2(0u, 0u);
}

__device__ __forceinline__ void stage_seal_q_row(uint16_t* dst, int row,
                                                 const uint16_t* __restrict__ src, int lane) {
    float q0[4];
    float q1[4];
    load_bf16x4(src + 4 * lane, q0);
    load_bf16x4(src + 128 + 4 * lane, q1);
    rotate_seal(q0, lane);
    rotate_seal(q1, lane);
    store_swizzled_f32x8_as_bf16(dst, row, q0, q1, lane);
}

__device__ __forceinline__ void store_swizzled_fp8x16_as_bf16(uint16_t* dst, int row, int c,
                                                              const uint4& raw) {
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c)) =
        make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                   fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c + 1)) =
        make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                   fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
}

template <class Tag, bool IsV>
__device__ __forceinline__ void load_seal_single_to_smem(
    uint16_t* dst, int row, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tok,
    int boundary, const uint16_t* __restrict__ lut, int lane, int& cached_bi, float (&mu0)[4],
    float (&mu1)[4]) {
    if (tok < k_seal_sink || tok >= boundary) {
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        const bool is_sink = tok < k_seal_sink;
        const std::size_t base =
            is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d
                    : (static_cast<std::size_t>(g) * k_seal_ring +
                       ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                          k_gqa_d;
        const auto* const src = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 128 + 4 * lane));
        return;
    }
    constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
    constexpr int k_kv_slot = IsV ? 1 : 0;
    constexpr int k_nw_tok = 4 * k_bits;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
    const int bi = tok >> 4;
    const int slot = tok & 15;
    const std::size_t hb0 = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves;
    const std::size_t hb1 = hb0 + 1;
    const auto* const cptr = static_cast<const char*>(cache);
    const auto* const aptr = static_cast<const char*>(aux_cache);
    if (bi != cached_bi) {
        decode_seal_half_aux(aptr + hb0 * k_seal_aux_bytes, k_kv_slot, lane, mu0);
        decode_seal_half_aux(aptr + hb1 * k_seal_aux_bytes, k_kv_slot, lane, mu1);
        cached_bi = bi;
    }
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const char* const blk0 = cptr + hb0 * k_blk_bytes;
    const char* const blk1 = cptr + hb1 * k_blk_bytes;
    const uint32_t w0 = load_seal_word_lane<k_nw_tok>(blk0 + slot * k_bits * 16, lane, pol);
    const float a0 =
        bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk0 + k_bits * 256) + slot));
    const uint32_t w1 = load_seal_word_lane<k_nw_tok>(blk1 + slot * k_bits * 16, lane, pol);
    const float a1 =
        bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk1 + k_bits * 256) + slot));
    float x0[4];
    float x1[4];
    decode_seal_half_words<k_bits, 2>(w0, 0, a0, mu0, lut, lane, x0);
    decode_seal_half_words<k_bits, 2>(w1, 0, a1, mu1, lut, lane, x1);
    store_swizzled_f32x8_as_bf16(dst, row, x0, x1, lane);
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_dense_kv_tile(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int j0,
    int kv_end, int boundary, const uint16_t* __restrict__ lut, int tid, int warp, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * k_pf_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 5;
            const int c = id & 31;
            const int j = j0 + row;
            const int bytes = (j < kv_end) ? 16 : 0;
            const int j_clamped = j < kv_end ? j : (kv_end - 1);
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(j_clamped) * kv_heads + g) * k_gqa_d + c * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, c), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * (k_gqa_d / 16)) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 4;
            const int c = id & 15;
            const int j = j0 + row;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (j < kv_end) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(j) * kv_heads + g) * k_gqa_d + c * 16));
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw);
        }
    } else {
        (void)tid;
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int step = 0; step < k_pf_bc / k_pf_nw; ++step) {
            const int row = step * k_pf_nw + warp;
            const int tok = j0 + row;
            if (tok < kv_end) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, lut, lane, cached_bi, mu0,
                                                   mu1);
            } else {
                store_swizzled_zero_row(dst, row, lane);
            }
        }
    }
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_sparse_kv_warp(
    uint16_t* dst, const int* __restrict__ s_tok_w, const void* __restrict__ cache,
    const void* __restrict__ aux_cache, const void* __restrict__ sink,
    const void* __restrict__ win, int kv_heads, int g, int boundary,
    const uint16_t* __restrict__ lut, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = tok >= 0 ? tok : 0;
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const int c = lane & 15;
        const int r_half = lane >> 4;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int row = step * 2 + r_half;
            const int tok = s_tok_w[row];
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16));
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw);
        }
    } else {
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            if (tok >= 0) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, lut, lane, cached_bi, mu0,
                                                   mu1);
            } else {
                store_swizzled_zero_row(dst, row, lane);
            }
        }
    }
}

__device__ __forceinline__ void gqa_sparse_softmax_tile(
    float (&s)[4], bool v0, bool v1, float scale_log2e, float& m0, float& m1, float& l0, float& l1,
    float (&o)[k_gqa_d / 16][4], uint32_t& pb0, uint32_t& pb1) {
    s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
    s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
    s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
    s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

    float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
    float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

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

    const float p0_v = ex2_approx_ftz(s[0] - mref0);
    const float p1_v = ex2_approx_ftz(s[1] - mref1);
    const float p2_v = ex2_approx_ftz(s[2] - mref0);
    const float p3_v = ex2_approx_ftz(s[3] - mref1);
    l0 += p0_v + p2_v;
    l1 += p1_v + p3_v;
    pb0 = movmatrix_x1(pack_bf16x2(p0_v, p1_v));
    pb1 = movmatrix_x1(pack_bf16x2(p2_v, p3_v));
}

template <bool CompactWave>
__device__ __forceinline__ int resolve_grouped_tok(
    int tile, int row, int n_u_tiles, int n_unique, int blocks_per_tile, int cr_shift, int cr_mask,
    int min_tail, int max_kv_end, int pos0, int qi_base, int n_q, int kv_len,
    const uint32_t* __restrict__ u_list, const uint32_t* __restrict__ sblk_to_slot,
    uint32_t wave_tag, uint32_t& qmask_out) {
    if constexpr (!CompactWave) {
        (void)sblk_to_slot;
        (void)wave_tag;
    }
    if (tile < n_u_tiles) {
        const int u_idx = tile * blocks_per_tile + (row >> cr_shift);
        if (u_idx < n_unique) {
            const uint32_t entry = u_list[u_idx];
            const int raw_tok = (static_cast<int>(entry >> 4) << cr_shift) | (row & cr_mask);
            qmask_out = entry & 0xFu;
            if constexpr (CompactWave) {
                const uint32_t tag = __ldg(&sblk_to_slot[raw_tok >> 4]);
                return (static_cast<int>(tag & 0xFFFFFu) << 4) | (raw_tok & 15);
            } else {
                return raw_tok;
            }
        }
        qmask_out = 0u;
        return -1;
    }
    const int tok = min_tail + (tile - n_u_tiles) * 16 + row;
    uint32_t qm = 0u;
    if (tok < max_kv_end) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < n_q) {
                const int kv_w = min(pos0 + qi_base + w + 1, kv_len);
                const int ts_w = kv_w & ~cr_mask;
                if (tok >= ts_w && tok < kv_w) qm |= (1u << w);
            }
        }
    }
    if (qm == 0u) {
        qmask_out = 0u;
        return -1;
    }
    if constexpr (CompactWave) {
        const uint32_t tag = __ldg(&sblk_to_slot[tok >> 4]);
        if ((tag & 0xFFF00000u) != wave_tag) {
            qmask_out = 0u;
            return -1;
        }
        qmask_out = qm;
        return (static_cast<int>(tag & 0xFFFFFu) << 4) | (tok & 15);
    } else {
        qmask_out = qm;
        return tok;
    }
}

template <int MaxBmBlocks, int MaxUnique, bool CompactWave>
__device__ __forceinline__ int build_sparse_u8_union_list(
    uint32_t* bitmap, uint32_t* u_list, uint32_t* s_bkt,
    const int32_t* __restrict__ selected_blocks, int pos0, int qi_base, int n_q, int kv_len,
    int top_blocks, int cr_shift, int tid, int warp, int lane,
    const uint32_t* __restrict__ sblk_to_slot, uint32_t wave_tag) {
    if constexpr (!CompactWave) {
        (void)sblk_to_slot;
        (void)wave_tag;
    }
    const int max_bm_blks = min(MaxBmBlocks, kv_len >> cr_shift);
    const int n_words = (max_bm_blks + 3) >> 2;
    for (int i = tid; i < n_words; i += k_pf_u8_nt) bitmap[i] = 0u;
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
                if constexpr (CompactWave) {
                    const uint32_t tag = __ldg(&sblk_to_slot[(blk << cr_shift) >> 4]);
                    if ((tag & 0xFFF00000u) != wave_tag) continue;
                }
                atomicOr(&bitmap[blk >> 2], bit << ((blk & 3) << 3));
            }
        }
    }
    __syncthreads();

    for (int base = 0; base < n_words; base += k_pf_u8_nt) {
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
            const uint32_t wc = (lane < k_pf_u8_nw) ? s_bkt[lane] : 0u;
            uint32_t wscan = wc;
#pragma unroll
            for (int off = 1; off < k_pf_u8_nw; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
                if (lane >= off && lane < k_pf_u8_nw) wscan += prev;
            }
            if (lane < k_pf_u8_nw) s_bkt[8 + lane] = wscan - wc;
            if (lane == k_pf_u8_nw - 1) {
                s_bkt[17] = s_bkt[16];
                s_bkt[16] += wscan;
            }
        }
        __syncthreads();
        if (w != 0u) {
            uint32_t pos = s_bkt[17] + s_bkt[8 + warp] + (scan - cnt);
            const uint32_t blk0 = static_cast<uint32_t>(wi) << 2;
            if (m0 != 0u && pos < static_cast<uint32_t>(MaxUnique)) {
                u_list[pos++] = (blk0 << 8) | m0;
            }
            if (m1 != 0u && pos < static_cast<uint32_t>(MaxUnique)) {
                u_list[pos++] = ((blk0 + 1u) << 8) | m1;
            }
            if (m2 != 0u && pos < static_cast<uint32_t>(MaxUnique)) {
                u_list[pos++] = ((blk0 + 2u) << 8) | m2;
            }
            if (m3 != 0u && pos < static_cast<uint32_t>(MaxUnique)) {
                u_list[pos++] = ((blk0 + 3u) << 8) | m3;
            }
        }
        __syncthreads();
    }
    const int n_unique = static_cast<int>(min(s_bkt[16], static_cast<uint32_t>(MaxUnique)));
    const int b_per_sub = 16 >> cr_shift;
    if (n_unique < 2 * b_per_sub) return n_unique;

    const auto bucket_of = [](uint32_t entry) {
        return ((entry & 0xF0u) == 0u) ? 1 : (((entry & 0x0Fu) == 0u) ? 2 : 0);
    };
    if (tid < 3) s_bkt[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n_unique; i += k_pf_u8_nt) atomicAdd(&s_bkt[bucket_of(u_list[i])], 1u);
    __syncthreads();
    const int n_both = static_cast<int>(s_bkt[0]);
    const int n_lo = static_cast<int>(s_bkt[1]);
    const int n_hi = static_cast<int>(s_bkt[2]);
    if (n_lo + n_hi < 2 * b_per_sub) return n_unique;

    uint32_t* const tmp = bitmap;
    // Warp-0 ballot scatter preserves deterministic block-ID order inside each half-CTA bucket.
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
    for (int i = tid; i < n_unique; i += k_pf_u8_nt) {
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

template <bool CompactWave>
__device__ __forceinline__ int resolve_grouped_tok_u8(
    int tile, int row, int n_u_tiles, int n_unique, int blocks_per_tile, int cr_shift, int cr_mask,
    int min_tail, int max_kv_end, int pos0, int qi_base, int n_q, int kv_len,
    const uint32_t* __restrict__ u_list, const uint32_t* __restrict__ sblk_to_slot,
    uint32_t wave_tag, uint32_t& qmask_out) {
    if constexpr (!CompactWave) {
        (void)sblk_to_slot;
        (void)wave_tag;
    }
    if (tile < n_u_tiles) {
        const int u_idx = tile * blocks_per_tile + (row >> cr_shift);
        if (u_idx < n_unique) {
            const uint32_t entry = u_list[u_idx];
            const int raw_tok = (static_cast<int>(entry >> 8) << cr_shift) | (row & cr_mask);
            qmask_out = entry & 0xFFu;
            if constexpr (CompactWave) {
                const uint32_t tag = __ldg(&sblk_to_slot[raw_tok >> 4]);
                return (static_cast<int>(tag & 0xFFFFFu) << 4) | (raw_tok & 15);
            } else {
                return raw_tok;
            }
        }
        qmask_out = 0u;
        return -1;
    }
    const int tok = min_tail + (tile - n_u_tiles) * k_pf_u8_kv_tile + row;
    uint32_t qm = 0u;
    if (tok < max_kv_end) {
#pragma unroll
        for (int w = 0; w < k_pf_u8_nw; ++w) {
            if (w < n_q) {
                const int kv_w = min(pos0 + qi_base + w + 1, kv_len);
                const int ts_w = kv_w & ~cr_mask;
                if (tok >= ts_w && tok < kv_w) qm |= (1u << w);
            }
        }
    }
    if (qm == 0u) {
        qmask_out = 0u;
        return -1;
    }
    if constexpr (CompactWave) {
        const uint32_t tag = __ldg(&sblk_to_slot[tok >> 4]);
        if ((tag & 0xFFF00000u) != wave_tag) {
            qmask_out = 0u;
            return -1;
        }
        qmask_out = qm;
        return (static_cast<int>(tag & 0xFFFFFu) << 4) | (tok & 15);
    } else {
        qmask_out = qm;
        return tok;
    }
}

template <class Tag, bool IsV, class ResolveFn>
__device__ __forceinline__ void stage_grouped_seal_tile(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tile,
    int boundary, const uint16_t* __restrict__ lut, int warp, int lane, ResolveFn&& resolve_row) {
    int cached_bi = -1;
    float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_base = warp * 4;
    for (int r = 0; r < 4; ++r) {
        uint32_t qm_dummy = 0u;
        const int tok = resolve_row(tile, row_base + r, qm_dummy);
        (void)qm_dummy;
        if (tok >= 0) {
            load_seal_single_to_smem<Tag, IsV>(dst, row_base + r, cache, aux_cache, sink, win,
                                               kv_heads, g, tok, boundary, lut, lane, cached_bi,
                                               mu0, mu1);
        } else {
            store_swizzled_zero_row(dst, row_base + r, lane);
        }
    }
}

template <bool RotateQOut>
__device__ __forceinline__ void merge_or_store_wave_row(
    float (&o0)[4], float (&o1)[4], float m_cur, float l_cur, bool is_first_wave,
    bool is_last_wave, std::size_t acc_idx, float* __restrict__ acc_m, float* __restrict__ acc_l,
    float* __restrict__ acc_o, const uint16_t* __restrict__ gate_ptr,
    uint16_t* __restrict__ out_ptr, int lane) {
    if (is_first_wave && is_last_wave) {
        const float inv_l = l_cur > 0.0f ? __fdividef(1.0f, l_cur) : 0.0f;
        gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        return;
    }
    float* const ao = acc_o + acc_idx * k_gqa_d;
    if (is_first_wave) {
        if (lane == 0) {
            acc_m[acc_idx] = m_cur;
            acc_l[acc_idx] = l_cur;
        }
        *reinterpret_cast<float4*>(ao + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(ao + 128 + 4 * lane) = make_float4(o1[0], o1[1], o1[2], o1[3]);
        return;
    }
    if (!is_last_wave && m_cur == -INFINITY) return;
    const float m_prev = acc_m[acc_idx];
    const float l_prev = acc_l[acc_idx];
    const float m_new = fmaxf(m_prev, m_cur);
    const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
    const float a_prev = (m_prev == -INFINITY) ? 0.0f : ex2_approx_ftz(m_prev - m_ref);
    const float a_cur = (m_cur == -INFINITY) ? 0.0f : ex2_approx_ftz(m_cur - m_ref);
    const float l_new = fmaf(l_prev, a_prev, l_cur * a_cur);
    const float4 p0 = *reinterpret_cast<const float4*>(ao + 4 * lane);
    const float4 p1 = *reinterpret_cast<const float4*>(ao + 128 + 4 * lane);
    o0[0] = fmaf(p0.x, a_prev, o0[0] * a_cur);
    o0[1] = fmaf(p0.y, a_prev, o0[1] * a_cur);
    o0[2] = fmaf(p0.z, a_prev, o0[2] * a_cur);
    o0[3] = fmaf(p0.w, a_prev, o0[3] * a_cur);
    o1[0] = fmaf(p1.x, a_prev, o1[0] * a_cur);
    o1[1] = fmaf(p1.y, a_prev, o1[1] * a_cur);
    o1[2] = fmaf(p1.z, a_prev, o1[2] * a_cur);
    o1[3] = fmaf(p1.w, a_prev, o1[3] * a_cur);
    if (!is_last_wave) {
        if (lane == 0) {
            acc_m[acc_idx] = m_new;
            acc_l[acc_idx] = l_new;
        }
        *reinterpret_cast<float4*>(ao + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(ao + 128 + 4 * lane) = make_float4(o1[0], o1[1], o1[2], o1[3]);
        return;
    }
    const float inv_l = l_new > 0.0f ? __fdividef(1.0f, l_new) : 0.0f;
    gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool MultiWave = false>
__global__ void __launch_bounds__(k_pf_nt, Tag::k_is_seal ? 1 : 2)
gqa_prefill_dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                            int gate_head_stride, int gate_row_stride,
                            const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                            const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                            const void* __restrict__ v_sink, const void* __restrict__ k_win,
                            const void* __restrict__ v_win, int q_heads, int kv_heads,
                            int dense_tokens, int pos0, int kv_len, float scale_log2e,
                            uint16_t* __restrict__ out, int k_start = 0, int wave_idx = 0,
                            int num_waves = 1, float* __restrict__ acc_m = nullptr,
                            float* __restrict__ acc_l = nullptr,
                            float* __restrict__ acc_o = nullptr) {
    using S = GqaDenseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int rows = dense_tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_pf_br;
    const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
    const int k_base = MultiWave ? k_start : 0;
    const int global_cta_end = min(pos0 + row_hi / gqa + 1, k_base + kv_len);
    const int kv_cta_end = MultiWave ? max(0, global_cta_end - k_base) : global_cta_end;
    const bool is_first_wave = !MultiWave || (wave_idx == 0);
    const bool is_last_wave = !MultiWave || (wave_idx + 1 == num_waves);
    if constexpr (MultiWave) {
        if (kv_cta_end == 0 && !is_first_wave && !is_last_wave) return;
    } else {
        (void)k_start;
        (void)wave_idx;
        (void)num_waves;
        (void)acc_m;
        (void)acc_l;
        (void)acc_o;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if (!MultiWave || kv_cta_end > 0) {
        if constexpr (Tag::k_is_seal) {
            fill_seal_lut<2>(s_lut, tid, k_pf_nt);
            __syncthreads();
        }
        if constexpr (RotateQOut) {
            for (int rr = 0; rr < 16; ++rr) {
                const int r = warp * 16 + rr;
                const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
                const int t = row_idx / gqa;
                const int h = g * gqa + (row_idx - t * gqa);
                const std::size_t q_off = (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
                stage_seal_q_row(s_q, r, q + q_off, lane);
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int u = 0; u < (k_pf_br * k_pf_dch) / k_pf_nt; ++u) {
                const int id = tid + u * k_pf_nt;
                const int r = id >> 5;
                const int c = id & 31;
                const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
                const int t = row_idx / gqa;
                const int h = g * gqa + (row_idx - t * gqa);
                cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, c),
                           q + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d + c * 8);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int qpos_cta_min = pos0 + r0 / gqa;
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;

    int qpos[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
        qpos[r] = pos0 + row_idx / gqa;
    }

    float o[k_gqa_d / 8][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

#pragma unroll 1
    for (int j0 = 0; j0 < kv_cta_end; j0 += k_pf_bc) {
        stage_dense_kv_tile<Tag, false>(s_kv, k_cache, aux_cache, k_sink, k_win, kv_heads, g, j0,
                                        kv_cta_end, boundary, s_lut, tid, warp, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncthreads();

        float sc[k_pf_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q + swizzle_chunk<k_pf_dch>(warp * 16 + (lane & 15),
                                                          kk * 2 + (lane >> 4)));
            uint32_t kb[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_pf_dch>(
                                               np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
            }
        }
        __syncthreads();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }

        float rmax[2] = {m[0], m[1]};
        const bool need_mask =
            (k_base + j0 + k_pf_bc - 1 > qpos_cta_min) || (j0 + k_pf_bc > kv_len);
        if (!need_mask) {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sc[nt][e] * scale_log2e;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e >> 1;
                    const int local_k = j0 + nt * 8 + t4 * 2 + (e & 1);
                    const bool ok = (k_base + local_k <= qpos[r]) && (local_k < kv_len);
                    const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[r] = fmaxf(rmax[r], x);
                }
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[k_pf_bc / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
            const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
            const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
            const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
            const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
            const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
            const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
            const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
            const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_gqa_d / 16; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, s_kv + swizzle_chunk<k_pf_dch>(
                                   kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   dp * 2 + (lane >> 4)));
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    float inv_l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        if constexpr (!MultiWave) {
            inv_l[r] = l[r] > 0.0f ? __fdividef(1.0f, l[r]) : 0.0f;
        }
    }
    if constexpr (MultiWave) (void)inv_l;

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
        }
        __syncwarp();
        for (int rr = 0; rr < 8; ++rr) {
            const int row_idx = r0 + warp * 16 + r * 8 + rr;
            if (row_idx >= rows) break;
            const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 4 * lane);
            const float4 f1 =
                *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const std::size_t qh_idx = static_cast<std::size_t>(t) * q_heads + h;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                       static_cast<std::size_t>(h) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + qh_idx * k_gqa_d;
            if constexpr (!MultiWave) {
                const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
                gqa_store_out<RotateQOut>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
            } else {
                const float m_row = __shfl_sync(0xFFFFFFFFu, m[r], rr * 4);
                const float l_row = __shfl_sync(0xFFFFFFFFu, l[r], rr * 4);
                merge_or_store_wave_row<RotateQOut>(o0, o1, m_row, l_row, is_first_wave,
                                                    is_last_wave, qh_idx, acc_m, acc_l, acc_o,
                                                    gate_ptr, out_ptr, lane);
            }
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, 2)
gqa_prefill_sparse_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                             int gate_head_stride, int gate_row_stride,
                             const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                             const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                             const void* __restrict__ v_sink, const void* __restrict__ k_win,
                             const void* __restrict__ v_win, int q_heads, int kv_heads,
                             int qi_offset, int pos0, int kv_len,
                             const int32_t* __restrict__ selected_blocks, int top_blocks,
                             int compress_ratio, float scale_log2e, uint16_t* __restrict__ out) {
    using S = GqaSparseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int qi = qi_offset + static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_tok = reinterpret_cast<int*>(smc + S::k_tok_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if constexpr (Tag::k_is_seal) {
        fill_seal_lut<2>(s_lut, tid, k_pf_nt);
        __syncthreads();
    }

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_pf_nw + warp;
        const int q_local = qg * 8 + r;
        if (q_local < gqa) {
            const int hq = g * gqa + q_local;
            const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            if constexpr (RotateQOut) {
                stage_seal_q_row(s_q, r, q + q_off, lane);
            } else {
                cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, lane), q + q_off + lane * 8);
            }
        } else {
            store_swizzled_zero_row(s_q, r, lane);
        }
    }
    if constexpr (!RotateQOut) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;
    const int n_pool_blocks = kv_end / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = kv_end - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = sel_tokens + tail_len;

    uint16_t* const s_kv_w = s_kv + warp * 16 * k_gqa_d;
    int* const s_tok_w = s_tok + warp * 16;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int slot_base = warp * 16; slot_base < total_slots; slot_base += k_pf_nw * 16) {
        if (lane < 16) {
            const int slot = slot_base + lane;
            int tok = -1;
            if (slot < total_slots) {
                if (slot < sel_tokens) {
                    const int b_ord = slot / compress_ratio;
                    const int b_rem = slot - b_ord * compress_ratio;
                    const int blk =
                        selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                    tok = (blk >= 0 && blk < n_pool_blocks) ? (blk * compress_ratio + b_rem) : -1;
                } else {
                    tok = tail_start + (slot - sel_tokens);
                }
            }
            s_tok_w[lane] = tok;
        }
        __syncwarp();

        stage_sparse_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                         kv_heads, g, boundary, s_lut, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncwarp();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t ka[4];
            ldmatrix_x4(ka, s_kv_w + swizzle_chunk<k_pf_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, s_q + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
        }
        __syncwarp();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, s_lut, lane);
        }

        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        gqa_sparse_softmax_tile(s, s_tok_w[gid] >= 0, s_tok_w[gid + 8] >= 0, scale_log2e, m0, m1,
                                l0, l1, o, pb0, pb1);

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, s_lut, lane);
        }
        __syncwarp();

#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, s_kv_w + swizzle_chunk<k_pf_dch>((lane & 7) + ((lane >> 4) << 3),
                                                     dt * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
        }
        __syncwarp();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(s_q);
    auto* const s_l = s_m + k_pf_nw * 8;
    auto* const s_o = reinterpret_cast<float*>(s_kv);
    if (gid == 0) {
        s_m[warp * 8 + t4 * 2 + 0] = m0;
        s_m[warp * 8 + t4 * 2 + 1] = m1;
        s_l[warp * 8 + t4 * 2 + 0] = l0;
        s_l[warp * 8 + t4 * 2 + 1] = l1;
    }
    float* const s_o_w = s_o + warp * 8 * k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid] = o[dt][0];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid] = o[dt][1];
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid + 8] = o[dt][2];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int r = warp * 2 + sub;
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) continue;

        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) m_all = fmaxf(m_all, s_m[w * 8 + r]);

        float l_all = 0.0f;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) {
            const float mw = s_m[w * 8 + r];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            l_all += s_l[w * 8 + r] * aw;
            const float* const pw = s_o + (w * 8 + r) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            o0[0] = fmaf(aw, f0.x, o0[0]);
            o0[1] = fmaf(aw, f0.y, o0[1]);
            o0[2] = fmaf(aw, f0.z, o0[2]);
            o0[3] = fmaf(aw, f0.w, o0[3]);
            o1[0] = fmaf(aw, f1.x, o1[0]);
            o1[1] = fmaf(aw, f1.y, o1[1]);
            o1[2] = fmaf(aw, f1.z, o1[2]);
            o1[3] = fmaf(aw, f1.w, o1[3]);
        }

        const float inv_l = l_all > 0.0f ? __fdividef(1.0f, l_all) : 0.0f;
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
}

template <int Bi, bool CompactWave>
__device__ __forceinline__ int load_fast4_sub(const int32_t* __restrict__ sel_row, int b_ord,
                                              int top_blocks, int n_pool_blocks, int tail_start,
                                              int tail_len, uint32_t& vmask,
                                              const uint32_t* __restrict__ sblk_to_slot,
                                              uint32_t wave_tag) {
    if (b_ord < top_blocks) {
        const int blk = __ldg(&sel_row[b_ord]);
        if (blk >= 0 && blk < n_pool_blocks) {
            if constexpr (!CompactWave) {
                vmask |= 0xFu << (Bi * 4);
                return blk * 4;
            } else {
                const uint32_t tag = __ldg(&sblk_to_slot[blk >> 2]);
                if ((tag & 0xFFF00000u) == wave_tag) {
                    vmask |= 0xFu << (Bi * 4);
                    return (static_cast<int>(tag & 0xFFFFFu) << 4) | ((blk & 3) << 2);
                }
            }
        }
    } else if (b_ord == top_blocks && tail_len > 0) {
        if constexpr (!CompactWave) {
            vmask |= ((1u << tail_len) - 1u) << (Bi * 4);
            return tail_start;
        } else {
            const uint32_t tag = __ldg(&sblk_to_slot[tail_start >> 4]);
            if ((tag & 0xFFF00000u) == wave_tag) {
                vmask |= ((1u << tail_len) - 1u) << (Bi * 4);
                return (static_cast<int>(tag & 0xFFFFFu) << 4) | (tail_start & 15);
            }
        }
    }
    return 0;
}

template <bool CompactWave = false>
__device__ __forceinline__ uint32_t load_fast4_tile(
    const int32_t* __restrict__ sel_row, int tile, int top_blocks, int n_pool_blocks,
    int tail_start, int tail_len, int4& tok_base,
    const uint32_t* __restrict__ sblk_to_slot = nullptr, uint32_t wave_tag = 0u) {
    if constexpr (!CompactWave) {
        (void)sblk_to_slot;
        (void)wave_tag;
    }
    uint32_t vmask = 0u;
    const int b0 = tile * 4;
    tok_base.x = load_fast4_sub<0, CompactWave>(sel_row, b0 + 0, top_blocks, n_pool_blocks,
                                                tail_start, tail_len, vmask, sblk_to_slot, wave_tag);
    tok_base.y = load_fast4_sub<1, CompactWave>(sel_row, b0 + 1, top_blocks, n_pool_blocks,
                                                tail_start, tail_len, vmask, sblk_to_slot, wave_tag);
    tok_base.z = load_fast4_sub<2, CompactWave>(sel_row, b0 + 2, top_blocks, n_pool_blocks,
                                                tail_start, tail_len, vmask, sblk_to_slot, wave_tag);
    tok_base.w = load_fast4_sub<3, CompactWave>(sel_row, b0 + 3, top_blocks, n_pool_blocks,
                                                tail_start, tail_len, vmask, sblk_to_slot, wave_tag);
    return vmask;
}

template <int Bi>
__device__ __forceinline__ void issue_fast4_sub(uint32_t dst_addr,
                                                const uint16_t* __restrict__ cache,
                                                const uint16_t* __restrict__ g_lane,
                                                std::size_t row_stride, int tb, uint32_t vmask,
                                                int lane) {
    const uint16_t* const base_ptr = g_lane + static_cast<std::size_t>(tb) * row_stride;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int row = Bi * 4 + sub;
        const bool ok = ((vmask >> row) & 1u) != 0u;
        const uint16_t* const src =
            ok ? (base_ptr + static_cast<std::size_t>(sub) * row_stride) : cache;
        cp_async16(dst_addr + static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(row, lane) << 1), src,
                   ok ? 16 : 0);
    }
}

__device__ __forceinline__ void issue_fast4_kv(
    uint32_t dst_addr, const uint16_t* __restrict__ cache, int4 tok_base,
    uint32_t vmask, int kv_heads, int g, int lane) {
    const std::size_t row_stride = static_cast<std::size_t>(kv_heads) * k_gqa_d;
    const uint16_t* const g_lane = cache + static_cast<std::size_t>(g) * k_gqa_d + lane * 8;
    issue_fast4_sub<0>(dst_addr, cache, g_lane, row_stride, tok_base.x, vmask, lane);
    issue_fast4_sub<1>(dst_addr, cache, g_lane, row_stride, tok_base.y, vmask, lane);
    issue_fast4_sub<2>(dst_addr, cache, g_lane, row_stride, tok_base.z, vmask, lane);
    issue_fast4_sub<3>(dst_addr, cache, g_lane, row_stride, tok_base.w, vmask, lane);
    cp_async_commit();
}

template <bool CompactWave = false>
__device__ __forceinline__ uint32_t load_general_tile(
    const int32_t* __restrict__ sel_row, int tile, int total_slots, int sel_tokens,
    int compress_ratio, int n_pool_blocks, int tail_start, int lane, int& my_tok,
    const uint32_t* __restrict__ sblk_to_slot = nullptr, uint32_t wave_tag = 0u) {
    if constexpr (!CompactWave) {
        (void)sblk_to_slot;
        (void)wave_tag;
    }
    int tok = -1;
    if (lane < 16) {
        const int slot = tile * 16 + lane;
        if (slot < total_slots) {
            if (slot < sel_tokens) {
                const int b_ord = slot / compress_ratio;
                const int b_rem = slot - b_ord * compress_ratio;
                const int blk = __ldg(&sel_row[b_ord]);
                tok = (blk >= 0 && blk < n_pool_blocks) ? (blk * compress_ratio + b_rem) : -1;
            } else {
                tok = tail_start + (slot - sel_tokens);
            }
            if constexpr (CompactWave) {
                if (tok >= 0) {
                    const uint32_t tag = __ldg(&sblk_to_slot[tok >> 4]);
                    tok = ((tag & 0xFFF00000u) == wave_tag)
                              ? ((static_cast<int>(tag & 0xFFFFFu) << 4) | (tok & 15))
                              : -1;
                }
            }
        }
    }
    my_tok = tok;
    return __ballot_sync(0xFFFFFFFFu, tok >= 0);
}

__device__ __forceinline__ void issue_general_kv(
    uint32_t dst_addr, const uint16_t* __restrict__ cache, int my_tok, int kv_heads, int g,
    int lane) {
    const std::size_t row_stride = static_cast<std::size_t>(kv_heads) * k_gqa_d;
    const uint16_t* const g_lane = cache + static_cast<std::size_t>(g) * k_gqa_d + lane * 8;
#pragma unroll
    for (int row = 0; row < 16; ++row) {
        const int tok = __shfl_sync(0xFFFFFFFFu, my_tok, row);
        const bool ok = tok >= 0;
        const uint16_t* const src =
            ok ? (g_lane + static_cast<std::size_t>(tok) * row_stride) : cache;
        cp_async16(dst_addr + static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(row, lane) << 1), src,
                   ok ? 16 : 0);
    }
    cp_async_commit();
}

template <bool RotateQOut, bool FastR4, bool CompactWave = false>
__global__ void __launch_bounds__(32, 8)
gqa_prefill_sparse_tc_bf16_1w_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, int q_heads, int kv_heads, int qi_offset, int pos0,
    int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks, int compress_ratio,
    float scale_log2e, uint16_t* __restrict__ out,
    const uint32_t* __restrict__ sblk_to_slot = nullptr,
    const int32_t* __restrict__ union_count = nullptr, int wave_idx = 0, int wave_blocks = 0,
    float* __restrict__ acc_m = nullptr, float* __restrict__ acc_l = nullptr,
    float* __restrict__ acc_o = nullptr) {
    using S = GqaSparse1wSmem;
    extern __shared__ __align__(128) char smc[];

    bool is_first_wave = true;
    bool is_last_wave = true;
    uint32_t wave_tag = 0u;
    if constexpr (CompactWave) {
        const int u = *union_count;
        const int wave_base = wave_idx * wave_blocks;
        if (wave_idx > 0 && wave_base >= u) return;
        is_first_wave = (wave_idx == 0);
        is_last_wave = (wave_base + wave_blocks >= u);
        wave_tag = static_cast<uint32_t>(wave_idx + 1) << 20;
    } else {
        (void)sblk_to_slot;
        (void)union_count;
        (void)wave_idx;
        (void)wave_blocks;
        (void)acc_m;
        (void)acc_l;
        (void)acc_o;
    }

    const int lane = static_cast<int>(threadIdx.x);
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int local_qi = static_cast<int>(blockIdx.x);
    const int qi = qi_offset + local_qi;
    const int g = static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);
    const uint32_t sq_addr = smem_addr(s_q);
    const uint32_t sk_addr = smem_addr(s_k);
    const uint32_t sv_addr = smem_addr(s_v);

    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    int n_pool_blocks = 0;
    int tail_start = 0;
    int tail_len = 0;
    int sel_tokens = 0;
    if constexpr (FastR4) {
        (void)compress_ratio;
        n_pool_blocks = kv_end >> 2;
        tail_start = n_pool_blocks << 2;
        tail_len = kv_end & 3;
        sel_tokens = top_blocks << 2;
    } else {
        n_pool_blocks = kv_end / compress_ratio;
        tail_start = n_pool_blocks * compress_ratio;
        tail_len = kv_end - tail_start;
        sel_tokens = top_blocks * compress_ratio;
    }
    const int total_slots = sel_tokens + tail_len;
    const int n_tiles = (total_slots + 15) >> 4;
    const int32_t* const sel_row = selected_blocks + static_cast<std::size_t>(qi) * top_blocks;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    int tile = 0;
    int4 tok_base = make_int4(0, 0, 0, 0);
    int my_tok = -1;
    uint32_t vmask = 0u;
    while (tile < n_tiles) {
        if constexpr (FastR4) {
            (void)my_tok;
            vmask = load_fast4_tile<CompactWave>(sel_row, tile, top_blocks, n_pool_blocks,
                                                 tail_start, tail_len, tok_base, sblk_to_slot,
                                                 wave_tag);
        } else {
            (void)tok_base;
            vmask = load_general_tile<CompactWave>(sel_row, tile, total_slots, sel_tokens,
                                                   compress_ratio, n_pool_blocks, tail_start, lane,
                                                   my_tok, sblk_to_slot, wave_tag);
        }
        if (!CompactWave || vmask != 0u) break;
        ++tile;
    }

    if (tile < n_tiles) {
        if constexpr (RotateQOut) {
            for (int r = 0; r < 8; ++r) {
                const int q_local = qg * 8 + r;
                if (q_local < gqa) {
                    const int hq = g * gqa + q_local;
                    const std::size_t q_off =
                        (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                    stage_seal_q_row(s_q, r, q + q_off, lane);
                } else {
                    store_swizzled_zero_row(s_q, r, lane);
                }
            }
            __syncwarp();
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int q_local = qg * 8 + r;
                const bool ok = (q_local < gqa);
                const int hq = g * gqa + (ok ? q_local : 0);
                const uint16_t* const src =
                    ok ? (q + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d + lane * 8)
                       : q;
                cp_async16(sq_addr + static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(r, lane) << 1),
                           src, ok ? 16 : 0);
            }
            cp_async_commit();
        }

        if constexpr (FastR4) {
            issue_fast4_kv(sk_addr, k_cache, tok_base, vmask, kv_heads, g, lane);
        } else {
            issue_general_kv(sk_addr, k_cache, my_tok, kv_heads, g, lane);
        }

        const int qk_k_row = lane & 15;
        const int qk_k_c = lane >> 4;
        const int qk_q_row = lane & 7;
        const int qk_q_c = (lane >> 3) & 1;
        const int pv_v_row = (lane & 7) + ((lane >> 4) << 3);
        const int pv_v_c = (lane >> 3) & 1;

#pragma unroll 1
        while (tile < n_tiles) {
            if constexpr (FastR4) {
                issue_fast4_kv(sv_addr, v_cache, tok_base, vmask, kv_heads, g, lane);
            } else {
                issue_general_kv(sv_addr, v_cache, my_tok, kv_heads, g, lane);
            }
            cp_async_wait<1>();
            __syncwarp();

            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
                uint32_t ka[4];
                ldmatrix_x4(ka, sk_addr + static_cast<uint32_t>(
                                              swizzle_chunk<k_pf_dch>(qk_k_row, kk * 2 + qk_k_c)
                                              << 1));
                uint32_t qb[2];
                ldmatrix_x2(qb, sq_addr + static_cast<uint32_t>(
                                              swizzle_chunk<k_pf_dch>(qk_q_row, kk * 2 + qk_q_c)
                                              << 1));
                mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
            }

            const bool v0 = ((vmask >> gid) & 1u) != 0u;
            const bool v1 = ((vmask >> (gid + 8)) & 1u) != 0u;
            s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
            s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
            s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
            s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

            float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
            float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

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

            const float p0 = ex2_approx_ftz(s[0] - mref0);
            const float p1 = ex2_approx_ftz(s[1] - mref1);
            const float p2 = ex2_approx_ftz(s[2] - mref0);
            const float p3 = ex2_approx_ftz(s[3] - mref1);
            l0 += p0 + p2;
            l1 += p1 + p3;
            const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0, p1));
            const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2, p3));

            cp_async_wait<0>();
            __syncwarp();

            int next_tile = tile + 1;
            uint32_t next_vmask = 0u;
            while (next_tile < n_tiles) {
                if constexpr (FastR4) {
                    next_vmask = load_fast4_tile<CompactWave>(sel_row, next_tile, top_blocks,
                                                              n_pool_blocks, tail_start, tail_len,
                                                              tok_base, sblk_to_slot, wave_tag);
                } else {
                    next_vmask = load_general_tile<CompactWave>(
                        sel_row, next_tile, total_slots, sel_tokens, compress_ratio, n_pool_blocks,
                        tail_start, lane, my_tok, sblk_to_slot, wave_tag);
                }
                if (!CompactWave || next_vmask != 0u) break;
                ++next_tile;
            }
            if (next_tile < n_tiles) {
                if constexpr (FastR4) {
                    issue_fast4_kv(sk_addr, k_cache, tok_base, next_vmask, kv_heads, g, lane);
                } else {
                    issue_general_kv(sk_addr, k_cache, my_tok, kv_heads, g, lane);
                }
            }

#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                uint32_t va[4];
                ldmatrix_x4_trans(
                    va, sv_addr + static_cast<uint32_t>(
                                      swizzle_chunk<k_pf_dch>(pv_v_row, dt * 2 + pv_v_c) << 1));
                mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
            }
            __syncwarp();
            tile = next_tile;
            vmask = next_vmask;
        }
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    auto* const s_o = reinterpret_cast<float*>(s_k);
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid] = o[dt][0];
        s_o[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid] = o[dt][1];
        s_o[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid + 8] = o[dt][2];
        s_o[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
    }
    __syncwarp();

    const float inv_l0 = (!CompactWave && l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
    const float inv_l1 = (!CompactWave && l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
    if constexpr (CompactWave) {
        (void)inv_l0;
        (void)inv_l1;
    }

    for (int r = 0; r < 8; ++r) {
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) break;
        const float* const row_o = s_o + r * k_gqa_d;
        const float4 f0 = *reinterpret_cast<const float4*>(row_o + 4 * lane);
        const float4 f1 = *reinterpret_cast<const float4*>(row_o + 128 + 4 * lane);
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
        if constexpr (!CompactWave) {
            const float inv_l = __shfl_sync(0xFFFFFFFFu, (r & 1) ? inv_l1 : inv_l0, r >> 1);
            gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        } else {
            const float m_cur = __shfl_sync(0xFFFFFFFFu, (r & 1) ? m1 : m0, r >> 1);
            const float l_cur = __shfl_sync(0xFFFFFFFFu, (r & 1) ? l1 : l0, r >> 1);
            const std::size_t acc_idx = static_cast<std::size_t>(local_qi) * q_heads + hq;
            merge_or_store_wave_row<RotateQOut>(o0, o1, m_cur, l_cur, is_first_wave, is_last_wave,
                                                acc_idx, acc_m, acc_l, acc_o, gate_ptr, out_ptr,
                                                lane);
        }
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool CompactWave = false>
__global__ void __launch_bounds__(k_pf_nt, 2)
gqa_prefill_sparse_grouped_tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int q_heads, int kv_heads, int qi_offset, int pos0,
    int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
    const uint32_t* __restrict__ sblk_to_slot = nullptr,
    const int32_t* __restrict__ union_count = nullptr, int wave_idx = 0, int wave_blocks = 0,
    float* __restrict__ acc_m = nullptr, float* __restrict__ acc_l = nullptr,
    float* __restrict__ acc_o = nullptr) {
    using S = GqaSparseGroupedSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    bool is_first_wave = true;
    bool is_last_wave = true;
    uint32_t wave_tag = 0u;
    if constexpr (CompactWave) {
        const int u = *union_count;
        const int wave_base = wave_idx * wave_blocks;
        if (wave_idx > 0 && wave_base >= u) return;
        is_first_wave = (wave_idx == 0);
        is_last_wave = (wave_base + wave_blocks >= u);
        wave_tag = static_cast<uint32_t>(wave_idx + 1) << 20;
    } else {
        (void)sblk_to_slot;
        (void)union_count;
        (void)wave_idx;
        (void)wave_blocks;
        (void)acc_m;
        (void)acc_l;
        (void)acc_o;
        (void)is_first_wave;
        (void)is_last_wave;
        (void)wave_tag;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut<2>(s_lut, tid, k_pf_nt);

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * 4;
    const int n_q = min(4, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_buf_base = reinterpret_cast<uint16_t*>(smc + S::k_buf_off);
    auto* const s_k = s_buf_base;
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int kv_w = (warp < n_q) ? min(pos0 + qi_base + warp + 1, kv_len) : 0;
    const int n_pool_w = kv_w >> cr_shift;

    auto is_valid_blk = [&](int blk) -> bool {
        if (blk < 0 || blk >= n_pool_w) return false;
        if constexpr (CompactWave) {
            const uint32_t tag = __ldg(&sblk_to_slot[(blk << cr_shift) >> 4]);
            return (tag & 0xFFF00000u) == wave_tag;
        } else {
            return true;
        }
    };

    auto* const htbl = reinterpret_cast<uint32_t*>(s_buf_base);
#pragma unroll
    for (int i = tid; i < 4096; i += k_pf_nt) htbl[i] = 0xFFFFFFFFu;
    __syncthreads();

    const int32_t* const sel_row =
        selected_blocks + static_cast<std::size_t>(qi_base + warp) * top_blocks;
    if (warp < n_q) {
        const uint32_t bit = 1u << warp;
        for (int b_ord = lane; b_ord < top_blocks; b_ord += 32) {
            const int blk = __ldg(&sel_row[b_ord]);
            if (!is_valid_blk(blk)) continue;
            const uint32_t tag = static_cast<uint32_t>(blk) << 4;
            uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) >> 20;
            while (true) {
                const uint32_t cur = atomicCAS(&htbl[slot], 0xFFFFFFFFu, tag | bit);
                if (cur == 0xFFFFFFFFu) break;
                if ((cur & ~0xFu) == tag) {
                    atomicOr(&htbl[slot], bit);
                    break;
                }
                slot = (slot + 1u) & 4095u;
            }
        }
    }
    __syncthreads();

    // Ranks follow deterministic row order because atomicCAS hash-slot placement is a race.
    auto union_entry = [&](int b_ord) -> uint32_t {
        const int blk = (warp < n_q && b_ord < top_blocks) ? __ldg(&sel_row[b_ord]) : -1;
        if (!is_valid_blk(blk)) return 0u;
        uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) >> 20;
        while ((htbl[slot] >> 4) != static_cast<uint32_t>(blk)) slot = (slot + 1u) & 4095u;
        return htbl[slot];
    };
    auto is_lowest_sharer = [&](uint32_t qm) -> bool {
        return __popc(qm) >= 2 && (__ffs(static_cast<int>(qm)) - 1 == warp);
    };
    const uint32_t only_this_query = 1u << warp;

    uint32_t n_shared = 0u;
    uint32_t n_single = 0u;
    for (int b_ord = lane; b_ord < top_blocks; b_ord += 32) {
        const uint32_t qm = union_entry(b_ord) & 0xFu;
        n_shared += is_lowest_sharer(qm) ? 1u : 0u;
        n_single += (qm == only_this_query) ? 1u : 0u;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        n_shared += __shfl_xor_sync(0xFFFFFFFFu, n_shared, off);
        n_single += __shfl_xor_sync(0xFFFFFFFFu, n_single, off);
    }
    if (lane == 0) {
        s_bkt[warp] = n_shared;
        s_bkt[4 + warp] = n_single;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t c = s_bkt[b];
            s_bkt[b] = acc;
            acc += c;
        }
        s_bkt[8] = acc;
    }
    __syncthreads();

    const int n_unique = static_cast<int>(s_bkt[8]);
    uint32_t pos_shared = s_bkt[warp];
    uint32_t pos_single = s_bkt[4 + warp];
    for (int base = 0; base < top_blocks; base += 32) {
        const uint32_t val = union_entry(base + lane);
        const bool is_shared = is_lowest_sharer(val & 0xFu);
        const bool is_single = (val & 0xFu) == only_this_query;
        const uint32_t bal_shared = __ballot_sync(0xFFFFFFFFu, is_shared);
        const uint32_t bal_single = __ballot_sync(0xFFFFFFFFu, is_single);
        const uint32_t lower_lanes = (1u << lane) - 1u;
        if (is_shared) u_list[pos_shared + __popc(bal_shared & lower_lanes)] = val;
        if (is_single) u_list[pos_single + __popc(bal_single & lower_lanes)] = val;
        pos_shared += static_cast<uint32_t>(__popc(bal_shared));
        pos_single += static_cast<uint32_t>(__popc(bal_single));
    }
    __syncthreads();

    // Stage Q in s_buf_base then hoist to registers (32 regs/thread) to free s_buf_base for K/V.
    {
        uint16_t* const s_q_stage = s_k;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa) {
                const int qi = qi_base + warp;
                const int hq = g * gqa + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                if constexpr (RotateQOut) {
                    stage_seal_q_row(s_q_stage, row, q + q_off, lane);
                } else {
                    cp_async16(s_q_stage + swizzle_chunk<k_pf_dch>(row, lane), q + q_off + lane * 8);
                }
            } else {
                store_swizzled_zero_row(s_q_stage, row, lane);
            }
        }
        if constexpr (!RotateQOut) {
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncwarp();
    }

    uint32_t qb[k_pf_dch / 2][2];
    {
        const uint16_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            ldmatrix_x2(qb[kk],
                        s_q_w + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        }
    }
    __syncthreads();

    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;
    if constexpr (!Tag::k_is_seal) {
        (void)aux_cache;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
    }

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = 16 >> cr_shift;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int total_tiles = n_u_tiles + ((max_kv_end - min_tail + 15) >> 4);

    auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
        return resolve_grouped_tok<CompactWave>(tile, row, n_u_tiles, n_unique, blocks_per_tile,
                                                cr_shift, cr_mask, min_tail, max_kv_end, pos0,
                                                qi_base, n_q, kv_len, u_list, sblk_to_slot,
                                                wave_tag, qm);
    };

    auto tile_row_mask = [&](int tile) -> uint32_t {
        uint32_t qm_lane = 0u;
        if (lane < 16) (void)resolve_row(tile, lane, qm_lane);
        return __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
    };

    const int ka_row = lane & 15;
    const int ka_c_lo = lane >> 4;
    const int va_row = (lane & 7) + ((lane >> 4) << 3);
    const int va_c_lo = (lane >> 3) & 1;

    auto compute_qk_softmax = [&](const uint16_t* k_smem, uint32_t my_row_mask, uint32_t& pb0,
                                  uint32_t& pb1) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t ka[4];
        ldmatrix_x4(ka, k_smem + swizzle_chunk<k_pf_dch>(ka_row, ka_c_lo));
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t ka_nxt[4];
            if (kk + 1 < k_pf_dch / 2) {
                ldmatrix_x4(ka_nxt,
                            k_smem + swizzle_chunk<k_pf_dch>(ka_row, (kk + 1) * 2 + ka_c_lo));
            }
            if ((kk & 1) == 0) mma_m16n8k16_bf16(s0, ka, qb[kk][0], qb[kk][1]);
            else mma_m16n8k16_bf16(s1, ka, qb[kk][0], qb[kk][1]);
            if (kk + 1 < k_pf_dch / 2) {
                ka[0] = ka_nxt[0];
                ka[1] = ka_nxt[1];
                ka[2] = ka_nxt[2];
                ka[3] = ka_nxt[3];
            }
        }
        float s[4] = {s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]};
        const bool v0 = ((my_row_mask >> gid) & 1u) != 0u;
        const bool v1 = ((my_row_mask >> (gid + 8)) & 1u) != 0u;
        gqa_sparse_softmax_tile(s, v0, v1, scale_log2e, m0, m1, l0, l1, o, pb0, pb1);
    };

    auto compute_pv = [&](const uint16_t* v_smem, uint32_t pb0, uint32_t pb1) {
        uint32_t va[4];
        ldmatrix_x4_trans(va, v_smem + swizzle_chunk<k_pf_dch>(va_row, va_c_lo));
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va_nxt[4];
            if (dt + 1 < k_gqa_d / 16) {
                ldmatrix_x4_trans(va_nxt,
                                  v_smem + swizzle_chunk<k_pf_dch>(va_row, (dt + 1) * 2 + va_c_lo));
            }
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
            if (dt + 1 < k_gqa_d / 16) {
                va[0] = va_nxt[0];
                va[1] = va_nxt[1];
                va[2] = va_nxt[2];
                va[3] = va_nxt[3];
            }
        }
    };

    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        auto stage_bf16_tile = [&](uint16_t* dst, const void* cache, int tile) {
            const auto* const ptr = static_cast<const uint16_t*>(cache);
            const int row_base = warp * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t qm_dummy = 0u;
                const int tok = resolve_row(tile, row_base + r, qm_dummy);
                (void)qm_dummy;
                const int bytes = tok >= 0 ? 16 : 0;
                const int t_safe = tok >= 0 ? tok : 0;
                const uint16_t* const src =
                    ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
                cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane), src, bytes);
            }
            cp_async_commit();
        };

        if (total_tiles > 0) {
            stage_bf16_tile(s_buf_base, k_cache, 0);
            stage_bf16_tile(s_buf_base + 16 * k_gqa_d, v_cache, 0);
        }
        uint16_t* buf_k = s_buf_base;
        uint16_t* buf_v = s_buf_base + 16 * k_gqa_d;
        uint16_t* buf_nxt = s_buf_base + 32 * k_gqa_d;

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            const bool has_next = (tile + 1 < total_tiles);
            cp_async_wait<1>();
            __syncthreads();

            if (has_next) stage_bf16_tile(buf_nxt, k_cache, tile + 1);

            const uint32_t my_row_mask = tile_row_mask(tile);
            const bool active = (warp < n_q) && (my_row_mask != 0u);

            uint32_t pb0 = 0u;
            uint32_t pb1 = 0u;
            if (active) compute_qk_softmax(buf_k, my_row_mask, pb0, pb1);

            if (has_next) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            if (has_next) stage_bf16_tile(buf_k, v_cache, tile + 1);
            if (active) compute_pv(buf_v, pb0, pb1);

            uint16_t* const old_k = buf_k;
            buf_k = buf_nxt;
            buf_nxt = buf_v;
            buf_v = old_k;
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        auto* const s_v = s_buf_base + 16 * k_gqa_d;
        auto fetch_fp8_pair = [&](const void* cache, int tile, uint4& raw0, uint4& raw1) {
            const auto* const ptr = static_cast<const uint8_t*>(cache);
            const int r0 = tid >> 4;
            const int c = tid & 15;
            uint32_t qm0 = 0u;
            uint32_t qm1 = 0u;
            const int tok0 = resolve_row(tile, r0, qm0);
            const int tok1 = resolve_row(tile, r0 + 8, qm1);
            (void)qm0;
            (void)qm1;
            raw0 = make_uint4(0u, 0u, 0u, 0u);
            raw1 = make_uint4(0u, 0u, 0u, 0u);
            if (tok0 >= 0) {
                raw0 = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(tok0) * kv_heads + g) * k_gqa_d + c * 16));
            }
            if (tok1 >= 0) {
                raw1 = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(tok1) * kv_heads + g) * k_gqa_d + c * 16));
            }
        };
        auto store_fp8_pair = [&](uint16_t* dst, const uint4& r0, const uint4& r1) {
            store_swizzled_fp8x16_as_bf16(dst, tid >> 4, tid & 15, r0);
            store_swizzled_fp8x16_as_bf16(dst, (tid >> 4) + 8, tid & 15, r1);
        };

        if (total_tiles > 0) {
            uint4 rk0;
            uint4 rk1;
            fetch_fp8_pair(k_cache, 0, rk0, rk1);
            store_fp8_pair(s_k, rk0, rk1);
        }

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            __syncthreads();

            uint4 rv0;
            uint4 rv1;
            fetch_fp8_pair(v_cache, tile, rv0, rv1);

            const uint32_t my_row_mask = tile_row_mask(tile);
            const bool active = (warp < n_q) && (my_row_mask != 0u);

            uint32_t pb0 = 0u;
            uint32_t pb1 = 0u;
            if (active) compute_qk_softmax(s_k, my_row_mask, pb0, pb1);

            store_fp8_pair(s_v, rv0, rv1);
            __syncthreads();

            uint4 rk0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 rk1 = make_uint4(0u, 0u, 0u, 0u);
            const bool has_next = (tile + 1 < total_tiles);
            if (has_next) fetch_fp8_pair(k_cache, tile + 1, rk0, rk1);
            if (active) compute_pv(s_v, pb0, pb1);
            if (has_next) store_fp8_pair(s_k, rk0, rk1);
        }
    } else {
        auto* const s_v = s_buf_base + 16 * k_gqa_d;
        if (total_tiles > 0) {
            stage_grouped_seal_tile<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win, kv_heads, g,
                                                0, boundary, s_lut, warp, lane, resolve_row);
        }

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            __syncthreads();

            const uint32_t my_row_mask = tile_row_mask(tile);
            const bool active = (warp < n_q) && (my_row_mask != 0u);

            uint32_t pb0 = 0u;
            uint32_t pb1 = 0u;
            if (active) compute_qk_softmax(s_k, my_row_mask, pb0, pb1);

            stage_grouped_seal_tile<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                               tile, boundary, s_lut, warp, lane, resolve_row);
            __syncthreads();

            if (active) compute_pv(s_v, pb0, pb1);
            if (tile + 1 < total_tiles) {
                stage_grouped_seal_tile<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win,
                                                    kv_heads, g, tile + 1, boundary, s_lut, warp,
                                                    lane, resolve_row);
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
    const int local_qi = qi - qi_offset;
    if constexpr (!CompactWave) {
        (void)m0;
        (void)m1;
        (void)local_qi;
    }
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
        float m_pair[2] = {0.0f, 0.0f};
        if constexpr (CompactWave) {
            m_pair[0] = __shfl_sync(0xFFFFFFFFu, m0, pair);
            m_pair[1] = __shfl_sync(0xFFFFFFFFu, m1, pair);
        } else {
            (void)m_pair;
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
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
            if constexpr (!CompactWave) {
                const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
                gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
            } else {
                const std::size_t acc_idx = static_cast<std::size_t>(local_qi) * q_heads + hq;
                merge_or_store_wave_row<RotateQOut>(o0, o1, m_pair[sub], l_pair[sub], is_first_wave,
                                                    is_last_wave, acc_idx, acc_m, acc_l, acc_o,
                                                    gate_ptr, out_ptr, lane);
            }
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal, bool CompactWave = false>
__global__ void __launch_bounds__(k_pf_u8_nt, 1)
gqa_prefill_sparse_grouped_u8_tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int q_heads, int kv_heads, int qi_offset, int pos0,
    int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
    const uint32_t* __restrict__ sblk_to_slot = nullptr,
    const int32_t* __restrict__ union_count = nullptr, int wave_idx = 0, int wave_blocks = 0,
    float* __restrict__ acc_m = nullptr, float* __restrict__ acc_l = nullptr,
    float* __restrict__ acc_o = nullptr) {
    using S = GqaSparseGroupedU8Smem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    bool is_first_wave = true;
    bool is_last_wave = true;
    uint32_t wave_tag = 0u;
    if constexpr (CompactWave) {
        const int u = *union_count;
        const int wave_base = wave_idx * wave_blocks;
        if (wave_idx > 0 && wave_base >= u) return;
        is_first_wave = (wave_idx == 0);
        is_last_wave = (wave_base + wave_blocks >= u);
        wave_tag = static_cast<uint32_t>(wave_idx + 1) << 20;
    } else {
        (void)sblk_to_slot;
        (void)union_count;
        (void)wave_idx;
        (void)wave_blocks;
        (void)acc_m;
        (void)acc_l;
        (void)acc_o;
        (void)is_first_wave;
        (void)is_last_wave;
        (void)wave_tag;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut<2>(s_lut, tid, k_pf_u8_nt);

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_pf_u8_nw;
    const int n_q = min(k_pf_u8_nw, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_buf_off);
    auto* const s_v = s_k + k_pf_u8_kv_tile * k_gqa_d;
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int n_unique =
        build_sparse_u8_union_list<k_pf_u8_max_bm_blocks, k_pf_u8_max_unique, CompactWave>(
            reinterpret_cast<uint32_t*>(s_k), u_list, s_bkt, selected_blocks, pos0, qi_base, n_q,
            kv_len, top_blocks, cr_shift, tid, warp, lane, sblk_to_slot, wave_tag);

    {
        uint16_t* const s_q_stage = s_k;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa) {
                const int qi = qi_base + warp;
                const int hq = g * gqa + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                if constexpr (RotateQOut) {
                    stage_seal_q_row(s_q_stage, row, q + q_off, lane);
                } else {
                    cp_async16(s_q_stage + swizzle_chunk<k_pf_dch>(row, lane), q + q_off + lane * 8);
                }
            } else {
                store_swizzled_zero_row(s_q_stage, row, lane);
            }
        }
        if constexpr (!RotateQOut) {
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncwarp();
    }

    uint32_t qb[k_pf_dch / 2][2];
    {
        const uint16_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            ldmatrix_x2(qb[kk],
                        s_q_w + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        }
    }
    __syncthreads();

    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;
    if constexpr (!Tag::k_is_seal) {
        (void)aux_cache;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
    }

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_pf_u8_kv_tile >> cr_shift;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int total_tiles = n_u_tiles + ((max_kv_end - min_tail + k_pf_u8_kv_tile - 1) >> 6);

    auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
        return resolve_grouped_tok_u8<CompactWave>(tile, row, n_u_tiles, n_unique, blocks_per_tile,
                                                   cr_shift, cr_mask, min_tail, max_kv_end, pos0,
                                                   qi_base, n_q, kv_len, u_list, sblk_to_slot,
                                                   wave_tag, qm);
    };

    const int ka_row = lane & 15;
    const int ka_c_lo = lane >> 4;
    const int va_row = (lane & 7) + ((lane >> 4) << 3);
    const int va_c_lo = (lane >> 3) & 1;

    auto compute_qk_sub = [&](const uint16_t* k_smem, float (&s)[4]) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t ka[4];
        ldmatrix_x4(ka, k_smem + swizzle_chunk<k_pf_dch>(ka_row, ka_c_lo));
#pragma unroll
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t ka_nxt[4];
            if (kk + 1 < k_pf_dch / 2) {
                ldmatrix_x4(ka_nxt,
                            k_smem + swizzle_chunk<k_pf_dch>(ka_row, (kk + 1) * 2 + ka_c_lo));
            }
            if ((kk & 1) == 0) mma_m16n8k16_bf16(s0, ka, qb[kk][0], qb[kk][1]);
            else mma_m16n8k16_bf16(s1, ka, qb[kk][0], qb[kk][1]);
            if (kk + 1 < k_pf_dch / 2) {
                ka[0] = ka_nxt[0];
                ka[1] = ka_nxt[1];
                ka[2] = ka_nxt[2];
                ka[3] = ka_nxt[3];
            }
        }
        s[0] = s0[0] + s1[0];
        s[1] = s0[1] + s1[1];
        s[2] = s0[2] + s1[2];
        s[3] = s0[3] + s1[3];
    };

    auto compute_qk_softmax_tile64 = [&](const uint16_t* k_base, const uint32_t (&rmask)[4],
                                         uint32_t (&pb0)[4], uint32_t (&pb1)[4]) {
        float sc[4][4];
        float rm0 = m0;
        float rm1 = m1;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (rmask[sub] != 0u) {
                compute_qk_sub(k_base + sub * 16 * k_gqa_d, sc[sub]);
                const bool v0 = ((rmask[sub] >> gid) & 1u) != 0u;
                const bool v1 = ((rmask[sub] >> (gid + 8)) & 1u) != 0u;
                sc[sub][0] = v0 ? (sc[sub][0] * scale_log2e) : -INFINITY;
                sc[sub][1] = v0 ? (sc[sub][1] * scale_log2e) : -INFINITY;
                sc[sub][2] = v1 ? (sc[sub][2] * scale_log2e) : -INFINITY;
                sc[sub][3] = v1 ? (sc[sub][3] * scale_log2e) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(sc[sub][0], sc[sub][2]));
                rm1 = fmaxf(rm1, fmaxf(sc[sub][1], sc[sub][3]));
            } else {
                sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = -INFINITY;
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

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

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            if (rmask[sub] != 0u) {
                const float p0_v = ex2_approx_ftz(sc[sub][0] - mref0);
                const float p1_v = ex2_approx_ftz(sc[sub][1] - mref1);
                const float p2_v = ex2_approx_ftz(sc[sub][2] - mref0);
                const float p3_v = ex2_approx_ftz(sc[sub][3] - mref1);
                l0 += p0_v + p2_v;
                l1 += p1_v + p3_v;
                pb0[sub] = movmatrix_x1(pack_bf16x2(p0_v, p1_v));
                pb1[sub] = movmatrix_x1(pack_bf16x2(p2_v, p3_v));
            } else {
                pb0[sub] = 0u;
                pb1[sub] = 0u;
            }
        }
    };

    auto compute_pv_sub = [&](const uint16_t* v_smem, uint32_t pb0, uint32_t pb1) {
        uint32_t va[4];
        ldmatrix_x4_trans(va, v_smem + swizzle_chunk<k_pf_dch>(va_row, va_c_lo));
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va_nxt[4];
            if (dt + 1 < k_gqa_d / 16) {
                ldmatrix_x4_trans(va_nxt,
                                  v_smem + swizzle_chunk<k_pf_dch>(va_row, (dt + 1) * 2 + va_c_lo));
            }
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
            if (dt + 1 < k_gqa_d / 16) {
                va[0] = va_nxt[0];
                va[1] = va_nxt[1];
                va[2] = va_nxt[2];
                va[3] = va_nxt[3];
            }
        }
    };

    auto build_row_masks = [&](int tile, uint32_t (&rmask)[4]) -> bool {
        uint32_t any = 0u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t qm_lane = 0u;
            if (lane < 16) (void)resolve_row(tile, sub * 16 + lane, qm_lane);
            rmask[sub] = __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
            any |= rmask[sub];
        }
        return (warp < n_q) && (any != 0u);
    };

    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        auto stage_bf16_tile64 = [&](uint16_t* dst, const void* cache, int tile) {
            const auto* const ptr = static_cast<const uint16_t*>(cache);
            const int row_base = warp * 8;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint32_t qm_dummy = 0u;
                const int tok = resolve_row(tile, row_base + r, qm_dummy);
                (void)qm_dummy;
                const int bytes = tok >= 0 ? 16 : 0;
                const int t_safe = tok >= 0 ? tok : 0;
                const uint16_t* const src =
                    ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
                cp_async16(dst + swizzle_chunk<k_pf_dch>(row_base + r, lane), src, bytes);
            }
            cp_async_commit();
        };

        if (total_tiles > 0) stage_bf16_tile64(s_k, k_cache, 0);

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            const bool has_next = (tile + 1 < total_tiles);
            cp_async_wait<0>();
            __syncthreads();

            stage_bf16_tile64(s_v, v_cache, tile);

            uint32_t rmask[4];
            uint32_t pb0[4] = {};
            uint32_t pb1[4] = {};
            const bool active = build_row_masks(tile, rmask);
            if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

            cp_async_wait<0>();
            __syncthreads();

            if (has_next) stage_bf16_tile64(s_k, k_cache, tile + 1);
            if (active) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (rmask[sub] != 0u) {
                        compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        auto fetch_fp8_tile64 = [&](const void* cache, int tile, uint4 (&raw)[4]) {
            const auto* const ptr = static_cast<const uint8_t*>(cache);
            const int r0 = tid >> 4;
            const int c = tid & 15;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t qm_dummy = 0u;
                const int tok = resolve_row(tile, r0 + p * 16, qm_dummy);
                (void)qm_dummy;
                if (tok >= 0) {
                    raw[p] = __ldg(reinterpret_cast<const uint4*>(
                        ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16));
                } else {
                    raw[p] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_fp8_tile64 = [&](uint16_t* dst, const uint4 (&raw)[4]) {
            const int r0 = tid >> 4;
            const int c = tid & 15;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                store_swizzled_fp8x16_as_bf16(dst, r0 + p * 16, c, raw[p]);
            }
        };

        if (total_tiles > 0) {
            uint4 rk[4];
            fetch_fp8_tile64(k_cache, 0, rk);
            store_fp8_tile64(s_k, rk);
        }

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            __syncthreads();

            uint4 rv[4];
            fetch_fp8_tile64(v_cache, tile, rv);

            uint32_t rmask[4];
            uint32_t pb0[4] = {};
            uint32_t pb1[4] = {};
            const bool active = build_row_masks(tile, rmask);
            if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

            store_fp8_tile64(s_v, rv);
            __syncthreads();

            uint4 rk[4];
            const bool has_next = (tile + 1 < total_tiles);
            if (has_next) fetch_fp8_tile64(k_cache, tile + 1, rk);
            if (active) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (rmask[sub] != 0u) {
                        compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
            }
            if (has_next) store_fp8_tile64(s_k, rk);
        }
    } else {
        auto stage_seal_tile64 = [&](uint16_t* dst, bool is_v, int tile) {
            int cached_bi = -1;
            float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int row_base = warp * 8;
            for (int r = 0; r < 8; ++r) {
                uint32_t qm_dummy = 0u;
                const int tok = resolve_row(tile, row_base + r, qm_dummy);
                (void)qm_dummy;
                if (tok >= 0) {
                    if (is_v) {
                        load_seal_single_to_smem<Tag, true>(dst, row_base + r, v_cache, aux_cache,
                                                            v_sink, v_win, kv_heads, g, tok,
                                                            boundary, s_lut, lane, cached_bi, mu0,
                                                            mu1);
                    } else {
                        load_seal_single_to_smem<Tag, false>(dst, row_base + r, k_cache, aux_cache,
                                                             k_sink, k_win, kv_heads, g, tok,
                                                             boundary, s_lut, lane, cached_bi, mu0,
                                                             mu1);
                    }
                } else {
                    store_swizzled_zero_row(dst, row_base + r, lane);
                }
            }
        };

        if (total_tiles > 0) stage_seal_tile64(s_k, false, 0);

#pragma unroll 1
        for (int tile = 0; tile < total_tiles; ++tile) {
            __syncthreads();

            uint32_t rmask[4];
            uint32_t pb0[4] = {};
            uint32_t pb1[4] = {};
            const bool active = build_row_masks(tile, rmask);
            if (active) compute_qk_softmax_tile64(s_k, rmask, pb0, pb1);

            stage_seal_tile64(s_v, true, tile);
            __syncthreads();

            if (active) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (rmask[sub] != 0u) {
                        compute_pv_sub(s_v + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
                    }
                }
            }
            if (tile + 1 < total_tiles) stage_seal_tile64(s_k, false, tile + 1);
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
    const int local_qi = qi - qi_offset;
    if constexpr (!CompactWave) {
        (void)m0;
        (void)m1;
        (void)local_qi;
    }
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
        float m_pair[2] = {0.0f, 0.0f};
        if constexpr (CompactWave) {
            m_pair[0] = __shfl_sync(0xFFFFFFFFu, m0, pair);
            m_pair[1] = __shfl_sync(0xFFFFFFFFu, m1, pair);
        } else {
            (void)m_pair;
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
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
            if constexpr (!CompactWave) {
                const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
                gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
            } else {
                const std::size_t acc_idx = static_cast<std::size_t>(local_qi) * q_heads + hq;
                merge_or_store_wave_row<RotateQOut>(o0, o1, m_pair[sub], l_pair[sub], is_first_wave,
                                                    is_last_wave, acc_idx, acc_m, acc_l, acc_o,
                                                    gate_ptr, out_ptr, lane);
            }
        }
        __syncwarp();
    }
}

int device_cc_major() {
    static cuda::DeviceCache<int> cc_cache;
    return cc_cache.get([] {
        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            major <= 0) {
            (void)cudaGetLastError();
            return 8;
        }
        return major;
    });
}

constexpr bool can_group_sparse(const GqaPrefill& args) noexcept {
    return args.compress_ratio >= 1 && args.compress_ratio <= 16 &&
           (16 % args.compress_ratio) == 0 && args.top_blocks <= k_qsa_max_top_blocks;
}

constexpr bool can_group_sparse_u8(const GqaPrefill& args, int kv_len) noexcept {
    return can_group_sparse(args) && (kv_len / args.compress_ratio) <= k_pf_u8_max_bm_blocks;
}

template <class Tag, bool RotateQOut>
void launch_gqa_prefill_sparse_grouped_u8(const GqaPrefill& args, int dense_tokens,
                                          int sparse_tokens, int kv_len, int gate_hs, int gate_rs,
                                          float scale_log2e, int q_groups, cudaStream_t stream) {
    constexpr std::size_t k_smem =
        static_cast<std::size_t>(GqaSparseGroupedU8Smem<Tag::k_is_seal>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, false>, k_smem);
        return true;
    });
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_pf_u8_nw - 1) / k_pf_u8_nw),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_u8_tc_kernel<Tag, RotateQOut, false>
        <<<grid, k_pf_u8_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, args.tokens, kv_len, args.selected_blocks, args.top_blocks,
            args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

template <class Tag, bool RotateQOut>
void launch_gqa_prefill_sparse_grouped(const GqaPrefill& args, int dense_tokens, int sparse_tokens,
                                       int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                       int q_groups, cudaStream_t stream) {
    constexpr std::size_t k_smem =
        static_cast<std::size_t>(GqaSparseGroupedSmem<Tag::k_is_seal>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, false>, k_smem);
        return true;
    });
    const dim3 grid(static_cast<unsigned>((sparse_tokens + 3) / 4),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_tc_kernel<Tag, RotateQOut, false>
        <<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, args.tokens, kv_len, args.selected_blocks, args.top_blocks,
            args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

template <bool RotateQOut, bool FastR4>
void launch_gqa_prefill_sparse_bf16_1w(const GqaPrefill& args, int dense_tokens, int kv_len,
                                       int gate_hs, int gate_rs, float scale_log2e, dim3 grid,
                                       cudaStream_t stream) {
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_tc_bf16_1w_kernel<RotateQOut, FastR4>,
                           static_cast<std::size_t>(GqaSparse1wSmem::k_bytes));
        return true;
    });
    gqa_prefill_sparse_tc_bf16_1w_kernel<RotateQOut, FastR4>
        <<<grid, 32, static_cast<std::size_t>(GqaSparse1wSmem::k_bytes), stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, static_cast<const uint16_t*>(args.k_cache),
            static_cast<const uint16_t*>(args.v_cache), args.shape.q_heads, args.shape.kv_heads,
            dense_tokens, args.pos0, kv_len, args.selected_blocks, args.top_blocks,
            args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out));
    CUDA_CHECK(cudaGetLastError());
}

template <class Tag, bool RotateQOut = Tag::k_is_seal>
void run_gqa_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                     float scale_log2e, cudaStream_t stream) {
    const int gqa = args.shape.gqa();
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const int dense_tokens =
        has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens;
    const int sparse_tokens = args.tokens - dense_tokens;

    if (dense_tokens > 0) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaDenseSmem<Tag::k_is_seal>::k_bytes);
        if constexpr (k_smem > 49152) {
            static cuda::DeviceCache<bool> attr_ok;
            (void)attr_ok.get([] {
                configure_max_smem(gqa_prefill_dense_tc_kernel<Tag, RotateQOut>, k_smem);
                return true;
            });
        }
        const int rows = dense_tokens * gqa;
        const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                        static_cast<unsigned>(args.shape.kv_heads));
        gqa_prefill_dense_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, kv_len, scale_log2e, static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    }

    if (sparse_tokens > 0) {
        const int q_groups = (gqa + 7) / 8;
        const bool allow_grouped = (Tag::k_kind != GqaKvKind::bf16) || (device_cc_major() >= 9);
        if (allow_grouped && can_group_sparse_u8(args, kv_len) && sparse_tokens > 4) {
            launch_gqa_prefill_sparse_grouped_u8<Tag, RotateQOut>(
                args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs, scale_log2e, q_groups,
                stream);
        } else if (allow_grouped && can_group_sparse(args) && sparse_tokens > 1) {
            launch_gqa_prefill_sparse_grouped<Tag, RotateQOut>(
                args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs, scale_log2e, q_groups,
                stream);
        } else if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            const dim3 grid(static_cast<unsigned>(sparse_tokens),
                            static_cast<unsigned>(args.shape.kv_heads),
                            static_cast<unsigned>(q_groups));
            if (args.compress_ratio == 4) {
                launch_gqa_prefill_sparse_bf16_1w<RotateQOut, true>(
                    args, dense_tokens, kv_len, gate_hs, gate_rs, scale_log2e, grid, stream);
            } else {
                launch_gqa_prefill_sparse_bf16_1w<RotateQOut, false>(
                    args, dense_tokens, kv_len, gate_hs, gate_rs, scale_log2e, grid, stream);
            }
        } else {
            const dim3 grid(static_cast<unsigned>(sparse_tokens),
                            static_cast<unsigned>(args.shape.kv_heads),
                            static_cast<unsigned>(q_groups));
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaSparseSmem<Tag::k_is_seal>::k_bytes);
            static cuda::DeviceCache<bool> attr_ok;
            (void)attr_ok.get([] {
                configure_max_smem(gqa_prefill_sparse_tc_kernel<Tag, RotateQOut>, k_smem);
                return true;
            });
            gqa_prefill_sparse_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                dense_tokens, args.pos0, kv_len, args.selected_blocks, args.top_blocks,
                args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out));
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

constexpr int k_unpack_nw = 4;
constexpr int k_unpack_nt = k_unpack_nw * 32;
constexpr int k_unpack_wave_blocks = 8192;
constexpr int k_unpack_bmap_nt = 256;
constexpr std::size_t k_unpack_default_cap_bytes = std::size_t{32} << 20;
constexpr std::size_t k_unpack_large_threshold_bytes = std::size_t{512} << 20;
constexpr std::size_t k_unpack_large_step_bytes = std::size_t{64} << 20;
constexpr std::size_t k_unpack_max_grow_bytes = std::size_t{1024} << 20;
constexpr std::size_t k_unpack_min_headroom_bytes = std::size_t{256} << 20;
constexpr std::size_t k_unpack_large_headroom_bytes = std::size_t{512} << 20;
constexpr int k_unpack_sparse_gate_min_kv = 65536;
constexpr int k_unpack_sparse_inline_max_tokens = 16;

struct SealPrefillScratchLayout {
    int total_sblks = 0;
    int wave_sblks = 0;
    int bmap_words = 0;
    std::size_t half_kv_bytes = 0;
    std::size_t bmap_bytes = 0;
    std::size_t sblk_to_slot_bytes = 0;
    std::size_t union_sblks_bytes = 0;
    std::size_t count_bytes = 0;
    std::size_t acc_ml_bytes = 0;
    std::size_t acc_o_bytes = 0;
    std::size_t total_bytes = 0;
};

struct SealPrefillScratchViews {
    uint16_t* k_compact = nullptr;
    uint16_t* v_compact = nullptr;
    uint32_t* bmap = nullptr;
    uint32_t* sblk_to_slot = nullptr;
    int32_t* union_sblks = nullptr;
    int32_t* union_count = nullptr;
    float* acc_m = nullptr;
    float* acc_l = nullptr;
    float* acc_o = nullptr;
};

constexpr SealPrefillScratchLayout compute_seal_prefill_layout(kv::Format format, int kv_len,
                                                               const GqaShape& shape,
                                                               int max_tokens) noexcept {
    SealPrefillScratchLayout L{};
    if (!kv::is_sealed(format) || kv_len <= 0 || kv_len > k_gqa_prefill_unpack_max_kv ||
        shape.kv_heads <= 0 || shape.q_heads <= 0 || (shape.q_heads % shape.kv_heads) != 0 ||
        shape.head_dim != k_gqa_head_dim) {
        return L;
    }
    L.total_sblks = (kv_len + k_seal_blk - 1) / k_seal_blk;
    L.wave_sblks = L.total_sblks < k_unpack_wave_blocks ? L.total_sblks : k_unpack_wave_blocks;
    L.bmap_words = (L.total_sblks + 31) >> 5;
    const std::size_t wave_tokens = static_cast<std::size_t>(L.wave_sblks) * k_seal_blk;
    L.half_kv_bytes =
        math::align_up(wave_tokens * static_cast<std::size_t>(shape.kv_heads) * k_gqa_head_dim *
                           sizeof(uint16_t),
                       std::size_t{256});
    L.bmap_bytes = math::align_up(static_cast<std::size_t>(L.bmap_words) * sizeof(uint32_t),
                                  std::size_t{256});
    L.sblk_to_slot_bytes =
        math::align_up(static_cast<std::size_t>(L.total_sblks) * sizeof(uint32_t),
                       std::size_t{256});
    L.union_sblks_bytes =
        math::align_up(static_cast<std::size_t>(L.total_sblks) * sizeof(int32_t),
                       std::size_t{256});
    L.count_bytes = std::size_t{256};
    if (L.total_sblks > k_unpack_wave_blocks) {
        const int eff_tokens = max_tokens > 0 ? max_tokens : 1;
        const std::size_t acc_rows =
            static_cast<std::size_t>(eff_tokens) * static_cast<std::size_t>(shape.q_heads);
        L.acc_ml_bytes = math::align_up(acc_rows * sizeof(float), std::size_t{256});
        L.acc_o_bytes = math::align_up(
            acc_rows * static_cast<std::size_t>(k_gqa_head_dim) * sizeof(float), std::size_t{256});
    }
    L.total_bytes = std::size_t{2} * L.half_kv_bytes + L.bmap_bytes + L.sblk_to_slot_bytes +
                    L.union_sblks_bytes + L.count_bytes + std::size_t{2} * L.acc_ml_bytes +
                    L.acc_o_bytes;
    return L;
}

SealPrefillScratchViews bind_seal_prefill_scratch(void* base_ptr,
                                                  const SealPrefillScratchLayout& L) noexcept {
    auto* cur = static_cast<char*>(base_ptr);
    SealPrefillScratchViews V{};
    V.k_compact = reinterpret_cast<uint16_t*>(cur);
    cur += L.half_kv_bytes;
    V.v_compact = reinterpret_cast<uint16_t*>(cur);
    cur += L.half_kv_bytes;
    V.bmap = reinterpret_cast<uint32_t*>(cur);
    cur += L.bmap_bytes;
    V.sblk_to_slot = reinterpret_cast<uint32_t*>(cur);
    cur += L.sblk_to_slot_bytes;
    V.union_sblks = reinterpret_cast<int32_t*>(cur);
    cur += L.union_sblks_bytes;
    V.union_count = reinterpret_cast<int32_t*>(cur);
    cur += L.count_bytes;
    if (L.acc_ml_bytes > 0) {
        V.acc_m = reinterpret_cast<float*>(cur);
        cur += L.acc_ml_bytes;
        V.acc_l = reinterpret_cast<float*>(cur);
        cur += L.acc_ml_bytes;
        V.acc_o = reinterpret_cast<float*>(cur);
    }
    return V;
}

template <class Tag>
__device__ __forceinline__ void unpack_seal_block_half(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int kv_heads, int kv_end, int boundary, int bi, int dst_bi,
    int g, int h, int tid, int warp, int lane, uint16_t* __restrict__ s_lut,
    uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    const int t0 = bi * k_seal_blk;
    if (t0 >= kv_end) return;
    const int dst_t0 = dst_bi * k_seal_blk;

    if (t0 < k_seal_sink) {
        const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_end) break;
            const std::size_t dst_off =
                (static_cast<std::size_t>(dst_t0 + slot) * kv_heads + g) * k_gqa_d + h * 128 +
                4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        }
        return;
    }

    if (t0 >= boundary) {
        const auto* const kw = static_cast<const uint16_t*>(k_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        const auto* const vw = static_cast<const uint16_t*>(v_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_end) break;
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            const std::size_t dst_off =
                (static_cast<std::size_t>(dst_t0 + slot) * kv_heads + g) * k_gqa_d + h * 128 +
                4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        }
        return;
    }

    fill_seal_lut<2>(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
    const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
    const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

    for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
        float xk[4], xv[4];
        decode_seal_half_token<Tag::k_bk, 2>(k_blk, a_blk, 0, slot, s_lut, lane, xk);
        decode_seal_half_token<Tag::k_bv, 2>(v_blk, a_blk, 1, slot, s_lut, lane, xv);
        const std::size_t dst_off =
            (static_cast<std::size_t>(dst_t0 + slot) * kv_heads + g) * k_gqa_d + h * 128 +
            4 * lane;
        store_bf16x4(k_out + dst_off, xk);
        store_bf16x4(v_out + dst_off, xv);
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_range_to_bf16_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                 const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                 const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                 const void* __restrict__ v_win, int kv_heads, int bi_start,
                                 int kv_end, int boundary, uint16_t* __restrict__ k_out,
                                 uint16_t* __restrict__ v_out) {
    __shared__ alignas(4) uint16_t s_lut[seal_lut_bytes<2>() / sizeof(uint16_t)];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dst_bi = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z);
    unpack_seal_block_half<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                kv_heads, kv_end, boundary, bi_start + dst_bi, dst_bi, g, h, tid,
                                warp, lane, s_lut, k_out, v_out);
}

__global__ void __launch_bounds__(k_unpack_bmap_nt, 4)
seal_mark_sparse_union_bmap_kernel(const int32_t* __restrict__ selected_blocks, int qi_offset,
                                   int pos0, int kv_len, int top_blocks, int compress_ratio,
                                   uint32_t* __restrict__ bmap) {
    const int qi = qi_offset + static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    const int n_pool_blocks = kv_end / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    if (tid == 0 && tail_start < kv_end) {
        const int sb_lo = tail_start >> 4;
        const int sb_hi = (kv_end - 1) >> 4;
        for (int sb = sb_lo; sb <= sb_hi; ++sb) {
            atomicOr(&bmap[sb >> 5], 1u << (sb & 31));
        }
    }

    const int32_t* const sel_row =
        selected_blocks + static_cast<std::size_t>(qi) * static_cast<std::size_t>(top_blocks);
    for (int j = tid; j < top_blocks; j += k_unpack_bmap_nt) {
        const int blk = __ldg(&sel_row[j]);
        if (blk >= 0 && blk < n_pool_blocks) {
            const int t_lo = blk * compress_ratio;
            const int t_hi = t_lo + compress_ratio - 1;
            const int sb_lo = t_lo >> 4;
            const int sb_hi = t_hi >> 4;
            for (int sb = sb_lo; sb <= sb_hi; ++sb) {
                atomicOr(&bmap[sb >> 5], 1u << (sb & 31));
            }
        }
    }
}

__global__ void __launch_bounds__(k_unpack_bmap_nt, 1)
seal_compact_union_bmap_kernel(const uint32_t* __restrict__ bmap, int num_words, int total_sblks,
                               int32_t* __restrict__ union_sblks,
                               int32_t* __restrict__ union_count) {
    __shared__ int s_wprefix[9];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int out_base = 0;

    for (int w0 = 0; w0 < num_words; w0 += k_unpack_bmap_nt) {
        const int wi = w0 + tid;
        uint32_t word = (wi < num_words) ? bmap[wi] : 0u;
        if (wi == num_words - 1 && (total_sblks & 31) != 0) {
            word &= (1u << (total_sblks & 31)) - 1u;
        }
        const int cnt = __popc(word);
        int w_scan = cnt;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, w_scan, d);
            if (lane >= d) w_scan += n;
        }
        if (lane == 31) s_wprefix[warp] = w_scan;
        __syncthreads();

        if (warp == 0) {
            int b_scan = (lane < 8) ? s_wprefix[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int n = __shfl_up_sync(0xFFFFFFFFu, b_scan, d);
                if (lane >= d) b_scan += n;
            }
            if (lane < 8) s_wprefix[lane + 1] = b_scan;
            if (lane == 0) s_wprefix[0] = 0;
        }
        __syncthreads();

        int dst = out_base + s_wprefix[warp] + (w_scan - cnt);
        const int sblk_base = wi << 5;
        while (word != 0u) {
            const int bit = __ffs(static_cast<int>(word)) - 1;
            union_sblks[dst++] = sblk_base + bit;
            word &= (word - 1u);
        }
        out_base += s_wprefix[8];
        __syncthreads();
    }

    if (tid == 0) *union_count = out_base;
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_selected_to_bf16_kernel(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int kv_heads, int kv_len, int boundary, int wave_base,
    uint32_t wave_tag, const int32_t* __restrict__ union_sblks,
    const int32_t* __restrict__ union_count, uint32_t* __restrict__ sblk_to_slot,
    uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ alignas(4) uint16_t s_lut[seal_lut_bytes<2>() / sizeof(uint16_t)];

    const int u = *union_count;
    const int slot = static_cast<int>(blockIdx.x);
    const int uidx = wave_base + slot;
    if (uidx >= u) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z);
    const int bi = union_sblks[uidx];
    if (g == 0 && h == 0 && tid == 0) {
        sblk_to_slot[bi] = wave_tag | static_cast<uint32_t>(slot);
    }
    unpack_seal_block_half<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                kv_heads, kv_len, boundary, bi, slot, g, h, tid, warp, lane, s_lut,
                                k_out, v_out);
}

template <bool RotateQOut>
void launch_gqa_prefill_sparse_wave_grouped_u8(const GqaPrefill& args,
                                               const SealPrefillScratchViews& views, int wave_idx,
                                               int dense_tokens, int sparse_tokens, int kv_len,
                                               int gate_hs, int gate_rs, float scale_log2e,
                                               int q_groups, cudaStream_t stream) {
    using Bf16 = GqaFmtTag<GqaKvKind::bf16>;
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseGroupedU8Smem<false>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_grouped_u8_tc_kernel<Bf16, RotateQOut, true>, k_smem);
        return true;
    });
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_pf_u8_nw - 1) / k_pf_u8_nw),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_u8_tc_kernel<Bf16, RotateQOut, true>
        <<<grid, k_pf_u8_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, views.k_compact, views.v_compact, nullptr, nullptr, nullptr, nullptr, nullptr,
            args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0, args.tokens, kv_len,
            args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
            static_cast<uint16_t*>(args.out), views.sblk_to_slot, views.union_count, wave_idx,
            k_unpack_wave_blocks, views.acc_m, views.acc_l, views.acc_o);
    CUDA_CHECK(cudaGetLastError());
}

template <bool RotateQOut>
void launch_gqa_prefill_sparse_wave_grouped(const GqaPrefill& args,
                                            const SealPrefillScratchViews& views, int wave_idx,
                                            int dense_tokens, int sparse_tokens, int kv_len,
                                            int gate_hs, int gate_rs, float scale_log2e,
                                            int q_groups, cudaStream_t stream) {
    using Bf16 = GqaFmtTag<GqaKvKind::bf16>;
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseGroupedSmem<false>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_grouped_tc_kernel<Bf16, RotateQOut, true>, k_smem);
        return true;
    });
    const dim3 grid(static_cast<unsigned>((sparse_tokens + 3) / 4),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_tc_kernel<Bf16, RotateQOut, true>
        <<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, views.k_compact, views.v_compact, nullptr, nullptr, nullptr, nullptr, nullptr,
            args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0, args.tokens, kv_len,
            args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
            static_cast<uint16_t*>(args.out), views.sblk_to_slot, views.union_count, wave_idx,
            k_unpack_wave_blocks, views.acc_m, views.acc_l, views.acc_o);
    CUDA_CHECK(cudaGetLastError());
}

template <bool RotateQOut, bool FastR4>
void launch_gqa_prefill_sparse_wave_bf16_1w(const GqaPrefill& args,
                                            const SealPrefillScratchViews& views, int wave_idx,
                                            int dense_tokens, int kv_len, int gate_hs, int gate_rs,
                                            float scale_log2e, dim3 grid, cudaStream_t stream) {
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_prefill_sparse_tc_bf16_1w_kernel<RotateQOut, FastR4, true>,
                           static_cast<std::size_t>(GqaSparse1wSmem::k_bytes));
        return true;
    });
    gqa_prefill_sparse_tc_bf16_1w_kernel<RotateQOut, FastR4, true>
        <<<grid, 32, static_cast<std::size_t>(GqaSparse1wSmem::k_bytes), stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, views.k_compact, views.v_compact, args.shape.q_heads, args.shape.kv_heads,
            dense_tokens, args.pos0, kv_len, args.selected_blocks, args.top_blocks,
            args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out), views.sblk_to_slot,
            views.union_count, wave_idx, k_unpack_wave_blocks, views.acc_m, views.acc_l,
            views.acc_o);
    CUDA_CHECK(cudaGetLastError());
}

struct SealUnpackPool {
    std::mutex mu;
    std::array<cuda::DeviceBuffer, 16> bufs;
};

void* seal_unpack_scratch(std::size_t need_bytes, cudaStream_t stream) {
    static auto* const pool = new SealUnpackPool{};

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= static_cast<int>(pool->bufs.size())) return nullptr;
    const auto d = static_cast<std::size_t>(dev);

    std::lock_guard<std::mutex> lock(pool->mu);
    cuda::DeviceBuffer& buf = pool->bufs[d];
    if (buf && buf.bytes() >= need_bytes) return buf.data();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return nullptr;
    }

    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    const std::size_t headroom = need_bytes > k_unpack_large_threshold_bytes
                                     ? k_unpack_large_headroom_bytes
                                     : k_unpack_min_headroom_bytes;
    const std::size_t avail_b = free_b + buf.bytes();
    if (avail_b < headroom || avail_b - headroom < need_bytes) {
        return nullptr;
    }
    const std::size_t max_safe_b = avail_b - headroom;
    std::size_t alloc_b = need_bytes;
    if (need_bytes > k_unpack_large_threshold_bytes) {
        const std::size_t grow_cap = std::max(need_bytes, k_unpack_max_grow_bytes);
        alloc_b = std::min(grow_cap, math::align_up(need_bytes, k_unpack_large_step_bytes));
    } else {
        alloc_b = std::max(need_bytes, k_unpack_default_cap_bytes);
        if (buf && alloc_b > k_unpack_default_cap_bytes) {
            alloc_b =
                std::min(k_unpack_large_threshold_bytes, std::max(alloc_b, buf.bytes() * 2));
        }
    }
    if (alloc_b > max_safe_b) alloc_b = max_safe_b;

    if (buf) {
        cuda::sync_setup(stream);
        buf.reset();
    }
    try {
        buf = cuda::DeviceBuffer(alloc_b);
    } catch (...) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return buf.data();
}

template <class Tag>
void run_seal_dense_waves(const GqaPrefill& args, int dense_tokens, int kv_len, int boundary,
                          int gate_hs, int gate_rs, float scale_log2e,
                          const SealPrefillScratchViews& views, cudaStream_t stream) {
    const int dense_kv_len = std::min(kv_len, args.pos0 + dense_tokens);
    const int dense_sblks = (dense_kv_len + k_seal_blk - 1) / k_seal_blk;
    const int dense_waves = (dense_sblks + k_unpack_wave_blocks - 1) / k_unpack_wave_blocks;
    const int gqa = args.shape.gqa();
    const int rows = dense_tokens * gqa;
    const dim3 attn_grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                         static_cast<unsigned>(args.shape.kv_heads));
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaDenseSmem<false>::k_bytes);

    for (int w = 0; w < dense_waves; ++w) {
        const int bi_start = w * k_unpack_wave_blocks;
        const int n_wave_blocks = std::min(k_unpack_wave_blocks, dense_sblks - bi_start);
        const int k_start = bi_start * k_seal_blk;
        const int k_end = std::min(dense_kv_len, k_start + n_wave_blocks * k_seal_blk);
        const int wave_kv_len = k_end - k_start;

        const dim3 unpack_grid(static_cast<unsigned>(n_wave_blocks),
                               static_cast<unsigned>(args.shape.kv_heads),
                               static_cast<unsigned>(k_gqa_halves));
        seal_unpack_range_to_bf16_kernel<Tag><<<unpack_grid, k_unpack_nt, 0, stream>>>(
            args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
            args.v_win, args.shape.kv_heads, bi_start, k_end, boundary, views.k_compact,
            views.v_compact);
        CUDA_CHECK(cudaGetLastError());

        if (dense_waves == 1) {
            gqa_prefill_dense_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true, false>
                <<<attn_grid, k_pf_nt, k_smem, stream>>>(
                    static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                    gate_hs, gate_rs, views.k_compact, views.v_compact, nullptr, nullptr, nullptr,
                    nullptr, nullptr, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
                    args.pos0, wave_kv_len, scale_log2e, static_cast<uint16_t*>(args.out));
        } else {
            gqa_prefill_dense_tc_kernel<GqaFmtTag<GqaKvKind::bf16>, true, true>
                <<<attn_grid, k_pf_nt, k_smem, stream>>>(
                    static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                    gate_hs, gate_rs, views.k_compact, views.v_compact, nullptr, nullptr, nullptr,
                    nullptr, nullptr, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
                    args.pos0, wave_kv_len, scale_log2e, static_cast<uint16_t*>(args.out), k_start,
                    w, dense_waves, views.acc_m, views.acc_l, views.acc_o);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Tag>
void run_seal_sparse_waves(const GqaPrefill& args, int dense_tokens, int sparse_tokens, int kv_len,
                           int boundary, int gate_hs, int gate_rs, float scale_log2e,
                           const SealPrefillScratchLayout& layout,
                           const SealPrefillScratchViews& views, cudaStream_t stream) {
    CUDA_CHECK(
        cudaMemsetAsync(views.bmap, 0, layout.bmap_bytes + layout.sblk_to_slot_bytes, stream));

    seal_mark_sparse_union_bmap_kernel<<<static_cast<unsigned>(sparse_tokens), k_unpack_bmap_nt, 0,
                                         stream>>>(args.selected_blocks, dense_tokens, args.pos0,
                                                   kv_len, args.top_blocks, args.compress_ratio,
                                                   views.bmap);
    CUDA_CHECK(cudaGetLastError());

    seal_compact_union_bmap_kernel<<<1, k_unpack_bmap_nt, 0, stream>>>(
        views.bmap, layout.bmap_words, layout.total_sblks, views.union_sblks, views.union_count);
    CUDA_CHECK(cudaGetLastError());

    const int64_t per_query_max_sblks =
        (k_seal_blk % args.compress_ratio == 0)
            ? (static_cast<int64_t>(args.top_blocks) + 1)
            : (static_cast<int64_t>(args.top_blocks + 1) *
               ((args.compress_ratio + k_seal_blk - 2) / k_seal_blk + 1));
    const int max_possible_u = static_cast<int>(std::min<int64_t>(
        layout.total_sblks, static_cast<int64_t>(sparse_tokens) * per_query_max_sblks));
    const int max_waves =
        std::max(1, (max_possible_u + k_unpack_wave_blocks - 1) / k_unpack_wave_blocks);

    const int gqa = args.shape.gqa();
    const int q_groups = (gqa + 7) / 8;
    const bool allow_grouped = (device_cc_major() >= 9);
    const dim3 attn_grid(static_cast<unsigned>(sparse_tokens),
                         static_cast<unsigned>(args.shape.kv_heads),
                         static_cast<unsigned>(q_groups));

    for (int w = 0; w < max_waves; ++w) {
        const int wave_base = w * k_unpack_wave_blocks;
        const int wave_slot_cap =
            std::max(1, std::min(k_unpack_wave_blocks, max_possible_u - wave_base));
        const uint32_t wave_tag = static_cast<uint32_t>(w + 1) << 20;
        const dim3 unpack_grid(static_cast<unsigned>(wave_slot_cap),
                               static_cast<unsigned>(args.shape.kv_heads),
                               static_cast<unsigned>(k_gqa_halves));
        seal_unpack_selected_to_bf16_kernel<Tag><<<unpack_grid, k_unpack_nt, 0, stream>>>(
            args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
            args.v_win, args.shape.kv_heads, kv_len, boundary, wave_base, wave_tag,
            views.union_sblks, views.union_count, views.sblk_to_slot, views.k_compact,
            views.v_compact);
        CUDA_CHECK(cudaGetLastError());

        if (allow_grouped && can_group_sparse_u8(args, kv_len) && sparse_tokens > 4) {
            launch_gqa_prefill_sparse_wave_grouped_u8<true>(args, views, w, dense_tokens,
                                                            sparse_tokens, kv_len, gate_hs, gate_rs,
                                                            scale_log2e, q_groups, stream);
        } else if (allow_grouped && can_group_sparse(args) && sparse_tokens > 1) {
            launch_gqa_prefill_sparse_wave_grouped<true>(args, views, w, dense_tokens,
                                                         sparse_tokens, kv_len, gate_hs, gate_rs,
                                                         scale_log2e, q_groups, stream);
        } else if (args.compress_ratio == 4) {
            launch_gqa_prefill_sparse_wave_bf16_1w<true, true>(
                args, views, w, dense_tokens, kv_len, gate_hs, gate_rs, scale_log2e, attn_grid,
                stream);
        } else {
            launch_gqa_prefill_sparse_wave_bf16_1w<true, false>(
                args, views, w, dense_tokens, kv_len, gate_hs, gate_rs, scale_log2e, attn_grid,
                stream);
        }
    }
}

template <class Tag>
__device__ __forceinline__ void quantize_seal_half_store_i8(
    const float (&xk)[4], const float (&xv)[4], int kv_heads, int g, int h, int dst_t, int lane,
    uint8_t* __restrict__ k_out, uint8_t* __restrict__ v_out, uint16_t* __restrict__ aux_out) {
    float ak = fmaxf(fmaxf(fabsf(xk[0]), fabsf(xk[1])), fmaxf(fabsf(xk[2]), fabsf(xk[3])));
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, 1));
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, 2));
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, 4));
    const float raw_sk = (ak > 1e-30f && isfinite(ak)) ? (ak * (1.0f / 127.0f)) : 0.0f;
    const __half hk = __float2half_rn(raw_sk);
    const float sk = __half2float(hk);
    const float inv_sk = (sk > 0.0f) ? (1.0f / sk) : 0.0f;

    float av = fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3])));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, 1));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, 2));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, 4));
    const float raw_sv = (av > 1e-30f && isfinite(av)) ? (av * (1.0f / 127.0f)) : 0.0f;
    const __half hv = __float2half_rn(raw_sv);
    const float sv = __half2float(hv);
    const float inv_sv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;

    const std::size_t tok_h = static_cast<std::size_t>(dst_t) * kv_heads + g;
    const std::size_t dst_off = tok_h * k_gqa_d + h * 128 + 4 * lane;
    *reinterpret_cast<uint32_t*>(k_out + dst_off) =
        i8tc::pack_f32x4_to_i8x4(xk[0], xk[1], xk[2], xk[3], inv_sk);
    *reinterpret_cast<uint32_t*>(v_out + dst_off) =
        i8tc::pack_f32x4_to_i8x4(xv[0], xv[1], xv[2], xv[3], inv_sv);
    if ((lane & 7) == 0) {
        const std::size_t aux_base = tok_h * (2 * i8tc::k_i8_groups);
        const int grp = h * 4 + (lane >> 3);
        aux_out[aux_base + grp] = __half_as_ushort(hk);
        aux_out[aux_base + i8tc::k_i8_groups + grp] = __half_as_ushort(hv);
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_range_to_i8_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                               const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                               const void* __restrict__ v_sink, const void* __restrict__ k_win,
                               const void* __restrict__ v_win, int kv_heads, int bi_start,
                               int kv_end, int boundary, uint8_t* __restrict__ k_out,
                               uint8_t* __restrict__ v_out, uint16_t* __restrict__ aux_out) {
    __shared__ alignas(4) uint16_t s_lut[seal_lut_bytes<2>() / sizeof(uint16_t)];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int dst_bi = static_cast<int>(blockIdx.x);
    const int bi = bi_start + dst_bi;
    const int g = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.z);
    const int t0 = bi * k_seal_blk;
    if (t0 >= kv_end) return;
    const int dst_t0 = dst_bi * k_seal_blk;

    if (t0 < k_seal_sink) {
        const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_end) break;
            float xk[4], xv[4];
            load_bf16x4(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane, xk);
            load_bf16x4(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane, xv);
            quantize_seal_half_store_i8<Tag>(xk, xv, kv_heads, g, h, dst_t0 + slot, lane, k_out,
                                             v_out, aux_out);
        }
        return;
    }

    if (t0 >= boundary) {
        const auto* const kw = static_cast<const uint16_t*>(k_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        const auto* const vw = static_cast<const uint16_t*>(v_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_end) break;
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            float xk[4], xv[4];
            load_bf16x4(kw + rslot * k_gqa_d + 4 * lane, xk);
            load_bf16x4(vw + rslot * k_gqa_d + 4 * lane, xv);
            quantize_seal_half_store_i8<Tag>(xk, xv, kv_heads, g, h, dst_t0 + slot, lane, k_out,
                                             v_out, aux_out);
        }
        return;
    }

    fill_seal_lut<2>(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
    const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
    const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

    for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
        float xk[4], xv[4];
        decode_seal_half_token<Tag::k_bk, 2>(k_blk, a_blk, 0, slot, s_lut, lane, xk);
        decode_seal_half_token<Tag::k_bv, 2>(v_blk, a_blk, 1, slot, s_lut, lane, xv);
        quantize_seal_half_store_i8<Tag>(xk, xv, kv_heads, g, h, dst_t0 + slot, lane, k_out, v_out,
                                         aux_out);
    }
}

template <class Tag>
void run_seal_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                             float scale_log2e, const SealPrefillScratchLayout& layout,
                             void* scratch, cudaStream_t stream) {
    const SealPrefillScratchViews views = bind_seal_prefill_scratch(scratch, layout);
    const int boundary = kv::seal_boundary(kv_len);
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const int dense_tokens =
        has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens;
    const int sparse_tokens = args.tokens - dense_tokens;
    const bool direct_single_wave =
        (sparse_tokens > 0) && (layout.total_sblks <= k_unpack_wave_blocks) &&
        ((static_cast<int64_t>(sparse_tokens) * static_cast<int64_t>(args.top_blocks)) >=
         static_cast<int64_t>(layout.total_sblks));
    const bool use_seal_i8tc =
        direct_single_wave && (sparse_tokens > 4) && can_group_sparse(args) &&
        ((kv_len / args.compress_ratio) <= i8tc::k_i8_max_bm_blocks);

    if (use_seal_i8tc) {
        if (dense_tokens > 0) {
            run_seal_dense_waves<Tag>(args, dense_tokens, kv_len, boundary, gate_hs, gate_rs,
                                      scale_log2e, views, stream);
        }
        const std::size_t i8_kv_bytes = math::align_up(
            static_cast<std::size_t>(layout.wave_sblks) * k_seal_blk *
                static_cast<std::size_t>(args.shape.kv_heads) * k_gqa_d,
            std::size_t{256});
        auto* const k_i8 = reinterpret_cast<uint8_t*>(views.k_compact);
        auto* const aux_i8 =
            reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(views.k_compact) + i8_kv_bytes);
        auto* const v_i8 = reinterpret_cast<uint8_t*>(views.v_compact);

        const dim3 unpack_grid(static_cast<unsigned>(layout.total_sblks),
                               static_cast<unsigned>(args.shape.kv_heads),
                               static_cast<unsigned>(k_gqa_halves));
        seal_unpack_range_to_i8_kernel<Tag><<<unpack_grid, k_unpack_nt, 0, stream>>>(
            args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
            args.v_win, args.shape.kv_heads, 0, kv_len, boundary, k_i8, v_i8, aux_i8);
        CUDA_CHECK(cudaGetLastError());

        i8tc::launch_i8tc_sparse<true>(args, k_i8, v_i8, aux_i8, dense_tokens, sparse_tokens,
                                       kv_len, gate_hs, gate_rs, scale_log2e, stream);
        return;
    }

    if (direct_single_wave) {
        const dim3 unpack_grid(static_cast<unsigned>(layout.total_sblks),
                               static_cast<unsigned>(args.shape.kv_heads),
                               static_cast<unsigned>(k_gqa_halves));
        seal_unpack_range_to_bf16_kernel<Tag><<<unpack_grid, k_unpack_nt, 0, stream>>>(
            args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
            args.v_win, args.shape.kv_heads, 0, kv_len, boundary, views.k_compact, views.v_compact);
        CUDA_CHECK(cudaGetLastError());

        GqaPrefill unpacked = args;
        unpacked.format = kv::Format::bf16;
        unpacked.k_cache = views.k_compact;
        unpacked.v_cache = views.v_compact;
        unpacked.aux_cache = nullptr;
        unpacked.k_sink = nullptr;
        unpacked.v_sink = nullptr;
        unpacked.k_win = nullptr;
        unpacked.v_win = nullptr;
        run_gqa_prefill<GqaFmtTag<GqaKvKind::bf16>, true>(unpacked, kv_len, gate_hs, gate_rs,
                                                          scale_log2e, stream);
        return;
    }

    if (dense_tokens > 0) {
        run_seal_dense_waves<Tag>(args, dense_tokens, kv_len, boundary, gate_hs, gate_rs,
                                  scale_log2e, views, stream);
    }
    if (sparse_tokens > 0) {
        run_seal_sparse_waves<Tag>(args, dense_tokens, sparse_tokens, kv_len, boundary, gate_hs,
                                   gate_rs, scale_log2e, layout, views, stream);
    }
}

}

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len, const GqaShape& shape,
                                      int max_tokens) noexcept {
    return compute_seal_prefill_layout(format, kv_len, shape, max_tokens).total_bytes;
}

void gqa_prefill(const GqaPrefill& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_prefill: invalid shape");
    SEPPIA_CHECK(args.pos0 >= 0, "gqa_prefill: negative pos0");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_prefill: null q/out");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_prefill: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_prefill: null kv cache");
    }

    if (args.selected_blocks != nullptr && args.top_blocks > 0) {
        SEPPIA_CHECK(args.compress_ratio > 0 &&
                         args.budget_tokens >= args.top_blocks * args.compress_ratio,
                     "gqa_prefill: invalid sparse QSA parameters");
    }
    const int kv_len = args.kv_len > 0 ? args.kv_len : (args.pos0 + args.tokens);
    SEPPIA_CHECK(kv_len >= args.pos0 + args.tokens, "gqa_prefill: kv_len < pos0 + tokens");

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    auto s = static_cast<cudaStream_t>(stream);
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    if (kv::is_sealed(args.format)) {
        const bool skip_short_sparse =
            has_sparse && kv_len > k_unpack_sparse_gate_min_kv &&
            args.tokens <= k_unpack_sparse_inline_max_tokens;
        if (!skip_short_sparse) {
            const SealPrefillScratchLayout layout =
                compute_seal_prefill_layout(args.format, kv_len, args.shape, args.tokens);
            const std::size_t need_bytes = layout.total_bytes;
            void* scratch_ptr = nullptr;
            if (need_bytes > 0) {
                if (args.scratch != nullptr && args.scratch_bytes >= need_bytes &&
                    (reinterpret_cast<std::uintptr_t>(args.scratch) & 15u) == 0u) {
                    scratch_ptr = args.scratch;
                } else {
                    scratch_ptr = seal_unpack_scratch(need_bytes, s);
                }
            }
            if (scratch_ptr != nullptr) {
                dispatch_gqa_format(args.format, [&](auto tag) {
                    if constexpr (decltype(tag)::k_is_seal) {
                        run_seal_unpack_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs,
                                                               scale_log2e, layout, scratch_ptr, s);
                    }
                });
                return;
            }
            perf::state().note(
                "seal_unpack_fallback",
                need_bytes == 0 ? "kv_len exceeds unpack cap; using inline seal prefill"
                                : "unpack scratch unavailable; using inline seal prefill");
        }
    }
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs, scale_log2e, s);
    });
}

}
