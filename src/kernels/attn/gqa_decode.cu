#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/mma.cuh"

#include "core/host/perf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pack_nw = 4;
constexpr int k_pack_nt = k_pack_nw * 32;
constexpr int k_seal_batch_layers = 16;
constexpr int k_part_stride = k_gqa_d + 4;
constexpr int k_multi_tile = 16;
constexpr int k_multi_stride = k_gqa_d + 8;
constexpr int k_union_nw = 8;
constexpr int k_union_nt = k_union_nw * 32;
constexpr int k_union_max_keys = k_gqa_max_m * k_qsa_max_top_blocks;
constexpr int k_union_max_out = k_union_max_keys + k_gqa_max_m;
constexpr uint32_t k_union_invalid_key = 0xFFFFFFFFu;
constexpr int k_union_max_compress_ratio = 64;
constexpr int k_union_direct_max_slots = 131072;
constexpr int k_union_std_bitmap_slots = 384000;
constexpr int k_union_large_bitmap_slots = 524288;
constexpr int k_union_std_smem_words = k_union_std_bitmap_slots >> 5;
constexpr int k_union_mid_smem_words = k_union_large_bitmap_slots >> 5;
constexpr int k_union_max_smem_words = k_union_direct_max_slots >> 2;
constexpr std::size_t k_union_std_smem_bytes =
    static_cast<std::size_t>(k_union_std_smem_words) * sizeof(uint32_t);
constexpr std::size_t k_union_mid_smem_bytes =
    static_cast<std::size_t>(k_union_mid_smem_words) * sizeof(uint32_t);
constexpr std::size_t k_union_max_smem_bytes =
    static_cast<std::size_t>(k_union_max_smem_words) * sizeof(uint32_t);
constexpr std::size_t k_union_sort_smem_bytes =
    static_cast<std::size_t>(((k_union_max_keys + (k_union_max_out + 3) / 4 + 3) & ~3)) *
    sizeof(uint32_t);
constexpr std::size_t k_union_optin_headroom_bytes = 4096u;
constexpr int k_sparse_tokens_per_split = 32;

static_assert(k_union_nt == 256);
static_assert(k_union_max_keys == 4096);
static_assert(k_union_std_smem_bytes == 48000u);
static_assert(k_union_mid_smem_bytes == 65536u);
static_assert(k_union_max_smem_bytes == 131072u);
static_assert(k_union_sort_smem_bytes <= k_union_std_smem_bytes);
static_assert(k_multi_stride - k_gqa_d >= 4);

struct SparseUnionViews {
    int32_t* blocks = nullptr;
    uint8_t* masks = nullptr;
    int32_t* count = nullptr;
};

__host__ __device__ __forceinline__ SparseUnionViews sparse_union_views(void* scratch, int m,
                                                                        int top_blocks) noexcept {
    const std::size_t cap =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(top_blocks) +
        static_cast<std::size_t>(m);
    const std::size_t blocks_bytes = (cap * sizeof(int32_t) + 255u) & ~std::size_t{255};
    const std::size_t masks_bytes = (cap * sizeof(uint8_t) + 255u) & ~std::size_t{255};
    auto* const base = static_cast<char*>(scratch);
    return SparseUnionViews{
        .blocks = reinterpret_cast<int32_t*>(base),
        .masks = reinterpret_cast<uint8_t*>(base + blocks_bytes),
        .count = reinterpret_cast<int32_t*>(base + blocks_bytes + masks_bytes),
    };
}

__device__ __forceinline__ int clamp_lane_splits(int32_t req, int max_splits) {
    return req < 1 ? 1 : (req > max_splits ? max_splits : static_cast<int>(req));
}

__device__ __forceinline__ void zero_gqa_head_out(uint16_t* __restrict__ out,
                                                  int32_t* __restrict__ out_q8_qs,
                                                  float* __restrict__ out_q8_ds,
                                                  int global_head_idx, int lane) {
    uint16_t* const out_ptr = out + static_cast<std::size_t>(global_head_idx) * k_gqa_d;
    *reinterpret_cast<uint4*>(out_ptr + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
    if (out_q8_qs != nullptr && out_q8_ds != nullptr) {
        if (lane < 16) {
            *reinterpret_cast<uint4*>(
                out_q8_qs + static_cast<std::size_t>(global_head_idx) * 64 + 4 * lane) =
                make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 4) {
            *reinterpret_cast<float4*>(
                out_q8_ds + static_cast<std::size_t>(global_head_idx) * 16 + 4 * lane) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

constexpr uint32_t union_div_mul(int r) noexcept {
    if (r <= 1) return 0u;
    const uint64_t d = static_cast<uint64_t>(r);
    const uint64_t q = (uint64_t{1} << 32) / d;
    const uint64_t rem = (uint64_t{1} << 32) % d;
    return static_cast<uint32_t>(q + (rem != 0u ? 1u : 0u));
}

static_assert(union_div_mul(1) == 0u);
static_assert(union_div_mul(4) == 0x40000000u);

enum class DecodeMode : uint8_t {
    scalar = 0,
    dense_multi = 1,
    sparse_union = 2,
    seal_m1 = 3,
};

__device__ __forceinline__ void pairwise_mean_16_strided(const uint16_t* rows_16, int row_stride,
                                                         int lane, float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * row_stride + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * row_stride + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * row_stride + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * row_stride + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct GqaPackBlockSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * 128 * 2;
    static constexpr int k_vit_off = k_mu_off + 128 * 4;
    static constexpr int k_bytes = k_vit_off + k_pack_nw * ViterbiWarpSmem<B>::k_bytes;
};

__global__ void __launch_bounds__(256)
pack_gqa_bf16_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                     int tokens, int kv_heads, int64_t pos0_val,
                     const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_dst,
                     uint16_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t item = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (item >= static_cast<int64_t>(tokens) * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = static_cast<int>(item / kv_heads);
    const int g = static_cast<int>(item % kv_heads);
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
    *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
}

__global__ void __launch_bounds__(256)
pack_gqa_fp8_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                    int tokens, int kv_heads, int64_t pos0_val,
                    const int64_t* __restrict__ pos_dev, uint8_t* __restrict__ k_dst,
                    uint8_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t item = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (item >= static_cast<int64_t>(tokens) * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = static_cast<int>(item / kv_heads);
    const int g = static_cast<int>(item % kv_heads);
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    float k0[4], k1[4], v0[4], v1[4];
    load_bf16x4(k_src + src_off + 4 * lane, k0);
    load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
    load_bf16x4(v_src + src_off + 4 * lane, v0);
    load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);

    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
}

template <int B>
constexpr std::size_t pack_seal_blocks_smem_bytes() noexcept {
    return (B == 2) ? static_cast<std::size_t>(k_pack_nw * seal_viterbi_b2_smem_bytes<80>())
                    : static_cast<std::size_t>(GqaPackBlockSmem<B>::k_bytes);
}

template <int B>
__global__ void __launch_bounds__(k_pack_nt, B == 2 ? 4 : 2)
pack_gqa_seal_blocks_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ k_win,
                            const uint16_t* __restrict__ v_src, const uint16_t* __restrict__ v_win,
                            int kv_heads, int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                            char* __restrict__ k_cache, char* __restrict__ v_cache,
                            char* __restrict__ aux_cache) {
    using S = GqaPackBlockSmem<B>;
    constexpr int k_b2_smem_rows = 80;
    constexpr int k_b2_warp_bytes = seal_viterbi_b2_smem_bytes<k_b2_smem_rows>();
    static_assert(B != 2 || k_pack_nw * k_b2_warp_bytes >= k_seal_blk * 128 * 2 + 128 * 4);
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);

    extern __shared__ __align__(16) char smc[];
    const int total_items = n_blocks * kv_heads * k_gqa_halves;
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= total_items) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;

    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int64_t bi = b_start + (tmp / kv_heads);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    auto* const s_mu = reinterpret_cast<float*>(smc + S::k_mu_off);

    auto load_slot = [&](int slot) -> uint2 {
        const int64_t t = bi * k_seal_blk + slot;
        uint2 u;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            u = *reinterpret_cast<const uint2*>(
                win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d +
                            h * 128 + 4 * lane,
                        x);
            rotate_seal(x, lane);
            u = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
        }
        *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
        return u;
    };

    uint2 r0{}, r1{}, r2{}, r3{};
    if constexpr (B == 2) {
        // Keep each warp's 4 rows in scalar registers (0 stack frame) so s_rows aliases vit_smem.
        r0 = load_slot(warp + 0);
        r1 = load_slot(warp + 4);
        r2 = load_slot(warp + 8);
        r3 = load_slot(warp + 12);
    } else {
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) (void)load_slot(slot);
    }
    __syncthreads();

    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16_strided(s_rows, 128, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        write_bms_aux(aux_cache + hb * k_seal_aux_bytes, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const blk = cache + hb * k_blk_bytes;
    if constexpr (B == 2) {
        // Drain s_mu reads across all warps before aliasing vit_smem onto smc[0..].
        __syncthreads();
        float cb_f[32];
        seal_precompute_cb_f32_b2(cb_f, lane);
        char* const vit_smem = smc + warp * k_b2_warp_bytes;
#pragma unroll 1
        for (int si = 0; si < 4; ++si) {
            const uint2 ru = (si == 0) ? r0 : ((si == 1) ? r1 : ((si == 2) ? r2 : r3));
            const int slot = warp + si * 4;
            float x[4] = {bf16_lo_to_f32(ru.x), bf16_hi_to_f32(ru.x), bf16_lo_to_f32(ru.y),
                          bf16_hi_to_f32(ru.y)};
            float z[4];
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * 32);
            seal_viterbi_warp_b2<k_b2_smem_rows>(z, cb_f, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + 512)[slot] = a_bf16;
        }
    } else {
        char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
        float cb_f32[32];
        predecode_viterbi_cb<B>(lane, cb_f32);
        for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
            float x[4], z[4];
            load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
            uint16_t a_bf16 = 0u;
            prepare_residual(x, mu_hat, z, a_bf16);
            auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
            seal_viterbi_warp<B>(z, cb_f32, dst_words, vit_smem, lane);
            if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
        }
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_seal_tail_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          int tokens, int kv_heads, int64_t pos0_val,
                          const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_sink,
                          uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                          uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;

    const int64_t pos0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);

    const int total_items = (sink_n + ring_n) * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok_idx = tmp / kv_heads;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));

    const std::size_t src_off =
        (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (is_sink) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_gqa_d +
            h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_bf16_batched_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                             int k_row_stride, int v_row_stride, int m_stride, int kv_heads,
                             const AttnLaneControl* __restrict__ lanes_dev,
                             const AttnSlotPointers* __restrict__ slots_dev) {
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int tokens = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    auto* const k_dst = static_cast<uint16_t*>(slot.k_cache);
    auto* const v_dst = static_cast<uint16_t*>(slot.v_cache);
    const int tok = item / kv_heads;
    const int g = item - tok * kv_heads;
    const int global_row = b * m_stride + tok;
    const std::size_t k_off =
        static_cast<std::size_t>(global_row) * k_row_stride + static_cast<std::size_t>(g) * k_gqa_d;
    const std::size_t v_off =
        static_cast<std::size_t>(global_row) * v_row_stride + static_cast<std::size_t>(g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(ctrl.pos0 + tok) * kv_heads + g) * k_gqa_d;

    *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(k_src + k_off + 8 * lane);
    *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(v_src + v_off + 8 * lane);
}

__global__ void __launch_bounds__(256)
pack_gqa_fp8_batched_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                            int k_row_stride, int v_row_stride, int m_stride, int kv_heads,
                            const AttnLaneControl* __restrict__ lanes_dev,
                            const AttnSlotPointers* __restrict__ slots_dev) {
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int tokens = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    auto* const k_dst = static_cast<uint8_t*>(slot.k_cache);
    auto* const v_dst = static_cast<uint8_t*>(slot.v_cache);
    const int tok = item / kv_heads;
    const int g = item - tok * kv_heads;
    const int global_row = b * m_stride + tok;
    const std::size_t k_off =
        static_cast<std::size_t>(global_row) * k_row_stride + static_cast<std::size_t>(g) * k_gqa_d;
    const std::size_t v_off =
        static_cast<std::size_t>(global_row) * v_row_stride + static_cast<std::size_t>(g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(ctrl.pos0 + tok) * kv_heads + g) * k_gqa_d;

    float k0[4], k1[4], v0[4], v1[4];
    load_bf16x4(k_src + k_off + 4 * lane, k0);
    load_bf16x4(k_src + k_off + 128 + 4 * lane, k1);
    load_bf16x4(v_src + v_off + 4 * lane, v0);
    load_bf16x4(v_src + v_off + 128 + 4 * lane, v1);

    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
}

__global__ void __launch_bounds__(256)
pack_gqa_seal_tail_batched_kernel(const uint16_t* __restrict__ k_src,
                                  const uint16_t* __restrict__ v_src, int k_row_stride,
                                  int v_row_stride, int m_stride, int kv_heads,
                                  const AttnLaneControl* __restrict__ lanes_dev,
                                  const AttnSlotPointers* __restrict__ slots_dev) {
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int tokens = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;

    const int64_t pos0 = ctrl.pos0;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);

    const int total_items = (sink_n + ring_n) * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok_idx = tmp / kv_heads;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));
    const int global_row = b * m_stride + static_cast<int>(t - pos0);

    const std::size_t k_off = static_cast<std::size_t>(global_row) * k_row_stride +
                              static_cast<std::size_t>(g) * k_gqa_d + h * 128 + 4 * lane;
    const std::size_t v_off = static_cast<std::size_t>(global_row) * v_row_stride +
                              static_cast<std::size_t>(g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + k_off, xk);
    load_bf16x4(v_src + v_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    if (is_sink) {
        auto* const k_sink = static_cast<uint16_t*>(slot.k_sink);
        auto* const v_sink = static_cast<uint16_t*>(slot.v_sink);
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_gqa_d +
            h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        auto* const k_win = static_cast<uint16_t*>(slot.k_win);
        auto* const v_win = static_cast<uint16_t*>(slot.v_win);
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

struct GqaSealStepParams {
    const int64_t* pos;
    int m;
    int kv_base;
    int count;
    int kv_heads;
    void* cache[2][k_seal_batch_layers];
    void* aux[k_seal_batch_layers];
    const void* win[2][k_seal_batch_layers];
};

template <int B>
__global__ void __launch_bounds__(32, 8) gqa_seal_step_kernel(const GqaSealStepParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int64_t p0 = *p.pos;
    if (p0 - k_seal_delta + p.m - 1 < k_seal_sink) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x);
    const int kv_slot = static_cast<int>(blockIdx.y);
    const int kv = p.kv_base + kv_slot;
    const int gh_count = p.kv_heads * k_gqa_halves;
    const int total = p.m * p.count * gh_count;
    if (item >= total) return;

    const int gh = item % gh_count;
    const int h = gh % k_gqa_halves;
    const int g = gh / k_gqa_halves;
    const int tmp = item / gh_count;
    const int li = tmp % p.count;
    const int k = tmp / p.count;

    const int64_t t = p0 - k_seal_delta + k;
    if (t < k_seal_sink) return;

    const int64_t bi = t >> 4;
    const int slot = static_cast<int>(t & 15);
    const int rbase = static_cast<int>((bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1));
    const auto* const win_blk =
        static_cast<const uint16_t*>(p.win[kv_slot][li]) +
        (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_gqa_d + h * 128;

    const std::size_t hb = (static_cast<std::size_t>(bi) * p.kv_heads + g) * k_gqa_halves + h;
    char* const aux_blk = static_cast<char*>(p.aux[li]) + hb * k_seal_aux_bytes;
    float mu_hat[4];
    if (k < slot) {
        decode_seal_half_aux(aux_blk, kv, lane, mu_hat);
    } else {
        float mu[4];
        pairwise_mean_16_strided(win_blk, k_gqa_d, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        if (slot == 0) write_bms_aux(aux_blk, kv, u_pack, m_bf16, lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_gqa_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[kv_slot][li]) + hb * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    seal_step_viterbi_encode<B>(z, dst_words, smc, 0, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

struct GqaSealBlocksParams {
    int64_t b_start;
    int n_blocks;
    int kv_base;
    int count;
    int kv_heads;
    void* cache[2][k_seal_batch_layers];
    void* aux[k_seal_batch_layers];
    const void* win[2][k_seal_batch_layers];
};

template <int B>
__global__ void __launch_bounds__(32, 8) gqa_seal_blocks_kernel(const GqaSealBlocksParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x);
    const int kv_slot = static_cast<int>(blockIdx.y);
    const int kv = p.kv_base + kv_slot;
    const int gh_count = p.kv_heads * k_gqa_halves;
    const int total = p.n_blocks * k_seal_blk * p.count * gh_count;
    if (item >= total) return;

    const int slot = item & (k_seal_blk - 1);
    const int blk_item = item >> 4;
    const int gh = blk_item % gh_count;
    const int h = gh % k_gqa_halves;
    const int g = gh / k_gqa_halves;
    const int tmp = blk_item / gh_count;
    const int li = tmp % p.count;
    const int64_t bi = p.b_start + (tmp / p.count);

    const int rbase = static_cast<int>((bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1));
    const auto* const win_blk =
        static_cast<const uint16_t*>(p.win[kv_slot][li]) +
        (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_gqa_d + h * 128;

    float mu[4], mu_hat[4];
    pairwise_mean_16_strided(win_blk, k_gqa_d, lane, mu);
    uint16_t m_bf16 = 0u;
    uint16_t u_pack = 0u;
    quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);

    const std::size_t hb = (static_cast<std::size_t>(bi) * p.kv_heads + g) * k_gqa_halves + h;
    if (slot == 0) {
        write_bms_aux(static_cast<char*>(p.aux[li]) + hb * k_seal_aux_bytes, kv, u_pack, m_bf16,
                      lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_gqa_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[kv_slot][li]) + hb * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    seal_step_viterbi_encode<B>(z, dst_words, smc, 0, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

template <bool IsSeal>
struct GqaMultiSmem {
    static constexpr int k_lut_off = 0;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_q_off = k_lut_off + k_lut_bytes;
    static constexpr int k_q_bytes = k_gqa_max_m * 8 * k_multi_stride * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = k_multi_tile * k_multi_stride * 2;
    static constexpr int k_v_off = k_k_off + k_k_bytes;
    static constexpr int k_v_bytes = k_multi_tile * k_multi_stride * 2;
    static constexpr int k_bytes = k_v_off + k_v_bytes;
};

template <bool IsSeal>
__device__ __forceinline__ void gqa_multi_stage_q(uint16_t* s_q, const uint16_t* __restrict__ q,
                                                  int q_heads, int g, int gqa, int warp, int lane) {
    for (int ql = 0; ql < 8; ++ql) {
        uint16_t* const dst_q = s_q + (warp * 8 + ql) * k_multi_stride;
        if (ql < gqa) {
            const int hq = g * gqa + ql;
            const std::size_t q_off = (static_cast<std::size_t>(warp) * q_heads + hq) * k_gqa_d;
            if constexpr (IsSeal) {
                float q0[4], q1[4];
                load_bf16x4(q + q_off + 4 * lane, q0);
                load_bf16x4(q + q_off + 128 + 4 * lane, q1);
                rotate_seal(q0, lane);
                rotate_seal(q1, lane);
                store_bf16x4(dst_q + 4 * lane, q0);
                store_bf16x4(dst_q + 128 + 4 * lane, q1);
            } else {
                *reinterpret_cast<uint4*>(dst_q + 8 * lane) =
                    __ldg(reinterpret_cast<const uint4*>(q + q_off + 8 * lane));
            }
        } else {
            *reinterpret_cast<uint4*>(dst_q + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool IsSeal>
__device__ __forceinline__ void gqa_multi_store_output(
    const float (&acc)[16][4], float m0, float m1, float l0, float l1, float* s_out,
    const uint16_t* __restrict__ gate, int gate_head_stride, int gate_row_stride, int q_heads,
    int g, int gqa, int splits, int sp, int warp, int lane, float* __restrict__ partials,
    uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds,
    int q8_head_base = 0) {
    const int gid = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, o);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, o);
    }

#pragma unroll
    for (int ql = 0; ql < 8; ++ql) {
        if (ql >= gqa) break;
        const int owner_t4 = ql >> 1;
        const bool is_hi = (ql & 1) != 0;
        if (t4 == owner_t4) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                s_out[dt * 16 + gid] = is_hi ? acc[dt][1] : acc[dt][0];
                s_out[dt * 16 + gid + 8] = is_hi ? acc[dt][3] : acc[dt][2];
            }
        }
        __syncwarp();
        const float mh = __shfl_sync(0xFFFFFFFFu, is_hi ? m1 : m0, owner_t4);
        const float lh = __shfl_sync(0xFFFFFFFFu, is_hi ? l1 : l0, owner_t4);
        const int hq = g * gqa + ql;
        if (splits == 1) {
            const float inv_l = lh > 0.0f ? __fdividef(1.0f, lh) : 0.0f;
            float o0[4], o1[4];
            const float4 f0 = *reinterpret_cast<const float4*>(s_out + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(s_out + 128 + 4 * lane);
            o0[0] = f0.x; o0[1] = f0.y; o0[2] = f0.z; o0[3] = f0.w;
            o1[0] = f1.x; o1[1] = f1.y; o1[2] = f1.z; o1[3] = f1.w;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(warp) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(warp) * q_heads + hq) * k_gqa_d;
            gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs, out_q8_ds,
                                  q8_head_base + warp * q_heads + hq);
        } else {
            float* const p_row =
                partials +
                (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
            *reinterpret_cast<float4*>(p_row + 4 * lane) =
                *reinterpret_cast<const float4*>(s_out + 4 * lane);
            *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
                *reinterpret_cast<const float4*>(s_out + 128 + 4 * lane);
            if (lane == 0) {
                p_row[k_gqa_d] = mh;
                p_row[k_gqa_d + 1] = lh;
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ uint32_t nonzero_byte_count(uint32_t v) {
    const uint32_t nz = (v | ((v & 0x7F7F7F7Fu) + 0x7F7F7F7Fu)) & 0x80808080u;
    return static_cast<uint32_t>(__popc(nz));
}

__device__ __forceinline__ int find_sorted_block(const int32_t* arr, int n, int target) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ bool tree_tok_visible(int tok, int64_t p0, int mi, uint64_t tree_mask,
                                                 bool is_tree) {
    if (tok < 0) return false;
    const int p0_i = static_cast<int>(p0);
    if (!is_tree) return tok <= p0_i + mi;
    if (tok < p0_i) return true;
    const int rel = tok - p0_i;
    return (rel < 64) && (((tree_mask >> rel) & 1ULL) != 0ULL);
}

__device__ __forceinline__ void gqa_build_sparse_union_cta(
    const int32_t* __restrict__ selected_blocks, int m, int top_blocks, int compress_ratio,
    int budget_tokens, int64_t p0, const uint64_t* __restrict__ tree_ancestor_masks,
    const int32_t* __restrict__ tree_depths, int smem_words, uint32_t* s_dyn,
    int32_t* __restrict__ union_blocks, uint8_t* __restrict__ union_masks,
    int32_t* __restrict__ union_count) {
    __shared__ uint32_t s_warp_cnt[k_union_nw];
    __shared__ int s_n_pool[k_gqa_max_m];
    __shared__ uint8_t s_dense_q[k_gqa_max_m];
    __shared__ int s_final_count;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_tree = (tree_ancestor_masks != nullptr);

    bool all_dense = (p0 + m <= static_cast<int64_t>(budget_tokens));
    if (!all_dense && is_tree && tree_depths != nullptr) {
        all_dense = true;
        for (int mi = 0; mi < m; ++mi) {
            if (p0 + static_cast<int64_t>(__ldg(&tree_depths[mi])) + 1 >
                static_cast<int64_t>(budget_tokens)) {
                all_dense = false;
                break;
            }
        }
    }
    if (all_dense) {
        if (tid == 0) *union_count = -1;
        return;
    }

    const int b_tail_lo = qsa_committed_blocks(p0, 0, compress_ratio, true);
    const int b_tail_hi = static_cast<int>((p0 + m - 1) / compress_ratio);
    const uint32_t all_q_mask = (1u << m) - 1u;

    const int max_direct_slots =
        (smem_words << 2) < k_union_direct_max_slots ? (smem_words << 2) : k_union_direct_max_slots;
    const int max_bitmap_slots = (smem_words << 5) < k_union_large_bitmap_slots
                                     ? (smem_words << 5)
                                     : k_union_large_bitmap_slots;
    const int64_t n_slots64 = (p0 + m + compress_ratio - 1) / compress_ratio;
    if (n_slots64 <= static_cast<int64_t>(max_direct_slots)) {
        const int n_slots = static_cast<int>(n_slots64);
        const int n_words = (n_slots + 3) >> 2;
        const int n_vec4 = (n_words + 3) >> 2;
        auto* const s_vec4 = reinterpret_cast<uint4*>(s_dyn);
        for (int i = tid; i < n_vec4; i += k_union_nt) {
            s_vec4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < m) {
            const int ctx_mi =
                (is_tree && tree_depths != nullptr)
                    ? static_cast<int>(p0 + __ldg(&tree_depths[tid]) + 1)
                    : static_cast<int>(p0 + tid + 1);
            s_n_pool[tid] = qsa_committed_blocks(p0, tid, compress_ratio, is_tree);
            s_dense_q[tid] = (ctx_mi <= budget_tokens) ? 1u : 0u;
        }
        __syncthreads();

        for (int mi = 0; mi < m; ++mi) {
            const int n_pool_mi = s_n_pool[mi];
            const uint32_t qbit = 1u << mi;
            if (s_dense_q[mi] != 0u) {
                const int lim = n_pool_mi < top_blocks ? n_pool_mi : top_blocks;
                const int full_words = lim >> 2;
                const uint32_t qword = qbit * 0x01010101u;
                for (int w = tid; w < full_words; w += k_union_nt) {
                    atomicOr(&s_dyn[w], qword);
                }
                if (tid < (lim & 3)) {
                    atomicOr(&s_dyn[full_words], qbit << (tid << 3));
                }
            } else {
                const int32_t* const row =
                    selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
                for (int j = tid; j < top_blocks; j += k_union_nt) {
                    const int cand = __ldg(&row[j]);
                    if (cand >= 0 && cand < n_pool_mi) {
                        atomicOr(&s_dyn[cand >> 2], qbit << ((cand & 3) << 3));
                    }
                }
            }
        }
        if (is_tree) {
            const int b_tail = b_tail_lo + tid;
            if (b_tail <= b_tail_hi) {
                atomicOr(&s_dyn[b_tail >> 2], all_q_mask << ((b_tail & 3) << 3));
            }
        } else if (tid < m) {
            const int ctx_mi = static_cast<int>(p0 + tid + 1);
            if ((ctx_mi % compress_ratio) != 0) {
                const int b_tail = s_n_pool[tid];
                atomicOr(&s_dyn[b_tail >> 2], (1u << tid) << ((b_tail & 3) << 3));
            }
        }
        __syncthreads();

        const int w_chunk = (((n_words + k_union_nw - 1) / k_union_nw) + 31) & ~31;
        const int w_lo = (warp * w_chunk < n_words) ? (warp * w_chunk) : n_words;
        const int w_hi = (w_lo + w_chunk < n_words) ? (w_lo + w_chunk) : n_words;

        uint32_t my_cnt = 0u;
        for (int w = w_lo + lane; w < w_hi; w += 32) {
            const uint32_t v = s_dyn[w];
            if (v != 0u) my_cnt += nonzero_byte_count(v);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, o);
        }
        if (lane == 0) s_warp_cnt[warp] = my_cnt;
        __syncthreads();

        uint32_t warp_base = 0u;
        uint32_t total_u = 0u;
#pragma unroll
        for (int w = 0; w < k_union_nw; ++w) {
            const uint32_t wc = s_warp_cnt[w];
            if (w < warp) warp_base += wc;
            total_u += wc;
        }
        const int total_out = static_cast<int>(total_u);
        if (tid == 0) *union_count = total_out;
        if (total_out == 0) return;

        for (int base = w_lo; base < w_hi; base += 32) {
            const int w = base + lane;
            const uint32_t v = (w < w_hi) ? s_dyn[w] : 0u;
            if (__any_sync(0xFFFFFFFFu, v != 0u)) {
                const uint32_t c = (v != 0u) ? nonzero_byte_count(v) : 0u;
                uint32_t scan = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, d);
                    if (lane >= d) scan += prev;
                }
                const uint32_t chunk_sum = __shfl_sync(0xFFFFFFFFu, scan, 31);
                uint32_t dst = warp_base + (scan - c);
                if (v != 0u) {
                    const int blk_base = w << 2;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t m8 = (v >> (b << 3)) & 0xFFu;
                        if (m8 != 0u) {
                            union_blocks[dst] = blk_base + b;
                            union_masks[dst] = static_cast<uint8_t>(m8);
                            ++dst;
                        }
                    }
                }
                warp_base += chunk_sum;
            }
        }
        return;
    }

    if (n_slots64 <= static_cast<int64_t>(max_bitmap_slots)) {
        const int n_slots = static_cast<int>(n_slots64);
        const int n_words = (n_slots + 31) >> 5;
        const int n_vec4 = (n_words + 3) >> 2;
        auto* const s_vec4 = reinterpret_cast<uint4*>(s_dyn);
        for (int i = tid; i < n_vec4; i += k_union_nt) {
            s_vec4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < m) {
            const int ctx_mi =
                (is_tree && tree_depths != nullptr)
                    ? static_cast<int>(p0 + __ldg(&tree_depths[tid]) + 1)
                    : static_cast<int>(p0 + tid + 1);
            s_n_pool[tid] = qsa_committed_blocks(p0, tid, compress_ratio, is_tree);
            s_dense_q[tid] = (ctx_mi <= budget_tokens) ? 1u : 0u;
        }
        __syncthreads();

        for (int mi = 0; mi < m; ++mi) {
            const int n_pool_mi = s_n_pool[mi];
            if (s_dense_q[mi] != 0u) {
                const int lim = n_pool_mi < top_blocks ? n_pool_mi : top_blocks;
                const int full_words = lim >> 5;
                for (int w = tid; w < full_words; w += k_union_nt) {
                    atomicOr(&s_dyn[w], 0xFFFFFFFFu);
                }
                if (tid == 0 && (lim & 31) != 0) {
                    atomicOr(&s_dyn[full_words], (1u << (lim & 31)) - 1u);
                }
            } else {
                const int32_t* const row =
                    selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
                for (int j = tid; j < top_blocks; j += k_union_nt) {
                    const int cand = __ldg(&row[j]);
                    if (cand >= 0 && cand < n_pool_mi) {
                        atomicOr(&s_dyn[cand >> 5], 1u << (cand & 31));
                    }
                }
            }
        }
        if (is_tree) {
            const int b_tail = b_tail_lo + tid;
            if (b_tail <= b_tail_hi) {
                atomicOr(&s_dyn[b_tail >> 5], 1u << (b_tail & 31));
            }
        } else if (tid < m) {
            const int ctx_mi = static_cast<int>(p0 + tid + 1);
            if ((ctx_mi % compress_ratio) != 0) {
                const int b_tail = s_n_pool[tid];
                atomicOr(&s_dyn[b_tail >> 5], 1u << (b_tail & 31));
            }
        }
        __syncthreads();

        const int w_chunk = (((n_words + k_union_nw - 1) / k_union_nw) + 31) & ~31;
        const int w_lo = (warp * w_chunk < n_words) ? (warp * w_chunk) : n_words;
        const int w_hi = (w_lo + w_chunk < n_words) ? (w_lo + w_chunk) : n_words;

        uint32_t my_cnt = 0u;
        for (int w = w_lo + lane; w < w_hi; w += 32) {
            my_cnt += static_cast<uint32_t>(__popc(s_dyn[w]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            my_cnt += __shfl_xor_sync(0xFFFFFFFFu, my_cnt, o);
        }
        if (lane == 0) s_warp_cnt[warp] = my_cnt;
        __syncthreads();

        uint32_t warp_base = 0u;
        uint32_t total_u = 0u;
#pragma unroll
        for (int w = 0; w < k_union_nw; ++w) {
            const uint32_t wc = s_warp_cnt[w];
            if (w < warp) warp_base += wc;
            total_u += wc;
        }
        const int total_out = static_cast<int>(total_u);
        if (tid == 0) *union_count = total_out;
        if (total_out == 0) return;

        for (int base = w_lo; base < w_hi; base += 32) {
            const int w = base + lane;
            uint32_t v = (w < w_hi) ? s_dyn[w] : 0u;
            if (__any_sync(0xFFFFFFFFu, v != 0u)) {
                const uint32_t c = static_cast<uint32_t>(__popc(v));
                uint32_t scan = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, d);
                    if (lane >= d) scan += prev;
                }
                const uint32_t chunk_sum = __shfl_sync(0xFFFFFFFFu, scan, 31);
                uint32_t dst = warp_base + (scan - c);
                const int blk_base = w << 5;
                while (v != 0u) {
                    const int bit = __ffs(v) - 1;
                    union_blocks[dst++] = blk_base + bit;
                    v &= (v - 1u);
                }
                warp_base += chunk_sum;
            }
        }
        __syncthreads();

        const int mask_words = (total_out + 3) >> 2;
        uint32_t* const s_masks = s_dyn;
        for (int i = tid; i < mask_words; i += k_union_nt) {
            s_masks[i] = 0u;
        }
        int32_t* const s_ublocks = reinterpret_cast<int32_t*>(s_dyn + mask_words);
        const bool stage_ublocks = (mask_words + total_out <= smem_words);
        if (stage_ublocks) {
            for (int i = tid; i < total_out; i += k_union_nt) {
                s_ublocks[i] = union_blocks[i];
            }
        }
        __syncthreads();

        const int32_t* const ublocks = stage_ublocks ? s_ublocks : union_blocks;
        for (int mi = 0; mi < m; ++mi) {
            const int n_pool_mi = s_n_pool[mi];
            const uint32_t qbit = 1u << mi;
            if (s_dense_q[mi] != 0u) {
                const int lim = n_pool_mi < top_blocks ? n_pool_mi : top_blocks;
                for (int j = tid; j < lim; j += k_union_nt) {
                    atomicOr(&s_masks[j >> 2], qbit << ((j & 3) << 3));
                }
            } else {
                const int32_t* const row =
                    selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
                for (int j = tid; j < top_blocks; j += k_union_nt) {
                    const int cand = __ldg(&row[j]);
                    if (cand >= 0 && cand < n_pool_mi) {
                        const int pos = find_sorted_block(ublocks, total_out, cand);
                        if (pos < total_out && ublocks[pos] == cand) {
                            atomicOr(&s_masks[pos >> 2], qbit << ((pos & 3) << 3));
                        }
                    }
                }
            }
        }
        if (is_tree) {
            const int b_tail = b_tail_lo + tid;
            if (b_tail <= b_tail_hi) {
                const int pos = find_sorted_block(ublocks, total_out, b_tail);
                if (pos < total_out && ublocks[pos] == b_tail) {
                    atomicOr(&s_masks[pos >> 2], all_q_mask << ((pos & 3) << 3));
                }
            }
        } else if (tid < m) {
            const int ctx_mi = static_cast<int>(p0 + tid + 1);
            if ((ctx_mi % compress_ratio) != 0) {
                const int b_tail = s_n_pool[tid];
                const int pos = find_sorted_block(ublocks, total_out, b_tail);
                if (pos < total_out && ublocks[pos] == b_tail) {
                    atomicOr(&s_masks[pos >> 2], (1u << tid) << ((pos & 3) << 3));
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < total_out; i += k_union_nt) {
            union_masks[i] = static_cast<uint8_t>((s_masks[i >> 2] >> ((i & 3) << 3)) & 0xFFu);
        }
        return;
    }

    uint32_t* const s_keys = s_dyn;
    uint32_t* const s_masks = s_dyn + k_union_max_keys;

    const int total_in = m * top_blocks;
    int pad_n = 1;
    while (pad_n < total_in) pad_n <<= 1;

    for (int i = tid; i < pad_n; i += k_union_nt) {
        uint32_t key = k_union_invalid_key;
        if (i < total_in) {
            const int mi = i / top_blocks;
            const int j = i - mi * top_blocks;
            const int ctx_mi =
                (is_tree && tree_depths != nullptr)
                    ? static_cast<int>(p0 + __ldg(&tree_depths[mi]) + 1)
                    : static_cast<int>(p0 + mi + 1);
            const int n_pool_mi = qsa_committed_blocks(p0, mi, compress_ratio, is_tree);
            int blk = -1;
            if (ctx_mi <= budget_tokens) {
                if (j < n_pool_mi) blk = j;
            } else {
                const int cand = selected_blocks[static_cast<std::size_t>(mi) * top_blocks + j];
                if (cand >= 0 && cand < n_pool_mi) blk = cand;
            }
            if (blk >= 0) {
                key = (static_cast<uint32_t>(blk) << 3) | static_cast<uint32_t>(mi);
            }
        }
        s_keys[i] = key;
    }

    const int mask_words = (total_in + m + 3) >> 2;
    for (int i = tid; i < mask_words; i += k_union_nt) s_masks[i] = 0u;
    __syncthreads();

    const int half = pad_n >> 1;
    for (int size = 2; size <= pad_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int low_mask = stride - 1;
            for (int p = tid; p < half; p += k_union_nt) {
                const int i = ((p & ~low_mask) << 1) | (p & low_mask);
                const int j = i | stride;
                const uint32_t a = s_keys[i];
                const uint32_t b = s_keys[j];
                const bool asc = ((i & size) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_keys[i] = b;
                    s_keys[j] = a;
                }
            }
            __syncthreads();
        }
    }

    uint32_t out_base = 0u;
    for (int base = 0; base < total_in; base += k_union_nt) {
        const int i = base + tid;
        const uint32_t k = (i < total_in) ? s_keys[i] : k_union_invalid_key;
        const bool is_valid = (k != k_union_invalid_key);
        const uint32_t blk = k >> 3;
        const bool is_head = is_valid && (i == 0 || blk != (s_keys[i - 1] >> 3));
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_head);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) s_warp_cnt[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wc = s_warp_cnt[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        if (is_valid) {
            const uint32_t my_out = out_base + w_off + lane_rank - (is_head ? 0u : 1u);
            if (is_head) union_blocks[my_out] = static_cast<int32_t>(blk);
            atomicOr(&s_masks[my_out >> 2], (1u << (k & 7u)) << ((my_out & 3u) << 3));
        }
        out_base += chunk_total;
        __syncthreads();
    }

    if (tid == 0) {
        const int u_pool = static_cast<int>(out_base);
        int u_cnt = u_pool;
        if (is_tree) {
            for (int b_tail = b_tail_lo; b_tail <= b_tail_hi; ++b_tail) {
                int found = -1;
                int lo = 0;
                int hi = u_pool;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (union_blocks[mid] < b_tail) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < u_pool && union_blocks[lo] == b_tail) {
                    found = lo;
                } else {
                    for (int k = u_pool; k < u_cnt; ++k) {
                        if (union_blocks[k] == b_tail) {
                            found = k;
                            break;
                        }
                    }
                }
                if (found < 0) {
                    found = u_cnt++;
                    union_blocks[found] = b_tail;
                }
                s_masks[found >> 2] |= all_q_mask << ((found & 3) << 3);
            }
        } else {
            for (int mi = 0; mi < m; ++mi) {
                const int ctx_mi = static_cast<int>(p0 + mi + 1);
                if ((ctx_mi % compress_ratio) == 0) continue;
                const int b_tail = qsa_committed_blocks(p0, mi, compress_ratio, false);
                int found = -1;
                int lo = 0;
                int hi = u_pool;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (union_blocks[mid] < b_tail) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < u_pool && union_blocks[lo] == b_tail) {
                    found = lo;
                } else {
                    for (int k = u_pool; k < u_cnt; ++k) {
                        if (union_blocks[k] == b_tail) {
                            found = k;
                            break;
                        }
                    }
                }
                if (found < 0) {
                    found = u_cnt++;
                    union_blocks[found] = b_tail;
                }
                s_masks[found >> 2] |= (1u << mi) << ((found & 3) << 3);
            }
        }
        s_final_count = u_cnt;
    }
    __syncthreads();

    const int u_final = s_final_count;
    for (int i = tid; i < u_final; i += k_union_nt) {
        union_masks[i] = static_cast<uint8_t>((s_masks[i >> 2] >> ((i & 3) << 3)) & 0xFFu);
    }
    if (tid == 0) *union_count = u_final;
}

__global__ void __launch_bounds__(k_union_nt, 1)
gqa_build_sparse_union_kernel(const int32_t* __restrict__ selected_blocks, int m, int top_blocks,
                              int compress_ratio, int budget_tokens, int64_t pos0_val,
                              const int64_t* __restrict__ pos_dev,
                              const uint64_t* __restrict__ tree_ancestor_masks,
                              const int32_t* __restrict__ tree_depths, int smem_words,
                              int32_t* __restrict__ union_blocks, uint8_t* __restrict__ union_masks,
                              int32_t* __restrict__ union_count) {
    extern __shared__ __align__(16) uint32_t s_dyn[];
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    gqa_build_sparse_union_cta(selected_blocks, m, top_blocks, compress_ratio, budget_tokens, p0,
                               tree_ancestor_masks, tree_depths, smem_words, s_dyn, union_blocks,
                               union_masks, union_count);
}

__global__ void __launch_bounds__(k_union_nt, 1)
gqa_build_sparse_union_batched_kernel(const int32_t* __restrict__ selected_blocks, int m_stride,
                                      int top_blocks, int compress_ratio, int budget_tokens,
                                      const AttnLaneControl* __restrict__ lanes_dev,
                                      const uint64_t* __restrict__ tree_ancestor_masks,
                                      const int32_t* __restrict__ tree_depths, int tree_stride,
                                      int smem_words, void* union_scratch,
                                      std::size_t lane_union_bytes) {
    extern __shared__ __align__(16) uint32_t s_dyn[];
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int32_t* const sel_lane =
        selected_blocks + static_cast<std::size_t>(b * m_stride) * top_blocks;
    const uint64_t* const lane_masks =
        tree_ancestor_masks != nullptr
            ? (tree_ancestor_masks + static_cast<std::size_t>(b) * tree_stride)
            : nullptr;
    const int32_t* const lane_depths =
        tree_depths != nullptr ? (tree_depths + static_cast<std::size_t>(b) * tree_stride)
                               : nullptr;
    void* const lane_ptr =
        static_cast<char*>(union_scratch) + static_cast<std::size_t>(b) * lane_union_bytes;
    const SparseUnionViews uv = sparse_union_views(lane_ptr, m_stride, top_blocks);
    gqa_build_sparse_union_cta(sel_lane, m_lane, top_blocks, compress_ratio, budget_tokens,
                               ctrl.pos0, lane_masks, lane_depths, smem_words, s_dyn, uv.blocks,
                               uv.masks, uv.count);
}

__device__ __forceinline__ void split_tile_range(int total_toks, int eff_splits, int sp, int& s_lo,
                                                 int& s_hi) {
    const int n_tiles = (total_toks + k_multi_tile - 1) / k_multi_tile;
    const int base_tiles = n_tiles / eff_splits;
    const int rem_tiles = n_tiles - base_tiles * eff_splits;
    const int tile_lo = sp * base_tiles + (sp < rem_tiles ? sp : rem_tiles);
    const int tile_cnt = base_tiles + (sp < rem_tiles ? 1 : 0);
    s_lo = tile_lo * k_multi_tile;
    const int s_hi_raw = (tile_lo + tile_cnt) * k_multi_tile;
    s_hi = (s_hi_raw < total_toks) ? s_hi_raw : total_toks;
}

template <class Tag>
__device__ __forceinline__ bool gqa_decode_sparse_multi_compute(
    char* smc, const uint16_t* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
    const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads, int kv_heads,
    int m, int part_splits, int lane_splits, int sp, int g, int64_t p0,
    const int32_t* __restrict__ union_blocks, const uint8_t* __restrict__ union_masks,
    const int32_t* __restrict__ union_count, int compress_ratio, uint32_t r_mul,
    const uint64_t* __restrict__ tree_ancestor_masks, float scale_log2e, float (&acc)[16][4],
    float& m0, float& m1, float& l0, float& l1, bool& inactive_split) {
    using S = GqaMultiSmem<Tag::k_is_seal>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gqa = q_heads / kv_heads;
    const bool is_tree = (tree_ancestor_masks != nullptr);
    const uint64_t tree_mask = (is_tree && warp < m) ? __ldg(&tree_ancestor_masks[warp]) : 0ULL;

    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const int u_cnt = *union_count;
    const bool is_dense = (u_cnt < 0);
    const int total_toks = is_dense ? cache_len : (u_cnt * compress_ratio);

    const int n_tiles = (total_toks + k_multi_tile - 1) / k_multi_tile;
    const int eff_splits =
        (lane_splits == 1 || total_toks <= k_multi_tile) ? 1 : min(lane_splits, n_tiles);
    if (part_splits > 1 && sp >= eff_splits) {
        inactive_split = true;
        return false;
    }
    inactive_split = false;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<2>(s_lut, tid, k_gqa_nt);
        }
    }

    if (warp < m) {
        gqa_multi_stage_q<Tag::k_is_seal>(s_q, q, q_heads, g, gqa, warp, lane);
    }
    __syncthreads();

    int s_lo = 0;
    int s_hi = 0;
    split_tile_range(total_toks, eff_splits, sp, s_lo, s_hi);
    const int ctx_len_w = static_cast<int>(p0 + warp + 1);

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    m0 = k_neg_init;
    m1 = k_neg_init;
    l0 = 0.0f;
    l1 = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_multi_tile) {
        const int slot0 = 2 * warp;
        const int slot1 = slot0 + 1;
        const int t_idx0 = base + slot0;
        const int t_idx1 = base + slot1;
        int kv_tok0 = -1;
        int kv_tok1 = -1;
        uint32_t mask0 = 0u;
        uint32_t mask1 = 0u;
        if (t_idx0 < s_hi) {
            if (is_dense) {
                kv_tok0 = t_idx0;
                mask0 = 0xFFu;
                if (t_idx1 < s_hi) {
                    kv_tok1 = t_idx1;
                    mask1 = 0xFFu;
                }
            } else {
                const int u0 =
                    (r_mul == 0u)
                        ? t_idx0
                        : static_cast<int>(__umulhi(static_cast<uint32_t>(t_idx0), r_mul));
                const int off0 = t_idx0 - u0 * compress_ratio;
                const int cand0 = __ldg(union_blocks + u0) * compress_ratio + off0;
                const uint32_t m0_u = static_cast<uint32_t>(__ldg(union_masks + u0));
                if (cand0 < cache_len) {
                    kv_tok0 = cand0;
                    mask0 = m0_u;
                }
                if (t_idx1 < s_hi) {
                    if (off0 + 1 < compress_ratio) {
                        const int cand1 = cand0 + 1;
                        if (cand1 < cache_len) {
                            kv_tok1 = cand1;
                            mask1 = m0_u;
                        }
                    } else {
                        const int u1 = u0 + 1;
                        const int cand1 = __ldg(union_blocks + u1) * compress_ratio;
                        if (cand1 < cache_len) {
                            kv_tok1 = cand1;
                            mask1 = static_cast<uint32_t>(__ldg(union_masks + u1));
                        }
                    }
                }
            }
        }
        uint16_t* const dk0 = s_k + slot0 * k_multi_stride;
        uint16_t* const dv0 = s_v + slot0 * k_multi_stride;
        uint16_t* const dk1 = s_k + slot1 * k_multi_stride;
        uint16_t* const dv1 = s_v + slot1 * k_multi_stride;
        if (lane == 0) {
            *reinterpret_cast<uint2*>(dk0 + k_gqa_d) =
                make_uint2(static_cast<uint32_t>(kv_tok0), mask0);
            *reinterpret_cast<uint2*>(dk1 + k_gqa_d) =
                make_uint2(static_cast<uint32_t>(kv_tok1), mask1);
        }
        load_gqa_kv_pair_bf16<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                   kv_heads, g, kv_tok0, kv_tok1, boundary, s_lut, lane, dk0, dv0,
                                   dk1, dv1);
        __syncthreads();

        if (warp < m) {
            const uint2 meta0 =
                *reinterpret_cast<const uint2*>(s_k + gid * k_multi_stride + k_gqa_d);
            const uint2 meta1 =
                *reinterpret_cast<const uint2*>(s_k + (gid + 8) * k_multi_stride + k_gqa_d);
            const int tok0 = static_cast<int>(meta0.x);
            const int tok1 = static_cast<int>(meta1.x);
            const uint32_t wbit = 1u << warp;
            const bool v0 =
                tree_tok_visible(tok0, p0, warp, tree_mask, is_tree) && ((meta0.y & wbit) != 0u);
            const bool v1 =
                tree_tok_visible(tok1, p0, warp, tree_mask, is_tree) && ((meta1.y & wbit) != 0u);

            if (__any_sync(0xFFFFFFFFu, v0 || v1)) {
                const int k_ldm_row = lane & 15;
                const int k_ldm_sub = (lane >> 4) << 3;
                const int q_ldm_row = warp * 8 + (lane & 7);
                const int q_ldm_sub = ((lane >> 3) & 1) << 3;
                const int v_ldm_row = ((lane >> 4) << 3) | (lane & 7);
                const int v_ldm_sub = ((lane >> 3) & 1) << 3;

                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t ak[4];
                    uint32_t qb[2];
                    ldmatrix_x4(ak, s_k + k_ldm_row * k_multi_stride + ks * 16 + k_ldm_sub);
                    ldmatrix_x2(qb, s_q + q_ldm_row * k_multi_stride + ks * 16 + q_ldm_sub);
                    mma_m16n8k16_bf16(sc, ak, qb[0], qb[1]);
                }

                sc[0] = v0 ? (sc[0] * scale_log2e) : k_neg_init;
                sc[1] = v0 ? (sc[1] * scale_log2e) : k_neg_init;
                sc[2] = v1 ? (sc[2] * scale_log2e) : k_neg_init;
                sc[3] = v1 ? (sc[3] * scale_log2e) : k_neg_init;

                float mx0 = fmaxf(sc[0], sc[2]);
                float mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
                }
                const float mn0 = fmaxf(m0, mx0);
                const float mn1 = fmaxf(m1, mx1);
                const float fac0 = (mn0 > m0) ? ex2_approx_ftz(m0 - mn0) : 1.0f;
                const float fac1 = (mn1 > m1) ? ex2_approx_ftz(m1 - mn1) : 1.0f;
                if (__any_sync(0xFFFFFFFFu, (mn0 > m0) || (mn1 > m1))) {
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        acc[dt][0] *= fac0;
                        acc[dt][1] *= fac1;
                        acc[dt][2] *= fac0;
                        acc[dt][3] *= fac1;
                    }
                }
                l0 *= fac0;
                l1 *= fac1;
                m0 = mn0;
                m1 = mn1;

                const float p0v = v0 ? ex2_approx_ftz(sc[0] - m0) : 0.0f;
                const float p1v = v0 ? ex2_approx_ftz(sc[1] - m1) : 0.0f;
                const float p2v = v1 ? ex2_approx_ftz(sc[2] - m0) : 0.0f;
                const float p3v = v1 ? ex2_approx_ftz(sc[3] - m1) : 0.0f;
                l0 += p0v + p2v;
                l1 += p1v + p3v;

                const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0v, p1v));
                const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2v, p3v));

#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    uint32_t av[4];
                    ldmatrix_x4_trans(av, s_v + v_ldm_row * k_multi_stride + dt * 16 + v_ldm_sub);
                    mma_m16n8k16_bf16(acc[dt], av, pb0, pb1);
                }
            }
        }
        __syncthreads();
    }

    return warp < m;
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_sparse_multi_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                               int gate_head_stride, int gate_row_stride,
                               const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                               const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                               const void* __restrict__ v_sink, const void* __restrict__ k_win,
                               const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                               int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                               const int32_t* __restrict__ union_blocks,
                               const uint8_t* __restrict__ union_masks,
                               const int32_t* __restrict__ union_count, int compress_ratio,
                               uint32_t r_mul, const uint64_t* __restrict__ tree_ancestor_masks,
                               float scale_log2e, float* __restrict__ partials,
                               uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                               float* __restrict__ out_q8_ds) {
    using S = GqaMultiSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    float acc[16][4];
    float m0, m1, l0, l1;
    bool inactive_split = false;
    const bool active_warp = gqa_decode_sparse_multi_compute<Tag>(
        smc, q, k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win, q_heads, kv_heads, m,
        splits, splits, sp, g, p0, union_blocks, union_masks, union_count, compress_ratio, r_mul,
        tree_ancestor_masks, scale_log2e, acc, m0, m1, l0, l1, inactive_split);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    if (inactive_split) {
        if (warp < m && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const p_row =
                partials +
                (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }
    if (!active_warp) return;
    gqa_multi_store_output<Tag::k_is_seal>(
        acc, m0, m1, l0, l1, reinterpret_cast<float*>(smc + S::k_k_off) + warp * k_gqa_d, gate,
        gate_head_stride, gate_row_stride, q_heads, g, gqa, splits, sp, warp, lane, partials, out,
        out_q8_qs, out_q8_ds, 0);
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, Tag::k_is_seal ? 1 : 2)
gqa_decode_sparse_multi_batched_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, int q_heads, int kv_heads, int m_stride, int max_splits,
    const AttnLaneControl* __restrict__ lanes_dev, const AttnSlotPointers* __restrict__ slots_dev,
    void* union_scratch, std::size_t lane_union_bytes, int top_blocks, int compress_ratio,
    uint32_t r_mul, const uint64_t* __restrict__ tree_ancestor_masks, int tree_stride,
    float scale_log2e, float* __restrict__ partials, uint16_t* __restrict__ out,
    int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    using S = GqaMultiSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];
    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    if (!ctrl.active || m_lane <= 0) {
        if (max_splits == 1) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (warp < m_stride) {
                const int gqa = q_heads / kv_heads;
                const int head0 = (b * m_stride + warp) * q_heads + g * gqa;
                for (int ql = 0; ql < gqa; ++ql) {
                    zero_gqa_head_out(out, out_q8_qs, out_q8_ds, head0 + ql, lane);
                }
            }
        }
        return;
    }

    const int lane_splits = clamp_lane_splits(ctrl.eff_splits, max_splits);
    if (sp >= lane_splits) return;

    if (max_splits == 1 && m_lane < m_stride) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp >= m_lane && warp < m_stride) {
            const int gqa = q_heads / kv_heads;
            const int head0 = (b * m_stride + warp) * q_heads + g * gqa;
            for (int ql = 0; ql < gqa; ++ql) {
                zero_gqa_head_out(out, out_q8_qs, out_q8_ds, head0 + ql, lane);
            }
        }
    }

    float acc[16][4];
    float m0, m1, l0, l1;
    bool inactive_split = false;
    bool active_warp = false;
    {
        const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
        void* const u_ptr =
            static_cast<char*>(union_scratch) + static_cast<std::size_t>(b) * lane_union_bytes;
        const SparseUnionViews uv = sparse_union_views(u_ptr, m_stride, top_blocks);
        const uint16_t* const q_lane =
            q + static_cast<std::size_t>(b * m_stride) * q_heads * k_gqa_d;
        const uint64_t* const lane_masks =
            tree_ancestor_masks != nullptr
                ? (tree_ancestor_masks + static_cast<std::size_t>(b) * tree_stride)
                : nullptr;
        active_warp = gqa_decode_sparse_multi_compute<Tag>(
            smc, q_lane, slot.k_cache, slot.v_cache, slot.aux_cache, slot.k_sink, slot.v_sink,
            slot.k_win, slot.v_win, q_heads, kv_heads, m_lane, max_splits, lane_splits, sp, g,
            ctrl.pos0, uv.blocks, uv.masks, uv.count, compress_ratio, r_mul, lane_masks,
            scale_log2e, acc, m0, m1, l0, l1, inactive_split);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    if (inactive_split) {
        if (warp < m_lane && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const partials_lane =
                partials + static_cast<std::size_t>(blockIdx.z) * m_stride * q_heads * max_splits *
                               k_part_stride;
            float* const p_row =
                partials_lane +
                (static_cast<std::size_t>(warp * q_heads + hq) * max_splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }
    if (!active_warp) return;

    const int row_base = static_cast<int>(blockIdx.z) * m_stride;
    const uint16_t* const gate_lane =
        gate != nullptr ? (gate + static_cast<std::size_t>(row_base) * gate_row_stride) : nullptr;
    float* const partials_lane =
        partials != nullptr
            ? (partials + static_cast<std::size_t>(blockIdx.z) * m_stride * q_heads * max_splits *
                              k_part_stride)
            : nullptr;
    uint16_t* const out_lane = out + static_cast<std::size_t>(row_base) * q_heads * k_gqa_d;

    gqa_multi_store_output<Tag::k_is_seal>(
        acc, m0, m1, l0, l1, reinterpret_cast<float*>(smc + S::k_k_off) + warp * k_gqa_d,
        gate_lane, gate_head_stride, gate_row_stride, q_heads, g, gqa, max_splits, sp, warp, lane,
        partials_lane, out_lane, out_q8_qs, out_q8_ds, row_base * q_heads);
}

template <class Tag>
__device__ __forceinline__ bool gqa_decode_dense_multi_compute(
    char* smc, const uint16_t* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
    const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads, int kv_heads,
    int m, int part_splits, int lane_splits, int sp, int g, int64_t p0,
    const uint64_t* __restrict__ tree_ancestor_masks, float scale_log2e, float (&acc)[16][4],
    float& m0, float& m1, float& l0, float& l1, bool& inactive_split) {
    using S = GqaMultiSmem<Tag::k_is_seal>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gqa = q_heads / kv_heads;
    const bool is_tree = (tree_ancestor_masks != nullptr);
    const uint64_t tree_mask = (is_tree && warp < m) ? __ldg(&tree_ancestor_masks[warp]) : 0ULL;

    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const int n_tiles = (cache_len + k_multi_tile - 1) / k_multi_tile;
    const int eff_splits =
        (lane_splits == 1 || cache_len <= k_multi_tile) ? 1 : min(lane_splits, n_tiles);
    if (part_splits > 1 && sp >= eff_splits) {
        inactive_split = true;
        return false;
    }
    inactive_split = false;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<2>(s_lut, tid, k_gqa_nt);
        }
    }

    if (warp < m) {
        gqa_multi_stage_q<Tag::k_is_seal>(s_q, q, q_heads, g, gqa, warp, lane);
    }
    __syncthreads();

    int s_lo = 0;
    int s_hi = 0;
    split_tile_range(cache_len, eff_splits, sp, s_lo, s_hi);
    const int ctx_len_w = static_cast<int>(p0 + warp + 1);

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    m0 = k_neg_init;
    m1 = k_neg_init;
    l0 = 0.0f;
    l1 = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_multi_tile) {
        const int n_tile = (s_hi - base < k_multi_tile) ? (s_hi - base) : k_multi_tile;
        const int slot0 = 2 * warp;
        const int slot1 = slot0 + 1;
        const int kv_tok0 = (slot0 < n_tile) ? (base + slot0) : -1;
        const int kv_tok1 = (slot1 < n_tile) ? (base + slot1) : -1;
        uint16_t* const dk0 = s_k + slot0 * k_multi_stride;
        uint16_t* const dv0 = s_v + slot0 * k_multi_stride;
        uint16_t* const dk1 = s_k + slot1 * k_multi_stride;
        uint16_t* const dv1 = s_v + slot1 * k_multi_stride;
        load_gqa_kv_pair_bf16<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                   kv_heads, g, kv_tok0, kv_tok1, boundary, s_lut, lane, dk0, dv0,
                                   dk1, dv1);
        __syncthreads();

        if (warp < m && (is_tree ? (base < cache_len) : (base < ctx_len_w))) {
            const int tok0 = base + gid;
            const int tok1 = base + gid + 8;
            const bool v0 = (tok0 < s_hi) && tree_tok_visible(tok0, p0, warp, tree_mask, is_tree);
            const bool v1 = (tok1 < s_hi) && tree_tok_visible(tok1, p0, warp, tree_mask, is_tree);

            if (__any_sync(0xFFFFFFFFu, v0 || v1)) {
                const int k_ldm_row = lane & 15;
                const int k_ldm_sub = (lane >> 4) << 3;
                const int q_ldm_row = warp * 8 + (lane & 7);
                const int q_ldm_sub = ((lane >> 3) & 1) << 3;
                const int v_ldm_row = ((lane >> 4) << 3) | (lane & 7);
                const int v_ldm_sub = ((lane >> 3) & 1) << 3;

                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t ak[4];
                    uint32_t qb[2];
                    ldmatrix_x4(ak, s_k + k_ldm_row * k_multi_stride + ks * 16 + k_ldm_sub);
                    ldmatrix_x2(qb, s_q + q_ldm_row * k_multi_stride + ks * 16 + q_ldm_sub);
                    mma_m16n8k16_bf16(sc, ak, qb[0], qb[1]);
                }

                sc[0] = v0 ? (sc[0] * scale_log2e) : k_neg_init;
                sc[1] = v0 ? (sc[1] * scale_log2e) : k_neg_init;
                sc[2] = v1 ? (sc[2] * scale_log2e) : k_neg_init;
                sc[3] = v1 ? (sc[3] * scale_log2e) : k_neg_init;

                float mx0 = fmaxf(sc[0], sc[2]);
                float mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
                }
                const float mn0 = fmaxf(m0, mx0);
                const float mn1 = fmaxf(m1, mx1);
                const float fac0 = (mn0 > m0) ? ex2_approx_ftz(m0 - mn0) : 1.0f;
                const float fac1 = (mn1 > m1) ? ex2_approx_ftz(m1 - mn1) : 1.0f;
                if (__any_sync(0xFFFFFFFFu, (mn0 > m0) || (mn1 > m1))) {
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        acc[dt][0] *= fac0;
                        acc[dt][1] *= fac1;
                        acc[dt][2] *= fac0;
                        acc[dt][3] *= fac1;
                    }
                }
                l0 *= fac0;
                l1 *= fac1;
                m0 = mn0;
                m1 = mn1;

                const float p0v = v0 ? ex2_approx_ftz(sc[0] - m0) : 0.0f;
                const float p1v = v0 ? ex2_approx_ftz(sc[1] - m1) : 0.0f;
                const float p2v = v1 ? ex2_approx_ftz(sc[2] - m0) : 0.0f;
                const float p3v = v1 ? ex2_approx_ftz(sc[3] - m1) : 0.0f;
                l0 += p0v + p2v;
                l1 += p1v + p3v;

                const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0v, p1v));
                const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2v, p3v));

#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    uint32_t av[4];
                    ldmatrix_x4_trans(av, s_v + v_ldm_row * k_multi_stride + dt * 16 + v_ldm_sub);
                    mma_m16n8k16_bf16(acc[dt], av, pb0, pb1);
                }
            }
        }
        __syncthreads();
    }

    return warp < m;
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_dense_multi_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                              int gate_head_stride, int gate_row_stride,
                              const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                              const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                              const void* __restrict__ v_sink, const void* __restrict__ k_win,
                              const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                              int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                              const uint64_t* __restrict__ tree_ancestor_masks, float scale_log2e,
                              float* __restrict__ partials, uint16_t* __restrict__ out,
                              int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    using S = GqaMultiSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    float acc[16][4];
    float m0, m1, l0, l1;
    bool inactive_split = false;
    const bool active_warp = gqa_decode_dense_multi_compute<Tag>(
        smc, q, k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win, q_heads, kv_heads, m,
        splits, splits, sp, g, p0, tree_ancestor_masks, scale_log2e, acc, m0, m1, l0, l1,
        inactive_split);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    if (inactive_split) {
        if (warp < m && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const p_row =
                partials +
                (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }
    if (!active_warp) return;
    gqa_multi_store_output<Tag::k_is_seal>(
        acc, m0, m1, l0, l1, reinterpret_cast<float*>(smc + S::k_k_off) + warp * k_gqa_d, gate,
        gate_head_stride, gate_row_stride, q_heads, g, gqa, splits, sp, warp, lane, partials, out,
        out_q8_qs, out_q8_ds, 0);
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, Tag::k_is_seal ? 1 : 2)
gqa_decode_dense_multi_batched_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, int q_heads, int kv_heads, int m_stride, int max_splits,
    const AttnLaneControl* __restrict__ lanes_dev, const AttnSlotPointers* __restrict__ slots_dev,
    const uint64_t* __restrict__ tree_ancestor_masks, int tree_stride, float scale_log2e,
    float* __restrict__ partials, uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_ds) {
    using S = GqaMultiSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];
    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    if (!ctrl.active || m_lane <= 0) {
        if (max_splits == 1) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (warp < m_stride) {
                const int gqa = q_heads / kv_heads;
                const int head0 = (b * m_stride + warp) * q_heads + g * gqa;
                for (int ql = 0; ql < gqa; ++ql) {
                    zero_gqa_head_out(out, out_q8_qs, out_q8_ds, head0 + ql, lane);
                }
            }
        }
        return;
    }

    const int lane_splits = clamp_lane_splits(ctrl.eff_splits, max_splits);
    if (sp >= lane_splits) return;

    if (max_splits == 1 && m_lane < m_stride) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp >= m_lane && warp < m_stride) {
            const int gqa = q_heads / kv_heads;
            const int head0 = (b * m_stride + warp) * q_heads + g * gqa;
            for (int ql = 0; ql < gqa; ++ql) {
                zero_gqa_head_out(out, out_q8_qs, out_q8_ds, head0 + ql, lane);
            }
        }
    }

    float acc[16][4];
    float m0, m1, l0, l1;
    bool inactive_split = false;
    bool active_warp = false;
    {
        const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
        const uint16_t* const q_lane =
            q + static_cast<std::size_t>(b * m_stride) * q_heads * k_gqa_d;
        const uint64_t* const lane_masks =
            tree_ancestor_masks != nullptr
                ? (tree_ancestor_masks + static_cast<std::size_t>(b) * tree_stride)
                : nullptr;
        active_warp = gqa_decode_dense_multi_compute<Tag>(
            smc, q_lane, slot.k_cache, slot.v_cache, slot.aux_cache, slot.k_sink, slot.v_sink,
            slot.k_win, slot.v_win, q_heads, kv_heads, m_lane, max_splits, lane_splits, sp, g,
            ctrl.pos0, lane_masks, scale_log2e, acc, m0, m1, l0, l1, inactive_split);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    if (inactive_split) {
        if (warp < m_lane && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const partials_lane =
                partials + static_cast<std::size_t>(blockIdx.z) * m_stride * q_heads * max_splits *
                               k_part_stride;
            float* const p_row =
                partials_lane +
                (static_cast<std::size_t>(warp * q_heads + hq) * max_splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }
    if (!active_warp) return;

    const int row_base = static_cast<int>(blockIdx.z) * m_stride;
    const uint16_t* const gate_lane =
        gate != nullptr ? (gate + static_cast<std::size_t>(row_base) * gate_row_stride) : nullptr;
    float* const partials_lane =
        partials != nullptr
            ? (partials + static_cast<std::size_t>(blockIdx.z) * m_stride * q_heads * max_splits *
                              k_part_stride)
            : nullptr;
    uint16_t* const out_lane = out + static_cast<std::size_t>(row_base) * q_heads * k_gqa_d;

    gqa_multi_store_output<Tag::k_is_seal>(
        acc, m0, m1, l0, l1, reinterpret_cast<float*>(smc + S::k_k_off) + warp * k_gqa_d,
        gate_lane, gate_head_stride, gate_row_stride, q_heads, g, gqa, max_splits, sp, warp, lane,
        partials_lane, out_lane, out_q8_qs, out_q8_ds, row_base * q_heads);
}

template <class Tag>
__device__ __forceinline__ void gqa_decode_cta(
    char* smc, const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
    int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
    const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads, int kv_heads,
    int m, int part_splits, int lane_splits, int sp, int g, int mi, int q_group, int64_t p0,
    const int32_t* __restrict__ selected_blocks, int top_blocks, int compress_ratio,
    int budget_tokens, const uint64_t* __restrict__ tree_ancestor_masks,
    const int32_t* __restrict__ tree_depths, float scale_log2e, float* __restrict__ partials,
    uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds,
    int q8_head_base) {
    using S = GqaSmem<Tag::k_is_seal>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = q_heads / kv_heads;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const bool is_tree = (tree_ancestor_masks != nullptr);
    const uint64_t tree_mask = is_tree ? __ldg(&tree_ancestor_masks[mi]) : 0ULL;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int ctx_eff =
        (is_tree && tree_depths != nullptr) ? static_cast<int>(p0 + __ldg(&tree_depths[mi]) + 1)
                                            : ctx_len;
    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_eff > budget_tokens);
    const int n_pool_blocks = qsa_committed_blocks(p0, mi, compress_ratio, is_tree);
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_end = is_tree ? cache_len : ctx_len;
    const int tail_len = tail_end - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : (is_tree ? cache_len : ctx_len);

    const int eff_splits =
        (lane_splits == 1 || total_slots <= 16)
            ? 1
            : min(lane_splits, (total_slots + 15) / 16);
    if (part_splits > 1 && sp >= eff_splits) {
        if (active_q && lane == 0) {
            float* const p_row =
                partials +
                (static_cast<std::size_t>(mi * q_heads + hq) * part_splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<2>(s_lut, tid, k_gqa_nt);
            __syncthreads();
        }
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const std::size_t q_off =
            (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int chunk = (total_slots + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_gqa_tile) {
        const int n_raw = (s_hi - base < k_gqa_tile) ? (s_hi - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse || is_tree) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (is_sparse) {
                        if (u < sel_tokens) {
                            const int blk_id = sel_row[u / compress_ratio];
                            if (blk_id >= 0 && blk_id < n_pool_blocks) {
                                tok = blk_id * compress_ratio + (u % compress_ratio);
                            }
                        } else {
                            tok = tail_start + (u - sel_tokens);
                        }
                    } else {
                        tok = u;
                    }
                    if (tree_tok_visible(tok, p0, mi, tree_mask, is_tree)) s_toks[cnt++] = tok;
                }
                while (cnt < k_gqa_tile) s_toks[cnt++] = -1;
            }
            __syncthreads();
            n_tile = 0;
            while (n_tile < n_raw && s_toks[n_tile] >= 0) ++n_tile;
        }

        if (n_tile > 0) {
            if (warp < n_tile) {
                const int kv_tok = (is_sparse || is_tree) ? s_toks[warp] : (base + warp);
                load_gqa_kv_token<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                       kv_heads, g, kv_tok, boundary, s_lut, lane,
                                       s_k + warp * k_gqa_d, s_v + warp * k_gqa_d);
            }
            __syncthreads();

            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    if (part_splits == 1) {
        const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs,
                                      out_q8_ds, q8_head_base + mi * q_heads + hq);
    } else {
        float* const p_row =
            partials +
            (static_cast<std::size_t>(mi * q_heads + hq) * part_splits + sp) * k_part_stride;
        *reinterpret_cast<float4*>(p_row + 4 * lane) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        if (lane == 0) {
            p_row[k_gqa_d] = m_max;
            p_row[k_gqa_d + 1] = l_sum;
        }
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                  int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
                  const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                  const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                  const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads,
                  int kv_heads, int m, int splits, int64_t pos0_val,
                  const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ selected_blocks,
                  int top_blocks, int compress_ratio, int budget_tokens,
                  const uint64_t* __restrict__ tree_ancestor_masks,
                  const int32_t* __restrict__ tree_depths, float scale_log2e,
                  float* __restrict__ partials, uint16_t* __restrict__ out,
                  int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    extern __shared__ __align__(16) char smc[];
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int z = static_cast<int>(blockIdx.z);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    gqa_decode_cta<Tag>(smc, q, gate, gate_head_stride, gate_row_stride, k_cache, v_cache,
                        aux_cache, k_sink, v_sink, k_win, v_win, q_heads, kv_heads, m, splits,
                        splits, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                        z / q_groups, z % q_groups, p0, selected_blocks, top_blocks,
                        compress_ratio, budget_tokens, tree_ancestor_masks, tree_depths,
                        scale_log2e, partials, out, out_q8_qs, out_q8_ds, 0);
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_batched_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                          int gate_head_stride, int gate_row_stride, int q_heads, int kv_heads,
                          int m_stride, int max_splits,
                          const AttnLaneControl* __restrict__ lanes_dev,
                          const AttnSlotPointers* __restrict__ slots_dev,
                          const int32_t* __restrict__ selected_blocks, int top_blocks,
                          int compress_ratio, int budget_tokens,
                          const uint64_t* __restrict__ tree_ancestor_masks,
                          const int32_t* __restrict__ tree_depths, int tree_stride,
                          float scale_log2e, float* __restrict__ partials,
                          uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                          float* __restrict__ out_q8_ds) {
    extern __shared__ __align__(16) char smc[];
    const int sp = static_cast<int>(blockIdx.x);
    const int y = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int g = y % kv_heads;
    const int mq = y / kv_heads;
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int mi = mq / q_groups;
    const int q_group = mq - mi * q_groups;
    const int row_base = b * m_stride;

    const AttnLaneControl ctrl = lanes_dev[b];
    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    if (!ctrl.active || m_lane <= 0 || mi >= m_lane) {
        if (max_splits == 1) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int q_local = q_group * k_gqa_nw + warp;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                zero_gqa_head_out(out, out_q8_qs, out_q8_ds, (row_base + mi) * q_heads + hq, lane);
            }
        }
        return;
    }

    const int lane_splits = clamp_lane_splits(ctrl.eff_splits, max_splits);
    if (sp >= lane_splits) return;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    const uint16_t* const q_lane = q + static_cast<std::size_t>(row_base) * q_heads * k_gqa_d;
    const uint16_t* const gate_lane =
        gate != nullptr ? (gate + static_cast<std::size_t>(row_base) * gate_row_stride) : nullptr;
    const int32_t* const sel_lane =
        selected_blocks != nullptr
            ? (selected_blocks + static_cast<std::size_t>(row_base) * top_blocks)
            : nullptr;
    float* const partials_lane =
        partials != nullptr
            ? (partials +
               static_cast<std::size_t>(b) * m_stride * q_heads * max_splits * k_part_stride)
            : nullptr;
    uint16_t* const out_lane = out + static_cast<std::size_t>(row_base) * q_heads * k_gqa_d;

    const uint64_t* const lane_masks =
        tree_ancestor_masks != nullptr
            ? (tree_ancestor_masks + static_cast<std::size_t>(b) * tree_stride)
            : nullptr;
    const int32_t* const lane_depths =
        tree_depths != nullptr ? (tree_depths + static_cast<std::size_t>(b) * tree_stride)
                               : nullptr;

    gqa_decode_cta<Tag>(smc, q_lane, gate_lane, gate_head_stride, gate_row_stride, slot.k_cache,
                        slot.v_cache, slot.aux_cache, slot.k_sink, slot.v_sink, slot.k_win,
                        slot.v_win, q_heads, kv_heads, m_lane, max_splits, lane_splits, sp, g, mi,
                        q_group, ctrl.pos0, sel_lane, top_blocks, compress_ratio, budget_tokens,
                        lane_masks, lane_depths, scale_log2e, partials_lane, out_lane, out_q8_qs,
                        out_q8_ds, row_base * q_heads);
}

struct GqaSealM1Smem {
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_gqa_halves * 8 * k_qhs * 2;
    static constexpr int k_qsc_off = k_q_off + k_q_bytes;
    static constexpr int k_qsc_bytes = 8 * 4;
    static constexpr int k_ml_off = k_qsc_off + k_qsc_bytes;
    static constexpr int k_ml_bytes = 2 * k_gqa_nw * 8 * 4;
    static constexpr int k_list_bi_off = k_ml_off + k_ml_bytes;
    static constexpr int k_max_list = k_qsa_max_top_blocks + 4;
    static constexpr int k_list_bi_bytes = k_max_list * 4;
    static constexpr int k_list_tm_off = k_list_bi_off + k_list_bi_bytes;
    static constexpr int k_list_tm_bytes = (((k_max_list + 1) / 2) * 4 + 15) & ~15;
    static constexpr int k_meta_off = k_list_tm_off + k_list_tm_bytes;
    static constexpr int k_meta_bytes = 32;
    static constexpr int k_lut_off = ((k_meta_off + k_meta_bytes) + 15) & ~15;
    static constexpr int k_lut_bytes = seal_lut_bytes<1>();
    static constexpr int k_red_off = k_lut_off;
    static constexpr int k_red_bytes = k_gqa_nw * 8 * k_gqa_d * 4;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
    static_assert(k_lut_off % 16 == 0);
    static_assert(k_red_bytes == k_lut_bytes);
    static_assert(k_bytes <= 74144);
};

template <int B_K, l2::Evict Evict>
__device__ __forceinline__ void seal_m1_k_half(const char* __restrict__ kb,
                                               const char* __restrict__ ab, uint64_t pol,
                                               const __half* __restrict__ s_qh, int gqa,
                                               const uint16_t* __restrict__ s_lut, int lane,
                                               uint32_t qmask4, float (&s_acc)[4]) {
    constexpr int k_qhs = GqaSealM1Smem::k_qhs;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    uint32_t k0[B_K];
    uint32_t k1[B_K];
    uint32_t ks = 0u;
    load_cptc_half_blk_masked<B_K, Evict>(kb, k0, k1, ks, lane, pol, qmask4);

    const uint32_t uk = __ldg(reinterpret_cast<const uint16_t*>(ab + 2 * lane));
    const float mk = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 128)));
    float muk[4];
    unpack_seal_mu(uk, mk, muk);

    float dk0 = 0.0f;
    float dk1 = 0.0f;
#pragma unroll 1
    for (int ql = 0; ql < gqa; ++ql) {
        const uint2 qv = *reinterpret_cast<const uint2*>(s_qh + ql * k_qhs + 4 * lane);
        const float2 q01 = unpack_f16x2(qv.x);
        const float2 q23 = unpack_f16x2(qv.y);
        const float d = warp_reduce_sum(
            fmaf(q01.x, muk[0], fmaf(q01.y, muk[1], fmaf(q23.x, muk[2], q23.y * muk[3]))));
        if (ql == 2 * t4) dk0 = d;
        if (ql == 2 * t4 + 1) dk1 = d;
    }

    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ksl = 0; ksl < 8; ++ksl) {
        uint32_t a[4];
        decode_cptc_slice_masked<B_K, 1>(k0, k1, ksl, s_lut, lane, qmask4, a);
        const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(s_qh + gid * k_qhs + 16 * ksl + 2 * t4);
        const uint32_t qb1 =
            *reinterpret_cast<const uint32_t*>(s_qh + gid * k_qhs + 16 * ksl + 2 * t4 + 8);
        mma_m16n8k16_f16(sh, a, qb0, qb1);
    }

    const float ak0 = bf16_lo_to_f32(ks);
    const float ak1 = bf16_hi_to_f32(ks);
    s_acc[0] += fmaf(ak0, sh[0], dk0);
    s_acc[1] += fmaf(ak0, sh[1], dk1);
    s_acc[2] += fmaf(ak1, sh[2], dk0);
    s_acc[3] += fmaf(ak1, sh[3], dk1);
}

template <int B_V, l2::Evict Evict>
__device__ __forceinline__ void seal_m1_v_half(const char* __restrict__ vb,
                                               const char* __restrict__ ab, uint64_t pol,
                                               const uint16_t* __restrict__ s_lut, int lane,
                                               uint32_t qmask4, bool v0_act, bool v1_act, float p0,
                                               float p1, float p2, float p3, float pj0, float pj1,
                                               float (&acc_h)[8][4]) {
    const int gid = lane >> 2;

    uint32_t v0[B_V];
    uint32_t v1[B_V];
    uint32_t vs = 0u;
    load_cptc_half_blk_masked<B_V, Evict>(vb, v0, v1, vs, lane, pol, qmask4);

    const float av0 = v0_act ? bf16_lo_to_f32(vs) : 0.0f;
    const float av1 = v1_act ? bf16_hi_to_f32(vs) : 0.0f;
    const float av_max = warp_reduce_max(fmaxf(av0, av1));
    const float av_inv = (av_max > 0.0f) ? __fdividef(256.0f, av_max) : 0.0f;
    const float av_unscale = av_max * (1.0f / 256.0f);

    const uint32_t pb0 = movmatrix_x1(pack_f16x2(p0 * (av0 * av_inv), p1 * (av0 * av_inv)));
    const uint32_t pb1 = movmatrix_x1(pack_f16x2(p2 * (av1 * av_inv), p3 * (av1 * av_inv)));

    const uint32_t uv_lane = __ldg(reinterpret_cast<const uint16_t*>(ab + 64 + 2 * lane));
    const float mv = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ab + 130)));
    const int uv_nib_sh = 4 * (gid & 3);

#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t raw[4];
        decode_cptc_slice_masked<B_V, 1>(v0, v1, dt, s_lut, lane, qmask4, raw);
        // Transpose [16 keys x 16 dims] -> [16 dims x 16 keys] in registers via 4x movmatrix_x1.
        uint32_t av[4];
        av[0] = movmatrix_x1(raw[0]);
        av[1] = movmatrix_x1(raw[2]);
        av[2] = movmatrix_x1(raw[1]);
        av[3] = movmatrix_x1(raw[3]);
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_f16(tmp, av, pb0, pb1);
        const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + (gid >> 2));
        const uint32_t uv1_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + 2 + (gid >> 2));
        const float muv0 = mv * static_cast<float>(static_cast<int>((uv0_w >> uv_nib_sh) & 0xFu) - 8);
        const float muv1 = mv * static_cast<float>(static_cast<int>((uv1_w >> uv_nib_sh) & 0xFu) - 8);
        acc_h[dt][0] = fmaf(tmp[0], av_unscale, fmaf(pj0, muv0, acc_h[dt][0]));
        acc_h[dt][1] = fmaf(tmp[1], av_unscale, fmaf(pj1, muv0, acc_h[dt][1]));
        acc_h[dt][2] = fmaf(tmp[2], av_unscale, fmaf(pj0, muv1, acc_h[dt][2]));
        acc_h[dt][3] = fmaf(tmp[3], av_unscale, fmaf(pj1, muv1, acc_h[dt][3]));
    }
}

__device__ __forceinline__ void seal_m1_attend_bf16_blk(
    const uint16_t* __restrict__ k_blk, const uint16_t* __restrict__ v_blk,
    const __half* __restrict__ s_q0, const __half* __restrict__ s_q1, bool v0, bool v1,
    float r_sc0, float r_sc1, int lane, float& m0, float& m1, float& l0, float& l1,
    float (&acc_h0)[8][4], float (&acc_h1)[8][4]) {
    constexpr int k_qhs = GqaSealM1Smem::k_qhs;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int ksl = 0; ksl < 8; ++ksl) {
        const int off_a = 16 * ksl + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t a[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            a[0] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + gid * k_gqa_d + off_a));
            a[2] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + gid * k_gqa_d + off_b));
        }
        if (v1) {
            a[1] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_gqa_d + off_a));
            a[3] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_gqa_d + off_b));
        }
        const uint32_t qb0 =
            f16x2_to_bf16x2(*reinterpret_cast<const uint32_t*>(s_q0 + gid * k_qhs + off_a));
        const uint32_t qb1 =
            f16x2_to_bf16x2(*reinterpret_cast<const uint32_t*>(s_q0 + gid * k_qhs + off_b));
        mma_m16n8k16_bf16(s, a, qb0, qb1);
    }
#pragma unroll 1
    for (int ksl = 0; ksl < 8; ++ksl) {
        const int off_a = 16 * ksl + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t a[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            a[0] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + gid * k_gqa_d + 128 + off_a));
            a[2] = __ldg(reinterpret_cast<const uint32_t*>(k_blk + gid * k_gqa_d + 128 + off_b));
        }
        if (v1) {
            a[1] = __ldg(
                reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_gqa_d + 128 + off_a));
            a[3] = __ldg(
                reinterpret_cast<const uint32_t*>(k_blk + (gid + 8) * k_gqa_d + 128 + off_b));
        }
        const uint32_t qb0 =
            f16x2_to_bf16x2(*reinterpret_cast<const uint32_t*>(s_q1 + gid * k_qhs + off_a));
        const uint32_t qb1 =
            f16x2_to_bf16x2(*reinterpret_cast<const uint32_t*>(s_q1 + gid * k_qhs + off_b));
        mma_m16n8k16_bf16(s, a, qb0, qb1);
    }

    s[0] = v0 ? (s[0] * r_sc0) : k_neg_init;
    s[1] = v0 ? (s[1] * r_sc1) : k_neg_init;
    s[2] = v1 ? (s[2] * r_sc0) : k_neg_init;
    s[3] = v1 ? (s[3] * r_sc1) : k_neg_init;

    float mx0 = fmaxf(s[0], s[2]);
    float mx1 = fmaxf(s[1], s[3]);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
    }
    const float mn0 = fmaxf(m0, mx0);
    const float mn1 = fmaxf(m1, mx1);
    const float fac0 = (mn0 > m0) ? ex2_approx_ftz(m0 - mn0) : 1.0f;
    const float fac1 = (mn1 > m1) ? ex2_approx_ftz(m1 - mn1) : 1.0f;
    if (__any_sync(0xFFFFFFFFu, (mn0 > m0) || (mn1 > m1))) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            acc_h0[dt][0] *= fac0;
            acc_h0[dt][1] *= fac1;
            acc_h0[dt][2] *= fac0;
            acc_h0[dt][3] *= fac1;
            acc_h1[dt][0] *= fac0;
            acc_h1[dt][1] *= fac1;
            acc_h1[dt][2] *= fac0;
            acc_h1[dt][3] *= fac1;
        }
    }
    l0 *= fac0;
    l1 *= fac1;
    m0 = mn0;
    m1 = mn1;

    const float p0 = v0 ? ex2_approx_ftz(s[0] - m0) : 0.0f;
    const float p1 = v0 ? ex2_approx_ftz(s[1] - m1) : 0.0f;
    const float p2 = v1 ? ex2_approx_ftz(s[2] - m0) : 0.0f;
    const float p3 = v1 ? ex2_approx_ftz(s[3] - m1) : 0.0f;
    l0 += p0 + p2;
    l1 += p1 + p3;

    const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0, p1));
    const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2, p3));

#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int off_a = 16 * dt + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t raw[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            raw[0] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + gid * k_gqa_d + off_a));
            raw[2] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + gid * k_gqa_d + off_b));
        }
        if (v1) {
            raw[1] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_gqa_d + off_a));
            raw[3] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_gqa_d + off_b));
        }
        uint32_t av[4] = {movmatrix_x1(raw[0]), movmatrix_x1(raw[2]), movmatrix_x1(raw[1]),
                          movmatrix_x1(raw[3])};
        mma_m16n8k16_bf16(acc_h0[dt], av, pb0, pb1);
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int off_a = 16 * dt + 2 * t4;
        const int off_b = off_a + 8;
        uint32_t raw[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            raw[0] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + gid * k_gqa_d + 128 + off_a));
            raw[2] = __ldg(reinterpret_cast<const uint32_t*>(v_blk + gid * k_gqa_d + 128 + off_b));
        }
        if (v1) {
            raw[1] = __ldg(
                reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_gqa_d + 128 + off_a));
            raw[3] = __ldg(
                reinterpret_cast<const uint32_t*>(v_blk + (gid + 8) * k_gqa_d + 128 + off_b));
        }
        uint32_t av[4] = {movmatrix_x1(raw[0]), movmatrix_x1(raw[2]), movmatrix_x1(raw[1]),
                          movmatrix_x1(raw[3])};
        mma_m16n8k16_bf16(acc_h1[dt], av, pb0, pb1);
    }
}

template <int B_K, int B_V, l2::Evict Evict>
__device__ __forceinline__ void gqa_decode_seal_m1_cta(
    char* smc, const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
    int gate_head_stride, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int q_heads, int kv_heads, int part_splits, int lane_splits,
    int sp, int g, int64_t p0, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, int budget_tokens, bool is_tree, float scale_log2e,
    float* __restrict__ partials, uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_ds, int q8_head_base) {
    using S = GqaSealM1Smem;
    using Tag = SealTag<B_K, B_V>;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int gqa = q_heads / kv_heads;

    const int ctx_len = static_cast<int>(p0 + 1);
    const int boundary = seal_boundary_dev(ctx_len);
    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_len > budget_tokens);

    auto* const s_bi = reinterpret_cast<int32_t*>(smc + S::k_list_bi_off);
    auto* const s_tm32 = reinterpret_cast<uint32_t*>(smc + S::k_list_tm_off);
    auto* const s_wcnt = reinterpret_cast<uint32_t*>(smc + S::k_meta_off);

    int n_blocks = (ctx_len + k_seal_blk - 1) >> 4;
    if (is_sparse) {
        auto* const s_in_bi = reinterpret_cast<int32_t*>(smc + S::k_lut_off);
        auto* const s_in_tm = reinterpret_cast<uint16_t*>(smc + S::k_lut_off + S::k_list_bi_bytes);
        const int n_pool = qsa_committed_blocks(p0, 0, compress_ratio, is_tree);
        const int tail_start = n_pool * compress_ratio;
        const int tail_len = ctx_len - tail_start;
        const int n_in = top_blocks + (tail_len > 0 ? 1 : 0);

        constexpr int k_tm_words = S::k_list_tm_bytes / 4;
        for (int i = tid; i < k_tm_words; i += k_gqa_nt) s_tm32[i] = 0u;
        for (int j = tid; j < top_blocks; j += k_gqa_nt) {
            const int cand = __ldg(selected_blocks + j);
            int bi = -1;
            uint16_t tm = 0u;
            if (cand >= 0 && cand < n_pool) {
                const int tok0 = cand * compress_ratio;
                bi = tok0 >> 4;
                tm = static_cast<uint16_t>(((1u << compress_ratio) - 1u) << (tok0 & 15));
            }
            s_in_bi[j] = bi;
            s_in_tm[j] = tm;
        }
        if (tid == 0 && tail_len > 0) {
            s_in_bi[top_blocks] = tail_start >> 4;
            s_in_tm[top_blocks] = static_cast<uint16_t>(((1u << tail_len) - 1u) << (tail_start & 15));
        }
        __syncthreads();

        uint32_t out_base = 0u;
        for (int base = 0; base < n_in; base += k_gqa_nt) {
            const int i = base + tid;
            const int bi = (i < n_in) ? s_in_bi[i] : -1;
            const bool valid = (bi >= 0);
            const bool is_head = valid && (i == 0 || bi != s_in_bi[i - 1]);
            const uint32_t bal = __ballot_sync(0xFFFFFFFFu, is_head);
            const uint32_t lane_rank = static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
            if (lane == 0) s_wcnt[warp] = static_cast<uint32_t>(__popc(bal));
            __syncthreads();

            uint32_t w_off = 0u;
            uint32_t chunk_tot = 0u;
#pragma unroll
            for (int w = 0; w < k_gqa_nw; ++w) {
                const uint32_t wc = s_wcnt[w];
                if (w < warp) w_off += wc;
                chunk_tot += wc;
            }
            if (valid) {
                const uint32_t my_out = out_base + w_off + lane_rank - (is_head ? 0u : 1u);
                if (is_head) s_bi[my_out] = bi;
                const uint32_t tm_u = static_cast<uint32_t>(s_in_tm[i]);
                atomicOr(&s_tm32[my_out >> 1], tm_u << ((my_out & 1u) << 4));
            }
            out_base += chunk_tot;
            __syncthreads();
        }
        n_blocks = static_cast<int>(out_base);
    }

    const int half_blocks = (n_blocks + 1) >> 1;
    const int eff_splits =
        (lane_splits == 1 || n_blocks <= 2) ? 1 : (lane_splits < half_blocks ? lane_splits : half_blocks);
    if (part_splits > 1 && sp >= eff_splits) {
        if (warp == 0 && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const p_row =
                partials + (static_cast<std::size_t>(hq) * part_splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }

    auto* const s_q0 = reinterpret_cast<__half*>(smc + S::k_q_off);
    auto* const s_q1 = s_q0 + 8 * S::k_qhs;
    auto* const s_qsc = reinterpret_cast<float*>(smc + S::k_qsc_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    {
        float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float r_sc = 0.0f;
        if (warp < gqa) {
            const int hq = g * gqa + warp;
            const std::size_t q_off = static_cast<std::size_t>(hq) * k_gqa_d;
            load_bf16x4(q + q_off + 4 * lane, q0);
            load_bf16x4(q + q_off + 128 + 4 * lane, q1);
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
            const float q_amax = warp_reduce_max(fmaxf(amax4(q0), amax4(q1)));
            const float q_inv = (q_amax > 0.0f) ? __fdividef(256.0f, q_amax) : 0.0f;
            r_sc = scale_log2e * (q_amax * (1.0f / 256.0f));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                q0[e] *= q_inv;
                q1[e] *= q_inv;
            }
        }
        if (lane == 0) s_qsc[warp] = r_sc;
        *reinterpret_cast<uint2*>(s_q0 + warp * S::k_qhs + 4 * lane) =
            make_uint2(pack_f16x2(q0[0], q0[1]), pack_f16x2(q0[2], q0[3]));
        *reinterpret_cast<uint2*>(s_q1 + warp * S::k_qhs + 4 * lane) =
            make_uint2(pack_f16x2(q1[0], q1[1]), pack_f16x2(q1[2], q1[3]));
    }

    if (boundary > k_seal_sink) {
        fill_seal_lut<1>(s_lut, tid, k_gqa_nt);
    }
    __syncthreads();

    const int base_b = n_blocks / eff_splits;
    const int rem_b = n_blocks - base_b * eff_splits;
    const int b_lo = sp * base_b + (sp < rem_b ? sp : rem_b);
    const int b_hi = b_lo + base_b + (sp < rem_b ? 1 : 0);

    const float r_sc0 = s_qsc[2 * t4];
    const float r_sc1 = s_qsc[2 * t4 + 1];
    const uint64_t pol = l2::policy<Evict>();
    const auto* const kc = static_cast<const char*>(k_cache);
    const auto* const vc = static_cast<const char*>(v_cache);
    const auto* const ac = static_cast<const char*>(aux_cache);

    float acc_h0[8][4];
    float acc_h1[8][4];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        acc_h0[dt][0] = 0.0f; acc_h0[dt][1] = 0.0f; acc_h0[dt][2] = 0.0f; acc_h0[dt][3] = 0.0f;
        acc_h1[dt][0] = 0.0f; acc_h1[dt][1] = 0.0f; acc_h1[dt][2] = 0.0f; acc_h1[dt][3] = 0.0f;
    }
    float m0 = k_neg_init;
    float m1 = k_neg_init;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int idx = b_lo + warp; idx < b_hi; idx += k_gqa_nw) {
        int bi = idx;
        uint32_t tmask16 = 0xFFFFu;
        if (is_sparse) {
            bi = s_bi[idx];
            tmask16 = (s_tm32[idx >> 1] >> ((idx & 1) << 4)) & 0xFFFFu;
        } else {
            const int rem = ctx_len - (bi << 4);
            if (rem < 16) tmask16 = (1u << rem) - 1u;
        }

        const bool v0 = ((tmask16 >> gid) & 1u) != 0u;
        const bool v1 = ((tmask16 >> (gid + 8)) & 1u) != 0u;
        const bool is_sink = (bi < (k_seal_sink >> 4));
        if (is_sink || ((bi << 4) >= boundary)) {
            const int kbase = bi << 4;
            const std::size_t off =
                is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + kbase) * k_gqa_d
                        : (static_cast<std::size_t>(g) * k_seal_ring +
                           static_cast<std::size_t>((kbase - k_seal_sink) & (k_seal_ring - 1))) *
                              k_gqa_d;
            const uint16_t* const kb =
                static_cast<const uint16_t*>(is_sink ? k_sink : k_win) + off;
            const uint16_t* const vb =
                static_cast<const uint16_t*>(is_sink ? v_sink : v_win) + off;
            seal_m1_attend_bf16_blk(kb, vb, s_q0, s_q1, v0, v1, r_sc0, r_sc1, lane, m0, m1, l0, l1,
                                    acc_h0, acc_h1);
            continue;
        }

        const uint32_t qmask4 = qmask4_from_tmask16(tmask16);
        const std::size_t hb0 = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves;
        const char* const k_blk0 = kc + hb0 * Tag::k_key_block_bytes;
        const char* const a_blk0 = ac + hb0 * k_seal_aux_bytes;

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        seal_m1_k_half<B_K, Evict>(k_blk0, a_blk0, pol, s_q0, gqa, s_lut, lane, qmask4, s);
        seal_m1_k_half<B_K, Evict>(k_blk0 + Tag::k_key_block_bytes, a_blk0 + k_seal_aux_bytes, pol,
                                   s_q1, gqa, s_lut, lane, qmask4, s);

        s[0] = v0 ? (s[0] * r_sc0) : k_neg_init;
        s[1] = v0 ? (s[1] * r_sc1) : k_neg_init;
        s[2] = v1 ? (s[2] * r_sc0) : k_neg_init;
        s[3] = v1 ? (s[3] * r_sc1) : k_neg_init;

        float mx0 = fmaxf(s[0], s[2]);
        float mx1 = fmaxf(s[1], s[3]);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
        }
        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float fac0 = (mn0 > m0) ? ex2_approx_ftz(m0 - mn0) : 1.0f;
        const float fac1 = (mn1 > m1) ? ex2_approx_ftz(m1 - mn1) : 1.0f;
        if (__any_sync(0xFFFFFFFFu, (mn0 > m0) || (mn1 > m1))) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                acc_h0[dt][0] *= fac0;
                acc_h0[dt][1] *= fac1;
                acc_h0[dt][2] *= fac0;
                acc_h0[dt][3] *= fac1;
                acc_h1[dt][0] *= fac0;
                acc_h1[dt][1] *= fac1;
                acc_h1[dt][2] *= fac0;
                acc_h1[dt][3] *= fac1;
            }
        }
        l0 *= fac0;
        l1 *= fac1;
        m0 = mn0;
        m1 = mn1;

        const float p0v = v0 ? ex2_approx_ftz(s[0] - m0) : 0.0f;
        const float p1v = v0 ? ex2_approx_ftz(s[1] - m1) : 0.0f;
        const float p2v = v1 ? ex2_approx_ftz(s[2] - m0) : 0.0f;
        const float p3v = v1 ? ex2_approx_ftz(s[3] - m1) : 0.0f;
        l0 += p0v + p2v;
        l1 += p1v + p3v;

        float pj0 = p0v + p2v;
        float pj1 = p1v + p3v;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            pj0 += __shfl_xor_sync(0xFFFFFFFFu, pj0, o);
            pj1 += __shfl_xor_sync(0xFFFFFFFFu, pj1, o);
        }

        const char* const v_blk0 = vc + hb0 * Tag::k_val_block_bytes;
        seal_m1_v_half<B_V, Evict>(v_blk0, a_blk0, pol, s_lut, lane, qmask4, v0, v1, p0v, p1v, p2v,
                                   p3v, pj0, pj1, acc_h0);
        seal_m1_v_half<B_V, Evict>(v_blk0 + Tag::k_val_block_bytes, a_blk0 + k_seal_aux_bytes, pol,
                                   s_lut, lane, qmask4, v0, v1, p0v, p1v, p2v, p3v, pj0, pj1,
                                   acc_h1);
    }

#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, o);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, o);
    }
    // Barrier before overlaying s_red on dead s_lut so all warps finish LUT reads first.
    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(smc + S::k_ml_off);
    auto* const s_l = s_m + k_gqa_nw * 8;
    auto* const s_red = reinterpret_cast<float*>(smc + S::k_red_off);
    if (gid == 0) {
        s_m[warp * 8 + 2 * t4] = m0;
        s_m[warp * 8 + 2 * t4 + 1] = m1;
        s_l[warp * 8 + 2 * t4] = l0;
        s_l[warp * 8 + 2 * t4 + 1] = l1;
    }
    float* const red_q0 = s_red + (warp * 8 + 2 * t4) * k_gqa_d;
    float* const red_q1 = red_q0 + k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        red_q0[16 * dt + gid] = acc_h0[dt][0];
        red_q1[16 * dt + gid] = acc_h0[dt][1];
        red_q0[16 * dt + gid + 8] = acc_h0[dt][2];
        red_q1[16 * dt + gid + 8] = acc_h0[dt][3];
        red_q0[128 + 16 * dt + gid] = acc_h1[dt][0];
        red_q1[128 + 16 * dt + gid] = acc_h1[dt][1];
        red_q0[128 + 16 * dt + gid + 8] = acc_h1[dt][2];
        red_q1[128 + 16 * dt + gid + 8] = acc_h1[dt][3];
    }
    __syncthreads();

    if (warp >= gqa) return;

    const int ql = warp;
    const int hq = g * gqa + ql;
    float m_max = k_neg_init;
#pragma unroll
    for (int w = 0; w < k_gqa_nw; ++w) {
        if (s_l[w * 8 + ql] > 0.0f) m_max = fmaxf(m_max, s_m[w * 8 + ql]);
    }

    float l_tot = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < k_gqa_nw; ++w) {
        const float lw = s_l[w * 8 + ql];
        if (lw > 0.0f) {
            const float fac = ex2_approx_ftz(s_m[w * 8 + ql] - m_max);
            l_tot += lw * fac;
            const float* const row = s_red + (w * 8 + ql) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(row + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(row + 128 + 4 * lane);
            o0[0] = fmaf(fac, f0.x, o0[0]);
            o0[1] = fmaf(fac, f0.y, o0[1]);
            o0[2] = fmaf(fac, f0.z, o0[2]);
            o0[3] = fmaf(fac, f0.w, o0[3]);
            o1[0] = fmaf(fac, f1.x, o1[0]);
            o1[1] = fmaf(fac, f1.y, o1[1]);
            o1[2] = fmaf(fac, f1.z, o1[2]);
            o1[3] = fmaf(fac, f1.w, o1[3]);
        }
    }

    if (part_splits == 1) {
        const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr ? (gate + static_cast<std::size_t>(hq) * gate_head_stride) : nullptr;
        uint16_t* const out_ptr = out + static_cast<std::size_t>(hq) * k_gqa_d;
        gqa_store_out<true>(o0, o1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs, out_q8_ds,
                            q8_head_base + hq);
    } else {
        float* const p_row =
            partials + (static_cast<std::size_t>(hq) * part_splits + sp) * k_part_stride;
        *reinterpret_cast<float4*>(p_row + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(o1[0], o1[1], o1[2], o1[3]);
        if (lane == 0) {
            p_row[k_gqa_d] = m_max;
            p_row[k_gqa_d + 1] = l_tot;
        }
    }
}

template <int B_K, int B_V, l2::Evict Evict>
__global__ void __launch_bounds__(k_gqa_nt, 1)
gqa_decode_seal_m1_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                          int gate_head_stride, const void* __restrict__ k_cache,
                          const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                          const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                          const void* __restrict__ k_win, const void* __restrict__ v_win,
                          int q_heads, int kv_heads, int splits, int64_t pos0_val,
                          const int64_t* __restrict__ pos_dev,
                          const int32_t* __restrict__ selected_blocks, int top_blocks,
                          int compress_ratio, int budget_tokens, bool is_tree, float scale_log2e,
                          float* __restrict__ partials, uint16_t* __restrict__ out,
                          int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    extern __shared__ __align__(16) char smc[];
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    gqa_decode_seal_m1_cta<B_K, B_V, Evict>(
        smc, q, gate, gate_head_stride, k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
        q_heads, kv_heads, splits, splits, static_cast<int>(blockIdx.x),
        static_cast<int>(blockIdx.y), p0, selected_blocks, top_blocks, compress_ratio,
        budget_tokens, is_tree, scale_log2e, partials, out, out_q8_qs, out_q8_ds, 0);
}

template <int B_K, int B_V, l2::Evict Evict>
__global__ void __launch_bounds__(k_gqa_nt, 1)
gqa_decode_seal_m1_batched_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, int q_heads, int kv_heads, int max_splits,
    const AttnLaneControl* __restrict__ lanes_dev, const AttnSlotPointers* __restrict__ slots_dev,
    const int32_t* __restrict__ selected_blocks, int top_blocks, int compress_ratio,
    int budget_tokens, bool is_tree, float scale_log2e, float* __restrict__ partials,
    uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    extern __shared__ __align__(16) char smc[];
    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active || ctrl.m_valid <= 0) {
        if (max_splits == 1) {
            const int warp = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31);
            const int gqa = q_heads / kv_heads;
            if (warp < gqa) {
                zero_gqa_head_out(out, out_q8_qs, out_q8_ds, b * q_heads + g * gqa + warp, lane);
            }
        }
        return;
    }

    const int lane_splits = clamp_lane_splits(ctrl.eff_splits, max_splits);
    if (sp >= lane_splits) return;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    const uint16_t* const q_lane = q + static_cast<std::size_t>(b) * q_heads * k_gqa_d;
    const uint16_t* const gate_lane =
        gate != nullptr ? (gate + static_cast<std::size_t>(b) * gate_row_stride) : nullptr;
    const int32_t* const sel_lane =
        selected_blocks != nullptr ? (selected_blocks + static_cast<std::size_t>(b) * top_blocks)
                                   : nullptr;
    float* const partials_lane =
        partials != nullptr
            ? (partials + static_cast<std::size_t>(b) * q_heads * max_splits * k_part_stride)
            : nullptr;
    uint16_t* const out_lane = out + static_cast<std::size_t>(b) * q_heads * k_gqa_d;

    gqa_decode_seal_m1_cta<B_K, B_V, Evict>(
        smc, q_lane, gate_lane, gate_head_stride, slot.k_cache, slot.v_cache, slot.aux_cache,
        slot.k_sink, slot.v_sink, slot.k_win, slot.v_win, q_heads, kv_heads, max_splits,
        lane_splits, sp, g, ctrl.pos0, sel_lane, top_blocks, compress_ratio, budget_tokens,
        is_tree, scale_log2e, partials_lane, out_lane, out_q8_qs, out_q8_ds, b * q_heads);
}

template <bool IsSeal>
__device__ __forceinline__ void gqa_reduce_splits_cta(
    const float* __restrict__ base, int eff_splits, const uint16_t* __restrict__ gate_ptr,
    uint16_t* __restrict__ out_ptr, int32_t* __restrict__ out_q8_qs,
    float* __restrict__ out_q8_ds, int q8_item, int warp, int lane) {
    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_l[4];
    __shared__ float s_o[4][k_gqa_d];

    static_assert(k_gqa_max_splits <= 64);
    if (warp == 0) {
        float m_loc = k_neg_init;
        float ls0 = 0.0f;
        float ms0 = k_neg_init;
        if (lane < eff_splits) {
            const float* const row = base + static_cast<std::size_t>(lane) * k_part_stride;
            ls0 = row[k_gqa_d + 1];
            ms0 = row[k_gqa_d];
            if (ls0 > 0.0f) m_loc = fmaxf(m_loc, ms0);
        }
        float ls1 = 0.0f;
        float ms1 = k_neg_init;
        const int sp1 = lane + 32;
        if (sp1 < eff_splits) {
            const float* const row = base + static_cast<std::size_t>(sp1) * k_part_stride;
            ls1 = row[k_gqa_d + 1];
            ms1 = row[k_gqa_d];
            if (ls1 > 0.0f) m_loc = fmaxf(m_loc, ms1);
        }
        const float m_max = warp_reduce_max(m_loc);
        if (lane < eff_splits) {
            s_w[lane] = (ls0 > 0.0f) ? ex2_approx_ftz(ms0 - m_max) : 0.0f;
        }
        if (sp1 < eff_splits) {
            s_w[sp1] = (ls1 > 0.0f) ? ex2_approx_ftz(ms1 - m_max) : 0.0f;
        }
    }
    __syncthreads();

    float l_part = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = warp; sp < eff_splits; sp += 4) {
        const float w = s_w[sp];
        if (w <= 0.0f) continue;
        const float* const row = base + static_cast<std::size_t>(sp) * k_part_stride;
        if (lane == 0) l_part += row[k_gqa_d + 1] * w;
        const float4 a0 = *reinterpret_cast<const float4*>(row + 4 * lane);
        const float4 a1 = *reinterpret_cast<const float4*>(row + 128 + 4 * lane);
        o0[0] = fmaf(w, a0.x, o0[0]);
        o0[1] = fmaf(w, a0.y, o0[1]);
        o0[2] = fmaf(w, a0.z, o0[2]);
        o0[3] = fmaf(w, a0.w, o0[3]);
        o1[0] = fmaf(w, a1.x, o1[0]);
        o1[1] = fmaf(w, a1.y, o1[1]);
        o1[2] = fmaf(w, a1.z, o1[2]);
        o1[3] = fmaf(w, a1.w, o1[3]);
    }
    *reinterpret_cast<float4*>(s_o[warp] + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(s_o[warp] + 128 + 4 * lane) =
        make_float4(o1[0], o1[1], o1[2], o1[3]);
    if (lane == 0) s_l[warp] = l_part;
    __syncthreads();

    if (warp != 0) return;

    const float l_tot = (s_l[0] + s_l[1]) + (s_l[2] + s_l[3]);
    const float4 r10 = *reinterpret_cast<const float4*>(s_o[1] + 4 * lane);
    const float4 r20 = *reinterpret_cast<const float4*>(s_o[2] + 4 * lane);
    const float4 r30 = *reinterpret_cast<const float4*>(s_o[3] + 4 * lane);
    const float4 r11 = *reinterpret_cast<const float4*>(s_o[1] + 128 + 4 * lane);
    const float4 r21 = *reinterpret_cast<const float4*>(s_o[2] + 128 + 4 * lane);
    const float4 r31 = *reinterpret_cast<const float4*>(s_o[3] + 128 + 4 * lane);
    o0[0] = (o0[0] + r10.x) + (r20.x + r30.x);
    o0[1] = (o0[1] + r10.y) + (r20.y + r30.y);
    o0[2] = (o0[2] + r10.z) + (r20.z + r30.z);
    o0[3] = (o0[3] + r10.w) + (r20.w + r30.w);
    o1[0] = (o1[0] + r11.x) + (r21.x + r31.x);
    o1[1] = (o1[1] + r11.y) + (r21.y + r31.y);
    o1[2] = (o1[2] + r11.z) + (r21.z + r31.z);
    o1[3] = (o1[3] + r11.w) + (r21.w + r31.w);

    const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;
    gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs, out_q8_ds, q8_item);
}

template <bool IsSeal>
__global__ void __launch_bounds__(128, 4)
gqa_reduce_splits_kernel(const float* __restrict__ partials, const uint16_t* __restrict__ gate,
                         int gate_head_stride, int gate_row_stride, int q_heads, int splits,
                         uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                         float* __restrict__ out_q8_ds) {
    const int item = static_cast<int>(blockIdx.x);
    const int mi = item / q_heads;
    const int hq = item % q_heads;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const float* const base = partials + static_cast<std::size_t>(item) * splits * k_part_stride;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr = out + static_cast<std::size_t>(item) * k_gqa_d;
    gqa_reduce_splits_cta<IsSeal>(base, splits, gate_ptr, out_ptr, out_q8_qs, out_q8_ds, item, warp,
                                  lane);
}

template <bool IsSeal>
__global__ void __launch_bounds__(128, 4)
gqa_reduce_splits_batched_kernel(const float* __restrict__ partials,
                                 const uint16_t* __restrict__ gate, int gate_head_stride,
                                 int gate_row_stride, int q_heads, int m_stride, int max_splits,
                                 const AttnLaneControl* __restrict__ lanes_dev,
                                 uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                                 float* __restrict__ out_q8_ds) {
    const int item = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.z);
    const int mi = item / q_heads;
    const int hq = item - mi * q_heads;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row_base = b * m_stride;
    const int global_head_idx = row_base * q_heads + item;

    const AttnLaneControl ctrl = lanes_dev[b];
    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    if (!ctrl.active || m_lane <= 0 || mi >= m_lane) {
        if (warp == 0) {
            zero_gqa_head_out(out, out_q8_qs, out_q8_ds, global_head_idx, lane);
        }
        return;
    }

    const int eff_splits = clamp_lane_splits(ctrl.eff_splits, max_splits);
    const std::size_t lane_part_stride = static_cast<std::size_t>(m_stride) *
                                         static_cast<std::size_t>(q_heads) *
                                         static_cast<std::size_t>(max_splits) * k_part_stride;
    const float* const base =
        partials + static_cast<std::size_t>(b) * lane_part_stride +
        static_cast<std::size_t>(item) * static_cast<std::size_t>(max_splits) * k_part_stride;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(row_base + mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr = out + static_cast<std::size_t>(global_head_idx) * k_gqa_d;
    gqa_reduce_splits_cta<IsSeal>(base, eff_splits, gate_ptr, out_ptr, out_q8_qs, out_q8_ds,
                                  global_head_idx, warp, lane);
}

template <int B>
void ensure_pack_seal_blocks_smem() {
    constexpr std::size_t k_smem = pack_seal_blocks_smem_bytes<B>();
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(pack_gqa_seal_blocks_kernel<B>, k_smem);
        return true;
    });
}

template <int B>
void ensure_seal_step_smem() {
    constexpr std::size_t k_smem = static_cast<std::size_t>(seal_step_viterbi_warp_bytes<B>());
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_seal_step_kernel<B>, k_smem);
        return true;
    });
}

template <int B>
void ensure_seal_blocks_smem() {
    constexpr std::size_t k_smem = static_cast<std::size_t>(seal_step_viterbi_warp_bytes<B>());
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_seal_blocks_kernel<B>, k_smem);
        return true;
    });
}

template <class Tag>
void ensure_decode_dense_multi_smem() {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_decode_dense_multi_kernel<Tag>, k_smem);
        configure_max_smem(gqa_decode_dense_multi_batched_kernel<Tag>, k_smem);
        return true;
    });
}

template <class Tag>
void ensure_decode_sparse_multi_smem() {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_decode_sparse_multi_kernel<Tag>, k_smem);
        configure_max_smem(gqa_decode_sparse_multi_batched_kernel<Tag>, k_smem);
        return true;
    });
}

template <int B_K, int B_V>
void ensure_decode_seal_m1_smem() {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSealM1Smem::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_decode_seal_m1_kernel<B_K, B_V, l2::Evict::first>, k_smem);
        configure_max_smem(gqa_decode_seal_m1_batched_kernel<B_K, B_V, l2::Evict::first>, k_smem);
        return true;
    });
}

template <class Tag>
void ensure_decode_scalar_smem() {
    if constexpr (Tag::k_is_seal) {
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<true>::k_bytes);
        static cuda::DeviceCache<bool> attr_ok;
        (void)attr_ok.get([] {
            configure_max_smem(gqa_decode_kernel<Tag>, k_smem);
            configure_max_smem(gqa_decode_batched_kernel<Tag>, k_smem);
            return true;
        });
    }
}

template <int B>
void launch_pack_gqa_seal_blocks(const uint16_t* k_src, const uint16_t* k_win,
                                 const uint16_t* v_src, const uint16_t* v_win, int kv_heads,
                                 int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                                 int kv_count, char* k_cache, char* v_cache, char* aux_cache,
                                 cudaStream_t stream) {
    constexpr std::size_t k_smem = pack_seal_blocks_smem_bytes<B>();
    ensure_pack_seal_blocks_smem<B>();
    const dim3 grid(static_cast<unsigned>(n_blocks * kv_heads * k_gqa_halves),
                    static_cast<unsigned>(kv_count));
    pack_gqa_seal_blocks_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(
        k_src, k_win, v_src, v_win, kv_heads, pos0, b_start, n_blocks, kv_base, k_cache, v_cache,
        aux_cache);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_pack_gqa_seal(const GqaPackKv& args, cudaStream_t stream) {
    const int kv_heads = args.shape.kv_heads;
    if (args.pos_dev == nullptr) {
        const int64_t n_end = args.pos0 + args.tokens;
        const int64_t earliest = std::max<int64_t>(k_seal_sink, args.pos0 - k_seal_delta);
        const int64_t b_start = earliest / k_seal_blk;
        const int64_t seal_hi =
            std::max<int64_t>(k_seal_sink, n_end - k_seal_delta + k_seal_blk - 1);
        const int64_t b_end = seal_hi / k_seal_blk;
        if (b_end > b_start) {
            const int n_blocks = static_cast<int>(b_end - b_start);
            const auto* const ks = static_cast<const uint16_t*>(args.k);
            const auto* const kw = static_cast<const uint16_t*>(args.k_win);
            const auto* const vs = static_cast<const uint16_t*>(args.v);
            const auto* const vw = static_cast<const uint16_t*>(args.v_win);
            auto* const kc = static_cast<char*>(args.k_cache);
            auto* const vc = static_cast<char*>(args.v_cache);
            auto* const ac = static_cast<char*>(args.aux_cache);
            if constexpr (B_K == B_V) {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 2, kc, vc, ac, stream);
            } else {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 1, kc, vc, ac, stream);
                launch_pack_gqa_seal_blocks<B_V>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 1, 1, kc, vc, ac, stream);
            }
        }
    }

    const int max_tail_toks = args.pos_dev != nullptr ? args.tokens : std::min(args.tokens, k_seal_sink + k_seal_ring);
    if (max_tail_toks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_tail_toks * kv_heads * k_gqa_halves + 7) / 8);
        pack_gqa_seal_tail_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_sink),
            static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
            static_cast<uint16_t*>(args.v_win));
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B>
void launch_gqa_seal_step(const GqaSealStepParams& p, int kv_count, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(seal_step_viterbi_warp_bytes<B>());
    ensure_seal_step_smem<B>();
    const int total_warps = p.m * p.count * p.kv_heads * k_gqa_halves;
    const dim3 grid(static_cast<unsigned>(total_warps), static_cast<unsigned>(kv_count));
    gqa_seal_step_kernel<B><<<grid, 32, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_gqa_seal_step(const GqaSealStep& args, cudaStream_t stream) {
    for (int base = 0; base < args.layers; base += k_seal_batch_layers) {
        const int n = std::min(k_seal_batch_layers, args.layers - base);
        if constexpr (B_K == B_V) {
            GqaSealStepParams p{};
            p.pos = args.pos;
            p.m = args.m;
            p.kv_base = 0;
            p.count = n;
            p.kv_heads = args.shape.kv_heads;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                p.cache[0][i] = args.k_cache[src];
                p.cache[1][i] = args.v_cache[src];
                p.aux[i] = args.aux_cache[src];
                p.win[0][i] = args.k_win[src];
                p.win[1][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(p, 2, stream);
        } else {
            GqaSealStepParams pk{};
            pk.pos = args.pos;
            pk.m = args.m;
            pk.kv_base = 0;
            pk.count = n;
            pk.kv_heads = args.shape.kv_heads;
            GqaSealStepParams pv = pk;
            pv.kv_base = 1;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                pk.cache[0][i] = args.k_cache[src];
                pk.aux[i] = args.aux_cache[src];
                pk.win[0][i] = args.k_win[src];
                pv.cache[0][i] = args.v_cache[src];
                pv.aux[i] = args.aux_cache[src];
                pv.win[0][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(pk, 1, stream);
            launch_gqa_seal_step<B_V>(pv, 1, stream);
        }
    }
}

template <int B>
void launch_gqa_seal_blocks(const GqaSealBlocksParams& p, int kv_count, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(seal_step_viterbi_warp_bytes<B>());
    ensure_seal_blocks_smem<B>();
    const int total_warps = p.n_blocks * k_seal_blk * p.count * p.kv_heads * k_gqa_halves;
    const dim3 grid(static_cast<unsigned>(total_warps), static_cast<unsigned>(kv_count));
    gqa_seal_blocks_kernel<B><<<grid, 32, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_gqa_seal_blocks(const GqaSealBlocks& args, cudaStream_t stream) {
    for (int base = 0; base < args.layers; base += k_seal_batch_layers) {
        const int n = std::min(k_seal_batch_layers, args.layers - base);
        if constexpr (B_K == B_V) {
            GqaSealBlocksParams p{};
            p.b_start = args.b_start;
            p.n_blocks = args.n_blocks;
            p.kv_base = 0;
            p.count = n;
            p.kv_heads = args.shape.kv_heads;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                p.cache[0][i] = args.k_cache[src];
                p.cache[1][i] = args.v_cache[src];
                p.aux[i] = args.aux_cache[src];
                p.win[0][i] = args.k_win[src];
                p.win[1][i] = args.v_win[src];
            }
            launch_gqa_seal_blocks<B_K>(p, 2, stream);
        } else {
            GqaSealBlocksParams pk{};
            pk.b_start = args.b_start;
            pk.n_blocks = args.n_blocks;
            pk.kv_base = 0;
            pk.count = n;
            pk.kv_heads = args.shape.kv_heads;
            GqaSealBlocksParams pv = pk;
            pv.kv_base = 1;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                pk.cache[0][i] = args.k_cache[src];
                pk.aux[i] = args.aux_cache[src];
                pk.win[0][i] = args.k_win[src];
                pv.cache[0][i] = args.v_cache[src];
                pv.aux[i] = args.aux_cache[src];
                pv.win[0][i] = args.v_win[src];
            }
            launch_gqa_seal_blocks<B_K>(pk, 1, stream);
            launch_gqa_seal_blocks<B_V>(pv, 1, stream);
        }
    }
}

std::size_t union_optin_smem_bytes(cudaStream_t stream) {
    constexpr int k_max_devs = 16;
    static std::array<std::atomic<std::size_t>, k_max_devs> cached{};
    static std::mutex mu;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= k_max_devs) {
        (void)cudaGetLastError();
        return k_union_std_smem_bytes;
    }
    const auto idx = static_cast<std::size_t>(dev);
    const std::size_t cur = cached[idx].load(std::memory_order_acquire);
    if (cur != 0u) return cur;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return k_union_std_smem_bytes;
    }

    std::lock_guard<std::mutex> lock(mu);
    const std::size_t again = cached[idx].load(std::memory_order_relaxed);
    if (again != 0u) return again;

    std::size_t res = k_union_std_smem_bytes;
    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) ==
        cudaSuccess) {
        if (max_optin >=
            static_cast<int>(k_union_max_smem_bytes + k_union_optin_headroom_bytes)) {
            configure_max_smem(gqa_build_sparse_union_kernel, k_union_max_smem_bytes);
            configure_max_smem(gqa_build_sparse_union_batched_kernel, k_union_max_smem_bytes);
            res = k_union_max_smem_bytes;
        } else if (max_optin >=
                   static_cast<int>(k_union_mid_smem_bytes + k_union_optin_headroom_bytes)) {
            configure_max_smem(gqa_build_sparse_union_kernel, k_union_mid_smem_bytes);
            configure_max_smem(gqa_build_sparse_union_batched_kernel, k_union_mid_smem_bytes);
            res = k_union_mid_smem_bytes;
        }
    } else {
        (void)cudaGetLastError();
    }
    cached[idx].store(res, std::memory_order_release);
    return res;
}

void launch_gqa_build_sparse_union(const GqaDecode& args, const SparseUnionViews& uv,
                                   cudaStream_t stream) {
    int64_t block_cap64 = k_union_large_bitmap_slots;
    if (args.pos_dev == nullptr) {
        const int64_t max_toks = std::max<int64_t>(0, args.pos0 + args.m);
        block_cap64 = (max_toks + args.compress_ratio - 1) / args.compress_ratio;
    } else if (args.max_ctx_tokens > 0) {
        block_cap64 =
            (static_cast<int64_t>(args.max_ctx_tokens) + args.compress_ratio - 1) /
            args.compress_ratio;
    }

    const bool need_direct_cap =
        (args.pos_dev != nullptr) || (block_cap64 <= k_union_direct_max_slots);
    const std::size_t direct_target_slots =
        (args.pos_dev != nullptr && block_cap64 > k_union_direct_max_slots)
            ? static_cast<std::size_t>(k_union_direct_max_slots)
            : static_cast<std::size_t>(std::min<int64_t>(block_cap64, k_union_direct_max_slots));
    const std::size_t direct_words =
        need_direct_cap
            ? std::max<std::size_t>(
                  4u, (((direct_target_slots + 3u) >> 2) + 3u) & ~std::size_t{3})
            : 0u;
    const int max_out = args.m * args.top_blocks + args.m;
    const std::size_t min_mask_words =
        (static_cast<std::size_t>((max_out + 3) >> 2) + 3u) & ~std::size_t{3};
    const std::size_t bitmap_words =
        (block_cap64 > k_union_direct_max_slots)
            ? std::max(min_mask_words,
                       (static_cast<std::size_t>((block_cap64 + 31) >> 5) + 3u) & ~std::size_t{3})
            : 0u;
    const std::size_t want_words = std::max(direct_words, bitmap_words);
    const std::size_t want_bytes = want_words * sizeof(uint32_t);

    const std::size_t avail_bytes =
        (want_bytes <= k_union_std_smem_bytes) ? k_union_std_smem_bytes
                                               : union_optin_smem_bytes(stream);

    std::size_t smem_bytes = std::min(want_bytes, avail_bytes);
    int smem_words = static_cast<int>(smem_bytes / sizeof(uint32_t));
    if (bitmap_words * sizeof(uint32_t) > avail_bytes && args.pos_dev == nullptr) {
        smem_bytes = k_union_sort_smem_bytes;
        smem_words = 0;
    }

    gqa_build_sparse_union_kernel<<<1, k_union_nt, smem_bytes, stream>>>(
        args.selected_blocks, args.m, args.top_blocks, args.compress_ratio, args.budget_tokens,
        args.pos0, args.pos_dev, args.tree_ancestor_masks, args.tree_depths, smem_words, uv.blocks,
        uv.masks, uv.count);
    CUDA_CHECK(cudaGetLastError());
}

template <class Tag>
void run_gqa_decode(const GqaDecode& args, int splits, DecodeMode mode, int gate_hs, int gate_rs,
                    float scale_log2e, cudaStream_t stream) {
    bool dispatched = false;
    if constexpr (Tag::k_is_seal) {
        if (mode == DecodeMode::seal_m1) {
            constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSealM1Smem::k_bytes);
            ensure_decode_seal_m1_smem<Tag::k_bk, Tag::k_bv>();
            const dim3 grid(static_cast<unsigned>(splits),
                            static_cast<unsigned>(args.shape.kv_heads), 1u);
            gqa_decode_seal_m1_kernel<Tag::k_bk, Tag::k_bv, l2::Evict::first>
                <<<grid, k_gqa_nt, k_smem, stream>>>(
                    static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                    gate_hs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
                    args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, splits,
                    args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks,
                    args.compress_ratio, args.budget_tokens, args.tree_ancestor_masks != nullptr,
                    scale_log2e, static_cast<float*>(args.scratch),
                    static_cast<uint16_t*>(args.out), args.out_q8_qs, args.out_q8_ds);
            CUDA_CHECK(cudaGetLastError());
            dispatched = true;
        }
    }

    if (!dispatched && mode == DecodeMode::dense_multi) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_dense_multi_smem<Tag>();
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        1u);
        gqa_decode_dense_multi_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, args.tree_ancestor_masks, scale_log2e,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out), args.out_q8_qs,
            args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    } else if (!dispatched && mode == DecodeMode::sparse_union) {
        const SparseUnionViews uv =
            sparse_union_views(args.sparse_union_scratch, args.m, args.top_blocks);
        launch_gqa_build_sparse_union(args, uv, stream);

        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_sparse_multi_smem<Tag>();
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        1u);
        gqa_decode_sparse_multi_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, uv.blocks, uv.masks, uv.count, args.compress_ratio,
            union_div_mul(args.compress_ratio), args.tree_ancestor_masks, scale_log2e,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out), args.out_q8_qs,
            args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    } else if (!dispatched) {
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_scalar_smem<Tag>();

        const int gqa = args.shape.gqa();
        const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(args.m * q_groups));
        gqa_decode_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio,
            args.budget_tokens, args.tree_ancestor_masks, args.tree_depths, scale_log2e,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out), args.out_q8_qs,
            args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }

    if (splits > 1) {
        const unsigned rgrid = static_cast<unsigned>(args.m * args.shape.q_heads);
        gqa_reduce_splits_kernel<Tag::k_is_seal><<<rgrid, 128, 0, stream>>>(
            static_cast<const float*>(args.scratch), static_cast<const uint16_t*>(args.gate),
            gate_hs, gate_rs, args.shape.q_heads, splits, static_cast<uint16_t*>(args.out),
            args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_gqa_build_sparse_union_batched(const GqaDecodeBatched& args,
                                           std::size_t lane_union_bytes, cudaStream_t stream) {
    int64_t block_cap64 = k_union_large_bitmap_slots;
    if (args.max_ctx_tokens > 0) {
        block_cap64 =
            (static_cast<int64_t>(args.max_ctx_tokens) + args.compress_ratio - 1) /
            args.compress_ratio;
    }

    const std::size_t direct_target_slots =
        (block_cap64 > k_union_direct_max_slots)
            ? static_cast<std::size_t>(k_union_direct_max_slots)
            : static_cast<std::size_t>(std::max<int64_t>(1, block_cap64));
    const std::size_t direct_words = std::max<std::size_t>(
        4u, (((direct_target_slots + 3u) >> 2) + 3u) & ~std::size_t{3});
    const int max_out = args.m_stride * args.top_blocks + args.m_stride;
    const std::size_t min_mask_words =
        (static_cast<std::size_t>((max_out + 3) >> 2) + 3u) & ~std::size_t{3};
    const std::size_t bitmap_words =
        (block_cap64 > k_union_direct_max_slots)
            ? std::max(min_mask_words,
                       (static_cast<std::size_t>((block_cap64 + 31) >> 5) + 3u) & ~std::size_t{3})
            : 0u;
    const std::size_t want_words = std::max(direct_words, bitmap_words);
    const std::size_t want_bytes = want_words * sizeof(uint32_t);

    const std::size_t avail_bytes =
        (want_bytes <= k_union_std_smem_bytes) ? k_union_std_smem_bytes
                                               : union_optin_smem_bytes(stream);

    const std::size_t smem_bytes =
        std::max(std::min(want_bytes, avail_bytes), k_union_sort_smem_bytes);
    const int smem_words = static_cast<int>(smem_bytes / sizeof(uint32_t));

    const int eff_tree_stride = args.tree_stride > 0 ? args.tree_stride : args.m_stride;
    const dim3 grid(1u, 1u, static_cast<unsigned>(args.b_bucket));
    gqa_build_sparse_union_batched_kernel<<<grid, k_union_nt, smem_bytes, stream>>>(
        args.selected_blocks, args.m_stride, args.top_blocks, args.compress_ratio,
        args.budget_tokens, args.lanes_dev, args.tree_ancestor_masks, args.tree_depths,
        eff_tree_stride, smem_words, args.sparse_union_scratch, lane_union_bytes);
    CUDA_CHECK(cudaGetLastError());
}

template <class Tag>
void run_gqa_decode_batched(const GqaDecodeBatched& args, int splits, DecodeMode mode, int gate_hs,
                            int gate_rs, float scale_log2e, bool has_sparse_blocks,
                            std::size_t lane_union_bytes, cudaStream_t stream) {
    const int eff_tree_stride = args.tree_stride > 0 ? args.tree_stride : args.m_stride;
    bool dispatched = false;
    if constexpr (Tag::k_is_seal) {
        if (mode == DecodeMode::seal_m1) {
            constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSealM1Smem::k_bytes);
            ensure_decode_seal_m1_smem<Tag::k_bk, Tag::k_bv>();
            const dim3 grid(static_cast<unsigned>(splits),
                            static_cast<unsigned>(args.shape.kv_heads),
                            static_cast<unsigned>(args.b_bucket));
            gqa_decode_seal_m1_batched_kernel<Tag::k_bk, Tag::k_bv, l2::Evict::first>
                <<<grid, k_gqa_nt, k_smem, stream>>>(
                    static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                    gate_hs, gate_rs, args.shape.q_heads, args.shape.kv_heads, splits,
                    args.lanes_dev, args.slots_dev,
                    has_sparse_blocks ? args.selected_blocks : nullptr,
                    has_sparse_blocks ? args.top_blocks : 0, args.compress_ratio,
                    args.budget_tokens, args.tree_ancestor_masks != nullptr, scale_log2e,
                    static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out),
                    args.out_q8_qs, args.out_q8_ds);
            CUDA_CHECK(cudaGetLastError());
            dispatched = true;
        }
    }

    if (!dispatched && mode == DecodeMode::dense_multi) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_dense_multi_smem<Tag>();
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(args.b_bucket));
        gqa_decode_dense_multi_batched_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.shape.q_heads, args.shape.kv_heads, args.m_stride, splits, args.lanes_dev,
            args.slots_dev, args.tree_ancestor_masks, eff_tree_stride, scale_log2e,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out), args.out_q8_qs,
            args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    } else if (!dispatched && mode == DecodeMode::sparse_union) {
        launch_gqa_build_sparse_union_batched(args, lane_union_bytes, stream);

        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_sparse_multi_smem<Tag>();
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(args.b_bucket));
        gqa_decode_sparse_multi_batched_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.shape.q_heads, args.shape.kv_heads, args.m_stride, splits, args.lanes_dev,
            args.slots_dev, args.sparse_union_scratch, lane_union_bytes, args.top_blocks,
            args.compress_ratio, union_div_mul(args.compress_ratio), args.tree_ancestor_masks,
            eff_tree_stride, scale_log2e, static_cast<float*>(args.scratch),
            static_cast<uint16_t*>(args.out), args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    } else if (!dispatched) {
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        ensure_decode_scalar_smem<Tag>();

        const int gqa = args.shape.gqa();
        const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
        const dim3 grid(
            static_cast<unsigned>(splits),
            static_cast<unsigned>(args.m_stride * q_groups * args.shape.kv_heads),
            static_cast<unsigned>(args.b_bucket));
        gqa_decode_batched_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.shape.q_heads, args.shape.kv_heads, args.m_stride, splits, args.lanes_dev,
            args.slots_dev, has_sparse_blocks ? args.selected_blocks : nullptr,
            has_sparse_blocks ? args.top_blocks : 0, args.compress_ratio, args.budget_tokens,
            args.tree_ancestor_masks, args.tree_depths, eff_tree_stride, scale_log2e,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out), args.out_q8_qs,
            args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }

    if (splits > 1) {
        const dim3 rgrid(static_cast<unsigned>(args.m_stride * args.shape.q_heads), 1u,
                         static_cast<unsigned>(args.b_bucket));
        gqa_reduce_splits_batched_kernel<Tag::k_is_seal><<<rgrid, 128, 0, stream>>>(
            static_cast<const float*>(args.scratch), static_cast<const uint16_t*>(args.gate),
            gate_hs, gate_rs, args.shape.q_heads, args.m_stride, splits, args.lanes_dev,
            static_cast<uint16_t*>(args.out), args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Tag>
void warmup_gqa_decode_tag() {
    ensure_decode_dense_multi_smem<Tag>();
    ensure_decode_sparse_multi_smem<Tag>();
    ensure_decode_scalar_smem<Tag>();
    if constexpr (Tag::k_is_seal) {
        ensure_decode_seal_m1_smem<Tag::k_bk, Tag::k_bv>();
    }
}

template <int B_K, int B_V>
void warmup_gqa_seal_tag() {
    ensure_pack_seal_blocks_smem<B_K>();
    ensure_seal_step_smem<B_K>();
    ensure_seal_blocks_smem<B_K>();
    if constexpr (B_V != B_K) {
        ensure_pack_seal_blocks_smem<B_V>();
        ensure_seal_step_smem<B_V>();
        ensure_seal_blocks_smem<B_V>();
    }
}

int device_sm_count() {
    static cuda::DeviceCache<int> sm_cache;
    return sm_cache.get([] {
        int dev = 0;
        int sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sms <= 0) {
            return 128;
        }
        return sms;
    });
}

int device_max_smem_per_sm() {
    static cuda::DeviceCache<int> smem_cache;
    return smem_cache.get([] {
        int dev = 0;
        int smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) !=
                cudaSuccess ||
            smem <= 0) {
            return 102400;
        }
        return smem;
    });
}

constexpr bool is_seal_m1_compress_ratio(int r) noexcept {
    return r == 1 || r == 2 || r == 4 || r == 8 || r == 16;
}

int wave_quantized_max_splits(int sms, int base_ctas, int target_ctas_per_sm) noexcept {
    const int cap = std::max(1, target_ctas_per_sm);
    for (int w = cap; w >= 1; --w) {
        const int sp = (sms * w) / base_ctas;
        if (sp >= 1) return std::clamp(sp, 1, k_gqa_max_splits);
    }
    return 1;
}

struct GqaCompactTreeKvParams {
    int64_t pos0;
    const int64_t* pos_dev;
    const int32_t* path_nodes_dev;
    const int32_t* path_len_dev;
    int path_len;
    int max_nodes;
    int kv_heads;
    int layers;
    void* k_cache[kv::k_max_full_visits];
    void* v_cache[kv::k_max_full_visits];
    void* k_sink[kv::k_max_full_visits];
    void* v_sink[kv::k_max_full_visits];
    void* k_win[kv::k_max_full_visits];
    void* v_win[kv::k_max_full_visits];
};

__device__ __forceinline__ uint16_t* seal_kv_slot_ptr(int64_t pos, int g, void* sink, void* win) {
    if (pos < k_seal_sink) {
        return static_cast<uint16_t*>(sink) +
               (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(pos)) *
                   k_gqa_d;
    }
    const std::size_t rslot = static_cast<std::size_t>((pos - k_seal_sink) & (k_seal_ring - 1));
    return static_cast<uint16_t*>(win) +
           (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
}

template <GqaKvKind Kind>
__device__ __forceinline__ void compact_tree_kv_warp(void* k_cache, void* v_cache, void* k_sink,
                                                     void* v_sink, void* k_win, void* v_win,
                                                     int kv_heads, int g, int64_t p0,
                                                     const int32_t* __restrict__ path_nodes,
                                                     int plen, int max_nodes, int lane) {
    for (int step = 0; step < plen; ++step) {
        int node = path_nodes[step];
        if (node < 0) node = 0;
        if (node >= max_nodes) node = max_nodes - 1;
        const int64_t src_pos = p0 + static_cast<int64_t>(node);
        const int64_t dst_pos = p0 + static_cast<int64_t>(step);
        if (src_pos == dst_pos) continue;

        if constexpr (Kind == GqaKvKind::bf16) {
            auto* const kc = static_cast<uint16_t*>(k_cache);
            auto* const vc = static_cast<uint16_t*>(v_cache);
            const std::size_t s_off =
                (static_cast<std::size_t>(src_pos) * kv_heads + g) * k_gqa_d + 8 * lane;
            const std::size_t d_off =
                (static_cast<std::size_t>(dst_pos) * kv_heads + g) * k_gqa_d + 8 * lane;
            *reinterpret_cast<uint4*>(kc + d_off) = *reinterpret_cast<const uint4*>(kc + s_off);
            *reinterpret_cast<uint4*>(vc + d_off) = *reinterpret_cast<const uint4*>(vc + s_off);
        } else if constexpr (Kind == GqaKvKind::fp8) {
            auto* const kc = static_cast<uint8_t*>(k_cache);
            auto* const vc = static_cast<uint8_t*>(v_cache);
            const std::size_t s_off =
                (static_cast<std::size_t>(src_pos) * kv_heads + g) * k_gqa_d + 8 * lane;
            const std::size_t d_off =
                (static_cast<std::size_t>(dst_pos) * kv_heads + g) * k_gqa_d + 8 * lane;
            *reinterpret_cast<uint2*>(kc + d_off) = *reinterpret_cast<const uint2*>(kc + s_off);
            *reinterpret_cast<uint2*>(vc + d_off) = *reinterpret_cast<const uint2*>(vc + s_off);
        } else {
            uint16_t* const ks_src = seal_kv_slot_ptr(src_pos, g, k_sink, k_win);
            uint16_t* const ks_dst = seal_kv_slot_ptr(dst_pos, g, k_sink, k_win);
            uint16_t* const vs_src = seal_kv_slot_ptr(src_pos, g, v_sink, v_win);
            uint16_t* const vs_dst = seal_kv_slot_ptr(dst_pos, g, v_sink, v_win);
            *reinterpret_cast<uint4*>(ks_dst + 8 * lane) =
                *reinterpret_cast<const uint4*>(ks_src + 8 * lane);
            *reinterpret_cast<uint4*>(vs_dst + 8 * lane) =
                *reinterpret_cast<const uint4*>(vs_src + 8 * lane);
        }
    }
}

template <GqaKvKind Kind>
__global__ void __launch_bounds__(32)
gqa_compact_tree_kv_multi_kernel(const GqaCompactTreeKvParams p) {
    const int g = static_cast<int>(blockIdx.x);
    const int li = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (g >= p.kv_heads || li >= p.layers) return;

    int plen = p.path_len_dev != nullptr ? *p.path_len_dev : p.path_len;
    if (plen <= 1) return;
    if (plen > p.max_nodes) plen = p.max_nodes;
    const int64_t p0 = p.pos_dev != nullptr ? *p.pos_dev : p.pos0;
    compact_tree_kv_warp<Kind>(p.k_cache[li], p.v_cache[li], p.k_sink[li], p.v_sink[li],
                               p.k_win[li], p.v_win[li], p.kv_heads, g, p0, p.path_nodes_dev, plen,
                               p.max_nodes, lane);
}

template <GqaKvKind Kind>
__global__ void __launch_bounds__(32)
gqa_compact_tree_kv_batched_kernel(const AttnLaneControl* __restrict__ lanes_dev,
                                   const AttnSlotPointers* __restrict__ slots_dev,
                                   const int32_t* __restrict__ path_nodes_dev,
                                   const int32_t* __restrict__ path_lens_dev, int kv_heads,
                                   int m_stride, int path_stride) {
    const int g = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (g >= kv_heads) return;

    const AttnLaneControl ctrl = lanes_dev[b];
    if (!ctrl.active) return;
    int plen = path_lens_dev != nullptr ? path_lens_dev[b] : (ctrl.accepted_idx + 1);
    if (plen <= 1) return;
    if (plen > path_stride) plen = path_stride;
    if (plen > m_stride) plen = m_stride;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    const int32_t* const lane_path =
        path_nodes_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(path_stride);
    compact_tree_kv_warp<Kind>(slot.k_cache, slot.v_cache, slot.k_sink, slot.v_sink, slot.k_win,
                               slot.v_win, kv_heads, g, ctrl.pos0, lane_path, plen, m_stride, lane);
}

}

void gqa_warmup_smem_attributes(kv::Format fmt, const GqaShape& shape) {
    (void)shape;
    (void)device_sm_count();
    (void)device_max_smem_per_sm();
    (void)union_optin_smem_bytes(nullptr);
    dispatch_gqa_format(fmt, [](auto tag) {
        warmup_gqa_decode_tag<decltype(tag)>();
    });
    if (kv::is_sealed(fmt)) {
        dispatch_seal_format(fmt, [](auto tag) {
            warmup_gqa_seal_tag<decltype(tag)::k_bk, decltype(tag)::k_bv>();
        });
    }
}

void gqa_pack_kv(const GqaPackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_pack_kv: invalid shape");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr, "gqa_pack_kv: null k/v");
    auto s = static_cast<cudaStream_t>(stream);

    if (args.format == kv::Format::bf16) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null bf16 cache");
        const unsigned grid = static_cast<unsigned>(
            (static_cast<std::size_t>(args.tokens) * args.shape.kv_heads + 7u) / 8u);
        pack_gqa_bf16_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_cache),
            static_cast<uint16_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::fp8) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null fp8 cache");
        const unsigned grid = static_cast<unsigned>(
            (static_cast<std::size_t>(args.tokens) * args.shape.kv_heads + 7u) / 8u);
        pack_gqa_fp8_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, static_cast<uint8_t*>(args.k_cache),
            static_cast<uint8_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format), "gqa_pack_kv: unsupported format");
    SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                     args.v_win != nullptr,
                 "gqa_pack_kv: null seal sink/win");
    dispatch_seal_format(args.format, [&](auto tag) {
        run_pack_gqa_seal<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_seal_step(const GqaSealStep& args, Stream stream) {
    if (args.m <= 0 || args.layers <= 0) return;
    validate_gqa_shape(args.shape, "gqa_seal_step: invalid shape");
    SEPPIA_CHECK(args.pos != nullptr && args.m <= k_gqa_max_seal_step_m &&
                     args.layers <= kv::k_max_full_visits,
                 "gqa_seal_step: invalid args");
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_gqa_seal_step<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_seal_blocks(const GqaSealBlocks& args, Stream stream) {
    if (args.n_blocks <= 0 || args.layers <= 0) return;
    validate_gqa_shape(args.shape, "gqa_seal_blocks: invalid shape");
    constexpr int64_t k_min_block = k_seal_sink / k_seal_blk;
    SEPPIA_CHECK(args.b_start >= k_min_block && args.layers <= kv::k_max_full_visits,
                 "gqa_seal_blocks: invalid args");
    for (int i = 0; i < args.layers; ++i) {
        SEPPIA_CHECK(args.k_cache[i] != nullptr && args.v_cache[i] != nullptr &&
                         args.aux_cache[i] != nullptr && args.k_win[i] != nullptr &&
                         args.v_win[i] != nullptr,
                     "gqa_seal_blocks: null layer pointer");
    }
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_gqa_seal_blocks<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape) noexcept {
    if (max_m <= 0 || shape.q_heads <= 0) return 0;
    return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(shape.q_heads) *
           k_gqa_max_splits * k_part_stride * sizeof(float);
}

void gqa_decode(const GqaDecode& args, Stream stream) {
    validate_gqa_shape(args.shape, "gqa_decode: invalid shape");
    const int max_m_allowed =
        (args.tree_ancestor_masks != nullptr) ? k_gqa_max_tree_m : k_gqa_max_m;
    SEPPIA_CHECK(args.m >= 1 && args.m <= max_m_allowed, "gqa_decode: invalid m");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_decode: null q/out");
    SEPPIA_CHECK(args.compress_ratio >= 1, "gqa_decode: invalid compress_ratio");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_decode: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_decode: null kv cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs = args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    const std::size_t need_scratch = gqa_decode_scratch_bytes(args.m, args.shape);
    const bool has_scratch = (args.scratch != nullptr && args.scratch_bytes >= need_scratch);

    const bool is_seal = kv::is_sealed(args.format);
    const bool has_sparse_blocks = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const std::size_t need_union_scratch =
        has_sparse_blocks ? gqa_sparse_union_scratch_bytes(args.m, args.top_blocks) : 0;
    DecodeMode mode = DecodeMode::scalar;
    if (is_seal && args.m == 1 && args.shape.gqa() <= 8) {
        if (!has_sparse_blocks ||
            (args.top_blocks <= k_qsa_max_top_blocks &&
             is_seal_m1_compress_ratio(args.compress_ratio))) {
            mode = DecodeMode::seal_m1;
        } else {
            perf::state().note("gqa_seal_m1_fallback",
                               "sparse seal_m1 gate unmet; using scalar decode");
        }
    } else if (args.m >= 2 && args.m <= k_gqa_max_m && args.shape.gqa() <= 8) {
        if (!has_sparse_blocks) {
            mode = DecodeMode::dense_multi;
        } else if (args.top_blocks <= k_qsa_max_top_blocks &&
                   args.compress_ratio <= k_union_max_compress_ratio &&
                   args.budget_tokens / args.compress_ratio <= args.top_blocks &&
                   args.sparse_union_scratch != nullptr &&
                   args.sparse_union_scratch_bytes >= need_union_scratch) {
            mode = DecodeMode::sparse_union;
        } else if (args.sparse_union_scratch != nullptr) {
            perf::state().note("gqa_sparse_union_fallback",
                               "sparse union gate unmet; using scalar sparse decode");
        }
    } else if (args.m >= 2 && args.m <= k_gqa_max_m && has_sparse_blocks &&
               args.sparse_union_scratch != nullptr) {
        perf::state().note("gqa_sparse_union_fallback",
                           "gqa > 8; using scalar sparse decode");
    }

    const int q_groups = (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
    const int base_ctas = (mode != DecodeMode::scalar)
                              ? std::max(1, args.shape.kv_heads)
                              : std::max(1, args.m * args.shape.kv_heads * q_groups);
    const int sms = device_sm_count();
    int max_sp = std::clamp((sms + base_ctas - 1) / base_ctas, 1, k_gqa_max_splits);
    if (mode == DecodeMode::seal_m1) {
        const int target_ctas = std::clamp(device_max_smem_per_sm() / GqaSealM1Smem::k_bytes, 1, 2);
        max_sp = wave_quantized_max_splits(sms, base_ctas, target_ctas);
    }

    int splits = 1;
    if (has_scratch) {
        if (has_sparse_blocks) {
            const bool has_kv_bound = (args.pos_dev == nullptr) || (args.max_ctx_tokens > 0);
            const int64_t kv_bound =
                (args.pos_dev != nullptr)
                    ? static_cast<int64_t>(args.max_ctx_tokens)
                    : std::max<int64_t>(0, args.pos0 + static_cast<int64_t>(args.m));
            const int64_t sel_tokens =
                static_cast<int64_t>(args.top_blocks) * static_cast<int64_t>(args.compress_ratio);
            const int64_t single_tokens =
                (args.pos_dev != nullptr)
                    ? std::max<int64_t>(args.budget_tokens, sel_tokens)
                    : ((kv_bound > args.budget_tokens) ? sel_tokens : kv_bound);
            const int64_t union_tokens =
                (mode == DecodeMode::sparse_union)
                    ? (single_tokens +
                       ((static_cast<int64_t>(args.m) - 1) * single_tokens) / 7)
                    : single_tokens;
            const int64_t sparse_eff_tokens =
                has_kv_bound ? std::min(kv_bound, union_tokens) : union_tokens;
            if (sparse_eff_tokens > k_sparse_tokens_per_split) {
                const int64_t sp = (sparse_eff_tokens + k_sparse_tokens_per_split - 1) /
                                   k_sparse_tokens_per_split;
                splits = std::min(max_sp, static_cast<int>(sp));
            }
        } else {
            const int dense_keys =
                (args.pos_dev != nullptr)
                    ? (args.max_ctx_tokens > 0 ? args.max_ctx_tokens : 2048)
                    : static_cast<int>(args.pos0 + args.m);
            if (dense_keys > 16) {
                splits = std::min(max_sp, (dense_keys + 15) / 16);
            }
        }
    }

    auto s = static_cast<cudaStream_t>(stream);
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_decode<decltype(tag)>(args, splits, mode, gate_hs, gate_rs, scale_log2e, s);
    });
}

void gqa_pack_kv_batched(const GqaPackKvBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    validate_gqa_shape(args.shape, "gqa_pack_kv_batched: invalid shape");
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "gqa_pack_kv_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr && args.lanes_dev != nullptr &&
                     args.slots_dev != nullptr,
                 "gqa_pack_kv_batched: null pointer");

    const int default_rs = args.shape.kv_heads * k_gqa_d;
    const int k_rs = args.k_row_stride > 0 ? args.k_row_stride : default_rs;
    const int v_rs = args.v_row_stride > 0 ? args.v_row_stride : default_rs;
    auto s = static_cast<cudaStream_t>(stream);

    if (args.format == kv::Format::bf16) {
        const dim3 grid(
            static_cast<unsigned>((args.m_stride * args.shape.kv_heads + 7) / 8), 1u,
            static_cast<unsigned>(args.b_bucket));
        pack_gqa_bf16_batched_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), k_rs, v_rs,
            args.m_stride, args.shape.kv_heads, args.lanes_dev, args.slots_dev);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::fp8) {
        const dim3 grid(
            static_cast<unsigned>((args.m_stride * args.shape.kv_heads + 7) / 8), 1u,
            static_cast<unsigned>(args.b_bucket));
        pack_gqa_fp8_batched_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), k_rs, v_rs,
            args.m_stride, args.shape.kv_heads, args.lanes_dev, args.slots_dev);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format), "gqa_pack_kv_batched: unsupported format");
    const dim3 grid(
        static_cast<unsigned>((args.m_stride * args.shape.kv_heads * k_gqa_halves + 7) / 8), 1u,
        static_cast<unsigned>(args.b_bucket));
    pack_gqa_seal_tail_batched_kernel<<<grid, 256, 0, s>>>(
        static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), k_rs, v_rs,
        args.m_stride, args.shape.kv_heads, args.lanes_dev, args.slots_dev);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t gqa_batch_decode_scratch_bytes(int max_batch, int max_m,
                                           const GqaShape& shape) noexcept {
    if (max_batch <= 0) return 0;
    return static_cast<std::size_t>(max_batch) * gqa_decode_scratch_bytes(max_m, shape);
}

void gqa_decode_batched(const GqaDecodeBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    validate_gqa_shape(args.shape, "gqa_decode_batched: invalid shape");
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "gqa_decode_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr && args.lanes_dev != nullptr &&
                     args.slots_dev != nullptr,
                 "gqa_decode_batched: null pointer");
    SEPPIA_CHECK(args.compress_ratio >= 1, "gqa_decode_batched: invalid compress_ratio");
    SEPPIA_CHECK((args.out_q8_qs == nullptr) == (args.out_q8_ds == nullptr),
                 "gqa_decode_batched: mismatched q8 output pointers");

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale = args.scale > 0.0f
                                 ? args.scale
                                 : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    const bool is_seal = kv::is_sealed(args.format);
    const bool has_sparse_blocks =
        args.sparse_qsa && (args.selected_blocks != nullptr && args.top_blocks > 0);
    const std::size_t lane_union_bytes =
        has_sparse_blocks ? gqa_sparse_union_scratch_bytes(args.m_stride, args.top_blocks) : 0;
    const std::size_t need_union_scratch =
        static_cast<std::size_t>(args.b_bucket) * lane_union_bytes;

    DecodeMode mode = DecodeMode::scalar;
    if (is_seal && args.m_stride == 1 && args.shape.gqa() <= 8) {
        if (!has_sparse_blocks ||
            (args.top_blocks <= k_qsa_max_top_blocks &&
             is_seal_m1_compress_ratio(args.compress_ratio))) {
            mode = DecodeMode::seal_m1;
        } else {
            perf::state().note("gqa_seal_m1_fallback",
                               "sparse seal_m1 gate unmet; using scalar decode");
        }
    } else if (args.m_stride >= 2 && args.m_stride <= k_gqa_max_m && args.shape.gqa() <= 8) {
        if (!has_sparse_blocks) {
            mode = DecodeMode::dense_multi;
        } else if (args.top_blocks <= k_qsa_max_top_blocks &&
                   args.compress_ratio <= k_union_max_compress_ratio &&
                   args.budget_tokens / args.compress_ratio <= args.top_blocks &&
                   args.sparse_union_scratch != nullptr &&
                   args.sparse_union_scratch_bytes >= need_union_scratch) {
            mode = DecodeMode::sparse_union;
        } else if (args.sparse_union_scratch != nullptr) {
            perf::state().note("gqa_sparse_union_fallback",
                               "sparse union gate unmet; using scalar sparse decode");
        }
    } else if (args.m_stride >= 2 && has_sparse_blocks && args.sparse_union_scratch != nullptr) {
        perf::state().note("gqa_sparse_union_fallback",
                           "gqa > 8; using scalar sparse decode");
    }

    const int q_groups = (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
    const int base_ctas =
        (mode != DecodeMode::scalar)
            ? std::max(1, args.b_bucket * args.shape.kv_heads)
            : std::max(1, args.b_bucket * args.m_stride * args.shape.kv_heads * q_groups);
    const int sms = device_sm_count();
    int max_sp = std::clamp((sms + base_ctas - 1) / base_ctas, 1, k_gqa_max_splits);
    if (mode == DecodeMode::seal_m1) {
        const int target_ctas = std::clamp(device_max_smem_per_sm() / GqaSealM1Smem::k_bytes, 1, 2);
        max_sp = wave_quantized_max_splits(sms, base_ctas, target_ctas);
    }

    int splits = 1;
    if (args.max_splits > 0) {
        const int req_splits = std::clamp(args.max_splits, 1, k_gqa_max_splits);
        const std::size_t req_scratch = static_cast<std::size_t>(args.b_bucket) *
                                        static_cast<std::size_t>(args.m_stride) *
                                        static_cast<std::size_t>(args.shape.q_heads) *
                                        static_cast<std::size_t>(req_splits) * k_part_stride *
                                        sizeof(float);
        if (req_splits == 1 || (args.scratch != nullptr && args.scratch_bytes >= req_scratch)) {
            splits = req_splits;
        } else if (args.scratch != nullptr) {
            perf::state().note("gqa_batch_splitk_fallback",
                               "insufficient batched split-k scratch; using single split");
        }
    } else {
        const std::size_t need_scratch =
            gqa_batch_decode_scratch_bytes(args.b_bucket, args.m_stride, args.shape);
        const bool has_scratch = (args.scratch != nullptr && args.scratch_bytes >= need_scratch);
        if (has_scratch) {
            if (has_sparse_blocks) {
                const bool has_kv_bound = (args.max_ctx_tokens > 0);
                const int64_t kv_bound = static_cast<int64_t>(args.max_ctx_tokens);
                const int64_t sel_tokens = static_cast<int64_t>(args.top_blocks) *
                                           static_cast<int64_t>(args.compress_ratio);
                const int64_t single_tokens = std::max<int64_t>(args.budget_tokens, sel_tokens);
                const int64_t union_tokens =
                    (mode == DecodeMode::sparse_union)
                        ? (single_tokens +
                           ((static_cast<int64_t>(args.m_stride) - 1) * single_tokens) / 7)
                        : single_tokens;
                const int64_t sparse_eff_tokens =
                    has_kv_bound ? std::min(kv_bound, union_tokens) : union_tokens;
                if (sparse_eff_tokens > k_sparse_tokens_per_split) {
                    const int64_t sp = (sparse_eff_tokens + k_sparse_tokens_per_split - 1) /
                                       k_sparse_tokens_per_split;
                    splits = std::min(max_sp, static_cast<int>(sp));
                }
            } else {
                const int dense_keys = args.max_ctx_tokens > 0 ? args.max_ctx_tokens : 2048;
                if (dense_keys > 16) {
                    splits = std::min(max_sp, (dense_keys + 15) / 16);
                }
            }
        }
    }

    auto s = static_cast<cudaStream_t>(stream);
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_decode_batched<decltype(tag)>(args, splits, mode, gate_hs, gate_rs, scale_log2e,
                                              has_sparse_blocks, lane_union_bytes, s);
    });
}

void gqa_compact_tree_kv_multi(const GqaCompactTreeKvMulti& args, Stream stream) {
    if (args.layers <= 0 || args.max_nodes <= 0) return;
    if (args.path_len_dev == nullptr && args.path_len <= 1) return;
    validate_gqa_shape(args.shape, "gqa_compact_tree_kv_multi: invalid shape");
    SEPPIA_CHECK(args.layers <= kv::k_max_full_visits && args.max_nodes <= k_gqa_max_tree_m,
                 "gqa_compact_tree_kv_multi: invalid layers or max_nodes");
    SEPPIA_CHECK(args.path_nodes_dev != nullptr,
                 "gqa_compact_tree_kv_multi: null path_nodes_dev");

    GqaCompactTreeKvParams p{};
    p.pos0 = args.pos0;
    p.pos_dev = args.pos_dev;
    p.path_nodes_dev = args.path_nodes_dev;
    p.path_len_dev = args.path_len_dev;
    p.path_len = args.path_len;
    p.max_nodes = args.max_nodes;
    p.kv_heads = args.shape.kv_heads;
    p.layers = args.layers;
    const bool is_seal = kv::is_sealed(args.format);
    for (int i = 0; i < args.layers; ++i) {
        if (is_seal) {
            SEPPIA_CHECK(args.k_sink[i] != nullptr && args.v_sink[i] != nullptr &&
                             args.k_win[i] != nullptr && args.v_win[i] != nullptr,
                         "gqa_compact_tree_kv_multi: null seal sink/win");
        } else {
            SEPPIA_CHECK(args.k_cache[i] != nullptr && args.v_cache[i] != nullptr,
                         "gqa_compact_tree_kv_multi: null kv cache");
        }
        p.k_cache[i] = args.k_cache[i];
        p.v_cache[i] = args.v_cache[i];
        p.k_sink[i] = args.k_sink[i];
        p.v_sink[i] = args.v_sink[i];
        p.k_win[i] = args.k_win[i];
        p.v_win[i] = args.v_win[i];
    }

    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(args.layers));
    if (args.format == kv::Format::bf16) {
        gqa_compact_tree_kv_multi_kernel<GqaKvKind::bf16><<<grid, 32, 0, s>>>(p);
    } else if (args.format == kv::Format::fp8) {
        gqa_compact_tree_kv_multi_kernel<GqaKvKind::fp8><<<grid, 32, 0, s>>>(p);
    } else {
        SEPPIA_CHECK(is_seal, "gqa_compact_tree_kv_multi: unsupported format");
        gqa_compact_tree_kv_multi_kernel<GqaKvKind::seal><<<grid, 32, 0, s>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_compact_tree_kv(const GqaCompactTreeKv& args, Stream stream) {
    GqaCompactTreeKvMulti m{};
    m.format = args.format;
    m.pos0 = args.pos0;
    m.pos_dev = args.pos_dev;
    m.path_nodes_dev = args.path_nodes_dev;
    m.path_len_dev = args.path_len_dev;
    m.path_len = args.path_len;
    m.max_nodes = args.max_nodes;
    m.layers = 1;
    m.k_cache[0] = args.k_cache;
    m.v_cache[0] = args.v_cache;
    m.k_sink[0] = args.k_sink;
    m.v_sink[0] = args.v_sink;
    m.k_win[0] = args.k_win;
    m.v_win[0] = args.v_win;
    m.shape = args.shape;
    gqa_compact_tree_kv_multi(m, stream);
}

void gqa_compact_tree_kv_batched(const GqaCompactTreeKvBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    validate_gqa_shape(args.shape, "gqa_compact_tree_kv_batched: invalid shape");
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "gqa_compact_tree_kv_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.lanes_dev != nullptr && args.slots_dev != nullptr &&
                     args.path_nodes_dev != nullptr,
                 "gqa_compact_tree_kv_batched: null pointer");
    const int eff_path_stride = args.path_stride > 0 ? args.path_stride : args.m_stride;
    SEPPIA_CHECK(eff_path_stride > 0, "gqa_compact_tree_kv_batched: invalid path_stride");

    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(args.b_bucket));
    if (args.format == kv::Format::bf16) {
        gqa_compact_tree_kv_batched_kernel<GqaKvKind::bf16><<<grid, 32, 0, s>>>(
            args.lanes_dev, args.slots_dev, args.path_nodes_dev, args.path_lens_dev,
            args.shape.kv_heads, args.m_stride, eff_path_stride);
    } else if (args.format == kv::Format::fp8) {
        gqa_compact_tree_kv_batched_kernel<GqaKvKind::fp8><<<grid, 32, 0, s>>>(
            args.lanes_dev, args.slots_dev, args.path_nodes_dev, args.path_lens_dev,
            args.shape.kv_heads, args.m_stride, eff_path_stride);
    } else {
        SEPPIA_CHECK(kv::is_sealed(args.format),
                     "gqa_compact_tree_kv_batched: unsupported format");
        gqa_compact_tree_kv_batched_kernel<GqaKvKind::seal><<<grid, 32, 0, s>>>(
            args.lanes_dev, args.slots_dev, args.path_nodes_dev, args.path_lens_dev,
            args.shape.kv_heads, args.m_stride, eff_path_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}

}
