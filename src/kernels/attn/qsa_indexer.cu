#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/qsa_prefill_u16.cuh"

#include "core/host/math.h"
#include "core/host/perf.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_append_nw = 4;
constexpr int k_append_nt = k_append_nw * 32;
constexpr int k_score_nw = 8;
constexpr int k_score_nt = k_score_nw * 32;
constexpr int k_score_blocks_per_warp = 4;
constexpr int k_score_blocks_per_cta = k_score_nw * k_score_blocks_per_warp;
constexpr int k_score_tc_nw = 4;
constexpr int k_score_tc_nt = k_score_tc_nw * 32;
constexpr int k_score_tc_bm = 16;
constexpr int k_score_tc_bn = 64;
constexpr int k_score_tc_dch = k_qsa_head_dim / 8;
constexpr int k_topk_nt = 256;
constexpr int k_topk_h0_bins = 4096;
constexpr int k_topk_h1_bins = 1024;
constexpr int k_topk_cand_cap = 2048;
constexpr int k_topk_multi_max_m = k_gqa_max_m;
constexpr int k_topk_multi_min_blocks = 4096;
constexpr int k_topk_multi_splits_hi = 16;
constexpr int k_topk_multi_splits_lo = 8;
constexpr int k_max_qsa_heads = 16;

static_assert(4 * k_topk_multi_splits_hi == k_topk_multi_max_m * k_topk_multi_splits_lo);

constexpr int topk_max_splits_for_m(int m) noexcept {
    if (m <= 0 || m > k_topk_multi_max_m) return 1;
    return (m <= 4) ? k_topk_multi_splits_hi : k_topk_multi_splits_lo;
}

constexpr std::size_t topk_half_bytes(int max_m, int max_splits, int top_blocks) noexcept {
    const std::size_t elems = static_cast<std::size_t>(max_m) *
                              static_cast<std::size_t>(max_splits) *
                              static_cast<std::size_t>(top_blocks);
    return math::align_up(elems * sizeof(uint32_t), std::size_t{256});
}

struct TopkScratchViews {
    uint32_t* keys = nullptr;
    int32_t* idxs = nullptr;
};

TopkScratchViews topk_scratch_views(void* scratch, int m, int max_splits,
                                    int top_blocks) noexcept {
    const std::size_t half = topk_half_bytes(m, max_splits, top_blocks);
    auto* const base = static_cast<char*>(scratch);
    return TopkScratchViews{
        .keys = reinterpret_cast<uint32_t*>(base),
        .idxs = reinterpret_cast<int32_t*>(base + half),
    };
}

__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_kernel(const uint16_t* __restrict__ k_raw,
                         const float* __restrict__ k_norm_weight, float norm_eps, int rotary_dim,
                         float neg_2_log_theta_over_d, int compress_ratio, int tokens,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         const float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b >= b_end) return;

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int slot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            float v[4];
            load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    if (k_norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(mu[0], mu[0], fmaf(mu[1], mu[1], fmaf(mu[2], mu[2], mu[3] * mu[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane);
        mu[0] *= rs * w.x;
        mu[1] *= rs * w.y;
        mu[2] *= rs * w.z;
        mu[3] *= rs * w.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(&s_vec[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
        __syncwarp();

        const int half_rot = rotary_dim >> 1;
        const float block_pos = static_cast<float>(b * compress_ratio);
        // Cody-Waite 2*pi reduction before __sincosf avoids libm local-memory stack spills.
        constexpr float k_inv_two_pi = 0.15915494309189533577f;
        constexpr float k_two_pi_hi = 6.28318500518798828125f;
        constexpr float k_two_pi_lo = 3.019915982909033e-7f;
        for (int pair = lane; pair < half_rot; pair += 32) {
            const float inv_freq = __expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
            const float angle = block_pos * inv_freq;
            const float turns = rintf(angle * k_inv_two_pi);
            const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
            float s = 0.0f;
            float c = 0.0f;
            __sincosf(rem, &s, &c);
            const float x0 = s_vec[warp][pair];
            const float x1 = s_vec[warp][pair + half_rot];
            s_vec[warp][pair] = fmaf(x0, c, -x1 * s);
            s_vec[warp][pair + half_rot] = fmaf(x0, s, x1 * c);
        }
        __syncwarp();

        const float4 r = *reinterpret_cast<const float4*>(&s_vec[warp][4 * lane]);
        mu[0] = r.x;
        mu[1] = r.y;
        mu[2] = r.z;
        mu[3] = r.w;
    }

    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__global__ void __launch_bounds__(32)
qsa_save_tail_kernel(const uint16_t* __restrict__ k_raw, int compress_ratio, int tokens,
                     int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                     float* __restrict__ k_raw_tail, float* __restrict__ k_raw_tail_snap) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    if (k_raw_tail_snap != nullptr) {
        const std::size_t tail_elems = static_cast<std::size_t>(compress_ratio) * k_qsa_head_dim;
        int slot = static_cast<int>(p0 % compress_ratio);
        for (int s = 0; s < tokens; ++s) {
            if (slot + 1 < compress_ratio) {
                float v[4];
                load_bf16x4(k_raw + static_cast<std::size_t>(s) * k_qsa_head_dim + 4 * lane, v);
                *reinterpret_cast<float4*>(
                    k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
            }
            float* const snap = k_raw_tail_snap + static_cast<std::size_t>(s) * tail_elems;
            for (int r = 0; r < compress_ratio; ++r) {
                const float4 cur = *reinterpret_cast<const float4*>(
                    k_raw_tail + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane);
                *reinterpret_cast<float4*>(
                    snap + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane) = cur;
            }
            if (++slot == compress_ratio) slot = 0;
        }
        return;
    }
    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        float v[4];
        load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void __launch_bounds__(k_score_nt)
qsa_score_blocks_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                        int q_heads, int compress_ratio, int64_t pos0_val,
                        const int64_t* __restrict__ pos_dev, int max_blocks, bool committed_only,
                        float* __restrict__ scores) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int n_vis = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis < max_blocks ? n_vis : max_blocks;
    const int b_base = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (b_base >= n_blocks) return;

    const auto* const q_row =
        q_idx + static_cast<std::size_t>(mi) * q_heads * k_qsa_head_dim;
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
#pragma unroll
    for (int step = 0; step < k_score_blocks_per_warp; ++step) {
        const int b = b_base + step * k_score_nw + warp;
        if (b >= n_blocks) break;
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(
            k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane);
        float k4[4];
        fp8x::unpack_e4m3x4(pk, k4);
        float total = 0.0f;
        for (int h = 0; h < q_heads; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
            const float d = warp_reduce_sum(
                fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
            total += fmaxf(d, 0.0f);
        }
        if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
    }
}

__device__ __forceinline__ void stage_qsa_q_head(uint16_t* dst, const uint16_t* __restrict__ q_idx,
                                                 int m_base, int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_tc_bm * k_score_tc_dch) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_tc_nt, 4)
qsa_score_blocks_tc_kernel(const uint16_t* __restrict__ q_idx,
                           const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                           int compress_ratio, int64_t pos0_val,
                           const int64_t* __restrict__ pos_dev, int max_blocks, bool committed_only,
                           float* __restrict__ scores) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[2][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_tc_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int n_vis_max = qsa_committed_blocks(p0, m_end - 1, compress_ratio, committed_only);
    const int n_blocks_max = n_vis_max < max_blocks ? n_vis_max : max_blocks;
    if (b_base >= n_blocks_max) return;

    stage_qsa_q_head(s_q[0], q_idx, m_base, m, q_heads, 0, tid);

#pragma unroll
    for (int u = 0; u < (k_score_tc_bn * (k_qsa_head_dim / 16)) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 3;
        const int c = id & 7;
        const int b = b_base + r;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_blocks_max) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
        }
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
    }

    cp_async_wait<0>();
    __syncthreads();

    float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) {
            stage_qsa_q_head(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
        }

        float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                     kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                      warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                      kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
            mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
        }

        if (h + 1 < q_heads) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + gid + r * 8;
        if (mi < m) {
            const int nv = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
            n_blocks_r[r] = nv < max_blocks ? nv : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            const int mi = m_base + gid + r * 8;
            const int b = b_base + warp * 16 + nt * 8 + t4 * 2 + (e & 1);
            if (b < n_blocks_r[r]) {
                scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                    fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
    }
}

union TopkShared {
    uint32_t hist0[k_topk_h0_bins];
    int32_t warp_out[8][k_qsa_max_top_blocks];
    struct {
        uint32_t key[k_topk_cand_cap];
        int32_t idx[k_topk_cand_cap];
    } cand;
};
static_assert(sizeof(TopkShared) == 16384u);
static_assert(8 * k_qsa_max_top_blocks * sizeof(int32_t) == sizeof(TopkShared));
static_assert(k_topk_cand_cap <= 8 * 8 * 32);

struct alignas(8) TopkOutPtrs {
    uint32_t* keys;
    int32_t* idxs;
};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    const uint32_t raw = __float_as_uint(x);
    const bool is_nan = (raw & 0x7FFFFFFFu) > 0x7F800000u;
    const uint32_t ord = (raw > 0x80000000u) ? ~raw : (raw | 0x80000000u);
    return is_nan ? 0u : ord;
}

__device__ __forceinline__ uint32_t merge_eq_state(uint32_t a, uint32_t b) {
    if (a == 0u) return b;
    if (b == 0u) return a;
    const uint32_t diff = (((a ^ b) & 0xFFFFFu) != 0u) ? 0x40000000u : 0u;
    return a | (b & 0x40000000u) | diff;
}

template <int kBins>
__device__ __forceinline__ void zero_u32x4(uint32_t* dst, int tid) {
    static_assert((kBins % (4 * k_topk_nt)) == 0);
    auto* const v4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int i = 0; i < (kBins / 4) / k_topk_nt; ++i) {
        v4[i * k_topk_nt + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void hist_add_masked(uint32_t* hist, uint32_t bin, uint32_t active_mask,
                                                int lane) {
    const uint32_t peers = __match_any_sync(active_mask, bin);
    if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
    }
}

__device__ __forceinline__ int smem_lower_bound(const int32_t* arr, int n, int32_t val) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

struct ScoreSliceSource {
    const float* base;
    int id_offset;

    __device__ __forceinline__ uint32_t key(int pos) const {
        return float_to_ordered_u32(__ldg(&base[pos]));
    }
    __device__ __forceinline__ int32_t id(int pos) const {
        return static_cast<int32_t>(id_offset + pos);
    }
};

struct CandSource {
    const uint32_t* keys;
    const int32_t* idxs;

    __device__ __forceinline__ uint32_t key(int pos) const { return __ldg(&keys[pos]); }
    __device__ __forceinline__ int32_t id(int pos) const { return __ldg(&idxs[pos]); }
};

__device__ __forceinline__ int compute_topk_eff_splits(int n_blocks, int top_blocks,
                                                       int max_splits) {
    if (n_blocks <= top_blocks * 2) return 1;
    const int ratio = n_blocks / top_blocks;
    int s = 1;
    while (s < max_splits && (((s + 1) * (s + 1) + 1) >> 1) <= ratio) ++s;
    const int cap = n_blocks / (top_blocks * 2);
    if (s > cap) s = cap;
    return s < 1 ? 1 : s;
}

template <int kShift, class Source, bool EmitKeys>
__device__ __forceinline__ void emit_ascending_ge(
    Source src, int n, uint32_t thresh, int32_t (*s_warp_out)[k_qsa_max_top_blocks],
    uint32_t* s_warp_cnt, const TopkOutPtrs& s_out, int warp, int lane) {
    const int w_chunk = (((n + 7) >> 3) + 31) & ~31;
    const int b_lo = (warp * w_chunk < n) ? (warp * w_chunk) : n;
    const int b_hi = (b_lo + w_chunk < n) ? (b_lo + w_chunk) : n;
    const uint32_t lane_mask = (1u << lane) - 1u;

    uint32_t w_cnt = 0u;
    for (int base = b_lo; base < b_hi; base += 128) {
        uint32_t k4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * 32 + lane;
            k4[s] = (b < b_hi) ? src.key(b) : 0u;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * 32 + lane;
            bool take = false;
            if (b < b_hi) {
                if constexpr (kShift > 0) {
                    take = (k4[s] >> kShift) >= thresh;
                } else {
                    take = k4[s] >= thresh;
                }
            }
            const uint32_t bal = __ballot_sync(0xFFFFFFFFu, take);
            if (bal != 0u) {
                if (take) {
                    s_warp_out[warp][w_cnt + static_cast<uint32_t>(__popc(bal & lane_mask))] = b;
                }
                w_cnt += static_cast<uint32_t>(__popc(bal));
            }
        }
    }
    if (lane == 0) s_warp_cnt[warp] = w_cnt;
    __syncthreads();

    uint32_t w_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) w_base += s_warp_cnt[w];
    }
    int32_t* const out_idxs = s_out.idxs;
    uint32_t* const out_keys = EmitKeys ? s_out.keys : nullptr;
    for (uint32_t i = static_cast<uint32_t>(lane); i < w_cnt; i += 32u) {
        const int pos = s_warp_out[warp][i];
        out_idxs[w_base + i] = src.id(pos);
        if constexpr (EmitKeys) {
            if (out_keys != nullptr) out_keys[w_base + i] = src.key(pos);
        } else {
            (void)out_keys;
        }
    }
}

template <int kBins>
__device__ __forceinline__ void find_hist_pivot_desc(const uint32_t* hist, uint32_t rem,
                                                     uint32_t* s_warp_cnt, uint32_t* s_out,
                                                     int warp, int lane) {
    static_assert((kBins % 256) == 0);
    constexpr int k_bins_per_warp = kBins / 8;
    const int w_base = (7 - warp) * k_bins_per_warp;

    uint32_t w_sum = 0u;
#pragma unroll
    for (int off = 0; off < k_bins_per_warp; off += 32) {
        w_sum += hist[w_base + off + lane];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, o);
    }
    if (lane == 0) s_warp_cnt[warp] = w_sum;
    if (warp == 0 && lane < 4) s_out[lane] = 0u;
    __syncthreads();

    uint32_t w_pref = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) w_pref += s_warp_cnt[w];
    }
    const uint32_t w_tot = s_warp_cnt[warp];

    if (w_pref < rem && w_pref + w_tot >= rem) {
        uint32_t acc = w_pref;
        for (int off = k_bins_per_warp - 32; off >= 0; off -= 32) {
            const int bin = w_base + off + (31 - lane);
            const uint32_t c = hist[bin];
            uint32_t scan = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, d);
                if (lane >= d) scan += prev;
            }
            const uint32_t chunk_tot = __shfl_sync(0xFFFFFFFFu, scan, 31);
            if (acc + chunk_tot >= rem) {
                const uint32_t hit = __ballot_sync(0xFFFFFFFFu, acc + scan >= rem);
                const int win_lane = __ffs(static_cast<int>(hit)) - 1;
                if (lane == win_lane) {
                    const uint32_t n_gt = acc + (scan - c);
                    s_out[0] = static_cast<uint32_t>(bin);
                    s_out[1] = n_gt;
                    s_out[2] = rem - n_gt;
                    s_out[3] = c;
                }
                break;
            }
            acc += chunk_tot;
        }
    }
    __syncthreads();
}

template <class Source, bool EmitKeys>
__device__ __forceinline__ void select_topk_cta(
    Source src, int n, int k, TopkShared& s_buf, uint32_t (&s_hist1)[k_topk_h1_bins],
    int32_t (&s_sel)[k_qsa_max_top_blocks], uint32_t (&s_warp_cnt)[2][8], uint32_t (&s_meta)[4],
    TopkOutPtrs& s_out, uint32_t* __restrict__ out_keys, int32_t* __restrict__ out_idxs, int tid,
    int warp, int lane) {
    // Stage CTA-uniform output pointers in SMEM to keep peak register pressure <= 64 GPRs.
    if (tid == 0) {
        s_out.keys = out_keys;
        s_out.idxs = out_idxs;
    }
    zero_u32x4<k_topk_h0_bins>(s_buf.hist0, tid);
    zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
    __syncthreads();

    for (int base = 0; base < n; base += 4 * k_topk_nt) {
        uint32_t k4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * k_topk_nt + tid;
            k4[s] = (b < n) ? src.key(b) : 0u;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * k_topk_nt + tid;
            const bool valid = (b < n);
            const uint32_t vmask = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
                hist_add_masked(s_buf.hist0, k4[s] >> 20, vmask, lane);
            }
        }
    }
    __syncthreads();

    find_hist_pivot_desc<k_topk_h0_bins>(s_buf.hist0, static_cast<uint32_t>(k), s_warp_cnt[0],
                                         s_meta, warp, lane);
    const uint32_t pivot0 = s_meta[0];
    const uint32_t rem0 = s_meta[2];
    const uint32_t pcnt0 = s_meta[3];

    if (pcnt0 == rem0) {
        emit_ascending_ge<20, Source, EmitKeys>(src, n, pivot0, s_buf.warp_out, s_warp_cnt[0],
                                                s_out, warp, lane);
        return;
    }

    const uint32_t lane_mask = (1u << lane) - 1u;

    if (pcnt0 <= static_cast<uint32_t>(k_topk_cand_cap)) {
        uint32_t gt_total = 0u;
        uint32_t eq_total = 0u;
        int parity = 0;
        for (int base = 0; base < n; base += 1024) {
            const int w_base_b = base + warp * 128;
            uint32_t key[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int b = w_base_b + s * 32 + lane;
                key[s] = (b < n) ? src.key(b) : 0u;
            }
            uint32_t gt_mask[4];
            uint32_t eq_mask[4];
            uint32_t w_gt = 0u;
            uint32_t w_eq = 0u;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int b = w_base_b + s * 32 + lane;
                const bool valid = (b < n);
                const uint32_t bin = key[s] >> 20;
                const bool is_gt = valid && (bin > pivot0);
                const bool is_eq = valid && (bin == pivot0);
                gt_mask[s] = __ballot_sync(0xFFFFFFFFu, is_gt);
                eq_mask[s] = __ballot_sync(0xFFFFFFFFu, is_eq);
                w_gt += static_cast<uint32_t>(__popc(gt_mask[s]));
                w_eq += static_cast<uint32_t>(__popc(eq_mask[s]));
                if (is_eq) {
                    hist_add_masked(s_hist1, (key[s] >> 10) & 0x3FFu, eq_mask[s], lane);
                }
            }
            // Double-buffered s_warp_cnt[parity] prevents WAR race with only one barrier per chunk.
            if (lane == 0) s_warp_cnt[parity][warp] = (w_gt << 16) | w_eq;
            if (__syncthreads_or((w_gt | w_eq) != 0u)) {
                uint32_t pref = 0u;
                uint32_t tot = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t c = s_warp_cnt[parity][w];
                    if (w < warp) pref += c;
                    tot += c;
                }
                uint32_t gt_pos = gt_total + (pref >> 16);
                uint32_t eq_pos = eq_total + (pref & 0xFFFFu);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int b = w_base_b + s * 32 + lane;
                    if (gt_mask[s] != 0u) {
                        if ((gt_mask[s] >> lane) & 1u) {
                            s_sel[gt_pos + static_cast<uint32_t>(__popc(gt_mask[s] & lane_mask))] =
                                b;
                        }
                        gt_pos += static_cast<uint32_t>(__popc(gt_mask[s]));
                    }
                    if (eq_mask[s] != 0u) {
                        if ((eq_mask[s] >> lane) & 1u) {
                            const uint32_t slot =
                                eq_pos + static_cast<uint32_t>(__popc(eq_mask[s] & lane_mask));
                            s_buf.cand.key[slot] = key[s];
                            s_buf.cand.idx[slot] = b;
                        }
                        eq_pos += static_cast<uint32_t>(__popc(eq_mask[s]));
                    }
                }
                gt_total += (tot >> 16);
                eq_total += (tot & 0xFFFFu);
            }
            parity ^= 1;
        }
        __syncthreads();

        find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem0, s_warp_cnt[0], s_meta, warp, lane);
        const uint32_t pivot1 = s_meta[0];
        const uint32_t rem1 = s_meta[2];
        const uint32_t pcnt1 = s_meta[3];

        uint32_t thresh = (pivot0 << 20) | (pivot1 << 10);
        uint32_t rem_eq = 0u;
        bool cmp_ge_only = (pcnt1 == rem1);
        if (!cmp_ge_only) {
            zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
            __syncthreads();
            for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
                const uint32_t i = base + static_cast<uint32_t>(tid);
                uint32_t key = 0u;
                bool match = false;
                if (i < pcnt0) {
                    key = s_buf.cand.key[i];
                    match = (((key >> 10) & 0x3FFu) == pivot1);
                }
                const uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
                if (match) hist_add_masked(s_hist1, key & 0x3FFu, mmask, lane);
            }
            __syncthreads();
            find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem1, s_warp_cnt[0], s_meta, warp, lane);
            thresh |= s_meta[0];
            rem_eq = s_meta[2];
            cmp_ge_only = (s_meta[3] == rem_eq);
        }

        const int pcnt = static_cast<int>(pcnt0);
        const int c_chunk = (((pcnt + 7) >> 3) + 31) & ~31;
        const int c_lo = (warp * c_chunk < pcnt) ? (warp * c_chunk) : pcnt;
        const int c_hi = (c_lo + c_chunk < pcnt) ? (c_lo + c_chunk) : pcnt;

        uint32_t gt_bits = 0u;
        uint32_t eq_bits = 0u;
        for (int step = 0; step < 8; ++step) {
            const int base = c_lo + step * 32;
            if (base >= c_hi) break;
            const int i = base + lane;
            if (i < c_hi) {
                const uint32_t key = s_buf.cand.key[i];
                if (cmp_ge_only ? (key >= thresh) : (key > thresh)) {
                    gt_bits |= (1u << step);
                } else if (!cmp_ge_only && key == thresh) {
                    eq_bits |= (1u << step);
                }
            }
        }

        uint32_t w_gt = static_cast<uint32_t>(__popc(gt_bits));
        uint32_t w_eq = static_cast<uint32_t>(__popc(eq_bits));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            w_gt += __shfl_xor_sync(0xFFFFFFFFu, w_gt, o);
            w_eq += __shfl_xor_sync(0xFFFFFFFFu, w_eq, o);
        }
        if (lane == 0) s_warp_cnt[0][warp] = (w_gt << 16) | w_eq;
        __syncthreads();

        uint32_t pos = gt_total;
        uint32_t eq_cur = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t packed = s_warp_cnt[0][w];
            const uint32_t wg = packed >> 16;
            const uint32_t we = packed & 0xFFFFu;
            const uint32_t take_e =
                (eq_cur < rem_eq) ? ((rem_eq - eq_cur < we) ? (rem_eq - eq_cur) : we) : 0u;
            if (w < warp) pos += wg + take_e;
            if (w == warp) break;
            eq_cur += we;
        }

        for (int step = 0; step < 8; ++step) {
            const int base = c_lo + step * 32;
            if (base >= c_hi) break;
            const bool is_gt = ((gt_bits >> step) & 1u) != 0u;
            const bool is_eq = ((eq_bits >> step) & 1u) != 0u;
            const uint32_t eq_bal = __ballot_sync(0xFFFFFFFFu, is_eq);
            const uint32_t eq_rank = eq_cur + static_cast<uint32_t>(__popc(eq_bal & lane_mask));
            const bool take = is_gt || (is_eq && eq_rank < rem_eq);
            const uint32_t take_bal = __ballot_sync(0xFFFFFFFFu, take);
            if (take) {
                s_sel[pos + static_cast<uint32_t>(__popc(take_bal & lane_mask))] =
                    s_buf.cand.idx[base + lane];
            }
            pos += static_cast<uint32_t>(__popc(take_bal));
            eq_cur += static_cast<uint32_t>(__popc(eq_bal));
        }
        __syncthreads();

        const int n_gt = static_cast<int>(gt_total);
        const int n_eq = k - n_gt;
        for (int i = tid; i < k; i += k_topk_nt) {
            const int32_t val = s_sel[i];
            const int rank = (i < n_gt)
                                 ? (i + smem_lower_bound(s_sel + n_gt, n_eq, val))
                                 : ((i - n_gt) + smem_lower_bound(s_sel, n_gt, val));
            s_buf.warp_out[0][rank] = val;
        }
        __syncthreads();
        int32_t* const dst_idxs = s_out.idxs;
        uint32_t* const dst_keys = EmitKeys ? s_out.keys : nullptr;
        for (int i = tid; i < k; i += k_topk_nt) {
            const int idx = s_buf.warp_out[0][i];
            dst_idxs[i] = src.id(idx);
            if constexpr (EmitKeys) {
                if (dst_keys != nullptr) dst_keys[i] = src.key(idx);
            } else {
                (void)dst_keys;
            }
        }
        return;
    }

    uint32_t eq_state = 0u;
    for (int base = 0; base < n; base += 2 * k_topk_nt) {
        uint32_t k2[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b = base + s * k_topk_nt + tid;
            k2[s] = (b < n) ? src.key(b) : 0u;
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b = base + s * k_topk_nt + tid;
            const bool match = (b < n) && ((k2[s] >> 20) == pivot0);
            const uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
            if (match) {
                hist_add_masked(s_hist1, (k2[s] >> 10) & 0x3FFu, mmask, lane);
                eq_state = merge_eq_state(eq_state, 0x80000000u | (k2[s] & 0xFFFFFu));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        eq_state = merge_eq_state(eq_state, __shfl_xor_sync(0xFFFFFFFFu, eq_state, o));
    }
    if (lane == 0) s_warp_cnt[0][warp] = eq_state;
    __syncthreads();

    uint32_t cta_eq = s_warp_cnt[0][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        cta_eq = merge_eq_state(cta_eq, s_warp_cnt[0][w]);
    }
    // SMEM WAR barrier: drain s_warp_cnt reads before next phase overwrites s_warp_cnt.
    __syncthreads();

    uint32_t thresh = 0u;
    uint32_t need_eq = 0u;
    if ((cta_eq & 0xC0000000u) == 0x80000000u) {
        thresh = (pivot0 << 20) | (cta_eq & 0xFFFFFu);
        need_eq = rem0;
    } else {
        find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem0, s_warp_cnt[0], s_meta, warp, lane);
        const uint32_t pivot1 = s_meta[0];
        const uint32_t rem1 = s_meta[2];
        const uint32_t pcnt1 = s_meta[3];
        const uint32_t prefix22 = (pivot0 << 10) | pivot1;

        if (pcnt1 == rem1) {
            emit_ascending_ge<10, Source, EmitKeys>(src, n, prefix22, s_buf.warp_out,
                                                    s_warp_cnt[0], s_out, warp, lane);
            return;
        }

        zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
        __syncthreads();
        for (int base = 0; base < n; base += 2 * k_topk_nt) {
            uint32_t k2[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int b = base + s * k_topk_nt + tid;
                k2[s] = (b < n) ? src.key(b) : 0u;
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int b = base + s * k_topk_nt + tid;
                const bool match = (b < n) && ((k2[s] >> 10) == prefix22);
                const uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
                if (match) hist_add_masked(s_hist1, k2[s] & 0x3FFu, mmask, lane);
            }
        }
        __syncthreads();

        find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem1, s_warp_cnt[0], s_meta, warp, lane);
        thresh = (prefix22 << 10) | s_meta[0];
        need_eq = s_meta[2];
        const uint32_t eq_cnt = s_meta[3];

        if (eq_cnt == need_eq) {
            emit_ascending_ge<0, Source, EmitKeys>(src, n, thresh, s_buf.warp_out, s_warp_cnt[0],
                                                   s_out, warp, lane);
            return;
        }
    }

    const int w_chunk = (((n + 7) >> 3) + 31) & ~31;
    const int b_lo = (warp * w_chunk < n) ? (warp * w_chunk) : n;
    const int b_hi = (b_lo + w_chunk < n) ? (b_lo + w_chunk) : n;

    uint32_t my_gt = 0u;
    uint32_t my_eq = 0u;
    for (int base = b_lo; base < b_hi; base += 128) {
        uint32_t k4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * 32 + lane;
            k4[s] = (b < b_hi) ? src.key(b) : 0u;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int b = base + s * 32 + lane;
            if (b < b_hi) {
                if (k4[s] > thresh) ++my_gt;
                else if (k4[s] == thresh) ++my_eq;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_gt += __shfl_xor_sync(0xFFFFFFFFu, my_gt, o);
        my_eq += __shfl_xor_sync(0xFFFFFFFFu, my_eq, o);
    }
    if (lane == 0) {
        s_warp_cnt[0][warp] = my_gt;
        s_warp_cnt[1][warp] = my_eq;
    }
    __syncthreads();

    uint32_t out_off = 0u;
    uint32_t eq_cur = 0u;
    uint32_t my_take = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t wg = s_warp_cnt[0][w];
        const uint32_t we = s_warp_cnt[1][w];
        const uint32_t take_e =
            (eq_cur < need_eq) ? ((need_eq - eq_cur < we) ? (need_eq - eq_cur) : we) : 0u;
        if (w < warp) {
            out_off += wg + take_e;
            eq_cur += we;
        } else if (w == warp) {
            my_take = wg + take_e;
            break;
        }
    }
    if (my_take == 0u) return;

    uint32_t w_cnt = 0u;
    for (int base = b_lo; base < b_hi && w_cnt < my_take; base += 32) {
        const int b = base + lane;
        const bool valid = (b < b_hi);
        const uint32_t key = valid ? src.key(b) : 0u;
        const bool is_gt = valid && (key > thresh);
        const bool is_eq = valid && (key == thresh);
        const uint32_t eq_bal = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t eq_rank = eq_cur + static_cast<uint32_t>(__popc(eq_bal & lane_mask));
        const bool take = is_gt || (is_eq && eq_rank < need_eq);
        const uint32_t take_bal = __ballot_sync(0xFFFFFFFFu, take);
        if (take) {
            s_buf.warp_out[warp][w_cnt + static_cast<uint32_t>(__popc(take_bal & lane_mask))] = b;
        }
        w_cnt += static_cast<uint32_t>(__popc(take_bal));
        eq_cur += static_cast<uint32_t>(__popc(eq_bal));
    }
    __syncwarp();
    int32_t* const dst_idxs = s_out.idxs;
    uint32_t* const dst_keys = EmitKeys ? s_out.keys : nullptr;
    for (uint32_t i = static_cast<uint32_t>(lane); i < w_cnt; i += 32u) {
        const int idx = s_buf.warp_out[warp][i];
        dst_idxs[out_off + i] = src.id(idx);
        if constexpr (EmitKeys) {
            if (dst_keys != nullptr) dst_keys[out_off + i] = src.key(idx);
        } else {
            (void)dst_keys;
        }
    }
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       bool committed_only, int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int n_vis = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < max_blocks ? n_vis : max_blocks);
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k > 0 ? k : 0;

    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
    if (n_blocks <= top_blocks) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] = (i < n_blocks) ? i : -1;
        }
        return;
    }

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    const ScoreSliceSource src{score_row, 0};
    select_topk_cta<ScoreSliceSource, false>(src, n_blocks, k, s_buf, s_hist1, s_sel, s_warp_cnt,
                                             s_meta, s_out, nullptr, out_row, tid, warp, lane);
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_stage1_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                              int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                              bool committed_only, int max_splits, uint32_t* __restrict__ cand_keys,
                              int32_t* __restrict__ cand_idxs,
                              int32_t* __restrict__ selected_blocks,
                              int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int n_vis = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < max_blocks ? n_vis : max_blocks);
    const int eff_splits = compute_topk_eff_splits(n_blocks, top_blocks, max_splits);
    if (split_idx >= eff_splits) return;

    int slice_lo = 0;
    int slice_len = n_blocks;
    uint32_t* out_keys = nullptr;
    int32_t* out_idxs = nullptr;
    if (eff_splits == 1) {
        const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
        if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k > 0 ? k : 0;
        out_idxs = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
        if (n_blocks <= top_blocks) {
            for (int i = tid; i < top_blocks; i += k_topk_nt) {
                out_idxs[i] = (i < n_blocks) ? i : -1;
            }
            return;
        }
    } else {
        const int base_len = n_blocks / eff_splits;
        const int rem = n_blocks - base_len * eff_splits;
        slice_lo = split_idx * base_len + (split_idx < rem ? split_idx : rem);
        slice_len = base_len + (split_idx < rem ? 1 : 0);
        const std::size_t out_off =
            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(max_splits) +
             static_cast<std::size_t>(split_idx)) *
            static_cast<std::size_t>(top_blocks);
        out_keys = cand_keys + out_off;
        out_idxs = cand_idxs + out_off;
    }

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    const ScoreSliceSource src{score_row + slice_lo, slice_lo};
    select_topk_cta<ScoreSliceSource, true>(src, slice_len, top_blocks, s_buf, s_hist1, s_sel,
                                            s_warp_cnt, s_meta, s_out, out_keys, out_idxs, tid,
                                            warp, lane);
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_stage2_kernel(const uint32_t* __restrict__ cand_keys,
                              const int32_t* __restrict__ cand_idxs, int compress_ratio,
                              int top_blocks, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                              int max_blocks, bool committed_only, int max_splits,
                              int32_t* __restrict__ selected_blocks,
                              int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int n_vis = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < max_blocks ? n_vis : max_blocks);
    const int eff_splits = compute_topk_eff_splits(n_blocks, top_blocks, max_splits);
    if (eff_splits <= 1) return;

    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = top_blocks;

    const std::size_t row_off = static_cast<std::size_t>(mi) *
                                static_cast<std::size_t>(max_splits) *
                                static_cast<std::size_t>(top_blocks);
    const int total_cands = eff_splits * top_blocks;
    int32_t* const out_row =
        selected_blocks + static_cast<std::size_t>(mi) * static_cast<std::size_t>(top_blocks);
    const CandSource src{cand_keys + row_off, cand_idxs + row_off};
    select_topk_cta<CandSource, false>(src, total_cands, top_blocks, s_buf, s_hist1, s_sel,
                                       s_warp_cnt, s_meta, s_out, nullptr, out_row, tid, warp,
                                       lane);
}

constexpr int k_prep_nw = 4;
constexpr int k_prep_nt = k_prep_nw * 32;

__device__ __forceinline__ void store_f32x4_bf16(uint16_t* dst, const float (&v)[4]) {
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
    uint32_t u0 = 0u;
    uint32_t u1 = 0u;
    *reinterpret_cast<__nv_bfloat162*>(&u0) = p0;
    *reinterpret_cast<__nv_bfloat162*>(&u1) = p1;
    *reinterpret_cast<uint2*>(dst) = make_uint2(u0, u1);
}

__device__ __forceinline__ void apply_partial_rope_smem(float* s_head, int rotary_dim,
                                                        float pos_f, float neg_2_log_theta_over_d,
                                                        int lane) {
    const int half_rot = rotary_dim >> 1;
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    for (int pair = lane; pair < half_rot; pair += 32) {
        const float inv_freq = __expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
        const float angle = pos_f * inv_freq;
        const float turns = rintf(angle * k_inv_two_pi);
        const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
        float s = 0.0f;
        float c = 0.0f;
        __sincosf(rem, &s, &c);
        const float x0 = s_head[pair];
        const float x1 = s_head[pair + half_rot];
        s_head[pair] = fmaf(x0, c, -x1 * s);
        s_head[pair + half_rot] = fmaf(x0, s, x1 * c);
    }
}

__device__ __forceinline__ void prep_head_256(const uint16_t* src, const float* norm_weight,
                                              float norm_eps, int rotary_dim, float pos_f,
                                              float neg_2_log_theta_over_d, float* s_head,
                                              uint16_t* dst, int lane) {
    float x0[4];
    float x1[4];
    load_bf16x4(src + 4 * lane, x0);
    load_bf16x4(src + 128 + 4 * lane, x1);

    if (norm_weight != nullptr) {
        const float ss0 = fmaf(x0[0], x0[0], fmaf(x0[1], x0[1], fmaf(x0[2], x0[2], x0[3] * x0[3])));
        const float ss1 = fmaf(x1[0], x1[0], fmaf(x1[1], x1[1], fmaf(x1[2], x1[2], x1[3] * x1[3])));
        const float ss = warp_reduce_sum(ss0 + ss1);
        const float rs = rsqrtf(fmaf(ss, 1.0f / 256.0f, norm_eps));
        const float4 w0 = *reinterpret_cast<const float4*>(norm_weight + 4 * lane);
        const float4 w1 = *reinterpret_cast<const float4*>(norm_weight + 128 + 4 * lane);
        x0[0] *= rs * w0.x;
        x0[1] *= rs * w0.y;
        x0[2] *= rs * w0.z;
        x0[3] *= rs * w0.w;
        x1[0] *= rs * w1.x;
        x1[1] *= rs * w1.y;
        x1[2] *= rs * w1.z;
        x1[3] *= rs * w1.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(s_head + 4 * lane) = make_float4(x0[0], x0[1], x0[2], x0[3]);
        if (rotary_dim > 128) {
            *reinterpret_cast<float4*>(s_head + 128 + 4 * lane) =
                make_float4(x1[0], x1[1], x1[2], x1[3]);
        }
        __syncwarp();
        apply_partial_rope_smem(s_head, rotary_dim, pos_f, neg_2_log_theta_over_d, lane);
        __syncwarp();
        const float4 r0 = *reinterpret_cast<const float4*>(s_head + 4 * lane);
        x0[0] = r0.x;
        x0[1] = r0.y;
        x0[2] = r0.z;
        x0[3] = r0.w;
        if (rotary_dim > 128) {
            const float4 r1 = *reinterpret_cast<const float4*>(s_head + 128 + 4 * lane);
            x1[0] = r1.x;
            x1[1] = r1.y;
            x1[2] = r1.z;
            x1[3] = r1.w;
        }
    }

    store_f32x4_bf16(dst + 4 * lane, x0);
    store_f32x4_bf16(dst + 128 + 4 * lane, x1);
}

__device__ __forceinline__ void prep_head_128(const uint16_t* src, const float* norm_weight,
                                              float norm_eps, int rotary_dim, float pos_f,
                                              float neg_2_log_theta_over_d, float* s_head,
                                              uint16_t* dst, int lane) {
    float x0[4];
    load_bf16x4(src + 4 * lane, x0);

    if (norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(x0[0], x0[0], fmaf(x0[1], x0[1], fmaf(x0[2], x0[2], x0[3] * x0[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / 128.0f, norm_eps));
        const float4 w0 = *reinterpret_cast<const float4*>(norm_weight + 4 * lane);
        x0[0] *= rs * w0.x;
        x0[1] *= rs * w0.y;
        x0[2] *= rs * w0.z;
        x0[3] *= rs * w0.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(s_head + 4 * lane) = make_float4(x0[0], x0[1], x0[2], x0[3]);
        __syncwarp();
        apply_partial_rope_smem(s_head, rotary_dim, pos_f, neg_2_log_theta_over_d, lane);
        __syncwarp();
        const float4 r0 = *reinterpret_cast<const float4*>(s_head + 4 * lane);
        x0[0] = r0.x;
        x0[1] = r0.y;
        x0[2] = r0.z;
        x0[3] = r0.w;
    }

    store_f32x4_bf16(dst + 4 * lane, x0);
}

__global__ void __launch_bounds__(k_prep_nt)
qsa_qkv_prep_batched_kernel(const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
                            int q_in_row_stride, int k_in_row_stride, int v_in_row_stride,
                            int q_in_head_stride, int k_in_head_stride, int v_in_head_stride,
                            const float* __restrict__ q_norm_weight,
                            const float* __restrict__ k_norm_weight, float norm_eps, int rotary_dim,
                            float neg_2_log_theta_over_d, int q_heads, int kv_heads, int head_dim,
                            int m_stride, const AttnLaneControl* __restrict__ lanes_dev,
                            uint16_t* q_out, uint16_t* k_out, uint16_t* v_out) {
    __shared__ float s_rot[k_prep_nw][k_gqa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_heads = q_heads + kv_heads + (v_out != nullptr ? kv_heads : 0);
    const int item = static_cast<int>(blockIdx.x) * k_prep_nw + warp;
    if (item >= m_stride * total_heads) return;

    const int r = item / total_heads;
    const int h_all = item - r * total_heads;
    const int lane_b = static_cast<int>(blockIdx.y);
    const int global_row = lane_b * m_stride + r;
    const AttnLaneControl ctrl = lanes_dev[lane_b];

    if (h_all < q_heads) {
        uint16_t* const dst =
            q_out + (static_cast<std::size_t>(global_row) * q_heads + h_all) * head_dim;
        if (!ctrl.active) {
            if (head_dim == 256 || lane < 16) {
                *reinterpret_cast<uint4*>(dst + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        const uint16_t* const src = q_in +
                                    static_cast<std::size_t>(global_row) * q_in_row_stride +
                                    static_cast<std::size_t>(h_all) * q_in_head_stride;
        const float pos_f = static_cast<float>(ctrl.rope_pos + r);
        if (head_dim == 256) {
            prep_head_256(src, q_norm_weight, norm_eps, rotary_dim, pos_f, neg_2_log_theta_over_d,
                          s_rot[warp], dst, lane);
        } else {
            prep_head_128(src, q_norm_weight, norm_eps, rotary_dim, pos_f, neg_2_log_theta_over_d,
                          s_rot[warp], dst, lane);
        }
        return;
    }

    if (h_all < q_heads + kv_heads) {
        const int hk = h_all - q_heads;
        uint16_t* const dst =
            k_out + (static_cast<std::size_t>(global_row) * kv_heads + hk) * head_dim;
        if (!ctrl.active) {
            if (head_dim == 256 || lane < 16) {
                *reinterpret_cast<uint4*>(dst + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        const uint16_t* const src = k_in +
                                    static_cast<std::size_t>(global_row) * k_in_row_stride +
                                    static_cast<std::size_t>(hk) * k_in_head_stride;
        const float pos_f = static_cast<float>(ctrl.rope_pos + r);
        if (head_dim == 256) {
            prep_head_256(src, k_norm_weight, norm_eps, rotary_dim, pos_f, neg_2_log_theta_over_d,
                          s_rot[warp], dst, lane);
        } else {
            prep_head_128(src, k_norm_weight, norm_eps, rotary_dim, pos_f, neg_2_log_theta_over_d,
                          s_rot[warp], dst, lane);
        }
        return;
    }

    const int hv = h_all - (q_heads + kv_heads);
    uint16_t* const dst =
        v_out + (static_cast<std::size_t>(global_row) * kv_heads + hv) * head_dim;
    if (!ctrl.active) {
        if (head_dim == 256 || lane < 16) {
            *reinterpret_cast<uint4*>(dst + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint16_t* const src = v_in +
                                static_cast<std::size_t>(global_row) * v_in_row_stride +
                                static_cast<std::size_t>(hv) * v_in_head_stride;
    if (dst != src && (head_dim == 256 || lane < 16)) {
        *reinterpret_cast<uint4*>(dst + 8 * lane) =
            *reinterpret_cast<const uint4*>(src + 8 * lane);
    }
}

__global__ void __launch_bounds__(k_prep_nt)
qsa_idx_prep_batched_kernel(const uint16_t* q_in, const uint16_t* k_in, int q_in_row_stride,
                            int k_in_row_stride, int q_in_head_stride,
                            const float* __restrict__ q_norm_weight, float norm_eps, int q_heads,
                            int rotary_dim, float neg_2_log_theta_over_d, int m_stride,
                            const AttnLaneControl* __restrict__ lanes_dev, uint16_t* q_out,
                            uint16_t* k_out) {
    __shared__ float s_rot[k_prep_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int total_heads = q_heads + (k_out != nullptr ? 1 : 0);
    const int item = static_cast<int>(blockIdx.x) * k_prep_nw + warp;
    if (item >= m_stride * total_heads) return;

    const int r = item / total_heads;
    const int h_all = item - r * total_heads;
    const int lane_b = static_cast<int>(blockIdx.y);
    const int global_row = lane_b * m_stride + r;
    const AttnLaneControl ctrl = lanes_dev[lane_b];

    if (h_all < q_heads) {
        uint16_t* const dst =
            q_out + (static_cast<std::size_t>(global_row) * q_heads + h_all) * k_qsa_head_dim;
        if (!ctrl.active) {
            if (lane < 16) {
                *reinterpret_cast<uint4*>(dst + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        const uint16_t* const src = q_in +
                                    static_cast<std::size_t>(global_row) * q_in_row_stride +
                                    static_cast<std::size_t>(h_all) * q_in_head_stride;
        const float pos_f = static_cast<float>(ctrl.pos0 + r);
        prep_head_128(src, q_norm_weight, norm_eps, rotary_dim, pos_f, neg_2_log_theta_over_d,
                      s_rot[warp], dst, lane);
        return;
    }

    uint16_t* const dst = k_out + static_cast<std::size_t>(global_row) * k_qsa_head_dim;
    if (!ctrl.active) {
        if (lane < 16) {
            *reinterpret_cast<uint4*>(dst + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint16_t* const src = k_in + static_cast<std::size_t>(global_row) * k_in_row_stride;
    if (dst != src && lane < 16) {
        *reinterpret_cast<uint4*>(dst + 8 * lane) =
            *reinterpret_cast<const uint4*>(src + 8 * lane);
    }
}

__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_batched_kernel(const uint16_t* __restrict__ k_raw, int k_row_stride,
                                 const float* __restrict__ k_norm_weight, float norm_eps,
                                 int rotary_dim, float neg_2_log_theta_over_d, int compress_ratio,
                                 int m_stride, const AttnLaneControl* __restrict__ lanes_dev,
                                 const AttnSlotPointers* __restrict__ slots_dev) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int lane_b = static_cast<int>(blockIdx.y);
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int tokens = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = ctrl.pos0;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b >= b_end) return;

    const AttnSlotPointers slot = slots_dev[ctrl.phys_slot];
    const float* const k_raw_tail = slot.qsa_k_tail;
    auto* const k_pool_fp8 = static_cast<uint8_t*>(slot.qsa_pool_fp8);
    const uint16_t* const k_raw_lane =
        k_raw + static_cast<std::size_t>(lane_b * m_stride) * k_row_stride;

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int tslot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<std::size_t>(tslot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            float v[4];
            load_bf16x4(k_raw_lane + static_cast<std::size_t>(t - p0) * k_row_stride + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    if (k_norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(mu[0], mu[0], fmaf(mu[1], mu[1], fmaf(mu[2], mu[2], mu[3] * mu[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane);
        mu[0] *= rs * w.x;
        mu[1] *= rs * w.y;
        mu[2] *= rs * w.z;
        mu[3] *= rs * w.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(&s_vec[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
        __syncwarp();
        apply_partial_rope_smem(s_vec[warp], rotary_dim, static_cast<float>(b * compress_ratio),
                                neg_2_log_theta_over_d, lane);
        __syncwarp();
        const float4 r = *reinterpret_cast<const float4*>(&s_vec[warp][4 * lane]);
        mu[0] = r.x;
        mu[1] = r.y;
        mu[2] = r.z;
        mu[3] = r.w;
    }

    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__global__ void __launch_bounds__(32)
qsa_save_tail_batched_kernel(const uint16_t* __restrict__ k_raw, int k_row_stride,
                             int compress_ratio, int m_stride, bool record_tail_snap,
                             const AttnLaneControl* __restrict__ lanes_dev,
                             const AttnSlotPointers* __restrict__ slots_dev) {
    const int lane_b = static_cast<int>(blockIdx.x);
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int tokens = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = ctrl.pos0;
    const AttnSlotPointers sp = slots_dev[ctrl.phys_slot];
    float* const k_raw_tail = sp.qsa_k_tail;
    float* const k_raw_tail_snap = record_tail_snap ? sp.qsa_k_tail_snap : nullptr;
    const uint16_t* const k_raw_lane =
        k_raw + static_cast<std::size_t>(lane_b * m_stride) * k_row_stride;

    if (k_raw_tail_snap != nullptr) {
        const std::size_t tail_elems = static_cast<std::size_t>(compress_ratio) * k_qsa_head_dim;
        int slot = static_cast<int>(p0 % compress_ratio);
        for (int s = 0; s < tokens; ++s) {
            if (slot + 1 < compress_ratio) {
                float v[4];
                load_bf16x4(k_raw_lane + static_cast<std::size_t>(s) * k_row_stride + 4 * lane, v);
                *reinterpret_cast<float4*>(
                    k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
            }
            float* const snap = k_raw_tail_snap + static_cast<std::size_t>(s) * tail_elems;
            for (int r = 0; r < compress_ratio; ++r) {
                const float4 cur = *reinterpret_cast<const float4*>(
                    k_raw_tail + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane);
                *reinterpret_cast<float4*>(
                    snap + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane) = cur;
            }
            if (++slot == compress_ratio) slot = 0;
        }
        return;
    }

    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        float v[4];
        load_bf16x4(k_raw_lane + static_cast<std::size_t>(t - p0) * k_row_stride + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

__device__ __forceinline__ void stage_qsa_q_head_strided(uint16_t* dst,
                                                         const uint16_t* __restrict__ q_idx,
                                                         int q_row_stride, int m_base, int m,
                                                         int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_tc_bm * k_score_tc_dch) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src = q_idx +
                                    static_cast<std::size_t>(mi_safe) * q_row_stride +
                                    static_cast<std::size_t>(h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_nt)
qsa_score_blocks_batched_kernel(const uint16_t* __restrict__ q_idx, int q_row_stride, int q_heads,
                                int compress_ratio, int m_stride, int max_blocks,
                                bool committed_only, const AttnLaneControl* __restrict__ lanes_dev,
                                const AttnSlotPointers* __restrict__ slots_dev, void* scratch,
                                std::size_t lane_scratch_bytes) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int lane_b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int mi = static_cast<int>(blockIdx.y);
    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    if (mi >= m_lane) return;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (ctrl.qsa_blocks > 0 && b_base >= ctrl.qsa_blocks) return;

    const int lane_cap =
        (ctrl.qsa_blocks > 0 && ctrl.qsa_blocks < max_blocks) ? ctrl.qsa_blocks : max_blocks;
    const int n_vis = qsa_committed_blocks(ctrl.pos0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis < lane_cap ? n_vis : lane_cap;
    if (b_base >= n_blocks) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto* const k_pool_fp8 =
        static_cast<const uint8_t*>(slots_dev[ctrl.phys_slot].qsa_pool_fp8);
    const uint16_t* const q_row =
        q_idx + static_cast<std::size_t>(lane_b * m_stride + mi) * q_row_stride;
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    auto* const scores_lane = reinterpret_cast<float*>(
        static_cast<char*>(scratch) + static_cast<std::size_t>(lane_b) * lane_scratch_bytes);
    float* const score_row = scores_lane + static_cast<std::size_t>(mi) * max_blocks;
#pragma unroll
    for (int step = 0; step < k_score_blocks_per_warp; ++step) {
        const int b = b_base + step * k_score_nw + warp;
        if (b >= n_blocks) break;
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(
            k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane);
        float k4[4];
        fp8x::unpack_e4m3x4(pk, k4);
        float total = 0.0f;
        for (int h = 0; h < q_heads; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
            const float d = warp_reduce_sum(
                fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
            total += fmaxf(d, 0.0f);
        }
        if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
    }
}

__device__ __forceinline__ void qsa_score_blocks_tc_cta(
    const uint16_t* __restrict__ q_idx_lane, int q_row_stride,
    const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads, int compress_ratio, int64_t p0,
    int lane_cap, int max_blocks, bool committed_only, int b_base, int m_base,
    float* __restrict__ scores_lane) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[2][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;
    const int n_vis_max = qsa_committed_blocks(p0, m_end - 1, compress_ratio, committed_only);
    const int n_blocks_max = n_vis_max < lane_cap ? n_vis_max : lane_cap;
    if (b_base >= n_blocks_max) return;

    stage_qsa_q_head_strided(s_q[0], q_idx_lane, q_row_stride, m_base, m, 0, tid);

#pragma unroll
    for (int u = 0; u < (k_score_tc_bn * (k_qsa_head_dim / 16)) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 3;
        const int c = id & 7;
        const int b = b_base + r;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_blocks_max) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
        }
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
    }

    cp_async_wait<0>();
    __syncthreads();

    float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) {
            stage_qsa_q_head_strided(s_q[cur ^ 1], q_idx_lane, q_row_stride, m_base, m, h + 1, tid);
        }

        float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                     kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                      warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                      kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
            mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
        }

        if (h + 1 < q_heads) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + gid + r * 8;
        if (mi < m) {
            const int nv = qsa_committed_blocks(p0, mi, compress_ratio, committed_only);
            n_blocks_r[r] = nv < lane_cap ? nv : lane_cap;
        } else {
            n_blocks_r[r] = 0;
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            const int mi = m_base + gid + r * 8;
            const int b = b_base + warp * 16 + nt * 8 + t4 * 2 + (e & 1);
            if (b < n_blocks_r[r]) {
                scores_lane[static_cast<std::size_t>(mi) * max_blocks + b] =
                    fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(k_score_tc_nt, 4)
qsa_score_blocks_tc_batched_kernel(const uint16_t* __restrict__ q_idx, int q_row_stride,
                                   int m_stride, int q_heads, int compress_ratio, int max_blocks,
                                   bool committed_only,
                                   const AttnLaneControl* __restrict__ lanes_dev,
                                   const AttnSlotPointers* __restrict__ slots_dev, void* scratch,
                                   std::size_t lane_scratch_bytes) {
    const int lane_b = static_cast<int>(blockIdx.z);
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0) return;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_tc_bn;
    if (ctrl.qsa_blocks > 0 && b_base >= ctrl.qsa_blocks) return;

    const int m_lane = ctrl.m_valid < m_stride ? ctrl.m_valid : m_stride;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    if (m_base >= m_lane) return;

    const int lane_cap =
        (ctrl.qsa_blocks > 0 && ctrl.qsa_blocks < max_blocks) ? ctrl.qsa_blocks : max_blocks;
    const auto* const k_pool_fp8 =
        static_cast<const uint8_t*>(slots_dev[ctrl.phys_slot].qsa_pool_fp8);
    const uint16_t* const q_idx_lane =
        q_idx + static_cast<std::size_t>(lane_b * m_stride) * q_row_stride;
    auto* const scores_lane = reinterpret_cast<float*>(
        static_cast<char*>(scratch) + static_cast<std::size_t>(lane_b) * lane_scratch_bytes);

    qsa_score_blocks_tc_cta(q_idx_lane, q_row_stride, k_pool_fp8, m_lane, q_heads, compress_ratio,
                            ctrl.pos0, lane_cap, max_blocks, committed_only, b_base, m_base,
                            scores_lane);
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_batched_kernel(const void* __restrict__ scratch, std::size_t lane_scratch_bytes,
                               int m_stride, int compress_ratio, int top_blocks, int max_blocks,
                               bool committed_only, const AttnLaneControl* __restrict__ lanes_dev,
                               int32_t* __restrict__ selected_blocks,
                               int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int mi = static_cast<int>(blockIdx.x);
    const int lane_b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int global_row = lane_b * m_stride + mi;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(global_row) * top_blocks;
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0 || mi >= ctrl.m_valid) {
        if (tid == 0 && selected_counts != nullptr) selected_counts[global_row] = 0;
        for (int i = tid; i < top_blocks; i += k_topk_nt) out_row[i] = -1;
        return;
    }

    const int lane_cap =
        (ctrl.qsa_blocks > 0 && ctrl.qsa_blocks < max_blocks) ? ctrl.qsa_blocks : max_blocks;
    const int n_vis = qsa_committed_blocks(ctrl.pos0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < lane_cap ? n_vis : lane_cap);
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[global_row] = k > 0 ? k : 0;

    if (n_blocks <= top_blocks) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] = (i < n_blocks) ? i : -1;
        }
        return;
    }

    const auto* const scores_lane = reinterpret_cast<const float*>(
        static_cast<const char*>(scratch) + static_cast<std::size_t>(lane_b) * lane_scratch_bytes);
    const float* const score_row = scores_lane + static_cast<std::size_t>(mi) * max_blocks;
    const ScoreSliceSource src{score_row, 0};
    select_topk_cta<ScoreSliceSource, false>(src, n_blocks, k, s_buf, s_hist1, s_sel, s_warp_cnt,
                                             s_meta, s_out, nullptr, out_row, tid, warp, lane);
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_stage1_batched_kernel(void* scratch, std::size_t lane_scratch_bytes,
                                      std::size_t aligned_scores_bytes, std::size_t topk_half,
                                      int m_stride, int compress_ratio, int top_blocks,
                                      int max_blocks, bool committed_only, int max_splits,
                                      const AttnLaneControl* __restrict__ lanes_dev,
                                      int32_t* __restrict__ selected_blocks,
                                      int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int lane_b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int global_row = lane_b * m_stride + mi;
    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0 || mi >= ctrl.m_valid) {
        if (split_idx == 0) {
            if (tid == 0 && selected_counts != nullptr) selected_counts[global_row] = 0;
            int32_t* const out_row =
                selected_blocks + static_cast<std::size_t>(global_row) * top_blocks;
            for (int i = tid; i < top_blocks; i += k_topk_nt) out_row[i] = -1;
        }
        return;
    }

    const int lane_cap =
        (ctrl.qsa_blocks > 0 && ctrl.qsa_blocks < max_blocks) ? ctrl.qsa_blocks : max_blocks;
    const int n_vis = qsa_committed_blocks(ctrl.pos0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < lane_cap ? n_vis : lane_cap);
    const int eff_splits = compute_topk_eff_splits(n_blocks, top_blocks, max_splits);
    if (split_idx >= eff_splits) return;

    char* const lane_ws =
        static_cast<char*>(scratch) + static_cast<std::size_t>(lane_b) * lane_scratch_bytes;
    const auto* const scores_lane = reinterpret_cast<const float*>(lane_ws);

    int slice_lo = 0;
    int slice_len = n_blocks;
    uint32_t* out_keys = nullptr;
    int32_t* out_idxs = nullptr;
    if (eff_splits == 1) {
        const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
        if (tid == 0 && selected_counts != nullptr) selected_counts[global_row] = k > 0 ? k : 0;
        out_idxs = selected_blocks + static_cast<std::size_t>(global_row) * top_blocks;
        if (n_blocks <= top_blocks) {
            for (int i = tid; i < top_blocks; i += k_topk_nt) {
                out_idxs[i] = (i < n_blocks) ? i : -1;
            }
            return;
        }
    } else {
        auto* const cand_keys = reinterpret_cast<uint32_t*>(lane_ws + aligned_scores_bytes);
        auto* const cand_idxs =
            reinterpret_cast<int32_t*>(lane_ws + aligned_scores_bytes + topk_half);
        const int base_len = n_blocks / eff_splits;
        const int rem = n_blocks - base_len * eff_splits;
        slice_lo = split_idx * base_len + (split_idx < rem ? split_idx : rem);
        slice_len = base_len + (split_idx < rem ? 1 : 0);
        const std::size_t out_off =
            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(max_splits) +
             static_cast<std::size_t>(split_idx)) *
            static_cast<std::size_t>(top_blocks);
        out_keys = cand_keys + out_off;
        out_idxs = cand_idxs + out_off;
    }

    const float* const score_row = scores_lane + static_cast<std::size_t>(mi) * max_blocks;
    const ScoreSliceSource src{score_row + slice_lo, slice_lo};
    select_topk_cta<ScoreSliceSource, true>(src, slice_len, top_blocks, s_buf, s_hist1, s_sel,
                                            s_warp_cnt, s_meta, s_out, out_keys, out_idxs, tid,
                                            warp, lane);
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_stage2_batched_kernel(const void* __restrict__ scratch,
                                      std::size_t lane_scratch_bytes,
                                      std::size_t aligned_scores_bytes, std::size_t topk_half,
                                      int m_stride, int compress_ratio, int top_blocks,
                                      int max_blocks, bool committed_only, int max_splits,
                                      const AttnLaneControl* __restrict__ lanes_dev,
                                      int32_t* __restrict__ selected_blocks,
                                      int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ __align__(16) int32_t s_sel[k_qsa_max_top_blocks];
    __shared__ uint32_t s_warp_cnt[2][8];
    __shared__ uint32_t s_meta[4];
    __shared__ TopkOutPtrs s_out;

    const int mi = static_cast<int>(blockIdx.x);
    const int lane_b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const AttnLaneControl ctrl = lanes_dev[lane_b];
    if (!ctrl.active || ctrl.m_valid <= 0 || mi >= ctrl.m_valid) return;

    const int lane_cap =
        (ctrl.qsa_blocks > 0 && ctrl.qsa_blocks < max_blocks) ? ctrl.qsa_blocks : max_blocks;
    const int n_vis = qsa_committed_blocks(ctrl.pos0, mi, compress_ratio, committed_only);
    const int n_blocks = n_vis <= 0 ? 0 : (n_vis < lane_cap ? n_vis : lane_cap);
    const int eff_splits = compute_topk_eff_splits(n_blocks, top_blocks, max_splits);
    if (eff_splits <= 1) return;

    const int global_row = lane_b * m_stride + mi;
    if (tid == 0 && selected_counts != nullptr) selected_counts[global_row] = top_blocks;

    const char* const lane_ws =
        static_cast<const char*>(scratch) + static_cast<std::size_t>(lane_b) * lane_scratch_bytes;
    const auto* const cand_keys =
        reinterpret_cast<const uint32_t*>(lane_ws + aligned_scores_bytes);
    const auto* const cand_idxs =
        reinterpret_cast<const int32_t*>(lane_ws + aligned_scores_bytes + topk_half);

    const std::size_t row_off = static_cast<std::size_t>(mi) *
                                static_cast<std::size_t>(max_splits) *
                                static_cast<std::size_t>(top_blocks);
    const int total_cands = eff_splits * top_blocks;
    int32_t* const out_row =
        selected_blocks + static_cast<std::size_t>(global_row) * static_cast<std::size_t>(top_blocks);
    const CandSource src{cand_keys + row_off, cand_idxs + row_off};
    select_topk_cta<CandSource, false>(src, total_cands, top_blocks, s_buf, s_hist1, s_sel,
                                       s_warp_cnt, s_meta, s_out, nullptr, out_row, tid, warp,
                                       lane);
}

}  // namespace

void qsa_index_append(const QsaIndexAppend& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_append: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append: invalid rope_theta");
    SEPPIA_CHECK(args.k_raw != nullptr && args.k_raw_tail != nullptr && args.k_pool_fp8 != nullptr,
                 "qsa_index_append: null pointer");
    SEPPIA_CHECK(args.k_raw_tail_snap != args.k_raw_tail,
                 "qsa_index_append: k_raw_tail_snap aliases k_raw_tail");

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        args.pos_dev != nullptr
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (max_new_blocks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_kernel<<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.norm_eps,
            args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.tokens, args.pos0,
            args.pos_dev, args.k_raw_tail, args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }

    qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                          args.compress_ratio, args.tokens, args.pos0, args.pos_dev,
                                          args.k_raw_tail, args.k_raw_tail_snap);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_select_topk_scratch_bytes(int max_m, int top_blocks) noexcept {
    if (max_m <= 0 || top_blocks <= 0 || top_blocks > k_qsa_max_top_blocks) return 0;
    const int max_splits = topk_max_splits_for_m(max_m);
    if (max_splits <= 1) return 0;
    return std::size_t{2} * topk_half_bytes(max_m, max_splits, top_blocks);
}

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept {
    if (max_m <= 0 || max_blocks <= 0) return 0;
    const std::size_t scores_bytes =
        static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    if (max_blocks < k_topk_multi_min_blocks || max_m > k_topk_multi_max_m) return scores_bytes;
    const int cap_m = (max_m <= 4) ? max_m : k_topk_multi_max_m;
    const std::size_t topk_cap = qsa_select_topk_scratch_bytes(cap_m, k_qsa_max_top_blocks);
    return math::align_up(scores_bytes, std::size_t{256}) + topk_cap;
}

void qsa_select_topk(const QsaSelectTopk& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_select_topk: invalid m");
    SEPPIA_CHECK(args.compress_ratio >= 1, "qsa_select_topk: invalid compress_ratio");
    SEPPIA_CHECK(args.top_blocks >= 1 && args.top_blocks <= k_qsa_max_top_blocks,
                 "qsa_select_topk: top_blocks exceeds limit");
    SEPPIA_CHECK(args.selected_blocks != nullptr, "qsa_select_topk: null selected_blocks");
    SEPPIA_CHECK(args.max_blocks >= 0, "qsa_select_topk: negative max_blocks");
    SEPPIA_CHECK(args.max_blocks == 0 || args.scores != nullptr, "qsa_select_topk: null scores");

    auto s = static_cast<cudaStream_t>(stream);
    const int max_splits = topk_max_splits_for_m(args.m);
    const std::size_t need_scratch = qsa_select_topk_scratch_bytes(args.m, args.top_blocks);
    if (max_splits > 1 && args.max_blocks > args.top_blocks * 2 && args.topk_scratch != nullptr) {
        const bool aligned_ws = (reinterpret_cast<std::uintptr_t>(args.topk_scratch) & 15u) == 0u;
        if (aligned_ws && args.topk_scratch_bytes >= need_scratch) {
            const TopkScratchViews sv =
                topk_scratch_views(args.topk_scratch, args.m, max_splits, args.top_blocks);
            const dim3 grid1(static_cast<unsigned>(max_splits), static_cast<unsigned>(args.m));
            qsa_select_topk_stage1_kernel<<<grid1, k_topk_nt, 0, s>>>(
                args.scores, args.compress_ratio, args.top_blocks, args.pos0, args.pos_dev,
                args.max_blocks, args.committed_only, max_splits, sv.keys, sv.idxs,
                args.selected_blocks, args.selected_counts);
            CUDA_CHECK(cudaGetLastError());

            qsa_select_topk_stage2_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
                sv.keys, sv.idxs, args.compress_ratio, args.top_blocks, args.pos0, args.pos_dev,
                args.max_blocks, args.committed_only, max_splits, args.selected_blocks,
                args.selected_counts);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        perf::state().note("qsa_topk_multi_fallback",
                           "insufficient or misaligned topk scratch; using single-CTA topk");
    }

    qsa_select_topk_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
        args.scores, args.compress_ratio, args.top_blocks, args.pos0, args.pos_dev, args.max_blocks,
        args.committed_only, args.selected_blocks, args.selected_counts);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_index_select(const QsaIndexSelect& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_index_select: invalid m");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_select: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select: top_blocks exceeds limit");
    SEPPIA_CHECK(args.q_idx != nullptr && args.k_pool_fp8 != nullptr &&
                     args.selected_blocks != nullptr,
                 "qsa_index_select: null pointer");
    SEPPIA_CHECK(args.max_blocks_hint >= 0, "qsa_index_select: negative max_blocks_hint");

    const int max_blocks =
        args.max_blocks > 0
            ? args.max_blocks
            : qsa_committed_blocks(args.pos0, args.m - 1, args.compress_ratio, args.committed_only);
    auto s = static_cast<cudaStream_t>(stream);
    const int hinted_blocks =
        (args.max_blocks_hint > 0 && args.max_blocks_hint < max_blocks) ? args.max_blocks_hint
                                                                        : max_blocks;
    const int grid_blocks =
        args.pos_dev != nullptr
            ? hinted_blocks
            : std::min<int>(max_blocks, qsa_committed_blocks(args.pos0, args.m - 1,
                                                             args.compress_ratio,
                                                             args.committed_only));
    SEPPIA_CHECK(args.pos_dev != nullptr || args.max_blocks_hint == 0 ||
                     args.max_blocks_hint >= grid_blocks,
                 "qsa_index_select: max_blocks_hint < visible blocks");

    const std::size_t u16_bytes =
        static_cast<std::size_t>(args.m) * qsa_prefill_u16_row_bytes(max_blocks);
    const bool aligned_u16_ws = (reinterpret_cast<std::uintptr_t>(args.scratch) & 15u) == 0u;
    if (!args.committed_only && args.m >= k_qsa_u16_min_m &&
        args.q_heads <= k_qsa_u16_max_q_heads && top_blocks <= k_qsa_u16_max_top_blocks &&
        max_blocks > 0 && args.scratch != nullptr && aligned_u16_ws &&
        args.scratch_bytes >= u16_bytes) {
        qsa_u16::launch_qsa_prefill_u16_impl(args, max_blocks, grid_blocks, top_blocks, s);
        return;
    }

    const std::size_t scores_bytes =
        static_cast<std::size_t>(args.m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    SEPPIA_CHECK(max_blocks == 0 || (args.scratch != nullptr && args.scratch_bytes >= scores_bytes),
                 "qsa_index_select: insufficient scratch");
    auto* const scores = static_cast<float*>(args.scratch);

    if (grid_blocks > 0) {
        if (args.m >= 2) {
            const dim3 grid(
                static_cast<unsigned>((grid_blocks + k_score_tc_bn - 1) / k_score_tc_bn),
                static_cast<unsigned>((args.m + k_score_tc_bm - 1) / k_score_tc_bm));
            qsa_score_blocks_tc_kernel<<<grid, k_score_tc_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, args.committed_only,
                scores);
        } else {
            const dim3 grid(
                static_cast<unsigned>((grid_blocks + k_score_blocks_per_cta - 1) /
                                      k_score_blocks_per_cta),
                static_cast<unsigned>(args.m));
            qsa_score_blocks_kernel<<<grid, k_score_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, args.committed_only,
                scores);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void* topk_ws = args.topk_scratch;
    std::size_t topk_ws_bytes = args.topk_scratch_bytes;
    if (topk_ws == nullptr && grid_blocks >= k_topk_multi_min_blocks) {
        const std::size_t need_topk = qsa_select_topk_scratch_bytes(args.m, top_blocks);
        const std::size_t aligned_scores = math::align_up(scores_bytes, std::size_t{256});
        if (need_topk > 0 && args.scratch != nullptr &&
            args.scratch_bytes >= aligned_scores + need_topk) {
            topk_ws = static_cast<char*>(args.scratch) + aligned_scores;
            topk_ws_bytes = args.scratch_bytes - aligned_scores;
        }
    }

    QsaSelectTopk topk{};
    topk.scores = scores;
    topk.m = args.m;
    topk.compress_ratio = args.compress_ratio;
    topk.top_blocks = top_blocks;
    topk.pos0 = args.pos0;
    topk.pos_dev = args.pos_dev;
    topk.max_blocks = max_blocks;
    topk.selected_blocks = args.selected_blocks;
    topk.selected_counts = args.selected_counts;
    topk.topk_scratch = topk_ws;
    topk.topk_scratch_bytes = topk_ws_bytes;
    topk.committed_only = args.committed_only;
    qsa_select_topk(topk, stream);
}

void qsa_qkv_prep_batched(const QsaQkvPrepBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "qsa_qkv_prep_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.shape.q_heads >= 1 && args.shape.kv_heads >= 1 &&
                     (args.shape.head_dim == 256 || args.shape.head_dim == 128),
                 "qsa_qkv_prep_batched: invalid shape");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.shape.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_qkv_prep_batched: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_qkv_prep_batched: invalid rope_theta");
    SEPPIA_CHECK(args.q_in != nullptr && args.q_out != nullptr && args.k_out != nullptr &&
                     args.lanes_dev != nullptr,
                 "qsa_qkv_prep_batched: null pointer");

    const int hd = args.shape.head_dim;
    const int q_hs = args.q_in_head_stride > 0 ? args.q_in_head_stride : hd;
    const int k_hs = args.k_in_head_stride > 0 ? args.k_in_head_stride : hd;
    const int v_hs = args.v_in_head_stride > 0 ? args.v_in_head_stride : hd;

    const bool fused_qkv = (args.k_in == nullptr);
    const int default_q_rs =
        fused_qkv ? (args.shape.q_heads * q_hs +
                     args.shape.kv_heads * (k_hs + (args.v_out != nullptr ? v_hs : hd)))
                  : (args.shape.q_heads * q_hs);
    const int q_rs = args.q_in_row_stride > 0 ? args.q_in_row_stride : default_q_rs;

    const auto* const q_in_u16 = static_cast<const uint16_t*>(args.q_in);
    const uint16_t* const k_in_u16 =
        args.k_in != nullptr
            ? static_cast<const uint16_t*>(args.k_in)
            : (q_in_u16 + static_cast<std::size_t>(args.shape.q_heads) * q_hs);
    const int k_rs =
        args.k_in_row_stride > 0
            ? args.k_in_row_stride
            : (fused_qkv ? q_rs : (args.shape.kv_heads * k_hs));

    const uint16_t* v_in_u16 = nullptr;
    int v_rs = 0;
    if (args.v_out != nullptr) {
        v_in_u16 =
            args.v_in != nullptr
                ? static_cast<const uint16_t*>(args.v_in)
                : (k_in_u16 + static_cast<std::size_t>(args.shape.kv_heads) * k_hs);
        v_rs = args.v_in_row_stride > 0
                   ? args.v_in_row_stride
                   : ((args.v_in == nullptr) ? k_rs : (args.shape.kv_heads * v_hs));
    }

    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int total_heads =
        args.shape.q_heads + args.shape.kv_heads + (args.v_out != nullptr ? args.shape.kv_heads : 0);
    const dim3 grid(static_cast<unsigned>(math::ceil_div(args.m_stride * total_heads, k_prep_nw)),
                    static_cast<unsigned>(args.b_bucket));
    auto s = static_cast<cudaStream_t>(stream);
    qsa_qkv_prep_batched_kernel<<<grid, k_prep_nt, 0, s>>>(
        q_in_u16, k_in_u16, v_in_u16, q_rs, k_rs, v_rs, q_hs, k_hs, v_hs, args.q_norm_weight,
        args.k_norm_weight, args.norm_eps, args.rotary_dim, neg_2_log_theta_over_d,
        args.shape.q_heads, args.shape.kv_heads, hd, args.m_stride, args.lanes_dev,
        static_cast<uint16_t*>(args.q_out), static_cast<uint16_t*>(args.k_out),
        static_cast<uint16_t*>(args.v_out));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_idx_prep_batched(const QsaIdxPrepBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "qsa_idx_prep_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads &&
                     args.head_dim == k_qsa_head_dim,
                 "qsa_idx_prep_batched: invalid q_heads or head_dim");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_idx_prep_batched: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_idx_prep_batched: invalid rope_theta");
    SEPPIA_CHECK(args.q_in != nullptr && args.q_out != nullptr && args.lanes_dev != nullptr,
                 "qsa_idx_prep_batched: null pointer");

    const int q_hs = args.q_in_head_stride > 0 ? args.q_in_head_stride : k_qsa_head_dim;
    const bool fused_qk = (args.k_out != nullptr && args.k_in == nullptr);
    const int default_q_rs =
        fused_qk ? (args.q_heads * q_hs + k_qsa_head_dim) : (args.q_heads * q_hs);
    const int q_rs = args.q_in_row_stride > 0 ? args.q_in_row_stride : default_q_rs;

    const auto* const q_in_u16 = static_cast<const uint16_t*>(args.q_in);
    const uint16_t* k_in_u16 = nullptr;
    int k_rs = 0;
    if (args.k_out != nullptr) {
        k_in_u16 = args.k_in != nullptr
                       ? static_cast<const uint16_t*>(args.k_in)
                       : (q_in_u16 + static_cast<std::size_t>(args.q_heads) * q_hs);
        k_rs = args.k_in_row_stride > 0 ? args.k_in_row_stride
                                        : (fused_qk ? q_rs : k_qsa_head_dim);
    }

    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int total_heads = args.q_heads + (args.k_out != nullptr ? 1 : 0);
    const dim3 grid(static_cast<unsigned>(math::ceil_div(args.m_stride * total_heads, k_prep_nw)),
                    static_cast<unsigned>(args.b_bucket));
    auto s = static_cast<cudaStream_t>(stream);
    qsa_idx_prep_batched_kernel<<<grid, k_prep_nt, 0, s>>>(
        q_in_u16, k_in_u16, q_rs, k_rs, q_hs, args.q_norm_weight, args.norm_eps, args.q_heads,
        args.rotary_dim, neg_2_log_theta_over_d, args.m_stride, args.lanes_dev,
        static_cast<uint16_t*>(args.q_out), static_cast<uint16_t*>(args.k_out));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_index_append_only_batched(const QsaIndexAppendBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "qsa_index_append_only_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim,
                 "qsa_index_append_only_batched: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append_only_batched: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append_only_batched: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append_only_batched: invalid rope_theta");
    SEPPIA_CHECK(args.k_raw != nullptr && args.lanes_dev != nullptr && args.slots_dev != nullptr,
                 "qsa_index_append_only_batched: null pointer");

    const int k_rs = args.k_raw_row_stride > 0 ? args.k_raw_row_stride : k_qsa_head_dim;
    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int max_new_blocks =
        (args.m_stride + args.compress_ratio - 1) / args.compress_ratio + 1;
    const dim3 grid_append(static_cast<unsigned>(math::ceil_div(max_new_blocks, k_append_nw)),
                           static_cast<unsigned>(args.b_bucket));
    qsa_append_blocks_batched_kernel<<<grid_append, k_append_nt, 0, s>>>(
        static_cast<const uint16_t*>(args.k_raw), k_rs, args.k_norm_weight, args.norm_eps,
        args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.m_stride, args.lanes_dev,
        args.slots_dev);
    CUDA_CHECK(cudaGetLastError());

    qsa_save_tail_batched_kernel<<<static_cast<unsigned>(args.b_bucket), 32, 0, s>>>(
        static_cast<const uint16_t*>(args.k_raw), k_rs, args.compress_ratio, args.m_stride,
        args.record_tail_snap, args.lanes_dev, args.slots_dev);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_batch_index_select_scratch_bytes(int max_batch, int max_m, int max_blocks) noexcept {
    if (max_batch <= 0) return 0;
    return static_cast<std::size_t>(max_batch) * qsa_index_select_scratch_bytes(max_m, max_blocks);
}

void qsa_index_select_batched(const QsaIndexSelectBatched& args, Stream stream) {
    if (args.b_bucket <= 0 || args.m_stride <= 0) return;
    SEPPIA_CHECK(args.b_bucket <= k_max_batch_lanes && args.m_stride <= k_gqa_max_m,
                 "qsa_index_select_batched: invalid batch or m_stride");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select_batched: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim,
                 "qsa_index_select_batched: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select_batched: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select_batched: top_blocks exceeds limit");
    SEPPIA_CHECK(args.lanes_dev != nullptr && args.slots_dev != nullptr,
                 "qsa_index_select_batched: null lanes_dev or slots_dev");
    SEPPIA_CHECK(args.max_qsa_blocks >= 0, "qsa_index_select_batched: negative max_qsa_blocks");

    if (args.k_raw != nullptr) {
        QsaIndexAppendBatched app{};
        app.k_raw = args.k_raw;
        app.k_raw_row_stride = args.k_raw_row_stride;
        app.k_norm_weight = args.k_norm_weight;
        app.norm_eps = args.norm_eps;
        app.rotary_dim = args.rotary_dim;
        app.rope_theta = args.rope_theta;
        app.head_dim = args.head_dim;
        app.compress_ratio = args.compress_ratio;
        app.b_bucket = args.b_bucket;
        app.m_stride = args.m_stride;
        app.lanes_dev = args.lanes_dev;
        app.slots_dev = args.slots_dev;
        app.record_tail_snap = args.record_tail_snap;
        qsa_index_append_only_batched(app, stream);
    }

    if (args.selected_blocks == nullptr) return;

    auto s = static_cast<cudaStream_t>(stream);
    const int max_blocks = args.max_qsa_blocks;
    const std::size_t lane_scratch_bytes =
        qsa_index_select_scratch_bytes(args.m_stride, max_blocks);

    if (max_blocks > top_blocks) {
        const std::size_t scores_bytes = static_cast<std::size_t>(args.m_stride) *
                                         static_cast<std::size_t>(max_blocks) * sizeof(float);
        const std::size_t min_need =
            static_cast<std::size_t>(args.b_bucket - 1) * lane_scratch_bytes + scores_bytes;
        SEPPIA_CHECK(args.q_idx != nullptr && args.scratch != nullptr &&
                         args.scratch_bytes >= min_need,
                     "qsa_index_select_batched: null q_idx or insufficient scratch");

        const int q_rs =
            args.q_idx_row_stride > 0 ? args.q_idx_row_stride : (args.q_heads * k_qsa_head_dim);
        if (args.m_stride >= 2) {
            const dim3 grid(
                static_cast<unsigned>(math::ceil_div(max_blocks, k_score_tc_bn)),
                static_cast<unsigned>(math::ceil_div(args.m_stride, k_score_tc_bm)),
                static_cast<unsigned>(args.b_bucket));
            qsa_score_blocks_tc_batched_kernel<<<grid, k_score_tc_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), q_rs, args.m_stride, args.q_heads,
                args.compress_ratio, max_blocks, args.committed_only, args.lanes_dev,
                args.slots_dev, args.scratch, lane_scratch_bytes);
        } else {
            const dim3 grid(
                static_cast<unsigned>(math::ceil_div(max_blocks, k_score_blocks_per_cta)),
                static_cast<unsigned>(args.m_stride), static_cast<unsigned>(args.b_bucket));
            qsa_score_blocks_batched_kernel<<<grid, k_score_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), q_rs, args.q_heads, args.compress_ratio,
                args.m_stride, max_blocks, args.committed_only, args.lanes_dev, args.slots_dev,
                args.scratch, lane_scratch_bytes);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int max_splits = topk_max_splits_for_m(args.m_stride);
    const std::size_t scores_bytes = static_cast<std::size_t>(args.m_stride) *
                                     static_cast<std::size_t>(max_blocks) * sizeof(float);
    const std::size_t aligned_scores = math::align_up(scores_bytes, std::size_t{256});
    const std::size_t need_topk = qsa_select_topk_scratch_bytes(args.m_stride, top_blocks);
    const std::size_t need_full_batch =
        static_cast<std::size_t>(args.b_bucket) * lane_scratch_bytes;

    if (max_splits > 1 && max_blocks >= k_topk_multi_min_blocks && max_blocks > top_blocks * 2 &&
        args.scratch != nullptr) {
        const bool aligned_ws = (reinterpret_cast<std::uintptr_t>(args.scratch) & 15u) == 0u;
        if (aligned_ws && lane_scratch_bytes >= aligned_scores + need_topk &&
            args.scratch_bytes >= need_full_batch) {
            const std::size_t topk_half = topk_half_bytes(args.m_stride, max_splits, top_blocks);
            const dim3 grid1(static_cast<unsigned>(max_splits),
                             static_cast<unsigned>(args.m_stride),
                             static_cast<unsigned>(args.b_bucket));
            qsa_select_topk_stage1_batched_kernel<<<grid1, k_topk_nt, 0, s>>>(
                args.scratch, lane_scratch_bytes, aligned_scores, topk_half, args.m_stride,
                args.compress_ratio, top_blocks, max_blocks, args.committed_only, max_splits,
                args.lanes_dev, args.selected_blocks, args.selected_counts);
            CUDA_CHECK(cudaGetLastError());

            const dim3 grid2(static_cast<unsigned>(args.m_stride),
                             static_cast<unsigned>(args.b_bucket));
            qsa_select_topk_stage2_batched_kernel<<<grid2, k_topk_nt, 0, s>>>(
                args.scratch, lane_scratch_bytes, aligned_scores, topk_half, args.m_stride,
                args.compress_ratio, top_blocks, max_blocks, args.committed_only, max_splits,
                args.lanes_dev, args.selected_blocks, args.selected_counts);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        perf::state().note("qsa_topk_multi_fallback",
                           "insufficient or misaligned batched topk scratch; using single-CTA topk");
    }

    const dim3 grid_single(static_cast<unsigned>(args.m_stride),
                           static_cast<unsigned>(args.b_bucket));
    qsa_select_topk_batched_kernel<<<grid_single, k_topk_nt, 0, s>>>(
        args.scratch, lane_scratch_bytes, args.m_stride, args.compress_ratio, top_blocks,
        max_blocks, args.committed_only, args.lanes_dev, args.selected_blocks,
        args.selected_counts);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn
