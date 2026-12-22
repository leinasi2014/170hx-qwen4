#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/head/head_device.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

constexpr int k_res_threads = 256;
constexpr int k_res_per = 4;
constexpr int k_res_span = k_res_threads * k_res_per;
static_assert(k_res_span == k_residual_span);

__host__ __device__ __forceinline__ int residual_blocks(int vocab) {
    return (vocab + k_res_span - 1) / k_res_span;
}

__global__ void __launch_bounds__(k_block)
argmax_single_cta_kernel(const float* __restrict__ logits, int vocab, int64_t stride,
                         int32_t* __restrict__ out) {
    __shared__ Reduce red;
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * stride;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    const int v4 = vocab >> 2;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int q = threadIdx.x; q < v4; q += k_block) {
        const float4 f = row4[q];
        const int base = q << 2;
        update_best(f.x, base + 0, bv, bi);
        update_best(f.y, base + 1, bv, bi);
        update_best(f.z, base + 2, bv, bi);
        update_best(f.w, base + 3, bv, bi);
    }
    const int tail_v = (v4 << 2) + threadIdx.x;
    if (tail_v < vocab) update_best(row[tail_v], tail_v, bv, bi);
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

__device__ __forceinline__ void finalize_part_argmax(int r, int b, int parts, float bv, int bi,
                                                     FastReduce& red,
                                                     SelectPartials* __restrict__ part,
                                                     uint32_t* __restrict__ done,
                                                     int32_t* __restrict__ out) {
    fast_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        part->v[r][b] = bv;
        part->i[r][b] = bi;
    }
    if (!finish_nparts<FinishWriters::thread0>(&done[r], parts, red)) return;
    bv = -CUDART_INF_F;
    bi = INT_MAX;
    if (threadIdx.x < parts) {
        bv = const_cast<volatile float&>(part->v[r][threadIdx.x]);
        bi = const_cast<volatile int32_t&>(part->i[r][threadIdx.x]);
    }
    fast_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        out[r] = bi == INT_MAX ? 0 : bi;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
argmax_fast_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                   SelectPartials* __restrict__ part, uint32_t* __restrict__ done,
                   int32_t* __restrict__ out) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for_each_part(row, vocab, parts, b, [&](float x, int idx) { update_best(x, idx, bv, bi); });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

enum class SelectScore { gumbel_logit, gumbel_prob };

template <SelectScore k_score>
__global__ void __launch_bounds__(k_fast)
select_gumbel_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, unsigned long long seed,
                     unsigned long long counter, SelectPartials* __restrict__ part,
                     uint32_t* __restrict__ done, int32_t* __restrict__ out,
                     const uint32_t* __restrict__ thr) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const bool has_thr = (thr != nullptr);
    const uint32_t thr_r = has_thr ? thr[r] : 0u;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;

    for_each_part(row, vocab, parts, b, [&](float x, int v) {
        float s = 0.0f;
        if constexpr (k_score == SelectScore::gumbel_logit) {
            const float zt = transform_logit(x, softcap, inv_softcap, inv_t);
            const float z = isnan(zt) ? -CUDART_INF_F : (zt + 0.0f);
            if (has_thr && float_order_key(z) < thr_r) return;
            s = __fadd_rn(z, gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
        } else {
            if (!(x > 0.0f)) return;
            s = __fadd_rn(logf(x),
                          gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
        }
        update_best(s, v, bv, bi);
    });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter,
                               float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = static_cast<float>(random_bits(seed, counter, 0xFFFFFFFFu, static_cast<uint32_t>(i))) *
                 (1.0f / 16777216.0f);
    }
}

__global__ void greedy_accept_kernel(const int32_t* __restrict__ target,
                                     const int32_t* __restrict__ drafts,
                                     const int32_t* __restrict__ count_dev, int n_cap,
                                     AcceptResult* __restrict__ out) {
    const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
    int acc = 0;
    while (acc < n && drafts[acc] == target[acc]) ++acc;
    out->accepted = acc;
    out->next = target[acc];
}

__device__ __forceinline__ float res_block_sum(float v, float* smem) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_res_threads / 32; ++w) s += smem[w];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float safe_q_prob(float logit, float temperature, float qm, float qs) {
    if (!(qs > 0.0f) || !isfinite(qs)) return 0.0f;
    const float s = __fdiv_rn(logit, temperature);
    if (isnan(s)) return 0.0f;
    if (isfinite(qm)) return __fdiv_rn(expf(__fsub_rn(s, qm)), qs);
    return (qm > 0.0f && s == qm) ? __fdiv_rn(1.0f, qs) : 0.0f;
}

__device__ __forceinline__ float q_of(const float* draft_logits, int64_t draft_stride, int r, int x,
                                      float temperature, const float* qstats) {
    return safe_q_prob(draft_logits[static_cast<std::size_t>(r) * draft_stride + x], temperature,
                       qstats[2 * r], qstats[2 * r + 1]);
}

template <bool Dist>
__global__ void __launch_bounds__(k_res_threads)
residual_kernel(const float* __restrict__ p, const float* __restrict__ draft_logits, int vocab,
                int64_t draft_stride, const int32_t* __restrict__ drafts,
                const int32_t* __restrict__ count_dev, int n_cap, float temperature,
                const float* __restrict__ qstats, const float* __restrict__ u,
                float* __restrict__ ws_sum, float* __restrict__ resid,
                AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_aux;
    __shared__ float scratch[k_res_threads / 32];
    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        bool bad_draft = false;
        for (; acc < n; ++acc) {
            const int d = drafts[acc];
            if (d < 0 || d >= vocab) {
                bad_draft = true;
                break;
            }
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            const float lhs = Dist ? __fmul_rn(u[acc], q_of(draft_logits, draft_stride, acc, d,
                                                            temperature, qstats))
                                   : u[acc];
            if (!(lhs < pd)) break;
        }
        sh_acc = acc;
        sh_aux = Dist ? (bad_draft ? acc : n) : ((acc < n && !bad_draft) ? drafts[acc] : -1);
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    const float* da = (Dist && a < sh_aux)
                          ? (draft_logits + static_cast<std::size_t>(a) * draft_stride)
                          : nullptr;
    const float qm = (Dist && a < sh_aux) ? qstats[2 * a] : 0.0f;
    const float qs = (Dist && a < sh_aux) ? qstats[2 * a + 1] : 1.0f;
    float s = 0.0f;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        const float px = pa[x];
        float w = px;
        if constexpr (Dist) {
            if (a < sh_aux) {
                w = fmaxf(__fsub_rn(px, safe_q_prob(da[x], temperature, qm, qs)), 0.0f);
            }
        } else if (x == sh_aux) {
            w = 0.0f;
        }
        resid[x] = w;
        s += w;
    }
    s = res_block_sum(s, scratch);
    if (threadIdx.x == 0) ws_sum[blockIdx.x] = s;
}

__global__ void __launch_bounds__(k_res_threads)
residual_fallback_kernel(const float* __restrict__ p, int vocab, const float* __restrict__ ws_sum,
                         float* __restrict__ resid, const AcceptResult* __restrict__ out) {
    __shared__ float scratch[k_res_threads / 32];
    float s = 0.0f;
    const int nblocks = residual_blocks(vocab);
    for (int b = threadIdx.x; b < nblocks; b += k_res_threads) s += ws_sum[b];
    if (res_block_sum(s, scratch) > 0.0f) return;
    const float* pa = p + static_cast<std::size_t>(out->accepted) * vocab;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x < vocab) resid[x] = pa[x];
    }
}

constexpr uint32_t k_pen_prompt_bit = 0x80000000u;
constexpr uint32_t k_pen_count_mask = 0x7fffffffu;

__global__ void __launch_bounds__(256)
mark_prompt_tokens_kernel(uint32_t* __restrict__ state, int vocab,
                          const int32_t* __restrict__ tokens, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t tok = tokens[i];
    if (tok >= 0 && tok < vocab) atomicOr(&state[tok], k_pen_prompt_bit);
}

__global__ void __launch_bounds__(256)
add_generated_tokens_kernel(uint32_t* __restrict__ state, int vocab,
                            const int32_t* __restrict__ tokens, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t tok = tokens[i];
    if (tok < 0 || tok >= vocab) return;
    uint32_t prev = state[tok];
    for (;;) {
        const uint32_t c = prev & k_pen_count_mask;
        if (c == k_pen_count_mask) break;
        const uint32_t next = (prev & k_pen_prompt_bit) | (c + 1u);
        const uint32_t old = atomicCAS(&state[tok], prev, next);
        if (old == prev) break;
        prev = old;
    }
}

__global__ void __launch_bounds__(256)
apply_penalties_kernel(float* __restrict__ logits, int rows, int vocab, int64_t stride,
                       const uint32_t* __restrict__ state,
                       const int32_t* __restrict__ draft_tokens, PenaltyParams p) {
    __shared__ int32_t s_draft[k_fast_max_rows];
    if (threadIdx.x < k_fast_max_rows) {
        s_draft[threadIdx.x] =
            (draft_tokens != nullptr && static_cast<int>(threadIdx.x) < rows - 1)
                ? draft_tokens[threadIdx.x]
                : -1;
    }
    __syncthreads();

    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab) return;

    const uint32_t st = state[v];
    const bool in_prompt = (st & k_pen_prompt_bit) != 0u;
    uint32_t gen_cnt = st & k_pen_count_mask;

    bool in_draft = false;
    if (draft_tokens != nullptr) {
        for (int r = 1; r < rows; ++r) {
            if (s_draft[r - 1] == v) in_draft = true;
        }
    }
    if (!in_prompt && gen_cnt == 0u && !in_draft) return;

    const bool has_rep = p.repetition != 1.0f;
    const float inv_rep = has_rep ? (1.0f / p.repetition) : 1.0f;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && draft_tokens != nullptr && s_draft[r - 1] == v && gen_cnt < k_pen_count_mask) {
            ++gen_cnt;
        }
        if (!in_prompt && gen_cnt == 0u) continue;
        float* ptr = logits + static_cast<std::size_t>(r) * stride + v;
        float x = *ptr;
        if (has_rep) x = (x > 0.0f) ? (x * inv_rep) : (x * p.repetition);
        if (gen_cnt > 0u) {
            x -= p.presence + p.frequency * static_cast<float>(gen_cnt);
        }
        *ptr = x;
    }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double uniform_f64(unsigned long long seed, unsigned long long counter,
                                              uint32_t row, uint32_t index) {
    const unsigned long long r = random64(seed, counter, row, index) >> 11;
    return static_cast<double>(r) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ int32_t sample_cdf_topk(const int32_t* s_ids, const double* s_p,
                                                   int top_k, double u) {
    double acc = 0.0;
    int32_t fallback = s_ids[0];
    for (int j = 0; j < top_k; ++j) {
        const double w = s_p[j];
        if (w > 0.0) {
            fallback = s_ids[j];
            acc += w;
            if (u < acc) return s_ids[j];
        }
    }
    return fallback;
}

__device__ __forceinline__ void verify_tree_greedy_slot(const int32_t* __restrict__ target_argmax,
                                                        const int32_t* __restrict__ tree_tokens,
                                                        const int32_t* __restrict__ tree_parents,
                                                        int n, TreeVerifyResult* __restrict__ out) {
    int cur = 0;
    int acc = 0;
    out->accepted_path_nodes[0] = 0;
    for (;;) {
        const int32_t pred = target_argmax[cur];
        int match = -1;
        for (int c = cur + 1; c < n; ++c) {
            if (tree_parents[c] == cur && tree_tokens[c] == pred) {
                match = c;
                break;
            }
        }
        if (match < 0 || acc + 1 >= k_max_tree_verify_nodes) {
            out->accepted_count = acc;
            out->path_len = acc + 1;
            out->bonus_token = pred;
            out->reserved = 0;
            out->accepted_tokens[acc] = pred;
            return;
        }
        out->accepted_tokens[acc] = pred;
        ++acc;
        out->accepted_path_nodes[acc] = match;
        cur = match;
    }
}

__global__ void verify_tree_greedy_argmax_kernel(const int32_t* __restrict__ target_argmax,
                                                 const int32_t* __restrict__ tree_tokens,
                                                 const int32_t* __restrict__ tree_parents,
                                                 int n_cap, const int32_t* __restrict__ n_dev,
                                                 TreeVerifyResult* __restrict__ out) {
    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;
    verify_tree_greedy_slot(target_argmax, tree_tokens, tree_parents, n, out);
}

__global__ void __launch_bounds__(k_block)
verify_tree_greedy_logits_kernel(const float* __restrict__ target_logits, int vocab, int64_t stride,
                                 const int32_t* __restrict__ tree_tokens,
                                 const int32_t* __restrict__ tree_parents, int n_cap,
                                 const int32_t* __restrict__ n_dev,
                                 TreeVerifyResult* __restrict__ out) {
    __shared__ Reduce red;
    __shared__ int s_cur;
    __shared__ int s_done;
    const int tid = static_cast<int>(threadIdx.x);
    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;

    if (tid == 0) {
        s_cur = 0;
        s_done = 0;
        out->accepted_path_nodes[0] = 0;
    }
    __syncthreads();

    int acc = 0;
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(target_logits) & 15u) == 0u) && ((stride & 3) == 0);
    while (!s_done) {
        const int cur = s_cur;
        const float* row = target_logits + static_cast<int64_t>(cur) * stride;
        float bv = -CUDART_INF_F;
        int bi = INT_MAX;
        if (aligned16) {
            const auto* row4 = reinterpret_cast<const float4*>(row);
            const int v4 = vocab >> 2;
            for (int q = tid; q < v4; q += k_block) {
                const float4 f = row4[q];
                const int base = q << 2;
                update_best(f.x, base + 0, bv, bi);
                update_best(f.y, base + 1, bv, bi);
                update_best(f.z, base + 2, bv, bi);
                update_best(f.w, base + 3, bv, bi);
            }
            const int tail_v = (v4 << 2) + tid;
            if (tail_v < vocab) update_best(row[tail_v], tail_v, bv, bi);
        } else {
            for (int v = tid; v < vocab; v += k_block) update_best(row[v], v, bv, bi);
        }
        const int best = block_argmax(bv, bi, red);
        if (tid == 0) {
            const int32_t pred = best == INT_MAX ? 0 : best;
            int match = -1;
            for (int c = cur + 1; c < n; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == pred) {
                    match = c;
                    break;
                }
            }
            if (match < 0 || acc + 1 >= k_max_tree_verify_nodes) {
                out->accepted_count = acc;
                out->path_len = acc + 1;
                out->bonus_token = pred;
                out->reserved = 0;
                out->accepted_tokens[acc] = pred;
                s_done = 1;
            } else {
                out->accepted_tokens[acc] = pred;
                out->accepted_path_nodes[acc + 1] = match;
                s_cur = match;
            }
        }
        __syncthreads();
        ++acc;
    }
}

__global__ void __launch_bounds__(32)
verify_tree_greedy_batched_kernel(const int32_t* __restrict__ target_argmax,
                                  const int32_t* __restrict__ tree_tokens,
                                  const int32_t* __restrict__ tree_parents,
                                  const int32_t* __restrict__ num_nodes_dev,
                                  const int32_t* __restrict__ active_dev, int b_bucket,
                                  int m_stride, TreeVerifyResult* __restrict__ out) {
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (b >= b_bucket) return;
    TreeVerifyResult* const dst = out + b;
    if (active_dev != nullptr && !active_dev[b]) {
        dst->accepted_count = 0;
        dst->path_len = 0;
        dst->bonus_token = 0;
        dst->reserved = 0;
        return;
    }
    int n = num_nodes_dev != nullptr ? num_nodes_dev[b] : m_stride;
    if (n < 1) n = 1;
    if (n > m_stride) n = m_stride;
    const std::size_t off = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    verify_tree_greedy_slot(target_argmax + off, tree_tokens + off, tree_parents + off, n, dst);
}

__device__ __forceinline__ double warp_reduce_max_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ bool topk_pair_better(float v0, int32_t i0, float v1, int32_t i1) {
    return (v0 > v1) || (v0 == v1 && i0 < i1);
}

__device__ __forceinline__ float sanitize_raw_logit(float x) {
    return isnan(x) ? -CUDART_INF_F : (x + 0.0f);
}

__device__ __forceinline__ void warp_bitonic_sort_32(float& v, int32_t& id, int lane,
                                                     bool final_asc) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc_dir = (size == 32) ? final_asc : ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
            const bool is_hi = (lane & stride) != 0;
            const bool want_better = (is_hi == asc_dir);
            const bool take_other = want_better ? topk_pair_better(ov, oi, v, id)
                                                : topk_pair_better(v, id, ov, oi);
            if (take_other) {
                v = ov;
                id = oi;
            }
        }
    }
}

template <int k_n>
__device__ __forceinline__ void bitonic_sort_desc_fast(float* sv, int32_t* si, int tid) {
    static_assert(k_n >= 64 && (k_n & (k_n - 1)) == 0);
    const int lane = tid & 31;
    for (int base = 0; base < k_n; base += 256) {
        const int idx = base + tid;
        if (idx < k_n) {
            float v = sv[idx];
            int32_t id = si[idx];
            warp_bitonic_sort_32(v, id, lane, (idx & 32) != 0);
            sv[idx] = v;
            si[idx] = id;
        }
    }
    __syncthreads();

    constexpr int k_pairs = k_n / 2;
    for (int size = 64; size <= k_n; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (int p = tid; p < k_pairs; p += 256) {
                const int pos = 2 * p - (p & (stride - 1));
                const int partner = pos + stride;
                const bool dir_desc = ((pos & size) == 0);
                const float va = sv[pos];
                const int32_t ia = si[pos];
                const float vb = sv[partner];
                const int32_t ib = si[partner];
                const bool a_gt_b = topk_pair_better(va, ia, vb, ib);
                if (dir_desc ? (!a_gt_b) : a_gt_b) {
                    sv[pos] = vb;
                    si[pos] = ib;
                    sv[partner] = va;
                    si[partner] = ia;
                }
            }
            __syncthreads();
        }
        for (int base = 0; base < k_n; base += 256) {
            const int idx = base + tid;
            if (idx < k_n) {
                float v = sv[idx];
                int32_t id = si[idx];
                const bool asc_dir = (idx & size) != 0;
#pragma unroll
                for (int stride = 16; stride > 0; stride >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
                    const bool is_hi = (lane & stride) != 0;
                    const bool want_better = (is_hi == asc_dir);
                    const bool take_other = want_better ? topk_pair_better(ov, oi, v, id)
                                                        : topk_pair_better(v, id, ov, oi);
                    if (take_other) {
                        v = ov;
                        id = oi;
                    }
                }
                sv[idx] = v;
                si[idx] = id;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void sort_cands_up_to_512(float* sv, int32_t* si, int cnt, int tid) {
    if (cnt <= 64) {
        if (tid >= cnt && tid < 64) {
            sv[tid] = -CUDART_INF_F;
            si[tid] = INT_MAX;
        }
        __syncthreads();
        bitonic_sort_desc_fast<64>(sv, si, tid);
    } else if (cnt <= 128) {
        if (tid >= cnt && tid < 128) {
            sv[tid] = -CUDART_INF_F;
            si[tid] = INT_MAX;
        }
        __syncthreads();
        bitonic_sort_desc_fast<128>(sv, si, tid);
    } else if (cnt <= 256) {
        if (tid >= cnt && tid < 256) {
            sv[tid] = -CUDART_INF_F;
            si[tid] = INT_MAX;
        }
        __syncthreads();
        bitonic_sort_desc_fast<256>(sv, si, tid);
    } else {
        for (int i = cnt + tid; i < 512; i += 256) {
            sv[i] = -CUDART_INF_F;
            si[i] = INT_MAX;
        }
        __syncthreads();
        bitonic_sort_desc_fast<512>(sv, si, tid);
    }
}

__global__ void __launch_bounds__(256, 4)
topk_rows_stage1_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                        int k, int n_cap, const int32_t* __restrict__ n_dev,
                        int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int r = static_cast<int>(blockIdx.y);
    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;
    if (r >= n) return;

    const int part = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* const row = logits + static_cast<int64_t>(r) * stride;
    const bool aligned4 = (reinterpret_cast<std::uintptr_t>(row) & 15u) == 0u;

    __shared__ float s_top_v[k_max_tree_topk];
    __shared__ int32_t s_top_i[k_max_tree_topk];
    __shared__ float s_cand_v[512];
    __shared__ int32_t s_cand_i[512];
    __shared__ float s_wthr_v[8];
    __shared__ int32_t s_wthr_i[8];
    __shared__ uint32_t s_cnt;
    __shared__ float s_thr_v;
    __shared__ int32_t s_thr_i;

    // Pass 1: lock-free HBM->L2 stream finds per-thread max; min of 8 warps' ceil(k/8)-th is a lossless lower bound.
    float tmax_v = -CUDART_INF_F;
    int32_t tmax_i = INT_MAX;
    if (aligned4) {
        const auto* const row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = part * chunk4;
        const int q1 = min(v4, (part + 1) * chunk4);
        for (int q = q0 + tid; q < q1; q += 256) {
            const float4 f = row4[q];
            const int base = q << 2;
            const float x0 = sanitize_raw_logit(f.x);
            const float x1 = sanitize_raw_logit(f.y);
            const float x2 = sanitize_raw_logit(f.z);
            const float x3 = sanitize_raw_logit(f.w);
            if (topk_pair_better(x0, base + 0, tmax_v, tmax_i)) {
                tmax_v = x0;
                tmax_i = base + 0;
            }
            if (topk_pair_better(x1, base + 1, tmax_v, tmax_i)) {
                tmax_v = x1;
                tmax_i = base + 1;
            }
            if (topk_pair_better(x2, base + 2, tmax_v, tmax_i)) {
                tmax_v = x2;
                tmax_i = base + 2;
            }
            if (topk_pair_better(x3, base + 3, tmax_v, tmax_i)) {
                tmax_v = x3;
                tmax_i = base + 3;
            }
        }
        if (part == parts - 1) {
            const int tv = (v4 << 2) + tid;
            if (tv < vocab) {
                const float xt = sanitize_raw_logit(row[tv]);
                if (topk_pair_better(xt, tv, tmax_v, tmax_i)) {
                    tmax_v = xt;
                    tmax_i = tv;
                }
            }
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v0 = part * chunk;
        const int v1 = min(vocab, (part + 1) * chunk);
        for (int v = v0 + tid; v < v1; v += 256) {
            const float x = sanitize_raw_logit(row[v]);
            if (topk_pair_better(x, v, tmax_v, tmax_i)) {
                tmax_v = x;
                tmax_i = v;
            }
        }
    }

    warp_bitonic_sort_32(tmax_v, tmax_i, lane, false);
    const int r_rank = (k + 7) >> 3;
    if (lane == r_rank - 1) {
        s_wthr_v[wid] = tmax_v;
        s_wthr_i[wid] = tmax_i;
    }
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    float thr_v = s_wthr_v[0];
    int32_t thr_i = s_wthr_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (topk_pair_better(thr_v, thr_i, s_wthr_v[w], s_wthr_i[w])) {
            thr_v = s_wthr_v[w];
            thr_i = s_wthr_i[w];
        }
    }

    auto push_fast = [&](bool keep, float val, int32_t id) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s_cnt, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const uint32_t pos = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (pos < 512u) {
                    s_cand_v[pos] = val;
                    s_cand_i[pos] = id;
                }
            }
        }
    };

    // Pass 2 fast path: zero block barriers during L2 scan; overflows (>512 ties) use exact chunked fallback.
    if (aligned4) {
        const auto* const row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = part * chunk4;
        const int q1 = min(v4, (part + 1) * chunk4);
        for (int qb = q0; qb < q1; qb += 256) {
            const int q = qb + tid;
            const bool in_q = (q < q1);
            float x0 = -CUDART_INF_F;
            float x1 = -CUDART_INF_F;
            float x2 = -CUDART_INF_F;
            float x3 = -CUDART_INF_F;
            const int base = q << 2;
            if (in_q) {
                const float4 f = row4[q];
                x0 = sanitize_raw_logit(f.x);
                x1 = sanitize_raw_logit(f.y);
                x2 = sanitize_raw_logit(f.z);
                x3 = sanitize_raw_logit(f.w);
            }
            const bool k0 = in_q && !topk_pair_better(thr_v, thr_i, x0, base + 0);
            const bool k1 = in_q && !topk_pair_better(thr_v, thr_i, x1, base + 1);
            const bool k2 = in_q && !topk_pair_better(thr_v, thr_i, x2, base + 2);
            const bool k3 = in_q && !topk_pair_better(thr_v, thr_i, x3, base + 3);
            if (__any_sync(0xFFFFFFFFu, k0 || k1 || k2 || k3)) {
                push_fast(k0, x0, base + 0);
                push_fast(k1, x1, base + 1);
                push_fast(k2, x2, base + 2);
                push_fast(k3, x3, base + 3);
            }
        }
        if (part == parts - 1) {
            const int tv = (v4 << 2) + tid;
            const bool in_t = (tv < vocab);
            const float xt = in_t ? sanitize_raw_logit(row[tv]) : -CUDART_INF_F;
            push_fast(in_t && !topk_pair_better(thr_v, thr_i, xt, tv), xt, tv);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v0 = part * chunk;
        const int v1 = min(vocab, (part + 1) * chunk);
        for (int vb = v0; vb < v1; vb += 256) {
            const int v = vb + tid;
            const bool in_v = (v < v1);
            const float x = in_v ? sanitize_raw_logit(row[v]) : -CUDART_INF_F;
            push_fast(in_v && !topk_pair_better(thr_v, thr_i, x, v), x, v);
        }
    }
    __syncthreads();

    if (s_cnt <= 512u) {
        const int cnt = static_cast<int>(s_cnt);
        sort_cands_up_to_512(s_cand_v, s_cand_i, cnt, tid);
        if (tid < k) {
            const std::size_t dst =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(parts) + part) *
                    static_cast<std::size_t>(k) +
                tid;
            out_ids[dst] = s_cand_i[tid] == INT_MAX ? 0 : s_cand_i[tid];
            out_vals[dst] = s_cand_v[tid];
        }
        return;
    }

    if (tid < k) {
        s_top_v[tid] = -CUDART_INF_F;
        s_top_i[tid] = INT_MAX;
    }
    if (tid == 0) {
        s_cnt = 0u;
        s_thr_v = thr_v;
        s_thr_i = thr_i;
    }
    __syncthreads();

    auto flush_cands = [&]() {
        const int cnt = static_cast<int>(s_cnt);
        if (cnt == 0) return;
        for (int i = tid; i < k; i += 256) {
            s_cand_v[cnt + i] = s_top_v[i];
            s_cand_i[cnt + i] = s_top_i[i];
        }
        sort_cands_up_to_512(s_cand_v, s_cand_i, cnt + k, tid);
        if (tid < k) {
            s_top_v[tid] = s_cand_v[tid];
            s_top_i[tid] = s_cand_i[tid];
        }
        if (tid == 0) {
            s_cnt = 0u;
            if (topk_pair_better(s_cand_v[k - 1], s_cand_i[k - 1], s_thr_v, s_thr_i)) {
                s_thr_v = s_cand_v[k - 1];
                s_thr_i = s_cand_i[k - 1];
            }
        }
        __syncthreads();
    };

    auto push_elem = [&](bool valid, float val, int32_t id) {
        const bool keep = valid && !topk_pair_better(s_thr_v, s_thr_i, val, id);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int cnt_w = __popc(mask);
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s_cnt, static_cast<uint32_t>(cnt_w));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                s_cand_v[base + rank] = val;
                s_cand_i[base + rank] = id;
            }
        }
        __syncthreads();
        if (s_cnt > 192u) flush_cands();
    };

    if (aligned4) {
        const auto* const row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = part * chunk4;
        const int q1 = min(v4, (part + 1) * chunk4);
        for (int qb = q0; qb < q1; qb += 256) {
            const int q = qb + tid;
            const bool in_q = (q < q1);
            float x0 = -CUDART_INF_F;
            float x1 = -CUDART_INF_F;
            float x2 = -CUDART_INF_F;
            float x3 = -CUDART_INF_F;
            const int base = q << 2;
            if (in_q) {
                const float4 f = row4[q];
                x0 = sanitize_raw_logit(f.x);
                x1 = sanitize_raw_logit(f.y);
                x2 = sanitize_raw_logit(f.z);
                x3 = sanitize_raw_logit(f.w);
            }
            const float tv = s_thr_v;
            const int32_t ti = s_thr_i;
            const bool any4 = in_q && (!topk_pair_better(tv, ti, x0, base + 0) ||
                                       !topk_pair_better(tv, ti, x1, base + 1) ||
                                       !topk_pair_better(tv, ti, x2, base + 2) ||
                                       !topk_pair_better(tv, ti, x3, base + 3));
            if (__syncthreads_or(any4)) {
                push_elem(in_q, x0, base + 0);
                push_elem(in_q, x1, base + 1);
                push_elem(in_q, x2, base + 2);
                push_elem(in_q, x3, base + 3);
            }
        }
        if (part == parts - 1) {
            const int tv = (v4 << 2) + tid;
            const bool in_t = (tv < vocab);
            push_elem(in_t, in_t ? sanitize_raw_logit(row[tv]) : -CUDART_INF_F, tv);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v0 = part * chunk;
        const int v1 = min(vocab, (part + 1) * chunk);
        for (int vb = v0; vb < v1; vb += 256) {
            const int v = vb + tid;
            const bool in_v = (v < v1);
            const float x = in_v ? sanitize_raw_logit(row[v]) : -CUDART_INF_F;
            const bool any = in_v && !topk_pair_better(s_thr_v, s_thr_i, x, v);
            if (__syncthreads_or(any)) push_elem(in_v, x, v);
        }
    }

    flush_cands();
    if (tid < k) {
        const std::size_t dst =
            (static_cast<std::size_t>(r) * static_cast<std::size_t>(parts) + part) *
                static_cast<std::size_t>(k) +
            tid;
        out_ids[dst] = s_top_i[tid] == INT_MAX ? 0 : s_top_i[tid];
        out_vals[dst] = s_top_v[tid];
    }
}

__global__ void __launch_bounds__(256, 2)
topk_rows_stage2_kernel(const int32_t* __restrict__ part_ids, const float* __restrict__ part_vals,
                        int parts, int k, int n_cap, const int32_t* __restrict__ n_dev,
                        int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int r = static_cast<int>(blockIdx.x);
    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;
    if (r >= n) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = parts * k;
    const std::size_t src_base = static_cast<std::size_t>(r) * static_cast<std::size_t>(total);

    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    __shared__ float s_wthr_v[8];
    __shared__ int32_t s_wthr_i[8];
    __shared__ uint32_t s_cnt;

    float ev0 = -CUDART_INF_F, ev1 = -CUDART_INF_F, ev2 = -CUDART_INF_F, ev3 = -CUDART_INF_F;
    int32_t ei0 = INT_MAX, ei1 = INT_MAX, ei2 = INT_MAX, ei3 = INT_MAX;
    if (tid < total) {
        ev0 = part_vals[src_base + tid];
        ei0 = part_ids[src_base + tid];
    }
    if (tid + 256 < total) {
        ev1 = part_vals[src_base + tid + 256];
        ei1 = part_ids[src_base + tid + 256];
    }
    if (tid + 512 < total) {
        ev2 = part_vals[src_base + tid + 512];
        ei2 = part_ids[src_base + tid + 512];
    }
    if (tid + 768 < total) {
        ev3 = part_vals[src_base + tid + 768];
        ei3 = part_ids[src_base + tid + 768];
    }

    float tmax_v = ev0;
    int32_t tmax_i = ei0;
    if (topk_pair_better(ev1, ei1, tmax_v, tmax_i)) {
        tmax_v = ev1;
        tmax_i = ei1;
    }
    if (topk_pair_better(ev2, ei2, tmax_v, tmax_i)) {
        tmax_v = ev2;
        tmax_i = ei2;
    }
    if (topk_pair_better(ev3, ei3, tmax_v, tmax_i)) {
        tmax_v = ev3;
        tmax_i = ei3;
    }

    warp_bitonic_sort_32(tmax_v, tmax_i, lane, false);
    const int r_rank = (k + 7) >> 3;
    if (lane == r_rank - 1) {
        s_wthr_v[wid] = tmax_v;
        s_wthr_i[wid] = tmax_i;
    }
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    float thr_v = s_wthr_v[0];
    int32_t thr_i = s_wthr_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (topk_pair_better(thr_v, thr_i, s_wthr_v[w], s_wthr_i[w])) {
            thr_v = s_wthr_v[w];
            thr_i = s_wthr_i[w];
        }
    }

    auto push_reg = [&](bool valid, float val, int32_t id) {
        const bool keep = valid && !topk_pair_better(thr_v, thr_i, val, id);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&s_cnt, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (keep) {
                const uint32_t pos = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                if (pos < 512u) {
                    s_v[pos] = val;
                    s_i[pos] = id;
                }
            }
        }
    };

    push_reg(tid < total, ev0, ei0);
    push_reg(tid + 256 < total, ev1, ei1);
    push_reg(tid + 512 < total, ev2, ei2);
    push_reg(tid + 768 < total, ev3, ei3);
    __syncthreads();

    if (s_cnt <= 512u) {
        sort_cands_up_to_512(s_v, s_i, static_cast<int>(s_cnt), tid);
    } else {
        s_v[tid] = ev0;
        s_i[tid] = ei0;
        s_v[tid + 256] = ev1;
        s_i[tid + 256] = ei1;
        s_v[tid + 512] = ev2;
        s_i[tid + 512] = ei2;
        s_v[tid + 768] = ev3;
        s_i[tid + 768] = ei3;
        __syncthreads();
        bitonic_sort_desc_fast<1024>(s_v, s_i, tid);
    }

    if (tid < k) {
        const std::size_t dst = static_cast<std::size_t>(r) * static_cast<std::size_t>(k) + tid;
        out_ids[dst] = s_i[tid] == INT_MAX ? 0 : s_i[tid];
        out_vals[dst] = s_v[tid];
    }
}

__device__ __forceinline__ void verify_tree_stochastic_topk_warp(
    const int32_t* __restrict__ target_topk_ids, const float* __restrict__ target_topk_probs,
    int top_k, int topk_stride, const int32_t* __restrict__ tree_tokens,
    const int32_t* __restrict__ tree_parents, const float* __restrict__ draft_probs,
    const int32_t* __restrict__ draft_topk_ids, int draft_top_k, int draft_stride,
    bool draft_by_parent, int n, bool is_greedy, bool input_is_logits, float softcap,
    float inv_softcap, float inv_t, float top_p, float min_p, unsigned long long seed,
    unsigned long long counter, TreeVerifyResult* __restrict__ out, int32_t* s_ids, double* s_p,
    int32_t* s_dids, double* s_dprobs, double* s_q, int32_t* s_children, int8_t* s_ord,
    int32_t& s_n_children, int32_t& s_accepted_child, int32_t& s_done) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane == 0) {
        out->accepted_path_nodes[0] = 0;
        s_done = 0;
    }
    __syncwarp();

    int cur = 0;
    int depth = 0;
    while (!s_done) {
        const std::size_t row_off =
            static_cast<std::size_t>(cur) * static_cast<std::size_t>(topk_stride);
        if (input_is_logits) {
            double lane_max = -CUDART_INF;
            for (int j = lane; j < top_k; j += 32) {
                s_ids[j] = target_topk_ids[row_off + j];
                const float raw = target_topk_probs[row_off + j];
                const float zf = transform_logit(raw, softcap, inv_softcap, is_greedy ? 1.0f : inv_t);
                const double zd = isnan(zf) ? -CUDART_INF : static_cast<double>(zf);
                s_p[j] = zd;
                if (zd > lane_max) lane_max = zd;
            }
            const double zmax = warp_reduce_max_f64(lane_max);
            __syncwarp();
            if (!is_greedy) {
                const double min_cut = (min_p > 0.0f && min_p <= 1.0f && isfinite(zmax))
                                           ? (zmax + log(static_cast<double>(min_p)))
                                           : -CUDART_INF;
                double lane_sum = 0.0;
                for (int j = lane; j < top_k; j += 32) {
                    const double zj = s_p[j];
                    double w = 0.0;
                    if (zj >= min_cut && zj > -CUDART_INF) {
                        if (isfinite(zmax)) w = exp(zj - zmax);
                        else if (zmax > 0.0 && zj == zmax) w = 1.0;
                    }
                    s_p[j] = w;
                    lane_sum += w;
                }
                const double z = warp_reduce_sum_f64(lane_sum);
                if (z > 0.0) {
                    const double inv_z = 1.0 / z;
                    for (int j = lane; j < top_k; j += 32) s_p[j] *= inv_z;
                } else if (lane == 0) {
                    s_p[0] = 1.0;
                }
                __syncwarp();
                if (top_p > 0.0f && top_p < 1.0f && top_k > 1 && z > 0.0) {
                    bool unsorted = false;
                    for (int j = lane; j + 1 < top_k; j += 32) {
                        const double p0 = s_p[j];
                        const double p1 = s_p[j + 1];
                        if (p0 < p1 || (p0 == p1 && s_ids[j] > s_ids[j + 1])) unsorted = true;
                    }
                    const bool need_sort = (__any_sync(0xFFFFFFFFu, unsorted) != 0);
                    if (lane == 0) {
                        if (need_sort) {
                            for (int a = 0; a < top_k; ++a) s_ord[a] = static_cast<int8_t>(a);
                            for (int a = 1; a < top_k; ++a) {
                                const int8_t key_idx = s_ord[a];
                                const double kp = s_p[key_idx];
                                const int32_t kid = s_ids[key_idx];
                                int b = a - 1;
                                while (b >= 0) {
                                    const int8_t cur_idx = s_ord[b];
                                    const double cp = s_p[cur_idx];
                                    const int32_t cid = s_ids[cur_idx];
                                    if (cp > kp || (cp == kp && cid < kid)) break;
                                    s_ord[b + 1] = cur_idx;
                                    --b;
                                }
                                s_ord[b + 1] = key_idx;
                            }
                        }
                        double cum = 0.0;
                        double kept = 0.0;
                        double cut_p = -1.0;
                        for (int a = 0; a < top_k; ++a) {
                            const int idx = need_sort ? static_cast<int>(s_ord[a]) : a;
                            const double p = s_p[idx];
                            if (cut_p >= 0.0) {
                                if (p == cut_p) {
                                    kept += p;
                                } else {
                                    s_p[idx] = 0.0;
                                }
                            } else {
                                cum += p;
                                kept += p;
                                if (cum > static_cast<double>(top_p)) cut_p = p;
                            }
                        }
                        if (kept > 0.0) {
                            const double inv_k = 1.0 / kept;
                            for (int a = 0; a < top_k; ++a) s_p[a] *= inv_k;
                        }
                    }
                    __syncwarp();
                }
            }
        } else {
            double lane_sum = 0.0;
            for (int j = lane; j < top_k; j += 32) {
                s_ids[j] = target_topk_ids[row_off + j];
                const double w = static_cast<double>(target_topk_probs[row_off + j]);
                const double clean = (isfinite(w) && w > 0.0) ? w : 0.0;
                s_p[j] = clean;
                lane_sum += clean;
            }
            const double z = warp_reduce_sum_f64(lane_sum);
            if (z > 0.0) {
                const double inv_z = 1.0 / z;
                for (int j = lane; j < top_k; j += 32) s_p[j] *= inv_z;
            } else if (lane == 0) {
                s_p[0] = 1.0;
            }
            __syncwarp();
        }

        if (is_greedy || draft_probs == nullptr) {
            if (lane == 0) {
                int32_t pred = s_ids[0];
                if (is_greedy) {
                    double best_p = -CUDART_INF;
                    int32_t best_id = INT_MAX;
                    for (int j = 0; j < top_k; ++j) {
                        const double p = s_p[j];
                        const int32_t id = s_ids[j];
                        if (p > best_p || (p == best_p && id < best_id)) {
                            best_p = p;
                            best_id = id;
                        }
                    }
                    pred = best_id == INT_MAX ? s_ids[0] : best_id;
                } else {
                    const double u = uniform_f64(seed, counter, static_cast<uint32_t>(depth), 0u);
                    pred = sample_cdf_topk(s_ids, s_p, top_k, u);
                }
                int match = -1;
                for (int c = cur + 1; c < n; ++c) {
                    if (tree_parents[c] == cur && tree_tokens[c] == pred) {
                        match = c;
                        break;
                    }
                }
                if (match < 0 || depth + 1 >= k_max_tree_verify_nodes) {
                    out->accepted_count = depth;
                    out->path_len = depth + 1;
                    out->bonus_token = pred;
                    out->reserved = 0;
                    out->accepted_tokens[depth] = pred;
                    s_done = 1;
                } else {
                    out->accepted_tokens[depth] = pred;
                    out->accepted_path_nodes[depth + 1] = match;
                    s_accepted_child = match;
                }
            }
            __syncwarp();
            if (s_done) break;
            cur = s_accepted_child;
            ++depth;
            continue;
        }

        if (lane == 0) {
            int nc = 0;
            for (int c = cur + 1; c < n; ++c) {
                if (tree_parents[c] == cur) s_children[nc++] = c;
            }
            s_n_children = nc;
            s_accepted_child = -1;
        }
        __syncwarp();

        const int nc = s_n_children;
        for (int ci = 0; ci < nc; ++ci) {
            const int c = s_children[ci];
            const int32_t tok_c = tree_tokens[c];
            const int d_row = draft_by_parent ? cur : c;
            const std::size_t d_off =
                static_cast<std::size_t>(d_row) * static_cast<std::size_t>(draft_stride);

            if (draft_topk_ids != nullptr) {
                for (int d = lane; d < draft_top_k; d += 32) {
                    s_dids[d] = draft_topk_ids[d_off + d];
                    const double qv = static_cast<double>(draft_probs[d_off + d]);
                    s_dprobs[d] = (isfinite(qv) && qv > 0.0) ? qv : 0.0;
                }
                __syncwarp();
                for (int j = lane; j < top_k; j += 32) {
                    const int32_t tid_j = s_ids[j];
                    double qj = 0.0;
                    for (int d = 0; d < draft_top_k; ++d) {
                        if (s_dids[d] == tid_j) qj += s_dprobs[d];
                    }
                    s_q[j] = qj;
                }
                __syncwarp();
                if (lane == 0) {
                    double p_tok = 0.0;
                    for (int j = 0; j < top_k; ++j) {
                        if (s_ids[j] == tok_c) p_tok += s_p[j];
                    }
                    double q_tok = 0.0;
                    for (int d = 0; d < draft_top_k; ++d) {
                        if (s_dids[d] == tok_c) q_tok += s_dprobs[d];
                    }
                    const double u = uniform_f64(seed, counter, static_cast<uint32_t>(depth),
                                                 static_cast<uint32_t>(ci));
                    if (q_tok > 0.0 && u * q_tok < p_tok) s_accepted_child = c;
                }
            } else {
                for (int j = lane; j < top_k; j += 32) {
                    const double qv = static_cast<double>(draft_probs[d_off + j]);
                    s_q[j] = (isfinite(qv) && qv > 0.0) ? qv : 0.0;
                }
                __syncwarp();
                if (lane == 0) {
                    double p_tok = 0.0;
                    double q_tok = 0.0;
                    for (int j = 0; j < top_k; ++j) {
                        if (s_ids[j] == tok_c) {
                            p_tok += s_p[j];
                            q_tok += s_q[j];
                        }
                    }
                    const double u = uniform_f64(seed, counter, static_cast<uint32_t>(depth),
                                                 static_cast<uint32_t>(ci));
                    if (q_tok > 0.0 && u * q_tok < p_tok) s_accepted_child = c;
                }
            }
            __syncwarp();
            if (s_accepted_child >= 0) break;

            double r0 = 0.0;
            double r1 = 0.0;
            double r_sum = 0.0;
            if (lane < top_k) {
                r0 = fmax(0.0, s_p[lane] - s_q[lane]);
                r_sum += r0;
            }
            if (lane + 32 < top_k) {
                r1 = fmax(0.0, s_p[lane + 32] - s_q[lane + 32]);
                r_sum += r1;
            }
            const double z_res = warp_reduce_sum_f64(r_sum);
            if (!(z_res > 0.0)) break;
            const double inv_z = 1.0 / z_res;
            if (lane < top_k) s_p[lane] = r0 * inv_z;
            if (lane + 32 < top_k) s_p[lane + 32] = r1 * inv_z;
            __syncwarp();
        }

        if (s_accepted_child >= 0 && depth + 1 < k_max_tree_verify_nodes) {
            const int next_node = s_accepted_child;
            if (lane == 0) {
                out->accepted_tokens[depth] = tree_tokens[next_node];
                out->accepted_path_nodes[depth + 1] = next_node;
            }
            __syncwarp();
            cur = next_node;
            ++depth;
        } else {
            if (lane == 0) {
                const double u =
                    uniform_f64(seed, counter, static_cast<uint32_t>(depth), 0xFFFFFFFFu);
                const int32_t bonus = sample_cdf_topk(s_ids, s_p, top_k, u);
                out->accepted_count = depth;
                out->path_len = depth + 1;
                out->bonus_token = bonus;
                out->reserved = 0;
                out->accepted_tokens[depth] = bonus;
                s_done = 1;
            }
            __syncwarp();
        }
    }
}

__global__ void __launch_bounds__(32)
verify_tree_stochastic_topk_kernel(
    const int32_t* __restrict__ target_topk_ids, const float* __restrict__ target_topk_probs,
    int top_k, int topk_stride, const int32_t* __restrict__ tree_tokens,
    const int32_t* __restrict__ tree_parents, const float* __restrict__ draft_probs,
    const int32_t* __restrict__ draft_topk_ids, int draft_top_k, int draft_stride,
    bool draft_by_parent, bool input_is_logits, float softcap, float inv_softcap, float temperature,
    float top_p, float min_p, int n_cap, const int32_t* __restrict__ n_dev, unsigned long long seed,
    const uint64_t* __restrict__ seed_dev, unsigned long long counter,
    const uint64_t* __restrict__ counter_dev, TreeVerifyResult* __restrict__ out) {
    __shared__ int32_t s_ids[k_max_tree_topk];
    __shared__ double s_p[k_max_tree_topk];
    __shared__ int32_t s_dids[k_max_tree_topk];
    __shared__ double s_dprobs[k_max_tree_topk];
    __shared__ double s_q[k_max_tree_topk];
    __shared__ int32_t s_children[k_max_tree_verify_nodes];
    __shared__ int8_t s_ord[k_max_tree_topk];
    __shared__ int32_t s_n_children;
    __shared__ int32_t s_accepted_child;
    __shared__ int32_t s_done;

    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;
    const unsigned long long eff_seed =
        seed_dev != nullptr ? static_cast<unsigned long long>(*seed_dev) : seed;
    const unsigned long long eff_counter =
        counter_dev != nullptr ? static_cast<unsigned long long>(*counter_dev) : counter;
    const bool is_greedy = input_is_logits && (temperature <= 0.0f);
    const float inv_t = (!is_greedy && temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    verify_tree_stochastic_topk_warp(
        target_topk_ids, target_topk_probs, top_k, topk_stride, tree_tokens, tree_parents,
        draft_probs, draft_topk_ids, draft_top_k, draft_stride, draft_by_parent, n, is_greedy,
        input_is_logits, softcap, inv_softcap, inv_t, top_p, min_p, eff_seed, eff_counter, out,
        s_ids, s_p, s_dids, s_dprobs, s_q, s_children, s_ord, s_n_children, s_accepted_child,
        s_done);
}

__global__ void __launch_bounds__(32)
verify_tree_stochastic_batched_kernel(
    const int32_t* __restrict__ target_topk_ids, const float* __restrict__ target_topk_probs,
    int top_k, int topk_stride, const int32_t* __restrict__ tree_tokens,
    const int32_t* __restrict__ tree_parents, const float* __restrict__ draft_probs,
    const int32_t* __restrict__ draft_topk_ids, int draft_top_k, int draft_stride,
    bool draft_by_parent, bool input_is_logits, float softcap, float inv_softcap,
    float default_temp, float top_p, float min_p, const int32_t* __restrict__ num_nodes_dev,
    const int32_t* __restrict__ active_dev, const float* __restrict__ temperatures_dev,
    const uint64_t* __restrict__ rng_seeds_dev, const uint64_t* __restrict__ rng_counters_dev,
    unsigned long long base_seed, const uint64_t* __restrict__ base_seed_dev,
    unsigned long long base_counter, int m_stride, TreeVerifyResult* __restrict__ out) {
    __shared__ int32_t s_ids[k_max_tree_topk];
    __shared__ double s_p[k_max_tree_topk];
    __shared__ int32_t s_dids[k_max_tree_topk];
    __shared__ double s_dprobs[k_max_tree_topk];
    __shared__ double s_q[k_max_tree_topk];
    __shared__ int32_t s_children[k_max_tree_verify_nodes];
    __shared__ int8_t s_ord[k_max_tree_topk];
    __shared__ int32_t s_n_children;
    __shared__ int32_t s_accepted_child;
    __shared__ int32_t s_done;

    const int b = static_cast<int>(blockIdx.x);
    TreeVerifyResult* const dst = out + b;
    if (active_dev != nullptr && !active_dev[b]) {
        if (threadIdx.x == 0) {
            dst->accepted_count = 0;
            dst->path_len = 0;
            dst->bonus_token = 0;
            dst->reserved = 0;
        }
        return;
    }

    int n = num_nodes_dev != nullptr ? num_nodes_dev[b] : m_stride;
    if (n < 1) n = 1;
    if (n > m_stride) n = m_stride;
    const float slot_t = temperatures_dev != nullptr ? temperatures_dev[b] : default_temp;
    const bool is_greedy =
        temperatures_dev != nullptr ? (slot_t <= 0.0f) : (input_is_logits && default_temp <= 0.0f);
    const float inv_t = (!is_greedy && slot_t > 0.0f) ? (1.0f / slot_t) : 1.0f;
    const unsigned long long eff_base_seed =
        base_seed_dev != nullptr ? static_cast<unsigned long long>(*base_seed_dev) : base_seed;
    const unsigned long long seed =
        rng_seeds_dev != nullptr
            ? static_cast<unsigned long long>(rng_seeds_dev[b])
            : (eff_base_seed ^ (static_cast<unsigned long long>(b + 1) * 0x9E3779B97F4A7C15ULL));
    const unsigned long long counter =
        rng_counters_dev != nullptr ? static_cast<unsigned long long>(rng_counters_dev[b])
                                    : base_counter;
    const std::size_t node_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_stride);
    const std::size_t topk_off = node_off * static_cast<std::size_t>(topk_stride);
    const std::size_t draft_off = node_off * static_cast<std::size_t>(draft_stride);

    verify_tree_stochastic_topk_warp(
        target_topk_ids + topk_off, target_topk_probs + topk_off, top_k, topk_stride,
        tree_tokens + node_off, tree_parents + node_off,
        draft_probs != nullptr ? (draft_probs + draft_off) : nullptr,
        draft_topk_ids != nullptr ? (draft_topk_ids + draft_off) : nullptr, draft_top_k,
        draft_stride, draft_by_parent, n, is_greedy, input_is_logits, softcap, inv_softcap, inv_t,
        top_p, min_p, seed, counter, dst, s_ids, s_p, s_dids, s_dprobs, s_q, s_children, s_ord,
        s_n_children, s_accepted_child, s_done);
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem) {
    v = warp_reduce_sum_f64(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int w = 0; w < k_warps; ++w) s += smem[w];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

template <bool k_from_probs>
__global__ void __launch_bounds__(k_block)
verify_tree_stochastic_full_kernel(
    const float* __restrict__ target_in, int vocab, int64_t target_stride, float softcap,
    float inv_softcap, float inv_t, const int32_t* __restrict__ tree_tokens,
    const int32_t* __restrict__ tree_parents, const float* __restrict__ draft_probs,
    int64_t draft_stride, bool draft_by_parent, int n_cap, const int32_t* __restrict__ n_dev,
    unsigned long long seed, const uint64_t* __restrict__ seed_dev, unsigned long long counter,
    const uint64_t* __restrict__ counter_dev, float* __restrict__ resid_f32,
    TreeVerifyResult* __restrict__ out) {
    __shared__ Reduce red;
    __shared__ double s_sum[k_warps];
    __shared__ int32_t s_children[k_max_tree_verify_nodes];
    __shared__ int32_t s_n_children;
    __shared__ int32_t s_cur;
    __shared__ int32_t s_accepted_child;
    __shared__ int32_t s_done;
    __shared__ double s_z;
    __shared__ float s_rmax;

    const int tid = static_cast<int>(threadIdx.x);
    int n = n_dev != nullptr ? *n_dev : n_cap;
    if (n < 1) n = 1;
    if (n > n_cap) n = n_cap;
    const unsigned long long eff_seed =
        seed_dev != nullptr ? static_cast<unsigned long long>(*seed_dev) : seed;
    const unsigned long long eff_counter =
        counter_dev != nullptr ? static_cast<unsigned long long>(*counter_dev) : counter;

    if (tid == 0) {
        s_cur = 0;
        s_done = 0;
        out->accepted_path_nodes[0] = 0;
    }
    __syncthreads();

    int depth = 0;
    while (!s_done) {
        const int cur = s_cur;
        const float* const row = target_in + static_cast<int64_t>(cur) * target_stride;

        if (draft_probs == nullptr) {
            float bv = -CUDART_INF_F;
            int bi = INT_MAX;
            for (int v = tid; v < vocab; v += k_block) {
                float score = -CUDART_INF_F;
                const float x = row[v];
                if constexpr (k_from_probs) {
                    if (isfinite(x) && x > 0.0f) {
                        score = __fadd_rn(logf(x), gumbel(eff_seed, eff_counter,
                                                          static_cast<uint32_t>(depth),
                                                          static_cast<uint32_t>(v)));
                    }
                } else {
                    const float zt = transform_logit(x, softcap, inv_softcap, inv_t);
                    if (!isnan(zt)) {
                        score = __fadd_rn(zt, gumbel(eff_seed, eff_counter,
                                                     static_cast<uint32_t>(depth),
                                                     static_cast<uint32_t>(v)));
                    }
                }
                update_best(score, v, bv, bi);
            }
            const int best = block_argmax(bv, bi, red);
            if (tid == 0) {
                const int32_t pred = best == INT_MAX ? 0 : best;
                int match = -1;
                for (int c = cur + 1; c < n; ++c) {
                    if (tree_parents[c] == cur && tree_tokens[c] == pred) {
                        match = c;
                        break;
                    }
                }
                if (match < 0 || depth + 1 >= k_max_tree_verify_nodes) {
                    out->accepted_count = depth;
                    out->path_len = depth + 1;
                    out->bonus_token = pred;
                    out->reserved = 0;
                    out->accepted_tokens[depth] = pred;
                    s_done = 1;
                } else {
                    out->accepted_tokens[depth] = pred;
                    out->accepted_path_nodes[depth + 1] = match;
                    s_cur = match;
                }
            }
            __syncthreads();
            ++depth;
            continue;
        }

        auto load_target_probs = [&]() {
            if constexpr (k_from_probs) {
                double ls = 0.0;
                for (int v = tid; v < vocab; v += k_block) {
                    const float x = row[v];
                    const float clean = (isfinite(x) && x > 0.0f) ? x : 0.0f;
                    resid_f32[v] = clean;
                    ls += static_cast<double>(clean);
                }
                const double z = block_sum_f64(ls, s_sum);
                if (tid == 0) s_z = z;
            } else {
                float lm = -CUDART_INF_F;
                for (int v = tid; v < vocab; v += k_block) {
                    const float zt = transform_logit(row[v], softcap, inv_softcap, inv_t);
                    if (!isnan(zt)) lm = fmaxf(lm, zt);
                }
                const float rmax = block_max(lm, red);
                if (tid == 0) s_rmax = rmax;
                __syncthreads();
                const float m = s_rmax;
                double ls = 0.0;
                for (int v = tid; v < vocab; v += k_block) {
                    const float zt = transform_logit(row[v], softcap, inv_softcap, inv_t);
                    float w = 0.0f;
                    if (!isnan(zt)) {
                        if (isfinite(m)) {
                            w = expf(__fsub_rn(zt, m));
                        } else if (m > 0.0f && zt == m) {
                            w = 1.0f;
                        }
                    }
                    resid_f32[v] = w;
                    ls += static_cast<double>(w);
                }
                const double z = block_sum_f64(ls, s_sum);
                if (tid == 0) s_z = z;
            }
            __syncthreads();
        };

        load_target_probs();
        if (tid == 0) {
            int nc = 0;
            for (int c = cur + 1; c < n; ++c) {
                if (tree_parents[c] == cur) s_children[nc++] = c;
            }
            s_n_children = nc;
            s_accepted_child = -1;
        }
        __syncthreads();

        const int nc = s_n_children;
        for (int ci = 0; ci < nc; ++ci) {
            const int c = s_children[ci];
            const int32_t tok_c = tree_tokens[c];
            const int d_row = draft_by_parent ? cur : c;
            const float* const q_row = draft_probs + static_cast<int64_t>(d_row) * draft_stride;

            if (tid == 0) {
                double p_tok = 0.0;
                double q_tok = 0.0;
                if (tok_c >= 0 && tok_c < vocab && s_z > 0.0) {
                    p_tok = static_cast<double>(resid_f32[tok_c]) / s_z;
                    const float qf = q_row[tok_c];
                    q_tok = (isfinite(qf) && qf > 0.0f) ? static_cast<double>(qf) : 0.0;
                }
                const double u = uniform_f64(eff_seed, eff_counter, static_cast<uint32_t>(depth),
                                             static_cast<uint32_t>(ci));
                if (q_tok > 0.0 && u * q_tok < p_tok) s_accepted_child = c;
            }
            __syncthreads();
            if (s_accepted_child >= 0) break;

            const double inv_z = (s_z > 0.0) ? (1.0 / s_z) : 0.0;
            double ls = 0.0;
            for (int v = tid; v < vocab; v += k_block) {
                const double pv = static_cast<double>(resid_f32[v]) * inv_z;
                const float qf = q_row[v];
                const double qv = (isfinite(qf) && qf > 0.0f) ? static_cast<double>(qf) : 0.0;
                const double r = fmax(0.0, pv - qv);
                resid_f32[v] = static_cast<float>(r);
                ls += r;
            }
            const double new_z = block_sum_f64(ls, s_sum);
            if (!(new_z > 0.0)) {
                load_target_probs();
                break;
            }
            if (tid == 0) s_z = new_z;
            __syncthreads();
        }

        if (s_accepted_child >= 0 && depth + 1 < k_max_tree_verify_nodes) {
            const int next_node = s_accepted_child;
            if (tid == 0) {
                out->accepted_tokens[depth] = tree_tokens[next_node];
                out->accepted_path_nodes[depth + 1] = next_node;
                s_cur = next_node;
            }
            __syncthreads();
            ++depth;
        } else {
            float bv = -CUDART_INF_F;
            int bi = INT_MAX;
            for (int v = tid; v < vocab; v += k_block) {
                const float w = resid_f32[v];
                if (w > 0.0f) {
                    const float score = __fadd_rn(
                        logf(w), gumbel(eff_seed, eff_counter,
                                        static_cast<uint32_t>(depth) | 0x80000000u,
                                        static_cast<uint32_t>(v)));
                    update_best(score, v, bv, bi);
                }
            }
            const int best = block_argmax(bv, bi, red);
            if (tid == 0) {
                const int32_t bonus = best == INT_MAX ? 0 : best;
                out->accepted_count = depth;
                out->path_len = depth + 1;
                out->bonus_token = bonus;
                out->reserved = 0;
                out->accepted_tokens[depth] = bonus;
                s_done = 1;
            }
            __syncthreads();
        }
    }
}

}  // namespace

namespace detail {

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    select_gumbel_kernel<SelectScore::gumbel_logit>
        <<<dim3(static_cast<unsigned>(k_fast_parts), static_cast<unsigned>(rows)), k_fast, 0,
           stream>>>(logits, vocab, stride, k_fast_parts, softcap, inv_softcap, inv_t, seed, counter,
                     ws.select, ws.select_done, out, thr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

void argmax(const float* logits, int rows, int vocab, int64_t logits_stride_elems, int32_t* out,
            const Workspace& ws, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::argmax: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && out != nullptr, "head::argmax: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0,
                 "head::argmax: logits must be 16-byte aligned");
    SEPPIA_CHECK((logits_stride_elems % 4) == 0,
                 "head::argmax: logits_stride_elems must be a multiple of 4");
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace(ws, rows);
        const int parts = fast_parts_for(rows);
        argmax_fast_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)),
                             k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, parts, wv.select, wv.select_done, out);
    } else {
        argmax_single_cta_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
            logits, vocab, logits_stride_elems, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void uniform(int n, SamplerRng& rng, float* out, Stream stream) {
    SEPPIA_CHECK(n >= 0 && (n == 0 || out != nullptr), "head::uniform: invalid arguments");
    if (n == 0) return;
    uniform_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        n, rng.seed, rng.counter++, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_greedy(const int32_t* target_argmax, int m, const draft::Proposal& proposal,
                          AcceptResult* out, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows,
                 "head::verify_accept_greedy: m must be in 1..8");
    SEPPIA_CHECK(target_argmax != nullptr && out != nullptr,
                 "head::verify_accept_greedy: null pointer");
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_greedy: proposal.tokens_dev required when m > 1");
    }
    greedy_accept_kernel<<<1, 1, 0, stream>>>(target_argmax, proposal.tokens_dev,
                                              proposal.count_dev, n_cap, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept(const float* target_logits, int m, int vocab, int64_t target_stride_elems,
                   const draft::Proposal& proposal, const SamplingParams& params, SamplerRng& rng,
                   const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                   Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows, "head::verify_accept: m must be in 1..8");
    SEPPIA_CHECK(vocab > 0 && target_stride_elems >= vocab, "head::verify_accept: invalid vocab");
    SEPPIA_CHECK(target_logits != nullptr && out != nullptr, "head::verify_accept: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(target_logits) & 15u) == 0,
                 "head::verify_accept: target_logits must be 16-byte aligned");
    SEPPIA_CHECK((target_stride_elems % 4) == 0,
                 "head::verify_accept: target_stride_elems must be a multiple of 4");

    const WorkspaceView wv = bind_workspace(ws, m);
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept: proposal.tokens_dev required when m > 1");
    }

    if (params.temperature <= 0.0f || scratch.forced_target_dev != nullptr) {
        argmax(target_logits, m, vocab, target_stride_elems, wv.verify->target_argmax, ws, stream);
        const int32_t* tgt = scratch.forced_target_dev != nullptr ? scratch.forced_target_dev
                                                                  : wv.verify->target_argmax;
        greedy_accept_kernel<<<1, 1, 0, stream>>>(tgt, proposal.tokens_dev, proposal.count_dev,
                                                  n_cap, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(scratch.probs_f32 != nullptr && scratch.resid_f32 != nullptr,
                 "head::verify_accept: sampled mode requires scratch.probs_f32 and resid_f32");
    SEPPIA_CHECK(residual_blocks(vocab) <= k_max_residual_blocks,
                 "head::verify_accept: vocab exceeds residual workspace capacity");

    sampling_probs(target_logits, m, vocab, target_stride_elems, params, scratch.probs_f32, ws,
                   stream);
    if (n_cap > 0) uniform(n_cap, rng, wv.verify->uniforms, stream);

    const unsigned blocks = static_cast<unsigned>(residual_blocks(vocab));
    if (proposal.mode == draft::Mode::distribution) {
        if (n_cap > 0) {
            SEPPIA_CHECK(proposal.logits_dev != nullptr,
                         "head::verify_accept: distribution mode requires proposal.logits_dev");
            SEPPIA_CHECK(proposal.logits_stride_elems >= vocab &&
                             (proposal.logits_stride_elems % 4) == 0,
                         "head::verify_accept: invalid proposal.logits_stride_elems");
        }
        const float* qstats = scratch.draft_qstats_f32;
        if (qstats == nullptr && n_cap > 0) {
            launch_qstats(proposal.logits_dev, n_cap, vocab, proposal.logits_stride_elems,
                          params.temperature, wv, wv.verify->qstats, stream);
            qstats = wv.verify->qstats;
        }
        residual_kernel<true><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, proposal.logits_dev, vocab, proposal.logits_stride_elems,
            proposal.tokens_dev, proposal.count_dev, n_cap, params.temperature, qstats,
            wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    } else {
        residual_kernel<false><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, nullptr, vocab, 0, proposal.tokens_dev, proposal.count_dev, n_cap,
            0.0f, nullptr, wv.verify->uniforms, wv.verify->residual_ws, scratch.resid_f32, out);
    }
    CUDA_CHECK(cudaGetLastError());

    residual_fallback_kernel<<<blocks, k_res_threads, 0, stream>>>(
        scratch.probs_f32, vocab, wv.verify->residual_ws, scratch.resid_f32, out);
    CUDA_CHECK(cudaGetLastError());

    select_gumbel_kernel<SelectScore::gumbel_prob>
        <<<dim3(static_cast<unsigned>(k_fast_parts), 1u), k_fast, 0, stream>>>(
            scratch.resid_f32, vocab, vocab, k_fast_parts, 0.0f, 0.0f, 1.0f, rng.seed,
            rng.counter++, wv.select, wv.select_done, &out->next, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void mark_prompt_tokens(uint32_t* penalty_state, int vocab, const int32_t* tokens_dev, int count,
                        Stream stream) {
    SEPPIA_CHECK(vocab > 0 && count >= 0, "head::mark_prompt_tokens: invalid dimensions");
    if (count == 0) return;
    SEPPIA_CHECK(penalty_state != nullptr && tokens_dev != nullptr,
                 "head::mark_prompt_tokens: null pointer");
    mark_prompt_tokens_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        penalty_state, vocab, tokens_dev, count);
    CUDA_CHECK(cudaGetLastError());
}

void add_generated_tokens(uint32_t* penalty_state, int vocab, const int32_t* tokens_dev, int count,
                          Stream stream) {
    SEPPIA_CHECK(vocab > 0 && count >= 0, "head::add_generated_tokens: invalid dimensions");
    if (count == 0) return;
    SEPPIA_CHECK(penalty_state != nullptr && tokens_dev != nullptr,
                 "head::add_generated_tokens: null pointer");
    add_generated_tokens_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        penalty_state, vocab, tokens_dev, count);
    CUDA_CHECK(cudaGetLastError());
}

void apply_penalties(float* logits, int rows, int vocab, int64_t logits_stride_elems,
                     const uint32_t* penalty_state, const int32_t* draft_tokens,
                     const PenaltyParams& params, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::apply_penalties: invalid dimensions");
    if (rows == 0 || !params.active()) return;
    SEPPIA_CHECK(logits != nullptr && penalty_state != nullptr,
                 "head::apply_penalties: null pointer");
    SEPPIA_CHECK(draft_tokens == nullptr || rows <= k_fast_max_rows,
                 "head::apply_penalties: draft_tokens requires rows <= k_fast_max_rows");
    SEPPIA_CHECK(params.repetition > 0.0f, "head::apply_penalties: repetition must be > 0");
    apply_penalties_kernel<<<static_cast<unsigned>((vocab + 255) / 256), 256, 0, stream>>>(
        logits, rows, vocab, logits_stride_elems, penalty_state, draft_tokens, params);
    CUDA_CHECK(cudaGetLastError());
}

void verify_tree_greedy(const VerifyTreeGreedyArgs& args, Stream stream) {
    SEPPIA_CHECK(args.num_nodes >= 1 && args.num_nodes <= k_max_tree_verify_nodes,
                 "head::verify_tree_greedy: num_nodes must be in [1, 64]");
    SEPPIA_CHECK(args.tree_tokens_dev != nullptr && args.tree_parents_dev != nullptr &&
                     args.out != nullptr,
                 "head::verify_tree_greedy: null pointer");
    if (args.target_argmax_dev != nullptr) {
        verify_tree_greedy_argmax_kernel<<<1, 1, 0, stream>>>(
            args.target_argmax_dev, args.tree_tokens_dev, args.tree_parents_dev, args.num_nodes,
            args.num_nodes_dev, args.out);
    } else {
        SEPPIA_CHECK(args.target_logits_dev != nullptr && args.vocab > 0,
                     "head::verify_tree_greedy: target_argmax_dev or target_logits_dev required");
        const int64_t stride =
            args.logits_stride_elems > 0 ? args.logits_stride_elems : args.vocab;
        SEPPIA_CHECK(stride >= args.vocab,
                     "head::verify_tree_greedy: logits_stride_elems smaller than vocab");
        verify_tree_greedy_logits_kernel<<<1, k_block, 0, stream>>>(
            args.target_logits_dev, args.vocab, stride, args.tree_tokens_dev, args.tree_parents_dev,
            args.num_nodes, args.num_nodes_dev, args.out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void verify_tree_stochastic_topk(const VerifyTreeStochasticTopkArgs& args, Stream stream) {
    SEPPIA_CHECK(args.num_nodes >= 1 && args.num_nodes <= k_max_tree_verify_nodes,
                 "head::verify_tree_stochastic_topk: num_nodes must be in [1, 64]");
    SEPPIA_CHECK(args.top_k >= 1 && args.top_k <= k_max_tree_topk,
                 "head::verify_tree_stochastic_topk: top_k must be in [1, 64]");
    SEPPIA_CHECK(args.target_topk_ids_dev != nullptr && args.target_topk_probs_dev != nullptr &&
                     args.tree_tokens_dev != nullptr && args.tree_parents_dev != nullptr &&
                     args.out != nullptr,
                 "head::verify_tree_stochastic_topk: null pointer");
    const int eff_topk_stride = args.topk_stride > 0 ? args.topk_stride : args.top_k;
    SEPPIA_CHECK(eff_topk_stride >= args.top_k,
                 "head::verify_tree_stochastic_topk: topk_stride smaller than top_k");
    int eff_draft_k = args.top_k;
    int eff_draft_stride = eff_topk_stride;
    if (args.draft_topk_ids_dev != nullptr) {
        SEPPIA_CHECK(args.draft_probs_dev != nullptr,
                     "head::verify_tree_stochastic_topk: draft_topk_ids_dev requires "
                     "draft_probs_dev");
        SEPPIA_CHECK(args.draft_top_k >= 1 && args.draft_top_k <= k_max_tree_topk,
                     "head::verify_tree_stochastic_topk: draft_top_k must be in [1, 64]");
        eff_draft_k = args.draft_top_k;
        eff_draft_stride = args.draft_topk_stride > 0 ? args.draft_topk_stride : args.draft_top_k;
        SEPPIA_CHECK(eff_draft_stride >= args.draft_top_k,
                     "head::verify_tree_stochastic_topk: draft_topk_stride smaller than "
                     "draft_top_k");
    } else if (args.draft_probs_dev != nullptr && args.draft_topk_stride > 0) {
        eff_draft_stride = args.draft_topk_stride;
        SEPPIA_CHECK(eff_draft_stride >= args.top_k,
                     "head::verify_tree_stochastic_topk: draft_topk_stride smaller than top_k");
    }

    const float softcap = args.params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    verify_tree_stochastic_topk_kernel<<<1, 32, 0, stream>>>(
        args.target_topk_ids_dev, args.target_topk_probs_dev, args.top_k, eff_topk_stride,
        args.tree_tokens_dev, args.tree_parents_dev, args.draft_probs_dev, args.draft_topk_ids_dev,
        eff_draft_k, eff_draft_stride, args.draft_probs_indexed_by_parent, args.input_is_logits,
        softcap, inv_softcap, args.params.temperature, args.params.top_p, args.params.min_p,
        args.num_nodes, args.num_nodes_dev, static_cast<unsigned long long>(args.rng_seed),
        args.rng_seed_dev, static_cast<unsigned long long>(args.rng_counter), args.rng_counter_dev,
        args.out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_tree_stochastic(const VerifyTreeStochasticArgs& args, Stream stream) {
    SEPPIA_CHECK(args.num_nodes >= 1 && args.num_nodes <= k_max_tree_verify_nodes,
                 "head::verify_tree_stochastic: num_nodes must be in [1, 64]");
    SEPPIA_CHECK(args.vocab > 0 && args.target_logits_dev != nullptr &&
                     args.tree_tokens_dev != nullptr && args.tree_parents_dev != nullptr &&
                     args.out != nullptr,
                 "head::verify_tree_stochastic: invalid arguments");
    const int64_t t_stride =
        args.target_stride_elems > 0 ? args.target_stride_elems : args.vocab;
    SEPPIA_CHECK(t_stride >= args.vocab,
                 "head::verify_tree_stochastic: target_stride_elems smaller than vocab");

    if (args.params.temperature <= 0.0f) {
        VerifyTreeGreedyArgs g{};
        g.target_logits_dev = args.target_logits_dev;
        g.vocab = args.vocab;
        g.logits_stride_elems = t_stride;
        g.tree_tokens_dev = args.tree_tokens_dev;
        g.tree_parents_dev = args.tree_parents_dev;
        g.num_nodes = args.num_nodes;
        g.num_nodes_dev = args.num_nodes_dev;
        g.out = args.out;
        verify_tree_greedy(g, stream);
        return;
    }

    const int64_t d_stride = args.draft_stride_elems > 0 ? args.draft_stride_elems : args.vocab;
    if (args.draft_probs_dev != nullptr) {
        SEPPIA_CHECK(d_stride >= args.vocab,
                     "head::verify_tree_stochastic: draft_stride_elems smaller than vocab");
        SEPPIA_CHECK(args.scratch_resid_f32 != nullptr,
                     "head::verify_tree_stochastic: draft_probs_dev requires scratch_resid_f32");
    }

    if (args.draft_probs_dev == nullptr && args.params.top_k >= 1 &&
        args.params.top_k <= k_max_tree_topk && args.params.top_k < args.vocab) {
        const int k = args.params.top_k;
        float* const scratch_base =
            args.scratch_probs_f32 != nullptr ? args.scratch_probs_f32 : args.scratch_resid_f32;
        const std::size_t avail_bytes =
            args.scratch_probs_f32 != nullptr
                ? (static_cast<std::size_t>(args.num_nodes) * static_cast<std::size_t>(args.vocab) *
                   sizeof(float))
                : (args.scratch_resid_f32 != nullptr
                       ? (static_cast<std::size_t>(args.vocab) * sizeof(float))
                       : 0u);
        const std::size_t final_pair_bytes =
            static_cast<std::size_t>(args.num_nodes) * static_cast<std::size_t>(k) * sizeof(float);
        const std::size_t final_total_bytes =
            math::align_up(final_pair_bytes, std::size_t{256}) * 2u;
        if (scratch_base != nullptr && avail_bytes >= final_total_bytes) {
            const int max_parts = std::min(64, std::max(1, 1024 / k));
            int parts = std::min(max_parts, std::max(1, args.vocab / 4096));
            while (parts > 1) {
                const std::size_t part_pair_bytes =
                    math::align_up(static_cast<std::size_t>(args.num_nodes) *
                                       static_cast<std::size_t>(parts) *
                                       static_cast<std::size_t>(k) * sizeof(float),
                                   std::size_t{256});
                if (final_total_bytes + 2u * part_pair_bytes <= avail_bytes) break;
                parts >>= 1;
            }
            auto* const raw = reinterpret_cast<uint8_t*>(scratch_base);
            const std::size_t f_stride_b = math::align_up(final_pair_bytes, std::size_t{256});
            auto* const final_ids = reinterpret_cast<int32_t*>(raw);
            auto* const final_vals = reinterpret_cast<float*>(raw + f_stride_b);
            const dim3 grid1(static_cast<unsigned>(parts), static_cast<unsigned>(args.num_nodes));
            if (parts == 1) {
                topk_rows_stage1_kernel<<<grid1, 256, 0, stream>>>(
                    args.target_logits_dev, args.vocab, t_stride, 1, k, args.num_nodes,
                    args.num_nodes_dev, final_ids, final_vals);
                CUDA_CHECK(cudaGetLastError());
            } else {
                const std::size_t p_stride_b =
                    math::align_up(static_cast<std::size_t>(args.num_nodes) *
                                       static_cast<std::size_t>(parts) *
                                       static_cast<std::size_t>(k) * sizeof(float),
                                   std::size_t{256});
                auto* const part_ids = reinterpret_cast<int32_t*>(raw + 2u * f_stride_b);
                auto* const part_vals =
                    reinterpret_cast<float*>(raw + 2u * f_stride_b + p_stride_b);
                topk_rows_stage1_kernel<<<grid1, 256, 0, stream>>>(
                    args.target_logits_dev, args.vocab, t_stride, parts, k, args.num_nodes,
                    args.num_nodes_dev, part_ids, part_vals);
                CUDA_CHECK(cudaGetLastError());
                topk_rows_stage2_kernel<<<static_cast<unsigned>(args.num_nodes), 256, 0, stream>>>(
                    part_ids, part_vals, parts, k, args.num_nodes, args.num_nodes_dev, final_ids,
                    final_vals);
                CUDA_CHECK(cudaGetLastError());
            }
            VerifyTreeStochasticTopkArgs tk{};
            tk.target_topk_ids_dev = final_ids;
            tk.target_topk_probs_dev = final_vals;
            tk.top_k = k;
            tk.topk_stride = k;
            tk.tree_tokens_dev = args.tree_tokens_dev;
            tk.tree_parents_dev = args.tree_parents_dev;
            tk.num_nodes = args.num_nodes;
            tk.num_nodes_dev = args.num_nodes_dev;
            tk.rng_seed = args.rng_seed;
            tk.rng_counter = args.rng_counter;
            tk.rng_counter_dev = args.rng_counter_dev;
            tk.out = args.out;
            tk.rng_seed_dev = args.rng_seed_dev;
            tk.input_is_logits = true;
            tk.params = args.params;
            verify_tree_stochastic_topk(tk, stream);
            return;
        }
    }

    const bool has_trunc =
        (args.params.top_k > 0) || (args.params.top_p < 1.0f) || (args.params.min_p > 0.0f);
    if (has_trunc) {
        SEPPIA_CHECK(args.scratch_probs_f32 != nullptr,
                     "head::verify_tree_stochastic: truncated sampling requires scratch_probs_f32");
        for (int r0 = 0; r0 < args.num_nodes; r0 += k_fast_max_rows) {
            const int chunk = std::min(k_fast_max_rows, args.num_nodes - r0);
            sampling_probs(args.target_logits_dev + static_cast<int64_t>(r0) * t_stride, chunk,
                           args.vocab, t_stride, args.params,
                           args.scratch_probs_f32 + static_cast<int64_t>(r0) * args.vocab, args.ws,
                           stream);
        }
        verify_tree_stochastic_full_kernel<true><<<1, k_block, 0, stream>>>(
            args.scratch_probs_f32, args.vocab, args.vocab, 0.0f, 0.0f, 1.0f, args.tree_tokens_dev,
            args.tree_parents_dev, args.draft_probs_dev, d_stride,
            args.draft_probs_indexed_by_parent, args.num_nodes, args.num_nodes_dev,
            static_cast<unsigned long long>(args.rng_seed), args.rng_seed_dev,
            static_cast<unsigned long long>(args.rng_counter), args.rng_counter_dev,
            args.scratch_resid_f32, args.out);
    } else {
        const float softcap = args.params.softcap;
        const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
        const float inv_t = 1.0f / args.params.temperature;
        verify_tree_stochastic_full_kernel<false><<<1, k_block, 0, stream>>>(
            args.target_logits_dev, args.vocab, t_stride, softcap, inv_softcap, inv_t,
            args.tree_tokens_dev, args.tree_parents_dev, args.draft_probs_dev, d_stride,
            args.draft_probs_indexed_by_parent, args.num_nodes, args.num_nodes_dev,
            static_cast<unsigned long long>(args.rng_seed), args.rng_seed_dev,
            static_cast<unsigned long long>(args.rng_counter), args.rng_counter_dev,
            args.scratch_resid_f32, args.out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void verify_tree_greedy_batched(const VerifyTreeGreedyBatchedArgs& args, Stream stream) {
    SEPPIA_CHECK(args.b_bucket >= 0, "head::verify_tree_greedy_batched: negative b_bucket");
    if (args.b_bucket == 0) return;
    SEPPIA_CHECK(args.m_stride >= 1 && args.m_stride <= k_max_tree_verify_nodes,
                 "head::verify_tree_greedy_batched: m_stride must be in [1, 64]");
    SEPPIA_CHECK(args.target_argmax_dev != nullptr && args.tree_tokens_dev != nullptr &&
                     args.tree_parents_dev != nullptr && args.out != nullptr,
                 "head::verify_tree_greedy_batched: null pointer");
    const unsigned blocks = static_cast<unsigned>((args.b_bucket + 31) / 32);
    verify_tree_greedy_batched_kernel<<<blocks, 32, 0, stream>>>(
        args.target_argmax_dev, args.tree_tokens_dev, args.tree_parents_dev, args.num_nodes_dev,
        args.active_dev, args.b_bucket, args.m_stride, args.out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_tree_stochastic_batched(const VerifyTreeStochasticBatchedArgs& args, Stream stream) {
    SEPPIA_CHECK(args.b_bucket >= 0, "head::verify_tree_stochastic_batched: negative b_bucket");
    if (args.b_bucket == 0) return;
    SEPPIA_CHECK(args.m_stride >= 1 && args.m_stride <= k_max_tree_verify_nodes,
                 "head::verify_tree_stochastic_batched: m_stride must be in [1, 64]");
    SEPPIA_CHECK(args.top_k >= 1 && args.top_k <= k_max_tree_topk,
                 "head::verify_tree_stochastic_batched: top_k must be in [1, 64]");
    SEPPIA_CHECK(args.target_topk_ids_dev != nullptr && args.target_topk_probs_dev != nullptr &&
                     args.tree_tokens_dev != nullptr && args.tree_parents_dev != nullptr &&
                     args.out != nullptr,
                 "head::verify_tree_stochastic_batched: null pointer");
    const int eff_topk_stride = args.topk_stride > 0 ? args.topk_stride : args.top_k;
    SEPPIA_CHECK(eff_topk_stride >= args.top_k,
                 "head::verify_tree_stochastic_batched: topk_stride smaller than top_k");
    int eff_draft_k = args.top_k;
    int eff_draft_stride = eff_topk_stride;
    if (args.draft_topk_ids_dev != nullptr) {
        SEPPIA_CHECK(args.draft_probs_dev != nullptr,
                     "head::verify_tree_stochastic_batched: draft_topk_ids_dev requires "
                     "draft_probs_dev");
        SEPPIA_CHECK(args.draft_top_k >= 1 && args.draft_top_k <= k_max_tree_topk,
                     "head::verify_tree_stochastic_batched: draft_top_k must be in [1, 64]");
        eff_draft_k = args.draft_top_k;
        eff_draft_stride = args.draft_topk_stride > 0 ? args.draft_topk_stride : args.draft_top_k;
        SEPPIA_CHECK(eff_draft_stride >= args.draft_top_k,
                     "head::verify_tree_stochastic_batched: draft_topk_stride smaller than "
                     "draft_top_k");
    } else if (args.draft_probs_dev != nullptr && args.draft_topk_stride > 0) {
        eff_draft_stride = args.draft_topk_stride;
        SEPPIA_CHECK(eff_draft_stride >= args.top_k,
                     "head::verify_tree_stochastic_batched: draft_topk_stride smaller than top_k");
    }

    const float softcap = args.params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    verify_tree_stochastic_batched_kernel<<<static_cast<unsigned>(args.b_bucket), 32, 0, stream>>>(
        args.target_topk_ids_dev, args.target_topk_probs_dev, args.top_k, eff_topk_stride,
        args.tree_tokens_dev, args.tree_parents_dev, args.draft_probs_dev, args.draft_topk_ids_dev,
        eff_draft_k, eff_draft_stride, args.draft_probs_indexed_by_parent, args.input_is_logits,
        softcap, inv_softcap, args.params.temperature, args.params.top_p, args.params.min_p,
        args.num_nodes_dev, args.active_dev, args.temperatures_dev, args.rng_seeds_dev,
        args.rng_counters_dev, static_cast<unsigned long long>(args.rng_seed), args.rng_seed_dev,
        static_cast<unsigned long long>(args.rng_counter), args.m_stride, args.out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
