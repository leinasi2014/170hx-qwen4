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

}  // namespace seppia::kernels::head
