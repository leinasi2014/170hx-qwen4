#pragma once

#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/head/head.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::detail {

inline constexpr int k_block = 1024;
inline constexpr int k_warps = k_block / 32;
inline constexpr int k_fast = 256;
inline constexpr int k_fast_warps = k_fast / 32;
inline constexpr double k_mass_one = 1099511627776.0;

struct WorkspaceView {
    SelectPartials* select = nullptr;
    SoftmaxPartials* softmax = nullptr;
    TruncState* trunc = nullptr;
    VerifyInternal* verify = nullptr;
    uint32_t* select_done = nullptr;
    uint32_t* softmax_done = nullptr;
    uint32_t* trunc_done = nullptr;
};

inline WorkspaceView bind_workspace(const Workspace& ws, int rows) {
    const WorkspaceBytes need = workspace_bytes(rows);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need.scratch_bytes,
                 "head: insufficient workspace scratch");
    SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= need.counter_bytes,
                 "head: insufficient workspace counters");
    auto* base = static_cast<uint8_t*>(ws.scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += math::align_up(bytes, k_workspace_align_bytes);
        return p;
    };
    WorkspaceView v{};
    v.select = static_cast<SelectPartials*>(take(sizeof(SelectPartials)));
    v.softmax = static_cast<SoftmaxPartials*>(take(sizeof(SoftmaxPartials)));
    v.trunc = static_cast<TruncState*>(take(sizeof(TruncState)));
    v.verify = static_cast<VerifyInternal*>(take(sizeof(VerifyInternal)));
    v.select_done = ws.counters;
    v.softmax_done = ws.counters + k_fast_max_rows;
    v.trunc_done = ws.counters + 2 * k_fast_max_rows;
    return v;
}

__host__ __device__ __forceinline__ int fast_parts_for(int rows) {
    return rows <= 1 ? 128 : (rows <= 2 ? 64 : 32);
}

__host__ __device__ __forceinline__ unsigned long long splitmix64_u64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long random64(unsigned long long seed,
                                                       unsigned long long counter, uint32_t row,
                                                       uint32_t index) {
    const unsigned long long k = splitmix64_u64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    return splitmix64_u64(k ^ ((static_cast<unsigned long long>(row) << 32) | index));
}

__device__ __forceinline__ uint32_t random_bits(unsigned long long seed,
                                                unsigned long long counter, uint32_t row,
                                                uint32_t index) {
    return static_cast<uint32_t>(random64(seed, counter, row, index) >> 40);
}

// 64-bit floating-point uniform preserves 24 significant bits down to 2^-64 for exact far-tail Gumbel draws.
__device__ __forceinline__ float gumbel(unsigned long long seed, unsigned long long counter,
                                        uint32_t row, uint32_t index) {
    const unsigned long long k = random64(seed, counter, row, index);
    const int z = min(__clzll(static_cast<long long>(k)), 40);
    const float m = static_cast<float>(static_cast<uint32_t>(k >> (40 - z))) +
                    (z == 40 ? 0.5f : 0.0f);
    const float v = m * __int_as_float((127 - 24 - z) << 23);
    const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__device__ __forceinline__ float transform_logit(float x, float softcap, float inv_softcap,
                                                 float inv_t) {
    if (softcap > 0.0f) x = __fmul_rn(tanhf(__fmul_rn(x, inv_softcap)), softcap);
    return __fmul_rn(x, inv_t);
}

__device__ __forceinline__ bool better(float value, int index, float best_value, int best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ void update_best(float value, int index, float& best_value,
                                            int& best_index) {
    if (better(value, index, best_value, best_index)) {
        best_value = value;
        best_index = index;
    }
}

template <class Fn>
__device__ __forceinline__ void for_each_part(const float* __restrict__ row, int vocab, int parts,
                                              int b, Fn&& fn) {
    auto emit = [&](float x, int idx) {
        if constexpr (std::is_invocable_v<Fn, float, int>) fn(x, idx);
        else fn(x);
    };
    if ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0) {
        const auto* row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = b * chunk4;
        const int q1 = min(v4, (b + 1) * chunk4);
        for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
            const float4 f = row4[q];
            const int base = q << 2;
            emit(f.x, base + 0);
            emit(f.y, base + 1);
            emit(f.z, base + 2);
            emit(f.w, base + 3);
        }
        if (b == parts - 1) {
            const int tv = (v4 << 2) + threadIdx.x;
            if (tv < vocab) emit(row[tv], tv);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v1 = min(vocab, (b + 1) * chunk);
        for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) emit(row[v], v);
    }
}

struct Reduce {
    float f[k_warps];
    int i[k_warps];
    float bf;
    int bi;
};

struct FastReduce {
    float f[k_fast_warps];
    int i[k_fast_warps];
    bool last;
};

__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, i, o);
        update_best(ov, oi, v, i);
    }
}

__device__ __forceinline__ float block_sum(float v, Reduce& r) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_warps; ++w) s += r.f[w];
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ float block_max(float v, Reduce& r) {
    v = warp_reduce_max(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = r.f[0];
        for (int w = 1; w < k_warps; ++w) s = fmaxf(s, r.f[w]);
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ int block_argmax(float v, int i, Reduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = r.f[0];
        int bi = r.i[0];
        for (int w = 1; w < k_warps; ++w) update_best(r.f[w], r.i[w], bv, bi);
        r.bi = bi;
    }
    __syncthreads();
    return r.bi;
}

__device__ __forceinline__ void fast_argmax(float& v, int& i, FastReduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < k_fast_warps; ++w) update_best(r.f[w], r.i[w], v, i);
    }
}

enum class FinishWriters : uint8_t { all_threads, thread0 };

template <FinishWriters k_writers = FinishWriters::all_threads>
__device__ __forceinline__ bool finish_nparts(uint32_t* done, int parts, FastReduce& r) {
    if constexpr (k_writers == FinishWriters::all_threads) {
        // Every CTA writer flushes global bin updates and hits CTA barrier before thread 0 signals
        // done; removing either allows the last CTA to read and zero incomplete bins.
        __threadfence();
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint32_t prev = 0u;
        // GPU-scope acq_rel atomic publishes prior writes and acquires all prior CTAs' updates.
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(done)
                     : "memory");
        r.last = (prev == static_cast<uint32_t>(parts - 1));
    }
    __syncthreads();
    if (!r.last) return false;
    __threadfence();
    return true;
}

__device__ __forceinline__ float fast_max(float v, FastReduce& r) {
    v = warp_reduce_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = r.f[0];
    for (int w = 1; w < k_fast_warps; ++w) v = fmaxf(v, r.f[w]);
    return v;
}

__device__ __forceinline__ float fast_sum(float v, FastReduce& r) {
    v = warp_reduce_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
    for (int w = 0; w < k_fast_warps; ++w) v += r.f[w];
    return v;
}

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream);

void launch_qstats(const float* draft_logits, int rows, int vocab, int64_t stride,
                   float temperature, const WorkspaceView& ws, float* qstats_out, Stream stream);

}  // namespace seppia::kernels::head::detail
