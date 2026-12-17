#pragma once

#include "core/cuda/allreduce.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::cuda {

inline constexpr int k_allreduce_threads = 256;
inline constexpr int k_allreduce_max_blocks = 32;
inline constexpr uint32_t k_allreduce_flag_stride_u64 = 16;
inline constexpr std::size_t k_allreduce_ack_stride_bytes = 128;

inline constexpr std::size_t k_allreduce_abort_offset_bytes = 0;
inline constexpr std::size_t k_allreduce_flags_offset_bytes = 128;
inline constexpr std::size_t k_allreduce_peer_flags_bytes =
    std::size_t{2} * k_allreduce_max_blocks * k_allreduce_flag_stride_u64 * sizeof(uint64_t);
inline constexpr std::size_t k_allreduce_small_flags_offset_bytes =
    k_allreduce_flags_offset_bytes + k_max_tp_peers * k_allreduce_peer_flags_bytes;
inline constexpr std::size_t k_allreduce_peer_small_flags_bytes =
    std::size_t{2} * k_allreduce_flag_stride_u64 * sizeof(uint64_t);
inline constexpr std::size_t k_allreduce_small_ack_offset_bytes =
    k_allreduce_small_flags_offset_bytes + k_max_tp_peers * k_allreduce_peer_small_flags_bytes;
inline constexpr std::size_t k_allreduce_small_data_offset_bytes = 32768;

struct alignas(128) AllReduceLocal {
    uint32_t ctr[k_allreduce_max_blocks][32];
    uint32_t small_send_ctr[32];
    uint32_t small_recv_ctr[32];
    uint32_t status;
    uint32_t pad[31];
};

struct alignas(128) AllReduceHostFault {
    uint32_t code;
    uint32_t block;
    uint32_t want;
    uint32_t seen;
    uint32_t rows;
    uint32_t pad[27];
};

static_assert(sizeof(AllReduceHostFault) == 128);
static_assert(sizeof(AllReduceLocal) ==
              sizeof(uint32_t) * (k_allreduce_max_blocks + 2) * 32 + 128);
static_assert(k_allreduce_small_data_offset_bytes >=
              k_allreduce_small_ack_offset_bytes + k_max_tp_peers * k_allreduce_ack_stride_bytes);

__host__ __device__ constexpr uint32_t allreduce_code_of(AllReduceFault f) noexcept {
    return static_cast<uint32_t>(f);
}

__device__ __forceinline__ AllReduceLocal* allreduce_local(const AllReduceRankView& v) {
    return static_cast<AllReduceLocal*>(v.local);
}

__device__ __forceinline__ uint64_t ar_gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t ar_ld_acquire_u64(const uint64_t* p) {
    uint64_t v;
    // System-scope acquire orders peer P2P payload reads after observing peer's ready flag.
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ar_ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    // System-scope acquire orders credit consumption after receiver finishes reading slot.
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void ar_st_release_u64(uint64_t* p, uint64_t v) {
    // System-scope release flushes prior P2P inbox writes before signaling remote peer.
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void ar_st_release_u32(uint32_t* p, uint32_t v) {
    // System-scope release makes fault/abort words visible to host and peer GPUs immediately.
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ar_ld_volatile_u32(const uint32_t* p) {
    return *static_cast<const volatile uint32_t*>(p);
}

__device__ __forceinline__ uint4 ar_ld_volatile_u4(const uint4* p) {
    uint4 v;
    // Volatile bypasses L1/L2 cache for host-bounce mapped inbox reads.
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ar_add_bf16x2(uint32_t x, uint32_t y) {
    const float lo = __fadd_rn(__uint_as_float(x << 16), __uint_as_float(y << 16));
    const float hi = __fadd_rn(__uint_as_float(x & 0xFFFF0000u), __uint_as_float(y & 0xFFFF0000u));
    const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 ar_add_bf16x8(uint4 a, uint4 b) {
    return make_uint4(ar_add_bf16x2(a.x, b.x), ar_add_bf16x2(a.y, b.y), ar_add_bf16x2(a.z, b.z),
                      ar_add_bf16x2(a.w, b.w));
}

__device__ __forceinline__ uint32_t ar_add_bf16x2_4(uint32_t a, uint32_t b, uint32_t c,
                                                    uint32_t d) {
    const float lo =
        __fadd_rn(__fadd_rn(__uint_as_float(a << 16), __uint_as_float(b << 16)),
                  __fadd_rn(__uint_as_float(c << 16), __uint_as_float(d << 16)));
    const float hi =
        __fadd_rn(__fadd_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u)),
                  __fadd_rn(__uint_as_float(c & 0xFFFF0000u), __uint_as_float(d & 0xFFFF0000u)));
    const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 ar_add_bf16x8_4(uint4 a, uint4 b, uint4 c, uint4 d) {
    return make_uint4(ar_add_bf16x2_4(a.x, b.x, c.x, d.x), ar_add_bf16x2_4(a.y, b.y, c.y, d.y),
                      ar_add_bf16x2_4(a.z, b.z, c.z, d.z), ar_add_bf16x2_4(a.w, b.w, c.w, d.w));
}

template <int Ranks>
__device__ __forceinline__ void allreduce_raise_fault(const AllReduceRankView& v, uint32_t block,
                                                      uint32_t code, uint32_t want, uint32_t seen,
                                                      uint32_t rows) {
    static_assert(Ranks == 2 || Ranks == 4);
    auto* local = allreduce_local(v);
    if (atomicCAS(&local->status, 0u, code) != 0u) return;
    auto* h = static_cast<AllReduceHostFault*>(v.host) + v.rank;
    h->block = block;
    h->want = want;
    h->seen = seen;
    h->rows = rows;
    __threadfence_system();
    ar_st_release_u32(&h->code, code);
    if (code != allreduce_code_of(AllReduceFault::peer_abort)) {
#pragma unroll
        for (int p = 0; p < Ranks - 1; ++p) {
            ar_st_release_u32(v.abort_peer[p], code);
        }
    }
}

__device__ __forceinline__ uint32_t allreduce_wait_peer(const AllReduceRankView& v,
                                                        const uint64_t* flag, uint32_t seq,
                                                        uint32_t rows, uint64_t& t0,
                                                        uint32_t& seen) {
    const auto* local = allreduce_local(v);
    uint32_t spins = 0;
    for (;;) {
        const uint64_t word = ar_ld_acquire_u64(flag);
        const uint32_t lo = static_cast<uint32_t>(word);
        seen = lo;
        if (static_cast<int32_t>(lo - seq) >= 0) {
            if (lo != seq) return allreduce_code_of(AllReduceFault::desync);
            const uint32_t peer_rows = static_cast<uint32_t>(word >> 32);
            if (peer_rows == rows) return 0u;
            seen = peer_rows;
            return allreduce_code_of(AllReduceFault::shape_mismatch);
        }
        if ((++spins & 63u) == 0u) {
            const uint64_t now = ar_gtimer();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > v.timeout_ns) {
                return allreduce_code_of(AllReduceFault::timeout);
            }
            if (ar_ld_volatile_u32(v.abort_me) != 0u || ar_ld_volatile_u32(&local->status) != 0u) {
                return allreduce_code_of(AllReduceFault::peer_abort);
            }
        }
    }
}

template <int Ranks>
__device__ __forceinline__ void allreduce_push_u4(const AllReduceRankView& v, uint32_t slot,
                                                  std::size_t idx, uint4 val) {
    static_assert(Ranks == 2 || Ranks == 4);
    const std::size_t off = static_cast<std::size_t>(slot) * v.slot_u4 + idx;
#pragma unroll
    for (int p = 0; p < Ranks - 1; ++p) {
        static_cast<uint4*>(v.data_peer[p])[off] = val;
    }
}

template <int Ranks>
__device__ __forceinline__ uint32_t allreduce_signal_and_wait(const AllReduceRankView& v,
                                                              uint32_t block, uint32_t slot,
                                                              uint32_t seq, uint32_t rows) {
    static_assert(Ranks == 2 || Ranks == 4);
    const std::size_t off = (static_cast<std::size_t>(slot) * k_allreduce_max_blocks + block) *
                            k_allreduce_flag_stride_u64;
    const uint64_t word = (static_cast<uint64_t>(rows) << 32) | seq;
#pragma unroll
    for (int p = 0; p < Ranks - 1; ++p) {
        ar_st_release_u64(v.flags_peer[p] + off, word);
    }
    uint64_t t0 = 0;
    uint32_t seen = 0;
    uint32_t code = 0u;
#pragma unroll
    for (int p = 0; p < Ranks - 1; ++p) {
        if (code == 0u) {
            code = allreduce_wait_peer(v, v.flags_me[p] + off, seq, rows, t0, seen);
        }
    }
    if (code != 0u) allreduce_raise_fault<Ranks>(v, block, code, seq, seen, rows);
    return code;
}

template <bool k_volatile_recv>
__device__ __forceinline__ uint4 allreduce_pull_u4(const void* data_me, uint32_t slot_u4,
                                                   uint32_t slot, std::size_t idx) {
    const auto* src =
        static_cast<const uint4*>(data_me) + static_cast<std::size_t>(slot) * slot_u4;
    return k_volatile_recv ? ar_ld_volatile_u4(src + idx) : __ldcg(src + idx);
}

template <int Ranks, bool k_volatile_recv>
__device__ __forceinline__ uint4 allreduce_pull_and_sum_u4(const AllReduceRankView& v,
                                                           uint32_t slot, std::size_t idx,
                                                           uint4 me) {
    static_assert(Ranks == 2 || Ranks == 4);
    if constexpr (Ranks == 2) {
        const uint4 p0 = allreduce_pull_u4<k_volatile_recv>(v.data_me[0], v.slot_u4, slot, idx);
        return ar_add_bf16x8(me, p0);
    } else {
        const uint4 p0 = allreduce_pull_u4<k_volatile_recv>(v.data_me[0], v.slot_u4, slot, idx);
        const uint4 p1 = allreduce_pull_u4<k_volatile_recv>(v.data_me[1], v.slot_u4, slot, idx);
        const uint4 p2 = allreduce_pull_u4<k_volatile_recv>(v.data_me[2], v.slot_u4, slot, idx);
        if (v.rank < 2u) return ar_add_bf16x8_4(me, p0, p1, p2);
        return ar_add_bf16x8_4(p0, p1, me, p2);
    }
}

}  // namespace seppia::cuda
